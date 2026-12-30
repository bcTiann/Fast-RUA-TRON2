"""Acquire synchronized TRON2 observations from read-only ROS 2 subscriptions over SSH."""

from __future__ import annotations

import base64
import inspect
import json
import os
import re
from select import select
import shlex
import subprocess
import zlib
from pathlib import Path
from threading import Lock
from time import monotonic

import cv2

from .calibration import Tron2Calibration
from .replay import (
    NativeDepth,
    Observation,
    _WRIST_DEPTH_FRAMES,
    _joints,
    _read_depth,
    _read_rgb,
    _rectify_rgb,
    _stamp,
    align_head_rgbd,
    rectified_depth_geometry,
)

_COLOR_TOPICS = {
    "head": "/camera/top/color/image_raw/compressed",
    "left_wrist": "/camera/left/color/image_resized/compressed",
    "right_wrist": "/camera/right/color/image_resized/compressed",
}
_CAMERA_SETUP = {
    "depth": "/camera/top/depth/image_rect_raw",
    "depth_info": "/camera/top/depth/camera_info",
    "extrinsics": "/camera/top/extrinsics/depth_to_color",
    "joints": "/joint_states",
}
_WRIST_DEPTH_TOPICS = {
    f"{side}_wrist": {
        "depth": f"/camera/{side}/depth/image_rect_raw",
        "depth_info": f"/camera/{side}/depth/camera_info",
        "extrinsics": f"/camera/{side}/extrinsics/depth_to_color",
        "frame_id": _WRIST_DEPTH_FRAMES[f"{side}_wrist"],
    }
    for side in ("left", "right")
}
_MAX_HEAD_DEPTH_SKEW_MS = 35.0
_MAX_WRIST_DEPTH_SKEW_MS = 5.0
_MAX_STATE_SKEW_MS = 100.0
_MAX_WRIST_DEPTH_BYTES = 8 * 1024 * 1024


def _sensor_agent() -> None:
    """Run this function on the ROS 2 sensor machine with no Fast-RUA installation."""
    import base64
    from collections import deque
    import json
    import math
    from select import select
    import sys
    import time
    import zlib

    import rclpy
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState

    config = json.loads(sys.argv[1])
    continuous = config.get("continuous", False)
    color_only = config.get("color_only", False)
    required = set(config["joint_names"])
    frames = {name: deque(maxlen=30) for name in config["color_topics"]}
    if not color_only:
        frames["depth"] = deque(maxlen=30)
    wrist_topics = config.get("wrist_depth", {})
    wrist_frames = {name: deque(maxlen=10) for name in wrist_topics}
    states = deque(maxlen=1024)
    info = {}
    extrinsics = {}

    def stamp_ns(message):
        stamp = message.header.stamp
        return stamp.sec * 1_000_000_000 + stamp.nanosec

    def frame_callback(queue):
        def receive(message):
            stamp = stamp_ns(message)
            if stamp > 0:
                queue.append((stamp, message))
        return receive

    def receive_state(message):
        names = list(message.name)
        if len(names) != len(message.position) or len(names) != len(set(names)):
            return
        positions = dict(zip(names, message.position))
        stamp = stamp_ns(message)
        if stamp > 0 and required <= positions.keys() and all(math.isfinite(positions[k]) for k in required):
            states.append((stamp, {k: positions[k] for k in sorted(required)}))

    def info_callback(name):
        def receive(message):
            if message.width and message.height:
                info[(name, message.header.frame_id, message.width, message.height)] = message
        return receive

    def extrinsics_callback(name):
        def receive(message):
            rotation, translation = list(message.rotation), list(message.translation)
            if len(rotation) == 9 and len(translation) == 3 and all(math.isfinite(x) for x in rotation + translation):
                extrinsics[name] = {"rotation_column_major": rotation, "translation_m": translation}
        return receive

    def stationary(first_stamp, last_stamp, joint_frames):
        # Check a continuous half-second before the bundle and through its last exposure.
        window = [
            (stamp, joints) for stamp, joints in joint_frames
            if first_stamp - 550_000_000 <= stamp <= last_stamp
        ]
        if len(window) < 5 or window[-1][0] - window[0][0] < 400_000_000:
            return False
        times = [stamp for stamp, _ in window] + [last_stamp]
        if max(b - a for a, b in zip(times, times[1:])) > 100_000_000:
            return False
        for name in required:
            values = [joints[name] for _, joints in window]
            if max(values) - min(values) > math.radians(0.25):
                return False
        return True

    def find_bundle(after):
        if not all(frames.values()) or not states or (not color_only and "head" not in extrinsics):
            return None
        now = time.time_ns()
        streams = {
            name: sorted(
                (sample for sample in queue if sample[0] > after.get(name, 0) and abs(now - sample[0]) < 1_000_000_000),
                key=lambda x: x[0],
            )
            for name, queue in frames.items()
        }
        if not all(streams.values()):
            return None
        joints = sorted(states, key=lambda x: x[0])
        # A valid synchronized bundle starts at one of its sensor timestamps.
        anchor_stamps = sorted({time_ns for queue in streams.values() for time_ns, _ in queue}, reverse=True)
        for anchor in anchor_stamps:
            window_end = anchor + config["camera_skew_ns"]
            window = {
                name: [sample for sample in queue if anchor <= sample[0] <= window_end]
                for name, queue in streams.items()
            }
            if not all(window.values()):
                continue
            for head in reversed(window["head"]):
                selected = {name: values[-1] for name, values in window.items()}
                selected["head"] = head
                depth_info = None
                if not color_only:
                    depth_sample = min(window["depth"], key=lambda entry: abs(entry[0] - head[0]))
                    depth_stamp, depth = depth_sample
                    if abs(depth_stamp - head[0]) > config["rgb_depth_skew_ns"]:
                        continue
                    depth_info = info.get(("head", depth.header.frame_id, depth.width, depth.height))
                    if depth_info is None:
                        continue
                    selected["depth"] = depth_sample
                first = min(stamp for stamp, _ in selected.values())
                last = max(stamp for stamp, _ in selected.values())
                if not continuous and not stationary(first, last, joints):
                    continue
                nearest = {
                    name: min(joints, key=lambda entry: abs(entry[0] - stamp))
                    for name, (stamp, _) in selected.items()
                }
                if any(abs(state[0] - selected[name][0]) > config["state_skew_ns"] for name, state in nearest.items()):
                    continue
                selected_states = {name: {"stamp_ns": stamp, "joints": values}
                                   for name, (stamp, values) in nearest.items()}
                return selected, selected_states, depth_info, joints
        return None

    def wrist_packet(selected, joints):
        """Attach already-buffered depths without changing the selected baseline bundle."""
        stamps = [s for s, _ in selected.values()]
        first, last = min(stamps), max(stamps)
        now = time.time_ns()
        wrist_depth = {}
        for name, queue in wrist_frames.items():
            transform = extrinsics.get(name)
            if transform is None:
                continue
            color_stamp = selected[name][0]
            for stamp, message in sorted(queue, key=lambda entry: abs(entry[0] - color_stamp)):
                earliest, latest = min(first, stamp), max(last, stamp)
                # Wrist depth can arrive before a request and still pair with its fresh RGB.
                if (abs(now - stamp) >= 1_000_000_000
                        or latest - earliest > config["camera_skew_ns"]
                        or abs(stamp - color_stamp) > config["wrist_depth_skew_ns"]):
                    continue
                frame_id = message.header.frame_id
                size = message.step * message.height
                if (frame_id != wrist_topics[name]["frame_id"] or message.encoding != "16UC1"
                        or not message.width or message.step < 2 * message.width
                        or not 0 < size <= config["wrist_depth_max_bytes"] or len(message.data) != size):
                    continue
                depth_info = info.get((name, frame_id, message.width, message.height))
                if depth_info is None or not all(math.isfinite(x) for x in (*depth_info.p, *depth_info.r)):
                    continue
                if min(abs(state_stamp - stamp) for state_stamp, _ in joints) > config["state_skew_ns"]:
                    continue
                if not continuous and not stationary(earliest, latest, joints):
                    continue
                # The incoming frame and its CameraInfo have both been checked above.
                frame_id = wrist_topics[name].get("canonical_frame_id", frame_id)
                wrist_depth[name] = {
                    "image": {"stamp_ns": stamp, "frame_id": frame_id, "width": message.width,
                              "height": message.height, "step": message.step, "encoding": message.encoding,
                              "is_bigendian": message.is_bigendian, "compression": "zlib",
                              "data_b64": base64.b64encode(zlib.compress(bytes(message.data), level=1)).decode("ascii")},
                    "depth_info": {"frame_id": frame_id, "width": message.width, "height": message.height,
                                   "p": list(depth_info.p), "r": list(depth_info.r)},
                    "extrinsics": transform,
                }
                first, last = earliest, latest
                break
        return wrist_depth

    latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
    rclpy.init(args=[])
    node = rclpy.create_node("rua_tron2_live_observe" if continuous else "rua_tron2_static_observe")
    try:
        for name, topic in config["color_topics"].items():
            node.create_subscription(CompressedImage, topic, frame_callback(frames[name]), qos_profile_sensor_data)
        node.create_subscription(JointState, config["joints"], receive_state, qos_profile_sensor_data)
        depth_topics = {}
        if not color_only:
            node.create_subscription(Image, config["depth"], frame_callback(frames["depth"]), qos_profile_sensor_data)
            depth_topics = {"head": config, **wrist_topics}
        for name, topics in depth_topics.items():
            if name in wrist_frames:
                node.create_subscription(Image, topics["depth"], frame_callback(wrist_frames[name]), qos_profile_sensor_data)
            for qos in (latched, qos_profile_sensor_data):
                node.create_subscription(CameraInfo, topics["depth_info"], info_callback(name), qos)

        subscribed_extrinsics = set()
        deadline = None if continuous else time.monotonic() + config["timeout_s"]
        include_wrist_depth = not continuous and not color_only
        after = {}
        next_discovery = 0.0
        while True:
            if continuous and deadline is None and select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    return
                request = line.strip()
                if request not in ("capture", "capture+wrist_depth"):
                    print(json.dumps({"error": "Unknown ROS observation request"}))
                    continue
                include_wrist_depth = not color_only and request == "capture+wrist_depth"
                after = {name: max((stamp for stamp, _ in queue), default=0) for name, queue in frames.items()}
                deadline = time.monotonic() + config["timeout_s"]
            if deadline is not None and time.monotonic() >= deadline:
                counts = {name: len(queue) for name, queue in frames.items()}
                detail = f"no synchronized ROS 2 bundle: images={counts}, named joints={len(states)}"
                if not color_only:
                    head_info_count = sum(name == "head" for name, *_ in info)
                    detail += f", depth CameraInfo={head_info_count}, depth-to-color extrinsics={'head' in extrinsics}"
                if not continuous:
                    raise TimeoutError(f"static capture found {detail}")
                print(json.dumps({"error": detail}))
                deadline = None
            if len(subscribed_extrinsics) < len(depth_topics) and time.monotonic() >= next_discovery:
                next_discovery = time.monotonic() + 0.25
                known_topics = dict(node.get_topic_names_and_types())
                for name, topics in depth_topics.items():
                    if name in subscribed_extrinsics:
                        continue
                    topic = topics["extrinsics"]
                    type_name = next((t for t in known_topics.get(topic, ()) if t.endswith("/Extrinsics")), None)
                    if type_name is None:
                        continue
                    try:
                        message_type = get_message(type_name)
                    except (ImportError, AttributeError, ValueError):
                        if name == "head":
                            raise
                        continue
                    for qos in (latched, qos_profile_sensor_data):
                        node.create_subscription(message_type, topic, extrinsics_callback(name), qos)
                    subscribed_extrinsics.add(name)
            wait = 0.1 if deadline is None else min(0.1, max(0.0, deadline - time.monotonic()))
            rclpy.spin_once(node, timeout_sec=wait)
            if deadline is None:
                continue
            found = find_bundle(after)
            if found is None:
                continue
            selected, selected_states, depth_info, joints = found
            images = {}
            for name, (stamp, message) in selected.items():
                frame = message.header.frame_id
                if name in config.get("color_frames", {}):
                    expected, canonical = config["color_frames"][name]
                    if frame != expected:
                        raise ValueError(f"Unexpected {name} optical frame")
                    frame = canonical
                images[name] = {
                    "stamp_ns": stamp,
                    "frame_id": frame,
                    "data_b64": base64.b64encode(bytes(message.data)).decode("ascii"),
                }
                if name == "depth":
                    images[name].update(width=message.width, height=message.height, step=message.step,
                                        encoding=message.encoding, is_bigendian=message.is_bigendian)
            packet = {"images": images, "states": selected_states}
            if not color_only:
                packet["depth_info"] = {"p": list(depth_info.p), "r": list(depth_info.r)}
                packet["extrinsics"] = extrinsics["head"]
            if include_wrist_depth:
                wrist_depth = wrist_packet(selected, joints)
                if wrist_depth:
                    packet["wrist_depth"] = wrist_depth
            print(json.dumps(packet, allow_nan=False))
            if not continuous:
                return
            deadline = None
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _connection(profile_path: Path) -> tuple[list[str], str, int, dict]:
    profile_path = profile_path.resolve()
    camera = json.loads(profile_path.read_text(encoding="utf-8"))["camera"]
    settings = camera.get("ros2_ssh")
    if settings is None:
        # The existing calibration profile selects the route, and its matching
        # colocated wrist profiles already contain the ROS 2 SSH settings.
        fields = ("host", "ros_setup", "ros_domain_id", "ssh_identity_file", "joint_topic")
        configs = [
            json.loads(profile_path.with_name(name).read_text(encoding="utf-8"))["capture"]
            for name in ("wrist_left_config.json", "wrist_config.json")
        ]
        left, right = ({key: entry[key] for key in fields if key in entry} for entry in configs)
        if left != right:
            raise ValueError("The selected profile's left and right wrist configurations disagree on ROS 2 SSH")
        settings = left
    host = settings["host"]
    if not re.fullmatch(r"(?:[\w.-]+@)?[A-Za-z0-9][A-Za-z0-9_.-]*", host) or host.startswith("-"):
        raise ValueError("ROS 2 SSH host must be an SSH alias, hostname, or user@host")
    ros_setup = str(settings.get("ros_setup", "/opt/ros/foxy/setup.bash"))
    if not Path(ros_setup).is_absolute():
        raise ValueError("ROS 2 setup script must be an absolute path on the sensor machine")
    domain = int(settings.get("ros_domain_id", 0))
    if not 0 <= domain <= 232:
        raise ValueError("ROS_DOMAIN_ID must be between 0 and 232")
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=5"]
    if identity := settings.get("ssh_identity_file"):
        identity = (profile_path.parent / Path(identity).expanduser()).resolve()
        if not identity.is_file():
            raise ValueError("The selected profile's SSH identity file is missing")
        command.extend(["-o", "IdentitiesOnly=yes", "-i", str(identity)])
    command.append(host)
    topics = dict(_CAMERA_SETUP, color=dict(_COLOR_TOPICS),
                  wrist_depth={key: dict(fields) for key, fields in _WRIST_DEPTH_TOPICS.items()})
    if "color_topic" in camera:
        topics["color"]["head"] = camera["color_topic"]
    topics["joints"] = settings.get("joint_topic", camera.get("joint_state_topic", topics["joints"]))
    def apply(target, mapping):
        if not isinstance(mapping, dict):
            raise ValueError("Expected a camera topic mapping")
        for key, value in mapping.items():
            if key not in target:
                raise ValueError(f"Unknown camera topic {key}")
            if isinstance(target[key], dict):
                apply(target[key], value)
            elif isinstance(value, str) and value and not any(ch.isspace() for ch in value):
                target[key] = value
            else:
                raise ValueError(f"Invalid camera topic {key}")

    topics["color_frames"] = dict.fromkeys(_COLOR_TOPICS)
    apply(topics, camera.get("topics", {}))
    for name, spec in topics["wrist_depth"].items():
        spec["canonical_frame_id"] = _WRIST_DEPTH_FRAMES[name]
    return command, ros_setup, domain, topics


def _read_wrist_depth(name: str, packet: dict) -> NativeDepth:
    image, info = packet["image"], packet["depth_info"]
    width, height, step = (image[key] for key in ("width", "height", "step"))
    if (any(type(value) is not int or value <= 0 for value in (width, height, step))
            or step < width * 2 or step * height > _MAX_WRIST_DEPTH_BYTES
            or image["is_bigendian"] not in (0, 1) or image["encoding"] != "16UC1"
            or image["compression"] != "zlib"):
        raise ValueError("Invalid native wrist depth layout")
    frame_id = image["frame_id"]
    if (frame_id != _WRIST_DEPTH_FRAMES[name]
            or (info["frame_id"], info["width"], info["height"]) != (frame_id, width, height)):
        raise ValueError("Native wrist depth does not match its CameraInfo or optical frame")
    size = step * height
    # Allow the zlib overhead for an incompressible frame before decoding Base64.
    max_encoded_size = 4 * ((size + (size >> 8) + 64 + 2) // 3)
    encoded = image["data_b64"]
    if not isinstance(encoded, str) or len(encoded) > max_encoded_size:
        raise ValueError("Compressed wrist depth exceeds its declared layout")
    decoder = zlib.decompressobj()
    contents = decoder.decompress(base64.b64decode(encoded, validate=True), size + 1)
    if len(contents) != size or not decoder.eof or decoder.unused_data:
        raise ValueError("Compressed wrist depth does not contain exactly one native image")
    matrix, rotation, translation = rectified_depth_geometry(info, packet["extrinsics"])
    return NativeDepth(_read_depth(contents, image), matrix, rotation, translation, frame_id)


def _decode_capture(
    calibration: Tron2Calibration, result: dict, max_camera_skew_ms: float, *, color_only: bool = False, defer_wrist=False,
) -> dict[str, Observation]:
    images = result["images"]
    stamps = {name: _stamp(images[name]["stamp_ns"]) for name in _COLOR_TOPICS}
    if not color_only:
        stamps["depth"] = _stamp(images["depth"]["stamp_ns"])
    first, last = min(stamps.values()), max(stamps.values())
    max_camera_skew_ns = max_camera_skew_ms * 1_000_000
    if last - first > max_camera_skew_ns:
        raise ValueError("Live camera source timestamps exceed the synchronization limit")
    head_skew = None
    if not color_only:
        head_skew = abs(stamps["head"] - stamps["depth"]) / 1_000_000
        if head_skew > _MAX_HEAD_DEPTH_SKEW_MS:
            raise ValueError("Live head RGB and depth source timestamps exceed the synchronization limit")
    wrist_depth = None if color_only else result.get("wrist_depth")
    observation = {}
    for name in _COLOR_TOPICS:
        camera = calibration.cameras[name]
        image = images[name]
        if image["frame_id"] != camera.frame_id:
            raise ValueError(f"Live {name} image frame ID differs from its calibration")
        rgb = _read_rgb(base64.b64decode(image["data_b64"], validate=True), camera.size)
        state = result["states"][name]
        joint_stamp = _stamp(state["stamp_ns"])
        state_skew = abs(stamps[name] - joint_stamp) / 1_000_000
        if state_skew > _MAX_STATE_SKEW_MS:
            raise ValueError(f"Live {name} joint source timestamp exceeds the synchronization limit")
        joints = _joints(state["joints"])
        if any(ros_name not in joints for ros_name, _ in camera.ros_to_urdf):
            raise ValueError(f"Live {name} is missing measured joints required by its calibration")
        depth = native_depth = depth_stamp = depth_skew = None
        if name == "head" and not color_only:
            depth_info = images["depth"]
            raw_depth = _read_depth(base64.b64decode(depth_info["data_b64"], validate=True), depth_info)
            depth_matrix, rotation, translation = rectified_depth_geometry(result["depth_info"], result["extrinsics"])
            rgb, depth = align_head_rgbd(
                rgb, raw_depth, camera.matrix, camera.distortion, depth_matrix, rotation, translation,
            )
            depth_stamp, depth_skew = stamps["depth"], head_skew
        else:
            rgb = _rectify_rgb(rgb, camera.matrix, camera.distortion)
            if isinstance(wrist_depth, dict) and name in wrist_depth:
                try:
                    packet = wrist_depth[name]
                    candidate_stamp = _stamp(packet["image"]["stamp_ns"])
                    candidate_skew = abs(candidate_stamp - stamps[name]) / 1_000_000
                    earliest, latest = min(first, candidate_stamp), max(last, candidate_stamp)
                    if latest - earliest <= max_camera_skew_ns and candidate_skew <= _MAX_WRIST_DEPTH_SKEW_MS:
                        candidate = _read_wrist_depth(name, packet)
                        if not defer_wrist:
                            depth = candidate.align_to(camera.matrix, camera.size)
                        native_depth, depth_stamp, depth_skew = candidate, candidate_stamp, candidate_skew
                        first, last = earliest, latest
                except (KeyError, TypeError, ValueError, OverflowError, zlib.error, cv2.error):
                    # An invalid optional depth never prevents delivery of the synchronized RGB baseline.
                    pass
        observation[name] = Observation(
            rgb, depth, joints, camera.matrix, stamps[name], camera.frame_id, state_skew,
            depth_skew, joint_timestamp_ns=joint_stamp, depth_timestamp_ns=depth_stamp, native_depth=native_depth,
        )
    return observation


def _ros_environment(setup: str, domain: int) -> str:
    """Use the same DDS discovery settings as the robot's ROS publishers."""
    return (
        f"set -e; source {shlex.quote(setup)} >&2; "
        "if [ -r /etc/ros-bringup-ros2.env ]; then "
        "set -a; source /etc/ros-bringup-ros2.env >&2; set +a; fi; "
        f"export ROS_DOMAIN_ID={domain} RCUTILS_LOGGING_USE_STDOUT=0; "
    )


def _capture_command(calibration, profile_path, timeout_s, max_camera_skew_ms, *, continuous=False, color_only=False):
    if not 0 < timeout_s <= 60 or not 0 < max_camera_skew_ms <= 200:
        raise ValueError("Live timeout must be in (0, 60] s and camera skew in (0, 200] ms")
    command, ros_setup, domain, topics = _connection(profile_path)
    settings = {
        "joints": topics["joints"], "color_topics": topics.get("color", _COLOR_TOPICS),
        "timeout_s": timeout_s, "camera_skew_ns": int(max_camera_skew_ms * 1_000_000),
        "state_skew_ns": int(_MAX_STATE_SKEW_MS * 1_000_000),
        "joint_names": sorted({joint for name in _COLOR_TOPICS for joint, _ in calibration.cameras[name].ros_to_urdf}),
        "continuous": continuous, "color_only": color_only,
    }
    settings["color_frames"] = {
        name: (expected, calibration.cameras[name].frame_id)
        for name, expected in topics.get("color_frames", {}).items() if expected
    }
    if not color_only:
        settings.update(
            {k: topics[k] for k in _CAMERA_SETUP}, wrist_depth=topics.get("wrist_depth", _WRIST_DEPTH_TOPICS),
            wrist_depth_max_bytes=_MAX_WRIST_DEPTH_BYTES,
            rgb_depth_skew_ns=int(_MAX_HEAD_DEPTH_SKEW_MS * 1_000_000),
            wrist_depth_skew_ns=int(_MAX_WRIST_DEPTH_SKEW_MS * 1_000_000),
        )
    program = inspect.getsource(_sensor_agent) + "\n_sensor_agent()\n"
    invocation = f"-c {shlex.quote(program)}" if continuous else "-"
    remote = _ros_environment(ros_setup, domain) + f"exec python3 -u {invocation} {shlex.quote(json.dumps(settings))}"
    return [*command, f"bash -c {shlex.quote(remote)}"], program


def capture_live(
    calibration: Tron2Calibration, profile_path: Path, timeout_s: float, max_camera_skew_ms: float,
) -> dict[str, Observation]:
    """Return a stationary synchronized observation with wrist depth when available."""
    command, program = _capture_command(calibration, profile_path, timeout_s, max_camera_skew_ms)
    try:
        process = subprocess.run(
            command, input=program.encode(), capture_output=True, timeout=timeout_s + 10, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("Read-only TRON2 capture exceeded its SSH timeout") from error
    if process.returncode:
        detail = process.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"Read-only TRON2 capture failed: {detail[-1] if detail else process.returncode}")
    return _decode_capture(calibration, json.loads(process.stdout), max_camera_skew_ms)


class LiveCaptureStream:
    """Keep an SSH ROS subscriber and request fresh synchronized camera frames on demand."""

    def __init__(
        self, calibration: Tron2Calibration, profile_path: Path, timeout_s: float, max_camera_skew_ms: float,
        *, color_only: bool = False,
    ):
        self.calibration = calibration
        self._color_only = color_only
        self.timeout_s = timeout_s
        self.max_camera_skew_ms = max_camera_skew_ms
        self.command, _ = _capture_command(
            calibration, profile_path, timeout_s, max_camera_skew_ms, continuous=True, color_only=color_only,
        )
        self._process: subprocess.Popen | None = None
        self._buffer = bytearray()
        self._lock = Lock()
        self._closed = False

    def _read_packet(self, pipe) -> dict:
        deadline = monotonic() + self.timeout_s + 10
        while (end := self._buffer.find(b"\n")) < 0:
            remaining = deadline - monotonic()
            if remaining <= 0 or not select([pipe], [], [], remaining)[0]:
                raise TimeoutError("Read-only TRON2 camera stream exceeded its SSH timeout")
            chunk = os.read(pipe.fileno(), 64 * 1024)
            if not chunk:
                raise RuntimeError("Read-only TRON2 camera stream closed without a response")
            self._buffer.extend(chunk)
        packet = json.loads(self._buffer[:end])
        del self._buffer[:end + 1]
        if not isinstance(packet, dict):
            raise ValueError("Invalid response from the TRON2 camera stream")
        return packet

    def capture(self, *, include_wrist_depth: bool = True, defer_wrist=False) -> dict[str, Observation]:
        with self._lock:
            if self._closed:
                raise RuntimeError("TRON2 camera stream is closed")
            if self._process is None:
                self._process = subprocess.Popen(
                    self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                )
            try:
                request_depth = include_wrist_depth and not self._color_only
                request = b"capture+wrist_depth\n" if request_depth else b"capture\n"
                self._process.stdin.write(request)
                packet = self._read_packet(self._process.stdout)
            except (OSError, RuntimeError, ValueError):
                self._stop()
                raise
            if "error" in packet:
                raise TimeoutError(packet["error"])
            return _decode_capture(self.calibration, packet, self.max_camera_skew_ms,
                                   color_only=self._color_only, defer_wrist=defer_wrist)

    def _stop(self) -> None:
        process = self._process
        self._process = None
        self._buffer.clear()
        if process is None:
            return
        process.stdin.close()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process.stdout.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop()
