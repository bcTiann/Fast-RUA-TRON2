"""Check optional wrist depth without a ROS graph or a robot."""

from base64 import b64encode
from copy import deepcopy
from io import BytesIO
import json
import shlex
from types import SimpleNamespace
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image

from rua_harness.real.tron2 import live
from rua_harness.real.tron2.bridge import _snapshot_archive
from rua_harness.real.tron2.live import _decode_capture
from rua_harness.real.tron2.snapshot import load_snapshot, save_snapshot


def _capture_packet():
    size = (4, 3)
    matrix = np.array([[10., 0., 1.], [0., 10., 1.], [0., 0., 1.]])
    optical_frames = {
        "head": "top_color_optical_frame",
        "left_wrist": "left_color_optical_frame",
        "right_wrist": "right_color_optical_frame",
    }
    calibration = SimpleNamespace(
        provenance={"robot_accid": "offline-tron2", "bundle": {"sha256": "offline"}},
        cameras={
            name: SimpleNamespace(frame_id=frame, matrix=matrix, distortion=np.zeros(5),
                                  size=size, ros_to_urdf=(("joint", "joint"),))
            for name, frame in optical_frames.items()
        },
    )
    rgb = BytesIO()
    Image.new("RGB", size).save(rgb, format="PNG")
    stamp = 1_000_000_000
    images = {
        name: {"stamp_ns": stamp + offset * 1_000_000, "frame_id": frame,
               "data_b64": b64encode(rgb.getvalue()).decode("ascii")}
        for offset, (name, frame) in enumerate(optical_frames.items())
    }
    states = {name: {"stamp_ns": image["stamp_ns"], "joints": {"joint": 0.0}} for name, image in images.items()}
    projection = np.column_stack([matrix, np.zeros(3)]).ravel().tolist()
    identity = np.eye(3).ravel().tolist()
    extrinsics = {"rotation_column_major": identity, "translation_m": [0., 0., 0.]}
    layout = {"width": 4, "height": 3, "step": 8, "encoding": "16UC1", "is_bigendian": 0}
    raw = np.array([[0, 220, 250, 65535], [200, 210, 215, 220], [250, 260, 270, 280]], dtype="<u2")
    images["depth"] = {"stamp_ns": stamp, **layout, "data_b64": b64encode(raw.tobytes()).decode("ascii")}
    packet = {
        "images": images, "states": states,
        "depth_info": {"p": projection, "r": identity}, "extrinsics": extrinsics, "wrist_depth": {},
    }
    for side in ("left", "right"):
        name, frame = f"{side}_wrist", f"{side}_depth_optical_frame"
        packet["wrist_depth"][name] = {
            "image": {**layout, "frame_id": frame, "stamp_ns": images[name]["stamp_ns"] - 300_000,
                      "compression": "zlib", "data_b64": b64encode(zlib.compress(raw.tobytes())).decode("ascii")},
            "depth_info": {"p": projection, "r": identity, "frame_id": frame, "width": 4, "height": 3},
            "extrinsics": extrinsics,
        }
    return calibration, packet, raw


def test_wrist_depth_payload_round_trips_and_partial_capture_reuses_head_depth(tmp_path):
    calibration, packet, raw = _capture_packet()
    frames = _decode_capture(calibration, packet, 30.0)
    archive_bytes = _snapshot_archive(calibration, frames)
    with ZipFile(BytesIO(archive_bytes)) as archive:
        assert json.loads(archive.read("snapshot.json"))["schema_version"] == 2
        archive.extractall(tmp_path)
    restored = load_snapshot(calibration, tmp_path)
    for name in ("left_wrist", "right_wrist"):
        np.testing.assert_array_equal(restored[name].native_depth.depth_mm, raw)
        np.testing.assert_array_equal(restored[name].depth, frames[name].depth)
        np.testing.assert_allclose(restored[name].depth[0], [0., .220, .250, 0.])
        assert restored[name].rgb_depth_skew_ms == .3

    del packet["wrist_depth"]["right_wrist"]
    partial = _decode_capture(calibration, packet, 30.0)
    single = load_snapshot(calibration, save_snapshot(tmp_path / "single", calibration, partial))
    assert single["left_wrist"].depth is not None
    assert single["right_wrist"].depth is None
    np.testing.assert_array_equal(single["head"].depth, frames["head"].depth)

    del packet["wrist_depth"]
    legacy = _decode_capture(calibration, packet, 30.0)
    legacy_path = save_snapshot(tmp_path / "legacy", calibration, legacy)
    assert json.loads((legacy_path / "snapshot.json").read_bytes())["schema_version"] == 1
    assert load_snapshot(calibration, legacy_path)["left_wrist"].depth is None
    with ZipFile(BytesIO(_snapshot_archive(calibration, legacy))) as archive:
        assert set(archive.namelist()) == {
            "head.png", "left_wrist.png", "right_wrist.png", "head_depth.npz", "snapshot.json",
        }


def test_unusable_wrist_data_does_not_reject_capture():
    calibration, packet, raw = _capture_packet()
    invalid = deepcopy(packet)
    # Oversized inflated data and a depth frame from a different exposure.
    left = invalid["wrist_depth"]["left_wrist"]["image"]
    left["data_b64"] = b64encode(zlib.compress(raw.tobytes() + b"\x00")).decode("ascii")
    invalid["wrist_depth"]["right_wrist"]["image"]["stamp_ns"] += 10_000_000
    frames = _decode_capture(calibration, invalid, 30.0)
    assert frames["left_wrist"].depth is None
    assert frames["right_wrist"].depth is None
    np.testing.assert_allclose(frames["head"].depth[0], [0., .220, .250, 0.])


def test_color_only_capture_accepts_rgb_and_joints_without_subscribing_to_depth(monkeypatch):
    calibration, packet, _ = _capture_packet()
    del packet["images"]["depth"]
    for key in ("depth_info", "extrinsics", "wrist_depth"):
        del packet[key]
    for index, (name, state) in enumerate(packet["states"].items()):
        state["stamp_ns"] -= 250_000
        state["joints"]["joint"] = 0.1 * index

    frames = _decode_capture(calibration, packet, 30.0, color_only=True)

    assert set(frames) == {"head", "left_wrist", "right_wrist"}
    for name, frame in frames.items():
        assert frame.rgb.shape == (3, 4, 3)
        assert frame.timestamp_ns == packet["images"][name]["stamp_ns"]
        assert frame.joint_timestamp_ns == packet["states"][name]["stamp_ns"]
        assert frame.joint_skew_ms == 0.25
        assert frame.joints == packet["states"][name]["joints"]
        assert frame.depth is None
        assert frame.depth_timestamp_ns is None
        assert frame.native_depth is None

    camera_topics = {
        "joints": "/joint_states",
        "depth": "/custom/depth",
        "depth_info": "/custom/depth_info",
        "extrinsics": "/custom/extrinsics",
    }
    monkeypatch.setattr(
        live, "_connection", lambda _path: (["ssh", "fixture"], "/opt/ros/setup.bash", 0, camera_topics)
    )
    command, _ = live._capture_command(calibration, None, 2.0, 30.0, continuous=True, color_only=True)
    settings = json.loads(shlex.split(shlex.split(command[-1])[-1])[-1])
    assert settings["color_only"] and settings["continuous"]
    assert settings["joints"] == camera_topics["joints"]
    assert settings["joint_names"] == ["joint"]
    assert set(settings["color_topics"]) == set(frames)
    assert not ({"depth", "depth_info", "extrinsics", "wrist_depth"} & settings.keys())


def test_fixed_table_shared_by_check_and_motion_with_empty_depth(tmp_path):
    from rua_harness.real.tron2.bridge import _Bridge
    from rua_harness.real.tron2.tabletop import Tabletop
    from unittest.mock import patch

    calibration, packet, _ = _capture_packet()
    frames = _decode_capture(calibration, packet, 30.)
    captures = SimpleNamespace(capture=lambda **kwargs: frames)
    table = Tabletop((.49, .02, -.477), (0., 0., 1.), .4)
    path = tmp_path / 'table.json'
    with patch("rua_harness.real.tron2.tabletop.fit_table", return_value=table) as fit:
        initial = _Bridge(calibration, None, captures, [], False, path)
        initial.capture(include_wrist_depth=False)
        fit.assert_called_once()
    stored = path.read_bytes()
    frames['head'].depth.fill(0)
    with patch("rua_harness.real.tron2.tabletop.fit_table", side_effect=AssertionError("refit")):
        for mode in (False, True):
            bridge = _Bridge(calibration, None, captures, [], mode, path)
            data = bridge.capture(include_wrist_depth=True)
            with ZipFile(BytesIO(data)) as archive:
                meta = json.loads(archive.read("snapshot.json"))
            assert meta["table"]["center_m"] == list(table.center)
            assert meta["table_fit_ns"] == frames["head"].timestamp_ns
            assert "table_error" not in meta
            assert path.read_bytes() == stored
