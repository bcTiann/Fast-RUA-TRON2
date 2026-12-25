"""Load the measured TRON2 camera bundle and compute poses from ROS joint samples."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

_FRAME_CONVENTION = (
    "T_parent_camera_cv maps OpenCV optical frame (+x right, +y down, +z forward)"
    " to parent_link in meters"
)
_CONFIGS = {
    "head": ("head_config.json", None, "top_color_optical_frame"),
    "left_wrist": ("wrist_left_config.json", "left", "left_color_optical_frame"),
    "right_wrist": ("wrist_config.json", "right", "right_color_optical_frame"),
}


@dataclass(frozen=True)
class CalibratedCamera:
    matrix: np.ndarray
    distortion: np.ndarray
    size: tuple[int, int]
    parent_link: str
    optical_frame: str
    frame_id: str
    mount_cv: np.ndarray
    ros_to_urdf: tuple[tuple[str, str], ...]
    joint_compensation: tuple[str, float] | None


def _file_record(path: Path, content: bytes) -> dict[str, str]:
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}


def _json_file(path: Path) -> tuple[dict, dict[str, str]]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return doc, _file_record(path, raw)


def _calibration_fk(path: Path) -> tuple[ModuleType, dict[str, str]]:
    """Load the selected checkout's existing FK helpers without leaving import paths modified."""
    raw = path.read_bytes()
    module = ModuleType("_rua_tron2_calibration_fk")
    module.__file__ = str(path)
    parent = str(path.parent)
    added = parent not in sys.path
    prev_dont_write = sys.dont_write_bytecode
    if added:
        sys.path.insert(0, parent)
    sys.dont_write_bytecode = True
    try:
        # Execute the known calibration module without writing bytecode to its checkout.
        exec(compile(raw, str(path), "exec"), module.__dict__)
    finally:
        sys.dont_write_bytecode = prev_dont_write
        if added and parent in sys.path:
            sys.path.remove(parent)
    return module, _file_record(path, raw)


def _matrix(value, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must have shape {shape} and finite values")
    array.setflags(write=False)
    return array


class Tron2Calibration:
    """Read an exported bundle and use its original calibration checkout for FK."""

    def __init__(self, bundle: Path, calibration_root: Path):
        bundle = Path(bundle).expanduser().resolve(strict=True)
        config_dir = Path(calibration_root).expanduser().resolve(strict=True) / "sp_vision"
        doc, bundle_record = _json_file(bundle)
        if doc.get("schema_version") != 1 or doc.get("frame_convention") != _FRAME_CONVENTION:
            raise ValueError(f"Unsupported TRON2 camera calibration format in {bundle}")
        if not isinstance(doc.get("robot_accid"), str) or not doc["robot_accid"]:
            raise ValueError(f"No robot identity in {bundle}")
        entries = doc.get("cameras")
        if not isinstance(entries, dict) or not _CONFIGS.keys() <= entries.keys():
            raise ValueError(f"Head and both wrist calibrations are required in {bundle}")

        fk, fk_source = _calibration_fk(config_dir / "calibration.py")
        self.cameras: dict[str, CalibratedCamera] = {}
        sources = {}
        self.base_link = None
        urdf = None

        for name, (filename, side, frame_id) in _CONFIGS.items():
            path = config_dir / "configs" / filename
            config, config_record = _json_file(path)
            try:
                robot = config["robot"]
                model_path = (path.parent / robot["urdf"]).resolve(strict=True)
                camera, records = self._camera(bundle.parent, name, entries[name], robot, side, frame_id)
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Incomplete {name} calibration in {bundle} or {path}") from exc
            if urdf is None:
                urdf, self.base_link = model_path, robot["base_link"]
            elif (model_path, robot["base_link"]) != (urdf, self.base_link):
                raise ValueError("The head and wrist profiles must use the same URDF and base frame")
            self.cameras[name] = camera
            sources[name] = {"config": config_record, **records}

        self._model = fk.UrdfKinematics(urdf)
        self.provenance = {
            "robot_accid": doc["robot_accid"],
            "bundle": bundle_record,
            "urdf": _file_record(urdf, urdf.read_bytes()),
            "fk_source": fk_source,
            "cameras": sources,
        }

    @staticmethod
    def _camera(directory, name, entry, robot, side, frame_id):
        intrinsics, intr_record = _json_file((directory / entry["intrinsics_file"]).resolve(strict=True))
        extrinsics, ext_record = _json_file((directory / entry["extrinsics_file"]).resolve(strict=True))
        if any(item.get("passed") is not True for item in (entry["metrics"], intrinsics, extrinsics)):
            raise ValueError(f"The measured {name} calibration has not passed")
        parent = robot["pitch_link"] if side is None else robot["mount_link"]
        if entry["parent_link"] != parent:
            raise ValueError(f"The {name} calibration mount differs from its FK profile")

        size = entry["image_size"]
        if (type(size) is not list or len(size) != 2 or
                any(type(value) is not int or value <= 0 for value in size)):
            raise ValueError(f"Invalid image size in the {name} calibration")
        matrix = _matrix(entry["camera_matrix"], (3, 3), f"{name} intrinsics")
        distortion = np.asarray(entry["distortion"], dtype=np.float64).reshape(-1)
        if (min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.allclose(matrix[2], [0, 0, 1]) or
                len(distortion) not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()):
            raise ValueError(f"Invalid OpenCV intrinsics or distortion in the {name} calibration")
        if (intrinsics["image_size"] != size or
                not np.array_equal(intrinsics["camera_matrix"], matrix) or
                not np.array_equal(np.asarray(intrinsics["distortion"]).reshape(-1), distortion)):
            raise ValueError(f"The {name} bundle disagrees with its measured intrinsics")
        distortion.setflags(write=False)

        mount = _matrix(entry["T_parent_camera_cv"], (4, 4), f"{name} mount")
        rotation = mount[:3, :3]
        if (not np.allclose(mount[3], [0, 0, 0, 1]) or
                not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or
                not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-7)):
            raise ValueError(f"The {name} camera mount is not a rigid transform")
        if side is None:
            expected_kind = "sp_vision_pitch_camera_extrinsics"
            expected_mount = extrinsics["T_pitch_camera"]
            names = robot["head_joint_names"]
            joint_pairs = tuple((joint, joint) for joint in names)
            compensation = None
            if (len(names) != 2 or len(set(names)) != 2 or
                    extrinsics["pitch_link"] != parent or extrinsics["head_joint_names"] != names or
                    entry["joint_compensation"] is not None):
                raise ValueError("The head extrinsics disagree with their FK profile")
        else:
            expected_kind = f"sp_vision_{side}_wrist_extrinsics"
            expected_mount = extrinsics["T_wrist_roll_camera"]
            ros_names = robot["ros2_joint_names"][side]
            urdf_names = robot["arm_joint_names"][side]
            joint_pairs = tuple(zip(ros_names, urdf_names, strict=True))
            correction = entry.get("joint_compensation")
            if correction != extrinsics.get("joint_compensation"):
                raise ValueError(f"The {name} bundle and extrinsics disagree on joint compensation")
            if correction is None:
                compensation = None
            else:
                joint = correction["joint_name"]
                offset = float(correction["offset_rad"])
                if joint not in urdf_names or not np.isfinite(offset):
                    raise ValueError(f"The {name} joint compensation disagrees with the FK profile")
                compensation = (joint, offset)
            if (len(set(ros_names)) != 7 or len(set(urdf_names)) != 7 or
                    extrinsics["mount_link"] != parent or extrinsics["camera_frame"] != robot["camera_frame"] or
                    intrinsics["camera_frame"] != robot["camera_frame"]):
                raise ValueError(f"The {name} extrinsics disagree with the FK profile")
        if extrinsics.get("kind") != expected_kind or not np.array_equal(expected_mount, mount):
            raise ValueError(f"The {name} bundle disagrees with its measured extrinsics")

        camera = CalibratedCamera(matrix, distortion, tuple(size), parent, robot["camera_frame"],
                                  frame_id, mount, joint_pairs, compensation)
        records = {"intrinsics": intr_record, "extrinsics": ext_record}
        return camera, records

    def pose_link(self, link: str, model_joints: Mapping[str, float]) -> np.ndarray:
        """Return a URDF link pose in base_Link using joint names in the model."""
        return self._model.matrix(self.base_link, link, model_joints)

    def pose_cv(self, name: str, joints: Mapping[str, float]) -> np.ndarray:
        """Return T_base_camera for the OpenCV camera frame using named ROS joint positions."""
        camera = self.cameras[name]
        positions = {}
        for ros_joint, urdf_joint in camera.ros_to_urdf:
            if ros_joint not in joints:
                raise ValueError(f"{name} joint sample is missing {ros_joint}")
            position = float(joints[ros_joint])
            if not np.isfinite(position):
                raise ValueError(f"{name} joint {ros_joint} is not finite")
            positions[urdf_joint] = position
        if camera.joint_compensation is not None:
            joint, offset = camera.joint_compensation
            positions[joint] += offset
        return self.pose_link(camera.parent_link, positions) @ camera.mount_cv
