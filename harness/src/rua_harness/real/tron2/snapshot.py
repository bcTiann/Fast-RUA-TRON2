"""Portable rectified RGB, head depth, optional native wrist depth and joint feedback."""

from __future__ import annotations

from io import BytesIO
import json
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .calibration import CalibratedCamera, Tron2Calibration
from .replay import NativeDepth, Observation, _WRIST_DEPTH_FRAMES, _joints, _read_rgb, _stamp


_NAMES = ("head", "left_wrist", "right_wrist")
_SNAPSHOT_FILES = {"snapshot.json", "head_depth.npz", *(f"{name}.png" for name in _NAMES)}
_WRIST_DEPTH_FILES = {f"{name}_depth.npz" for name in _WRIST_DEPTH_FRAMES}
_WRIST_DEPTH_HEADER = "X-TRON2-Wrist-Depth"


def _check_sync(image_stamp: int, source_stamp: int | None, skew: float | None) -> None:
    if skew is not None and (not isfinite(skew) or skew < 0):
        raise ValueError("TRON2 snapshot has an invalid timestamp skew")
    if source_stamp is not None:
        expected = abs(image_stamp - _stamp(source_stamp)) / 1_000_000
        if skew is None or not isclose(skew, expected, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("TRON2 snapshot timestamp and skew disagree")


def _frame_record(name: str, spec: CalibratedCamera, frame: Observation, *, native_only=False) -> dict:
    width, height = spec.size
    if frame.frame_id != spec.frame_id:
        raise ValueError(f"{name} snapshot optical frame differs from its calibration")
    if frame.rgb.dtype != np.uint8 or frame.rgb.shape != (height, width, 3):
        raise ValueError(f"{name} snapshot RGB dimensions differ from its calibration")
    if frame.matrix.shape != (3, 3) or not np.allclose(frame.matrix, spec.matrix, atol=1e-8, rtol=0):
        raise ValueError(f"{name} snapshot matrix differs from its rectified calibration")
    depth = frame.depth
    native_depth = frame.native_depth
    if depth is not None and (
        depth.dtype != np.float32 or depth.shape != (height, width)
        or not np.isfinite(depth).all() or np.any(depth < 0)
    ):
        raise ValueError(f"{name} depth must match calibrated color size and contain finite metres")
    if name == "head" and depth is None:
        raise ValueError("Head depth is required")
    if name != "head" and native_depth is None and (
        depth is not None or frame.depth_timestamp_ns is not None or frame.rgb_depth_skew_ms is not None
    ):
        raise ValueError(f"{name} depth needs its native image and calibration")
    joints = _joints(frame.joints)
    if any(ros_name not in joints for ros_name, _ in spec.ros_to_urdf):
        raise ValueError(f"{name} snapshot is missing a joint required for camera calibration")
    image_stamp = _stamp(frame.timestamp_ns)
    _check_sync(image_stamp, frame.joint_timestamp_ns, frame.joint_skew_ms)
    _check_sync(image_stamp, frame.depth_timestamp_ns, frame.rgb_depth_skew_ms)
    record = {
        "frame_id": frame.frame_id,
        "matrix": frame.matrix.tolist(),
        "timestamp_ns": image_stamp,
        "joint_timestamp_ns": frame.joint_timestamp_ns,
        "depth_timestamp_ns": frame.depth_timestamp_ns,
        "joint_skew_ms": frame.joint_skew_ms,
        "rgb_depth_skew_ms": frame.rgb_depth_skew_ms,
        "joints_rad": joints,
    }
    if native_depth is not None:
        if (native_depth.frame_id != _WRIST_DEPTH_FRAMES.get(name)
                or (depth is None and not native_only) or frame.depth_timestamp_ns is None):
            raise ValueError(f"{name} has inconsistent native depth or timestamps")
        raw = native_depth.depth_mm
        if raw.dtype.kind != "u" or raw.dtype.itemsize != 2 or raw.ndim != 2 or min(raw.shape) <= 0:
            raise ValueError(f"{name} native depth must be a nonempty uint16 image")
        record["native_depth"] = {
            "frame_id": native_depth.frame_id,
            "size": list(raw.shape[::-1]),
            "matrix": native_depth.matrix.tolist(),
            "rotation_to_color": native_depth.rotation_to_color.tolist(),
            "translation_to_color_m": native_depth.translation_to_color_m.tolist(),
        }
    return record


def _snapshot_metadata(calibration: Tron2Calibration, frames: dict[str, Observation], *, native_only=False):
    cameras = {name: _frame_record(name, calibration.cameras[name], frames[name], native_only=native_only)
               for name in _NAMES}
    metadata = {
        "schema_version": 2 if any("native_depth" in record for record in cameras.values()) else 1,
        "robot_accid": calibration.provenance["robot_accid"],
        "calibration_sha256": calibration.provenance["bundle"]["sha256"],
        "cameras": cameras,
    }
    return metadata


def _snapshot_members(calibration: Tron2Calibration, frames: dict[str, Observation]):
    metadata = _snapshot_metadata(calibration, frames)
    for name in _NAMES:
        image = BytesIO()
        Image.fromarray(frames[name].rgb).save(image, format="PNG")
        yield f"{name}.png", image.getvalue()
    head_depth = BytesIO()
    np.savez_compressed(head_depth, depth_m=frames["head"].depth)
    yield "head_depth.npz", head_depth.getvalue()
    for name in _WRIST_DEPTH_FRAMES:
        native_depth = frames[name].native_depth
        if native_depth is not None:
            raw = BytesIO()
            np.savez_compressed(raw, depth_mm=native_depth.depth_mm)
            yield f"{name}_depth.npz", raw.getvalue()
    yield "snapshot.json", (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode("utf-8")


def save_snapshot(path: Path, calibration: Tron2Calibration, frames: dict[str, Observation]) -> Path:
    """Publish one complete snapshot directory for replay."""
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"TRON2 snapshot already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tron2-snapshot-", dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        staged.mkdir()
        for name, data in _snapshot_members(calibration, frames):
            (staged / name).write_bytes(data)
        staged.rename(destination)
    return destination


def load_snapshot(calibration: Tron2Calibration, path: Path) -> dict[str, Observation]:
    """Restore a snapshot after checking its identity, calibration and per-camera arrays."""
    directory = Path(path).expanduser()
    metadata = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
    return _frames(calibration, metadata, directory=directory)


def _frames(calibration, metadata, *, directory=None, arrays=None):
    """Shared calibration, alignment and frame checks for live and archived input."""
    def array(name, field):
        if arrays is not None:
            return arrays[name]
        with np.load(directory / name, allow_pickle=False) as archive:
            return archive[field]

    def present(name):
        return name in arrays if arrays is not None else (directory / name).is_file()

    if not isinstance(metadata, dict) or metadata.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported TRON2 snapshot format")
    if (metadata.get("robot_accid") != calibration.provenance["robot_accid"]
            or metadata.get("calibration_sha256") != calibration.provenance["bundle"]["sha256"]):
        raise ValueError("TRON2 snapshot robot identity or calibration bundle hash differs")
    frames = {}
    try:
        head_depth = array("head_depth.npz", "depth_m")
        for name in _NAMES:
            camera = calibration.cameras[name]
            record = metadata["cameras"][name]
            depth = head_depth if name == "head" else None
            native_depth = None
            if name in _WRIST_DEPTH_FRAMES:
                raw_path = f"{name}_depth.npz"
                raw_record = record.get("native_depth")
                if raw_record is not None:
                    if metadata["schema_version"] != 2 or not present(raw_path):
                        raise ValueError(f"{name} native depth metadata has no matching file")
                    raw = array(raw_path, "depth_mm")
                    if raw.ndim != 2 or list(raw.shape[::-1]) != raw_record["size"]:
                        raise ValueError(f"{name} native depth dimensions differ from its metadata")
                    native_depth = NativeDepth(
                        raw, np.asarray(raw_record["matrix"], dtype=np.float64),
                        np.asarray(raw_record["rotation_to_color"], dtype=np.float64),
                        np.asarray(raw_record["translation_to_color_m"], dtype=np.float64),
                        raw_record["frame_id"],
                    )
                    depth = native_depth.align_to(camera.matrix, camera.size)
                elif present(raw_path):
                    raise ValueError(f"{name} native depth file has no matching metadata")
            frame = Observation(
                arrays[f"{name}.png"] if arrays is not None else
                _read_rgb((directory / f"{name}.png").read_bytes(), camera.size),
                depth,
                _joints(record["joints_rad"]),
                np.asarray(record["matrix"], dtype=np.float64),
                record["timestamp_ns"],
                record["frame_id"],
                record["joint_skew_ms"],
                record["rgb_depth_skew_ms"],
                joint_timestamp_ns=record["joint_timestamp_ns"],
                depth_timestamp_ns=record["depth_timestamp_ns"],
                native_depth=native_depth,
            )
            _frame_record(name, camera, frame)
            frames[name] = frame
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Incomplete TRON2 snapshot: {directory}") from exc
    return frames
