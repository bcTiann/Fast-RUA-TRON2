"""Load calibrated TRON2 observations from saved files without opening a device."""

from __future__ import annotations

import json
from math import isfinite
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


# The capture adapter and calibration profiles default to these pairing limits.
_MAX_RGB_DEPTH_SKEW_MS = 100.0
_MAX_JOINT_SKEW_MS = 100.0
_WRIST_DEPTH_FRAMES = {
    "left_wrist": "left_depth_optical_frame",
    "right_wrist": "right_depth_optical_frame",
}


@dataclass(frozen=True)
class NativeDepth:
    """Unresampled rectified depth with the optical transform into color coordinates."""

    depth_mm: np.ndarray
    matrix: np.ndarray
    rotation_to_color: np.ndarray
    translation_to_color_m: np.ndarray
    frame_id: str

    def align_to(self, color_matrix: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
        return align_depth_to_color(
            self.depth_mm, color_matrix, output_size, self.matrix,
            self.rotation_to_color, self.translation_to_color_m,
        )


@dataclass(frozen=True)
class Observation:
    """Rectified optical RGB, aligned optical-axis depth in metres, and measured joints in radians."""

    rgb: np.ndarray
    depth: np.ndarray | None
    joints: dict[str, float]
    matrix: np.ndarray
    timestamp_ns: int
    frame_id: str
    joint_skew_ms: float | None = None
    rgb_depth_skew_ms: float | None = None
    joint_timestamp_ns: int | None = None
    depth_timestamp_ns: int | None = None
    native_depth: NativeDepth | None = None


def _camera_matrix(matrix) -> np.ndarray:
    k = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("Expected a finite pinhole camera matrix with positive focal lengths")
    return k


def _distortion(coefficients) -> np.ndarray | None:
    if coefficients is None:
        return None
    values = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if not values.size:
        return None
    if values.size not in (4, 5, 8, 12, 14) or not np.isfinite(values).all():
        raise ValueError("Expected finite OpenCV pinhole distortion coefficients")
    return values


def _rectify_rgb(rgb: np.ndarray, matrix: np.ndarray, distortion) -> np.ndarray:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H×W×3 uint8 RGB image")
    dist = _distortion(distortion)
    if dist is None or not dist.any():
        return rgb
    return cv2.undistort(rgb, matrix, dist, newCameraMatrix=matrix)


def align_head_rgbd(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    matrix,
    distortion,
    depth_matrix,
    depth_to_color_rotation,
    depth_to_color_translation_m,
    *,
    depth_distortion=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rectify RGB and project depth into the same pinhole pixels and color optical frame."""
    k = _camera_matrix(matrix)
    rectified = _rectify_rgb(rgb, k, distortion)
    height, width = rectified.shape[:2]
    aligned = align_depth_to_color(
        depth_mm, k, (width, height), depth_matrix,
        depth_to_color_rotation, depth_to_color_translation_m, depth_distortion=depth_distortion,
    )
    return rectified, aligned


def align_depth_to_color(
    depth_mm: np.ndarray,
    matrix,
    output_size: tuple[int, int],
    depth_matrix,
    depth_to_color_rotation,
    depth_to_color_translation_m,
    *,
    depth_distortion=None,
) -> np.ndarray:
    """Resample into calibrated rectified color pixels with a nearest-surface Z buffer.

    Pass a 3×3 rotation mapping depth to color coordinates and a translation in metres.
    The result is color-frame Z in metres, with zero for missing depth.
    """
    k = _camera_matrix(matrix)
    kd = _camera_matrix(depth_matrix)
    rotation = np.asarray(depth_to_color_rotation, dtype=np.float64).reshape(3, 3)
    translation = np.asarray(depth_to_color_translation_m, dtype=np.float64).reshape(3)
    if (not np.isfinite(translation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError("Expected a rigid depth-to-color transform")
    if depth_mm.ndim != 2 or depth_mm.dtype.kind != "u" or depth_mm.dtype.itemsize != 2:
        raise ValueError("Expected an unsigned 16-bit depth image in millimetres")

    width, height = output_size
    zbuffer = np.full(height * width, np.inf, dtype=np.float32)
    # Same validity range as the TRON2 calibration adapter, including its no-return sentinel.
    ys, xs = np.nonzero((depth_mm > 0) & (depth_mm < 10_000))
    if xs.size:
        pixels = np.column_stack((xs, ys)).astype(np.float64)
        rays = cv2.undistortPoints(pixels, kd, _distortion(depth_distortion)).reshape(-1, 2)
        z = depth_mm[ys, xs].astype(np.float64) * 0.001
        points = np.column_stack((rays * z[:, None], z)) @ rotation.T + translation
        points = points[points[:, 2] > 0]
        if points.size:
            uv = points[:, :2] / points[:, 2:3]
            rounded = np.rint(uv @ k[:2, :2].T + k[:2, 2])
            inside = (
                (rounded[:, 0] >= 0) & (rounded[:, 0] < width)
                & (rounded[:, 1] >= 0) & (rounded[:, 1] < height)
            )
            x, y = rounded[inside].astype(np.intp).T
            np.minimum.at(zbuffer, y * width + x, points[inside, 2])
    zbuffer[~np.isfinite(zbuffer)] = 0
    return zbuffer.reshape(height, width)


def _read_rgb(contents: bytes, size) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("Could not decode saved RGB image")
    if tuple(bgr.shape[:2][::-1]) != tuple(size):
        raise ValueError(f"RGB size {bgr.shape[1]}×{bgr.shape[0]} differs from the calibrated size {tuple(size)}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_depth(contents: bytes, info: dict) -> np.ndarray:
    width, height, step = (int(info[key]) for key in ("width", "height", "step"))
    if (info["encoding"] != "16UC1" or min(width, height) <= 0
            or step < width * 2 or len(contents) != height * step):
        raise ValueError("Saved raw depth does not match its 16UC1 dimensions and row stride")
    dtype = ">u2" if info["is_bigendian"] else "<u2"
    return np.ndarray((height, width), dtype=dtype, buffer=contents, strides=(step, 2))


def _joints(values: dict) -> dict[str, float]:
    if not isinstance(values, dict) or not values:
        raise ValueError("Capture has no named joint feedback")
    positions = {name: float(value) for name, value in values.items()}
    if not np.isfinite(list(positions.values())).all():
        raise ValueError("Capture has nonfinite joint feedback")
    return positions


def _stamp(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Capture has no valid camera timestamp in nanoseconds")
    return value


def rectified_depth_geometry(info: dict, extrinsics: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return rectified depth K and its optical transform to color from the ROS camera metadata."""
    # The snapshot stores image_rect_raw. CameraInfo.P is the pinhole matrix for those pixels.
    projection = np.asarray(info["p"], dtype=np.float64).reshape(3, 4)
    if not np.allclose(projection[:, 3], 0):
        raise ValueError("Unsupported translated projection in rectified depth CameraInfo")
    depth_r = np.asarray(info["r"], dtype=np.float64).reshape(3, 3)
    rotation = np.asarray(extrinsics["rotation_column_major"], dtype=np.float64).reshape(3, 3, order="F")
    translation = np.asarray(extrinsics["translation_m"], dtype=np.float64).reshape(3)
    return projection[:, :3], rotation @ depth_r.T, translation


def _validate_skew(value: float, limit: float, label: str) -> float:
    skew = float(value)
    if not isfinite(skew) or not 0 <= skew <= limit:
        raise ValueError(f"{label} skew {skew:g} ms exceeds the capture limit of {limit:g} ms")
    return skew


def load_head_snapshot(path: str | Path, matrix, distortion, size) -> Observation:
    """Read a saved TRON2 snapshot ZIP using the head color calibration at its saved resolution."""
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        color, depth_meta, info = (metadata[key] for key in ("color", "depth", "depth_info"))
        rgb_stamp = _stamp(color["stamp_ns"])
        depth_stamp = _stamp(depth_meta["stamp_ns"])
        rgb_depth_skew = _validate_skew(
            abs(rgb_stamp - depth_stamp) / 1_000_000, _MAX_RGB_DEPTH_SKEW_MS, "RGB/depth",
        )
        joint_skew = _validate_skew(metadata["joint_skew_ms"], _MAX_JOINT_SKEW_MS, "RGB/joint")
        if any(info[key] != depth_meta[key] for key in ("width", "height", "frame_id")):
            raise ValueError("Depth CameraInfo does not match the raw depth image")
        rgb = _read_rgb(archive.read("color.jpg"), size)
        depth = _read_depth(archive.read("depth.raw"), depth_meta)
    k = _camera_matrix(matrix)
    geometry = rectified_depth_geometry(info, metadata["depth_to_color"])
    rgb, aligned = align_head_rgbd(rgb, depth, k, distortion, *geometry)
    return Observation(
        rgb, aligned, _joints(metadata["joints"]), k, rgb_stamp, color["frame_id"], joint_skew, rgb_depth_skew,
        depth_timestamp_ns=depth_stamp,
    )


def load_wrist_view(path: str | Path, matrix, distortion, size) -> Observation:
    """Read a wrist capture's RGB image and the named joints paired with that acquisition."""
    view = Path(path)
    record = json.loads((view / "frame.json").read_text(encoding="utf-8"))
    sync = record["sensor_sync"]
    rgb_stamp = _stamp(sync["image_stamp_ns"])
    joint_stamp = _stamp(sync["joint_stamp_ns"])
    joint_skew = _validate_skew(abs(rgb_stamp - joint_stamp) / 1_000_000, _MAX_JOINT_SKEW_MS, "RGB/joint")
    k = _camera_matrix(matrix)
    rgb = _rectify_rgb(_read_rgb((view / "color.png").read_bytes(), size), k, distortion)
    return Observation(
        rgb, None, _joints(sync["joints"]), k, rgb_stamp, sync["frame_id"],
        joint_skew, joint_timestamp_ns=joint_stamp,
    )
