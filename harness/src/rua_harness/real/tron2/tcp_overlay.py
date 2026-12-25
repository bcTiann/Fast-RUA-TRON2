"""Project TRON2 wrist optics and tool references onto rectified camera frames."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from .calibration import Tron2Calibration
from .replay import Observation


CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
_WRIST_NAMES = CAMERA_NAMES[1:]
_TCP_OFFSETS_MM = (0, 30, 42, 52)
_WRIST_TO_SDK_TCP_M = np.array([-0.0338, 0.0, -0.2125])
# Columns are Fast-RUA tool axes expressed in the OEM wrist axes.
_SDK_FROM_RUA_TOOL = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
_AXIS_LENGTH_M = 0.035
_AXES = ("x", "y", "z")
# The frames and mosaic use RGB channel order.
_AXIS_COLORS = ((255, 80, 75), (85, 245, 120), (91, 161, 255))
_TCP_COLORS = {
    0: (110, 223, 255),
    30: (255, 222, 84),
    42: (153, 255, 135),
    52: (255, 131, 221),
}
_WRIST_COLORS = {"left_wrist": (248, 166, 92), "right_wrist": (193, 155, 255)}
_TEXT_COLOR = (248, 250, 252)
_SHADOW = (20, 24, 28)


def _tool_points(calibration: Tron2Calibration, joints: Mapping[str, float]) -> dict[str, np.ndarray]:
    points = {}
    for side in ("left", "right"):
        spec = calibration.cameras[f"{side}_wrist"]
        try:
            model_joints = {urdf_name: joints[ros_name] for ros_name, urdf_name in spec.ros_to_urdf}
        except KeyError as error:
            raise ValueError(f"{side} tool pose needs measured joint {error.args[0]}") from error
        wrist = calibration.pose_link(spec.parent_link, model_joints)
        rotation = wrist[:3, :3]
        sdk_tcp = wrist[:3, 3] + rotation @ _WRIST_TO_SDK_TCP_M
        for offset in _TCP_OFFSETS_MM:
            points[f"{side}.tcp_{offset}"] = sdk_tcp - (offset / 1000) * rotation[:, 2]
        grasp = points[f"{side}.tcp_42"]
        tool_rotation = rotation @ _SDK_FROM_RUA_TOOL
        for axis, direction in zip(_AXES, tool_rotation.T, strict=True):
            points[f"{side}.tool_{axis}"] = grasp + _AXIS_LENGTH_M * direction
    return points


def _camera_points(
    calibration: Tron2Calibration, view: str, joints: Mapping[str, float],
) -> dict[str, np.ndarray]:
    points = {}
    for wrist in _WRIST_NAMES:
        if wrist == view:
            continue
        pose = calibration.pose_cv(wrist, joints)
        origin = pose[:3, 3]
        points[f"{wrist}.center"] = origin
        for axis, direction in zip(_AXES, pose[:3, :3].T, strict=True):
            points[f"{wrist}.optical_{axis}"] = origin + _AXIS_LENGTH_M * direction
    return points


def _project(
    world: np.ndarray, pose_cv: np.ndarray, k: np.ndarray, width: int, height: int,
) -> dict:
    # Equivalent to Fast-RUA Camera.from_cv(...).project/pixel. Use the OpenCV
    # axes directly because the captured RGB is already rectified.
    x, y, z = pose_cv[:3, :3].T @ (world - pose_cv[:3, 3])
    pixel = None
    visible = False
    if z > 1e-6:
        u = float(k[0, 0] * x / z + k[0, 2])
        v = float(k[1, 1] * y / z + k[1, 2])
        pixel = [u, v]
        visible = -0.5 <= u <= width - 0.5 and -0.5 <= v <= height - 0.5
    return {"base_m": world.tolist(), "pixel_uv": pixel, "camera_z_m": float(z), "visible": visible}


def _pixel(image: np.ndarray, point: dict) -> tuple[int, int] | None:
    if not point["visible"]:
        return None
    height, width = image.shape[:2]
    u, v = (round(value) for value in point["pixel_uv"])
    return min(max(u, 0), width - 1), min(max(v, 0), height - 1)


def _text(
    image: np.ndarray, label: str, position: tuple[int, int], color: tuple[int, int, int], scale: float = 0.43,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = image.shape[:2]
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    x, y = position
    origin = min(max(x, 2), max(2, width - text_width - 2)), min(
        max(y, text_height + 2), max(text_height + 2, height - baseline - 2),
    )
    cv2.putText(image, label, origin, font, scale, _SHADOW, 3, cv2.LINE_AA)
    cv2.putText(image, label, origin, font, scale, color, 1, cv2.LINE_AA)


def _marker(
    image: np.ndarray, pixel: tuple[int, int], color: tuple[int, int, int], label: str,
    text_position: tuple[int, int],
) -> None:
    x, y = text_position
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0][0]
    x = min(max(x, 2), max(2, image.shape[1] - text_width - 2))
    leader = (x + text_width + 2 if x < pixel[0] else x - 2), y - 4
    cv2.line(image, pixel, leader, _SHADOW, 3, cv2.LINE_AA)
    cv2.line(image, pixel, leader, color, 1, cv2.LINE_AA)
    cv2.circle(image, pixel, 4, _SHADOW, 2, cv2.LINE_AA)
    cv2.circle(image, pixel, 3, color, -1, cv2.LINE_AA)
    _text(image, label, (x, y), color)


def _tcp_markers(image: np.ndarray, points: dict, side: str, show_candidates: bool) -> None:
    offsets = _TCP_OFFSETS_MM if show_candidates else (0, 42)
    candidates = []
    for offset in offsets:
        pixel = _pixel(image, points[f"{side}.tcp_{offset}"])
        if pixel is not None:
            candidates.append((pixel, offset))
    if not candidates:
        return

    # Put close projections into separate rows while preserving their order in
    # the picture. In the head view the +30/+42/+52 points often cluster.
    candidates.sort(key=lambda candidate: candidate[0][1])
    label_x = (
        min(pixel[0] for pixel, _ in candidates) - 76 if side == "left"
        else max(pixel[0] for pixel, _ in candidates) + 12
    )
    label_rows = []
    for (x, y), _ in candidates:
        lower = label_rows[-1] + 15 if label_rows else 18
        label_rows.append(max(lower, y + 4))
    overflow = max(0, label_rows[-1] - (image.shape[0] - 8))
    label_side = side[0].upper()
    for (pixel, offset), row in zip(candidates, label_rows, strict=True):
        label = f"{label_side} SDK 0" if offset == 0 else f"{label_side} +{offset}"
        _marker(image, pixel, _TCP_COLORS[offset], label, (label_x, row - overflow))


def _axes(image: np.ndarray, points: dict, origin_key: str, axis_prefix: str) -> None:
    origin = _pixel(image, points[origin_key])
    if origin is None:
        return
    for axis, color in zip(_AXES, _AXIS_COLORS, strict=True):
        end = _pixel(image, points[f"{axis_prefix}_{axis}"])
        if end is not None and end != origin:
            cv2.arrowedLine(image, origin, end, _SHADOW, 3, cv2.LINE_AA, tipLength=0.24)
            cv2.arrowedLine(image, origin, end, color, 1, cv2.LINE_AA, tipLength=0.24)
            _text(image, axis.upper(), (end[0] + 4, end[1] - 3), color)


def _annotate(
    image: np.ndarray, view: str, points: dict, *,
    show_cameras: bool, show_tcp: bool, show_axes: bool, show_candidates: bool,
) -> np.ndarray:
    annotated = image.copy()
    if show_cameras:
        for wrist in _WRIST_NAMES:
            if wrist == view:
                continue
            center = f"{wrist}.center"
            if show_axes:
                _axes(annotated, points, center, f"{wrist}.optical")
            pixel = _pixel(annotated, points[center])
            if pixel is not None:
                label = "LW optical" if wrist == "left_wrist" else "RW optical"
                _marker(annotated, pixel, _WRIST_COLORS[wrist], label, (pixel[0] + 11, pixel[1] - 11))
    if show_tcp:
        for side in ("left", "right"):
            if show_axes:
                _axes(annotated, points, f"{side}.tcp_42", f"{side}.tool")
            _tcp_markers(annotated, points, side, show_candidates)
    _text(annotated, view.replace("_", " "), (9, 20), _TEXT_COLOR, scale=0.59)
    return annotated


def render_tcp_overlay(
    calibration: Tron2Calibration, frames: Mapping[str, Observation],
    *, show_cameras: bool = True, show_tcp: bool = True, show_axes: bool = True,
    show_candidates: bool = True,
) -> tuple[np.ndarray, dict]:
    """Return annotated RGB images side by side and JSON-safe native-pixel projections.

    Tool and optical poses are calculated from each RGB exposure's measured
    joints. Out-of-frame projections retain their native coordinates. Points
    behind the camera or at its optical plane have no pixel coordinates.
    """
    report = {
        "schema_version": 1,
        "base_frame": calibration.base_link,
        "tool_pose_source": "exposure-matched ROS joints and OEM wrist FK",
        "tcp_offsets_mm": list(_TCP_OFFSETS_MM),
        "tcp_offset_note": "+52 mm is a nominal tip-centerline reference.",
        "axis_length_m": _AXIS_LENGTH_M,
        "tool_axes": "Fast-RUA +X forward, +Y closing, +Z right-handed",
        "camera_axes": "OpenCV optical +X right, +Y down, +Z forward",
        "visible_definition": "in frame and in front of camera, occlusion untested",
        "overlays": {
            "cameras": show_cameras, "tcp": show_tcp, "axes": show_axes, "candidates": show_candidates,
        },
        "cameras": {},
    }
    panels = []
    mosaic_x = 0
    for name in CAMERA_NAMES:
        frame = frames[name]
        height, width = frame.rgb.shape[:2]
        pose_cv = calibration.pose_cv(name, frame.joints)
        world_points = _tool_points(calibration, frame.joints)
        world_points.update(_camera_points(calibration, name, frame.joints))
        points = {
            label: _project(point, pose_cv, frame.matrix, width, height)
            for label, point in world_points.items()
        }
        panels.append(_annotate(
            frame.rgb, name, points, show_cameras=show_cameras, show_tcp=show_tcp,
            show_axes=show_axes, show_candidates=show_candidates,
        ))
        report["cameras"][name] = {
            "frame_id": frame.frame_id,
            "image_size": [width, height],
            "mosaic_offset_px": [mosaic_x, 0],
            "image_timestamp_ns": frame.timestamp_ns,
            "joint_timestamp_ns": frame.joint_timestamp_ns,
            "joint_skew_ms": frame.joint_skew_ms,
            "rectified_intrinsics": frame.matrix.tolist(),
            "camera_in_base_cv": pose_cv.tolist(),
            "joints_rad": {label: float(value) for label, value in frame.joints.items()},
            "points": points,
        }
        mosaic_x += width

    mosaic = np.zeros((max(panel.shape[0] for panel in panels), mosaic_x, 3), dtype=np.uint8)
    for panel, camera in zip(panels, report["cameras"].values(), strict=True):
        x, y = camera["mosaic_offset_px"]
        height, width = panel.shape[:2]
        mosaic[y:y + height, x:x + width] = panel
    return mosaic, report
