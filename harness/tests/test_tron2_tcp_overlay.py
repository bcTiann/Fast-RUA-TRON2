"""Offline checks for the measured TRON2 camera and TCP overlays."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rua_harness.real.tron2.calibration import Tron2Calibration
from rua_harness.real.tron2.replay import Observation
from rua_harness.real.tron2.snapshot import load_snapshot
from rua_harness.real.tron2.tcp_overlay import render_tcp_overlay


_CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
_MATRIX = np.array([[120.0, 0.0, 90.0], [0.0, 130.0, 70.0], [0.0, 0.0, 1.0]])
_SIZE = (180, 140)
_HEAD_ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_WRIST_ROTATION = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
_REFERENCE_SNAPSHOT = "snapshot-20261211T085856.701058Z"


def _transform(rotation, xyz):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = xyz
    return transform


class _CalibrationFixture:
    """A small analytic rig whose named joint changes have observable effects."""

    base_link = "base_Link"

    def __init__(self):
        self.cameras = {
            name: SimpleNamespace(frame_id=name, matrix=_MATRIX, size=_SIZE)
            for name in _CAMERA_NAMES
        }
        for side in ("left", "right"):
            camera = self.cameras[f"{side}_wrist"]
            camera.parent_link = f"wrist_roll_{side[0].upper()}_Link"
            camera.ros_to_urdf = ((f"{side}_sample", f"{side}_model"),)
            camera.joint_compensation = None

    def pose_cv(self, name, joints):
        if name == "head":
            return _transform(_HEAD_ROTATION, (0.05 + joints["head_sample"], -0.03, 0.01))
        if name == "left_wrist":
            return _transform(np.eye(3), (-0.14 + joints["left_sample"], -0.05, 0.35))
        return _transform(np.eye(3), (0.12 + joints["right_sample"], 0.02, 1.35))

    def pose_link(self, link, joints):
        if link == self.cameras["left_wrist"].parent_link:
            return _transform(_WRIST_ROTATION, (0.3 + joints["left_model"], 0.02, 0.9))
        if link == self.cameras["right_wrist"].parent_link:
            return _transform(_WRIST_ROTATION, (0.36 + joints["right_model"], -0.12, 0.9))
        raise AssertionError(f"Unexpected wrist link {link}")


def _frames():
    width, height = _SIZE
    frames = {}
    for index, name in enumerate(_CAMERA_NAMES):
        timestamp = 100_000_000 + index * 10_000_000
        frames[name] = Observation(
            rgb=np.full((height, width, 3), 25 + index, dtype=np.uint8),
            depth=None,
            joints={
                "head_sample": 0.01 * index,
                "left_sample": 0.02 * index,
                "right_sample": -0.02 * index,
            },
            matrix=_MATRIX.copy(),
            timestamp_ns=timestamp,
            frame_id=name,
            joint_skew_ms=1.0,
            joint_timestamp_ns=timestamp - 1_000_000,
        )
    return frames


def test_tcp_projection_uses_local_tool_axis_and_each_images_named_joints():
    frames = _frames()
    calibration = _CalibrationFixture()

    _, report = render_tcp_overlay(calibration, frames)
    cameras = report["cameras"]

    assert tuple(cameras) == _CAMERA_NAMES
    head = cameras["head"]
    points = head["points"]
    for offset in (0, 30, 42, 52):
        point = points[f"left.tcp_{offset}"]
        position = [0.0875 - offset / 1000, 0.02, 0.9338]
        np.testing.assert_allclose(point["base_m"], position, rtol=0, atol=1e-12)
        # In the head's OpenCV frame (+Z forward), X is world +Y and Y is world -X.
        optical_depth = 0.9238
        expected_pixel = [
            90 + 120 * (position[1] + 0.03) / optical_depth,
            70 + 130 * (0.05 - position[0]) / optical_depth,
        ]
        assert point["visible"]
        np.testing.assert_allclose(point["pixel_uv"], expected_pixel)
        assert point["camera_z_m"] == pytest.approx(optical_depth)

    grasp = np.asarray(points["left.tcp_42"]["base_m"])
    for axis, expect in (
        ("x", [-0.035, 0.0, 0.0]),
        ("y", [0.0, 0.035, 0.0]),
        ("z", [0.0, 0.0, -0.035]),
    ):
        endpoint = np.asarray(points[f"left.tool_{axis}"]["base_m"])
        np.testing.assert_allclose(endpoint - grasp, expect, rtol=0, atol=1e-12)

    for name, frame in frames.items():
        report_for_view = cameras[name]
        assert report_for_view["image_timestamp_ns"] == frame.timestamp_ns
        assert report_for_view["joint_timestamp_ns"] == frame.joint_timestamp_ns
        assert report_for_view["joint_skew_ms"] == frame.joint_skew_ms
        assert report_for_view["joints_rad"] == frame.joints
        point = report_for_view["points"]["left.tcp_42"]
        assert point["base_m"][0] == pytest.approx(0.0455 + frame.joints["left_sample"])
        if name != "right_wrist":
            right_camera = report_for_view["points"]["right_wrist.center"]
            assert right_camera["base_m"][0] == pytest.approx(0.12 + frame.joints["right_sample"])
        else:
            assert "right_wrist.center" not in report_for_view["points"]


def test_rgb_only_render_preserves_inputs_and_rejects_offscreen_points():
    frames = _frames()
    frames["head"].joints["left_sample"] = 3.0
    originals = [frame.rgb.copy() for frame in frames.values()]

    mosaic, report = render_tcp_overlay(_CalibrationFixture(), frames)
    hidden_mosaic, hidden_report = render_tcp_overlay(
        _CalibrationFixture(), frames, show_cameras=False, show_tcp=False, show_axes=False
    )

    width, height = _SIZE
    assert mosaic.shape == (height, width * len(_CAMERA_NAMES), 3)
    assert mosaic.dtype == np.uint8
    assert report["cameras"] == hidden_report["cameras"]
    assert np.any(mosaic != hidden_mosaic)
    for original, frame in zip(originals, frames.values(), strict=True):
        np.testing.assert_array_equal(original, frame.rgb)

    offscreen = report["cameras"]["head"]["points"]["left.tcp_42"]
    assert offscreen["camera_z_m"] > 0
    assert not offscreen["visible"]
    assert offscreen["pixel_uv"][1] < 0
    behind = report["cameras"]["right_wrist"]["points"]["left.tcp_42"]
    assert behind["camera_z_m"] < 0
    assert not behind["visible"]
    assert behind["pixel_uv"] is None


def test_saved_tron2_rgbd_snapshot_replays_with_its_measured_calibration():
    default_root = Path.home() / "tron2_camera_calibration"
    calibration_root = Path(os.environ.get("CAPX_TRON2_TEST_CALIBRATION_ROOT", default_root))
    bundle = calibration_root / "sp_vision/data/final_calibration_20261209/calibration_bundle.json"
    checkout = Path(__file__).resolve().parents[2]
    default_snapshot = checkout / "output/fast_rua/calibration-check" / _REFERENCE_SNAPSHOT
    snapshot = Path(os.environ.get("CAPX_TRON2_TEST_TCP_OVERLAY_SNAPSHOT", default_snapshot))
    if not bundle.is_file() or not (snapshot / "snapshot.json").is_file():
        pytest.skip("The optional measured TRON2 calibration and snapshot are not installed")

    calibration = Tron2Calibration(bundle, calibration_root)
    frames = load_snapshot(calibration, snapshot)
    mosaic, report = render_tcp_overlay(calibration, frames)

    assert mosaic.shape[1] == sum(frame.rgb.shape[1] for frame in frames.values())
    assert set(report["cameras"]) == set(_CAMERA_NAMES)
    head = report["cameras"]["head"]["points"]
    for side in ("left", "right"):
        sdk = np.array(head[f"{side}.tcp_0"]["base_m"])
        grasp = np.array(head[f"{side}.tcp_42"]["base_m"])
        assert np.linalg.norm(grasp - sdk) == pytest.approx(0.042)
    if snapshot.name == _REFERENCE_SNAPSHOT:
        # Golden pixels independently calculated from the archived image poses.
        assert head["left.tcp_42"]["pixel_uv"] == pytest.approx((261.9354, 244.5417), abs=0.1)
        assert head["right.tcp_42"]["pixel_uv"] == pytest.approx((511.9435, 293.1577), abs=0.1)
        assert not report["cameras"]["left_wrist"]["points"]["right.tcp_42"]["visible"]
        assert not report["cameras"]["right_wrist"]["points"]["left.tcp_42"]["visible"]
