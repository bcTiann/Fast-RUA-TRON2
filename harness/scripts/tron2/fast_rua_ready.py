# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy==1.26.4", "websocket-client==1.9.2"]
# ///
"""Move TRON2 from its parked startup pose to the Fast-RUA arm pose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from websocket import WebSocketException

# Use only the SDK transport, without importing the simulator integrations.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "harness/src"))
from rua_harness.real.tron2.official_client import FAST_RUA_READY_Q14, Tron2OfficialClient  # noqa: E402

LEFT = slice(0, 7)
RIGHT = slice(7, 14)
PARK_RAD = np.deg2rad(
    [0, 0, 85, 0, 0, 0, 0, 0, 0, -85, 0, 0, 0, 0]
)
LEFT_RAISED_RAD = PARK_RAD[LEFT].copy()
LEFT_RAISED_RAD[0] = np.deg2rad(-35)
# Comparison tolerance for identifying the startup path and verifying feedback.
POSE_TOLERANCE_RAD = np.deg2rad(1.0)


def near(measured: np.ndarray, target: np.ndarray) -> bool:
    return bool(np.max(np.abs(measured - target)) <= POSE_TOLERANCE_RAD)


def read_joints(client: Tron2OfficialClient) -> np.ndarray:
    joints = client.get_joint_state()
    if not np.isfinite(joints).all():
        raise RuntimeError("The controller returned invalid joint feedback.")
    return joints


def move(
    client: Tron2OfficialClient,
    label: str,
    joints: np.ndarray,
    arm: slice,
    goal: np.ndarray,
    duration: float,
) -> np.ndarray:
    target = joints[:14].copy()
    target[arm] = goal
    print(label, flush=True)
    started = time.monotonic()
    client.move_j(target, duration_sec=duration)
    time.sleep(max(0.0, started + duration - time.monotonic()))
    deadline = time.monotonic() + 2.0
    while True:
        measured = read_joints(client)
        if near(measured[:14], target):
            return measured
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{label}: measured joints did not reach the target.")
        time.sleep(0.1)


def prepare(client: Tron2OfficialClient) -> np.ndarray:
    q = read_joints(client)
    goal = np.asarray(FAST_RUA_READY_Q14)
    left_ready = near(q[LEFT], goal[LEFT])
    right_ready = near(q[RIGHT], goal[RIGHT])
    left_on_raise_path = near(q[1:7], PARK_RAD[1:7]) and (
        LEFT_RAISED_RAD[0] - POSE_TOLERANCE_RAD <= q[0] <= POSE_TOLERANCE_RAD
    )
    if not (left_ready or left_on_raise_path) or not (right_ready or near(q[RIGHT], PARK_RAD[RIGHT])):
        raise RuntimeError("Expected the parked startup pose or a completed preparation stage.")

    if not (left_ready or near(q[LEFT], LEFT_RAISED_RAD)):
        raised = q[LEFT].copy()
        raised[0] = LEFT_RAISED_RAD[0]
        q = move(client, "Raise left shoulder", q, LEFT, raised, 4.0)
    if not right_ready:
        q = move(client, "Set right arm", q, RIGHT, goal[RIGHT], 4.0)
    if not left_ready:
        q = move(client, "Set left arm", q, LEFT, goal[LEFT], 4.0)
    return q


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="10.192.1.2", help="TRON2 controller host")
    parser.add_argument("--port", type=int, default=5000, help="TRON2 controller port")
    parser.add_argument("--robot-id", help="Controller account ID (defaults to local calibration)")
    args = parser.parse_args()
    if not args.robot_id:
        bundle = Path.home() / "tron2_camera_calibration/sp_vision/data/final_calibration_20261209/calibration_bundle.json"
        try:
            args.robot_id = json.loads(bundle.read_text())["robot_accid"]
        except (OSError, ValueError, KeyError):
            parser.error("Specify --robot-id for the connected robot")
    client = Tron2OfficialClient(host=args.host, port=args.port, accid=args.robot_id)
    try:
        client.connect()
        q = prepare(client)
    except (OSError, RuntimeError, ValueError, WebSocketException) as error:
        print(f"TRON2 preparation stopped: {error}", file=sys.stderr)
        return 1
    finally:
        client.close()

    error_deg = np.rad2deg(np.max(np.abs(q[:14] - FAST_RUA_READY_Q14)))
    print(f"Fast-RUA ready, max arm error {error_deg:.2f} deg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
