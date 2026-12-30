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
    from rua_harness.real.tron2 import deployment

    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--robot-id")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    try:
        cfg, path = deployment.load(args.config)
        local, _ = deployment.defaults(cfg, path)
        profile = args.profile or local.get("profile")
        robot = deployment.robot_settings(profile) if profile else {}
        bundle = args.calibration or local.get("calibration")
        measured = json.loads(bundle.expanduser().read_text())["robot_accid"] if bundle else None
        ids = {value for value in (args.robot_id, measured, robot.get("accid")) if value}
        host = args.host or robot.get("host")
        if not host or len(ids) != 1:
            parser.error("Set a profile or --host and one matching robot ID (--robot-id or calibration)")
        robot_id = ids.pop()
        port = deployment.port(args.port if args.port is not None else robot.get("port", 5000))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    client = Tron2OfficialClient(host=host, port=port, accid=robot_id)
    try:
        client.connect()
        if client.request("request_get_joint_state", {}).get("accid") != robot_id:
            raise RuntimeError("Missing or mismatched controller ID. No MoveJ sent.")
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
