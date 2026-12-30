"""Replay recorded MoveJ requests without a robot, cameras, network or model.

Run once per revision with the same episode directories and --calibration-root.
Use the logged pre-command joints even after a changed outcome. Timings exclude
pool startup, state I/O and physical execution. No episode code is evaluated.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness/src"))
from rua_harness.real.tron2.alternatives import AlternativeSearch
from rua_harness.real.tron2.calibration import Tron2Calibration
from rua_harness.real.tron2.ik import Tron2EndpointIK
from rua_harness.real.tron2.tabletop import Tabletop


def records(directory, name):
    with (directory / f"{name}.jsonl").open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def requests(directory):
    """Join each pre-IK observation in the same order as Tron2RealSession._read_state."""
    states = list(records(directory, "states"))
    index = turn = 0  # state 0 is Session.open()
    table = None
    goals = {}
    for event in records(directory, "events"):
        kind = event["kind"]
        if kind == "reply":
            turn = event["turn"]
        elif kind == "camera_capture":
            table = event.get("table")
        elif kind == "sdk_motion":
            index += 1  # post-command observation
            if event["operation"] == "/gripper":
                cmd = event["request"]
                goals[cmd["side"]] = cmd["opening"] / 100
        elif kind == "robot_call_timing" and event["name"] == "state":
            index += 1
        elif kind in ("ik_refused", "ik_preview", "ik_solution") and event.get("stage") != "bridge":
            index += 1
            if not table or "sdk_target_m" not in event:
                raise ValueError(f"{directory.name} turn {turn} lacks recorded MoveJ inputs")
            yield turn, index, event, states[index], table, goals.copy()
    # The last command may have been interrupted before its post-motion read.
    if len(states) != index + 1 and not (len(states) == index and
            json.loads((directory / "result.json").read_text())["end"] == "interrupted"):
        raise ValueError(f"Cannot align states in {directory.name}: {len(states)} vs {index+1}")


def summary(rows):
    def ms(key):
        values = np.array([r[key] for r in rows])
        return [round(float(x), 2) for x in (*np.percentile(values, [50, 95]), values.mean())]
    return dict(n=len(rows), outcomes=dict(Counter(r["outcome"] for r in rows)),
                with_suggestion=sum(r["suggested"] for r in rows),
                solve_ms_p50_p95_mean=ms("solve_ms"), total_ms_p50_p95_mean=ms("total_ms"),
                seconds=round(sum(r["total_ms"] for r in rows) / 1000, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--calibration", type=Path, help="Override the legacy fixed-arm bundle")
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    from rua_harness.benches.pose import angles_of
    from rua_harness.real.tron2.real_session import Tron2RealSession, _SDK_FROM_RUA_TOOL, _arm_feedback

    class TimedIK(Tron2EndpointIK):
        def solve(self, *args, **kwargs):
            start = perf_counter()
            try:
                return super().solve(*args, **kwargs)
            finally:
                self.seconds += perf_counter() - start

    class Replay(Tron2RealSession):
        def __init__(self, solver, search):
            # No bridge or SDK. Use _goto only in preview mode.
            self._ik, self._alternatives = solver, search
            self._authorize_motion, self._motion_backend = True, "move-j"
            self._fixed_duration = None
            self._snapshots = 0
            self.rec = SimpleNamespace(event=self.record)

        def record(self, event):
            self.event = event

        def _read_state(self):
            return _arm_feedback(self._sdk_state, self._sdk_tcp_to_grasp_m)

        def _native(self, *args, **kwargs):
            raise AssertionError("Offline replay cannot dispatch")

        def run(self, turn, index, event, state, table, goals):
            self._sdk_state, self._grip_goals = state, goals
            self._grasp_offset_mm = event["grasp_offset_mm"]
            self._sdk_tcp_to_grasp_m = np.array([0., 0., -self._grasp_offset_mm / 1000])
            self._table = Tabletop(tuple(table["center_m"]), tuple(table["normal"]), table["radius_m"])
            self._symmetric_ik = event.get("symmetry_eligible", False)
            arm = event["arm"]
            quat = event.get("requested_wxyz", event["target_wxyz"])
            rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix() @ _SDK_FROM_RUA_TOOL
            pitch, yaw, roll = angles_of(rotation)
            self._asked = {arm: (pitch, yaw, roll)}
            self._ik.seconds = 0
            start = perf_counter()
            move = self._goto(arm, event["target_m"], pitch=pitch, yaw=yaw, roll=roll,
                              path=event["path"], dry_run=True)
            total = perf_counter() - start
            rec = self.event
            if np.linalg.norm(np.subtract(rec["sdk_target_m"], event["sdk_target_m"])) > 1e-5:
                raise ValueError(f"Angle reconstruction mismatch at state {index}")
            stats = rec.get("alternative_search", {})
            return dict(turn=turn, state=index, preview=event.get("dry_run", event["kind"] == "ik_preview"),
                        arm=arm, target=event["target_m"], angles=[pitch, yaw, roll],
                        outcome="pass" if move.reached else rec.get("reason", "ik"),
                        suggested=bool(rec.get("alternatives")), alternatives=rec.get("alternatives", []),
                        counts=stats.get("counts"), position=stats.get("position"),
                        solve_ms=round(1000*self._ik.seconds, 4), total_ms=round(1000*total, 4))

    root = args.calibration_root
    cal = Tron2Calibration(args.calibration or root / "sp_vision/data/final_calibration_20261209/calibration_bundle.json", root)
    solver = TimedIK(cal)
    search = AlternativeSearch(cal, _SDK_FROM_RUA_TOOL, workers=args.workers)
    session = Replay(solver, search)
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / "harness/src/rua_harness/real/tron2"
    print("Source", {name: hashlib.sha256((source / name).read_bytes()).hexdigest()[:12]
                     for name in ("ik.py", "real_session.py", "alternatives.py", "self_collision.py")})
    try:
        with args.out.open("x") as stream:
            for episode in args.episodes:
                batch = list(requests(episode))
                if not batch:
                    continue
                search._cached.cache_clear()
                session.run(*batch[0])  # warm IK and geometry
                if not rows and search.pool is None:
                    for request in batch[1:]:
                        session.run(*request)
                        if search.pool is not None:
                            break
                search._cached.cache_clear()
                if hasattr(search, "_hints"):  # Pre-neighborhood versions have no proposal cache.
                    search._hints.clear()
                    search._probe.cache_clear()
                for request in batch:
                    row = dict(episode=episode.name, **session.run(*request))
                    rows.append(row)
                    print(json.dumps(row), file=stream, flush=True)
                print(episode.name, summary(rows[-len(batch):]), flush=True)
    finally:
        search.close()
    if rows:
        print("All", summary(rows))
    real = [r for r in rows if not r["preview"]]
    if real:
        print("Execution requests", summary(real))


if __name__ == "__main__":
    main()
