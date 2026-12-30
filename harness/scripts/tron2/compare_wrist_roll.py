"""Offline only. Compare sampled grasp poses at four hypothetical wrist Roll limits."""
import argparse
import json
import multiprocessing as mp
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness/src"))
from rua_harness.real.tron2 import ik
from rua_harness.real.tron2.self_collision import Tron2SelfCollision, Tron2MoveJCollisionCheck

LIMITS = (0.7505, *np.deg2rad([60., 75., 87.]))
SDK_FROM_TOOL = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
MODELS = []


class ForearmCheck(Tron2MoveJCollisionCheck):
    """Check same-arm forearm vs gripper meshes even when automatic contacts are filtered."""
    def __init__(self, names):
        super().__init__(names)
        m = self._model
        self.pairs = []
        for side in ("L", "R"):
            claw, forearm = [], []
            for i, b in enumerate(m.geom_bodyid):
                name = m.body(b).name
                if name in {f"{link}_{side}_Link" for link in ("elbow", "wrist_yaw", "wrist_pitch")}:
                    if m.geom_contype[i]:
                        forearm.append(i)
                if name.startswith((f"grasper_{side}_", f"grasper_base_{side}_")):
                    # Include linkage meshes too. For repeated jaw/base visuals use the collision copy.
                    if m.geom_contype[i] or not m.body_contype[b]:
                        claw.append(i)
            if len(claw) < 3 or len(forearm) != 3:
                raise ValueError((claw, forearm))
            self.pairs.extend((a, b) for a in claw for b in forearm)
        self.closest = 1.

    def _check_pose(self, data, q16, fraction):
        super()._check_pose(data, q16, fraction)
        m = self._model
        for a, b in self.pairs:
            distance = mujoco.mj_geomDistance(m, data, a, b, self.closest, None)
            if distance == 0.0:
                # Certify separation by projecting all vertices onto a common axis.
                # Some GJK queries return zero despite a positive separating gap.
                ca, cb = data.geom_xpos[a], data.geom_xpos[b]
                axes = np.vstack([(cb-ca) / np.linalg.norm(cb-ca),
                                  data.geom_xmat[a].reshape(3, 3).T,
                                  data.geom_xmat[b].reshape(3, 3).T])
                def project(index):
                    mesh = m.geom_dataid[index]
                    start = m.mesh_vertadr[mesh]
                    verts = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
                    return (verts @ data.geom_xmat[index].reshape(3, 3).T + data.geom_xpos[index]) @ axes.T
                x, y = project(a), project(b)
                distance = max((x.min(0)-y.max(0)).max(), (y.min(0)-x.max(0)).max())
                if distance <= 0.0:
                    distance = mujoco.mj_geomDistance(m, data, a, b, 0.001, None)
                    if distance <= 0.0:
                        raise RuntimeError("Ambiguous forearm mesh separation")
            if distance < self.closest:
                self.closest = distance
            if distance < -0.0001:
                links = tuple(m.body(m.geom_bodyid[j]).name for j in (a, b))
                raise Tron2SelfCollision(links, fraction, -distance)


def initialize(calibration_root, calibration=None):
    cal = ik.Tron2Calibration(
        calibration or calibration_root / "sp_vision/data/final_calibration_20261209/calibration_bundle.json",
        calibration_root,
    )
    MODELS.clear()
    for cap in LIMITS:
        bounds = deepcopy(ik._OEM_BOUNDS_RAD)
        for lo, hi in bounds.values():
            lo[6], hi[6] = -cap, cap
        with patch.object(ik, "_OEM_BOUNDS_RAD", bounds):
            model = ik.Tron2EndpointIK(cal)
        if not MODELS:
            collision = ForearmCheck(model._joint_names)
        model._move_j_collision = collision
        MODELS.append(model)


def solve(model, arm, sdk, quat, q, opening):
    try:
        goal = model.solve(arm, sdk, quat, q)
    except ik.IKUnreachable:
        return "ik"
    collision = model._move_j_collision
    collision.closest = 1.
    try:
        model.check_move_j(q, goal, opening)
    except Tron2SelfCollision as error:
        return "/".join(error.links)
    roll = goal[6 if arm == "left" else 13]
    return [round(float(np.rad2deg(roll)), 6), round(collision.closest * 1000, 3)]


def run(case):
    arm, xyz, sdk_rotation, offset_mm, q, opening = case
    results = []
    # Turn 180 degrees about SDK -Z, keeping approach and grasp XYZ fixed.
    for flip in (False, True):
        rot = sdk_rotation @ np.diag([-1., -1., 1.]) if flip else sdk_rotation
        sdk = xyz + rot[:, 2] * (offset_mm / 1000)
        quat = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        results.append([solve(model, arm, sdk, quat, q, opening) for model in MODELS])
    return results


def grid_cases(base):
    cases = {}
    for arm, sign in (("left", 1), ("right", -1)):
        for z in (-0.38, -0.20):
            for x in (0.40, 0.48, 0.55):
                for pitch in (90, 60, 45, 30, 15, 0):
                    # Vertical yaw pairs are identical up to finger exchange.
                    for yaw in range(-90 if pitch == 90 else -180, 90 if pitch == 90 else 180, 15):
                        cases[arm, x, sign*0.15, z, pitch, yaw] = None
            for x in [i/100 for i in range(30, 66, 2)] + [0.65]:
                for y in range(5, 31, 5):
                    cases[arm, x, sign*y/100, z, 90, 0] = None
    for arm, x, y, z, pitch, yaw in cases:
        tool = Rotation.from_euler("ZYX", [yaw, pitch, 0], degrees=True).as_matrix()
        yield [arm, x, y, z, pitch, yaw], (arm, np.array([x,y,z]), tool @ SDK_FROM_TOOL.T, 42, *base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--calibration", type=Path, help="Override the legacy fixed-arm bundle")
    parser.add_argument("--calibration-root", type=Path, default=Path.home()/"tron2_camera_calibration")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source = json.loads((args.folder/"inputs.json").read_bytes())
    cases = list(grid_cases(source["base"]))
    size = len(cases)
    for row in source["history"]:
        ep, seq, q, opening, arm, sdk, quat, kind, offset, dry, xyz = row
        rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()
        np.testing.assert_allclose(xyz + rotation[:, 2] * offset/1000, sdk, atol=1e-7)
        cases.append(([ep, seq, arm, kind, offset, dry], (arm, xyz, rotation, offset, q, opening)))
    start = time.monotonic()
    keys, jobs = zip(*cases)
    with mp.get_context("spawn").Pool(args.workers, initializer=initialize,
                                      initargs=(args.calibration_root, args.calibration)) as pool:
        rows = []
        for key, results in zip(keys, pool.imap(run, jobs, chunksize=4), strict=True):
            rows.append([*key, *results])
            if len(rows) % 400 == 0:
                print(len(rows), len(cases), round(time.monotonic()-start, 1), flush=True)
    result = dict(limits_rad=LIMITS, grid=rows[:size], history=rows[size:],
                  grid_fields=["arm","x","y","z","pitch","yaw","direct","flipped"],
                  history_fields=["episode","index","arm","logged","offset_mm","dry_run","direct","flipped"],
                  outcome="For each cap in order: [signed wrist Roll deg, same-arm forearm/claw sampled clearance lower bound mm] or failure")
    (args.folder/"results.json").write_text(json.dumps(result, separators=(",", ":")))
    print("complete", size, len(rows)-size)


if __name__ == "__main__":
    main()
