"""Offline TRON2 Grasp Point reach, independent of the initial pose.

Sample distal joints, recover both shoulder branches for each fixed orientation,
then refine the nearest samples onto a Cartesian grid. Check every hit against
the calibrated MuJoCo FK. This is joint-limit-only reach, without collision or
trajectory tests. A missing sample is not proof of physical impossibility.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness/src"))
from rua_harness.real.tron2 import GRASP_OFFSETS_MM
from rua_harness.real.tron2.ik import (
    IKUnreachable, Tron2Calibration, Tron2EndpointIK, WRIST_BUDGET_RAD, _OEM_BOUNDS_RAD, _WRIST_TO_SDK_TCP_M, project_arm,
)

from rua_harness.real.tron2.self_collision import Tron2SelfCollision

# RUA +X is the approach direction (SDK local -Z).
SDK_FROM_TOOL = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
HEIGHTS_MM = (35, 135, 235)
STATIONS_CM = (15, 30, 45)
ATTITUDES = ((90, 0), (90, 180), (60, 0), (45, 0), (30, 0), (0, 0))
POS_M, ANG_RAD = 0.0001, np.deg2rad(0.02)


def initialize(root, calibration=None):
    global ik
    bundle = calibration or root / "sp_vision/data/final_calibration_20261209/calibration_bundle.json"
    ik = Tron2EndpointIK(Tron2Calibration(bundle, root))


def rot(axis, angle):
    return Rotation.from_rotvec(angle[:, None] * axis).as_matrix()


def shoulder_branches(samples, target, axes, lo, hi):
    # Strip joints 4..7 from the desired wrist frame. Joint 3 leaves Z
    # unchanged, so its direction determines q1 and q2 before solving q3.
    distal = lo[3:] + samples * (hi[3:] - lo[3:])
    distal = distal[np.abs(distal[:, -2:]).sum(axis=1) <= WRIST_BUDGET_RAD]
    frame = target
    for j in reversed(range(3, 7)):
        frame = frame @ rot(axes[j], -distal[:, j-3])
    axis = axes[0]
    z = frame[:, :, 2]
    projection = z @ axis
    phase = np.arctan2(-axis[1], axis[2])
    beta = np.arccos(np.clip(projection, -1, 1))
    for q2 in (phase + beta, phase - beta):
        y = np.column_stack((np.zeros(len(z)), -np.sin(q2), np.cos(q2)))
        q1 = np.arctan2(np.cross(y, z) @ axis, (y*z).sum(1) - projection**2)
        remainder = rot(axes[1], -q2) @ rot(axis, -q1) @ frame
        q3 = np.arctan2(remainder[:, 1, 0], remainder[:, 0, 0])
        first = (np.column_stack((q1, q2, q3)) - lo[:3]) % (2*np.pi) + lo[:3]
        q = np.column_stack((first, distal))
        yield q[np.all((q >= lo) & (q <= hi), axis=1)]


def fk(q, axes, links, tip, jac=False):
    p = np.zeros((len(q), 3))
    R = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    origins, directions = [], []
    for i in range(7):
        p = p + R @ links[i]
        if jac:
            origins.append(p)
            directions.append(R @ axes[i])
        R = R @ rot(axes[i], q[:, i])
    p = p + R @ tip
    if not jac:
        return p
    omega = np.stack(directions, axis=1)
    linear = np.cross(omega, p[:, None] - np.stack(origins, axis=1))
    return p, R, np.concatenate((linear, omega), axis=2).transpose(0, 2, 1)


def refine(targets, goal, seeds, axes, links, tip, lo, hi):
    # Batched damped Jacobian correction. Project every iterate into the coupled joint domain.
    q = seeds.reshape(-1, 7).copy()
    idx = np.repeat(np.arange(len(targets)), seeds.shape[1])
    result = np.full((len(targets), 7), np.nan)
    for _ in range(32):
        if not idx.size:
            break
        p, R, J = fk(q, axes, links, tip, jac=True)
        dp = targets[idx] - p
        dr = Rotation.from_matrix(goal @ R.transpose(0, 2, 1)).as_rotvec()
        ok = (np.linalg.norm(dp, axis=1) <= POS_M) & (np.linalg.norm(dr, axis=1) <= ANG_RAD)
        result[idx[ok]] = q[ok]
        keep = np.isnan(result[idx, 0])
        idx, q, J = idx[keep], q[keep], J[keep]
        if not idx.size:
            break
        err = np.column_stack((dp, dr))[keep, :, None]
        for _ in range(4):
            JT = J.transpose(0, 2, 1)
            dq = (JT @ np.linalg.solve(J @ JT + 1e-6*np.eye(6), err))[:, :, 0]
            outward = ((q <= lo) & (dq < 0)) | ((q >= hi) & (dq > 0))
            # On a coupled edge, keep only tangential wrist motion.
            wrist = q[:, -2:]
            signs = np.sign(wrist)
            edge = ((np.abs(wrist).sum(1) >= WRIST_BUDGET_RAD - 1e-10)
                    & ((dq[:, -2:] * signs).sum(1) > 1e-10))
            if not outward.any() and not edge.any():
                break
            J *= ~outward[:, None, :]
            if edge.any():
                normal = signs[edge, :, None]
                block = J[edge, :, -2:]
                J[edge, :, -2:] = block - (block @ normal) @ normal.transpose(0, 2, 1) / 2
                J[edge & outward[:, -2:].any(1), :, -2:] = 0
        q = project_arm(q + dq / np.maximum(1., np.max(np.abs(dq), axis=1, keepdims=True)/.25), lo, hi)
    refine_edges(result, targets, goal, axes, links, tip, lo, hi)
    return result


def refine_edges(result, targets, goal, axes, links, tip, lo, hi):
    """Try continuation at both ends of each run, including single-cell gaps."""
    hits = np.isfinite(result[:, 0])
    signs = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    plane = np.pad(signs, ((0, 0), (5, 0)))
    constraints = {"type": "ineq", "fun": lambda q: WRIST_BUDGET_RAD - plane @ q, "jac": lambda q: -plane}

    def error(q, xyz):
        p, R, J = fk(q[None], axes, links, tip, jac=True)
        dr = Rotation.from_matrix(R[0] @ goal.T).as_rotvec()
        delta = np.concatenate((p[0] - xyz, dr))
        # For squared geodesic distance the rotation-vector gradient is axial.
        return delta @ delta, 2 * delta @ J[0]

    for step in (1, -1):
        indices = range(1, len(hits)) if step == 1 else range(len(hits) - 2, -1, -1)
        for i in indices:
            if hits[i] or not hits[i - step]:
                continue
            fit = minimize(error, result[i - step], args=(targets[i],), jac=True, method="SLSQP",
                           bounds=list(zip(lo, hi)), constraints=constraints,
                           options={"ftol": 1e-14, "maxiter": 100})
            q = project_arm(fit.x, lo, hi)
            p, R, _ = fk(q[None], axes, links, tip, jac=True)
            if (np.linalg.norm(p[0] - targets[i]) <= POS_M
                    and Rotation.from_matrix(R[0] @ goal.T).magnitude() <= ANG_RAD):
                hits[i] = True
                result[i] = q


def lines(shoulder_y, table_z, pitch):
    x = np.arange(101)
    for h in HEIGHTS_MM:
        yield "forward", h, x, np.column_stack((x/100, np.full(len(x), shoulder_y),
                                                np.full(len(x), table_z + h/1000)))
    if pitch == 90:
        y = np.arange(-110, 111)
        for station in STATIONS_CM:
            yield "lateral", station, y, np.column_stack((np.full(len(y), station/100),
                                                         y/100, np.full(len(y), table_z + .035)))


def ranges(values):
    if not len(values):
        return []
    chunks = np.split(values, np.flatnonzero(np.diff(values) != 1)+1)
    return [[int(run[0]), int(run[-1])] for run in chunks]


def scan(job):
    side, (pitch, yaw), table_z, power, seed, neighbors = job
    model = ik._model
    ids = [model.joint(n).id for n in ik._names[side]]
    bodies = model.jnt_bodyid[ids]
    axes, links = model.jnt_axis[ids], model.body_pos[bodies]
    lo, hi = np.asarray(_OEM_BOUNDS_RAD[side])
    assert np.allclose(model.body_quat[bodies], [1, 0, 0, 0])
    assert np.allclose(model.jnt_pos[ids], 0)
    assert np.allclose(axes[1:], np.eye(3)[[0, 2, 1, 2, 1, 0]]) and abs(axes[0, 0]) < 1e-10
    np.testing.assert_allclose(model.jnt_range[ids], np.column_stack((lo, hi)))
    goal = Rotation.from_euler("ZYX", [yaw, pitch, 0], degrees=True).as_matrix() @ SDK_FROM_TOOL.T
    samples = qmc.Sobol(4, scramble=True, seed=seed + int(side == "right")).random_base2(power)
    bank = np.vstack(list(shoulder_branches(samples, goal, axes, lo, hi)))
    tcp = fk(bank, axes, links, _WRIST_TO_SDK_TCP_M)
    tree = cKDTree(tcp)
    output = []
    for mm in GRASP_OFFSETS_MM:
        shift = goal[:, 2] * (-mm/1000)
        for kind, section, cm, targets in lines(links[0, 1], table_z, pitch):
            # A different joint seed can yield a different elbow branch.
            _, nearest = tree.query(targets-shift, k=neighbors)
            result = refine(targets-shift, goal, bank[nearest], axes, links,
                            _WRIST_TO_SDK_TCP_M, lo, hi)
            hits = np.isfinite(result[:, 0])
            for xyz, q in zip(targets[hits], result[hits], strict=True):
                assert np.all((lo <= q) & (q <= hi))
                assert abs(q[5]) + abs(q[6]) <= WRIST_BUDGET_RAD + 1e-12
                q16 = np.zeros(16)
                start = 0 if side == "left" else 7
                q16[start:start+7] = q
                pos, quat = ik.pose(side, q16)
                R = Rotation.from_quat(quat, scalar_first=True).as_matrix()
                assert np.linalg.norm(pos - mm/1000*R[:, 2] - xyz) < 0.0002
                assert Rotation.from_matrix(R.T @ goal).magnitude() <= ANG_RAD + 1e-10
            output.append(dict(side=side, offset_mm=mm, pitch=pitch, yaw=yaw, kind=kind,
                               section=section, ranges_cm=ranges(cm[hits]),
                               xyz_m=targets[hits].round(7).tolist(), q_rad=result[hits].tolist()))
    return output


def yaw_sample(job):
    side, mm, z, x, y, pitch, yaw, start, openings = job
    grasp = np.array([x, y if side == "left" else -y, z])
    rotation = Rotation.from_euler("ZYX", [yaw, pitch, 0], degrees=True).as_matrix() @ SDK_FROM_TOOL.T
    sdk = grasp + rotation[:, 2] * mm / 1000
    quat = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
    row = dict(side=side, offset_mm=mm, xyz_m=grasp.tolist(), pitch=pitch, yaw=yaw)
    try:
        command = ik.solve(side, sdk, quat, start)
        ik.check_move_j(start, command, openings)
    except IKUnreachable:
        return dict(row, status="ik")
    except Tron2SelfCollision:
        return dict(row, status="collision")
    return dict(row, status="ok", q14=command)


def yaw_report(args):
    # SDK wire order and claw fractions from the 201236 pre-MoveJ feedback.
    start = [0.02590000629425049, 0.2633998394012451, -0.026799798011779785,
             -1.548200011253357, 0.26560020446777344, 0.01830005645751953, -0.06130010262131691,
             0.008600041270256042, -0.2695995569229126, 0.019699811935424805,
             -1.5570000410079956, -0.25340014696121216, -0.020999733358621597, 0.06439998745918274,
             1.0383000373840332, 0.24749994277954102]
    openings = [0., .94]
    planes = (("left", "right"), GRASP_OFFSETS_MM, (-.38, -.20))
    targets = product(*planes, (.40, .48, .55), (.15,), (90, 60, 45, 30, 15, 0), range(-180, 180, 15))
    grid = product(*planes, [i / 100 for i in (*range(30, 65, 2), 65)],
                   [i / 100 for i in range(5, 31, 5)], [90], [0])
    jobs = ((*key, start, openings) for key in dict.fromkeys(chain(targets, grid)))
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.calibration_root, args.calibration)) as pool:
        rows = list(pool.map(yaw_sample, jobs, chunksize=6))
    return dict(start_rad=start, openings=openings, roll_deg=0, bounds_rad=_OEM_BOUNDS_RAD,
                wrist_budget_rad=WRIST_BUDGET_RAD, scope="201236 Mink + MoveJ self-collision", rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, help="Override the legacy fixed-arm bundle")
    p.add_argument("--calibration-root", type=Path, default=Path.home()/"tron2_camera_calibration")
    p.add_argument("--table-z", type=float, default=-.480)
    p.add_argument("--power", type=int, default=18)
    p.add_argument("--seed", type=int, default=206)
    p.add_argument("--neighbors", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT/"output/fast_rua/tron2_reach/2.8.7/reach.json")
    p.add_argument("--yaw-out", type=Path, help="Only run the separate start-specific MoveJ yaw scan")
    args = p.parse_args()
    if args.yaw_out:
        out = yaw_report(args)
        args.yaw_out.parent.mkdir(parents=True, exist_ok=True)
        args.yaw_out.write_text(json.dumps(out, separators=(",", ":")))
        print(sum(r["status"] == "ok" for r in out["rows"]), "passed of", len(out["rows"]))
        return
    jobs = [(arm, attitude, args.table_z, args.power, args.seed, args.neighbors)
            for arm, attitude in product(("left", "right"), ATTITUDES)]
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.calibration_root, args.calibration)) as pool:
        rows = [row for block in pool.map(scan, jobs) for row in block]
    for r in rows:
        print(r["side"], r["offset_mm"], r["pitch"], r["yaw"], r["kind"], r["section"], r["ranges_cm"])
    out = dict(table_z_m=args.table_z, seed=args.seed, sobol_power=args.power, neighbors=args.neighbors, roll_deg=0,
               forward_section="height mm above table at own shoulder Y, X=0..100 cm",
               lateral_section="base_Link X cm at 35 mm above table, Y=-110..110 cm",
               step_cm=1, angle_tol_deg=.02, position_tol_mm=.2, bounds_rad=_OEM_BOUNDS_RAD,
               wrist_budget_rad=WRIST_BUDGET_RAD, scope="2.8.7 coupled limits only, no collisions or path", rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
