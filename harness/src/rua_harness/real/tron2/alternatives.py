"""Read-only MoveJ alternatives for the Fast-RUA host. No SDK or bridge access."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import Tron2Calibration
from .ik import IKUnreachable, Tron2EndpointIK
from .self_collision import MeshCollision, MoveJPath, MoveJRefused
from .tabletop import Tabletop


def _yaw(deg):
    return (deg + 180) % 360 - 180


@dataclass(frozen=True)
class Request:
    arm: str
    xyz: tuple
    angles: tuple
    current_z: float
    q16: tuple
    openings: tuple
    offset_mm: int
    other_free: bool
    path: str
    table: Tabletop


def candidates(req):
    """Keep roll fixed. Cover the full grid and a fine local patch, even on a hit."""
    p, y, roll = req.angles
    y = _yaw(y)
    z = req.xyz[2]
    pitches = {*range(0, 91, 15), p}
    yaws = {*range(-180, 180, 15), y}
    pairs = set(product(pitches, yaws))
    for dp, dy in product(range(-10, 11, 5), repeat=2):
        pairs.add((p + dp, _yaw(y + dy)))
    pairs.discard((p, y))
    for pitch, yaw in sorted(pairs):
        yield req.arm, z, pitch, yaw, roll

    # Do not suggest a descent as a substitute for a lift.
    rising = z > req.current_z + .01
    for dz in (-.02, -.04, -.06, -.10, -.15, -.20, .03, .06):
        if not rising or z + dz > req.current_z + .01:
            yield req.arm, z + dz, p, y, roll
    if req.other_free:
        yield ("right" if req.arm == "left" else "left"), z, p, y, roll


def _initialize(bundle, root):
    global _solver
    _solver = Tron2EndpointIK(Tron2Calibration(bundle, root))


def _evaluate(job):
    arm, sdk_xyz, wxyz, q16, openings, path = job
    try:
        first_failure = None
        for q14 in _solver.solve_candidates(arm, sdk_xyz, wxyz, q16):
            try:
                _solver.check_move_j(q16, q14, openings, path)
            except MoveJRefused as error:
                if first_failure is None:
                    first_failure = error
                continue
            break
        else:
            raise first_failure
    except IKUnreachable:
        return "ik", None
    except MeshCollision as exc:
        return ("collision" if exc.reason == "self_collision" else exc.reason), exc.links
    except MoveJRefused as exc:
        return exc.reason, None
    return "ok", float(np.linalg.norm(np.subtract(q14, q16[:14])))


def _runs(yaws):
    runs = []
    for y in sorted(yaws):
        if runs and y == runs[-1][1] + 15:
            runs[-1][1] = y
        else:
            runs.append([y, y])
    return ", ".join(f"{a:g}" if a == b else f"{a:g}..{b:g}" for a, b in runs)


def _feedback(req, hits):
    # Group only adjacent sampled yaw values. Never bridge an unreachable gap.
    grid = {}
    heights = []
    other = None
    for arm, z, p, y, _ in hits:
        if arm != req.arm:
            other = arm
        elif z != req.xyz[2]:
            heights.append(z)
        else:
            grid.setdefault(p, []).append(y)
    lines = []
    if grid:
        r = req.angles[2]
        pa, ya = next(iter(grid.items()))
        lines.append(f"same XYZ, roll={r:.10g}: pitch={pa:.10g}, yaw={ya[0]:.10g} (least joint travel among same-point hits)")
        for pitch in sorted(grid):
            regular = [a for a in grid[pitch] if a % 15 == 0]
            extra = [a for a in grid[pitch] if a % 15 != 0]
            values = [_runs(regular)] if regular else []
            values.extend(f"{a:.10g}" for a in sorted(extra))
            lines.append(f"pitch {pitch:.10g}: yaw " + ", ".join(values))
    if heights:
        lines.append("same XY and angles: z " + ", ".join(f"{h:.10g}" for h in heights))
    if other:
        lines.append(f"{other} arm at requested XYZ and angles")
    return lines


# The extra stage samples a Cartesian neighborhood, not a Cartesian product of
# every offset with every IK restart. The original same-point grid stays intact.
_OFFSETS = np.array(list(product(range(-3, 4), repeat=3))) * .02


def _nearby(req, probe, solver, sdk_from_tool, *, prefer_witness=False):
    from rua_harness.benches.pose import angles_of, rotation_of

    target = np.array(req.xyz)
    rising = target[2] > req.current_z + .01
    points = target + _OFFSETS
    if rising:
        points = points[points[:, 2] > req.current_z + .01]
    p, y, r = req.angles
    rotations = [(p, y, _yaw(r + d)) for d in (-45, -15, 15, 45)]
    # Start around the approach found by free-orientation FK optimization.
    # Keep a range of rolls, including the measured one while carrying.
    _, current = solver.pose(req.arm, req.q16)
    for quat in (probe["orientation_wxyz"], current):
        if quat is None:
            continue
        a, b, c = angles_of(Rotation.from_quat(quat, scalar_first=True).as_matrix() @ sdk_from_tool)
        rotations.append((a, b, c))
        a, b = round(a / 15) * 15, round(b / 15) * 15
        for dp, dy in ((0, 0), (15, 0), (-15, 0), (0, 15), (0, -15)):
            for roll in (r, 0., round(c / 15) * 15, _yaw(r - 15), _yaw(r + 15)):
                rotations.append((a + dp, _yaw(b + dy), roll))
    rotations = list(dict.fromkeys([*rotations, req.angles]))
    mats = np.array([rotation_of(*angles) @ sdk_from_tool.T for angles in rotations])
    sdk = points[:, None, :] + mats[None, :, :, 2] * (req.offset_mm / 1000)
    possible = ~solver.excluded_poses(req.arm, sdk, mats)
    # Prefer small changes. Spread the limited QP budget over the whole
    # neighborhood, including diagonals and multiple heights at the same XY.
    preferred = rotation_of(p, y, r) @ sdk_from_tool.T
    if prefer_witness:
        preferred = Rotation.from_quat(probe["orientation_wxyz"], scalar_first=True).as_matrix()
    delta = np.linalg.norm(mats - preferred, axis=(1, 2))
    order = np.argsort(delta, kind="stable")
    distance = np.linalg.norm(points - target, axis=1)
    exact = np.flatnonzero(distance == 0)[0]
    for j in order:
        if possible[exact, j] and rotations[j][2] != r:
            yield (req.arm, req.xyz, *rotations[j])
    ranked = [i for i in np.argsort(distance, kind="stable") if i != exact and possible[i].any()]
    if not ranked:
        return
    # Keep nearest points and sample the tail rather than truncating it.
    selected = ranked[:12]
    if len(ranked) > 12:
        selected.extend(ranked[i] for i in np.linspace(12, len(ranked)-1, min(20, len(ranked)-12), dtype=int))
    for k, i in enumerate(selected):
        feasible = order[possible[i, order]]
        # Alternate the closest attainable orientation with other nearby branches.
        j = feasible[0 if k < 6 else k % min(5, len(feasible))]
        yield (req.arm, tuple(map(float, points[i])), *rotations[j])


def _describe(pose):
    arm, xyz, p, y, r = pose
    return (f"{arm} XYZ=({', '.join(f'{x:.8g}' for x in xyz)}) "
            f"pitch={p:.8g} yaw={y:.8g} roll={r:.8g}")


class AlternativeSearch:
    """One lazily created CPU pool per episode. Cache exact inputs only."""

    def __init__(self, calibration, sdk_from_tool, workers=None, *, solver=None):
        self.calibration = calibration
        self.solver = solver if solver is not None else Tron2EndpointIK(calibration)
        self._probe = lru_cache(maxsize=256)(self.solver.position_probe)
        self._hints = {}
        self.sdk_from_tool = sdk_from_tool
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        self.workers = workers or min(32, cpus)
        self.pool = None
        self._cached = lru_cache(maxsize=64)(self._search)

    def _map(self, jobs):
        if self.pool is None:
            provenance = self.calibration.provenance
            bundle = provenance["bundle"]["path"]
            root = Path(provenance["fk_source"]["path"]).parents[1]
            # Don't fork the live bridge, network clients or their threads.
            ctx = multiprocessing.get_context("forkserver")
            ctx.set_forkserver_preload([__name__, "scipy.stats"])
            self.pool = ProcessPoolExecutor(self.workers, mp_context=ctx, initializer=_initialize,
                                            initargs=(bundle, root))
        return self.pool.map(_evaluate, jobs)

    def _search(self, req):
        from rua_harness.benches.pose import rotation_of

        probe = self._probe(req.arm, req.xyz, req.offset_mm)
        counts, collisions = Counter(), Counter()
        seen = {(req.arm, req.xyz, *req.angles)}

        def check(poses):
            jobs, submitted = [], []
            for pose in poses:
                if pose in seen:
                    continue
                seen.add(pose)
                arm, xyz, pitch, yaw, roll = pose
                if arm == req.arm and xyz == req.xyz and probe["status"] == "outside":
                    counts["outside"] += 1
                    continue
                rotation = rotation_of(pitch, yaw, roll) @ self.sdk_from_tool.T
                sdk = np.array(xyz) + rotation[:, 2] * (req.offset_mm / 1000)
                if self.solver.excluded_poses(arm, sdk, rotation):
                    counts["outside"] += 1
                    continue
                quat = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
                path = MoveJPath(arm, req.path, req.offset_mm, req.table)
                jobs.append((arm, sdk.tolist(), quat.tolist(), req.q16, req.openings, path))
                submitted.append(pose)
            valid = []
            if jobs:
                for pose, (status, value) in zip(submitted, self._map(jobs), strict=True):
                    counts[status] += 1
                    if status == "ok":
                        valid.append((value, pose))
                    elif status in ("collision", "table_collision"):
                        collisions[" / ".join(value)] += 1
            return sorted(valid)

        original = check((arm, (*req.xyz[:2], z), p, y, r)
                         for arm, z, p, y, r in candidates(req))
        hits = [(a, xyz[2], p, y, r) for _, (a, xyz, p, y, r) in original]
        lines = _feedback(req, hits)
        nearby = []
        if not any(a == req.arm and xyz == req.xyz for _, (a, xyz, *_) in original):
            # A previous success is a proposal only. Re-solve and recheck every
            # hint against this observation, including the held arm and table.
            key = (req.arm, req.xyz, req.offset_mm, req.path)
            hints = self._hints.get(key, ())
            rising = req.xyz[2] > req.current_z + .01
            nearby = check(h for h in hints if not rising or h[1][2] > req.current_z + .01)
            if not nearby:
                nearby = check(_nearby(req, probe, self.solver, self.sdk_from_tool))
            if not nearby and not original and probe["orientation_wxyz"] is not None:
                # The nearest rotation to the failed request can be far from
                # the free-position fit. Retry that branch only on a total miss.
                nearby = check(_nearby(req, probe, self.solver, self.sdk_from_tool, prefer_witness=True))
            nearby.sort(key=lambda hit: (math.dist(req.xyz, hit[1][1]), hit[0]))
            if nearby:
                if len(self._hints) >= 64:
                    self._hints.pop(next(iter(self._hints)))
                self._hints[key] = [pose for _, pose in nearby[:4]]
                for _, pose in nearby[:3]:
                    label = "same XYZ" if pose[1] == req.xyz else "changed XYZ"
                    lines.append(f"{label}: {_describe(pose)}")
        return lines, dict(tested=sum(counts.values()), counts=dict(counts), collisions=dict(collisions),
                           position=probe, hits_arm_z_pitch_yaw_roll=hits,
                           nearby=[pose for _, pose in nearby])

    def suggest(self, req):
        start = perf_counter()
        cached = self._cached.cache_info().hits
        lines, stats = self._cached(req)
        return list(lines), dict(stats, cache_hit=self._cached.cache_info().hits > cached,
                                 seconds=round(perf_counter() - start, 4))

    def close(self):
        self._cached.cache_clear()
        self._probe.cache_clear()
        self._hints.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
