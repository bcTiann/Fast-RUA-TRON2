"""Fast-RUA path selection and wrist memory for the native TRON2 planners."""
from __future__ import annotations

from dataclasses import dataclass
from math import degrees

import numpy as np
from scipy.spatial.transform import Rotation

from rua_harness.benches.pose import rotation_of, shown_angles
from rua_harness.geometry import wrap_deg
from rua_harness.motion import driver, ik
from rua_harness.motion.pose import finger_flip

from .limx_planner import ARMS, METHODS, Preview
from .self_collision import MoveJRefused


@dataclass
class Route:
    preview: Preview
    rotation: np.ndarray
    flipped: bool
    at: np.ndarray
    angles: tuple
    error_m: float
    error_deg: float
    cost: float

    @property
    def rank(self):
        # Keep vendor acceptance. Residuals only rank equivalent hands.
        precise = self.error_m <= ik.POS_TOL and self.error_deg <= degrees(ik.ROT_TOL)
        close = self.error_m <= driver.NEAR_MISS_M and self.error_deg <= driver.NEAR_MISS_DEG
        return (0 if precise else 1 if close else 2, self.cost)


class WristMemory:
    """Keep the exact requested rotation as well as its folded display angles."""
    def __init__(self):
        self.aim = {}
        self.alias = {}

    def resolve(self, arm, cur, before, supplied, opening_goal):
        _, yaw, roll = supplied
        want = tuple(c if x is None else float(x) for x, c in zip(supplied, cur))
        alias = self.alias.get(arm)
        # Partial opening can hold an object too. Preserve an earlier half-turn
        # even when the caller repeats the original yaw, unless roll is explicit.
        kept = (alias is not None and yaw is not None and roll is None and opening_goal < .9
                and abs(want[0]) >= driver.FLIP_PITCH
                and abs(wrap_deg(want[1] - alias[0])) <= driver.ALIAS_DEG)
        if kept:
            want = (want[0], wrap_deg(alias[1] + want[1] - alias[0]), want[2])
        same = all(abs(wrap_deg(a - b)) <= driver.SAME_DEG for a, b in zip(want, cur))
        rotation = self.aim.get(arm, before.rotation) if same else rotation_of(*want)
        flip = (roll is None and abs(want[0]) >= driver.FLIP_PITCH
                and opening_goal >= .9 and before.opening >= .9)
        return want, rotation, flip, kept

    def remember(self, arm, want, route):
        self.aim[arm] = route.rotation.copy()
        angles = shown_angles(route.rotation) if route.flipped else want
        if route.flipped:
            self.alias[arm] = (want[1], angles[1])
        elif arm in self.alias and abs(wrap_deg(want[1] - self.alias[arm][0])) <= driver.ALIAS_DEG:
            self.alias.pop(arm)
        return angles


class Search:
    """One measured start. No transport, state mutations or changes to the requested point."""

    def __init__(self, planner, q, openings, table, duration, sdk_from_tool, offset, log, grip=None):
        self.grip = grip
        self.planner, self.q, self.openings = planner, q, openings
        self.table, self.duration = table, duration
        self.frame, self.offset, self.log = sdk_from_tool, offset, log

    def _tcp(self, point, rotation):
        sdk = rotation @ self.frame.T
        return (point - sdk @ self.offset).tolist() + Rotation.from_matrix(sdk).as_quat(scalar_first=True).tolist()

    def _prefetch(self, options, kind):
        if len(options) > 1 and hasattr(self.planner, "prefetch"):
            self.planner.prefetch([[ARMS[side] + (2 if kind == "line" else 0), self.duration,
                                    *np.asarray(self.q[:14], float).tolist(), *self._tcp(xyz, rot)]
                                   for side, xyz, rot in options])

    def _try(self, arm, point, rotation, kind, flipped, suggestion):
        method = METHODS[kind]
        tcp = self._tcp(point, rotation)
        event = dict(kind="limx_preview", arm=arm, method=method, target_m=point.tolist(),
                     tcp=tcp, flipped=flipped, suggestion=suggestion, duration_s=self.duration)
        try:
            plan, why = self.planner.solve(arm, method, tcp, self.duration, self.q, self.openings,
                                           self.table, int(round(-1000 * self.offset[2])))
            # Arm and claw are separate SDK requests. Check initial, intermediate
            # and final finger geometry along the full path, without assuming sync.
            if plan is not None and self.grip is not None and self.grip != self.openings[ARMS[arm]]:
                initial = self.openings[ARMS[arm]]
                for width in ((initial + self.grip) / 2, self.grip):
                    widths = list(self.openings)
                    widths[ARMS[arm]] = float(width)
                    variant, _ = self.planner.solve(arm, method, tcp, self.duration, self.q, widths,
                                                    self.table, int(round(-1000 * self.offset[2])))
                    if variant.report["arm_gap_m"] < plan.report["arm_gap_m"]:
                        plan.report["arm_gap_m"] = variant.report["arm_gap_m"]
        except MoveJRefused as exc:
            self.log(dict(event, reason=exc.reason, **exc.details()))
            return None, f"{method}: " + str(exc).replace("joint interpolation", "the predicted path")
        if plan is None:
            self.log(dict(event, reason="vendor", message=why))
            return None, why
        at = plan.trace.centers[-1]
        predicted = plan.trace.rotations[-1] @ self.frame
        angle = float(np.degrees(Rotation.from_matrix(predicted.T @ rotation).magnitude()))
        distance = float(np.linalg.norm(at - point))
        self.log(dict(event, reason="skipped" if plan.skipped else "planned", predicted_m=at.tolist(),
                      predicted_angles=shown_angles(predicted), error_m=distance, error_deg=angle, **plan.report))
        # Upstream uses six weights. TRON2 adds the second upper-arm rotation.
        start = ARMS[arm] * 7
        joints = plan.samples[:, start:start + 7]
        weights = np.insert(ik.TRAVEL_WEIGHTS, 2, ik.TRAVEL_WEIGHTS[2])
        cost = float(weights @ np.abs(np.diff(joints, axis=0)).sum(axis=0))
        return Route(plan, rotation, flipped, at, shown_angles(predicted), distance, angle, cost), ""

    def choose(self, arm, point, rotation, path, flip):
        reasons = []
        for kind in (("line", "swing") if path == "auto" else (path,)):
            if flip:
                self._prefetch([(arm, point, rotation), (arm, point, finger_flip(rotation))], kind)
            available = []
            for flipped in ((False, True) if flip else (False,)):
                rot = finger_flip(rotation) if flipped else rotation
                route, why = self._try(arm, point, rot, kind, flipped, False)
                if route is None:
                    reasons.append(why)
                    continue
                report = route.preview.report
                if kind == "swing" and path == "auto" and (
                        report["off_m"] > driver.SWING_OFF_M or report["dip_m"] > driver.SWING_DIP_M):
                    reasons.append(f"MoveP would curve {100*report['off_m']:.1f} cm off line and dip "
                                   f"{100*report['dip_m']:.1f} cm. Use a waypoint or explicitly preview swing.")
                    continue
                available.append(route)
                if route.preview.skipped:
                    break
            if available:
                return min(available, key=lambda r: r.rank), reasons
        return None, reasons

    def alternative(self, arm, point, want, rotation, path):
        # Report one verified option. These probes never dispatch or alter a request.
        other = "right" if arm == "left" else "left"
        pitch, yaw, roll = want
        tilt = 75. if pitch >= 85 else 90.
        options = [(arm, point, rotation_of(tilt, yaw, roll)),
                   (arm, point + [0., 0., .05], rotation), (other, point, rotation)]
        if path == "swing":
            options = [(arm, point, rotation)]
        self._prefetch(options, "line")
        for side, xyz, rot in options:
            route, _ = self._try(side, xyz, rot, "line", False, True)
            if route and route.rank[0] < 2:
                return [f"{side} path='line' xyz={tuple(np.round(xyz, 4).tolist())}, "
                        f"pitch/yaw/roll={shown_angles(rot)}"]
        return []
