"""RoboCasa coordinates relative to the initial TRON2 arm base. Metres, degrees."""

import math
from dataclasses import dataclass
from numbers import Real

from .mobile_odometry import ANGLE_TOL, MIN_MOVE, POSITION_TOL

PIVOT = 0.2114244  # DAM_TRON2B base_Link ahead of chassis_Link, metres
DRIVE_MAX_M = 4.0
ZERO = (0.0, 0.0, 0.0)


def _number(v):
    if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
        raise ValueError("drive expects finite numbers")
    return float(v)


def _wrap(angle):
    # Preserve the requested sign for half turns.
    result = angle % 360
    return result - 360 if result > 180 or (result == 180 and angle < 0) else result


def _rotate(x, y, degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y, s * x + c * y


def _compose(start, delta):
    x, y, h = start
    dx, dy = _rotate(*delta[:2], h)
    return x + dx, y + dy, _wrap(h + delta[2])


def _mount(center, pivot=PIVOT):
    # Both origins are zero at reset, so subtract the *initial* lever arm too.
    x, y, h = center
    dx, dy = _rotate(pivot, 0, h)
    return x + (dx - pivot), y + dy, h


@dataclass(frozen=True)
class Drive:
    reached: bool
    blocked: bool
    at: tuple
    heading: float
    target: tuple
    target_heading: float
    err_mm: float | None
    err_deg: float | None
    segments: tuple
    notes: tuple
    dry_run: bool


class RoboCasaDrive:
    """Bind drive() once. The underlying controller still moves the wheel centre."""

    def __init__(self, run_segments, *, pivot_m=PIVOT):
        self.pivot = _number(pivot_m)
        if self.pivot < 0:
            raise ValueError("robot.pivot_m must be non-negative")
        self.run_segments = run_segments
        self._minimum = MIN_MOVE
        self._position_tol = POSITION_TOL
        self._angle_tol = ANGLE_TOL
        self._center = ZERO

    def state(self):
        """Arm-base (x, y, heading) in the initial episode frame."""
        if self._center is None:
            raise RuntimeError("上次动作中断，积分不完整。请重新建立本局起点")
        return _mount(self._center, self.pivot)

    def _finish_turn(self, actual, target):
        """Account for steering scrub observed during the lateral leg."""
        yaw = _wrap(target[2] - actual[2])
        # Desired wheel centre relative to the measured one, in the body
        # frame *now*. A perfectly symmetric turn makes both components zero.
        dx, dy = _rotate(target[0] - actual[0], target[1] - actual[1], -actual[2])
        arm_x, arm_y = _rotate(self.pivot, 0, yaw)
        cross, along = dx + (self.pivot - arm_x), dy - arm_y
        # The final yaw can still contribute this much arm-base error. Only
        # correct cross-track drift that consumes the remaining position budget.
        margin = 2 * self.pivot * math.sin(math.radians(self._angle_tol) / 2)
        budget = self._position_tol - margin
        return (
            cross if abs(cross) > max(self._minimum[0], budget) else 0.0,
            along if abs(along) > max(self._minimum[1], budget) else 0.0,
            yaw if abs(yaw) > self._angle_tol else 0.0,
        )

    def _plan(self, forward, left, turn, absolute):
        notes, segments = [], []
        # A tiny heading error can turn an absolute single-axis move into
        # (0.30 m, 0.001 m). Keep the requested endpoint for the final check.
        if absolute:
            forward, left = (0.0 if abs(v) < 1e-12 else v for v in (forward, left))
            small_f = forward if abs(forward) <= self._minimum[0] else 0.0
            small_l = left if abs(left) <= self._minimum[1] else 0.0
            if 0 < math.hypot(small_f, small_l) <= self._position_tol:
                notes.append("绝对目标中的微小分量已在容差内，保留在最终误差中")
                forward, left = forward - small_f, left - small_l
        if forward or left:
            segments.append((forward, left, 0.0))
        if turn:
            # In the halfway heading the chord from the old to the required
            # wheel centre is exactly lateral. No global X/Y correction needed.
            side = -2 * self.pivot * math.sin(math.radians(turn) / 2)
            if abs(side) <= self._minimum[1]:
                if abs(side) > self._position_tol:
                    raise ValueError("补偿横移低于控制器下限且偏移超出容差，未移动")
                notes.append(f"小角度仅绕轮组旋转，预计基座偏移 {abs(side) * 1000:.1f} mm")
                segments.append((0.0, 0.0, turn))
            else:
                segments.extend(((0.0, 0.0, turn / 2), (0.0, side, 0.0), (0.0, 0.0, turn / 2)))
        for part in segments:
            for v, threshold, axis in zip(part, self._minimum, ("x", "y", "yaw")):
                if v and abs(v) <= threshold:
                    raise ValueError(f"{axis} 目标过小，低于当前制动控制范围，未移动")
        return tuple(segments), notes

    def drive(
        self,
        forward=0.0,
        left=0.0,
        turn=0.0,
        *,
        to=None,
        heading=None,
        about=None,
        dry_run=False,
    ):
        """Move the arm-base projection. Turn compensation matches endpoints only."""
        if about is not None:
            raise NotImplementedError("about= requires continuous hinge tracking")
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be a boolean")
        start = self.state()
        forward, left, turn = map(_number, (forward, left, turn))
        if to is not None or heading is not None:
            if forward or left or turn:
                raise ValueError("use forward/left/turn or to/heading, not both")
            if to is not None:
                if not isinstance(to, (list, tuple)) or len(to) != 2:
                    raise ValueError("to requires (x, y)")
                x, y = map(_number, to)
                forward, left = _rotate(x - start[0], y - start[1], -start[2])
            if heading is not None:
                turn = _number(heading) - start[2]
        if math.hypot(forward, left) > DRIVE_MAX_M + 1e-12:
            raise ValueError("drive: at most 4 m per call")
        turn = _wrap(turn)
        target = _compose(start, (forward, left, turn))
        if heading is not None and abs(turn) <= self._angle_tol:
            turn = 0.0
        segments, notes = self._plan(forward, left, turn, to is not None)

        def result(at, parts, ok=True, blocked=False):
            mm = 1000 * math.dist(at[:2], target[:2])
            deg = abs(_wrap(at[2] - target[2]))
            arrived = mm <= 1000 * self._position_tol and deg <= self._angle_tol
            return Drive(
                bool(ok and not blocked and (dry_run or arrived)),
                bool(blocked),
                at[:2],
                at[2],
                target[:2],
                target[2],
                None if dry_run else mm,
                None if dry_run else deg,
                tuple(parts),
                tuple(notes),
                dry_run,
            )

        if dry_run or not segments:
            return result(start, segments)

        def perform(move):
            actual = start
            issued = []
            for i, part in enumerate(segments):
                # Correct the last half-turn using settled feedback, including
                # any angular drift during lateral motion.
                if i == len(segments) - 1 and part[2] and i >= 2:
                    part = self._finish_turn(actual, target)
                    if not any(part):
                        break
                issued.append(part)
                outcome = move(part)
                self._center = _compose(self._center, outcome.delta)
                actual = self.state()
                if not outcome.reached or outcome.blocked:
                    notes.append(getattr(outcome, "reason", None) or "底盘未到达分段目标")
                    return result(actual, issued, False, outcome.blocked)
            return result(actual, issued)

        try:
            return self.run_segments(perform)
        except BaseException:
            self._center = None
            raise
