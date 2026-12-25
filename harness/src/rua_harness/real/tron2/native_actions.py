"""TRON2 conversions for the pinned Fast-RUA motion API. No SDK transport here."""
from __future__ import annotations

import math
import time

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.motion import driver, ik
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Waited

STEP_S = ROBODOJO.step_s
DEFAULT_STEPS = round(600 / STEP_S)


def opening(value):
    try:
        return round(100 * driver.parse_opening(value))
    except driver.MotionError as exc:
        raise ValueError(str(exc)) from exc


def width(opening):
    # Piecewise-linear estimate from the pad-centre measurements used in chapter 5.
    return float(np.interp(opening, [0, .5, .6, .8, .94, 1.], [0, .0425, .0511, .068, .0793, .084]))


def ticks(seconds):
    return math.ceil(seconds / STEP_S - 1e-9)


class ActionClock:
    """Charge commanded motion time, excluding model, planner and transport overhead."""

    rig = ROBODOJO

    def __init__(self, limit, log):
        self.log = log
        if type(limit) is not int or limit < 1:
            raise ValueError("max_steps must be a positive integer")
        self.limit, self.used = limit, 0

    @property
    def left(self):
        return self.limit - self.used

    def require(self, n):
        if n > self.left:
            raise CallFailed("NotExecuted", f"Need {n} action steps, only {self.left} left.")

    def send(self):
        # Driver.wait advances empty actions. The controller already holds the pose.
        self.deadline += STEP_S
        time.sleep(max(0., self.deadline - time.monotonic()))
        self.used += 1

    def wait(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise ValueError("wait(n) expects a whole number of steps, 1..200")
        if 1 <= n <= 200:
            self.require(n)
        self.deadline = time.monotonic()
        try:
            steps = driver.Driver.wait(self, n)
        except driver.MotionError as exc:
            raise ValueError(str(exc)) from exc
        return Waited(steps=steps, steps_left=self.left, step_s=STEP_S)


def gentle_duration(duration, distance, radians):
    # Native MoveL/P accept one duration, not a sampled velocity profile.
    # Stretch it in proportion to Fast-RUA's uniform / cruising action counts.
    uniform, normal = ik.SPEEDS["v1"], ik.SPEEDS["v2"]
    ends = max(distance / uniform.line_m, radians / uniform.line_rad)
    fast = max(distance / normal.cruise_m, radians / normal.cruise_rad)
    slow_count = len(ik._profile(ends, ends, uniform.ramp))
    normal_count = len(ik._profile(ends, fast, normal.ramp))
    return duration * slow_count / normal_count


def endpoint_feedback(move, predicted, before, measured, contact):
    # A local prediction is not a synchronized motor command. Label this estimate
    # explicitly and keep it separate from the requested-target residual.
    short = predicted - measured
    lag = float(np.linalg.norm(short))
    move.lag_mm = round(1000 * lag)
    move.blocked = lag > driver.BLOCK_LAG_M
    if move.blocked:
        way = driver.held_way(short, np.asarray(move.target) - before)
        move.notes.append(f"Estimated lag {move.lag_mm} mm ({way}) vs preview. Contact unconfirmed.")
        if not contact and move.lag_mm > round(1000 * driver.RAISE_LAG_M):
            move.halt = "Blocked"


# Same LimX Candy init_joints and tron2_env _second_joint as Studio prepare.py.
SPREAD = (
    0.000999913,
    -0.00449967,
    1.482,
    -1.57,
    0.0036,
    0.00289989,
    -0.00160009,
    0.0415001,
    0.1279,
    -1.4808,
    -1.57,
    -0.00739986,
    0.0151,
    -0.0624998,
)
PREPARE = (
    0.026899,
    0.2612,
    -0.02709991,
    -1.5477003,
    0.265,
    0.0180999,
    -0.0614999,
    0.008999,
    -0.269,
    0.02069998,
    -1.5567001,
    -0.254,
    -0.02309972,
    0.06469989,
)


def prepare_stages(joints, arms, heights):
    """Apply the pendant's folded / low start rule to the requested arms only."""
    selected = [i for i, a in enumerate(("left", "right")) if a in arms]
    q = np.asarray(joints[:14], float).reshape(2, 7)
    folded = all(abs(q[i, 0]) < .1 and abs(q[i, 3]) < .2 for i in selected)
    spread = folded or min(heights[a] for a in arms) < -.60
    for waypoint in ((SPREAD, PREPARE) if spread else (PREPARE,)):
        target = q.copy()
        target[selected] = np.asarray(waypoint).reshape(2, 7)[selected]
        if np.max(np.abs(target - q)) > np.deg2rad(1.):
            yield target.ravel()
            q = target
