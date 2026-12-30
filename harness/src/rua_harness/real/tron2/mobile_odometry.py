"""560 relative pose controller. Inputs only, no network or motion I/O."""

import math
from collections import deque

ZERO = {"x": 0.0, "y": 0.0, "yaw": 0.0}

AXES = ("x", "y", "yaw")
POSITION_TOL = 0.020
ANGLE_TOL = 2.0
MIN_MOVE = (0.0325, 0.0325, 2.0)
ORIGIN = (0.0, 0.0, 0.0)


def difference(a, b):
    return tuple(x - y for x, y in zip(a, b))


def clock_scale(samples):
    """Seconds per device timestamp unit. Verify against elapsed host time before driving."""
    if not samples:
        raise ValueError("缺少逐际速度采样，未发运动指令")
    t0, first = samples[0]
    t1, last = samples[-1]
    if t1 - t0 >= 0.20:
        ratio = (last["stamp"] - first["stamp"]) / (t1 - t0)
        for scale in (1.0, 0.001):
            if 0.65 < ratio * scale < 1.35:
                return scale
    raise ValueError("无法确定逐际速度时间戳单位，未发运动指令")


class Odometry:
    """Integrate every distinct SDK sample, including coasting after a zero command."""

    def __init__(self, scale):
        self.scale = scale
        self.last = None
        self.pose = ORIGIN

    def update(self, row, axis, sign):
        prev = self.last
        self.last = row
        if prev is None:
            return
        dt = (row["stamp"] - prev["stamp"]) * self.scale
        if dt == 0:
            return
        if not 0 < dt <= 0.22:
            raise RuntimeError("逐际速度时间戳跳变或缺帧，积分中止")

        # In parallel mode 560 reports rolling speed in linear_x. It carries
        # no steering direction. Only the active signed single axis is known.
        def linear(r):
            v = r["vx"]
            if abs(v) < 0.005 or axis == 2:
                return 0.0
            return sign * abs(v) if axis == 1 else v

        ds = 0.5 * (linear(prev) + linear(row)) * dt
        turn = 0.5 * (prev["wz"] + row["wz"]) * dt
        x, y, h = self.pose
        angle = math.radians(h) + turn / 2
        if axis == 1:
            angle += math.pi / 2
        self.pose = (
            x + ds * math.cos(angle),
            y + ds * math.sin(angle),
            h + math.degrees(turn),
        )


class RelativeMove:
    """A single continuous approach and a latched stop per requested body axis."""

    def __init__(self, vector, now, scale=1.0):
        self.target = vector
        self.axes = deque(i for i, x in enumerate(vector) if x)
        for i in self.axes:
            if abs(vector[i]) <= MIN_MOVE[i]:
                raise ValueError(f"{AXES[i]} 目标过小，低于当前制动控制范围")
        self.odom = Odometry(scale)
        self.failure = None
        self.reset_stage(now)

    @property
    def delta(self):
        return self.odom.pose

    def reset_stage(self, now):
        self.braking = None
        self.quiet = None
        self.quiet_samples = 0
        self.best = -math.inf
        self.progress = self.last_tick = now
        self.ratio = 0.0
        self.engaged = False

    def endpoint_ok(self):
        dx, dy, da = difference(self.delta, self.target)
        return math.hypot(dx, dy) <= POSITION_TOL and abs(da) <= ANGLE_TOL

    def reached(self):
        return not self.axes and not self.failure and self.endpoint_ok()

    def track_stop(self, sample):
        # Only distinct, post-brake device readings can confirm a stop.
        if abs(sample["vx"]) > 0.012 or abs(sample["wz"]) > 0.018:
            self.quiet = None
            self.quiet_samples = 0
        else:
            if self.quiet is None:
                self.quiet = sample["stamp"]
            self.quiet_samples += 1

    def settle(self, now):
        quiet_for = 0.0 if self.quiet is None else (self.odom.last["stamp"] - self.quiet) * self.odom.scale
        if self.quiet_samples < 6 or quiet_for < 0.20 or now - self.braking < 0.50:
            if now - self.braking > 4.0:
                raise RuntimeError("已请求零速，逐际速度反馈未能确认停稳")
            return ZERO
        i = self.axes.popleft()
        if abs(self.delta[i] - self.target[i]) > (ANGLE_TOL if i == 2 else POSITION_TOL):
            self.failure = f"{AXES[i]} 停稳后估计偏差超出范围"
        if self.failure or not self.axes:
            return None
        self.reset_stage(now)
        return ZERO

    def step(self, now, speed, samples=()):
        if not self.axes or self.failure:
            return None
        i = self.axes[0]
        sign = math.copysign(1.0, self.target[i])
        for sample in samples or (speed,):
            if self.odom.last is not None and sample["stamp"] == self.odom.last["stamp"]:
                continue
            self.odom.update(sample, i, sign)
            if self.braking is not None:
                self.track_stop(sample)
        if self.braking is not None:
            return self.settle(now)
        raw = sign * self.delta[i]
        if raw > self.best + (0.35 if i == 2 else 0.004):
            self.best, self.progress = raw, now
        if raw < (-2.0 if i == 2 else -0.025):
            raise RuntimeError(f"{AXES[i]} 反馈与运动方向相反")
        if now - self.progress > (1.0 if self.engaged else 5.0):
            raise RuntimeError(f"{AXES[i]} 缺少有效速度进展，停止并核对底盘")
        rate = abs(math.degrees(speed["wz"])) if i == 2 else abs(speed["vx"])
        self.engaged |= rate > (1.0 if i == 2 else 0.018)
        left = abs(self.target[i]) - raw
        # 560 traces show ~44 mm after zero from 0.20 m/s. Predict ONLY
        # future coasting. Continue integrating during braking.
        coast = rate * (0.20 if i == 2 else 0.22)
        if left <= max(0.12 if i == 2 else 0.0015, coast):
            self.braking = now
            return ZERO
        dt = min(0.06, now - self.last_tick)
        self.last_tick = now
        low, high, k = ((0.065, 0.18, 1.65), (0.075, 0.20, 1.65), (0.070, 0.16, 0.020))[i]
        wanted = max(low, min(high, left * k))
        if i == 1 and not self.engaged:
            # The parallel mode entry threshold is higher than its hold speed.
            self.ratio = 0.20
        else:
            self.ratio = max(low, min(self.ratio + 0.70 * dt, max(self.ratio - 0.55 * dt, wanted)))
        return {**ZERO, AXES[i]: sign * self.ratio}
