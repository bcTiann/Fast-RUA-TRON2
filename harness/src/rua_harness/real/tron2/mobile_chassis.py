"""LimX chassis I/O. Every drive uses the bridge SDK, with no GUI dependency."""

import json
import math
import threading
import time
from http.client import HTTPConnection, HTTPException
from types import SimpleNamespace

import websocket

from .mobile_odometry import ZERO, RelativeMove, clock_scale

BASE = "request_chassis_state"
DRIVE = "request_chassis_move"
PERIOD = 0.025
FRESH = {"mode": 1.6, BASE: 0.35}


def _mode(host, status_port=8888):
    conn = HTTPConnection(host, status_port, timeout=2)
    try:
        conn.request("GET", "/get_robot_info")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("Controller status unavailable")
        info = json.loads(response.read(65537))
        if not isinstance(info, dict):
            raise ValueError("Invalid controller status")
        return info
    except HTTPException as exc:
        raise OSError("Incomplete controller response") from exc
    finally:
        conn.close()


def _reply(packet, robot_id):
    if not isinstance(packet, dict) or packet.get("accid") != robot_id:
        raise ValueError("Chassis reply ID mismatch")
    data = packet.get("data")
    if not isinstance(data, dict) or data.get("result") != "success":
        raise RuntimeError("Chassis request rejected")
    return data


def _velocity(packet, robot_id):
    data = _reply(packet, robot_id)
    if "linear_x" in data or "angular_z" in data:
        pair = [data.get("linear_x"), data.get("angular_z")]
    else:
        pair = data.get("data")
    stamp = data.get("timestamp")
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(type(x) in (int, float) and math.isfinite(x) for x in (*pair, stamp))
    ):
        raise ValueError("Invalid chassis sample")
    return {"vx": pair[0], "wz": pair[1], "stamp": stamp}


class Feedback:
    """No actuator calls. All expiry times use the Mac monotonic clock."""

    def __init__(self, client, host, cancelled, status_port=8888):
        self.status_port = status_port
        self.host, self.cancelled = host, cancelled
        self.client = client
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.latest = {}
        self.error = None
        self.pending = []

    def worker(self, topic):
        try:
            if topic == "mode":
                while not self.done.is_set():
                    started = time.monotonic()
                    self.update(topic, _mode(self.host, self.status_port), started)
                    self.done.wait(0.6)
            else:
                while not self.done.is_set():
                    started = time.monotonic()
                    packet = self.client.request(BASE, {}, timeout_sec=0.25)
                    row = _velocity(packet, self.client.accid)
                    self.update(BASE, row, started)
                    self.done.wait(max(0, started + PERIOD - time.monotonic()))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            websocket.WebSocketException,
        ) as exc:
            with self.lock:
                self.error = f"{topic} 读取失败 · {exc}"

    def update(self, topic, row, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            if topic == BASE and BASE in self.latest:
                previous = self.latest[BASE][1]["stamp"]
                if row["stamp"] == previous:
                    return  # repeated timestamps do not renew feedback
                if row["stamp"] < previous:
                    raise RuntimeError("速度时间戳回退")
            if topic == BASE:
                self.pending.append((now, row))
            self.latest[topic] = (now, row)

    def start(self):
        for key in FRESH:
            threading.Thread(target=self.worker, args=(key,), daemon=True).start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.cancelled.is_set():
                raise InterruptedError("Drive cancelled")
            with self.lock:
                if self.error:
                    raise RuntimeError(self.error)
                if (
                    self.latest.keys() == FRESH.keys()
                    and len(self.pending) >= 6
                    and self.pending[-1][0] - self.pending[0][0] >= 0.25
                ):
                    return
            time.sleep(0.02)
        raise TimeoutError("未取得逐际模式或连续速度反馈，请核对主控连接")

    def sample(self, now):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            rows = self.latest.copy()
            batch, self.pending = self.pending, []
        for key, limit in FRESH.items():
            if now - rows[key][0] > limit:
                raise RuntimeError(f"{key} 已 {now - rows[key][0]:.2f} 秒未更新")
        data = {k: v for k, (_, v) in rows.items()}
        data["samples"] = batch
        return data


class Chassis:
    """One episode. Cancellation persists until a new episode establishes its origin."""

    def __init__(self, client, host, status_port=8888):
        self.status_port = status_port
        self.client, self.host = client, host
        self.cancelled = threading.Event()

    def sample(self, feedback):
        data = feedback.sample(time.monotonic())
        info = data["mode"]
        if info.get("sn") != self.client.accid:
            raise ValueError("Controller and calibration IDs differ")
        if not (
            info.get("working_mode") == "developer_mode"
            and info.get("working_mode_valid") is True
            and info.get("robot_state") in ("ST_DEVED", "ST_HOLDING")
        ):
            raise RuntimeError("High Level Dev required")
        return data

    def send(self, payload):
        if payload != ZERO and self.cancelled.is_set():
            raise InterruptedError("Drive cancelled")
        if payload.keys() != ZERO.keys() or not all(
            type(v) in (int, float) and abs(v) <= 1 for v in payload.values()
        ):
            raise ValueError("Invalid chassis velocity")
        _reply(self.client.request(DRIVE, payload, timeout_sec=0.16), self.client.accid)

    def run(self, perform):
        feedback = Feedback(self.client, self.host, self.cancelled, self.status_port)
        try:
            feedback.start()
            initial = self.sample(feedback)
            scale = clock_scale(initial["samples"])
            last = initial[BASE]

            def move(vector):
                nonlocal last
                plan = RelativeMove(vector, time.monotonic(), scale)
                plan.odom.last = last
                try:
                    self.execute(feedback, plan)
                finally:
                    self.send(ZERO)
                last = plan.odom.last
                return SimpleNamespace(
                    delta=plan.delta, reached=plan.reached(), blocked=False, reason=plan.failure
                )

            return perform(move)
        finally:
            feedback.done.set()

    def execute(self, feedback, plan):
        previous = None
        while not self.cancelled.is_set():
            now = time.monotonic()
            if previous is not None and now - previous > 0.22:
                raise RuntimeError("Chassis send interval exceeded")
            previous = now
            data = self.sample(feedback)
            payload = plan.step(now, data[BASE], [row for _, row in data["samples"]])
            if payload is None:
                return
            self.send(payload)
            self.cancelled.wait(max(0.0, now + PERIOD - time.monotonic()))
        raise InterruptedError("Drive cancelled")
