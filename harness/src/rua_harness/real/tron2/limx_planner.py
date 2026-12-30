"""Read-only MoveP / MoveL preview via the same isolated LimX library as TRON2 Studio."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
from pathlib import Path
import select
import subprocess
from time import monotonic

import numpy as np

from .self_collision import MoveJPath, MoveJTrace, Tron2MoveJCollisionCheck

# Studio's movep.cpp runs at 300 Hz. Both planners use 14 joints, never the head.
HZ = 300
METHODS = {"line": "MoveL", "swing": "MoveP"}
ARMS = {"left": 0, "right": 1}
ERRORS = {
    "MoveP": {4: "start", 7: "IK", 8: "joint limit", 9: "bounds", 11: "iteration limit", 12: "time"},
    "MoveL": {4: "start", 5: "wrist", 6: "start", 9: "IK", 10: "joint limit", 11: "bounds",
              12: "position tolerance", 13: "wrist", 14: "path tolerance"},
}


class OfflineError(RuntimeError):
    """Transport or protocol failure, distinct from a rejected plan."""


@dataclass
class Preview:
    method: str
    tcp: list[float]
    duration: float
    samples: np.ndarray
    trace: MoveJTrace
    report: dict
    skipped: bool = False


class LimXPlanner:
    """Single-consumer pipe. Never open a robot connection or resend a failed request."""

    def __init__(self, names, calibration, script=None, *, bridge=None):
        self.bridge = bridge
        default = Path.cwd().parent / "RoboDojo-TRON2/env/robot_manager/tron2_arm/movep.sh"
        self.script = Path(script or os.environ.get("TRON2_LIMX_PLANNER", default)).expanduser()
        self.checker = Tron2MoveJCollisionCheck(tuple(names), calibration)
        self.proc = None
        self.cache = OrderedDict()
        self.pending = {}

    def close(self):
        p, self.proc = self.proc, None
        if p is not None:
            p.stdin.close()
            try:
                p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()

    @staticmethod
    def _parse(data):
        header, sep, body = data.partition(b"\n")
        fields = header.split(maxsplit=3)
        if not sep or len(fields) < 3 or fields[0] != b"MOVE":
            raise OfflineError("Invalid Mac preview header")
        code, count = map(int, fields[1:3])
        if code:
            if count or body:
                raise OfflineError("Unexpected trajectory on failed preview")
            return code, None, fields[3].decode(errors="replace") if len(fields) > 3 else ""
        if not 2 <= count <= 30001 or len(body) != count * 14 * 8:
            raise OfflineError("Invalid Mac preview trajectory")
        return 0, np.frombuffer(body, "<f8").reshape(count, 14), ""

    def prefetch(self, payloads):
        # Prefetch exact vendor outputs only. solve() still checks all samples,
        # the table, current fingers, and both arms for every candidate it uses.
        self.pending.clear()
        if not getattr(self.bridge, "batch_preview", False):
            return
        keys = list(dict.fromkeys(tuple(p) for p in payloads if tuple(p) not in self.cache))
        if len(keys) < 2:
            return
        if (len(keys) > 3 or any(len(k) != 23 or not np.isfinite(k).all() for k in keys)):
            raise OfflineError("Invalid preview batch")
        try:
            reply = self.bridge.request("POST", "/limx-preview-batch", data={"payloads": keys}, timeout=65.)
            data = reply.content
            decoded = {}
            pos = 0
            for key in keys:
                size = int.from_bytes(data[pos:pos+4], "big")
                pos += 4
                if not 1 <= size <= 4_000_000 or pos + size > len(data):
                    raise OfflineError("Invalid batch frame length")
                decoded[key] = self._parse(data[pos:pos+size])
                pos += size
            if pos != len(data):
                raise OfflineError("Unexpected preview batch tail")
            self.pending = decoded
        except (ValueError, RuntimeError, OSError) as exc:
            raise OfflineError(str(exc)) from exc

    def _exchange(self, payload):
        if self.bridge is not None:
            # This endpoint only runs Plan(). No SDK commands and no automatic retries.
            try:
                reply = self.bridge.request("POST", "/limx-preview", data={"payload": payload}, timeout=65.)
            except RuntimeError as exc:
                raise OfflineError(str(exc)) from exc
            return self._parse(reply.content)
        if self.proc is None:
            if not self.script.is_file():
                raise OfflineError(f"LimX preview launcher not found at {self.script}")
            self.proc = subprocess.Popen(["bash", str(self.script)], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, bufsize=0)
        p = self.proc
        # The namespace launcher prints a banner before the first MOVE header.
        p.stdin.write((" ".join(map(str, payload)) + "\n").encode("ascii"))
        buf = bytearray()
        deadline = monotonic() + 60
        size = None
        while size is None or len(buf) < size:
            if not select.select([p.stdout], [], [], max(0, deadline - monotonic()))[0]:
                raise OfflineError("LimX preview timed out")
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                raise OfflineError("LimX preview disconnected")
            buf.extend(chunk)
            while size is None and b"\n" in buf:
                line, _, buf = buf.partition(b"\n")
                if not line.startswith(b"MOVE "):
                    continue
                fields = line.split(maxsplit=3)
                code, count = map(int, fields[1:3])
                if code:
                    return code, None, fields[3].decode(errors="replace") if len(fields) > 3 else ""
                if not 2 <= count <= 30001:
                    raise OfflineError("Invalid LimX sample count")
                size = count * 14 * 8
        return 0, np.frombuffer(buf, "<f8").reshape(count, 14), ""

    def solve(self, arm, method, tcp, duration, q, openings, table, offset_mm):
        group = ARMS[arm] + (2 if method == "MoveL" else 0)
        seed = np.asarray(q, dtype=float)
        payload = [group, duration, *seed[:14].tolist(), *tcp]
        if seed.shape != (16,) or len(tcp) != 7 or not np.isfinite(payload).all() or duration <= 0:
            raise ValueError("Invalid LimX planning input")
        try:
            # Only the exact-input vendor result is reusable. Always recheck
            # current fingers, head, table, and scene even on an exact match.
            key = tuple(payload)
            if key not in self.cache:
                self.cache[key] = self.pending.pop(key) if key in self.pending else self._exchange(payload)
                if len(self.cache) > 32:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            code, rows, why = self.cache[key]
        except (OSError, ValueError, OfflineError) as exc:
            self.close()
            raise OfflineError(str(exc)) from exc
        if code == -1:  # LimX command similarity filter: already at this pose.
            rows = np.tile(seed[:14], (2, 1))
        elif code:
            label = ERRORS[method].get(code, "planner rejection")
            return None, f"{method} {label} ({code}) {why[:240]}".strip()
        other = slice(7, 14) if arm == "left" else slice(0, 7)
        if (not np.isfinite(rows).all() or not np.allclose(rows[0], seed[:14], atol=1e-8, rtol=0)
                or not np.allclose(rows[:, other], seed[other], atol=1e-8, rtol=0)):
            self.cache.pop(key, None)
            raise OfflineError("LimX samples disagree with start or stationary arm")
        trace = MoveJTrace()
        geometry = MoveJPath(arm, "auto", offset_mm, table, trace)
        report = self.checker.check(seed, rows[-1], openings, geometry, samples=rows)
        return Preview(method, tcp, duration, rows, trace, report, code == -1), ""
