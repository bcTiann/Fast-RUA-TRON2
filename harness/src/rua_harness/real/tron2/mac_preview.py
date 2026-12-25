"""One offline, networkless Apple Virtualization guest for LimX planning."""

from __future__ import annotations

import base64
from contextlib import suppress
import hashlib
import math
import os
from pathlib import Path
import platform
import secrets
import select
import subprocess
import sys
from threading import Lock
from time import monotonic


def preview_runtime():
    folder = Path(os.environ.get("TRON2_PREVIEW_DIR", "~/.local/share/tron2-limx-arm64")).expanduser()
    mode = os.environ.get("TRON2_LIMX_PREVIEW", "auto")
    if mode not in ("auto", "mac", "qemu"):
        raise ValueError("TRON2_LIMX_PREVIEW must be auto, mac or qemu")
    if mode == "qemu" or (mode == "auto" and not folder.is_dir()):
        return None
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Mac preview requires Apple silicon")
    return folder


class MacPreview:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = Lock()
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            [self.folder / "preview", self.folder / "Image", self.folder / "linux.cpio"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, start_new_session=True,
        )
        try:
            deadline = monotonic() + 30
            while self._line(deadline).strip() != b"ARM64_READY":
                pass
        except BaseException:
            self.close()
            raise
        return self

    def _line(self, deadline):
        p = self.proc
        buf = bytearray()
        while True:
            if not select.select([p.stdout], [], [], max(0, deadline - monotonic()))[0]:
                raise TimeoutError("Mac LimX preview timed out")
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Mac LimX preview stopped unexpectedly")
            buf.extend(chunk)
            if len(buf) > 5_000_000:
                raise RuntimeError("Oversized Mac LimX response")
            if buf.endswith(b"\n"):
                # Early boot can deliver several kernel messages in one read.
                return bytes(buf).rstrip(b"\r\n").rsplit(b"\n", 1)[-1]

    def plan(self, request):
        args = request.get("payload")
        if (not isinstance(args, list) or len(args) != 23 or
                not all(type(v) in (int, float) and abs(v) < 1e9 and math.isfinite(v) for v in args) or
                type(args[0]) is not int or args[0] not in range(4) or not 0 < args[1] <= 100):
            raise ValueError("Expected group, seconds, 14 joints and 7 TCP values")
        payload = (" ".join(map(str, args)) + "\n").encode("ascii")
        tag = secrets.token_hex(12).encode()
        packet = tag + b" " + hashlib.sha256(payload).hexdigest().encode() + b" " + payload
        with self.lock:
            if self.proc is None:
                raise RuntimeError("Mac preview is offline")
            try:
                if self.proc.stdin.write(packet) != len(packet):
                    raise RuntimeError("Incomplete Mac preview request")
                key, digest, encoded = self._line(monotonic() + 60).split(b" ", 2)
                body = base64.b64decode(encoded, validate=True)
                if key != tag or hashlib.sha256(body).hexdigest().encode() != digest:
                    raise RuntimeError("Mismatched Mac preview response")
                return body
            except (ValueError, RuntimeError, OSError) as exc:
                self.close()
                raise RuntimeError(f"Mac preview failed: {exc}") from exc

    def close(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        with suppress(OSError):
            p.stdin.write(b"QUIT\n")
        p.stdin.close()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        finally:
            p.stdout.close()

    def __exit__(self, *exc):
        self.close()
