"""One on-demand, local-only planning guest per runtime. No SDK or robot access."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
from threading import Thread

from .mac_preview import MacPreview


def _socket(folder):
    root = Path.home() / ".cache" / "tron2-preview"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise PermissionError(f"Expected a private directory: {root}")
    return root / (hashlib.sha256(os.fsencode(folder.resolve())).hexdigest()[:16] + ".sock")


def _request(path, command):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(65)
        sock.connect(str(path))
        sock.sendall(json.dumps(command, allow_nan=False).encode() + b"\n")
        with sock.makefile("rb") as stream:
            header = stream.readline(2048)
            if not header.startswith(b"OK "):
                raise RuntimeError(header.decode(errors="replace").strip() or "Preview disconnected")
            size = int(header[3:])
            if not 0 < size <= 5_000_000:
                raise RuntimeError("Invalid preview size")
            data = stream.read(size)
            if len(data) != size:
                raise RuntimeError("Incomplete preview")
            return data


def _serve(folder):
    path = _socket(folder)
    os.umask(0o077)
    with MacPreview(folder) as guest, socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        try:
            server.listen(8)
            print("ready", flush=True)
            sys.stdout.close()
            while True:
                conn, _ = server.accept()
                with conn:
                    conn.settimeout(5)
                    try:
                        with conn.makefile("rb") as stream:
                            line = stream.readline(4097)
                        if len(line) > 4096 or not line.endswith(b"\n"):
                            continue
                        command = json.loads(line)
                        if command == "stop":
                            guest.close()
                            conn.sendall(b"OK 7\nstopped")
                            return
                        if guest.proc.poll() is not None:
                            raise RuntimeError("Guest exited")
                        if command == "status":
                            data = f"ready pid={os.getpid()} guest={guest.proc.pid}".encode()
                        elif isinstance(command, dict):
                            data = guest.plan(command)
                        else:
                            raise ValueError("Unknown preview operation")
                        conn.sendall(f"OK {len(data)}\n".encode() + data)
                    except (ValueError, RuntimeError, OSError) as exc:
                        try:
                            conn.sendall(f"ERROR {exc}\n".encode())
                        except OSError:
                            pass
                        if guest.proc is None or guest.proc.poll() is not None:
                            return
        finally:
            path.unlink(missing_ok=True)


def control(folder, action):
    path = _socket(folder)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return _request(path, "stop" if action == "stop" else "status").decode()
        except (FileNotFoundError, ConnectionRefusedError):
            if action != "start":
                return "stopped"
        path.unlink(missing_ok=True)
        log = path.with_suffix(".log")
        with log.open("ab") as errors:
            proc = subprocess.Popen(
                [sys.executable, "-m", __spec__.name, str(folder.resolve())],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                start_new_session=True, cwd=Path.home(),
                env={"HOME": str(Path.home()), "PATH": "/usr/bin:/bin",
                     "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
            )
        Thread(target=proc.wait, daemon=True).start()
        with proc.stdout:
            if not select.select([proc.stdout], [], [], 35)[0] or proc.stdout.readline() != b"ready\n":
                proc.terminate()
                raise RuntimeError(f"Preview startup failed. See {log}")
        return "started · " + _request(path, "status").decode()


class SharedPreview:
    def __init__(self, folder):
        self.path = _socket(folder)
        self.status = control(folder, "start")

    def plan(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected preview payload")
        return _request(self.path, {"payload": request.get("payload")})


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))
