"""Keep a read-only dashboard mirror. No control or inference traffic uses this connection."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "output/fast_rua"
MIRROR = DATA / "tron2_wa800"
STATUS = DATA / ".viewer-sync.json"
HOST = "wA800"
REMOTE = "Fast-RUA-TRON2/output/fast_rua/tron2_real"
EPISODE = re.compile(r"[A-Za-z0-9_.-]+-\d{8}T\d{6}(?:-\d+)?")
FILES = ("events.jsonl", "cells.jsonl", "states.jsonl", "result.json", "prompt.md", "transcript.json")
SSH = ["/usr/bin/ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "ServerAliveInterval=12", "-o", "ServerAliveCountMax=3",
       "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes"]


def stamp(path):
    try:
        s = path.stat()
        return s.st_size, s.st_mtime_ns
    except FileNotFoundError:
        return None


def watch():
    """Run on the worker. Send change notifications, not episode contents, on stdout."""
    root = ROOT / "output/fast_rua/tron2_real"
    previous, last = {}, 0
    while True:
        current = {}
        for p in root.iterdir():
            if not EPISODE.fullmatch(p.name) or p.is_symlink() or not p.is_dir():
                continue
            sig = tuple(stamp(p / s) for s in (*FILES, "pictures", "snapshots"))
            if not any(sig):
                continue
            current[p.name] = sig
        changed = sorted((n for n in current if previous.get(n) != current[n]),
                         key=lambda n: n[-15:], reverse=True)
        if changed or time.monotonic() - last >= 8:
            items = []
            for name in changed:
                snaps = root / name / "snapshots"
                latest = max((d.name for d in snaps.iterdir() if d.name.isdecimal() and d.is_dir()),
                             key=int, default="") if snaps.is_dir() else ""
                items.append((name, latest))
            print(json.dumps(items), flush=True)
            last = time.monotonic()
        previous = current
        time.sleep(1.5)


def sync(name, latest, ssh):
    if not EPISODE.fullmatch(name) or (latest and not latest.isdecimal()):
        raise ValueError("Invalid episode or snapshot name")
    dest = MIRROR / name
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError("Unsafe mirror path")
    # rsync publishes completed files by rename. Never delete local history.
    include = [*FILES, "pictures/", "pictures/*.jpg", "pictures/*.png", "pictures/*.jpeg"]
    if latest:
        include += ["snapshots/", f"snapshots/{latest}/", f"snapshots/{latest}/*.png"]
    cmd = ["/usr/bin/rsync", "-rt", "-e", shlex.join(ssh)]
    for item in include:
        cmd.extend(["--include", "/" + item])
    cmd += ["--exclude", "*", f"{HOST}:{REMOTE}/{name}/", str(dest) + "/"]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=120, check=True)


def receive():
    MIRROR.mkdir(parents=True, exist_ok=True)
    # Each process owns its own socket. The task's SSH lease is entirely separate.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="rua-view-") as tmp:
        ssh = [*SSH, "-S", tmp + "/control"]
        command = ('cd "$HOME/Fast-RUA-TRON2" && exec "$HOME/fast-rua-runtime/python/bin/python" '
                   '-Bu harness/scripts/tron2/viewer_sync.py --watch')
        with subprocess.Popen([*ssh, "-M", HOST, command], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                for line in proc.stdout:
                    for name, latest in json.loads(line):
                        sync(name, latest, ssh)
                    tmpfile = STATUS.with_suffix(".tmp")
                    tmpfile.write_text(json.dumps({"host": HOST, "time": time.time()}))
                    tmpfile.replace(STATUS)
            finally:
                if proc.poll() is None:
                    proc.terminate()
            raise RuntimeError("Dashboard SSH disconnected")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["--watch"]:
        watch()
    elif not sys.argv[1:]:
        receive()
    else:
        raise SystemExit("usage: viewer_sync.py [--watch]")
