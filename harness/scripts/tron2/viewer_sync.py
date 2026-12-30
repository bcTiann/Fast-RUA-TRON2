"""Keep a read-only dashboard mirror. No control or inference traffic uses this connection."""
from __future__ import annotations

import argparse
from functools import lru_cache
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
sys.path.insert(0, str(ROOT / "harness/src"))
from rua_harness.real.tron2 import deployment

EPISODE = re.compile(r"[A-Za-z0-9_.-]+-\d{8}T\d{6}(?:-\d+)?")
FILES = ("events.jsonl", "cells.jsonl", "states.jsonl", "result.json", "prompt.md", "transcript.json")
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "ServerAliveInterval=12", "-o", "ServerAliveCountMax=3",
       "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes"]


def stamp(path):
    try:
        s = path.stat()
        return s.st_size, s.st_mtime_ns
    except FileNotFoundError:
        return None


def watch(out=deployment.OUTPUT):
    """Run on the worker. Send change notifications, not episode contents, on stdout."""
    root = ROOT / out
    previous, last = {}, 0
    while True:
        current = {}
        for p in root.iterdir() if root.is_dir() else ():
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


@lru_cache(maxsize=1)
def protected_args():
    # Modern rsync sends the path via the protocol. Apple openrsync and
    # rsync 2.x pass the source operand through the remote shell instead.
    help_text = subprocess.run(["rsync", "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True).stdout
    return "--secluded-args" in help_text or "--protect-args" in help_text


def sync(name, latest, ssh, worker, mirror):
    if not EPISODE.fullmatch(name) or (latest and not latest.isdecimal()):
        raise ValueError("Invalid episode or snapshot name")
    dest = mirror / name
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError("Unsafe mirror path")
    # rsync publishes completed files by rename. Never delete local history.
    include = [*FILES, "pictures/", "pictures/*.jpg", "pictures/*.png", "pictures/*.jpeg"]
    if latest:
        include += ["snapshots/", f"snapshots/{latest}/", f"snapshots/{latest}/*.png"]
    remote = worker["remote_repo"] / worker["out"] / name
    source = str(remote).removeprefix("~/") + "/"
    cmd = ["rsync", "-rt", "-e", shlex.join(ssh)]
    if protected_args():
        cmd.append("-s")
    else:
        source = shlex.quote(source)
    for item in include:
        cmd.extend(["--include", "/" + item])
    cmd += ["--exclude", "*", f"{worker['worker_host']}:{source}", str(dest) + "/"]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=120, check=True)


def watch_command(worker):
    repo = deployment.remote_expr(worker["remote_repo"])
    python = deployment.remote_expr(worker["remote_venv"] / "bin/python")
    return (f"cd {repo} && exec {python} -Bu harness/scripts/tron2/viewer_sync.py "
            f"--watch --out {shlex.quote(str(worker['out']))}")


def receive(worker):
    host = worker["worker_host"]
    mirror, status = deployment.mirror_paths(DATA, worker)
    mirror.mkdir(parents=True, exist_ok=True)
    # Each process owns its own socket. The task's SSH lease is entirely separate.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="rua-view-") as tmp:
        ssh = [*SSH, "-S", tmp + "/control"]
        command = watch_command(worker)
        with subprocess.Popen([*ssh, "-M", host, command], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                for line in proc.stdout:
                    for name, latest in json.loads(line):
                        sync(name, latest, ssh, worker, mirror)
                    tmpfile = status.with_suffix(".tmp")
                    tmpfile.write_text(json.dumps({"host": host, "time": time.time()}))
                    tmpfile.replace(status)
            finally:
                if proc.poll() is None:
                    proc.terminate()
            raise RuntimeError("Dashboard SSH disconnected")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, default=deployment.OUTPUT, help=argparse.SUPPRESS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--watch", action="store_true", help=argparse.SUPPRESS)
    action.add_argument("--dashboard", action="store_true", help="Run the mirror and local Streamlit viewer")
    parser.add_argument("--local", action="store_true", help="View the local episode directory without SSH")
    args = parser.parse_args()
    if args.watch:
        watch(args.out)
        sys.exit()
    cfg, path = deployment.load(args.config)
    _, worker = deployment.defaults(cfg, path)
    if path:
        os.environ["TRON2_CONFIG"] = str(path)
    if args.dashboard or args.local:
        os.environ["FAST_RUA_MIRROR"] = "0" if args.local else "1"
        port = cfg.get("dashboard", {}).get("port", 8501)
        proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run",
                                 str(Path(__file__).with_name("fast_rua_dashboard.py")),
                                 "--server.address=127.0.0.1", f"--server.port={port}",
                                 "--server.headless=true", "--browser.gatherUsageStats=false"])
        try:
            while not args.local and proc.poll() is None:
                try:
                    receive(worker)
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    print(f"Dashboard sync: {exc}. Retrying in 5 s.", file=sys.stderr)
                    time.sleep(5)
            sys.exit(proc.wait())
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    else:
        receive(worker)
