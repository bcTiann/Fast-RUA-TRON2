"""Workstation settings shared by the CLI, arm preparation and dashboard."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "config/tron2.local.json"
WORKER = "wA800"
REPO = "Fast-RUA-TRON2"
VENV = "fast-rua-runtime/python"
OUTPUT = "output/fast_rua/tron2_real"


def remote_expr(path):
    """Quote a worker path for a shell, relative to the login home by default."""
    value = str(path)
    if value.startswith("/"):
        return shlex.quote(value)
    return '"$HOME"/' + shlex.quote(value.removeprefix("~/"))


def check_host(host):
    if not isinstance(host, str) or not re.fullmatch(r"(?:[\w.][\w.-]*@)?[A-Za-z0-9][\w.-]*", host):
        raise ValueError("Expected a worker SSH alias, hostname or user@host")
    return host


def port(value):
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError(f"Invalid port {value!r}")
    return value


def robot_settings(profile, calibration=None):
    robot = json.loads(profile.read_text())["robot"]
    if not isinstance(robot.get("host"), str) or not robot["host"].strip():
        raise ValueError("Set robot.host in the device profile")
    port(robot.get("port"))
    if "accid" in robot and calibration is not None and robot["accid"] != calibration.provenance["robot_accid"]:
        raise ValueError("Profile and calibration robot IDs differ")
    return robot


def load(path=None):
    path = path or os.environ.get("TRON2_CONFIG")
    if not path and not DEFAULT_CONFIG.exists():
        return {}, None
    path = Path(path or DEFAULT_CONFIG).expanduser().resolve(strict=True)
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict) or any(not isinstance(v, dict) for v in cfg.values()):
        raise ValueError(f"Expected deployment sections in {path}")
    allowed = {
        "inference": {"host", "repo", "venv", "model", "api_base", "sam3_url", "out",
                      "remote_calibration_root", "remote_calibration", "bridge_port"},
        "calibration": {"root", "bundle", "profile"},
        "planner": {"mode", "preview_dir", "remote_script"},
        "dashboard": {"port"},
    }
    for section, fields in cfg.items():
        if section in ("robot", "camera"):
            continue
        if section not in allowed or fields.keys() - allowed[section]:
            raise ValueError(f"Unknown configuration keys in {section}: {list(fields)}")
        for key, value in fields.items():
            if key in ("port", "bridge_port"):
                port(value)
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"Expected a non-empty string in {section}.{key}")
    if "inference" in cfg:
        check_host(cfg["inference"].get("host"))
    if "planner" in cfg and cfg["planner"].get("mode", "auto") not in ("mac", "qemu", "auto"):
        raise ValueError("planner.mode must be mac, qemu or auto")
    if "robot" in cfg or "camera" in cfg:
        robot = robot_settings(path)
        if not robot.get("accid") or not cfg.get("camera", {}).get("ros2_ssh", {}).get("host"):
            raise ValueError("Set robot.accid and camera.ros2_ssh.host, or use calibration.profile")
        if "profile" in cfg.get("calibration", {}):
            raise ValueError("Choose either inline robot/camera settings or calibration.profile")
    return cfg, path


def defaults(cfg, path):
    cal = cfg.get("calibration", {})
    local = {arg: Path(cal[key]).expanduser() for key, arg in (
        ("root", "calibration_root"), ("bundle", "calibration"), ("profile", "profile")
    ) if key in cal}
    if "robot" in cfg:
        local["profile"] = path
    worker = cfg.get("inference", {})
    remote = {"worker_host": worker.get("host", WORKER), "remote_repo": Path(worker.get("repo", REPO)),
              "remote_venv": Path(worker.get("venv", VENV)), "out": Path(worker.get("out", OUTPUT))}
    for key in ("model", "api_base", "sam3_url", "bridge_port", "remote_calibration_root", "remote_calibration"):
        if key in worker:
            remote[key] = Path(worker[key]) if key.startswith("remote_") else worker[key]
    return local, remote


def mirror_paths(data, worker):
    host, repo, out = (str(worker[k]) for k in ("worker_host", "remote_repo", "out"))
    if (host, repo, out) == (WORKER, REPO, OUTPUT):
        return data / "tron2_wa800", data / ".viewer-sync.json"
    tag = sha256(json.dumps([host, repo, out]).encode()).hexdigest()[:16]
    return data / f"tron2_{tag}", data / f".viewer-sync-{tag}.json"


def planner_path():
    # Keep the established sibling layout as a fallback for existing workers.
    default = Path.cwd().parent / "RoboDojo-TRON2/env/robot_manager/tron2_arm/movep.sh"
    return Path(os.environ.get("TRON2_LIMX_PLANNER", default)).expanduser()
