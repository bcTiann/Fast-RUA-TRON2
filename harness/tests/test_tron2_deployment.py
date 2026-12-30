"""Exercise the clone and configuration boundaries with synthetic data only."""
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from rua_harness.real.tron2 import closed_loop, deployment, live, mobile_chassis, recording
from rua_harness.real.tron2.mobile_drive import RoboCasaDrive
from rua_harness.runtime.image_delta import ImageDelta

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "harness/scripts/tron2"


def script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def installation(tmp_path):
    doc = json.loads((ROOT / "harness/config/tron2.example.json").read_text())
    doc["inference"].update(host="team-gpu", repo="/srv/our project's copy", venv="~/env one")
    doc["camera"]["topics"].update(color={"left_wrist": "/team/left"}, color_frames={"head": "team_top"},
                                    wrist_depth={"right_wrist": {"frame_id": "team_right"}})
    bundle = tmp_path / "custom.json"
    bundle.write_text(json.dumps({"robot_accid": doc["robot"]["accid"]}))
    doc["calibration"]["bundle"] = str(bundle)
    path = tmp_path / "profile one.json"
    path.write_text(json.dumps(doc))
    return path


def test_worker_and_mirror(monkeypatch, installation):
    viewer = script(SCRIPTS / "viewer_sync.py")
    local, worker = deployment.defaults(*deployment.load(installation))
    assert local["profile"] == installation
    assert worker["worker_host"] == "team-gpu"
    remote = viewer.watch_command(worker)
    assert shlex.split(remote)[1] == "/srv/our project's copy"
    assert shlex.split(remote)[4] == "$HOME/env one/bin/python"
    commands = []
    monkeypatch.setattr(viewer, "protected_args", lambda: False)
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: commands.append(args))
    viewer.sync("example-20260101T000001", "1", ["ssh"], worker, installation.parent)
    host, source = commands[0][-2].split(":", 1)
    assert host == "team-gpu"
    assert shlex.split(source) == ["/srv/our project's copy/output/fast_rua/tron2_real/example-20260101T000001/"]

    def inspect(args):
        assert args.profile == installation
        assert args.worker_host == "other"
        assert args.model == "fast-rua-qwen27b"
        assert args.remote_venv == worker["remote_venv"]
        assert args.upload_recording is False
        cmd = closed_loop._remote_command(args)
        assert "export TRON2_LIMX_PLANNER=/opt/tron2/movep.sh" in cmd
        assert shlex.split(next(line for line in cmd.splitlines() if line.startswith("cd ")))[1] == str(worker["remote_repo"])
        return 0

    monkeypatch.setattr(closed_loop, "_run", inspect)
    monkeypatch.setenv("TRON2_LIMX_PREVIEW", "auto")
    assert closed_loop.main(["run", "--config", str(installation), "--instruction", "offline",
                             "--worker-host", "other", "--record"]) == 0


def test_watch_waits_for_first_episode(monkeypatch, tmp_path):
    viewer = script(SCRIPTS / "viewer_sync.py")
    monkeypatch.setattr(viewer.time, "sleep", lambda _: sys.exit(0))
    with pytest.raises(SystemExit) as exc:
        viewer.watch(tmp_path / "missing")
    assert exc.value.code == 0


def test_topics_and_identity(installation):
    camera = SimpleNamespace(ros_to_urdf=[], frame_id="top_color_optical_frame")
    cal = SimpleNamespace(cameras=dict.fromkeys(live._COLOR_TOPICS, camera), provenance={"robot_accid": "different"})
    with pytest.raises(ValueError, match="IDs differ"):
        deployment.robot_settings(installation, cal)
    capture, _ = live._capture_command(cal, installation, 5, 30)
    record = recording._recording_command(installation)
    def settings(command):
        return json.loads(shlex.split(shlex.split(command[-1])[-1])[-1])
    sensor = settings(capture)
    assert sensor["color_frames"]["head"] == ["team_top", "top_color_optical_frame"]
    assert sensor["color_topics"] == settings(record)["topics"]
    assert sensor["color_topics"]["left_wrist"] == "/team/left"
    assert sensor["wrist_depth"]["right_wrist"]["frame_id"] == "team_right"
    assert sensor["wrist_depth"]["left_wrist"]["frame_id"] == live._WRIST_DEPTH_FRAMES["left_wrist"]


def test_chassis_options():
    chassis = mobile_chassis.Chassis(None, "dummy", 8811)
    assert chassis.status_port == 8811
    assert len(RoboCasaDrive(None, pivot_m=0).drive(turn=45, dry_run=True).segments) == 1
    assert len(RoboCasaDrive(None).drive(turn=45, dry_run=True).segments) == 3
    with pytest.raises(ValueError):
        RoboCasaDrive(None, pivot_m=float("nan"))


def test_ready_fails_closed(monkeypatch, installation):
    ready = script(SCRIPTS / "fast_rua_ready.py")
    monkeypatch.setattr(deployment, "DEFAULT_CONFIG", installation.parent / "missing")
    monkeypatch.delenv("TRON2_CONFIG", raising=False)
    monkeypatch.setattr(sys, "argv", ["ready"])
    with pytest.raises(SystemExit):
        ready.main()
    monkeypatch.setattr(sys, "argv", ["ready", "--config", str(installation)])
    monkeypatch.setattr(ready, "prepare", lambda _: pytest.fail("unexpected MoveJ path"))
    monkeypatch.setattr(ready, "Tron2OfficialClient", lambda **kwargs: SimpleNamespace(
        connect=lambda: None, request=lambda *_: {"accid": "other"}, close=lambda: None))
    assert ready.main() == 1


def test_missing_worker_planner(monkeypatch, tmp_path):
    monkeypatch.setenv("TRON2_LIMX_PLANNER", str(tmp_path / "missing"))
    with pytest.raises(SystemExit):
        closed_loop.main(["check-planner"])
    launcher = tmp_path / "test script"
    launcher.write_text("exit 1\n")
    monkeypatch.setenv("TRON2_LIMX_PLANNER", str(launcher))
    assert closed_loop.main(["check-planner"]) == 0  # syntax only, never executes


def test_gateway_image_session():
    gateway = script(ROOT / "serving/local_gateway.py")
    cache = gateway.ImageCache()
    client = ImageDelta()
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    body = {"messages": [{"content": [image] * 96}]}
    def wire():
        return json.loads(json.dumps(client.encode(body)))
    assert cache.restore(wire(), 96)
    client.confirm()
    assert not cache.restore(dict(wire(), rua_image_session="a"*64), 96)
    assert not gateway.ImageCache().restore(wire(), 96)
    repeated = wire()
    assert cache.restore(repeated, 96) and repeated == body
    with pytest.raises(ValueError):
        cache.restore(wire(), 20)
    small = gateway.ImageCache(max_bytes=1)
    assert small.restore(client.encode(body, refresh=True), 96)
    assert not small.restore(wire(), 96)


@pytest.mark.skipif(not shutil.which("rsync"), reason="rsync not installed")
def test_dashboard_real_rsync(tmp_path):
    viewer = script(SCRIPTS / "viewer_sync.py")
    project = tmp_path / "our team's workspace"
    episode = "sample-20261209T010203"
    src = project / "output files" / episode
    src.mkdir(parents=True)
    (src / "result.json").write_text("{}")
    (src / "recording.mp4").write_text("excluded")
    # Emulate the SSH shell locally. Only the synthetic endpoint is accepted.
    shell = tmp_path / "local-shell"
    shell.write_text("""#!/bin/sh
[ "$1" = mock ] || exit 9
shift
exec /bin/sh -c "$*"
""")
    shell.chmod(0o700)
    worker = dict(worker_host="mock", remote_repo=project, out=Path("output files"))
    dest = tmp_path / "mirror"
    viewer.sync(episode, "", [str(shell)], worker, dest)
    assert (dest / episode / "result.json").read_text() == "{}"
    assert not (dest / episode / "recording.mp4").exists()
