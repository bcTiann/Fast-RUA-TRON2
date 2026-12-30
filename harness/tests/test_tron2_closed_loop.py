"""Exercise launcher ownership and task labels without opening a robot bridge."""

from __future__ import annotations

import io
import os
import select
import shlex
import signal
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from rua_harness.real.tron2 import closed_loop


@pytest.mark.parametrize("prefix", [
    ["run", "--prompt", "v2", "--symmetric-ik", "--max-turns", "50", "--thinking"],
    ["run", "--check"],
    ["run", "--task-name", "test", "--record"],
    ["worker", "--bridge-port", "48711", "--calibration-root", "."],
])
@pytest.mark.parametrize("flags", [[], ["--instruction"], ["--instruction", ""], ["--instruction", "  \t"]])
def test_instruction_required_before_startup(monkeypatch, capsys, prefix, flags):
    def unexpected_start(*args):
        pytest.fail("missing instruction reached startup")

    for name in ("_run", "_worker", "_supervise_worker", "_preflight"):
        monkeypatch.setattr(closed_loop, name, unexpected_start)
    with pytest.raises(SystemExit) as error:
        closed_loop.main([*prefix, *flags])
    assert error.value.code == 2
    assert "--instruction" in capsys.readouterr().err.splitlines()[-1]


def test_symmetric_ik_rejects_move_p_before_startup():
    with pytest.raises(SystemExit):
        closed_loop.main(["run", "--instruction", "Check the blocks", "--symmetric-ik", "--motion-backend", "move-p"])


@pytest.mark.parametrize(
    ("flags", "label", "grasp_offset_mm"),
    [
        ([], "real-task", 42),
        (["--model", "qwen"], "real-task", 42),
        (["--model", "inkling"], "real-task", 42),
        (["--model", "inkling-2-mini", "--thinking"], "real-task", 42),
        (["--prompt", "tron2"], "real-task", 30),
        (["--prompt", "tron2", "--motion-backend", "limx", "--check"], "real-task", 30),
        (["--prompt", "tron2", "--images-max", "12", "--check"], "real-task", 30),
        (["--prompt", "v1"], "real-task", 42),
        (["--prompt", "v2", "--images-max", "20", "--grasp-offset-mm", "30"], "real-task", 30),
        (["--prompt", "v2-a", "--images-max", "20", "--grasp-offset-mm", "30"], "real-task", 30),
        (["--prompt", "v2", "--check"], "real-task", 42),
        (["--prompt", "v2-a", "--no-repeat-lift-hint"], "real-task", 42),
        (["--prompt", "v2-a", "--dec22-feedback", "--grasp-offset-mm", "30"], "real-task", 30),
        (["--prompt", "v2-a", "--dec22-feedback", "--release-hint"], "real-task", 42),
        (["--release-hint"], "real-task", 42),
        (["--prompt", "v2", "--grasp-offset-mm", "30"], "real-task", 30),
        (["--check"], "real-task", 42),
        (["--prompt", "tron2", "--motion-backend", "limx", "--max-steps", "123"], "real-task", 30),
        (["--task-name", " blue blocks "], "blue blocks", 42),
        (["--symmetric-ik", "--grasp-offset-mm", "30"], "real-task", 30),
        (["--grasp-offset-mm", "30"], "real-task", 30),
        (["--thinking", "--grasp-offset-mm", "30"], "real-task", 30),
        (["--thinking", "--api-base", "http://127.0.0.1:19000/v1"], "real-task", 42),
        (["--api-base", "http://127.0.0.1:19000/v1"], "real-task", 42),
    ],
)
def test_episode_options_are_preserved_through_the_remote_worker_cli(
    monkeypatch, flags, label, grasp_offset_mm,
):
    def run(args):
        command = closed_loop._remote_command(args)
        worker_args = shlex.split(command.splitlines()[-1])
        offset_index = worker_args.index("--grasp-offset-mm")
        assert worker_args[offset_index + 1] == str(grasp_offset_mm)
        module_index = worker_args.index("-m")
        assert worker_args[module_index + 1] == "rua_harness.real.tron2.closed_loop"
        assert worker_args[module_index + 3] == "--supervise-stdin"
        return closed_loop.main(worker_args[module_index + 2:])

    def supervise(command):
        assert "--supervise-stdin" not in command
        return closed_loop.main(command[4:])

    def worker(args):
        assert closed_loop._task_name(args) == label
        if "--max-steps" in flags:
            assert args.max_steps == 123
        if "--motion-backend" in flags:
            assert args.motion_backend == flags[flags.index("--motion-backend") + 1]
        assert args.grasp_offset_mm == grasp_offset_mm
        assert args.prompt == (flags[flags.index("--prompt") + 1] if "--prompt" in flags else "v1")
        default_images = 20 if args.prompt == "tron2" else 12
        assert args.images_max == (int(flags[flags.index("--images-max")+1]) if "--images-max" in flags else default_images)
        assert args.symmetric_ik is ("--symmetric-ik" in flags)
        assert args.no_repeat_lift_hint is ("--no-repeat-lift-hint" in flags)
        assert args.dec22_feedback is ("--dec22-feedback" in flags)
        assert args.release_hint is ("--release-hint" in flags)
        assert args.thinking is ("--thinking" in flags)
        inkling = any(name in flags for name in ("inkling", "inkling-2-mini"))
        assert args.model == ("inkling-2-mini" if inkling else "fast-rua-qwen27b")
        assert args.reasoning_effort == ("none" if inkling and not args.thinking else "high")
        if "--api-base" in flags:
            expected_api = flags[flags.index("--api-base") + 1]
        else:
            port = 48720 if inkling else (48712 if args.thinking else 48710)
            expected_api = f"http://127.0.0.1:{port}/v1"
        assert args.api_base == expected_api
        assert args.instruction == instruction
        assert args.check is ("--check" in flags)
        return 0

    monkeypatch.setattr(closed_loop, "_run", run)
    monkeypatch.setattr(closed_loop, "_supervise_worker", supervise)
    monkeypatch.setattr(closed_loop, "_worker", worker)
    instruction = "检查桌上的物体，report what's visible."
    assert closed_loop.main(["run", *flags, "--instruction", instruction]) == 0


def test_unknown_prompt_is_rejected_before_launch(monkeypatch):
    monkeypatch.setattr(closed_loop, "_run", lambda _: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit) as error:
        closed_loop.main(["run", "--instruction", "Check the blocks", "--prompt", "v3"])
    assert error.value.code == 2


def test_unlisted_grasp_offset_is_rejected_before_launch(monkeypatch):
    def unexpected_launch(_args):
        pytest.fail("an unknown TCP offset must not reach the launcher")

    monkeypatch.setattr(closed_loop, "_run", unexpected_launch)
    with pytest.raises(SystemExit) as error:
        closed_loop.main(["run", "--instruction", "Check the blocks", "--grasp-offset-mm", "31"])
    assert error.value.code == 2


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("interrupt", [None, signal.SIGINT, signal.SIGTERM])
def test_local_launcher_keeps_lease_open_and_closes_it_on_exit(monkeypatch, tmp_path, interrupt, record):
    profile = tmp_path / "profile.json"
    profile.write_text('{"robot": {"host": "unreachable.invalid", "port": 5000}}')
    served, stopped = Event(), Event()
    calls = []

    class Bridge:
        server_port = 18000

        def __enter__(self):
            return self

        def __exit__(self, *_):
            assert stopped.is_set()
            calls.append("close bridge")

        def serve_forever(self):
            served.set()
            stopped.wait()

        def shutdown(self):
            assert ssh.stdin.closed
            stopped.set()
            calls.append("stop bridge")

    class Recorder:
        def __init__(self, profile_path, *, host, repo, remote_out):
            assert profile_path == profile and host == "wA800"
            assert str(repo) == "Fast-RUA-TRON2"
            assert str(remote_out) == "output/fast_rua/tron2_real"

        def __enter__(self):
            calls.append("start recorder")
            return self

        def follow_worker(self, stdout):
            assert stdout is ssh.stdout
            calls.append("follow worker stdout")

        def __exit__(self, *_):
            assert ssh.stdin.closed and stopped.is_set()
            calls.append("finish recorder")

    class SSH:
        def __init__(self):
            self.stdin = io.StringIO()
            self.stdout = io.StringIO()
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if timeout is None:
                assert served.wait(2)
                assert not self.stdin.closed
                assert self.stdin.getvalue() == "test-token\n"
                if interrupt is not None:
                    os.kill(os.getpid(), interrupt)
                self.returncode = 0
            else:
                assert self.stdin.closed
                assert stopped.is_set()
                calls.append("reap SSH")
                self.returncode = 130
            return self.returncode

    ssh = SSH()

    def popen(command, *, stdin, text, start_new_session, **kwargs):
        assert kwargs == ({"stdout": subprocess.PIPE} if record else {})
        assert command[0] == "ssh"
        assert "127.0.0.1:48711:127.0.0.1:18000" in command
        assert "--supervise-stdin" in command[-1]
        assert "test-token" not in command[-1]
        assert stdin == subprocess.PIPE and text and start_new_session
        return ssh

    package = "rua_harness.real.tron2"
    monkeypatch.setitem(sys.modules, f"{package}.calibration", SimpleNamespace(Tron2Calibration=lambda *_: None))
    monkeypatch.setitem(sys.modules, f"{package}.bridge", SimpleNamespace(make_bridge=lambda *_, **__: Bridge()))
    monkeypatch.setitem(sys.modules, f"{package}.recording", SimpleNamespace(EpisodeRecording=Recorder))
    monkeypatch.setattr(closed_loop.secrets, "token_urlsafe", lambda _: "test-token")
    monkeypatch.setattr(closed_loop, "_preflight", lambda args: None)
    monkeypatch.setattr(closed_loop.subprocess, "Popen", popen)

    flags = ["--record"] if record else []
    assert closed_loop.main(["run", "--instruction", "Check the blocks", "--profile", str(profile), *flags]) == (128 + interrupt if interrupt else 0)
    expected = ["stop bridge", "reap SSH", "close bridge"] if interrupt else ["stop bridge", "close bridge"]
    if record:
        expected = ["start recorder", "follow worker stdout", *expected, "finish recorder"]
    assert calls == expected


def test_supervisor_does_not_launch_if_ssh_closed_during_startup(monkeypatch):
    def unexpected_spawn(*_, **__):
        pytest.fail("the episode should never start after losing its SSH lease")

    read_fd, write_fd = os.pipe()
    with os.fdopen(write_fd, "w") as lease:
        lease.write("test-token\n")
    with os.fdopen(read_fd) as closed_lease:
        monkeypatch.setattr(sys, "stdin", closed_lease)
        monkeypatch.setattr(closed_loop, "_become_subreaper", lambda: None)
        monkeypatch.setattr(closed_loop.subprocess, "Popen", unexpected_spawn)
        assert closed_loop._supervise_worker(["never-spawn"]) == 130


@pytest.mark.skipif(sys.platform != "linux", reason="the remote supervisor requires Linux procfs")
@pytest.mark.parametrize("interruption", ["eof", "SIGINT", "SIGTERM", "worker exit"])
def test_supervisor_reaps_a_worker_and_its_detached_child(interruption):
    # The synthetic child mirrors the pinned Harness's independent worker session.
    episode = """
import os, subprocess, sys, time
assert sys.stdin.readline() == 'test-token\\n'
child = subprocess.Popen(
    [sys.executable, '-u', '-c', 'import time; time.sleep(60)'],
    start_new_session=True,
)
print(os.getpid(), child.pid, flush=True)
if sys.argv[1] == 'worker exit':
    sys.exit(17)
time.sleep(60)
"""
    supervisor = """
import sys
from rua_harness.real.tron2.closed_loop import _Interrupted, _exit_on_signal, _supervise_worker
try:
    with _exit_on_signal():
        sys.exit(_supervise_worker(sys.argv[1:]))
except _Interrupted as error:
    sys.exit(128 + error.signum)
"""
    with subprocess.Popen(
        [sys.executable, "-u", "-c", supervisor, sys.executable, "-u", "-c", episode, interruption],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            process.stdin.write("test-token\n")
            process.stdin.flush()
            assert select.select([process.stdout], [], [], 5)[0], "synthetic worker failed to start"
            worker, child = map(int, process.stdout.readline().split())
            if interruption == "worker exit":
                expected = 17
            elif interruption == "eof":
                process.stdin.close()
                expected = 130
            else:
                sig = signal.Signals[interruption]
                process.send_signal(sig)
                expected = 128 + sig
            assert process.wait(12) == expected
            assert not os.path.exists(f"/proc/{worker}")
            assert not os.path.exists(f"/proc/{child}")
        finally:
            if process.poll() is None:
                process.stdin.close()
                process.wait(12)


@pytest.mark.parametrize("status", ["ok", "timeout", "wrong_model"])
def test_probe_checks_real_upstream_even_if_gateway_says_ready(status):
    import httpx

    requests = []

    def response(request):
        requests.append(str(request.url))
        if len(requests) == 1:
            return httpx.Response(200, json={"ready": True, "model": "fast-rua-qwen27b",
                                              "upstream": "http://127.0.0.1:47851/v1/chat/completions"})
        if status == "timeout":
            raise httpx.ReadTimeout("upstream timed out")
        name = "other" if status == "wrong_model" else "fast-rua-qwen27b"
        return httpx.Response(200, json={"data": [{"id": name}]})

    transport = httpx.MockTransport(response)
    if status == "ok":
        closed_loop._probe_gateway(closed_loop._DEFAULT_API_BASE, transport=transport)
    else:
        with pytest.raises(RuntimeError, match="47851"):
            closed_loop._probe_gateway(closed_loop._DEFAULT_API_BASE, transport=transport)
    assert requests == ["http://127.0.0.1:48710/v1/models", "http://127.0.0.1:47851/v1/models"]


def test_gateway_failure_stops_before_recording_or_sdk(monkeypatch, capsys):
    def offline(command, **kwargs):
        assert "probe --api-base http://127.0.0.1:48712/v1" in command[-1]
        assert "48711" not in str(command)
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(closed_loop.subprocess, "run", offline)
    monkeypatch.setitem(sys.modules, "rua_harness.real.tron2.bridge", None)
    assert closed_loop.main(["run", "--instruction", "Check the blocks", "--thinking", "--record"]) == 2
    assert "robot was not connected" in capsys.readouterr().err


def test_six_chapters_are_30mm_only(monkeypatch):
    monkeypatch.setattr(closed_loop, "_run", lambda _: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit):
        closed_loop.main(["run", "--instruction", "Observe", "--prompt", "tron2", "--grasp-offset-mm", "42"])


def test_calibrate_table_uses_camera_only_and_keeps_file_on_failure(tmp_path, monkeypatch):
    import json
    from rua_harness.real.tron2 import calibration, live, tabletop

    path = tmp_path / "table.json"
    cal = SimpleNamespace(provenance={"robot_accid": "test", "bundle": {"sha256": "bundle"}})
    monkeypatch.setattr(calibration, "Tron2Calibration", lambda *_: cal)
    monkeypatch.setattr(tabletop, "TABLE_PATH", path)
    monkeypatch.setattr(live, "capture_live", lambda *_: {"head": SimpleNamespace(timestamp_ns=123)})
    monkeypatch.setattr(closed_loop, "_preflight", lambda *_: pytest.fail("model started"))
    table = tabletop.Tabletop((.49, .02, -.477), (0., 0., 1.), .4)
    monkeypatch.setattr(tabletop, "fit_table", lambda *_: table)
    assert closed_loop.main(["calibrate-table"]) == 0
    saved = path.read_bytes()
    assert json.loads(saved)["head_timestamp_ns"] == 123

    def failed(*_):
        raise tabletop.TableUnavailable("insufficient depth")

    monkeypatch.setattr(tabletop, "fit_table", failed)
    assert closed_loop.main(["calibrate-table"]) == 2
    assert path.read_bytes() == saved


@pytest.mark.parametrize("wrong_model", [True, False])
def test_inkling_preflight_uses_direct_vllm(wrong_model):
    import httpx

    def response(request):
        assert str(request.url) == "http://127.0.0.1:48720/v1/models"
        return httpx.Response(200, json={"data": [{"id": "other" if wrong_model else "inkling-2-mini"}]})

    transport = httpx.MockTransport(response)
    if wrong_model:
        with pytest.raises(RuntimeError, match="inkling-2-mini"):
            closed_loop._probe_gateway(closed_loop._INKLING_API_BASE, transport=transport)
    else:
        closed_loop._probe_gateway(closed_loop._INKLING_API_BASE, transport=transport)


@pytest.mark.parametrize("flags", [
    ["--model", "inklng"],
    ["--model", "inkling", "--api-base", "http://localhost:48710/v1/"],
    ["--model", "qwen", "--api-base", "http://127.0.0.1:48720/v1"],
])
def test_mismatched_models_are_rejected_before_startup(monkeypatch, flags):
    monkeypatch.setattr(closed_loop, "_run", lambda _: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit):
        closed_loop.main(["run", "--instruction", "Observe", *flags])


def test_inkling_offline_never_falls_back_to_qwen(monkeypatch, capsys):
    def offline(command, **kwargs):
        assert "probe --api-base http://127.0.0.1:48720/v1 --model inkling-2-mini" in command[-1]
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(closed_loop.subprocess, "run", offline)
    assert closed_loop.main(["run", "--instruction", "Observe", "--model", "inkling"]) == 2
    assert "robot was not connected" in capsys.readouterr().err
