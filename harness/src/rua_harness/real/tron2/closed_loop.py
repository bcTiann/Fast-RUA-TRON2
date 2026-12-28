"""Launch the official Fast-RUA worker on Linux with a live TRON2 bridge on the Mac."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, suppress
import ctypes
import json
import os
from pathlib import Path
import secrets
import select
import shlex
import signal
import subprocess
import sys
from threading import Thread
import time
from urllib.parse import urlsplit


from . import CHAPTER_PROMPT, DEFAULT_PROMPT, GRASP_OFFSETS_MM, PROMPT_FOLDERS, grasp_offset

_BUNDLE = Path("sp_vision/data/final_calibration_20261209/calibration_bundle.json")
_PROFILE = Path("sp_vision/configs/robot_profile.json")
_MODULE = "rua_harness.real.tron2.closed_loop"
_DEFAULT_API_BASE = "http://127.0.0.1:48710/v1"
_THINKING_API_BASE = "http://127.0.0.1:48712/v1"
_INKLING_API_BASE = "http://127.0.0.1:48720/v1"
_QWEN = "fast-rua-qwen27b"
_INKLING = "inkling-2-mini"
_WORKER_EXIT_S = 6.0
_SSH_EXIT_S = 15.0


def _model_args(parser):
    parser.add_argument("--model", type=_nonempty, default=_QWEN,
                        help="qwen (default), inkling, or a served model ID with --api-base")
    parser.add_argument("--api-base", help="Override the worker-side model endpoint")
    parser.add_argument("--thinking", action="store_true",
                        help="Use Qwen thinking gateway or Inkling high reasoning effort")


def _resolve_model(parser, args):
    args.model = {"inkling": _INKLING, "qwen": _QWEN}.get(args.model, args.model)
    args.reasoning_effort = "none" if args.model == _INKLING and not args.thinking else "high"
    if args.api_base is None:
        if args.model == _INKLING:
            args.api_base = _INKLING_API_BASE
        elif args.model == _QWEN:
            args.api_base = _THINKING_API_BASE if args.thinking else _DEFAULT_API_BASE
        else:
            parser.error("Unknown model. Choose qwen or inkling, or specify --api-base for a custom model.")
    args.api_base = args.api_base.rstrip("/")
    local = args.api_base.replace("http://localhost:", "http://127.0.0.1:", 1)
    if local in (_DEFAULT_API_BASE, _THINKING_API_BASE, _INKLING_API_BASE):
        args.api_base = local
    if args.api_base in (_DEFAULT_API_BASE, _THINKING_API_BASE) and args.model != _QWEN:
        parser.error("The Qwen gateway overrides --model. Omit --api-base for automatic routing.")
    if args.api_base == _INKLING_API_BASE and args.model != _INKLING:
        parser.error("Port 48720 requires --model inkling.")


def _episode_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--check", action="store_true", help="Use the model with motion disabled")
    parser.add_argument("--instruction", required=True, type=_nonempty, help="Task instruction for the model")
    parser.add_argument(
        "--prompt", choices=tuple(PROMPT_FOLDERS), default=DEFAULT_PROMPT,
        help=("System prompt: tron2 (six chapters, 30 mm, multi-view RGB-D), v1 (default), v2 (current multi-view guidance), or v2-a "
              "(2026-12-22 20:22 snapshot, use --grasp-offset-mm 30 for the recorded prompt)"),
    )
    parser.add_argument(
        "--images-max", type=int, choices=(12, 20),
        help="History image limit (tron2 defaults to 20, others to 12). Use 20 only with a model server accepting 20 images.",
    )
    parser.add_argument("--task-name", type=_nonempty, help="Task label used by the episode record")
    parser.add_argument("--out", type=Path, default=Path("output/fast_rua/tron2_real"))
    _model_args(parser)
    parser.add_argument(
        "--symmetric-ik", action="store_true",
        help="Allow open-claw alternatives for MoveJ. The limx backend handles symmetry automatically",
    )
    parser.add_argument(
        "--no-repeat-lift-hint", action="store_true",
        help="Omit the test-lift suggestion when repeating the same gripper opening on the same arm",
    )
    parser.add_argument(
        "--dec22-feedback", action="store_true",
        help="Use Dec 22 arrival feedback (4 mm, 3 degrees) and crossing advice. Pair with --prompt v2-a.",
    )
    parser.add_argument(
        "--release-hint", action="store_true",
        help="Explain how to release and verify fingertip separation on the task card.",
    )
    parser.add_argument(
        "--motion-backend", choices=("move-j", "move-p", "limx"), default="move-j",
        help="Use move-j (default), legacy move-p, or limx with --prompt tron2 for official MoveL/MoveP",
    )
    parser.add_argument(
        "--grasp-offset-mm", type=int, choices=GRASP_OFFSETS_MM,
        help="Grasp offset from the SDK TCP in mm (tron2: 30 only, other versions default to 42)",
    )
    parser.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--max-steps", type=int, help="LimX action budget in 40 ms ticks (default: 15000)")
    parser.add_argument("--budget-s", type=float, default=600.0)


def _nonempty(value: str) -> str:
    value = value.strip()
    if not value:
        raise argparse.ArgumentTypeError("must contain a non-whitespace character")
    return value


def _task_name(args: argparse.Namespace) -> str:
    return args.task_name or "real-task"


class _Interrupted(BaseException):
    def __init__(self, signum: int):
        self.signum = signum


@contextmanager
def _exit_on_signal(before_exit=None):
    """Allow cleanup on the first signal, and let it finish on repeated ones."""
    interrupted = False

    def interrupt(signum, _frame):
        nonlocal interrupted
        if interrupted:
            return
        interrupted = True
        if before_exit is not None:
            before_exit(signum)
        raise _Interrupted(signum)

    handled = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous = {sig: signal.signal(sig, interrupt) for sig in handled}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _become_subreaper() -> None:
    # PR_SET_CHILD_SUBREAPER makes even Harness's separately sessioned cell
    # workers reparent here when the episode worker exits.
    if sys.platform != "linux":
        raise RuntimeError("The official Fast-RUA cell worker needs Linux.")
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    pr_set_child_subreaper = 36
    if prctl(pr_set_child_subreaper, 1, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def _drain_descendants() -> None:
    # Only this dedicated supervisor's children are signaled. Since we are
    # their sole reaper, a PID cannot be recycled between enumeration and kill.
    children_file = Path(f"/proc/self/task/{os.getpid()}/children")
    for sig, timeout in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 3.0)):
        deadline = time.monotonic() + timeout
        while True:
            try:
                while os.waitpid(-1, os.WNOHANG)[0] != 0:
                    pass
            except ChildProcessError:
                return
            for child in children_file.read_text().split():
                with suppress(ProcessLookupError):
                    os.kill(int(child), sig)
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    raise RuntimeError("Timed out cleaning up Fast-RUA worker descendants")


def _exit_status(returncode: int) -> int:
    return 128 - returncode if returncode < 0 else returncode


def _lease_closed(lease: int, timeout: float) -> bool:
    readable, _, _ = select.select([lease], [], [], timeout)
    if not readable:
        return False
    if os.read(lease, 1):
        raise RuntimeError("Unexpected data after the TRON2 bridge token.")
    return True


def _supervise_worker(command: list[str]) -> int:
    """Run one worker for as long as the launcher's SSH stdin remains open."""
    _become_subreaper()
    token = sys.stdin.readline()
    if not token.strip():
        raise RuntimeError("Missing the TRON2 bridge token on standard input.")
    lease = sys.stdin.fileno()
    if _lease_closed(lease, 0):
        return 130
    worker = subprocess.Popen(command, stdin=subprocess.PIPE, text=True, start_new_session=True)
    try:
        with worker.stdin:
            worker.stdin.write(token)
        while worker.poll() is None:
            if _lease_closed(lease, 0.2):
                return 130
        return _exit_status(worker.returncode)
    finally:
        try:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=_WORKER_EXIT_S)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=3.0)
        finally:
            _drain_descendants()


def _worker(args: argparse.Namespace) -> int:
    if sys.platform != "linux":
        raise RuntimeError("The official Fast-RUA cell worker needs Linux.")
    token = sys.stdin.readline().strip()
    if not token:
        raise RuntimeError("Missing the TRON2 bridge token on standard input.")

    from rua_harness.runtime.episode import Settings

    from .calibration import Tron2Calibration
    from .episode import RealEpisode
    from .real_session import Tron2RealSession

    os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
    if urlsplit(args.api_base).hostname in {"127.0.0.1", "::1", "localhost"}:
        os.environ.setdefault("OPENAI_API_KEY", "dummy")
    calibration = Tron2Calibration(
        args.calibration or args.calibration_root / _BUNDLE,
        args.calibration_root,
    )
    session = Tron2RealSession(
        {
            "task_name": _task_name(args),
            "eval_seed": 0,
            "instruction": args.instruction,
            "prompt_version": args.prompt,
            "allow_motion": not args.check,
            "motion_backend": args.motion_backend,
            "max_steps": args.max_steps,
            "symmetric_ik": args.symmetric_ik,
            "dec22_feedback": args.dec22_feedback,
            "release_hint": args.release_hint,
            "no_repeat_lift_hint": args.no_repeat_lift_hint,
            "grasp_offset_mm": args.grasp_offset_mm,
        },
        bridge_url=f"http://127.0.0.1:{args.bridge_port}",
        bridge_token=token,
        calibration=calibration,
    )
    settings = Settings(
        api_base=args.api_base,
        api_key_file="",
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        sam3_url=args.sam3_url,
        ladder=False,
        stream=False,
        max_turns=args.max_turns,
        budget_s=args.budget_s,
        max_tokens=4096,
        images_max=args.images_max,
        images_low=14 if args.prompt == CHAPTER_PROMPT and args.images_max == 20 else 8,
    )
    episode = RealEpisode(session, settings, args.out)
    episode.rec.event({"kind": "inference_mode", "model": args.model, "thinking_requested": args.thinking,
                       "no_repeat_lift_hint": args.no_repeat_lift_hint,
                       "dec22_feedback": args.dec22_feedback, "release_hint": args.release_hint,
                       "prompt_version": args.prompt, "grasp_offset_mm": args.grasp_offset_mm})
    print(json.dumps({"episode": str(episode.rec.dir)}), flush=True)

    def interrupt_episode(signum):
        # Prevent conclude() from taking another camera sample during shutdown.
        episode.end = "interrupted"
        session.fail(f"Fast-RUA worker interrupted by {signal.Signals(signum).name}")

    with _exit_on_signal(interrupt_episode):
        episode.run()
    record = episode.rec.dir / "result.json"
    result = json.loads(record.read_text(encoding="utf-8"))
    fields = ("end", "finish", "robot_calls", "errors")
    summary = {"record": str(record), **{name: result[name] for name in fields}}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if result["errors"] or result["end"] != "finish" or result["finish"]["status"] != "done":
        return 2
    calls = result["robot_calls"]
    required_tools = {"state", "look", "measure"}
    if not args.check:
        required_tools.update({"goto", "gripper"})
    return 0 if required_tools <= calls.keys() else 2


def _remote_command(args: argparse.Namespace) -> str:
    flags = [
        "--bridge-port", str(args.bridge_port),
        "--calibration-root", str(args.remote_calibration_root),
        "--api-base", args.api_base,
        "--model", args.model,
        "--prompt", args.prompt,
        "--motion-backend", args.motion_backend,
        "--grasp-offset-mm", str(args.grasp_offset_mm),
        "--sam3-url", args.sam3_url,
        "--max-turns", str(args.max_turns),
        "--budget-s", str(args.budget_s),
        "--out", str(args.out),
    ]
    if args.max_steps is not None:
        flags.extend(("--max-steps", str(args.max_steps)))
    if args.images_max != 12 or args.prompt == CHAPTER_PROMPT:
        flags.extend(("--images-max", str(args.images_max)))
    if args.check:
        flags.append("--check")
    if args.symmetric_ik:
        flags.append("--symmetric-ik")
    if args.dec22_feedback:
        flags.append("--dec22-feedback")
    if args.release_hint:
        flags.append("--release-hint")
    if args.no_repeat_lift_hint:
        flags.append("--no-repeat-lift-hint")
    if args.thinking:
        flags.append("--thinking")
    flags.append(f"--instruction={args.instruction}")
    if args.task_name is not None:
        flags.append(f"--task-name={args.task_name}")
    if args.remote_calibration:
        flags.extend(("--calibration", str(args.remote_calibration)))

    return _linux_command(args, "worker", "--supervise-stdin", *flags)


def _linux_command(args, *command) -> str:
    # The probe and worker run in the same checkout and Python environment.
    worker = shlex.join([
        "uv", "run", "--offline", "--active", "--no-project", "python", "-u",
        "-m", _MODULE, *command,
    ])
    return "\n".join((
        "set -eu",
        'export PATH="$HOME/.local/bin:$PATH"',
        f'cd "$HOME"/{shlex.quote(str(args.remote_repo))}',
        f'export VIRTUAL_ENV="$HOME"/{shlex.quote(str(args.remote_venv))}',
        'export PYTHONPATH="$PWD/harness/src${PYTHONPATH:+:$PYTHONPATH}"',
        f"exec {worker}",
    ))


def _probe_gateway(api_base, *, transport=None):
    """Run on Linux. The stock gateway's GET returns configuration even if vLLM is down."""
    import httpx

    stage = f"model gateway {api_base}"
    with httpx.Client(timeout=3., trust_env=False, transport=transport) as client:
        try:
            config = client.get(api_base + "/models").raise_for_status().json()
            if api_base == _INKLING_API_BASE:
                if not any(item["id"] == _INKLING for item in config["data"]):
                    raise RuntimeError(f"{stage} does not serve {_INKLING}")
                return
            if api_base in (_DEFAULT_API_BASE, _THINKING_API_BASE) and config["model"] != _QWEN:
                raise RuntimeError(f"{stage} does not serve {_QWEN}")
            upstream = httpx.URL(config["upstream"])
            if (upstream.scheme != "http" or upstream.host not in {"127.0.0.1", "localhost", "::1"}
                    or not upstream.path.endswith("/chat/completions")):
                raise RuntimeError("Unexpected local gateway upstream. Check its configured URL.")
            models = upstream.copy_with(path=upstream.path.removesuffix("/chat/completions") + "/models")
            stage = f"vLLM on the inference worker ({models})"
            data = client.get(models).raise_for_status().json()["data"]
            if not any(item["id"] == config["model"] for item in data):
                raise RuntimeError(f"{stage} does not serve {config['model']}")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(f"Cannot verify {stage}: {exc}") from exc


def _preflight(args):
    # Custom OpenAI-compatible providers need not expose local_gateway metadata.
    if args.api_base not in (_DEFAULT_API_BASE, _THINKING_API_BASE, _INKLING_API_BASE):
        return
    command = _linux_command(args, "probe", "--api-base", args.api_base, "--model", args.model)
    ssh = ["ssh", "-T", "-n", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes",
           "-o", "ConnectTimeout=6", "--", args.worker_host, command]
    print(f"Checking Fast-RUA gateway and model on {args.worker_host} ...", file=sys.stderr, flush=True)
    try:
        result = subprocess.run(ssh, timeout=16)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Model preflight timed out. The robot was not connected.") from exc
    if result.returncode:
        raise RuntimeError("Model preflight failed. The robot was not connected.")


def _wait_for_ssh_exit(ssh: subprocess.Popen) -> None:
    if ssh.poll() is not None:
        return
    try:
        # Closing the pipe sends SSH EOF. Give the remote owner time to
        # terminate, reap descendants, and report its final exit status.
        ssh.wait(timeout=_SSH_EXIT_S)
    except subprocess.TimeoutExpired:
        ssh.terminate()
        try:
            ssh.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            ssh.kill()
            ssh.wait(timeout=2.0)


def _run(args: argparse.Namespace) -> int:
    _preflight(args)
    from .bridge import make_bridge
    from .calibration import Tron2Calibration

    os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
    calibration = Tron2Calibration(
        args.calibration or args.calibration_root / _BUNDLE,
        args.calibration_root,
    )
    profile_path = args.profile or args.calibration_root / _PROFILE
    robot = json.loads(profile_path.read_text(encoding="utf-8"))["robot"]
    token = secrets.token_urlsafe(32)
    with ExitStack() as stack:
        preview = None
        if args.motion_backend == "limx":
            from .mac_preview import preview_runtime
            from .preview_service import SharedPreview

            folder = preview_runtime()
            if folder is not None:
                preview = SharedPreview(folder)
                print(f"LimX preview · Mac ARM64 {preview.status}", file=sys.stderr, flush=True)
            else:
                print("LimX preview · worker QEMU", file=sys.stderr, flush=True)
        recorder = None
        if args.record:
            from .recording import EpisodeRecording

            recorder = stack.enter_context(EpisodeRecording(
                profile_path, host=args.worker_host, repo=args.remote_repo, remote_out=args.out,
            ))
        server = stack.enter_context(make_bridge(
            calibration, profile_path, 0, token,
            sdk_host=robot["host"], sdk_port=robot["port"], allow_motion=not args.check, preview=preview,
        ))
        thread = Thread(target=server.serve_forever, name="tron2-bridge")
        thread.start()
        ssh = None
        try:
            command = [
                "ssh", "-T",
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ForwardAgent=no",
                "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3",
                "-R", f"127.0.0.1:{args.bridge_port}:127.0.0.1:{server.server_port}",
                "--", args.worker_host, _remote_command(args),
            ]
            # Keep stdin open as the episode lease. A separate session lets
            # Ctrl+C notify the remote owner by EOF before tearing down SSH.
            output = {"stdout": subprocess.PIPE} if recorder is not None else {}
            ssh = subprocess.Popen(command, stdin=subprocess.PIPE, text=True, start_new_session=True, **output)
            if recorder is not None:
                recorder.follow_worker(ssh.stdout)
            ssh.stdin.write(f"{token}\n")
            ssh.stdin.flush()
            return _exit_status(ssh.wait())
        finally:
            if ssh is not None:
                with suppress(BrokenPipeError):
                    ssh.stdin.close()
            try:
                server.shutdown()
                thread.join()
            finally:
                if ssh is not None:
                    _wait_for_ssh_exit(ssh)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m rua_harness.real.tron2", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("preview", help="Manage the offline Mac planning VM")
    preview.add_argument("action", choices=("start", "status", "stop"))
    run = commands.add_parser("run", help="Connect the Wi-Fi robot to the Linux episode")
    run.add_argument("--worker-host", default="A100")
    run.add_argument("--bridge-port", type=int, default=48711, help="Remote loopback port on the worker")
    run.add_argument("--remote-repo", type=Path, default=Path("Fast-RUA-TRON2"), help="Path relative to worker home")
    run.add_argument("--remote-venv", type=Path, default=Path("fast-rua-runtime/python"))
    run.add_argument(
        "--remote-calibration-root", type=Path,
        default=Path("output/fast_rua/tron2_real/calibration"),
    )
    run.add_argument("--remote-calibration", type=Path)
    run.add_argument("--profile", type=Path)
    run.add_argument("--calibration-root", type=Path, default=Path.home() / "tron2_camera_calibration")
    run.add_argument("--calibration", type=Path)
    run.add_argument("--record", action="store_true", help="Record the three RGB cameras and save the episode MP4")
    _episode_args(run)

    calibrate = commands.add_parser("calibrate-table", help="Replace the saved fixed table using head RGB-D only")
    calibrate.add_argument("--calibration-root", type=Path, default=Path.home() / "tron2_camera_calibration")
    calibrate.add_argument("--calibration", type=Path)
    calibrate.add_argument("--profile", type=Path)

    worker = commands.add_parser("worker", help="Run one episode through an open SSH tunnel")
    worker.add_argument("--bridge-port", type=int, required=True)
    worker.add_argument("--calibration-root", type=Path, required=True)
    worker.add_argument("--calibration", type=Path)
    worker.add_argument("--supervise-stdin", action="store_true", help=argparse.SUPPRESS)
    _episode_args(worker)

    probe = commands.add_parser("probe", help="Check the local gateway and its tunnel without opening a robot session")
    _model_args(probe)

    args = parser.parse_args(argv)
    if args.command == "preview":
        from .mac_preview import preview_runtime
        from .preview_service import control

        folder = preview_runtime()
        if folder is None:
            parser.error("Mac ARM64 preview is not configured")
        print(control(folder, args.action))
        return 0
    if args.command == "calibrate-table":
        from .calibration import Tron2Calibration
        from .live import capture_live
        from .tabletop import TABLE_PATH, TableTracker

        try:
            root = args.calibration_root
            calibration = Tron2Calibration(args.calibration or root / _BUNDLE, root)
            frames = capture_live(calibration, args.profile or root / _PROFILE, 15., 30.)
            table = TableTracker(calibration, TABLE_PATH).calibrate(frames["head"])
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Table calibration unchanged: {exc}", file=sys.stderr)
            return 2
        print(f"Saved {TABLE_PATH} (base_Link centre Z {table.center[2]:.4f} m, radius {table.radius_m:.3f} m).")
        return 0
    _resolve_model(parser, args)
    if args.command == "probe":
        try:
            _probe_gateway(args.api_base)
            print(f"Ready: {args.model} at {args.api_base}")
        except RuntimeError as exc:
            print(f"Fast-RUA: {exc}", file=sys.stderr)
            return 2
        return 0
    try:
        args.grasp_offset_mm = grasp_offset(args.prompt, args.grasp_offset_mm)
    except ValueError as exc:
        parser.error(str(exc))
    if args.images_max is None:
        args.images_max = 20 if args.prompt == CHAPTER_PROMPT else 12
    if args.max_steps is not None and (args.motion_backend != "limx" or args.max_steps < 1):
        parser.error("--max-steps requires --motion-backend limx and a positive integer")
    if args.motion_backend == "limx" and args.prompt != CHAPTER_PROMPT:
        parser.error("--motion-backend limx requires --prompt tron2")
    if args.symmetric_ik and args.motion_backend == "move-p":
        parser.error("--symmetric-ik requires --motion-backend move-j or limx")
    try:
        if args.command == "worker" and not args.supervise_stdin:
            return _worker(args)
        with _exit_on_signal():
            if args.command == "run":
                return _run(args)
            worker_flags = [arg for arg in argv[1:] if arg != "--supervise-stdin"]
            command = [sys.executable, "-u", "-m", _MODULE, "worker", *worker_flags]
            return _supervise_worker(command)
    except _Interrupted as exc:
        return 128 + exc.signum
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Fast-RUA TRON2: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
