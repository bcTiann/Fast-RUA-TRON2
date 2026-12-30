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


from . import deployment
from . import CHAPTER_PROMPTS, MOBILE_PROMPT, DEFAULT_PROMPT, GRASP_OFFSETS_MM, PROMPT_FOLDERS, grasp_offset

_BUNDLE = Path("sp_vision/data/final_calibration_20261209/calibration_bundle.json")
_MOBILE_BUNDLE = Path("sp_vision/data/final_calibration_20261230_560/calibration_bundle.json")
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
        help=("System prompt: tron2-mobile (mobile base, requires limx), tron2 (six chapters, 30 mm, multi-view RGB-D), v1 (default), v2 (current multi-view guidance), or v2-a "
              "(2026-12-22 20:22 snapshot, use --grasp-offset-mm 30 for the recorded prompt)"),
    )
    parser.add_argument(
        "--images-max", type=int, choices=(12, 20, 96),
        help="History images. tron2 uses 96 on an upgraded local Qwen gateway, otherwise 20. Other prompts default to 12.",
    )
    parser.add_argument("--task-name", type=_nonempty, help="Task label used by the episode record")
    parser.add_argument("--out", type=Path, default=Path(deployment.OUTPUT))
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
    session_type = Tron2RealSession
    if args.prompt == MOBILE_PROMPT:
        from .mobile_session import MobileSession
        session_type = MobileSession
    session = session_type(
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
        images_low=67 if args.images_max == 96 else (14 if args.prompt in CHAPTER_PROMPTS and args.images_max == 20 else 8),
    )
    episode = RealEpisode(session, settings, args.out)
    episode.image_delta = args.image_delta and args.api_base == _DEFAULT_API_BASE
    episode.rec.event({"kind": "inference_mode", "model": args.model, "thinking_requested": args.thinking,
                       "image_delta": episode.image_delta, "images_max": args.images_max,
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
    if getattr(args, "image_delta", False):
        flags.append("--image-delta")
    if args.max_steps is not None:
        flags.extend(("--max-steps", str(args.max_steps)))
    if args.images_max != 12 or args.prompt in CHAPTER_PROMPTS:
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
    script = getattr(args, "planner_script", None)
    return "\n".join((
        "set -eu",
        f"export TRON2_LIMX_PLANNER={shlex.quote(script)}" if script else "",
        f'cd {deployment.remote_expr(args.remote_repo)}',
        f'export VIRTUAL_ENV={deployment.remote_expr(args.remote_venv)}',
        'export PATH="$VIRTUAL_ENV/bin:$HOME/.local/bin:$PATH"',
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
            return config
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(f"Cannot verify {stage}: {exc}") from exc


def _preflight(args):
    # Custom OpenAI-compatible providers need not expose local_gateway metadata.
    if args.api_base not in (_DEFAULT_API_BASE, _THINKING_API_BASE, _INKLING_API_BASE):
        return
    command = _linux_command(args, "probe", "--api-base", args.api_base, "--model", args.model,
                             "--sam3-url", args.sam3_url)
    ssh = ["ssh", "-T", "-n", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes",
           "-o", "ConnectTimeout=6", "--", args.worker_host, command]
    print(f"Checking Fast-RUA gateway and model on {args.worker_host} ...", file=sys.stderr, flush=True)
    try:
        result = subprocess.run(ssh, timeout=25, stdout=subprocess.PIPE, text=True)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Model preflight timed out. The robot was not connected.") from exc
    if result.returncode:
        raise RuntimeError("Model preflight failed. The robot was not connected.")
    lines = (getattr(result, "stdout", None) or "").splitlines()
    for line in lines:
        if line != "TRON2_IMAGE_DELTA_V1_96":
            print(line)
    args.image_delta = args.api_base == _DEFAULT_API_BASE and "TRON2_IMAGE_DELTA_V1_96" in lines
    if args.image_delta and args.auto_images and args.prompt in CHAPTER_PROMPTS:
        args.images_max = 96
    if args.images_max == 96 and not args.image_delta:
        raise RuntimeError("Local gateway does not advertise 96 images. The robot was not connected.")
    if args.image_delta:
        print(f"Qwen · {args.images_max} images · incremental transfer", file=sys.stderr)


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


def _check_worker_planner(args):
    command = _linux_command(args, "check-planner")
    result = subprocess.run(["ssh", "-T", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
                             "--", args.worker_host, command], timeout=25)
    if result.returncode:
        raise RuntimeError("LimX launcher unavailable. Check planner.remote_script on the worker. "
                           "The robot was not connected.")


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
    robot = deployment.robot_settings(profile_path, calibration)
    mobile = args.prompt == MOBILE_PROMPT
    stop_key = os.environ.get("TRON2_STOP_TOKEN") if mobile and not args.check else None
    port = 0
    if stop_key:
        if not stop_key.isascii() or not stop_key.isprintable() or any(c.isspace() for c in stop_key) or len(stop_key) < 32:
            raise ValueError("Use a random TRON2_STOP_TOKEN of at least 32 ASCII characters")
        port = int(os.environ.get("TRON2_STOP_PORT", "48736"))
        if not 1 <= port <= 65535:
            raise ValueError("Invalid TRON2_STOP_PORT")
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
                if not args.check:
                    _check_worker_planner(args)
                print("LimX preview · worker QEMU", file=sys.stderr, flush=True)
        recorder = None
        if args.record:
            from .recording import EpisodeRecording

            recorder = stack.enter_context(EpisodeRecording(
                profile_path, host=args.worker_host, repo=args.remote_repo, remote_out=args.out,
                **({"upload": True} if args.upload_recording else {}),
            ))
        server = stack.enter_context(make_bridge(
            calibration, profile_path, port, token,
            sdk_host=robot["host"], sdk_port=robot["port"], allow_motion=not args.check, preview=preview, mobile=mobile,
        ))
        if stop_key:
            server.stop_auth = f"Bearer {stop_key}".encode("ascii")
            print(f"Operator stop enabled on loopback port {port}", file=sys.stderr)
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
            if mobile:
                server.bridge.mobile.close()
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
    run.add_argument("--worker-host", default=deployment.WORKER)
    run.add_argument("--bridge-port", type=int, default=48711, help="Remote loopback port on the worker")
    run.add_argument("--remote-repo", type=Path, default=Path(deployment.REPO), help="Absolute or relative to worker home")
    run.add_argument("--remote-venv", type=Path, default=Path(deployment.VENV))
    run.add_argument(
        "--remote-calibration-root", type=Path,
        default=Path("output/fast_rua/tron2_real/calibration"),
    )
    run.add_argument("--remote-calibration", type=Path)
    run.add_argument("--profile", type=Path)
    run.add_argument("--calibration-root", type=Path, default=Path.home() / "tron2_camera_calibration")
    run.add_argument("--calibration", type=Path)
    run.add_argument("--record", action="store_true", help="Record the three RGB cameras and save the episode MP4")
    run.add_argument("--upload-recording", action="store_true", help="Also send the completed MP4 to the worker")
    _episode_args(run)

    calibrate = commands.add_parser("calibrate-table", help="Replace the saved fixed table using head RGB-D only")
    calibrate.add_argument("--calibration-root", type=Path, default=Path.home() / "tron2_camera_calibration")
    calibrate.add_argument("--calibration", type=Path)
    calibrate.add_argument("--profile", type=Path)
    calibrate.add_argument("--prompt", choices=("tron2", MOBILE_PROMPT))
    calibrate.add_argument("--snapshot", type=Path, help="Use an archived RGB-D snapshot instead of live capture")

    worker = commands.add_parser("worker", help="Run one episode through an open SSH tunnel")
    worker.add_argument("--bridge-port", type=int, required=True)
    worker.add_argument("--calibration-root", type=Path, required=True)
    worker.add_argument("--calibration", type=Path)
    worker.add_argument("--supervise-stdin", action="store_true", help=argparse.SUPPRESS)
    worker.add_argument("--image-delta", action="store_true", help=argparse.SUPPRESS)
    _episode_args(worker)

    probe = commands.add_parser("probe", help="Check the local gateway and its tunnel without opening a robot session")
    _model_args(probe)
    probe.add_argument("--sam3-url")

    commands.add_parser("check-planner", help="Validate the worker LimX launcher without starting it")
    for sub in (preview, run, calibrate):
        sub.add_argument("--config", type=Path, help="Workstation deployment JSON")
    if argv and argv[0] in ("preview", "run", "calibrate-table") and not {"--help", "-h"}.intersection(argv):
        pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        pre.add_argument("--config")
        try:
            cfg, path = deployment.load(pre.parse_known_args(argv[1:])[0].config)
            local, remote = deployment.defaults(cfg, path)
            planner = cfg.get("planner", {})
            calibrate.set_defaults(**local)
            run.set_defaults(**local, **remote, planner_script=planner.get("remote_script"))
            if "mode" in planner:
                os.environ["TRON2_LIMX_PREVIEW"] = planner["mode"]
            if "preview_dir" in planner:
                os.environ["TRON2_PREVIEW_DIR"] = planner["preview_dir"]
                if planner.get("mode", "auto") != "qemu" and not Path(planner["preview_dir"]).expanduser().is_dir():
                    raise ValueError("planner.preview_dir does not exist")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Invalid deployment configuration: {exc}")
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            deployment.check_host(args.worker_host)
            deployment.port(args.bridge_port)
        except ValueError as exc:
            parser.error(str(exc))
        if args.upload_recording and not args.record:
            parser.error("--upload-recording requires --record")
    if args.command == "check-planner":
        path = deployment.planner_path()
        if not path.is_file() or not path.stat().st_size or subprocess.run(["bash", "-n", str(path)]).returncode:
            parser.error(f"Missing or invalid LimX launcher: {path}")
        return 0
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
        from .tabletop import TABLE_PATH, TableTracker, is_mobile, mobile_table_path

        try:
            root = args.calibration_root
            bundle = _MOBILE_BUNDLE if args.prompt == MOBILE_PROMPT else _BUNDLE
            calibration = Tron2Calibration(args.calibration or root / bundle, root)
            robot_id = calibration.provenance["robot_accid"]
            mobile = is_mobile(robot_id)
            if args.prompt and mobile != (args.prompt == MOBILE_PROMPT):
                raise ValueError("Prompt and table calibration robot differ")
            if args.snapshot is not None:
                from .snapshot import load_snapshot
                frames = load_snapshot(calibration, args.snapshot)
            else:
                from .live import capture_live
                profile = args.profile or root / _PROFILE
                if args.profile:
                    deployment.robot_settings(profile, calibration)
                frames = capture_live(calibration, profile, 15., 60. if mobile else 30.)
            path = mobile_table_path(robot_id) if mobile else TABLE_PATH
            table = TableTracker(calibration, path, height_only=mobile).calibrate(frames["head"])
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Table calibration unchanged: {exc}", file=sys.stderr)
            return 2
        if mobile:
            print(f"Saved {path} ({robot_id} base_Link Z {table.center[2]:.4f} m).")
        else:
            print(f"Saved {TABLE_PATH} (base_Link centre Z {table.center[2]:.4f} m, radius {table.radius_m:.3f} m).")
        return 0
    _resolve_model(parser, args)
    if args.command == "probe":
        try:
            config = _probe_gateway(args.api_base)
            if args.sam3_url:
                from rua_harness.vision.sam3_client import Sam3Client, Sam3Error
                try:
                    with Sam3Client(args.sam3_url, timeout_s=4.) as sam:
                        if not sam.health().get("ok"):
                            raise RuntimeError("SAM3 is not ready")
                    print("Ready: SAM3")
                except Sam3Error as exc:
                    raise RuntimeError(f"SAM3 preflight failed: {exc}") from exc
            if (args.api_base == _DEFAULT_API_BASE and config.get("rua_image_delta") == 1
                    and config.get("images_max") == 96):
                print("TRON2_IMAGE_DELTA_V1_96")
            print(f"Ready: {args.model} at {args.api_base}")
        except RuntimeError as exc:
            print(f"Fast-RUA: {exc}", file=sys.stderr)
            return 2
        return 0
    try:
        args.grasp_offset_mm = grasp_offset(args.prompt, args.grasp_offset_mm)
    except ValueError as exc:
        parser.error(str(exc))
    args.auto_images = args.images_max is None
    if args.images_max is None:
        args.images_max = 20 if args.prompt in CHAPTER_PROMPTS else 12
    if args.max_steps is not None and (args.motion_backend != "limx" or args.max_steps < 1):
        parser.error("--max-steps requires --motion-backend limx and a positive integer")
    if args.motion_backend == "limx" and args.prompt not in CHAPTER_PROMPTS:
        parser.error("--motion-backend limx requires --prompt tron2 or tron2-mobile")
    if args.prompt == MOBILE_PROMPT and args.motion_backend != "limx":
        parser.error("--prompt tron2-mobile requires --motion-backend limx")
    if args.prompt == MOBILE_PROMPT:
        # Resolve each host's own root. Pass the worker an explicit path so
        # its fixed-arm default cannot select a different robot.
        if args.calibration is None:
            args.calibration = args.calibration_root / _MOBILE_BUNDLE
        if args.command == "run" and args.remote_calibration is None:
            args.remote_calibration = args.remote_calibration_root / _MOBILE_BUNDLE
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
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        print(f"Fast-RUA TRON2: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
