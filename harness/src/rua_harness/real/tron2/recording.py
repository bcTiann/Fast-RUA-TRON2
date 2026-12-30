"""Record the three TRON2 RGB topics independently of Harness camera requests."""

from __future__ import annotations

import base64
from contextlib import suppress
import inspect
import json
import os
from pathlib import Path, PurePosixPath
from select import select
import shlex
import subprocess
import sys
from tempfile import mkdtemp
from threading import Thread
from time import monotonic

import cv2
import numpy as np

from .live import _COLOR_TOPICS, _connection, _ros_environment


_FPS = 8
_WIDTH, _HEIGHT = 1920, 1080
# 4:3 RGB views, 8 px gutters. Keep labels and timecode outside the images.
_PANELS = {
    "head": (8, 62, 1264, 948),
    "left_wrist": (1280, 62, 632, 474),
    "right_wrist": (1280, 598, 632, 474),
}


def _rgb_agent():
    """Run on the ROS 2 sensor host and stream only compressed RGB images."""
    import base64
    import json
    from select import select
    import sys
    import time

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    config = json.loads(sys.argv[1])
    latest = {}

    def callback(name):
        def receive(image):
            if image.data:
                latest[name] = (time.monotonic(), image.data)
        return receive

    rclpy.init(args=[])
    node = rclpy.create_node("rua_tron2_rgb_recorder")
    try:
        for name, topic in config["topics"].items():
            node.create_subscription(CompressedImage, topic, callback(name), qos_profile_sensor_data)
        start = None
        previous = -1
        while not select([sys.stdin], [], [], 0)[0]:
            rclpy.spin_once(node, timeout_sec=0.03)
            if not latest:
                continue
            now = time.monotonic()
            if start is None:
                start = now
            tick = int((now - start) * config["fps"])
            if tick <= previous:
                continue
            images = {
                name: base64.b64encode(data).decode("ascii")
                for name, (received, data) in latest.items() if now - received < 0.75
            }
            print(json.dumps({"tick": tick, "images": images}), flush=True)
            previous = tick
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _recording_command(profile_path):
    command, setup, domain, _ = _connection(profile_path)
    program = inspect.getsource(_rgb_agent) + "\n_rgb_agent()\n"
    config = json.dumps({"topics": _COLOR_TOPICS, "fps": _FPS})
    remote = _ros_environment(setup, domain) + f"exec python3 -u -c {shlex.quote(program)} {shlex.quote(config)}"
    return [*command, f"bash -c {shlex.quote(remote)}"]


def _mosaic(images: dict, tick: int = 0) -> np.ndarray:
    canvas = np.empty((_HEIGHT, _WIDTH, 3), dtype=np.uint8)
    canvas[:] = (25, 20, 16)
    white = (247, 244, 238)
    muted = (188, 171, 154)
    accent = (189, 213, 79)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for name, (left, top, panel_w, panel_h) in _PANELS.items():
        panel = canvas[top:top + panel_h, left:left + panel_w]
        panel[:] = (38, 32, 27)
        cv2.rectangle(canvas, (left + 8, top - 43), (left + 13, top - 20), accent, -1)
        label = name.replace("_", " ").upper()
        cv2.putText(canvas, label, (left + 28, top - 21), font, 0.86, white, 2, cv2.LINE_AA)
        image = None
        if encoded := images.get(name):
            compressed = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8)
            image = cv2.imdecode(compressed, cv2.IMREAD_COLOR)
        if image is None:
            cv2.putText(panel, "NO RGB", (panel_w // 2 - 62, panel_h // 2 + 10),
                        font, 1, muted, 2, cv2.LINE_AA)
            continue
        height, width = image.shape[:2]
        scale = min(panel_w / width, panel_h / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        x, y = (panel_w - w) // 2, (panel_h - h) // 2
        interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
        cv2.resize(image, (w, h), dst=panel[y:y + h, x:x + w], interpolation=interpolation)

    minutes, seconds = divmod(tick / _FPS, 60)
    elapsed = f"{int(minutes):02d}:{seconds:06.3f}"
    cv2.putText(canvas, "Fast-RUA   /   TRON2", (16, 1052), font, 0.85, muted, 2, cv2.LINE_AA)
    width = cv2.getTextSize(elapsed, font, 0.9, 2)[0][0]
    cv2.putText(canvas, elapsed, (1264 - width, 1052), font, 0.9, white, 2, cv2.LINE_AA)
    return canvas


def _write_frame(pipe, frame: np.ndarray) -> None:
    data = memoryview(frame).cast("B")
    deadline = monotonic() + 3.0
    while data:
        remaining = deadline - monotonic()
        if remaining <= 0 or not select([], [pipe], [], remaining)[1]:
            raise TimeoutError("Video encoder stopped accepting frames")
        try:
            sent = os.write(pipe.fileno(), data)
        except BlockingIOError:
            continue
        data = data[sent:]


def _finish_process(process: subprocess.Popen, timeout: float) -> int:
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            return process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait(timeout=2.0)


def _episode_path(line: str, root: PurePosixPath) -> PurePosixPath | None:
    try:
        record = json.loads(line)
    except ValueError:
        return None
    if not isinstance(record, dict) or set(record) != {"episode"} or not isinstance(record["episode"], str):
        return None
    path = PurePosixPath(record["episode"])
    if path.parent == root and path.name and ".." not in path.parts:
        return path
    return None


def _upload_recording(path: Path, *, host: str, repo: Path, episode: PurePosixPath) -> None:
    """Publish a complete video beside the worker's existing episode logs."""
    destination = shlex.quote(str(episode / "recording.mp4"))
    scratch = shlex.quote(str(episode / ".recording.XXXXXXXX"))
    command = "\n".join((
        "set -eu",
        f'cd "$HOME"/{shlex.quote(str(repo))}',
        f"test -d {shlex.quote(str(episode))}",
        f"temporary=$(mktemp {scratch})",
        """trap 'rm -f -- "$temporary"' EXIT""",
        'cat > "$temporary"',
        f'test "$(wc -c < "$temporary")" -eq {path.stat().st_size}',
        f'mv -n -- "$temporary" {destination}',
        'test ! -e "$temporary"',
    ))
    with path.open("rb") as stream:
        subprocess.run(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "ConnectTimeout=8", "--", host, command],
            stdin=stream, stdout=subprocess.DEVNULL, timeout=120, check=True,
        )


class EpisodeRecording:
    """Capture independently on the Mac and attach the finished MP4 to its episode."""

    def __init__(self, profile_path: Path, *, host: str, repo: Path, remote_out: Path,
                 local_root: Path = Path("output/fast_rua/tron2_recordings")):
        self.profile_path = profile_path
        self.host = host
        self.repo = repo
        self.remote_out = PurePosixPath(remote_out)
        self.local_root = local_root
        self.episode = None
        self._worker_output = None
        self._frames = 0
        self._error = None

    def __enter__(self):
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError as exc:
            raise RuntimeError("--record needs uv run --with imageio-ffmpeg==0.6.0") from exc

        source = _recording_command(self.profile_path)
        ffmpeg = get_ffmpeg_exe()
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._scratch = Path(mkdtemp(prefix=".capture-", dir=self.local_root))
        self._movie = self._scratch / "recording.mp4"
        try:
            self._encoder = subprocess.Popen(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                 "-pixel_format", "bgr24", "-video_size", f"{_WIDTH}x{_HEIGHT}",
                 "-framerate", str(_FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self._movie)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True,
                bufsize=0,
            )
            try:
                self._camera = subprocess.Popen(
                    source, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
                )
            except BaseException:
                self._encoder.stdin.close()
                _finish_process(self._encoder, 2.0)
                raise
        except BaseException:
            self._discard_incomplete()
            raise
        self._writer = Thread(target=self._encode, name="tron2-video-writer")
        self._writer.start()
        return self

    def _encode(self) -> None:
        previous_frame = None
        last_tick = -1
        try:
            os.set_blocking(self._encoder.stdin.fileno(), False)
            for line in self._camera.stdout:
                packet = json.loads(line)
                tick = packet["tick"]
                if type(tick) is not int or tick <= last_tick:
                    raise ValueError("Invalid video sample index")
                frame = _mosaic(packet["images"], tick)
                for _ in range(last_tick + 1, tick):
                    _write_frame(self._encoder.stdin, previous_frame if previous_frame is not None else frame)
                    self._frames += 1
                _write_frame(self._encoder.stdin, frame)
                self._frames += 1
                previous_frame, last_tick = frame, tick
        except (KeyError, TypeError, ValueError, OSError, cv2.error) as error:
            self._error = str(error)
        finally:
            with suppress(OSError):
                self._encoder.stdin.close()

    def follow_worker(self, stdout) -> None:
        def mirror():
            with stdout:
                for line in stdout:
                    if self.episode is None:
                        self.episode = _episode_path(line, self.remote_out)
                    print(line, end="", flush=True)

        self._worker_output = Thread(target=mirror, name="tron2-worker-output")
        self._worker_output.start()

    def _discard_incomplete(self) -> None:
        with suppress(OSError):
            self._movie.unlink(missing_ok=True)
            self._scratch.rmdir()

    def __exit__(self, *_):
        complete = False
        try:
            with suppress(OSError):
                self._camera.stdin.close()
            source_status = _finish_process(self._camera, 3.0)
            self._writer.join(timeout=6.0)
            if self._writer.is_alive():
                self._encoder.terminate()
                self._writer.join(timeout=4.0)
            encode_status = _finish_process(self._encoder, 6.0)
            self._writer.join()
            self._camera.stdout.close()
            if self._worker_output is not None:
                self._worker_output.join()
            if self._error or source_status:
                print(f"TRON2 recording source: {self._error or f'exit {source_status}'}", file=sys.stderr)
            if not self._frames:
                print("TRON2 recording received no RGB frames; no MP4 was saved", file=sys.stderr)
                return
            if encode_status != 0 or not self._movie.is_file():
                print("TRON2 recording did not produce a playable MP4", file=sys.stderr)
                return
            complete = True
            fallback = self.local_root / self._scratch.name.lstrip(".")
            destination = self.local_root / self.episode.name if self.episode is not None else fallback
            if destination.exists():
                destination = fallback
            self._scratch.rename(destination)
            self._movie = destination / "recording.mp4"
            print(json.dumps({"recording": str(self._movie.resolve())}), flush=True)
            # The Mac dashboard reads the local MP4 by episode name.
            worker = self.host.rsplit("@", 1)[-1].casefold()
            if self.episode is not None and worker not in {"wa800", "a100"}:
                _upload_recording(self._movie, host=self.host, repo=self.repo, episode=self.episode)
                print(json.dumps({"episode_recording": str(self.episode / "recording.mp4")}), flush=True)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"TRON2 recording could not be saved or synchronized: {error}", file=sys.stderr)
            if complete:
                print(f"Local video retained at {self._movie.resolve()}", file=sys.stderr)
        finally:
            if not complete:
                self._discard_incomplete()
