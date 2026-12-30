"""Verify continuous TRON2 RGB recording with no ROS, SDK, or network connection."""

import base64
from contextlib import closing, nullcontext
import io
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import pytest


_FAKE_SENSOR = """
from pathlib import Path
import sys

sys.stdout.write(sys.argv[1])
sys.stdout.flush()
Path(sys.argv[2]).touch()
sys.stdin.buffer.read()
"""


def _camera_frames(cv2, cameras, levels):
    packets = []
    for tick, level in enumerate(levels):
        images = {}
        # BGR: head red, left wrist green, right wrist blue.
        for name, channel in zip(cameras, (2, 1, 0), strict=True):
            frame = np.full((24, 32, 3), 20, dtype=np.uint8)
            frame[:, :, channel] = level
            ok, jpeg = cv2.imencode(".jpg", frame)
            assert ok
            images[name] = base64.b64encode(jpeg).decode("ascii")
        packets.append(json.dumps({"tick": tick, "images": images}) + "\n")
    return "".join(packets)


def _wait_for_frames_ready(marker):
    deadline = time.monotonic() + 8
    while not marker.exists():
        assert time.monotonic() < deadline, "The synthetic sensor failed to emit its RGB packets"
        time.sleep(0.01)


@pytest.mark.parametrize(
    ("associated", "interrupted", "upload_fails", "host", "should_upload"),
    [
        (True, False, False, "worker.invalid", True),
        (True, True, False, "worker.invalid", True),
        (False, False, False, "worker.invalid", False),
        (True, False, True, "worker.invalid", True),
        (True, False, False, "team-gpu", False),
        (True, False, False, "wA800", False),
        (True, True, False, "user@wa800", False),
        (True, False, False, "A100", False),
        (True, True, False, "user@a100", False),
    ],
    ids=["episode", "ctrl-c", "local-fallback", "upload-error", "team-local", "wa800-local", "wa800-ctrl-c", "a100-local", "a100-ctrl-c"],
)
def test_recording_flushes_three_rgb_streams(
    monkeypatch, tmp_path, capsys, associated, interrupted, upload_fails, host, should_upload,
):
    cv2 = pytest.importorskip("cv2")
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    from rua_harness.real.tron2 import recording

    levels = (65, 130, 210)
    packets = _camera_frames(cv2, ("head", "left_wrist", "right_wrist"), levels)
    marker = tmp_path / "producer-ready"
    profile = tmp_path / "profile.json"
    repo = Path("project/Fast-RUA-TRON2")
    remote_out = Path("output/fast_rua/tron2_real")
    local_root = tmp_path / "recordings"
    episode = remote_out / "basket-lift_s0_lx-20261210T201236"
    worker_lines = ["Fast-RUA worker starting", "{invalid json}", '{"event":"worker ready"}']
    if associated:
        worker_lines.append(json.dumps({"episode": str(episode)}))
    worker_stdout = io.StringIO("\n".join(worker_lines) + "\n")
    uploads = []

    def recording_command(profile_path):
        assert profile_path == profile
        return [sys.executable, "-u", "-c", _FAKE_SENSOR, packets, str(marker)]

    def upload_recording(path, *, host, repo, episode):
        assert path.is_file(), "The MP4 must be finalized before upload"
        uploads.append((Path(path), host, Path(repo), Path(episode)))
        if upload_fails:
            raise OSError("fixture upload failure")

    monkeypatch.setattr(recording, "_recording_command", recording_command)
    monkeypatch.setattr(recording, "_upload_recording", upload_recording)

    expected_exit = pytest.raises(KeyboardInterrupt) if interrupted else nullcontext()
    with expected_exit:
        with recording.EpisodeRecording(
            profile, host=host, repo=repo, remote_out=remote_out, local_root=local_root,
            **({"upload": True} if host == "worker.invalid" else {}),
        ) as capture:
            _wait_for_frames_ready(marker)
            capture.follow_worker(worker_stdout)
            if interrupted:
                raise KeyboardInterrupt

    output = capsys.readouterr()
    assert all(line in output.out for line in worker_lines)
    if upload_fails:
        assert "fixture upload failure" in output.err
    movies = list(local_root.rglob("*.mp4"))
    assert len(movies) == 1
    movie = movies[0]
    assert movie.name == "recording.mp4"
    if associated:
        assert movie == local_root / episode.name / "recording.mp4"
    else:
        assert movie.parent.name.startswith("capture-")
    assert uploads == ([(movie, host, repo, episode)] if should_upload else [])
    assert ('"episode_recording"' in output.out) == (should_upload and not upload_fails)

    with closing(ffmpeg.read_frames(str(movie), pix_fmt="bgr24")) as reader:
        metadata = next(reader)
        assert metadata["codec"] == "h264"
        assert metadata["fps"] == 8
        assert metadata["size"] == (1920, 1080)
        frames = list(reader)

    assert len(frames) == len(levels)
    for raw_frame, level in zip(frames, levels, strict=True):
        frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(1080, 1920, 3)
        panels = frame[[536, 299, 835], [640, 1596, 1596]]
        expected_bgr = ((20, 20, level), (20, level, 20), (level, 20, 20))
        np.testing.assert_allclose(panels, expected_bgr, atol=15, rtol=0)


def test_recording_loads_the_publishers_ros_environment(monkeypatch):
    from rua_harness.real.tron2 import recording

    monkeypatch.setattr(
        recording, "_connection", lambda _: (["ssh", "fixture"], "/opt/ros/setup.bash", 7, {}),
    )
    command = recording._recording_command(Path("profile.json"))
    remote = shlex.split(command[-1])[-1]
    assert "source /etc/ros-bringup-ros2.env" in remote
    assert remote.index("source /etc/ros-bringup-ros2.env") < remote.index("export ROS_DOMAIN_ID=7")
    assert remote.index("export ROS_DOMAIN_ID=7") < remote.index("exec python3")


def test_mosaic_preserves_full_view_and_marks_missing_camera():
    cv2 = pytest.importorskip("cv2")
    from rua_harness.real.tron2.recording import _mosaic

    # A wide, non-native stream should be letterboxed, with both edges intact.
    wide = np.full((90, 160, 3), 100, dtype=np.uint8)
    wide[:, :10] = 50
    wide[:, -10:] = 200
    ok, png = cv2.imencode(".png", wide)
    assert ok
    images = {"head": base64.b64encode(png).decode("ascii")}
    frame = _mosaic(images, tick=0)
    assert np.all(frame[536, 8] == 50)
    assert np.all(frame[536, 1271] == 200)
    assert frame[70, 640].max() < 50
    for center in (299, 835):
        assert frame[center - 20:center + 20, 1500:1700].max() > 120
    later = _mosaic(images, tick=8)
    np.testing.assert_array_equal(frame[:1010], later[:1010])
    assert np.any(frame[1010:] != later[1010:])
