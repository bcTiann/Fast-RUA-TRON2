#!/usr/bin/env python3
"""Show exposure-matched TRON2 tool and wrist projections from read-only ROS RGB."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "harness/src"))

from rua_harness.real.tron2.calibration import Tron2Calibration  # noqa: E402
from rua_harness.real.tron2.live import LiveCaptureStream  # noqa: E402
from rua_harness.real.tron2.snapshot import load_snapshot  # noqa: E402
from rua_harness.real.tron2.tcp_overlay import render_tcp_overlay  # noqa: E402


WINDOW = "TRON2 TCP overlay | ROS read-only"
KEYS = "O  wrist optics    P  +30/+52    A  axes    S  save PNG + JSON    Q / Esc  quit"


def save_capture(directory: Path, rgb: np.ndarray, report: dict) -> Path:
    """Save the exact rendered frame and its exposure-matched joint data together."""
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)
    destination = directory / stamp.strftime("%Y%m%dT%H%M%S.%fZ")
    meta = {**report, "saved_at_utc": stamp.isoformat(), "image": "projection.png"}
    with TemporaryDirectory(prefix=".tcp-overlay-", dir=directory) as temporary:
        staging = Path(temporary) / destination.name
        staging.mkdir()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(staging / meta["image"]), bgr):
            raise OSError("OpenCV could not write the projection PNG")
        (staging / "projection.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        staging.rename(destination)
    return destination


def _capture_frames(stream, stop, latest):
    try:
        while not stop.is_set():
            start = monotonic()
            try:
                frames = stream.capture(include_wrist_depth=False)
            except (OSError, RuntimeError, ValueError) as exc:
                latest.append((None, str(exc)))
                stop.wait(0.5)
            else:
                latest.append((frames, ""))
                stop.wait(max(0.0, 0.1 - (monotonic() - start)))
    finally:
        stream.close()


def _preview_frame(rgb, state, active, message):
    # Controls are added below the native image so pixel coordinates still match the saved views.
    height, width = rgb.shape[:2]
    canvas = np.full((height + 59, width, 3), (21, 26, 33), dtype=np.uint8)
    canvas[:height] = rgb
    layer_status = "    ".join(
        f"{key}: {'on' if active[field] else 'off'}"
        for key, field in (("Optics", "show_cameras"), ("Candidates", "show_candidates"), ("Axes", "show_axes"))
    )
    cv2.putText(canvas, KEYS, (12, height + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                (225, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{state}   |   {layer_status}   |   {message}"[:170], (12, height + 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.49, (200, 224, 237), 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def _display(calibration, source, output, *, stream=None, frames=None):
    if not cv2.currentUIFramework():
        raise RuntimeError("A desktop OpenCV build is required. Use opencv-python, or --save-once for a headless export.")
    active = dict(show_cameras=True, show_candidates=True, show_axes=True)
    latest = deque(maxlen=1)
    stop = Event()
    worker = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1440, 410)
    try:
        if stream is not None:
            worker = Thread(target=_capture_frames, args=(stream, stop, latest), name="tron2-color")
            worker.start()
        rgb = np.zeros((480, 1920, 3), dtype=np.uint8)
        report = None
        received_at = None
        error = ""
        message = ""
        render_pending = True
        display_pending = True
        previous_state = ""
        while True:
            if latest:
                incoming, error = latest.pop()
                if incoming is not None:
                    frames = incoming
                    received_at = monotonic()
                    render_pending = True
                display_pending = True
            if render_pending and frames is not None:
                rgb, report = render_tcp_overlay(calibration, frames, **active)
                report.update(calibration=calibration.provenance, source=source)
                render_pending = False
                display_pending = True
            state = "OFFLINE REPLAY"
            if stream is not None:
                fresh = received_at is not None and monotonic() - received_at < 1.0 and not error
                state = "LIVE RGB" if fresh else "WAITING FOR RGB" if report is None else "STALE FRAME"
            if display_pending or state != previous_state:
                cv2.imshow(WINDOW, _preview_frame(rgb, state, active, error or message))
                display_pending = False
                previous_state = state
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) == 0:
                break
            field = {ord("o"): "show_cameras", ord("p"): "show_candidates", ord("a"): "show_axes"}.get(key | 32)
            if field is not None:
                active[field] = not active[field]
                render_pending = True
                display_pending = True
            if key in (ord("s"), ord("S")):
                if report is not None and state != "STALE FRAME":
                    try:
                        saved = save_capture(output, rgb, report)
                    except OSError as exc:
                        message = str(exc)
                    else:
                        print(saved, flush=True)
                        message = f"Saved {saved.name}"
                else:
                    message = "Wait for a fresh synchronized frame before saving"
                display_pending = True
    finally:
        stop.set()
        if worker is not None:
            worker.join()
        cv2.destroyAllWindows()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=KEYS)
    parser.add_argument("--calibration-root", type=Path, default=Path.home() / "tron2_camera_calibration")
    parser.add_argument("--calibration", type=Path, help="Defaults to the measured 2026-12-09 bundle")
    parser.add_argument("--profile", type=Path, help="ROS 2 SSH observation profile")
    parser.add_argument("--snapshot", type=Path, help="Replay a saved color/joint snapshot without connecting")
    parser.add_argument("--save-once", action="store_true", help="Save one annotated set without opening a window")
    parser.add_argument("--out", type=Path, default=REPO / "output/fast_rua/tron2_observe/tcp-overlay")
    args = parser.parse_args(argv)
    profile_dir = args.calibration_root / "sp_vision"
    bundle = args.calibration or profile_dir / "data/final_calibration_20261209/calibration_bundle.json"
    profile = args.profile or profile_dir / "configs/robot_profile.json"
    try:
        calibration = Tron2Calibration(bundle, args.calibration_root)
        if args.snapshot is not None:
            frames = load_snapshot(calibration, args.snapshot)
            source = {"mode": "snapshot", "path": str(args.snapshot.resolve())}
            stream = None
        else:
            frames = None
            source = {"mode": "ros2_color_only", "profile": str(profile.resolve())}
            stream = LiveCaptureStream(calibration, profile, timeout_s=3.0, max_camera_skew_ms=30.0, color_only=True)
        if args.save_once:
            if stream is not None:
                try:
                    frames = stream.capture(include_wrist_depth=False)
                finally:
                    stream.close()
            rgb, report = render_tcp_overlay(calibration, frames)
            report.update(calibration=calibration.provenance, source=source)
            print(save_capture(args.out, rgb, report))
        else:
            _display(calibration, source, args.out, stream=stream, frames=frames)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"TRON2 TCP preview: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
