"""Evaluate the read-only Fast-RUA perception tools on real TRON2 observations."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path



def positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def _inputs(args, calibration):
    if args.live:
        from .live import capture_live

        return capture_live(calibration, args.live, args.timeout_s, args.max_camera_skew_ms)

    from .replay import load_head_snapshot, load_wrist_view

    frames = {}
    for name, loader, path in (
        ("head", load_head_snapshot, args.head_snapshot),
        ("left_wrist", load_wrist_view, args.left_view),
        ("right_wrist", load_wrist_view, args.right_view),
    ):
        spec = calibration.cameras[name]
        frames[name] = loader(path, spec.matrix, spec.distortion, spec.size)
    return frames


def _run(args) -> int:
    os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
    from PIL import Image

    from rua_harness.kernel.host import CallFailed

    from .calibration import Tron2Calibration
    from .observer import Tron2Observer, checkerboard, compare_board

    calibration = Tron2Calibration(args.calibration, args.calibration_root)
    frames = _inputs(args, calibration)
    mode = "live" if args.live else "replay"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.out or Path("output/fast_rua/tron2_observe") / f"{mode}-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    pictures = []
    events = []

    def attach(_kind, image, caption):
        filename = f"look-{len(pictures) + 1}.png"
        Image.fromarray(image).save(output / filename)
        pictures.append({"file": filename, "caption": caption})

    observer = Tron2Observer(calibration, frames, attach, args.sam3_url, events.append)
    record = {
        "mode": mode,
        "calibration": calibration.provenance,
        "cameras": observer.report(),
        "output": str(output.resolve()),
        "pictures": pictures,
        "events": events,
        "errors": [],
    }
    try:
        record["look"] = observer.dispatch("look", ("all",), {}).cams
        if args.checkerboard:
            columns, rows, square_mm = args.checkerboard
            board = {
                name: checkerboard(view, int(columns), int(rows), square_mm / 1000.0)
                for name, view in observer.views.items()
            }
            record["checkerboard"] = board
            wrists = ("left_wrist", "right_wrist") if args.checkerboard_wrist == "both" else (
                f"{args.checkerboard_wrist}_wrist",
            )
            missing = [name for name in ("head", *wrists) if not board[name]["found"]]
            if missing:
                record["errors"].append("Checkerboard corners were not found in: " + ", ".join(missing))
            if board["head"].get("valid_depth_corners", 0) < 4:
                record["errors"].append("Too few checkerboard corners have aligned head depth")
            if args.live:
                comparisons = {
                    name: compare_board(board["head"], board[name]) for name in wrists
                }
                record["synchronized_board"] = comparisons
                for name, result in comparisons.items():
                    if result["comparable"] and (
                        result["center_difference_mm"] > 15.0 or result["orientation_difference_deg"] > 2.0
                    ):
                        record["errors"].append(f"{name} exceeds the checkerboard center or orientation tolerance")
        if args.measure:
            thing = observer.dispatch("measure", (args.measure,), {})
            record["measurement"] = {
                "target": args.measure,
                "found": thing.found,
                "center_base_m": thing.center if thing.found else None,
                "size_m": thing.size,
                "camera_views": list(thing.views),
                "why_missing": thing.why_missing,
            }
            if thing.found and thing.masks:
                observer.dispatch("look", ("head",), {"masks": thing})
            if not thing.found:
                record["errors"].append(f"SAM3/RGB-D did not measure {args.measure!r}")
    except (CallFailed, ValueError) as exc:
        record["errors"].append(str(exc))
    finally:
        observer.close()
    record["success"] = not record["errors"]
    (output / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    summary_fields = ("mode", "output", "look", "checkerboard", "synchronized_board", "measurement", "errors", "success")
    print(json.dumps({key: record[key] for key in summary_fields if key in record}, ensure_ascii=False))
    return 0 if record["success"] else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True, help="Measured three-camera bundle JSON")
    parser.add_argument("--calibration-root", type=Path, required=True, help="Existing calibration checkout")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--head-snapshot", type=Path, help="Recorded head RGB-D ZIP")
    inputs.add_argument("--live", type=Path, help="Existing ROS 2 observation profile JSON")
    parser.add_argument("--left-view", type=Path, help="Recorded left RGB view directory")
    parser.add_argument("--right-view", type=Path, help="Recorded right RGB view directory")
    parser.add_argument("--timeout-s", type=positive, default=15.0, help="Live capture deadline")
    parser.add_argument("--max-camera-skew-ms", type=positive, default=30.0, help="Live image pairing limit")
    parser.add_argument("--checkerboard", type=positive, nargs=3, metavar=("COLUMNS", "ROWS", "SQUARE_MM"))
    parser.add_argument("--checkerboard-wrist", choices=("both", "left", "right"), default="both",
                        help="Which wrists must see the checkerboard")
    parser.add_argument("--sam3-url", help="Fast-RUA SAM3 endpoint")
    parser.add_argument("--measure", help="Text prompt for the head RGB-D measure tool")
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args(argv)
    if args.live and (args.left_view or args.right_view):
        parser.error("recorded wrist views are used with --head-snapshot")
    if args.head_snapshot and not (args.left_view and args.right_view):
        parser.error("--head-snapshot requires --left-view and --right-view")
    if args.checkerboard_wrist != "both" and not args.checkerboard:
        parser.error("--checkerboard-wrist requires --checkerboard")
    if args.measure and not args.sam3_url:
        parser.error("--measure requires --sam3-url")
    if args.checkerboard and any(n < 3 or not n.is_integer() for n in args.checkerboard[:2]):
        parser.error("checkerboard columns and rows must each be an integer of at least 3")
    try:
        return _run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"TRON2 observe: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
