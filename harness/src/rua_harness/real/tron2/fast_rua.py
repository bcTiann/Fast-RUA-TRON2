"""Run one official Fast-RUA observation episode on real TRON2."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-root", type=Path, default=Path.home() / "tron2_camera_calibration")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/fast_rua/tron2_real"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--capture-only", action="store_true", help="Save a live camera snapshot for the Linux worker")
    source.add_argument("--snapshot", type=Path, help="Run on an existing synchronized camera snapshot")
    parser.add_argument("--sam3-url", default=os.environ.get("RUA_HARNESS_SAM3_URL", ""))
    parser.add_argument("--api-base", help="Official model gateway URL. Omit to run the built-in scripted smoke.")
    parser.add_argument("--model", default="fast-rua-qwen27b")
    parser.add_argument("--instruction", help="Observation request for the model")
    args = parser.parse_args()
    if args.instruction and not args.api_base:
        parser.error("--instruction requires --api-base")

    profile_dir = args.calibration_root / "sp_vision"
    calibration_path = args.calibration or profile_dir / "data/final_calibration_20261209/calibration_bundle.json"
    profile_path = args.profile or profile_dir / "configs/robot_profile.json"
    os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

    if args.capture_only:
        from .calibration import Tron2Calibration
        from .live import capture_live
        from .snapshot import save_snapshot

        calibration = Tron2Calibration(calibration_path, args.calibration_root)
        frames = capture_live(calibration, profile_path, timeout_s=15.0, max_camera_skew_ms=30.0)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        snapshot = args.out / f"snapshot-{stamp}"
        save_snapshot(snapshot, calibration, frames)
        print(json.dumps({"snapshot": str(snapshot.resolve())}))
        return 0

    if sys.platform != "linux":
        parser.error("The official worker needs Linux. Use --capture-only here and --snapshot on the Linux host.")

    from rua_harness.runtime.episode import Episode, Settings

    from .session import Tron2RealReadOnlySession

    class RealObservationEpisode(Episode):
        def _setup(self) -> None:
            super()._setup()
            if not self.s.script:
                sandbox = self.kernel.sandbox_note
                if "files limited" not in sandbox or "no network" not in sandbox:
                    raise RuntimeError(f"Model cells need the official filesystem and network sandbox: {sandbox}")

    if args.snapshot:
        from .snapshot import load_snapshot

        def capture_snapshot(calibration, *_):
            return load_snapshot(calibration, args.snapshot)
    else:
        capture_snapshot = None

    session = Tron2RealReadOnlySession(
        {"task_name": "observe", "eval_seed": 0, "instruction": args.instruction},
        calibration_root=args.calibration_root,
        calibration_path=calibration_path,
        profile_path=profile_path,
        capture=capture_snapshot,
    )
    if args.snapshot:
        session.capture_source = "snapshot"
    settings = Settings(ladder=False, sam3_url=args.sam3_url, max_turns=8, budget_s=180, stream=False)
    if args.api_base:
        if urlsplit(args.api_base).hostname in {"127.0.0.1", "::1", "localhost"}:
            os.environ.setdefault("OPENAI_API_KEY", "dummy")
        settings.api_base = args.api_base
        settings.model = args.model
    else:
        settings.script = str(Path(__file__).with_name("smoke").joinpath("observe.py"))

    episode = RealObservationEpisode(session, settings, args.out)
    episode.run()
    record = episode.rec.dir / "result.json"
    result = json.loads(record.read_text())
    fields = ("capture_source", "execution_mode", "observation_success", "robot_calls", "end", "errors")
    summary = {"record": str(record), **{key: result.get(key) for key in fields}}
    completed = result["observation_success"] and result["end"] == "finish" and not result["errors"]
    if settings.script:
        cells_file = record.with_name("cells.jsonl")
        cells = [json.loads(line) for line in cells_file.read_text().splitlines()] if cells_file.exists() else []
        required_calls = {"state", "look", "measure"} if settings.sam3_url else {"state", "look"}
        bad_cells = [cell["cell"] for cell in cells if cell["error"] or cell["stopped"]]
        missing_calls = sorted(required_calls - result["robot_calls"].keys())
        completed = completed and bool(cells) and not bad_cells and not missing_calls
        summary.update(smoke_passed=completed, bad_cells=bad_cells, missing_calls=missing_calls)
    print(json.dumps(summary))
    return 0 if completed else 2


if __name__ == "__main__":
    raise SystemExit(main())
