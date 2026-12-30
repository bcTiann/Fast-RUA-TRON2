#!/usr/bin/env bash
# Local setup only. No robot, camera, inference worker or planner is contacted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
case "$#" in
    0) ;;
    1) case "$1" in
           --check) export UV_OFFLINE=1 ;;
           -h|--help) echo 'Usage: setup.sh [--check]  Install dependencies and meshes, or verify offline.'; exit 0 ;;
           *) echo 'Usage: setup.sh [--check]' >&2; exit 2 ;;
       esac ;;
    *) echo 'Usage: setup.sh [--check]' >&2; exit 2 ;;
esac
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
export PYTHONPATH="$PWD/harness/src"
uv_run=(uv run --no-project --python 3.12 --with-requirements harness/config/tron2.requirements.txt)
"${uv_run[@]}" python harness/scripts/tron2/fetch_mujoco_assets.py "$@"
./harness/scripts/tron2/run.sh run --help >/dev/null
"${uv_run[@]}" python - <<'PY'
from rua_harness.real.tron2 import MOBILE_PROMPT, PROMPT_FOLDERS
from rua_harness.real.tron2.mobile_bridge import MobileBase
from rua_harness.real.tron2.mobile_drive import RoboCasaDrive
from rua_harness.real.tron2.mobile_proxy import Robot
from rua_harness.runtime.card import PROMPTS, system_prompt

from pathlib import Path
import numpy as np
from rua_harness.real.tron2.calibration import Tron2Calibration
from rua_harness.real.tron2.tabletop import TableTracker

root = Path("harness/config/tron2-reference")
for stamp, tag in [("20261209", ""), ("20261230_560", "_560")]:
    calibration = Tron2Calibration(root / f"sp_vision/data/final_calibration_{stamp}/calibration_bundle.json", root)
    table = TableTracker(calibration, root / f"tables/tron2_table{tag}.json", height_only=bool(tag))
    if table.table is None:
        raise SystemExit(f"Reference table mismatch for {stamp}")
    for camera, spec in calibration.cameras.items():
        pose = calibration.pose_cv(camera, {joint: 0.0 for joint, _ in spec.ros_to_urdf})
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], (0, 0, 0, 1)):
            raise SystemExit(f"Invalid reference camera transform for {stamp}/{camera}")
    print(f"Reference {stamp}: table and three camera transforms OK")

name = PROMPT_FOLDERS[MOBILE_PROMPT]
chapters = sorted((PROMPTS / name).glob("*.md"))
if len(chapters) != 6 or any(not chapter.read_text(encoding="utf-8").strip() for chapter in chapters):
    raise SystemExit("Expected six non-empty tron2-mobile prompt chapters")
if not (callable(Robot.drive) and callable(MobileBase.load) and "robot.drive(" in system_prompt(name)):
    raise SystemExit("Missing TRON2 mobile prompt or control API")
plan = RoboCasaDrive(None).drive(turn=45, dry_run=True)
if len(plan.segments) != 3:
    raise SystemExit("Unexpected 45 degree turn plan")
print("TRON2 mobile offline check passed. Six chapters, three turn segments, no motion sent.")
PY
