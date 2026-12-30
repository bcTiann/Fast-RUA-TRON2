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
