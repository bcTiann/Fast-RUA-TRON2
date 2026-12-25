#!/usr/bin/env bash
# The workstation only needs the TRON2 dependencies, not the training environment.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/harness/src${PYTHONPATH:+:$PYTHONPATH}"
exec uv run --offline --no-project --python 3.12 \
    --with-requirements harness/config/tron2.requirements.txt \
    python -m rua_harness.real.tron2 "$@"
