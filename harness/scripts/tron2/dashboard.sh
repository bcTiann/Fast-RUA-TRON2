#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec uv run --no-project --python 3.12 --with 'streamlit>=1.40,<2' \
    python harness/scripts/tron2/viewer_sync.py --dashboard "$@"
