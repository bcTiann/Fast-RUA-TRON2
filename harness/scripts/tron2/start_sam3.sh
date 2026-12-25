#!/usr/bin/env bash
# Run a loopback SAM3 instance next to a running vLLM engine. Does not start or stop vLLM.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Select the vLLM GPU by UUID}"
: "${SAM3_CHECKPOINT_PATH:?Set the path of the SAM3 checkpoint}"
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "${SAM3_PYTHON:-python}" -B -u -c '
import runpy, sys, torch
if torch.cuda.device_count() != 1:
    raise SystemExit("Expose exactly one GPU to SAM3")
torch.cuda.set_per_process_memory_fraction(0.055, 0)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' harness/services/sam3_server.py --port 18300 --checkpoint "$SAM3_CHECKPOINT_PATH" \
  --cache-images 128 --text-cache 256 --slack-mb 768
