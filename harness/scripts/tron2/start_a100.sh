#!/usr/bin/env bash
# Start a single- or dual-GPU Fast-RUA/DFlash2 service with the A100 serving environment.
set -euo pipefail

image_limit=${FAST_RUA_IMAGES_MAX:-20}
if [[ ! $image_limit =~ ^([1-9][0-9]?|100)$ ]]; then
    echo 'FAST_RUA_IMAGES_MAX must be between 1 and 100' >&2
    exit 2
fi
gpu_pair=${1:-}
port=${2:-47851}
startup_seconds=${CAPX_A100_STARTUP_SECONDS:-1200}
if (( $# > 2 )) || [[ ! $gpu_pair =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))?$ ]] ||
    [[ $gpu_pair == *,* && ${gpu_pair%,*} == "${gpu_pair#*,}" ]] ||
    [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )) ||
    [[ ! $startup_seconds =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: bash start_a100.sh GPU[,GPU] [PORT]\n' >&2
    exit 2
fi

serving_env=${CAPX_A100_SERVING_ENV:-$HOME/.local/share/fast-rua-a100/bin/serving-env.sh}
if [[ ! -r $serving_env ]]; then
    printf 'Missing A100 serving environment at %s.\n' "$serving_env" >&2
    exit 1
fi
source "$serving_env"
deploy_root=$(cd -- "$FAST_RUA_DEPLOY_ROOT" && pwd -P)
export CUDA_HOME=${CAPX_A100_CUDA_HOME:-$deploy_root/cuda-toolkit-12.9}
export FLASHINFER_NVCC="$CUDA_HOME/bin/nvcc"
if [[ ! -x $FLASHINFER_NVCC ]]; then
    printf 'Missing CUDA 12.9 nvcc for FlashInfer at %s.\n' "$FLASHINFER_NVCC" >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH VLLM_GDN_DECODE_KERNEL
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_PLUGINS=
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu_pair
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python=$FAST_RUA_RUNTIME/bin/python
vllm=$FAST_RUA_RUNTIME/bin/vllm
if [[ ! -x $python || ! -x $vllm ]]; then
    printf 'Missing A100 vLLM runtime at %s.\n' "$FAST_RUA_RUNTIME" >&2
    exit 1
fi
model_root=${CAPX_A100_MODEL_ROOT:-$deploy_root/models}
model=$model_root/Fast-RUA-27B-RL
draft=$model_root/Qwen3.8-27B-DFlash2
served_name=fast-rua-qwen27b
context=65536

spec=$("$python" -I -B - "$model" "$draft" <<'PY'
from importlib.metadata import version
import json
from pathlib import Path
import sys

installed = version("vllm")
if installed != "0.32.0+cu129":
    raise SystemExit(f"A100 launcher requires vLLM 0.32.0+cu129, found {installed}")
model, draft = (Path(item).resolve() for item in sys.argv[1:])
try:
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or any((model / name).stat().st_size == 0 for name in shards):
        raise ValueError("target checkpoint has missing or empty shards")
    config = json.loads((draft / "config.json").read_text())
    if "DFlash2DraftModel" not in config["architectures"]:
        raise ValueError("draft config lacks DFlash2DraftModel")
    if (draft / "model.safetensors").stat().st_size == 0:
        raise ValueError("draft checkpoint is empty")
except (KeyError, OSError, TypeError, ValueError) as error:
    raise SystemExit(f"Incomplete Fast-RUA or DFlash2 checkpoint: {error}") from None

print(json.dumps({
    "method": "dflash",
    "model": str(draft),
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
    "attention_backend": "FLASH_ATTN",
}))
PY
)

# Shared mode is opt-in. Leave at least 12 GiB per GPU above the vLLM budget.
memory_percent=85
if [[ ${CAPX_A100_SHARED:-0} == 1 ]]; then
    memory_percent=56
fi
IFS=, read -ra gpus <<< "$gpu_pair"
cache_args=()
if (( ${#gpus[@]} == 1 )); then
    memory_percent=90
    cache_args=(--kv-cache-memory-bytes 10737418240)
fi
for gpu in "${gpus[@]}"; do
    memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.total,memory.used --format=csv,noheader,nounits)
    IFS=, read -r total used <<< "$memory"
    compute=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ ${CAPX_A100_SHARED:-0} == 1 ]]; then
        if (( total < 78000 || total - used < total * memory_percent / 100 + 12288 )); then
            printf 'Insufficient shared VRAM on GPU %s.\n' "$gpu" >&2
            exit 1
        fi
    elif (( total < 78000 || used >= 256 )) || [[ -n $compute ]]; then
        printf 'A100 GPU %s is occupied or has less than 80 GB of memory.\n' "$gpu" >&2
        exit 1
    fi
done
if [[ -n $(ss -H -ltn "sport = :$port") ]]; then
    printf 'Port %s is already occupied.\n' "$port" >&2
    exit 1
fi

mkdir -p "$deploy_root/runs"
run_dir=$(mktemp -d "$deploy_root/runs/Fast-RUA-27B-RL-dflash2.XXXXXXXX")
export CAPX_QWEN27B_OWNER=$run_dir
pid=
cleanup_failed_start() {
    local status=$? owned_pid gpu
    if (( status == 0 )) || [[ -z $pid ]]; then
        return
    fi
    if grep -zFxq "CAPX_QWEN27B_OWNER=$run_dir" "/proc/$pid/environ" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
    fi
    for gpu in "${gpus[@]}"; do
        while read -r owned_pid; do
            if [[ $owned_pid =~ ^[1-9][0-9]*$ ]] &&
                grep -zFxq "CAPX_QWEN27B_OWNER=$run_dir" "/proc/$owned_pid/environ" 2>/dev/null; then
                kill -TERM "$owned_pid" 2>/dev/null || true
            fi
        done < <(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    done
}
trap cleanup_failed_start EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT

setsid nohup "$python" "$vllm" serve "$model" \
    --host 127.0.0.1 --port "$port" --served-model-name "$served_name" \
    --dtype bfloat16 --tensor-parallel-size "${#gpus[@]}" --generation-config vllm \
    --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}' \
    --attention-backend FLASH_ATTN \
    --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,256,512,768,1024,1536,2048,3072,4096]}' \
    --limit-mm-per-prompt "{\"image\":$image_limit,\"video\":0}" --skip-mm-profiling \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --override-generation-config '{"temperature":0.0,"max_new_tokens":8192}' \
    --mamba-cache-mode align --block-size 128 --safetensors-load-strategy prefetch \
    --enable-prefix-caching --enable-chunked-prefill --speculative-config "$spec" \
    --gpu-memory-utilization "0.$memory_percent" --max-model-len "$context" \
    "${cache_args[@]}" --max-num-seqs 1 --max-num-batched-tokens 8192 \
    >"$run_dir/server.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$run_dir/server.pid"
printf 'Starting GPU=%s PID=%s PORT=%s. Log %s/server.log\n' "$gpu_pair" "$pid" "$port" "$run_dir" >&2

deadline=$((SECONDS + startup_seconds))
while (( SECONDS < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null || [[ $(ps -o stat= -p "$pid") == Z* ]]; then
        break
    fi
    if [[ $(ss -H -ltnp "sport = :$port") == *"pid=$pid,"* ]] &&
        curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 &&
        curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/v1/models" 2>/dev/null |
            "$python" -I -B -c '
import json, sys
models = json.load(sys.stdin)["data"]
raise SystemExit(not any(
    model["id"] == sys.argv[1] and model.get("max_model_len") == int(sys.argv[2])
    for model in models
))
' "$served_name" "$context" 2>/dev/null; then
        printf 'RUN_DIR=%s PID=%s PORT=%s GPU=%s\n' "$run_dir" "$pid" "$port" "$gpu_pair"
        exit 0
    fi
    sleep 2
done
printf 'A100 vLLM did not become healthy. See %s/server.log.\n' "$run_dir" >&2
tail -n 24 "$run_dir/server.log" >&2
exit 1
