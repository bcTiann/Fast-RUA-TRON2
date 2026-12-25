#!/usr/bin/env bash
set -euo pipefail

gpu_request=${1:-auto}
startup_seconds=${CAPX_A800_STARTUP_SECONDS:-1200}
model_profile=${CAPX_A800_PROFILE:-qwen}
spec_method=${CAPX_A800_SPEC_METHOD:-none}
allow_shared=${CAPX_A800_ALLOW_SHARED_GPU:-0}
memory_budget=${CAPX_A800_GPU_MEMORY_UTILIZATION:-}
default_memory_budget=0.83
tensor_parallel_size=1
model_runner=0
attention_backend=FLASHINFER
compilation_config='{"cudagraph_mode":"PIECEWISE"}'
case "$model_profile" in
    qwen)
        model_dir=Qwen3.8-27B
        served_name=Qwen/Qwen3.8-27B
        image_limit=${3:-4}
        default_context=65536
        run_prefix=qwen27b-mm-mtp
        serving_label='Qwen3.8-27B FlashInfer + MTP5'
        if [[ $image_limit != 2 && $image_limit != 4 ]]; then
            printf 'The qwen profile supports image limits 2 or 4.\n' >&2
            exit 2
        fi
        model_args=(
            --limit-mm-per-prompt "{\"image\":{\"count\":$image_limit,\"width\":640,\"height\":480},\"video\":0}"
            --speculative-config '{"method":"mtp","num_speculative_tokens":5}'
        )
        ;;
    fast-rua)
        model_dir=Fast-RUA-27B-RL
        served_name=fast-rua-qwen27b
        image_limit=${3:-20}
        default_context=32768
        run_prefix=Fast-RUA-27B-RL
        serving_label='Fast-RUA-27B-RL FlashInfer'
        if [[ ! $image_limit =~ ^([1-9][0-9]?|100)$ ]]; then
            printf 'The fast-rua profile supports image limits from 1 to 100.\n' >&2
            exit 2
        fi
        model_args=(
            --limit-mm-per-prompt "{\"image\":$image_limit,\"video\":0}"
            --skip-mm-profiling --enable-auto-tool-choice --tool-call-parser qwen3_xml
            --override-generation-config '{"temperature":0.0,"max_new_tokens":8192}'
        )
        ;;
    *)
        printf 'CAPX_A800_PROFILE must be qwen or fast-rua.\n' >&2
        exit 2
        ;;
esac
if [[ $spec_method != none && $spec_method != dflash ]] ||
    [[ $spec_method == dflash && $model_profile != fast-rua ]]; then
    printf 'CAPX_A800_SPEC_METHOD must be none, or dflash with the fast-rua profile.\n' >&2
    exit 2
fi
if [[ $spec_method == dflash ]]; then
    if [[ ! $gpu_request =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))?$ ]] ||
        [[ $gpu_request == *,* && ${gpu_request%,*} == "${gpu_request#*,}" ]]; then
        printf 'DFlash2 requires one explicit GPU or two distinct GPU indices separated by a comma.\n' >&2
        exit 2
    fi
    if [[ $gpu_request == *,* ]]; then
        tensor_parallel_size=2
    fi
    default_context=65536
    default_memory_budget=0.85
    model_runner=1
    attention_backend=FLASH_ATTN
    compilation_config='{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,256,512,768,1024,1536,2048,3072,4096]}'
    run_prefix=Fast-RUA-27B-RL-dflash2
    serving_label='Fast-RUA-27B-RL DFlash2'
elif [[ $gpu_request != auto && ! $gpu_request =~ ^[0-9]+$ ]]; then
    printf 'A single GPU index or auto is required without DFlash2.\n' >&2
    exit 2
fi
max_model_len=${4:-${CAPX_A800_MAX_MODEL_LEN:-$default_context}}
if (( $# > 4 )) || [[ ! $startup_seconds =~ ^[1-9][0-9]*$ ]] ||
    [[ ! $max_model_len =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: bash start_a800.sh [auto|GPU|GPU,GPU] [A800_BASE] [MAX_IMAGES] [MAX_MODEL_LEN]\n' >&2
    exit 2
fi
if [[ $allow_shared != 0 && $allow_shared != 1 ]] ||
    [[ $allow_shared == 1 && ( $model_profile != fast-rua || $gpu_request == auto ) ]]; then
    printf 'CAPX_A800_ALLOW_SHARED_GPU=1 requires fast-rua and an explicit GPU.\n' >&2
    exit 2
fi
if [[ -n $memory_budget ]]; then
    if [[ $allow_shared != 1 && $spec_method != dflash ]] || [[ ! $memory_budget =~ ^0\.[0-9]*[1-9][0-9]*$ ]]; then
        printf 'CAPX_A800_GPU_MEMORY_UTILIZATION requires shared mode or DFlash2 and a fraction between 0 and 1.\n' >&2
        exit 2
    fi
fi
gpu_memory_utilization=${memory_budget:-$default_memory_budget}
base=$(cd -- "${2:-${CAPX_A800_BASE:-$HOME}}" && pwd -P)

export WORK_DIR=$base/pear_official_runtime
toolchain_env=$WORK_DIR/envs/server
model=$base/models/$model_dir
runtime=$base/capx-runtime
server_env=$runtime/qwen27b-vllm029
if [[ ! -x $server_env/bin/python || ! -x $server_env/bin/vllm ]]; then
    printf 'Install the TRON2 Qwen vLLM 0.29 environment at %s first.\n' "$server_env" >&2
    exit 1
fi
"$server_env/bin/python" -I -B -c '
from importlib.metadata import version

installed = version("vllm").split("+", 1)[0]
if installed != "0.29.0":
    raise SystemExit(f"TRON2 Qwen requires vLLM 0.29.0, found {installed}.")
'
if [[ ! -f $model/model.safetensors.index.json ]]; then
    printf 'Missing model index at %s/model.safetensors.index.json.\n' "$model" >&2
    exit 1
fi
if [[ $model_profile == fast-rua ]]; then
    "$server_env/bin/python" - "$model" <<'CHECK_MODEL'
import json
import sys
from pathlib import Path

model = Path(sys.argv[1])
index = json.loads((model / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
missing = sorted(name for name in shards if not (model / name).is_file() or (model / name).stat().st_size == 0)
if not shards or missing:
    raise SystemExit(f"Incomplete Fast-RUA model at {model}. Missing shards: {', '.join(missing)}")
CHECK_MODEL
fi
if [[ $spec_method == dflash ]]; then
    draft_model=${CAPX_A800_DRAFT_MODEL:-$base/models/Qwen3.8-27B-DFlash2}
    draft_config=$("$server_env/bin/python" - "$draft_model" <<'CHECK_DRAFT'
import json
import sys
from pathlib import Path

draft = Path(sys.argv[1]).resolve()
weights = draft / "model.safetensors"
try:
    config = json.loads((draft / "config.json").read_text())
    if "DFlash2DraftModel" not in config["architectures"]:
        raise ValueError("config must declare the DFlash2DraftModel architecture")
    if not weights.is_file() or weights.stat().st_size == 0:
        raise ValueError("model.safetensors is missing or empty")
except (KeyError, OSError, TypeError, ValueError) as error:
    raise SystemExit(f"Invalid local DFlash2 checkpoint at {draft}: {error}") from None

print(json.dumps({
    "method": "dflash",
    "model": str(draft),
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
    "attention_backend": "FLASH_ATTN",
}))
CHECK_DRAFT
    )
    model_args+=(
        --mamba-cache-mode align --block-size 128
        --safetensors-load-strategy prefetch
        --enable-prefix-caching --enable-chunked-prefill
        --speculative-config "$draft_config"
    )
fi
mkdir -p "$runtime"

gpu_available() {
    local memory total used utilization free compute
    memory=$(nvidia-smi -i "$1" --query-gpu=memory.total,memory.used,utilization.gpu,memory.free --format=csv,noheader,nounits) || return 1
    IFS=, read -r total used utilization free <<< "$memory"
    [[ $total -ge 78000 ]] || return 1
    if [[ -n $memory_budget ]]; then
        compute=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || return 1
        [[ -z $compute ]] || return 1
        if [[ $allow_shared != 1 && $used -ge 256 ]]; then
            return 1
        fi
        awk -v free="$free" -v total="$total" -v budget="$gpu_memory_utilization" 'BEGIN {exit !(free >= total * budget)}'
    elif [[ $allow_shared == 1 ]]; then
        [[ $used -le 1024 && $utilization -eq 0 ]]
    else
        compute=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || return 1
        [[ $used -lt 256 && -z $compute ]]
    fi
}

gpu_group_available() {
    if [[ $1 == *,* ]]; then
        gpu_available "${1%,*}" && gpu_available "${1#*,}"
    else
        gpu_available "$1"
    fi
}

gpu=$gpu_request
if [[ $gpu == auto ]]; then
    gpu=
    indexes=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
    while read -r candidate; do
        if gpu_available "$candidate"; then gpu=$candidate; break; fi
    done <<< "$indexes"
fi
if [[ -z $gpu ]] || ! gpu_group_available "$gpu"; then
    printf 'No requested GPU meets the availability check for %s.\n' "$model_dir" >&2
    exit 1
fi

port=${CAPX_A800_PORT:-}
if [[ -z $port ]]; then
    port=$("$server_env/bin/python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
fi
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    printf 'CAPX_A800_PORT must be in 1–65535.\n' >&2
    exit 2
fi

cache=${CAPX_A800_CACHE_DIR:-$runtime/qwen27b-vllm029-cache}
mkdir -p -- "$cache"
test -w "$cache"

run_dir=$(mktemp -d "$runtime/$run_prefix.XXXXXXXX")
export LOCAL_DIR=$cache
export TMPDIR=$run_dir/tmp
export VLLM_RPC_BASE_PATH=/tmp
export XDG_CACHE_HOME=$LOCAL_DIR/xdg TORCH_HOME=$LOCAL_DIR/torch
export HF_HOME=$WORK_DIR/cache/hf PYTHONPYCACHEPREFIX=$LOCAL_DIR/pycache
mkdir -p "$TMPDIR"
compat=$("$server_env/bin/python" -c 'import json,os; print(json.load(open(os.environ["WORK_DIR"]+"/runtime.json"))["cuda_compat_dir"])')
export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_ENABLE_CUDA_COMPATIBILITY=1 VLLM_CUDA_COMPATIBILITY_PATH=$compat
source "$WORK_DIR/src/pear/scripts/gpu_process_variables.sh" "$toolchain_env" >&2
export PATH="$server_env/bin:$PATH" VIRTUAL_ENV="$server_env" PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_PLUGINS=
export CC=/usr/bin/clang-12 CXX=/usr/bin/clang++-12
export VLLM_USE_V2_MODEL_RUNNER=$model_runner HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_GDN_DECODE_KERNEL=cuda
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False
unset PYTORCH_CUDA_ALLOC_CONF PEAR_DEPLOY_KERNELS PEAR_ROLLOUT_KERNELS CAPX_GDN_FUSED_MTP
export CAPX_QWEN27B_OWNER=$run_dir

listener=$(ss -H -ltn "sport = :$port")
if ! gpu_group_available "$gpu" || [[ -n $listener ]]; then
    printf 'A800 GPU %s or port %s became occupied during setup.\n' "$gpu" "$port" >&2
    exit 1
fi

pid=
cleanup_failed_start() {
    local status=$?
    if [[ $status -ne 0 && -n $pid ]] && grep -zFxq "CAPX_QWEN27B_OWNER=$run_dir" "/proc/$pid/environ" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        printf 'Stopped owned startup PID %s. See %s/server.log.\n' "$pid" "$run_dir" >&2
    fi
}
trap cleanup_failed_start EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT

setsid nohup "$server_env/bin/python" "$server_env/bin/vllm" serve "$model" \
    --host 127.0.0.1 --port "$port" --served-model-name "$served_name" \
    --dtype bfloat16 --tensor-parallel-size "$tensor_parallel_size" --generation-config vllm \
    --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}' \
    --attention-backend "$attention_backend" --compilation-config "$compilation_config" \
    "${model_args[@]}" \
    --gpu-memory-utilization "$gpu_memory_utilization" --max-model-len "$max_model_len" \
    --max-num-seqs 1 --max-num-batched-tokens 8192 \
    >"$run_dir/server.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$run_dir/server.pid"
printf 'Waiting for %s on A800 GPU %s with a %s-token context. Log %s/server.log\n' \
    "$serving_label" "$gpu" "$max_model_len" "$run_dir" >&2

deadline=$((SECONDS + startup_seconds))
while (( SECONDS < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null || [[ $(ps -o stat= -p "$pid") == Z* ]]; then break; fi
    if [[ $(ss -H -ltnp "sport = :$port") == *"pid=$pid,"* ]] &&
        curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 &&
        curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/v1/models" 2>/dev/null |
            "$server_env/bin/python" -c '
import json, sys
context = int(sys.argv[1])
served_name = sys.argv[2]
models = json.load(sys.stdin)["data"]
sys.exit(not any(m["id"] == served_name and m.get("max_model_len") == context for m in models))
' "$max_model_len" "$served_name" 2>/dev/null; then
        if [[ $model_profile == qwen ]] && ! grep -Fq 'decode_backend=flashinfer-native' "$run_dir/server.log"; then
            printf 'A800 vLLM did not select native FlashInfer decoding. See %s/server.log\n' "$run_dir" >&2
            exit 1
        fi
        printf 'RUN_DIR=%s PID=%s PORT=%s GPU=%s\n' "$run_dir" "$pid" "$port" "$gpu"
        exit 0
    fi
    sleep 2
done
printf 'A800 vLLM did not become healthy within %s seconds.\n' "$startup_seconds" >&2
tail -n 24 "$run_dir/server.log" >&2
exit 1
