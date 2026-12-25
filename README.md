# Fast-RUA for TRON2

Community integration of [Fast-RUA](https://github.com/roboterax/Fast-RUA/tree/172d879) with the LimX TRON2 dual-arm robot. The TRON2 adapter adds RGB-D observation, a physical robot bridge, motion previews, and episode replay. The upstream project documentation follows below.

**[TRON2 setup and read-only checks · 双臂真机部署与只读验收](docs/tron2.md)**

Use the `tron2` branch. Bring your own calibration, robot access, model weights and, for LimX previews, a compatible planner. No device credentials, firmware, or experiment recordings are distributed. The robot bridge can command physical motion when you omit `--check`.

---

<div align="center">

# <img src="assets/logo.svg" width="32" height="42" align="absmiddle" alt="" /> Fast-RUA: Post-Training a Real-Time Robot-Use Agent

Upstream paper **["Fast-RUA: Post-Training a Real-Time Robot-Use Agent"](https://arxiv.org/abs/2612.06021)**.

[![arXiv: 2612.06021](assets/badges/arxiv.svg)](https://arxiv.org/abs/2612.06021)
[![Project Page](assets/badges/project-page.svg)](https://roboterax.github.io/Fast-RUA/)
[![Hugging Face](assets/badges/huggingface.svg)](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935)
[![ModelScope](assets/badges/modelscope.svg)](https://www.modelscope.cn/collections/haodong123/Fast-RUA)

</div>

## News

- **[2026-12-07]** We released the simulation Action SFT dataset **Fast-RUA-SFT-Action** (33,932 train + 255 val concise decision turns across LIBERO/LIBERO-PRO, RoboCasa, RoboTwin 2.0, and RoboDojo) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action), along with the unified episode-to-SFT exporter (`sft/scripts/export_episodes_to_sft.py`).
- **[2026-12-07]** We released **Fast-RUA-Qwen4-35B-A3B-SFT** on [Hugging Face](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) and [ModelScope](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT), with a higher RoboLab success rate and less than half the median inference latency of **Fast-RUA-27B-SFT**.
- **[2026-12-05]** We open-sourced the full Fast-RUA training/inference codebase and released all 5 model checkpoints (**27B-RL**, **27B-Real**, **27B-SFT**, **9B-SFT**, **4B-SFT**) on [Hugging Face](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935) and [ModelScope](https://www.modelscope.cn/collections/haodong123/Fast-RUA).
- **[2026-12-04]** Our [paper](https://arxiv.org/abs/2612.06021) and [project page](https://roboterax.github.io/Fast-RUA/) are now available.

## Overview

We introduce **Fast-RUA**, a locally deployable robot-use agent built on an open-source Qwen model (**Qwen3.8-27B**).
Fast-RUA combines dedicated **3D perception tools**, **supervised fine-tuning on concise expert traces**, and **reinforcement learning in simulation** to make robot-use decisions in real time.

- **Real-time decisions.** The agent produces tool calls in less than one second.
- **Efficient post-training.** The LIBERO training curve reaches **88.76%** success after **30 RL updates in about 10 hours**.
- **Zero-shot transfer.** On held-out RoboLab tasks, LIBERO RL improves success from **42.1% after SFT to 50.8%**. Fast-RUA also transfers zero-shot to long-horizon, real-world tasks.

<p align="center">
  <a href="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp"><img src="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp" alt="Fast-RUA overview: simulation post-training, efficient robot-use decisions, and transfer to a physical robot." width="100%"></a>
</p>

See the [project page](https://roboterax.github.io/Fast-RUA/) for the method, experiments, and robot demonstrations.

## Features

- **Full SFT + Online RL Infrastructure for Different VLM Backbones**: End-to-end SFT and online RL post-training infrastructure supporting multiple VLM backbones and model scales (**Qwen3.8-27B**, **Qwen3.5-9B**, **Qwen3.5-4B**), designed to extend cleanly to additional VLM foundation models.
- **Unified 3D Perception & Control Harness (`harness/`)**: Shared Python 3D perception and control interface supporting multiple simulation environments and physical robot deployment.
- **Real-Time Local Serving (`serving/`)**: Production-ready local vLLM (`serve_vllm.sh`) and optional `<1 s` DFlash2 speculative decoding (`serve_dflash.py`) with a local capture gateway (`local_gateway.py`).

## Repository Structure

```text
Fast-RUA/
├── harness/        # 3D perception & control Python harness (`src/rua_harness`, SAM3, prompts, sim & FR3 backends)
├── sft/            # Concise robot-use SFT + 50:50 VQA co-training, data preparation, DeepSpeed configs
├── rl/             # Online GRPO RL & LIBERO/RoboLab evaluation launchers
├── serving/        # Local standard vLLM (default) & optional <1s DFlash2 speculative serving, gateway
├── src/            # Core distributed RL, rollout & environment engine (`fast_rua`)
├── 3rdparty/       # Third-party RL patches (verl, LMCache)
├── scripts/        # Environment installation, checkpoint export & Ray cluster utilities
├── examples/       # Base model training & benchmark evaluation examples
└── docs/           # Installation and quickstart guides
```

## Model Checkpoints

All Fast-RUA checkpoints are released in standard Hugging Face `safetensors` format (with `config.json` and tokenizer/processor files) on both **Hugging Face** ([Fast-RUA Collection](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935)) and **ModelScope** ([Fast-RUA Collection](https://www.modelscope.cn/collections/haodong123/Fast-RUA)):

| Model | Backbone | Training Stage | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-RUA-27B-RL** *(Recommended — Sim)* | Qwen3.8-27B | SFT + Online GRPO RL (LIBERO, 44 updates) | [Haodong082399/Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) | [haodong123/Fast-RUA-27B-RL](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-RL) |
| **Fast-RUA-27B-Real** *(Recommended — Real FR3)* | Qwen3.8-27B | SFT + Custom Simulation Environments (for real FR3) | [Haodong082399/Fast-RUA-27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) | [haodong123/Fast-RUA-27B-Real](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-Real) |
| **Fast-RUA-27B-SFT** | Qwen3.8-27B | Concise SFT + 50:50 VQA Co-Training | [Haodong082399/Fast-RUA-27B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT) | [haodong123/Fast-RUA-27B-SFT](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-SFT) |
| **Fast-RUA-Qwen4-35B-A3B-SFT** | Qwen4-35B-A3B | Concise SFT + 50:50 VQA Co-Training | [zhide730/Fast-RUA-Qwen4-35B-A3B-SFT](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) | [zhide730/Fast-RUA-Qwen4-35B-A3B-SFT](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) |
| **Fast-RUA-9B-SFT** | Qwen3.5-9B | Concise SFT + 50:50 VQA Co-Training | [Haodong082399/Fast-RUA-9B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT) | [haodong123/Fast-RUA-9B-SFT](https://www.modelscope.cn/models/haodong123/Fast-RUA-9B-SFT) |
| **Fast-RUA-4B-SFT** | Qwen3.5-4B | Concise SFT + 50:50 VQA Co-Training | [Haodong082399/Fast-RUA-4B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) | [haodong123/Fast-RUA-4B-SFT](https://www.modelscope.cn/models/haodong123/Fast-RUA-4B-SFT) |

> **Note on Real-Robot Checkpoint (`Fast-RUA-27B-Real`)**: Compared with the simulation benchmark checkpoints (`Fast-RUA-27B-SFT` / `Fast-RUA-27B-RL`), the real-robot checkpoint extends the SFT stage with **11 custom-built simulation task families** aligned with physical Franka Research 3 camera viewpoints, kinematics, and long-horizon real-world tasks — see [`docs/real_robot.md`](docs/real_robot.md) for the full task list and FR3 deployment guide.

- **3D Perception Backbone**: [SAM3 (`facebook/sam3`)](https://huggingface.co/facebook/sam3) (required for `robot.find` / `robot.measure` in `harness/`).

```bash
# Download from Hugging Face
huggingface-cli download Haodong082399/Fast-RUA-27B-RL --local-dir ./checkpoints/Fast-RUA-27B-RL

# Or download from ModelScope
modelscope download --model haodong123/Fast-RUA-27B-RL --local_dir ./checkpoints/Fast-RUA-27B-RL
```

## Quick Start

### 1. SFT Training (`sft/`)

Download our released simulation Action SFT dataset (**Fast-RUA-SFT-Action**: [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) | [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action)) or prepare your own (`train.jsonl`, `val.jsonl`, `train.index.jsonl`) with an optional filtered VQA teacher snapshot (`answers.jsonl`, `answers.index`, `source.json`), then launch DeepSpeed ZeRO-2 training:

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
export DATA_DIR=/path/to/action-sft-dataset
export TEACHER_DATA=/path/to/vqa-teacher-answer8k   # optional: enables 50:50 VQA co-training
export OUTPUT_DIR=./runs/fast-rua-qwen27b-sft

# Dry-run dataset & supervision boundary check (no GPU required)
bash sft/scripts/run_sft_qwen27b.sh --check-data

# Launch multi-GPU DeepSpeed ZeRO-2 SFT (Qwen3.8-27B)
bash sft/scripts/run_sft_qwen27b.sh

# Optional: Qwen3.5-4B (2x8 GPUs) or Qwen3.5-9B (4x8 GPUs)
bash sft/scripts/run_sft_qwen35.sh 4B   # or: 9B
```

See [`sft/README.md`](sft/README.md) for dataset formatting, VQA teacher preparation, and 4B/9B/27B training details.

### 2. Online RL Training (`rl/`)

Start the [SAM3](https://github.com/facebookresearch/sam3) 3D perception service ([checkpoint](https://huggingface.co/facebook/sam3)) and launch online GRPO RL across all four [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) suites:

```bash
pip install -r harness/requirements.txt
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

export MODEL=/path/to/fast-rua-sft-checkpoint
export WORK_DIR=/path/to/fast-rua-work
export RUA_HARNESS_BENCH=libero   # or libero_robotiq

bash rl/scripts/run_rl_libero.sh
```

See [`rl/README.md`](rl/README.md) for multi-node rollout setup (`rl/scripts/start_rollout_node.sh`).

### 3. LIBERO Evaluation

Evaluate a trained checkpoint across the four LIBERO suites using distributed evaluation (`rl/scripts/eval_libero.sh`) or single-episode harness evaluation:

```bash
# Distributed evaluation across LIBERO suites
MODEL=/path/to/fast-rua-checkpoint \
WORK_DIR=/path/to/fast-rua-work \
RUA_HARNESS_BENCH=libero \
EPISODES=src/fast_rua/envs/rua_harness/configs/libero_all_val.json \
  bash rl/scripts/eval_libero.sh

# Or run a single episode against a local vLLM + gateway endpoint (see RoboLab section below)
OPENAI_API_KEY=dummy PYTHONPATH=harness/src python3 -m rua_harness.benches.run \
  --bench libero --task libero_spatial_t0 --seed 0 --profile libero \
  --python /path/to/libero-env/bin/python \
  --set api_base=http://127.0.0.1:48710/v1 --set model=fast-rua-qwen27b \
  --set responses=false --set stream=false --set sam3_url=http://127.0.0.1:18300
```

### 4. RoboLab Evaluation (2 Seeds)

Zero-shot transfer evaluation on held-out **[RoboLab](https://github.com/NVlabs/RoboLab)-120** across **2 seeds (`seed=0` and `seed=1`, 120 tasks × 2 seeds = 240 episodes)**:

```bash
# 1) Start SAM3 perception service + local vLLM server (set DRAFT_MODEL=... for optional <1s DFlash2)
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

MODEL_PATH=/path/to/fast-rua-checkpoint \
SERVED_NAME=fast-rua-qwen27b \
CUDA_VISIBLE_DEVICES=0,1 PORT=18080 \
  bash serving/serve_vllm.sh

python3 serving/local_gateway.py \
  --port 48710 --model fast-rua-qwen27b \
  --upstream http://127.0.0.1:18080/v1/chat/completions

# 2) Run RoboLab evaluation across 2 seeds (seed=0 and seed=1)
for SEED in 0 1; do
  OPENAI_API_KEY=dummy PYTHONPATH=harness/src python3 -m rua_harness.benches.run \
    --bench robolab --task BananaInBowlTask \
    --seed "$SEED" --height-seed "$SEED" \
    --python /path/to/robolab-env/bin/python \
    --set api_base=http://127.0.0.1:48710/v1 --set model=fast-rua-qwen27b \
    --set responses=false --set stream=false --set sam3_url=http://127.0.0.1:18300
done
```

For full 240-episode sweeps across all 120 tasks (listed in [`robolab_val.json`](src/fast_rua/envs/rua_harness/configs/robolab_val.json)) with seeds `0` and `1`, queue `robolab <TaskName> 0` and `robolab <TaskName> 1` into `harness/scripts/bench_batch.sh`.

### 5. Real-Robot Testing (Franka FR3)

Deploy locally on a physical **Franka Research 3 + Robotiq 2F-85** arm using `harness/src/rua_harness/real/franka/` (copy [`harness/config/fr3.example.json`](harness/config/fr3.example.json) and [`harness/config/franka.settings.example.json`](harness/config/franka.settings.example.json) for your calibrated rig; optional task skills for the 7 paper real-world tasks live in `harness/skills/franka/`):

```bash
# 1) Start SAM3 + local model server (standard vLLM by default, or optional <1s DFlash2) + gateway
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

python3 serving/serve_dflash.py \
  --model /path/to/fast-rua-checkpoint \
  --draft-model /path/to/Qwen3.8-27B-DFlash2 \
  --served-model-name fast-rua-qwen27b \
  --gpu 0 --port 18080

python3 serving/local_gateway.py \
  --port 48710 --model fast-rua-qwen27b \
  --upstream http://127.0.0.1:18080/v1/chat/completions

# 2) Read-only camera & safety check (no robot motion)
PYTHONPATH=harness/src python3 -m rua_harness.real.franka \
  --robolab --robot-config harness/config/fr3.local.json --check

# 3) Live real-robot execution (press 'q' or Ctrl+C to stop safely)
OPENAI_API_KEY=dummy PYTHONPATH=harness/src python3 -m rua_harness.real.franka \
  --robolab --allow-motion --manual-stop \
  --robot-config harness/config/fr3.local.json \
  --config harness/config/franka.settings.example.json \
  --task-skill write_whiteboard_math \
  --task "Solve the equation on the whiteboard and write the answer."
```

See [`docs/real_robot.md`](docs/real_robot.md) for the full list of custom SFT simulation tasks in `Fast-RUA-27B-Real`, calibration, and the 7 real-world task skills, and [`serving/README.md`](serving/README.md) for standard [vLLM](https://github.com/vllm-project/vllm) vs. optional DFlash2 serving options.

## TODO

- [x] Release full SFT, online RL, local serving, and real-robot FR3 harness code
- [x] Release Fast-RUA model checkpoints (`27B-RL`, `27B-Real`, `27B-SFT`, `9B-SFT`, `4B-SFT`) on Hugging Face and ModelScope
- [ ] Explore and support additional open-source VLM foundation backbones with our SFT + RL infrastructure

## Acknowledgements & License

This repository is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

We gratefully acknowledge the open-source projects that made Fast-RUA possible:
- Our distributed RL training and rollout codebase builds upon **[PEAR](https://github.com/mit-han-lab/pear)** (MIT-Han-Lab).
- Our 3D perception and control harness architecture builds upon **[HexaShell](https://github.com/HexaFuture/HexaShell)**.
- We also thank the teams behind **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**, **[vLLM](https://github.com/vllm-project/vllm)**, **[SAM3](https://github.com/facebookresearch/sam3)**, **[verl](https://github.com/volcengine/verl)**, **[LMCache](https://github.com/LMCache/LMCache)**, **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)**, **[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)**, **[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)**, **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)**, **[RoboCasa](https://github.com/robocasa/robocasa)**, and **[RoboLab](https://github.com/NVlabs/RoboLab)**.

## Citation

If you find Fast-RUA useful in your research, please cite our [paper](https://arxiv.org/abs/2612.06021)
([BibTeX](CITATION.bib)):

```bibtex
@misc{guo2026fastrua,
  title = {Fast-RUA: Post-Training a Real-Time Robot-Use Agent},
  author = {Yanjiang Guo and Haodong Yan and Zhide Zhong and Tun Ban and
            Xiang Ji and Chenxin Liu and Yichen Liu and Qingzhou Lu and
            Yibo Ma and Chengming Shi and Qingyuan Yang and Puzhen Yuan and
            Shunkai Zhou and Xiang Zhu and Haoang Li and Jianyu Chen},
  year = {2026},
  eprint = {2612.06021},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.06021}
}
```
