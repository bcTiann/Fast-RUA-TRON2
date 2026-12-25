# Fast-RUA for TRON2

**Unofficial community integration · TRON2 双臂真机社区适配版** · [@bcTiann](https://github.com/bcTiann)

<details>
<summary><strong>简体中文 · 架构、代码改动与快速开始</strong></summary>

**本仓库是 [@bcTiann](https://github.com/bcTiann) 独立维护的非官方社区适配版。** 它将 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 接入逐际动力 TRON2 双臂机器人。模型发布与训练资料请参阅上游项目。

[部署与只读验收](docs/tron2.md) · [机器人接口](harness/prompts/tron2/03_api.md) · [任务提示词](harness/prompts/tron2/)

## 相比上游，改动在哪里？

本分支基于 [Fast-RUA `172d879`](https://github.com/roboterax/Fast-RUA/tree/172d879753d07ed73526185e2f9de4a3bc79bb11)，在已有的 Franka 和 URAI 适配器旁新增了 [`real/tron2/`](harness/src/rua_harness/real/tron2/)。每轮如何请求模型、运行模型生成的代码、把结果交回模型，仍沿用[上游任务循环](harness/src/rua_harness/runtime/episode.py)。训练代码和原有机器人适配器保持不变。

```text
harness/
├── config/tron2.requirements.txt       # Mac 端依赖
├── prompts/tron2/                     # 六章提示词与机器人接口说明
├── scripts/tron2/
│   ├── run.sh                         # 从 Mac 启动任务
│   ├── start_a100.sh                  # 启动 vLLM 推理服务
│   ├── start_sam3.sh                  # 启动 SAM3 分割服务
│   ├── fetch_mujoco_assets.py          # 下载和校验机器人网格
│   └── fast_rua_dashboard.py           # 回看模型回复、动作和录像
├── src/rua_harness/
│   ├── assets/tron2/                  # 机器人模型与网格清单
│   ├── kernel/host.py                 # 改动 · 可选的 Bubblewrap 隔离
│   ├── runtime/episode.py             # 沿用 · 上游任务循环
│   └── real/
│       ├── __init__.py                # 改动 · 仅补充模块说明
│       ├── franka/                    # 沿用
│       ├── urai/                      # 沿用
│       └── tron2/                     # 新增 · TRON2 真机适配
│           ├── closed_loop.py         # 连接 Mac 桥接服务与 Linux 任务进程
│           ├── chapter_proxy.py       # 暴露给模型的机器人接口
│           ├── real_session.py        # 分发视觉、状态和运动调用
│           ├── live.py                # 头部和双腕 RGB-D 采集
│           ├── calibration.py         # 相机标定和坐标变换
│           ├── observer.py            # 用分割和深度估算三维位置
│           ├── ik.py                  # 关节逆解
│           ├── limx_motion.py         # LimX 运动请求
│           ├── bridge.py              # Mac 端与真机通信
│           └── recording.py           # 任务录像
└── tests/test_tron2_*.py              # TRON2 回归测试
```

上游已有的 Python 文件只改了两个。[kernel/host.py](harness/src/rua_harness/kernel/host.py) 为缺少 Landlock 的 Linux 主机增加可选的 Bubblewrap 隔离方式，只作用于 TRON2 模型代码，继续使用 seccomp。[real/__init__.py](harness/src/rua_harness/real/__init__.py) 只补充了一行模块说明。

## 模型说“测量橘子”时，系统做了什么？

1. 模型在 Linux 隔离环境里调用 `robot.measure("orange")`。
2. Linux 任务进程向 Mac 请求相机画面。SAM3 在图像里圈出橘子，视觉模块再结合深度和相机标定，估算橘子的三维位置。
3. 测量结果交回模型，供下一轮决策。要移动机械臂，模型还需要单独调用 `robot.goto(...)` 等接口，由 Mac 与真机通信。

实测部署中，Fast-RUA 27B 和 SAM3 共用**一张 80 GB A100**。Mac 通过 SSH 直连 Linux 服务器。使用 LimX 轨迹预览时，可在 Mac 上运行另行准备的规划程序。

## 快速开始

安装 [uv](https://docs.astral.sh/uv/) 后，先在本地检查命令行入口。以下命令不会连接机器人。

```bash
git clone https://github.com/bcTiann/Fast-RUA-TRON2.git
cd Fast-RUA-TRON2
uv run --no-project --python 3.12 --with-requirements harness/config/tron2.requirements.txt python -V
./harness/scripts/tron2/run.sh run --help
```

按照[部署指南](docs/tron2.md)配置 Linux 任务环境、模型权重、真机连接和相机标定。使用六章提示词需指定 `--prompt tron2`，省略时沿用早期的 `v1`。运动后端默认为 `move-j`，使用 LimX 预览时指定 `--prompt tron2 --motion-backend limx`。

**首次连接真机请使用 `run --check`**，该模式只观察并禁用运动。去掉 `--check` 后，程序可以向真机发送机械臂和夹爪指令。

## 来源与许可

引用 Fast-RUA 研究成果时，请参阅[原论文](https://arxiv.org/abs/2612.06021)及[上游引用格式](https://github.com/roboterax/Fast-RUA#citation)。

- Fast-RUA · [Apache 2.0](LICENSE) 和 [声明](NOTICE)
- 源自 CaP-X 的 TRON2 适配器 · [MIT](harness/src/rua_harness/real/tron2/LICENSE)
- 逐际动力机器人模型 · [许可](harness/src/rua_harness/assets/tron2/DACH_TRON2A/LICENSE) 和 [模型来源](harness/src/rua_harness/assets/tron2/DACH_TRON2A/THIRD_PARTY_NOTICES.md)

</details>

<details>
<summary><strong>English · Architecture, upstream changes and quick start</strong></summary>

**Unofficial community integration by [@bcTiann](https://github.com/bcTiann).** This project connects [Fast-RUA](https://github.com/roboterax/Fast-RUA) to a physical LimX TRON2 dual-arm robot. It is maintained independently of the Fast-RUA authors and LimX Dynamics.

[Deployment guide (Chinese)](docs/tron2.md) · [Robot API](harness/prompts/tron2/03_api.md) · [Task prompts](harness/prompts/tron2/)

## What changed from upstream?

Starting from [Fast-RUA `172d879`](https://github.com/roboterax/Fast-RUA/tree/172d879753d07ed73526185e2f9de4a3bc79bb11), this branch adds [`real/tron2/`](harness/src/rua_harness/real/tron2/) alongside the existing Franka and URAI adapters. It reuses the upstream [episode loop](harness/src/rua_harness/runtime/episode.py) and leaves the training code and existing robot adapters unchanged.

```text
harness/
├── config/tron2.requirements.txt       # Mac dependencies
├── prompts/tron2/                     # Six prompt chapters and robot API
├── scripts/tron2/
│   ├── run.sh                         # Launch a task from the Mac
│   ├── start_a100.sh                  # Start vLLM inference
│   ├── start_sam3.sh                  # Start SAM3 segmentation
│   ├── fetch_mujoco_assets.py          # Fetch and verify robot meshes
│   └── fast_rua_dashboard.py           # Review replies, actions and video
├── src/rua_harness/
│   ├── assets/tron2/                  # Robot models and mesh manifests
│   ├── kernel/host.py                 # Modified · optional Bubblewrap isolation
│   ├── runtime/episode.py             # Unchanged · upstream episode loop
│   └── real/
│       ├── __init__.py                # Modified · documentation only
│       ├── franka/                    # Unchanged
│       ├── urai/                      # Unchanged
│       └── tron2/                     # New · TRON2 hardware adapter
│           ├── closed_loop.py         # Connect the Mac bridge and Linux worker
│           ├── chapter_proxy.py       # Model-facing robot API
│           ├── real_session.py        # Dispatch vision, state and motion calls
│           ├── live.py                # Head and wrist RGB-D capture
│           ├── calibration.py         # Calibration and coordinate transforms
│           ├── observer.py            # Estimate 3D positions from masks and depth
│           ├── ik.py                  # Inverse kinematics
│           ├── limx_motion.py         # LimX motion requests
│           ├── bridge.py              # Mac-side robot communication
│           └── recording.py           # Episode recording
└── tests/test_tron2_*.py              # TRON2 regression tests
```

Only two existing Python files changed. [kernel/host.py](harness/src/rua_harness/kernel/host.py) optionally launches TRON2 model code inside Bubblewrap on Linux hosts without Landlock. The worker still applies seccomp. [real/__init__.py](harness/src/rua_harness/real/__init__.py) adds a documentation entry only.

## How one observation works

1. The model calls `robot.measure("orange")` in an isolated Python session on Linux.
2. The worker requests camera frames from the Mac bridge. SAM3 locates the object in the images. Depth and calibration turn the selected pixels into a 3D estimate.
3. The result returns to the model for its next decision. Motion requires a separate call such as `robot.goto(...)`. The Mac handles robot communication.

The tested setup runs Fast-RUA 27B and SAM3 on **one 80 GB A100**. The Mac connects directly to the Linux host via SSH. LimX previews can run locally on the Mac with a separately supplied planner.

## Getting started

With [uv](https://docs.astral.sh/uv/) installed, run this local CLI check. It does not connect to a robot.

```bash
git clone https://github.com/bcTiann/Fast-RUA-TRON2.git
cd Fast-RUA-TRON2
uv run --no-project --python 3.12 --with-requirements harness/config/tron2.requirements.txt python -V
./harness/scripts/tron2/run.sh run --help
```

Follow the [deployment guide](docs/tron2.md) to set up the Linux worker, model weights, robot connection and camera calibration. For the six-part prompts, select `--prompt tron2`. The default is the earlier `v1`. The motion backend defaults to `move-j`. For LimX previews use `--prompt tron2 --motion-backend limx`.

**First hardware check** — Use `run --check` for observation with motion disabled. Omitting `--check` allows physical arm and gripper commands.

## Credits and licenses

For Fast-RUA research, see the [original paper](https://arxiv.org/abs/2612.06021) and [upstream citation](https://github.com/roboterax/Fast-RUA#citation).

- Fast-RUA · [Apache 2.0](LICENSE) and [notices](NOTICE)
- TRON2 adapter from CaP-X · [MIT](harness/src/rua_harness/real/tron2/LICENSE)
- LimX robot description · [License](harness/src/rua_harness/assets/tron2/DACH_TRON2A/LICENSE) and [asset credits](harness/src/rua_harness/assets/tron2/DACH_TRON2A/THIRD_PARTY_NOTICES.md)

</details>

## Stacking oranges · 真机叠橘子

[![TRON2 · 叠橘子](assets/tron2/stack.webp)](https://github.com/bcTiann/Fast-RUA-TRON2/raw/refs/heads/tron2/assets/tron2/stack.mp4)

[![TRON2 · 叠橘子](assets/tron2/place.webp)](https://github.com/bcTiann/Fast-RUA-TRON2/raw/refs/heads/tron2/assets/tron2/place.mp4)

### Demo command · 演示命令

> **Live robot motion · 真机动作**
> Complete the [setup and read-only checks](docs/tron2.md) first. This command enables arm and gripper motion.
> 请先完成[部署和只读验收](docs/tron2.md)。下方命令会驱动真机双臂和夹爪。

```bash
./harness/scripts/tron2/run.sh run \
  --prompt tron2 \
  --motion-backend limx \
  --grasp-offset-mm 30 \
  --max-turns 50 \
  --images-max 20 \
  --record \
  --task-name stack-oranges-tron2 \
  --instruction 'First observe both oranges and decide which one would make a more stable base. Gently pick up the other orange and stack it on top of the chosen base. Both oranges are delicate. Use low gripper speed and low force. Gradually reduce the gripper opening in small increments. As soon as both fingertips make light contact, STOP closing and attempt a small test lift. Only tighten slightly if the orange actually slips or fails to lift. Maintain the successful opening during transport. Lift the held orange higher than the base orange before moving horizontally. Align it directly above the center of the base orange. Slowly descend vertically in small increments, using fresh camera views to visually estimate the gap between the two oranges. As soon as they appear to be lightly touching, and the estimated height of base orange is very close to the estimated bottom height of the holding orange, STOP descending and gently open the gripper without pressing downward. Withdraw vertically and verify that the oranges remain stacked before calling finish.'
```
