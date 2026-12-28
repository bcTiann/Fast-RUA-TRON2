# Fast-RUA · TRON2 双臂真机

`tron2` 分支沿用官方提交 `172d879` 的 Harness。TRON2 与 Franka、URAI 并列。适配代码来自原 CaP-X 工作区，保留了 [MIT 许可](../harness/src/rua_harness/real/tron2/LICENSE)。沿用上游推理循环、视觉库和训练目录。模型代码隔离在 TRON2 上另支持 Bubblewrap。

## 从哪里开始

| 要查看的内容 | 入口 |
|---|---|
| 真机启动、连接和 Linux 工作进程 | [closed_loop.py](../harness/src/rua_harness/real/tron2/closed_loop.py) |
| 任务上下文和机器人 API 分派 | [real_session.py](../harness/src/rua_harness/real/tron2/real_session.py) |
| 模型可见的接口 | [chapter_proxy.py](../harness/src/rua_harness/real/tron2/chapter_proxy.py) |
| 六章提示词 | [harness/prompts/tron2](../harness/prompts/tron2) |
| 相机与测量 | [live.py](../harness/src/rua_harness/real/tron2/live.py)、[observer.py](../harness/src/rua_harness/real/tron2/observer.py)、[sight.py](../harness/src/rua_harness/real/tron2/sight.py) |
| 规划、指令和桌面 | [limx_motion.py](../harness/src/rua_harness/real/tron2/limx_motion.py)、[bridge.py](../harness/src/rua_harness/real/tron2/bridge.py)、[tabletop.py](../harness/src/rua_harness/real/tron2/tabletop.py) |
| 实验回看 | [Fast-RUA 看板](../harness/scripts/tron2/fast_rua_dashboard.py) |

## 本地检查

在仓库根目录运行。启动脚本使用 Mac 已缓存的 Python 3.12 和 uv 依赖。下面两条命令不会连接机器人。

```bash
./harness/scripts/tron2/run.sh run --help
python3 harness/scripts/tron2/fetch_mujoco_assets.py --check
```

新环境可先用 `uv run --no-project --python 3.12 --with-requirements harness/config/tron2.requirements.txt python -V` 准备依赖。缺少碰撞网格时可去掉检查命令的 `--check` 下载清单指定的文件。实测标定包、网格、录像和桌面标定不纳入 Git。

```bash
PYTHONPATH=harness/src uv run --no-project --python 3.12 \
  --with-requirements harness/config/tron2.requirements.txt \
  --with pytest --with mink==1.1.0 --with daqp python -m pytest -q harness/tests/test_tron2*.py
```

## 真机部署

Mac 负责三路 RGB-D、SDK、录像和桌面标定。Linux 负责加载本分支的提示词、运行模型对话与 Python 单元、测量和请求路径预览。预览可在 Mac 本地完成。只在 Mac 修改提示词不会改变 Linux 看到的内容。

1. Mac 默认从 `~/tron2_camera_calibration` 读取相机标定。桌面保存在本仓库的 `output/fast_rua/tron2_table.json`。挪动底座或桌子后运行 `./harness/scripts/tron2/run.sh calibrate-table` 更新，下次任务生效。
2. 启动任务前，Linux 必须有相同的分支内容。默认工作目录是 SSH 别名 `A100` 的 `~/Fast-RUA-TRON2`（其他主机使用 `--worker-host`），可用 `--remote-repo` 指定相对主目录的其他路径。Linux 的独立 Python 环境由 `--remote-venv` 指定，默认 `fast-rua-runtime/python`。
3. Linux 需要对应的相机标定包，使用 `--remote-calibration-root` 指定目录。Mac 默认优先使用本机的 ARM64 预览环境 `~/.local/share/tron2-limx-arm64`。未安装时使用 Linux 侧的 LimX 规划器，位于工作目录的同级 `RoboDojo-TRON2/env/robot_manager/tron2_arm/movep.sh`，也可用 `TRON2_LIMX_PLANNER` 指定。模型网关、SAM3 和模型服务需单独运行。
4. 先用只读模式验证。下方命令会连接相机和模型，禁用运动。实际任务需要去掉 `--check` 并传入具体任务指令。

```bash
./harness/scripts/tron2/run.sh run --check \
  --prompt tron2 --motion-backend limx --grasp-offset-mm 30 \
  --images-max 20 --max-turns 50 \
  --instruction 'Observe the scene and describe the objects on the table.'
```

历史对照可用 `--prompt v1`、`v2`、`v2-a`。为复现实验，省略该选项仍使用 v1。六章版本请明确传入 `--prompt tron2`。

回合记录写入 Linux 工作目录下的 `output/fast_rua/tron2_real/`。看板在同一目录树读取记录。Mac 加 `--record` 时，录像保存到本机 `output/fast_rua/tron2_recordings/<episode>/recording.mp4`。使用默认的 `A100` 主机时只在本机保存录像，其他主机仍会收到录像副本。

## 按回合切换模型

在原有的 `run.sh run` 命令中加上表内选项即可。省略 `--model` 时仍使用 Qwen。每回合只选择一次，服务需要预先启动。

| 选项 | Linux 端模型 | 端口 | 思考模式 |
| --- | --- | --- | --- |
| `--model qwen` | fast-rua-qwen27b | 48710 | 关闭 |
| `--model qwen --thinking` | fast-rua-qwen27b | 48712 | 开启 |
| `--model inkling` | inkling-2-mini | 48720 | none（最低强度） |
| `--model inkling --thinking` | inkling-2-mini | 48720 | high |

Inkling 直接使用本机 vLLM 的 OpenAI 接口，需启动图像输入、Inkling 工具调用和推理解析器。Qwen 网关会覆写模型名，不可用于 Inkling。使用内置地址时，启动器会先检查模型，失败时终止任务。自定义服务可传 `--model <服务模型名> --api-base <地址>`。两个模型共用同一套 SAM3 测量服务，切换模型不会启动或停止 SAM3。

以下命令在 Linux 工作机的仓库根目录检查模型，不连接机器人。Mac 上的 `run` 会通过 SSH 执行对应检查。

```bash
PYTHONPATH=harness/src ~/fast-rua-runtime/python/bin/python -m rua_harness.real.tron2 probe --model qwen
PYTHONPATH=harness/src ~/fast-rua-runtime/python/bin/python -m rua_harness.real.tron2 probe --model inkling
```

## 单卡部署 / Single GPU deployment

工作站通过 SSH 直接访问 Linux 推理机。同一台 Linux 主机运行 Harness、网关、vLLM、SAM3 和回看看板。只将端口绑定到回环地址。录制文件及回合目录可能含相机图像和配置，请保持私有。

1. 将此分支放在 Linux 的 `~/Fast-RUA-TRON2`，将 uv 放在 `~/.local/bin` 或 PATH。在两端都执行上面的模型下载检查。示例使用 Python 3.12。
2. 在 Linux 仓库根目录准备独立环境。根据任务后端安装可选的 IK 依赖。将自己的标定数据放在 Linux 仓库的 `output/fast_rua/tron2_real/calibration/` 下，保留 Mac 标定根目录里的 `sp_vision/` 相对布局。换用其他标定文件名时，同时提供 `--calibration` 和 `--remote-calibration`。无需向 Linux 复制机器人登录凭据。
3. 模型服务单独准备。下方使用模型名 `fast-rua-qwen27b`，可通过对应的网关和任务参数替换。SAM3 安装说明见 [依赖](../harness/requirements.txt)。在不同终端运行这些常驻服务。

```bash
uv venv --python 3.12 ~/fast-rua-runtime/python
uv pip install --python ~/fast-rua-runtime/python/bin/python -r harness/config/tron2.requirements.txt openai pyyaml mink==1.1.0 daqp
uv venv --python 3.12 ~/fast-rua-runtime/web
uv pip install --python ~/fast-rua-runtime/web/bin/python httpx streamlit
```

```bash
~/fast-rua-runtime/web/bin/python serving/local_gateway.py --host 127.0.0.1 --port 48710 \
  --model fast-rua-qwen27b --upstream http://127.0.0.1:47851/v1/chat/completions \
  --records-dir output/fast_rua/gateway/default --temperature 0.35 --top-p 0.9
# Optional thinking gateway: repeat with --port 48712 --enable-thinking and a separate records directory.
```

```bash
# Run after vLLM has loaded. Select the same GPU and check free VRAM first.
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
CUDA_VISIBLE_DEVICES=0 ./harness/scripts/tron2/start_sam3.sh
```

```bash
~/fast-rua-runtime/web/bin/python -m streamlit run harness/scripts/tron2/fast_rua_dashboard.py \
  --server.address=127.0.0.1 --server.port=8501 --server.headless=true
# On the Mac, then open http://127.0.0.1:8502
ssh -N -L 127.0.0.1:8502:127.0.0.1:8501 A100
```

[可选 A100 启动器](../harness/scripts/tron2/start_a100.sh) 面向预先安装的 vLLM 0.32.0+cu129、CUDA 12.9、Fast-RUA-27B-RL 和 Qwen3.8-27B-DFlash2。需要自备环境脚本 `CAPX_A100_SERVING_ENV`，导出 `FAST_RUA_DEPLOY_ROOT` 和 `FAST_RUA_RUNTIME` 两个绝对路径，分别指向部署根目录和 vLLM Python 环境。模型放入部署根目录的 `models/`。单卡示例为 `bash harness/scripts/tron2/start_a100.sh 0 47851`，双卡用 `0,1`。单卡采用 10 GiB KV 缓存、65,536 上下文和单并发。显存占用取决于版本及输入，请在开始任务前检查模型和 SAM3 的健康状态。

LimX 后端需要自备兼容的离线规划程序。仓库只提供调用适配器。没有该程序时先用默认后端运行只读检查。请勿提交个人标定、录制内容、SSH 配置或厂商二进制文件。

### Linux 模型代码隔离

默认使用上游 Landlock 和 seccomp。缺少 Landlock 的 Linux 主机可为 TRON2 单独配置 Bubblewrap，需要系统支持非特权用户命名空间。将可信发行版的非 setuid 版 `bwrap` 安装或链接到 `~/.local/share/fast-rua-tron2/bin/bwrap`，然后运行下面的测试。该文件存在时，TRON2 的真机任务会给每个模型代码进程挂载只读 Python 环境、系统库和 Harness 源码，仅映射本次工作目录用于读写，并继续使用上游 seccomp。Bridge 和模型服务在隔离环境外。先验证测试通过且没有跳过，再做只读检查。

```bash
PYTHONPATH=harness/src ~/fast-rua-runtime/python/bin/python3 -m pytest -q -rs harness/tests/test_tron2_isolation.py
```

### Mac 常驻离线规划

首次使用 LimX 后端并选中 Mac 预览时，启动一个 ARM64 Linux 虚拟机。任务结束后只保留离线规划服务。后续任务复用同一运行目录的虚拟机，通过本机用户专用 Unix 套接字串行调用。服务没有机器人控制接口，不随系统启动，不自动重发失败的请求。更换运行文件前请先停止服务。

```bash
./harness/scripts/tron2/run.sh preview status
./harness/scripts/tron2/run.sh preview start
./harness/scripts/tron2/run.sh preview stop
```

Linux 工作进程仍逐帧执行 MuJoCo 自碰撞和桌面检查。只有通过检查的路径才批量统计双臂中心线间距。该统计量用于提示，不能代替网格碰撞判断。规划器的缓存只在单次任务内使用，每次命中仍用当前头部、夹爪和桌面重新检查。
