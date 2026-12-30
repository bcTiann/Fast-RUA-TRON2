# TRON2 移动版快速开始

The mobile base driver is part of this repository. Run `./harness/scripts/tron2/setup.sh` in each checkout, then use `setup.sh --check` for an offline check. Real episodes need a calibrated robot, a compatible LimX arm planner and a Linux worker. Select `--prompt tron2-mobile --motion-backend limx`. Use `run --check` first. This sends observations to the worker with motion disabled.

## 1. 在干净的仓库中检查底盘

在控制电脑和 Linux 推理机上分别安装 uv 并执行以下命令。已有工作区从第三行开始。

```bash
git clone --branch tron2 https://github.com/bcTiann/Fast-RUA-TRON2.git
cd Fast-RUA-TRON2
./harness/scripts/tron2/setup.sh
./harness/scripts/tron2/setup.sh --check
```

首次安装使用 Python 3.12 和仓库的依赖清单，按固定版本下载并核验 40 个碰撞网格和 1 个用于离线回归的 URDF。该 URDF 不替代设备标定引用的机器人模型。再次加 `--check` 时只用本地缓存。两种方式都会加载移动提示词和控制接口，离线预览 45° 转弯，不会打开相机、连接机器人、登录推理机或启动模型。无需 Tron2 Studio、Codex 工作目录、独立的 tron2-drive 命令或共享文件锁。

## 2. 配置自己的机器人

可以对照[206 和 560 实测标定及采集配置](../harness/config/tron2-reference/)。这些文件不会自动加载。每台设备使用自己的标定和连接地址。

| 位置 | 需要准备的内容 |
|---|---|
| 控制电脑 | [设备配置样例](../harness/config/tron2.profile.example.json)中的主控地址、端口和 ROS 2 相机 SSH 配置。将样例另存到仓库外，按实际环境修改。已有可用的 robot_profile.json 可直接沿用。 |
| 两端 | 同版本标定工具和数据。标定根目录下保留 `sp_vision/calibration.py`、`configs/` 下的 head_config.json、wrist_left_config.json 和 wrist_config.json、它们引用的 URDF、标定包及其引用的内外参。控制器编号取自标定包的 `robot_accid`。 |
| 控制电脑或 Linux | 匹配设备的 LimX 双臂规划程序。Mac 端用 `TRON2_PREVIEW_DIR` 指定目录，或在 Linux 端设置 `TRON2_LIMX_PLANNER`。厂商程序需自行准备。 |
| Linux 推理机 | 按[部署指南](tron2.md)配置独立 Python 环境、模型和 SAM3。可用自己的 SSH 别名替换默认的 `wA800`，通过 `--remote-repo` 和 `--remote-venv` 指定相对远端用户主目录的路径。 |

默认控制端标定根目录为 `~/tron2_camera_calibration`，推理端为仓库下的 `output/fast_rua/tron2_real/calibration`。设备配置默认位于控制端根目录的 `sp_vision/configs/robot_profile.json`。两端默认移动标定包相对路径为 `sp_vision/data/final_calibration_20261230_560/calibration_bundle.json`。

其他设备请给下面两条命令都传入 `--profile`、`--calibration-root`、`--calibration`，并给第二条命令加上 `--remote-calibration-root`、`--remote-calibration`。使用各自机器上的路径。控制器、双臂和相机标定应属于同一台设备。底盘的几何和制动参数来自 560，换机需重新核对。

## 3. 真机只读验收

核对现场和设备后，第一条命令会连接相机并写入当前桌面高度。高度文件按设备区分，560 使用 `output/fast_rua/tron2_table_560.json`。该操作会更新原有高度，仅在首次配置或更换桌面、升降高度、标定时运行。第二条命令把观测发送给推理机，禁止运动。按自己的 SSH 别名和路径调整。

```bash
./harness/scripts/tron2/run.sh calibrate-table --prompt tron2-mobile
./harness/scripts/tron2/run.sh run --check \
  --worker-host wA800 --model qwen --prompt tron2-mobile \
  --motion-backend limx --grasp-offset-mm 30 --max-turns 50 \
  --instruction 'Use robot.state(), look at the table and measure a visible object. Report the result.'
```

可用 `--model inkling` 选择已部署的 Inkling 服务。去掉 `--check` 即可下发真实运动。先了解[联动停止和恢复](tron2.md#移动底盘与可选停发联动)。GUI 默认只发送底盘零速，配对成功后才能同时通知 Fast-RUA 结束本局运动。配对停止无法撤销已发送的动作，不能替代硬件急停。

## 4. 修改代码与更新部署

| 要改的部分 | [real/tron2](../harness/src/rua_harness/real/tron2/) 下的入口 |
|---|---|
| 模型 API 与起始坐标系 | mobile_proxy.py 复用 RoboCasa 的 drive。mobile_session.py 和 mobile_frames.py 转换坐标。 |
| 底盘转向、速度反馈、通信 | mobile_drive.py 负责分段补偿。mobile_odometry.py 积分估计位移。mobile_chassis.py 使用仓库内的 official_client.py。 |
| 任务启动、停止和恢复 | closed_loop.py、bridge.py、mobile_bridge.py |
| 模型看到的六章 | [tron2-mobile](../harness/prompts/tron2-mobile/)，与固定双臂的 [tron2](../harness/prompts/tron2/) 分开 |

分段补偿针对转弯终点，暂不支持连续 `about=` 绕铰链运动。速度积分无法保证实际位移或避障。移动提示词保留了原版 RoboDojo 的任务判定描述，真机没有模拟器的自动成功判定。修改机器人接口时不要顺带改写提示词。

协作开发从 `tron2` 建功能分支，改完运行下方离线测试，再提交合并请求。标定、地址、密钥、网格、模型及录像留在各自设备上。

```bash
PYTHONPATH=harness/src uv run --no-project --python 3.12 \
  --with-requirements harness/config/tron2.requirements.txt \
  --with pytest --with mink==1.1.0 --with daqp \
  python -m pytest -q harness/tests/test_tron2*.py
```

部署时先结束当前任务，在两端干净的 `tron2` 分支执行 `git pull --ff-only` 和 `./harness/scripts/tron2/setup.sh`，核对 `git rev-parse HEAD` 一致。若出现分叉，先保留并合并本地开发提交。新克隆需重新准备仓库外的配置和被 Git 忽略的本机资产。
