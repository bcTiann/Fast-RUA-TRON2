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

首次安装使用 Python 3.12 和仓库的依赖清单，按固定版本下载并核验 40 个碰撞网格和 1 个用于离线回归的 URDF。该 URDF 不替代设备标定引用的机器人模型。再次加 `--check` 时只用本地缓存。两种方式都会核验 206 和 560 的参考桌面记录和三路相机零关节变换，加载移动提示词和控制接口，离线预览 45° 转弯，不会打开相机、连接机器人、登录推理机或启动模型。无需 Tron2 Studio、Codex 工作目录、独立的 tron2-drive 命令或共享文件锁。

## 2. 配置自己的机器人

在控制电脑上创建一份本机配置。下面的复制命令会保留已有文件。

```bash
cp -n harness/config/tron2.example.json harness/config/tron2.local.json
```

编辑 [样例](../harness/config/tron2.example.json) 的本机副本，将示例域名、设备编号和路径替换成实际值。文件已被 Git 忽略。不要把 SSH 私钥、密码或令牌放进配置。只需在控制电脑上保存这份文件。运行脚本、桌面标定、准备姿态和看板都支持 `--config /absolute/path/to/file.json` 或 `TRON2_CONFIG`。命令行参数优先。多台机器建议各留一份文件，给运行入口和看板指定同一份。

| 配置项 | 填写方式 |
|---|---|
| `robot` | 主控地址、SDK 端口、与相机标定一致的 `accid`。移动底盘另有状态端口 `status_port` 和轮组中心到双臂基座的前向偏移 `pivot_m`，单位为米。示例几何与制动参数来自 560，换机需复核。 |
| `camera` | 设置 ROS 2 主机 SSH 别名、环境脚本和域编号。预先验证 SSH 主机密钥和无交互登录。沿用原有设备配置时，可删除整个 `robot` 和 `camera` 段，改用 `calibration.profile` 指向原有 robot_profile.json。 |
| `calibration.root` | 目录内需有 `sp_vision/configs/` 下的三个相机配置和对应 URDF。若关节映射和几何一致，可用仓库内的 [tron2-reference](../harness/config/tron2-reference/)。FK 代码已内置。 |
| `calibration.bundle` | 指向本机设备实测 calibration_bundle.json，保留引用的三组内外参相对路径。在 Linux 上放同一套文件，并在 `inference.remote_calibration_root`、`inference.remote_calibration` 分别指定 Linux 上的配置根和标定包。参考测量仅供离线校验。 |
| `inference` | Linux SSH 目标、仓库、任务 Python 虚拟环境和模型。repo、venv 相对 Linux 用户主目录或使用绝对路径。标定路径与 out 相对各自仓库或使用绝对路径。可配置 api_base、sam3_url 和 bridge_port。按[部署指南](tron2.md#单卡部署--single-gpu-deployment)另行准备模型与 SAM3。 |
| `planner` | Linux 模式使用 `mode=qemu` 和 `remote_script` 指向兼容的 movep.sh。Apple Silicon 使用 `mode=mac` 和 `preview_dir` 指向已安装的预览环境。厂商程序需另备。允许运动的 Linux 规划任务在录像和连接 SDK 之前检查脚本存在及 Bash 语法，仍需确认依赖和规划结果。 |
| `dashboard.port` | 本机看板端口，默认 8501。用 `./harness/scripts/tron2/dashboard.sh` 同步记录并查看，`--local` 仅回看本仓库的记录。 |

`camera.topics` 支持按需覆盖单条话题。三个彩色话题在 `color` 下，采集与录像共用。彩色光学帧别名可通过 `color_frames` 下的同名键指定。头部深度与关节话题为 `depth`、`depth_info`、`extrinsics`、`joints`。双腕在 `wrist_depth.left_wrist` 和 `wrist_depth.right_wrist` 下，支持 `depth`、`depth_info`、`extrinsics` 和 `frame_id`。仅在光学坐标定义相同且命名不同的情况下映射帧名。

已有部署不创建本机配置即可沿用原命令。旧默认值为控制端 `~/tron2_camera_calibration`、推理端 `output/fast_rua/tron2_real/calibration`、移动标定相对路径 `sp_vision/data/final_calibration_20261230_560/calibration_bundle.json`。仍可单独指定 `--profile`、`--calibration-root`、`--calibration`、`--remote-calibration-root` 和 `--remote-calibration`。

## 3. 真机只读验收

核对现场和设备后，第一条命令会连接相机并写入当前桌面高度。高度文件按设备区分，560 使用 `output/fast_rua/tron2_table_560.json`。该操作会更新原有高度，仅在首次配置或更换桌面、升降高度、标定时运行。第二条命令把观测发送给推理机，禁止运动。按自己的 SSH 别名和路径调整。

```bash
./harness/scripts/tron2/run.sh calibrate-table --prompt tron2-mobile
./harness/scripts/tron2/run.sh run --check \
  --prompt tron2-mobile \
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
