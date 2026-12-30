# TRON2 实测标定和配置参考

这里保留两台设备的实测数据，方便对照相机坐标、双腕安装位姿和桌面高度。程序不会自动加载此目录。请为自己的设备准备标定和连接配置，避免把其他机器的外参或桌面高度用于运动。

| 设备 | 相机标定包 | 当时的桌面记录 |
|---|---|---|
| DACH_TRON2A_206 固定双臂 | [2026-12-09](sp_vision/data/final_calibration_20261209/calibration_bundle.json) | [桌面中心、法向和半径](tables/tron2_table.json) |
| DACH_TRON2B_560 移动双臂 | [2026-12-30 联合优化版](sp_vision/data/final_calibration_20261230_560/calibration_bundle.json) | [相对双臂基座的桌面高度](tables/tron2_table_560.json) |

每个标定包附带头部、左腕、右腕的内参与外参文件，保留导出原文。桌面记录的 `bundle` 字段是对应标定包的 SHA-256。更换桌面、设备、升降高度或重新标定后，需对实际场景重新测量。

- [运行配置](sp_vision/configs/) 保留运行环境的相机话题、机械模型映射和采集参数。主控地址、相机网络地址和 SSH 登录信息已替换成不可连接的示例值。
- [560 标定时的采集配置](sp_vision/data/final_calibration_20261230_560/sp_vision/configs/) 用于复核标定板和采集参数。这里的 robot_profile.json 只记录标定信息，不包含真机控制地址。
- 相机 FK 读取器和 assembly.urdf 来自 [840c8a3](https://github.com/zengxiong111/tron2_camera_calibration/tree/840c8a35e4c6036997f1064e4ca0b7996fe4cfdf/sp_vision)。只读取关节树，不需要 ROS 和外部标定代码。不要用这里的配置覆盖现有设备配置。

配置来源为 [tron2_camera_calibration](https://github.com/zengxiong111/tron2_camera_calibration)，随附[原项目许可](LICENSE)。此处未包含密钥、原始采集图像、录像或模型权重。
