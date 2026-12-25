# 2. World, control point and units

World positions are metres in the TRON2 SDK `base_Link` frame. +X points forward, +Y points left and +Z points up. The table can be at a negative world Z. Use heights measured in the current scene.

The centers of the proximal shoulder pitch joints are at `(-0.00044, +0.09178, +0.05474) m` on the left and `(-0.00044, -0.09178, +0.05474) m` on the right in `base_Link`. The central support column below the torso is `base_2_Link` in the OEM collision model.

`robot.goto` controls a grasp reference point near the fingertips. The point is fixed to the tool, 42 mm forward of the OEM SDK TCP along its local −Z axis. Inspect the selected wrist image to relate that point to the real fingers and contact pads. Choose the tool pose from visible geometry and clearance around the whole hand.

The grasp reference point is offset by `(-33.8, 0, -254.5) mm` from each `wrist_roll` link, with its axes parallel to that link. The OEM two-finger mesh gives the following local XYZ offsets **from the grasp reference point**. Local −Z points along the approach and ±Y distinguishes the opposing fingers. The pad center is the area centroid of the inward-facing ridge tops, about 26–31 mm toward the wrist from the reference point. The foremost rounded points on the jaws extend another 7.5–12.1 mm forward, depending on the opening. The reference point describes the tool geometry. Use the wrist image to check actual contact. The four-bar drive angle is 0.72 rad times the opening fraction, as in the body collision check.

| Opening | Pad center XYZ (mm) | Tip XYZ (mm) |
|---|---|---|
| 0% | (2.10, ±4.49, +28.06) | (2.10, ±5.87, −10.20) |
| 50% | (2.10, ±22.30, +26.20) | (2.10, ±23.67, −12.06) |
| 94% | (2.10, ±37.64, +29.87) | (2.10, ±39.02, −8.40) |
| 100% | (2.10, ±39.62, +30.74) | (2.10, ±40.99, −7.53) |

Pitch, yaw and roll are in degrees. With yaw and roll zero, pitch 0 points the hand forward along +X and pitch 90 points down along −Z. Positive yaw rotates the level approach from +X toward +Y. At pitch 90 with yaw and roll zero, the closing axis is along ±Y. Roll turns around the approach direction. Omit all three angles to hold the measured orientation. If you specify one or two, omitted angles use the stored angles from the last verified request or current readback. Give all three when setting a new orientation. SDK quaternions in state are WXYZ and joints are in radians.

At roll 0° the line between the fingers in XY is parallel to (−sin(yaw), cos(yaw)). Yaw 90° closes along ±X. Near vertical the displayed angles can fold roll into yaw. With pitch 90° and roll 0, yaw and yaw + 180° exchange the fingers. Joint travel and the wrist view can differ. At tilted pitch, adding 180° to yaw also changes the approach. When symmetric IK is enabled, an automatic finger exchange rotates about the approach axis. Check Move notes and use the new wrist view.

TRON2A 2.8.7 joint model: shoulder J2 ≥ −0.15 rad (left), ≤ +0.15 rad (right). Wrist J6 pitch ±45°, J7 roll ±90°, with estimated |J6| + |J7| ≤ 88.28°. These are joint angles. Tool pitch describes the whole arm's orientation in `base_Link`.

The claw encoder reports 0 closed to 1 open. Soft fingertips can bend around an object while the backs of the pads close completely. Even at 0% the tips can hold a thick object. The nominal gap (opening × 84 mm) does not measure fingertip separation under load.

### Grasp Point reach by joint limits (+42 mm)

RoboDojo-style sections in base_Link metres, roll 0°. Reference table Z = −0.480 m only for these samples. Height h above it gives Z = −0.445 / −0.345 / −0.245. Ranges join consecutive 0.01 m samples. Gaps or — mean no solution found. No initial pose, collision or path test here.

Forward X at each shoulder Y (left +0.09178, right −0.09178).

| Pitch / yaw (°) | h 0.035 | h 0.135 | h 0.235 |
|---|---|---|---|
| 90 / 0 | — | — | — |
| 90 / 180 | 0.17…0.51 | 0.18…0.52 | 0.18…0.51 |
| 60 / 0 | 0.00…0.08, 0.58…0.64 | 0.00…0.02, 0.67…0.68 | 0.69…0.70 |
| 45 / 0 | 0.00…0.67 | 0.00…0.14, 0.62…0.72 | 0.00…0.04, 0.71…0.75 |
| 30 / 0 | 0.00…0.68 | 0.00…0.74 | 0.00…0.15, 0.63…0.78 |
| 0 / 0 | 0.24…0.56 | 0.11…0.69 | 0.05…0.76 |

Across at pitch 90°, h 0.035. Left arm Y below. Negate and reverse each interval for the right arm. Yaw 0° and 180° exchange fingers but have different joint solutions.

| Yaw (°) | X 0.15 | X 0.30 | X 0.45 |
|---|---|---|---|
| 0 | 0.52…0.68 | 0.56…0.61 | 0.43…0.45 |
| 180 | 0.15…0.68 | -0.11…0.62 | -0.04…0.46 |

### Start-specific MoveJ yaw samples

From episode 201236 only (left claw 0%, right 94%), Mink IK plus sampled body self-collision along MoveJ. Roll 0°, Y = +0.15 m left, −0.15 m right. Cells list passing yaw degrees at 15° steps from −180 to +165, without automatic finger exchange. Use `dry_run=True` for the current state. Scene obstacles are excluded.

#### Z = −0.380 m

| Arm | X (m) | Pitch 90° | 60° | 45° | 30° | 15° | 0° |
|---|---|---|---|---|---|---|---|
| Left | 0.40 | -180…-75, 120…165 | -135…-45 | -105…-15 | -90…30 | -75…15, 45 | -45…15 |
| Left | 0.48 | -180…-60, 120…165 | -105…-45 | -90…-15 | -75…30 | -60…45 | -45…30 |
| Left | 0.55 | -165…-30, 30…90, 120 | -75…-30 | -75…0 | -60…45 | -45…30 | -30…30 |
| Right | 0.40 | -180…-120, 75…165 | 45…135 | 15…105 | -30…90 | -45, -15…75 | -15…45 |
| Right | 0.48 | -180…-120, 60…165 | 45…105 | 15…90 | -30…75 | -45…60 | -30…45 |
| Right | 0.55 | -120, -90…-30, 30…165 | 30…75 | 0…75 | -45…60 | -45…45 | -30…30 |

#### Z = −0.200 m

| Arm | X (m) | Pitch 90° | 60° | 45° | 30° | 15° | 0° |
|---|---|---|---|---|---|---|---|
| Left | 0.40 | -180…-90, 120…165 | -120…-75 | -105…-60 | -90…-30 | -90…-15 | -75…15 |
| Left | 0.48 | -180…-75, 120…165 | -105…-60 | -90…-45 | -90…-30 | -75…-15 | -75…30 |
| Left | 0.55 | -135…-90, 75…90 | -90…-60 | -90…-45 | -75…-15 | -75…0 | -60…30 |
| Right | 0.40 | -180…-120, 90…165 | 75…120 | 60…105 | 30…90 | 15…90 | -15…75 |
| Right | 0.48 | -180…-120, 75…165 | 60…105 | 45…90 | 30…90 | 15…75 | -30…75 |
| Right | 0.55 | 90…135 | 60…90 | 45…90 | 15…75 | 0…75 | -30…60 |

Pitch 90°, yaw 0° passed 0/114 per arm at each Z from this start (X 0.30…0.64 by 0.02 plus 0.65, same-side |Y| 0.05…0.30 by 0.05 m).

### Cameras

Camera names are `head`, `left_wrist` and `right_wrist`. The head provides aligned RGB-D. Each wrist provides RGB and may include aligned depth in the current snapshot. Each camera pose is calculated from measured joints paired with its exposure. Pixel coordinates `(u, v)` are column and row, with the origin at the upper left. `CameraInfo` supplies the full intrinsics `k` and the camera-to-world pose. In that pose, +x is image right, +y is image up and −z is forward.
