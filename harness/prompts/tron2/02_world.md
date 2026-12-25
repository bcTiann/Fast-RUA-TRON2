# 2. The world and the robot

Units are metres and degrees. All positions use the TRON2 `base_Link` frame.
- x runs forward away from the robot, y to the robot's left, z up.
- The table is in front of the robot. Use the table height measured in the current scene.
  The shoulder pitch joints are at about (0, +0.092, 0.055) on the left and (0, -0.092, 0.055)
  on the right.
- The head camera is fixed at about (0.156, 0, 0.360), between and above the arms, looking
  forward, about 7 degrees left and 60 degrees down. In its picture -y is roughly to the right
  and +x is roughly up the picture (farther away). The left arm is on the left.
- Each arm carries a wrist camera looking past its fingertips. Pointing straight down with
  yaw 0 and roll 0, the right wrist picture roughly matches the head picture (-y right, +x up)
  and the left wrist picture is turned around (+y right, -x up). At yaw 180 these directions
  reverse. The pictures turn with the hands.
- Pictures are 640 x 480 pixels. Pixels are (x, y) = (column, row) from the top-left corner.
  Every tool that takes or gives pixels uses this order. The head gives aligned depth.
  Use wrist depth when available (section 4).

## The grasp point and the gripper's angles

- Motions drive an arm's **grasp point**. It lies between the fingers, about 0.161 m beyond
  the wrist flange. With the gripper fully open, the fingertips reach about 2.0 cm beyond it,
  so when the gripper points straight down, the fingertips touch the surface below when the
  grasp point is about 2.0 cm above it.
- Orientation is three angles. `pitch`: 0 points level, 90 straight down. `yaw`: the heading of
  the pointing direction, 0 away from the robot (+x), +90 towards the robot's left (+y). `roll`
  turns the fingers about the pointing direction, + clockwise seen from behind the hand: pointing
  level, +roll tips the top of an upright held object to the hand's right (at yaw 0: towards -y).
  Both arms start about level and pointing away, with the grippers open.
- Pointing straight down, `yaw` alone sets how the fingers lie: they close along the line at `yaw`
  degrees from +y, counter-clockwise seen from above (yaw 0: they close along y; yaw 90: along x).
  Within 10 degrees of straight down, results print the angles this way: heading as `yaw`, `roll` 0.
- An open, empty gripper is symmetric: pointing about straight down (pitch 85 or more) with `roll`
  left out, a move may arrive at yaw + 180 instead, the same grasp. Its result then says so and
  gives the new yaw, which later motions keep (the wrist camera then sees upside down). Otherwise
  the hand turns to exactly the angles asked.
- Angles you leave out of a motion keep the ones you last asked for (after `home()`, the start
  pose's), not where a contact or a reach limit left the hand.

## Forward reach

For objects on the table, usually try grasping straight down from above (pitch 90) first.
If the object is out of reach pointing down, tilt the hand.

The left arm roughly mirrors the right. For each grasp point z in `base_Link`, the values
give the approximate farthest x (in metres) each arm can reach directly ahead of its shoulder from Prepare.
Some closer positions may be out of reach. Roll is 0, and yaw is 0 unless shown otherwise.

| Pointing | z = -0.445 m | z = -0.345 m | z = -0.245 m |
|---|---|---|---|
| **Straight down (pitch 90, yaw 180)** | **0.56** | **0.59** | **0.55** |
| Pitch 45 | 0.67 | 0.72 | 0.76 |
| Pitch 30 | 0.67 | 0.73 | 0.77 |
| Level (pitch 0) | 0.60 | 0.70 | 0.76 |

Across, pointing straight down (yaw 180) at z = -0.445 m, the right arm reaches roughly
from y = -0.72 to 0 at x = 0.15, from y = -0.66 to 0.15 at x = 0.30 and from y = -0.52 to 0.10
at x = 0.45. Each arm works best on its own side; things beyond these reaches (far side of the
table) are out of reach pointing down - tilt the hand, or push or hand the object nearer.
`robot.goto(..., dry_run=True)` says whether a pose is reachable without moving anything.
