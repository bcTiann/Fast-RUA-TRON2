# 2. The world and the robot

Units are metres and degrees. One frame for everything, the **start frame**: the
robot's place at the start of the episode - origin 5.5 cm below the midpoint
between the shoulders, x forward (the way the base faces at the start), y to its
left, z up. It stays fixed while the base drives; `robot.state()` gives where
the base is now and its heading (0 = facing +x, 90 = facing +y).

- The table is in front of the robot. Use the table height measured in the current scene.
  The shoulder pitch joints are at about (0, +0.092, 0.055) on the left and (0, -0.092, 0.055)
  on the right.

The robot:
- A wheeled base that drives forward, sideways and turns on the spot (`robot.drive`). The arm
  stands on its front part, on a fixed column, and moves with it. Seen from above the base is a
  box reaching 0.06 m ahead of its position (the point `robot.state()` gives), 0.49 m behind it
  and 0.25 m to each side. It turns about a point 0.21 m behind its position, so a turn swings the
  rear sideways: turning left swings the rear corners to the right, turning right to the left.
- Three cameras: **head** sits between and above the arms, looking ahead and down at what is
  in front of the robot (it moves with the base); the arms hide part of its view.
- Each arm carries a wrist camera looking past its fingertips. Pointing straight down with
  yaw 0 and roll 0, the right wrist picture roughly matches the head picture (-y right, +x up)
  and the left wrist picture is turned around (+y right, -x up). At yaw 180 these directions
  reverse. The pictures turn with the hands.
  Pictures are 640 x 480. Every camera also gives a depth picture, so outlines measure in 3-D
  directly (section 4).
- Pixels are (x, y) = (column, row) from the top-left corner. Every tool that takes or gives
  pixels uses this order.
## The grasp point and the gripper's angles

- Motions drive an arm's **grasp point**. It lies between the fingers, about 0.161 m beyond
  the wrist flange. With the gripper fully open, the fingertips reach about 2.0 cm beyond it,
  so when the gripper points straight down, the fingertips touch the surface below when the
  grasp point is about 2.0 cm above it.
- Orientation is three angles. `pitch`: 0 points level, 90 straight down. `yaw`: the heading of
  the pointing direction, 0 along +x (forward at the start), +90 along +y (to the left). `roll`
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
  pose's pitch and yaw; after a turn of the base, turned with it), not where a contact or a reach
  limit left the hand.

## Forward reach

For objects on the table, usually try grasping straight down from above (pitch 90) first.

Reach: each arm reaches from its shoulder, which rides on the base. What it can reach depends on where the base stands: when a target is out of reach, drive the base closer (or turn it to face the target) rather than stretching. `robot.goto(..., dry_run=True)` says whether a pose is reachable from where the base is, without moving anything.
