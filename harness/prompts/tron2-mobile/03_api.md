# 3. The `robot` API

Cameras are named 'head', 'left_wrist' and 'right_wrist' ('left' and 'right' work too). Arms are
'left' and 'right'.

Motion - uses steps; each call returns when the motion is done:

| call | what it does | returns |
|---|---|---|
| `robot.goto(arm, xyz, pitch=, yaw=, roll=, grip=, path='auto')` | moves the grasp point to `xyz` with those angles (`path`: 'auto' a straight line, else a joint swing close to it; 'line'; 'swing' any curve); `grip` ('open', 'close' or 0..1) starts as the move starts: open on the approach with it, but let go of a held object with `gripper` once there | Move |
| `robot.goto(arm, by=(dx, dy, dz))` | moves relative to where it is (with `xyz` too: relative to `xyz`) | Move |
| `robot.goto(..., dry_run=True)` | only checks: reachable or not, path, steps, and whether it comes next to the other arm; nothing moves | Move |
| `robot.goto(..., contact=True)` | for a press, push or insertion meant to meet resistance: it is not stopped early and does not raise `Blocked` | Move |
| `robot.goto(..., gentle=True)` | no faster middle on long moves, for loads that slip or swing when moved fast (tall, top-heavy, hanging or loosely held) | Move |
| `robot.gripper(arm, opening, *, speed=50, force=50)` | 'open', 'close' or 0..1 (1 requests full opening, about 7.93 cm between the pad centers). Optional speed and gripping force are integers from 0 to 100. Compare pictures before and after a small test lift to verify the grasp. | Grip |
| `robot.home(arm='both')` | lifts (if low) and brings the arm back to its start pose relative to the base; the gripper is left as it is | Homing |
| `robot.wait(n)` | holds everything still for n steps (n <= 200) | Waited |
| `robot.drive(forward, left, turn)` | drives the base from where it is: metres forward and to its left, degrees of turn (+ to the left); both arms ride along, keeping their poses relative to the base | Drive |
| `robot.drive(to=(x, y), heading=)` | drives the base to a floor point and/or heading of the start frame (at most 4 m per call) | Drive |
| `robot.drive(turn=, about=(x, y))` | turns the base by `turn` degrees (+ to the left) about that floor point of the start frame instead of about itself: the base and the hand go round it on circles, the arm keeping its pose relative to the base. With the hand closed on a door's handle and `about` at its hinge, the door swings with them. `dry_run=True`: where the base and the hand would end and which way the hand first goes, nothing moves | Drive |

Seeing and measuring - no steps used:

| call | what it does | returns |
|---|---|---|
| `robot.look(cams='head', grid=, marks=, masks=, crop=, zoom=, tile=)` | attaches the current picture(s) to this call's result (see section 4) | Picture |
| `robot.find(cam, 'red cup')` | outlines every instance the words describe, best first | list of Mask |
| `robot.find(cam, at=(x, y))` | outlines the object under that pixel | list of Mask |
| `robot.find(cam, points=[(x, y), ...], labels=[1, 0, ...])`, `box=(x0, y0, x1, y1)` | outline from several points (1 = on the object, 0 = not on it) or a box | list of Mask |
| `robot.measure(target)` | 3-D position, top, size and grasp angle of one object from the depth pictures; `target` is words, a Mask, `(cam, (x, y))`, a list of Masks of the same object in different cameras, or a Thing measured before | Thing |
| `robot.to_world(cam, (x, y))` | the point seen at a pixel, from the depth picture; `z=` or `pair=(cam2, (x2, y2))` (section 4) | Spot |
| `robot.to_pixel(xyz, cam)` | where a world point appears in a camera's picture now, or None | (x, y) |

Reading - no steps used:

| call | what it gives |
|---|---|
| `robot.task` | instruction, steps used and left, start poses |
| `robot.state()` | both arms: grasp point, angles, gripper, holding, distance from the start pose; base position and heading; steps. One arm: `robot.state().left` - `.at`, `.angles`, `.gripper`, `.holding`. Base: `robot.state().base`, `robot.state().heading` |
| `robot.image(cam)` | the current picture as an RGB numpy array (480, 640, 3) |
| `robot.camera(cam)` | a camera's focal length, centre and pose now |
| `robot.things` | every object measured so far (the latest measurement of each) |

Results print as one line or a few, with problems first. Their fields can be used in code:

```
Move left: at (0.400, 0.092, -0.345) pitch 90 yaw 180 roll 0  ±1 mm 0°  14 steps (line)  [986 steps left]
```
`.ok` (reached and not blocked), `.reached`, `.blocked`, `.lag_mm` (how far it ended behind its
command), `.at`, `.angles`, `.steps`. A pose that cannot be reached raises `NotExecuted` (`Move left: NOT
executed` with the reason and `reachable instead: ...`). Nothing moved, and the rest of the cell does
not run. `BLOCKED` means the arm stopped short of the target. Unless `contact=True`, a move that stalls
against something stops early (`stopped after k of n actions`). A stall or a move that ends well short
because of an obstruction raises `Blocked` with the Move, so the rest of the cell does not run and you
can look. Check the pictures to see whether anything slipped out.
A note says when the planned path goes into a Thing measured so far, below its top, and when the
gripper width changes by more than 3 mm during a carry.

```
Grip right: opening 0.50 (grasp unverified)  6 steps  [980 steps left]
```
`.holding` (False for a full-open request, None otherwise), `.width_m` (estimated gap in metres),
`.opening` (measured opening). None means the grasp is unverified. The soft tips may hold even at
zero opening. If an open stops well short, a note says so. Look to see whether the object is still
between the fingers. If a descent stops short, use the picture and `.lag_mm` to decide whether to close.

```
Drive: base at (0.400, 0.000) heading 0  31 steps  [799 steps left]
```
`.reached`, `.blocked`, `.at` (x, y), `.heading`.

```
Thing#3 'red cup'  center (0.640, -0.105, -0.445)  top -0.409  size 0.071×0.069×0.071 round  grip_yaw any  on z -0.480  2 views (head, left_wrist)
```
`.center` (x, y, z: the middle of what the cameras see of it), `.top` (its highest point), `.size`
(length, width, height), `.grip_yaw` (the yaw that closes down-pointing fingers across its narrow
side; None when round: any yaw), `.on_z` (the height of its lowest visible point - about the surface
it stands on; `.on` is the same as text), `.views`, `.masks`. A warning comes first when there is
one, notes follow. When the object is not found it prints `NOT FOUND` with the reason, and `.center`
raises NotFound.

```
Mask#7 head 'red cup' score 0.91  centroid (412, 233)  box (391, 210)-(433, 258)  1520 px
Spot (0.640, -0.105, -0.409) from head (412, 220) on the depth picture  (~1.6 mm per pixel)
```

Errors are Python exceptions with a message saying what to change: `ValueError` (bad or impossible
arguments; nothing happened), `NotExecuted` (a goto that cannot be done; nothing moved), `Blocked`
(a goto that ran and was stopped, with the Move), `NotFound`, `RobotError`
(`NotExecuted` and `Blocked` are ones); the names are defined in the session. Catch them
in code when you have a plan B, or check a doubtful pose first with `dry_run=True`, which reports
instead of raising.
