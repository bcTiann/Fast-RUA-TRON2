# 5. Moving and handling objects

How motions run:
- `goto` moves the grasp point in a straight line when it can (`path='line'` insists on it).
  Otherwise it swings the joints, but only when the grasp point stays within about 3 cm of that
  line; a wider curve can sweep through objects, so that move is not executed and the result says
  how far off it would go: go via a waypoint (each leg a straight line), or pass `path='swing'`
  to accept the curve - only where nothing stands near it: a swing beside an object shoves it.
  Near objects, use straight lines; to cross the table, lift first.
- A pose that cannot be reached is not executed: the result says why and what is reachable
  instead (another pitch, another height, the other arm). Change the plan rather than resending
  the same numbers. A pose within 2 cm and 8 degrees of reach is accepted with a note.
- `BLOCKED` means the arm is pressing on something - an object, the table or the other arm. Look
  before going on: something may have been pushed or knocked over. A move that stalls, or ends
  BLOCKED far short, raises `Blocked`, which skips the rest of the cell. Where touching is the
  point - a press, a push, an insertion, a lever - pass `contact=True`: the move runs to its end
  and raises nothing, so check its `.blocked` and `.at` yourself.
  If a descent stops short, use the picture and `.lag_mm` to decide whether to close.
- Only one arm moves at a time; the other holds its pose, and a closed gripper keeps squeezing.
- Steps are plentiful, replies are not. Every Move, Grip, Drive and Homing prints what it used and
  what is left. Let one cell carry a whole phase - approach, grasp, check, lift, carry, place,
  check - with tests in the code between the motions (section 6).

The base:
- Stand where the arm reaches what you work on with room to spare: `dry_run=True` on the poses you
  will need tells you before you commit. Facing the work is better than reaching sideways.
- The arm keeps its pose relative to the base while it drives, and a held object comes along.
  Before a drive, bring both arms in (`robot.home()`, or lifted and close to the base) so they do not
  sweep into the counter or a door.
- Counters, open doors and walls stop the base (`BLOCKED`): drive in short legs around them and
  look after each. A small `forward`/`left` correction costs few steps. A Drive that says the base
  was held off its path touched something: its rear, the long part, is the usual culprit. In a
  corner between counters, first move away from the side counter, then turn.
- A turn of the base turns the yaw the arm keeps along with it.
- With the fingers on a door's handle, drive only round its hinge (`about=`, see section 3): a
  plain drive moves the base straight while the door turns about its hinge, and the grip comes
  off. A plain drive pulls only what moves the same way (a drawer straight out).

The gripper:
- A full-open request (1) typically gives a measured opening of 0.94 when empty, about 7.93 cm
  between the pad centers. Estimate the gap from the measured opening (0.5 → 4.25 cm,
  0.6 → 5.11 cm, 0.8 → 6.80 cm). You can set a partial opening and specify
  `speed` and `force` independently (integers from 0 to 100).
- It is position-controlled: `'close'` squeezes whatever is between the pads and keeps squeezing
  while the arm and the base move. An opening wider than the object does not hold it. Carry things closed.
- After closing, `holding` None does not mean you missed. The soft fingertips can hold an object
  even at zero opening. Check the pictures before and after a small test lift. If the object rose
  with the gripper and came off its support, you have it.
- If the fingers stay about fully open right after a BLOCKED descent, the fingertips may be
  resting on top of the object. Grip lower from the side, by a narrower part, or another way.
- If you see that what you held slipped out while lifting or carrying it, look where it went,
  and grip it another way the next time - a grasp that slipped once slips again.
  Carry loads that swing or slip (tall, top-heavy, hanging, loosely held) with
  `gentle=True`: a few steps more, no fast middle.
- Letting go: `robot.gripper(arm, 'open')` opens fully. After a placement leave the gripper fully
  open, not part-open (section 1).

Picking something up from above:
1. Go 8-10 cm above it pointing down with `yaw=thing.grip_yaw`, opening the gripper on the way
   (`grip=`, a gap at least 2 cm wider than the object, or fully open if that is not possible
   - cheaper than a separate gripper call), and measure it again from there.
2. Descend in a straight line to the grasp height (from the new measurement): 1.5-2 cm below its
   top, but no lower than 1.5 cm above the surface it stands on. Lower is better for a firm grip
   as long as the fingers stay off the table.
3. Close, check the Grip line, lift straight up 8-10 cm, and confirm with a picture or
   `robot.measure(thing)` that the object came up with the gripper.

Other grasps:
- Tall or thin things (bottles, standing tools) are steadier gripped from the side, if they fit
  between the open fingers (about 7.93 cm) at that height: level or tilted pitch, grasp point at
  half to two thirds of the height, approaching along the pointing direction from about 10 cm
  away - or, when other objects stand near that approach, come down onto it: the hand level and
  pointing at it, first 3-5 cm higher than its top, then a straight descent that brings one open
  finger down each side of it.
- Long things: grip across the long side (`grip_yaw` gives that) at the balance point - the middle
  of an even rod, nearer the heavy end of a tool with a head, blade or metal part - on a part that
  fills the fingers. Held by a thin end far from its weight, it turns and slips out; after a slip,
  grip nearer the heavy end.
- Hollow things (cups, bowls) can be gripped by the wall when there is room inside: one finger
  inside, one outside, the grasp point about 1.5-2 cm below the rim (a shallower pinch slips).
  A wall-held object pivots and hangs below the grasp point: carry it beside or behind the
  direction of travel, not ahead, and grip the body across instead when it fits the opening and
  how it sits after release matters.
- Something too big for one hand takes both hands, one on each side, lifted together in small
  steps: move one arm a few centimetres, then the other, and check after each pair that it stays
  level and held.

Putting down:
- Carry high enough to clear everything on the way (lift, move across, then descend), and work
  the height out: the highest top under the path (box walls, standing or placed objects) plus how
  far the load hangs below the grasp point, plus 2-3 cm - a fixed 8-12 cm lift is often less. A
  light object or an empty box that the load brushes slides or tips with no `BLOCKED`: look after
  carrying over or into something.
- Lower in a straight line until the object's bottom is about 1 cm above the surface it goes
  on, open, then lift straight up before moving sideways. Dropping from higher makes things
  bounce, roll or tip; pressing it down drags it out of place.
- A put-down that ends `BLOCKED` short has met something (test `.blocked` in code before the
  open). From `.at`, work out where the object's bottom is: within about 1 cm of the surface it
  goes on, it has landed - open. Higher (on a rim, an edge, a peg), keep the grip - opening there
  drops it - lift 1-2 cm, shift a centimetre or two and lower again.
- Where the task leaves the spot to you, put things down touching nothing and about 5 cm from
  anything still to be picked up. Allow more room beside tall objects. The open fingers extend
  about 5 cm to either side at the grasp point and up to 6.65 cm near the finger base, and can
  shove nearby objects.
- Onto or into another object (a pad, a plate, a basket, a stand): over its centre, measured from
  close by just before. A held object hangs where the fingers hold it, so place by the object, not
  by the gripper: if you held it off-centre, shift the target by the same amount.
- Stacking: aim at the lower object's centre - where you released it, if you placed it yourself
  (measuring a stack again can merge the outlines).
- Re-tilting a held object by 20 degrees or more shifts it in the fingers: when the place needs a
  tilt, grasp at that tilt.
- A held object turns with the hand: released, it faces as it did when grasped, turned by the
  release yaw minus the grasp yaw. When how it ends up facing matters (writing, a symbol, an arrow,
  a handle), choose the grasp yaw from the heading you need before picking it up; after the
  release, check a zoomed picture before doubting that choice.
- Thin flat things (tiles, cards, discs) flip easily: carry them with `gentle=True`, release them
  about 1 cm above the surface, and do not push them.
- Into an opening narrower than the object's long side (a cup, hole, slot or holder) it goes in
  end-first: tilt the hand so that the long side points down before the last descent, and lower
  it until its lower end is 2-4 cm inside (less where the bottom is nearer; do not press) before
  opening - let go at the rim and it often tips out. Released level, it bridges the opening.
- Standing up a long thing gripped lying flat: it is upright when the pitch is 90 less than at the
  grasp (level after a grasp from straight above, -30 after one at 60), and the end that lay toward
  the grasp's yaw heading (yaw 0: forward at the start) comes up.
  After a straight-down grasp with roll 0, setting pitch to 0 and roll to 180 brings the other end up.
  When one end must be on top, choose the grasp for it, and check a wrist picture before lowering
  it in.

Pushing, pressing, turning:
- Push with the gripper closed, its lowest point 1-2 cm above the table, in a straight line, a
  few centimetres at a time, with `contact=True`; check after each push. Pushing high tips tall,
  narrow objects over; squat or wide ones slide.
- An object that must not be lifted can often still be gripped low and slid, turning the wrist on
  the way, every held move level: one held slide moves and turns it where pushes take many tries.
- Press (buttons, keys): close the gripper, point down above the centre, go straight down with
  `contact=True` until the fingertips are about 1 cm below where they touch the top (deeper can
  pry the closed fingers apart and fling the arm), then straight back up at least 3 cm. A press
  counts when the button travels far enough down and comes back up. Count every press: some
  tasks fail on one press too many.
- To turn a held object, change yaw (or roll) with the arm high above everything. The wrist's
  range of motion depends on the current arm pose. `dry_run=True` shows whether a turn is
  possible before you commit.
- Pouring from a held container: its opening is the distance from the grasp point to the opening
  along the container's axis, and moves as `roll` tilts it. Put the opening 3-5 cm above the
  target's rim, with the lip it pours over a little short of the target's centre: tilted past
  level, that lip is a few centimetres beyond the grasp point toward the tilt, so the grasp point
  goes that much farther back (from higher, the stream overshoots the far side or splashes).
  Tilt in stages to well past level
  (130-150), and hold each stage until the flow stops (`robot.wait`); a fast
  or deep tilt in one move spills, and a spill cannot be undone. Empty it in one pass:
  a second round costs as much as the first. Turn it back upright over the target before moving
  away, and put it down on a free spot.
- Things that move by themselves (a conveyor, a falling or rolling object): `robot.wait(n)` lets
  the time pass without moving the arms.

The two arms:
- Each arm reaches its own side best. For something in the middle, check both with `dry_run`.
  An instruction that names the arm to use means that arm.
- Choose the arm for the whole pick-and-place: before picking something up, dry-run the put-down
  pose with the arm you will pick with (a tilted pitch, 30-60, or a level hand reaches farther
  than straight down). A hand-over costs more steps than a direct place and often fails.
- When the arm that holds it cannot reach the place, change arms through a still object rather
  than in the air: put it back where it came from, or - if it lies still and can be gripped again
  as it lies - set it on a clear spot both arms reach, move that hand up and away, and pick it up
  there with the other arm. Thin or standing things set down loose often end up lying flat.
- Keep the arm that is not working clear of the other arm's path, the camera views you need and
  the objects: lifted and toward its own side is enough.
- A hand-over in the air (for what cannot be set down): one arm holds the object still and high; the other grips a free part of it; the
  first then opens and backs away along its pointing direction. Open the first only in a later
  cell, after checking the second gripper's measured width and the latest pictures to confirm
  the object is between its fingers and the width fits the part it gripped. If it closed empty
  or on the wrong part, the object falls.
