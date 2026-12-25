# 5. Moving and handling objects

The two arms:
- Each arm reaches its own side best. For something in the middle, check both with `dry_run` in MoveJ mode. An instruction that names the arm to use means that arm.
- Choose the arm for the whole pick-and-place. Check the grasp, lift and put-down pose with that arm before picking up. A MoveJ preview starts at the measured pose, so it cannot verify a later leg of the carry.
- When the arm that holds it cannot reach the place, change arms through a still object rather
  than in the air: put it back where it came from, or - if it lies still and can be gripped again
  as it lies - set it on a clear spot both arms reach, move that hand up and away, and pick it up
  there with the other arm. Thin or standing things set down loose often end up lying flat.
- Keep the arm that is not working clear of the other arm's path, the camera views you need and the objects. If it is in the way, a short lift and retreat toward its own side is usually enough. Only one arm moves at a time.

**Check the whole approach.** An IK alternative only addresses reach. Keep the short-axis alignment when possible. For a tilt, check that the approach and both finger contacts still fit. Check the standoff separately. Moving the same XYZ target up or down can change the entire joint solution. If swept clearance is uncertain, stop and report it. Do not rely on a dry run to clear the table, its edge, the payload or surrounding objects.

Picking something up from above:
1. Open separately, check the gap against the width of the part to be gripped, and approach from clear space. For a reliable non-round measurement start with `pitch=90, yaw=thing.grip_yaw, roll=0`. This already gives short-axis closure. Do not add 90°. Zero is a valid yaw. If yaw is None, choose by clearance. Remeasure from close by as in section 4.
2. Descend in observable stages. Keep both tips clear on approach and account for the lower finger when tilted. Choose the grasp height from the intended contact area and the local support surface. Use the pad and fingertip offsets in section 2 for the actual opening and orientation, accounting for how the tips move during closure. Check the actual arrival and the pads straddling the intended part before closing. MoveJ can curve even for a vertical change of target.
3. Close and look at the head and active wrist. End the cell and inspect the images. If the target appears between the pads and the path is clear, keep the fingers closed and command a small test lift (about 2–3 cm) even at 0% opening. Look again immediately and end the cell before transport or release.

Other grasps:
- Long things: grip across the long side (`grip_yaw` gives that) at the balance point - the middle
  of an even rod, nearer the heavy end of a tool with a head, blade or metal part - on a part that
  fills the fingers. Held by a thin end far from its weight, it turns and slips out; after a slip,
  grip nearer the heavy end.
- Tall or thin things (bottles, cans, standing tools) can be steadier gripped from the side if they fit. Choose a stable section and check room for both fingers and the wrist.
- Hollow things (cups, bowls, baskets) can be gripped by the wall or the rim: one finger inside, one
  outside; a mug also by its handle.
  Check space on both sides. A wall-held object can pivot and hang below the grasp point. Check how it hangs after lifting.

Putting down:
- Carry high enough to clear everything on the way (lift, move across, then descend).
- Work the height out from the highest obstacle along the path plus how far the load hangs below the grasp point, with room to spare. Omit all angles to preserve measured orientation. Turning the tool also turns the load and wrist view.
- Onto or into another object (a pad, a plate, a basket, a stand): over its centre, measured from
  close by just before. A held object hangs where the fingers hold it, so place by the object, not
  by the gripper: if you held it off-centre, shift the target by the same amount.
- Stacking: aim at the lower object's centre - where you released it, if you placed it yourself
  (measuring a stack again can merge the outlines).
- If the hand was 3 cm right of the object centre and the grasp has not shifted or rotated, put the hand 3 cm right of the desired centre. If orientation changes, rotate the offset too. If the load shifts, check the new offset before placing. For a stack, check the lower object is still where you left it.
- For a rigid grasp with a pure turn around world Z, the load turns by the same angle. When how it ends up facing matters (writing, a symbol, an arrow, a handle), choose the grasp from the heading you need before picking it up. Check a zoomed picture after release.
- Into a basket, a bowl, a compartment: release with the object over the middle of the opening and low enough that it ends up inside the walls, below the rim. Compare the object's full length and width with the free opening. A long object released level across a narrower opening bridges it. Check whether one end can enter first, including clearance for the hand and the other end.
- Lower to a stable release height, check arrival and support, then open separately. Dropping from higher makes things bounce, roll or tip. Pressing down can drag them out of place. Confirm separation before withdrawing clear of the rim or stack. Check again after withdrawing.
