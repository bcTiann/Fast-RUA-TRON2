# 4. Seeing and measuring

Every camera gives a colour and a depth picture. An outline's pixels, with their depth, are points
on the surface the camera sees, so a measurement needs no guessing of heights - but only the
surfaces the cameras see are measured.

A good order of work:
1. **Look.** `robot.look('all', tile=True)` puts the three cameras side by side in one picture.
   `robot.look('head', grid=True)` draws a pixel grid. To read a pixel you will point at, enlarge
   the region around it: `robot.look('head', crop=(x0, y0, x1, y1), zoom=3)`. Pixels read there are
   about twice as precise as from the whole picture (around 1 pixel; the grid does not help); the
   labels on an enlarged picture are still full-picture pixels, so pass what you read as it is.
2. **Find.** `robot.find('head', 'red cup')` returns every instance, best first. The words find by
   appearance: "left", "second" or "nearest" do not pick an instance - choose among the masks by
   their centroids, or point at the one you mean: `robot.find('head', at=(412, 233))`.
   Points (`labels` 1 on it, 0 not on it) or a `box` separate touching objects. Check outlines
   with `robot.look('head', masks=[m1, m2])` before acting on them. A click can outline only part
   of a long object (a handle): `robot.find(cam, at=(x, y))` lists the outlines SAM3 offers there -
   measure the Mask that covers all of it.
3. **Measure.** `robot.measure('red cup')` outlines it in every camera that sees it and merges their
   points; `robot.measure(mask)` (or `('head', (x, y))`) starts from one outline and finds the same
   object in the other cameras. Words measure the best match and list the other matches with their
   positions: measure the one you mean by a Mask or a pixel. Before either arm moves, measure each
   object the task involves: it is free, nothing is covered yet, and one later hover can then
   serve several of them.
4. **Measure again from close by** when it matters: before a grasp, before placing on a round,
   hollow or tall object, wherever a few millimetres matter (a slot, a stack, a small button),
   and whenever the Thing says it was seen by one camera only. Seen from one side, the far half
   of an object is hidden, so its centre comes out toward the camera by up to half its depth and
   its footprint is too short. Hover a hand over it pointing straight down, the grasp point 10-15
   cm above the object's top (its wrist camera is then about 25-30 cm above it, looking down at
   it), and `robot.measure(thing)`: the wrist view shows its top and outline. For something tall
   seen from the side, point the hand at it level from 20-30 cm away instead. A Thing that needs
   the view gives the exact command in its warning when a suitable pose is found - one this arm
   reaches and that keeps the object in the head camera's view (an arm right over an object near
   the robot hides it from the head camera); for a big object (a box, a tray) it is farther, so
   that all of its top fits in the wrist picture. Closer or tilted views do worse: the object
   gets cut off or skewed. A Thing measured from a hover needs no second hover unless something
   moved it, and an object you set down lies about where you released it (shifted by where it
   hung in the gripper): aim there and check with a picture. A low object you will grip from
   above (a ring, a coin, a lid lying flat) needs no hover: the pick-up's first pose (section 5)
   holds a wrist camera over it, and measuring there is as good - unless that measure still
   warns: then take the hover it gives.
5. **Check before committing** a motion near objects: draw the target -
   `robot.look('head', marks=[('world', xyz, 'target')])` - or ask `robot.to_pixel(xyz, cam)`.

Good to know:
- Everything reads the CURRENT pictures. After anything moved, positions from before are stale:
  `robot.measure(thing)` re-finds the object near where it was and measures it again.
- All three cameras ride on the base: after a drive they show the scene from the new
  place, and what was in view may be out of it. Positions stay in the start frame, so a Thing
  measured before the drive keeps its coordinates as long as nothing moved it.
- At the start the wrist cameras look forward along the table: they do not see what is close to
  the robot or under a gripper. An arm over the table hides from the head camera what is behind
  and under it; lift it and move it aside before measuring there.
- A held object measures badly; work out where it is from the gripper. What a gripper holds hides
  what lies under it from that arm's wrist camera: measure where a held object will go before the
  grasp, or with the other arm's wrist camera.
- Read the ⚠ and notes of every Thing before using it: few depth points, one view, other matches.
  Shiny, dark or transparent surfaces can give holes in the depth picture. When step 4 calls for
  another view, go to the pose it gives, then measure again.
  `partly hidden ... move the left arm out of the way`: the arm covers part of it in a picture.
  `... only part of it: it may stand 150 mm tall at (x, y) ... not lie low`: a standing object
  may have been read as a low one - measure it again from the pose it gives before grasping it or
  placing on it. `the cameras agree only roughly`: the outlines may belong to different objects -
  check with `robot.look('all', masks=[thing], tile=True)`.
- `on` / `on_z` estimate what an object rests on and at what height: `table`, `Thing#2`
  (stacked), `held by left`. Check with a picture whether the gripper still holds it. Hollow
  objects (bowls, cups) give their rim as `top`; `round` marks a round footprint.
- A mask is the best match for the words, not proof of identity: a low score, an odd place or a
  size that does not fit means it found something else. Scenes often hold several objects of a
  kind (blocks of different colours, two bottles, several cups): check with
  `robot.look(cam, masks=[...])` that the outline is the one the instruction means. Left and right
  in the instructions are the robot's: left is +y, the left side of the head picture at the start; where the
  instruction picks an object by a relation ("the bottle on the left"), work it out from the
  measured positions.
- `robot.to_world(cam, (x, y))` gives the surface point under a pixel from the depth picture:
  handy for the edge of something, a handle, a spot on the table or inside a container.
  `mm per pixel` is how far a one-pixel slip moves the point; near an edge the depth may belong
  to what lies behind. With `z=table_z` it is where the pixel's ray meets the table plane, where
  `table_z` is the measured table height in metres. With `pair=(cam2, (x2, y2))` - the same point
  seen in a second camera - it triangulates and reports how far apart the two rays pass: more
  than about 5 mm means the two pixels are not the same point.
- `robot.image(cam)` gives the raw picture for your own analysis (colours, cv2).
