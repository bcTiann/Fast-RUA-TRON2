# 4. Seeing and measuring

The head gives colour and depth. Both wrists give colour and can also have depth in the current snapshot. An outline's pixels, with their depth, are points on the surface the camera sees. Only the surfaces the cameras see are measured.

A good order of work:
1. **Look.** `robot.look('all', tile=True)` puts the three cameras side by side in one picture.
   `robot.look('head', grid=True)` draws a pixel grid. To read a pixel you will point at, enlarge the region around it:
   `robot.look('head', crop=(x0, y0, x1, y1), zoom=3)`; the labels on an enlarged picture are still
   full-picture pixels, so pass what you read as it is.
2. **Find.** `robot.find('head', 'red cup')` returns candidate masks, best first. The words find by
   appearance: "left", "second" or "nearest" do not pick an instance - choose among the masks by
   their centroids, or point at the one you mean: `robot.find('head', at=(412, 233))`.
   Points (`labels` 1 on it, 0 not on it) or a `box` separate touching objects. Check outlines
   with `robot.look('head', masks=[m1, m2])` before acting on them. A click can outline only part
   of a long object (a handle): `robot.find(cam, at=(x, y))` lists the outlines SAM3 offers there -
   measure the Mask that covers all of it.
3. **Measure.** For an initial head view use `thing = robot.measure('red cup')`. Check `thing.found` before reading `thing.center`. **On TRON2, a text query without cams searches the head only**, even after a wrist look. With a prior Thing, auto normally reuses its previous views.
   When the object is still there and the right wrist has a clear close view with depth, use `near = robot.measure(thing, cams=['head','right_wrist'])`. Substitute the left wrist when appropriate. If one view is blocked, the outlines disagree or wrist depth availability is uncertain, `near = robot.measure(thing, cams='all')` requests all available depth views. Read `near.views` even when there is no warning. A requested camera may not contribute. Compare the masks with the pictures. If two instances have merged, measure the intended one by Mask or pixel.
4. **Measure again from close by** when it matters: before a grasp, and whenever the Thing says it
   was seen by one camera only. Seen from one side, the far half of an object is hidden, so its
   centre comes out toward the camera by up to half its depth and its footprint is too short.
   Get a close view showing the whole feature. This is a camera target, not a TCP target: the camera is offset from the grasp point. Check with `robot.camera('right_wrist')` and `robot.to_pixel(xyz, cam='right_wrist')`, using the wrist that sees it. If the object was moved, start a fresh query. For a known pixel on a visible part use e.g. `robot.measure(('right_wrist', (u, v)))` with wrist depth.
5. **Check before committing** a motion near objects: draw the target -
   `robot.look('head', marks=[('world', xyz, 'target')])` - or ask `robot.to_pixel(xyz, cam)`.
   Mark the contact in both the head and the visible wrist, e.g. `robot.look(['head','right_wrist'], marks=[('world', xyz, 'contact')])`. Inspect the next pictures. If the mark lands on a neighbour, bare table or an occluder, discard the XYZ and remeasure. Changing pitch or yaw cannot fix a wrong point.

Good to know:
- Before either arm moves, measure each object the task involves while visible, including the destination. What a gripper holds hides what lies under it from that arm's wrist camera: measure where a held object will go before the grasp, or with the other arm's wrist camera.
- Read the ⚠ and notes of every Thing before using it: few depth points, one view, other matches.
  Shiny, dark or transparent surfaces can give holes in the depth picture.
- A mask is the best match for the words, not proof of identity: a low score, an odd place, a size
  unlike the object's or a centroid far from where the object was means it found something else.
- The robot's own pixels are not removed here. Compare the outline, dimensions and orientation with the last clear view. If a long object suddenly measures much shorter or its yaw swings when the hand covers it, check for a partial mask before using the new centre or yaw. Reacquire a view that shows both ends. Do not average incompatible estimates.
- Use to_world's measured-depth route first. If it returns xyz=None, obtain a new view, use an explicitly known horizontal plane with z, or triangulate the same visible point with pair=(cam2,xy2). Never assume missing depth means the point lies on the table. Check Spot.warning and mm_per_px: transparency, reflections, occlusion and mixed depth at boundaries can make a point unreliable. A single surface point does not establish the object's full size or hidden shape.
- Measure local support height at several clear, nearby surface pixels. `thing.on_z` is the lowest visible extent, not a table fit. With `z=`, the result is the ray intersection with the plane you supplied. It cannot verify that height. Check `.source`, and for a stationary point triangulated from two views check `.gap_mm` and `.angle_deg`.
- Each look captures anew. Other vision calls share the latest frame until the first one after motion or a claw command. Use one multi-camera look for a simultaneous comparison. Masks and pixel marks belong to their original images. After a change get new ones. Stored masks drawn on a new image can be stale. `robot.measure(thing)` can search near the old location. If the object moved, use a fresh text or pixel query in an uncropped view. Old pictures eventually leave the conversation.
