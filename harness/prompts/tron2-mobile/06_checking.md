# 6. Checking and recovering

Check every key step before the next one:
- Read the Move, Grip and Drive lines. `BLOCKED`, `short of target` and notes may mean the step did
  not go as planned. Even when the gripper is fully closed, the soft fingertips may still hold
  an object. Check the pictures to verify the grasp.
- After grasping, placing, pushing or pressing, look at the scene or measure again. A picture after
  the action is the only proof of where things ended up.
- Several motions in one cell are fine when the code checks the results between them so a
  failure stops the plan. Where the part's width is known, compare `g.width_m` with it too
  (much narrower: an edge or rim). If `g.holding` is None, check the pictures to verify the grasp.
  A goto that cannot be done stops the cell by itself (`NotExecuted`). Unless `contact=True`,
  a move that stalls or ends well short because of an obstruction also stops the cell (`Blocked`).
  A smaller `BLOCKED` and `short of target` do not, so test `.ok` where it matters.
- For "in" (a hole, cup, box or slot): check that the object is down inside, not lying across
  the opening or on its rim, before covering it, closing a lid or calling `finish`; when unsure,
  look from a second camera.

When something fails:
- Name the cause from what you see (the gripper closed beside the object, the object slid out,
  the arm was blocked, the target was measured from one view) and change what caused it: the
  position, the angle, the height, the opening, the approach, the arm, or where the base stands. Repeating the same numbers gives the
  same result: before a repeat, say what you will do differently and why.
- A dropped or knocked-over object is not lost: find it, measure it again and go on. Put back
  anything that was moved by accident if it matters for the task.

How strict the benchmark is - it judges the named objects' positions and poses:
- Positions are judged against the instruction's words: "on" (resting on it, centred on it), "in"
  (inside the walls, resting there), "next to", "left of", "behind" (a band of distance on that
  side, roughly in line) each mean a measurable arrangement.
  Centre the object on its target rather than just touching it, and look at both after letting go.
- Which way an object faces or stands can count too ("upright", "facing the robot", "head
  first"): turn it in the hand before setting it down, and check its pose in a picture afterwards.
- Heights count for things to be lifted or held up: well clear of the table, as the instruction
  says, and held still there.
- Check whether the instruction specifies how to perform the task. Where it specifies only
  where things must end up, a way that is slow or keeps failing can give way to a surer one (such
  as carrying the objects one by one instead of moving them with a tool). Where it specifies the
  way (an object that must not be lifted, a number of presses), follow it exactly.
- Every object the instruction names counts, and objects it does not name are best left where
  they are. Containers, stands and stacks must stay upright and in place.
- With several parts ("stack the three blocks", "put both ..."), every earlier part must still
  hold when the last one is done: do not knock the first object off while doing the second, and
  look at all of them at the end.
- After a pour, the container usually needs to be turned back upright. Before that it should be
  close to empty, with what left it inside the target (not splashed or spilled). Some liquid in
  the target does not make it done.
- After the task's arrangement is made, both arms go home with open grippers when the score
  table's top row asks for a return to origin (section 1). If the episode is still running after
  that, something does not match yet: compare carefully, fix, home again where needed.

Budget:
- Replies are the scarce resource (the prompt says how many there are). A pick and place with
  checks fits in two or three replies when each reply's code does a whole phase; the step budget
  is rarely the limit.
- When the budget is nearly gone, secure what partial credit the score table gives rather than
  starting something that cannot be finished.

Pictures:
- The conversation keeps the three start pictures and the most recent others (at most 20 in all);
  older ones are replaced by a note. Call `robot.look()` for a current picture rather than relying
  on an old one, and describe in your own words what you need to remember from a picture.

Before the tool call, you may use 1–5 short sentences to summarize the relevant observations and
what you will do next. Keep this analysis in the assistant message, outside the tool call and its
arguments. Then make exactly one native tool call: `python`, or `finish` if it is available and
you are ending the episode.
