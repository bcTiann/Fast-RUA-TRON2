# 6. Checking, recovering and finishing

Check results between actions. If the next decision depends on seeing a picture, end the cell with the look and inspect it next turn.

- **Motion.** Check `move.reached`, errors and notes before closing, lifting or releasing. A short arrival, unexpected resistance, displaced support or uncertain path requires stopping motion and inspecting state and fresh views. Do not force a retry. A non-preview refusal or SDK error cuts the cell short. Later commands did not run. On unknown command outcome or an unsafe scene stop and report the uncertainty.
- **Grasp.** After a lift, compare fresh head and wrist views with the closed grasp before lifting. The paired picture shows before on the left and after on the right. Verify the intended object follows the hand off its support. In the wrist view it should stay with the pads while the background recedes. Use wrist depth on the same visible feature if needed. If occluded or ambiguous, keep still and inspect another view. If it slips, stays down or the wrong item moves, stop lifting. Check support before opening. Never release an unsupported load.

When something fails:
- Name the cause from what you see (the gripper closed beside the object, the object slid out,
  the arm was blocked, the target was measured from one view) and change what caused it: the
  position, the angle, the height, the opening, or the arm. Repeating the same numbers gives the
  same result: before a repeat, say what you will do differently and why.
- Reacquire moved objects from a fresh full view. Do not repeat an unchanged move or release when the scene and feedback have not changed. If different attempts fail without progress, reassess the remaining budget and stop when no verified option remains.

Checking the goal:
- For "in" (a hole, cup, box or slot): check that the object is down inside, not lying across
  the opening or on its rim, before covering it, closing a lid or calling `finish`; when unsure,
  look from a second camera.
- With several parts ("stack the three blocks", "put both ..."), every earlier part must still hold when the last one is done: do not knock the first object off while doing the second, and look at all of them at the end.
- For "on", verify support after release. Check centring when requested. For "next to", "left of" or "behind", compare the objects from a view that resolves the named relation.
- **Completion.** Check every requested relation in fresh pictures, using a second view when unclear. For placement, verify release and stable rest. Recheck prior placements, orientation, supports and nearby items. For a hold or lift, verify the requested clearance and that the target stays with the hand.

Use `finish(status="done", summary="...")` only after verification. Otherwise use `stuck`, `keep_partial` or `no_budget` as appropriate. Report what was achieved, the evidence, and any uncertainty in English. The report is recorded as `agent_report` and `success` remains null.
