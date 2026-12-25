### Top-down yaw from OpenPI Prepare (Studio samples)

Prefer pitch 90° and roll 0° for objects lying flat. Use `yaw=thing.grip_yaw` for short-axis closure when reliable. Only while choosing a standoff in clear space, if blocked, check the equivalent yaw 180° away unless finger exchange was already tried. For example, 0° and −180° both close along Y. Studio found no IK at 0° but a direct joint path at −180° at all 24 sampled positions for each offset.

Samples used X = 0.35/0.40/0.45 m, same-side |Y| = 0.05/0.10/0.15/0.20 m, 35 mm above the fitted table, both claws 94% open. For both +30 and +42 mm, Studio found paths for all 12 closing axes sampled every 15° at each point, sometimes via detours.

Check `dry_run=True` from measured joints. Studio paths do not guarantee a single MoveJ. Inspect `Move.alternatives` or preview an intermediate pose before changing pitch. If tilting, consider 75° first and recheck the approach and both pads. Recheck from measured joints after moving.
