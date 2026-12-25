# TRON2 workspace observation

Inspect a stationary TRON2 snapshot. The start images are `head`, `left_wrist`, and `right_wrist`.
The head provides aligned RGB-D. Each wrist also provides aligned depth when it is available in the snapshot.

- `robot.look(cams="all")` shows the images. Use a camera name with `grid=True` to inspect its pixels.
- `robot.state()` gives each camera's image and depth timestamps in nanoseconds, depth availability and matched joint angles in radians.
- `robot.to_world(cam, (u, v))` uses the named camera's depth to locate a surface point. Check `Spot.xyz` and `Spot.warning`.
- When SAM3 is available, `robot.measure("object description")` measures an object using head depth. Use `robot.measure(("right_wrist", (u, v)))` to measure the object at a wrist pixel using that wrist's depth. The result's `found` field indicates whether it was measured.

Coordinates returned by measurement are in metres in `base_Link`. +X is forward, +Y is left, and +Z is up.
Image pixels are (x, y) from the top left. Describe what the images and depth support. If an object or position is uncertain, say why.
Call `finish` with a concise report.
