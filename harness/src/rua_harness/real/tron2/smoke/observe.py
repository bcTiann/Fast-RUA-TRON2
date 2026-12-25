"""Scripted verification of TRON2 cameras, joints, and optional SAM3."""

state = robot.state()
print(state["head"]["joint_angles_rad"])
print(robot.look("all"))

# %%
if state.get("sam3_available"):
    basket = robot.measure("blue plastic basket")
    print(basket)
    if basket.found:
        print(robot.look("head", masks=basket))
