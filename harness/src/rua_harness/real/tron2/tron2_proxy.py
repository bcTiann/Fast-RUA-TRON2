"""TRON2 cell API. Loaded inside the isolated Fast-RUA worker only."""

from rua_harness.robot.proxy import Robot as HarnessRobot


class Robot(HarnessRobot):
    def gripper(self, arm, opening, *, speed=50, force=50):
        """Set opening (0..1 or open/close) and independent OEM integer settings (0..100)."""
        return self._call("gripper", (arm, opening), {"speed": speed, "force": force})
