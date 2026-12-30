"""TRON2 model interface for the fixed start frame. No simulator imports."""

from rua_harness.benches.robocasa.proxy import Robot as Casa
from rua_harness.real.tron2.chapter_proxy import Robot as DualArm
from rua_harness.real.tron2.chapter_proxy import _State


class MobileState(_State):
    def __init__(self, data):
        super().__init__(data)
        self.base, self.heading = tuple(data["base"]), data["heading"]

    def __repr__(self):
        return f"{super().__repr__()}\nBase at ({self.base[0]:.3f}, {self.base[1]:.3f}) heading {self.heading:.1f}"

    __str__ = __repr__


class Robot(DualArm):
    drive = Casa.drive

    def state(self):
        return MobileState(self._call("state", (), {}))
