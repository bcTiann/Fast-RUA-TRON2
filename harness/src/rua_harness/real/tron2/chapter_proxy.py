"""Model-facing TRON2 extensions, loaded in the isolated Fast-RUA cell."""
from rua_harness.robot.results import ArmStatus, Grip, Status

from .tron2_proxy import Robot as NativeRobot


class _Arm(ArmStatus):
    """Keep the official fields without its rigid-finger holding inference."""

    def __init__(self, side, feedback):
        self.feedback = feedback
        self.width_m = feedback["width_m"]
        self.carry_estimates = feedback["carry_estimates"]
        goal = feedback["requested_opening"]
        super().__init__(arm=side, at=tuple(feedback["tcp_m"]), angles=feedback["pitch_yaw_roll_deg"],
                         gripper=feedback["opening"], goal=goal if goal is not None else feedback["opening"],
                         holding=feedback["holding"], joints=feedback["joints_rad"],
                         home_dist_m=feedback["home_dist_m"], home_turn_deg=feedback["home_turn_deg"])

    def __getitem__(self, key):
        return self.feedback[key]

    def __repr__(self):
        return (f"{self.arm}: grasp point {self.at} angles {self.angles} gripper {self.gripper:.2f} "
                f"holding={self.holding}  {100 * self.home_dist_m:.1f} cm / {self.home_turn_deg:.1f}° from start")

    __str__ = __repr__


class _State(Status):
    def __init__(self, data):
        super().__init__(step=data["step"], step_limit=data.get("step_limit"),
                         arms={side: _Arm(side, data[side]) for side in ("left", "right")})
        self.head = data["head"]
        self.table_z = data["table_z"]

    def __getitem__(self, arm):
        return self.head if arm == "head" else super().__getitem__(arm)

    def __repr__(self):
        if self.step_limit is not None:
            return f"{self.left}\n{self.right}\nTable z={self.table_z} m, step {self.step} of {self.step_limit} ({self.steps_left} left)"
        return f"{self.left}\n{self.right}\nTable z={self.table_z} m, SDK commands={self.step}"

    __str__ = __repr__


class _Grip(Grip):
    def __repr__(self):
        state = "grasp unverified" if self.holding is None else "open requested"
        return (f"Grip {self.arm}: opening {self.opening:.2f} ({state})  {self.steps} steps "
                f"[{self.steps_left} steps left]" + "".join(f"\n  note: {n}" for n in self.notes))

    __str__ = __repr__


class Robot(NativeRobot):
    def gripper(self, arm, opening, *, speed=50, force=50):
        """Command opening 0..1, open or close. Optional OEM speed and force are integers 0..100."""
        grip = super().gripper(arm, opening, speed=speed, force=force)
        return _Grip(**vars(grip)) if getattr(grip, "steps_left", None) is not None else grip

    def state(self):
        """Both arms (.left/.right: at, angles, gripper, holding, width_m, joints), head and table_z."""
        return _State(super().state())

    def goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
             path="auto", dry_run=False, contact=False, gentle=False):
        """Move a grasp point in base_Link metres. Downward yaw 0 closes along Y, yaw 90 along X.
        See task card for modes. On LimX, grip starts after arm acceptance; gentle lengthens
        long moves. contact suppresses estimated Blocked, never controller errors.
        """
        return super().goto(arm, xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip, path=path,
                            dry_run=dry_run, contact=contact, gentle=gentle)

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Use aligned depth at (column, row), intersect a plane z=, or triangulate with pair=."""
        return super().to_world(cam, xy, z=z, pair=pair)

    def home(self, arm="both"):
        """LimX: lift low hands and return selected arm(s) to Prepare without changing opening."""
        return super().home(arm)

    def wait(self, n):
        """LimX: wait 1..200 steps of 0.04 s without commanding motion."""
        return super().wait(n)
