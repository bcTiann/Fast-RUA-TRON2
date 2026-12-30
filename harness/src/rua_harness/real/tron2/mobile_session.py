"""TRON2 real robot using the fixed episode frame of the mobile Studio adapter."""

import math
from copy import copy
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from rua_harness.benches.arm import planar_pose
from rua_harness.benches.armhost import ArmHost, point_of, vector_of
from rua_harness.benches.pose import shown_angles
from rua_harness.benches.robocasa.host import CasaHost, xy_of
from rua_harness.geometry import wrap_deg
from rua_harness.kernel.host import CallFailed

from . import MOBILE_PROMPT, carry, native_actions
from .mobile_frames import Frames
from .real_session import Tron2RealSession, _BridgeError


class MobileSession(Tron2RealSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._motion_backend != "limx" or self._prompt_version != MOBILE_PROMPT:
            raise ValueError("Mobile TRON2 requires tron2-mobile and limx")
        self.proxy = "rua_harness.real.tron2.mobile_proxy"
        self.frames_at_base = Frames(np.eye(4))
        self._fixed_table = None

    def _sync_base(self, pose):
        try:
            x, y, heading = pose
            f = self.frames_at_base
            f.update(planar_pose(x, y, math.radians(heading)))
        except (TypeError, ValueError, OverflowError) as exc:
            self._stop_episode(_BridgeError(f"Invalid mobile base feedback: {exc}"))
        if self._fixed_table is not None:
            self._table = f.table(self._fixed_table)

    def _read_state(self):
        arms = super()._read_state()
        self._sync_base(self._sdk_state.get("planar"))
        return arms

    def _refresh(self, sam3_url=None):
        super()._refresh(sam3_url)
        f = self.frames_at_base
        # Every fresh view is calibrated in arm-local coordinates, including
        # both wrist cameras. Do not transform the persistent calibration.
        for view in self.observer.views.values():
            view.camera.pose = f.base @ view.camera.pose
        # Height-only guards stay in arm-local coordinates throughout a drive.
        if self._table is None or self._table.radius_m is None:
            self._fixed_table = None
        elif self._fixed_table is None:
            # The tracker freezes its first successful fit. It can be obtained
            # after the first drive when the initial view did not see a table.
            self._fixed_table = replace(
                self._table, center=f.point(self._table.center), normal=tuple(f.base[:3, :3] @ self._table.normal)
            )
        if self._fixed_table is not None:
            self._table = f.table(self._fixed_table)
        self.rec.event(dict(kind="mobile_frame", snapshot=self._snapshots, base=f.base.tolist()))

    def _scene_trace(self, trace):
        if trace is None or trace.centers is None:
            return trace
        t = self.frames_at_base.base
        return replace(
            trace,
            centers=trace.centers @ t[:3, :3].T + t[:3, 3],
            fingertips=trace.fingertips @ t[:3, :3].T + t[:3, 3],
            rotations=None if trace.rotations is None else t[:3, :3] @ trace.rotations,
        )

    def open(self, *args, **kwargs):
        super().open(*args, **kwargs)
        # Use the stock RGB-D host in the episode frame, without fixed-base
        # TRON2 reach hints derived from old viewpoints.
        self.host._measure = ArmHost._measure.__get__(self.host)
        if self.host.scene is not None:
            self.host.scene.bind(
                self.host.views,
                hands={
                    side: (lambda side=side: self.frames_at_base.base @ carry.pose(self._arms[side]))
                    for side in ("left", "right")
                },
            )

    def _grip_result(self, arm, goal, previous, after, steps):
        # DepthScene records the TCP at the instant of grasp/release. Feed it
        # the same frame as the registered hand callbacks and the objects.
        pos = self.frames_at_base.base @ carry.pose(after)
        mapped = replace(
            after,
            grasp_xyz=pos[:3, 3],
            rotation=self.frames_at_base.base[:3, :3] @ after.rotation,
            wxyz=np.roll(Rotation.from_matrix(pos[:3, :3]).as_quat(), 1),
        )
        return super()._grip_result(arm, goal, previous, mapped, steps)

    def _state(self):
        out = super()._state()
        for side in ("left", "right"):
            a = out[side]
            a["tcp_m"] = self.frames_at_base.point(a["tcp_m"])
            a["pitch_yaw_roll_deg"] = shown_angles(self.frames_at_base.base[:3, :3] @ self._arms[side].rotation)
            q = Rotation.from_quat(np.roll(a["quaternion_wxyz"], -1))
            a["quaternion_wxyz"] = np.roll(
                (Rotation.from_matrix(self.frames_at_base.base[:3, :3]) * q).as_quat(), 1
            ).tolist()
        out.update(base=(self.frames_at_base.x, self.frames_at_base.y), heading=self.frames_at_base.heading)
        return out

    def _goto(self, arm, xyz=None, *, by=None, yaw=None, **options):
        f = self.frames_at_base
        p, d = f.goal(None if xyz is None else point_of(xyz), None if by is None else vector_of(by, "by"))
        # WristMemory and _asked stay local. An omitted yaw therefore rides with
        # the actual base, while an explicit yaw is absolute in the start frame.
        angle = None if yaw is None else wrap_deg(float(yaw) - f.heading)
        start = copy(f)
        try:
            move = super()._goto(arm, p, by=d, yaw=angle, **options)
        except CallFailed as exc:
            # The native planner embeds robot-local targets in its diagnostic.
            # Keep the original reason, explicitly identify those coordinates.
            if exc.kind in ("Blocked", "NotExecuted"):
                raise CallFailed(exc.kind, "Planner report in current robot axes: " + exc.text) from exc
            raise
        move.target = start.point(move.target)
        move.target_angles = start.angles(move.target_angles)
        move.at = f.point(move.at)
        move.angles = f.angles(move.angles)
        move.err_mm = 1000 * math.dist(move.target, move.at)
        move.notes = [n for n in move.notes if not n.startswith("Predicted at ")]
        move.alternatives = ["Current robot axes: " + note for note in move.alternatives]
        self.rec.event(
            {
                "kind": "mobile_goto",
                "target": move.target,
                "at": move.at,
                "arm": arm,
                "dry_run": move.dry_run,
            }
        )
        return move

    def _drive(self, **params):
        if not isinstance(params.get("dry_run", False), bool):
            raise TypeError("dry_run must be a boolean")
        if params.get("about") is not None:
            raise CallFailed("NotExecuted", "Continuous hinge following is unavailable")
        self._read_state()
        f = self.frames_at_base
        # Original CasaHost computes both absolute and relative targets and
        # the passive hand prediction. Only the execution backend changes.
        for side in ("left", "right"):
            proprio = {"base": (f.x, f.y, f.yaw), "tcp": f.base @ carry.pose(self._arms[side])}
            host = CasaHost(self, {"start": proprio})
            prediction = host._drive(**dict(params, dry_run=True))
            if side == "left":
                left = prediction.hand
        if params.get("dry_run"):
            prediction.notes.append(f"Left hand at {left}, right hand at {prediction.hand}")
            return prediction
        self._clock.require(1)
        command = {k: v for k, v in params.items() if k not in ("about", "dry_run") and v is not None}
        if "to" in command:
            command["to"] = xy_of(command["to"], "to")
        reply = self._native("/drive", command, timeout=None)
        drive = reply["drive"]
        self._sync_base(reply["planar"])
        prediction.dry_run = False
        prediction.hand = None
        prediction.at = (f.x, f.y)
        prediction.heading = f.heading
        prediction.steps = native_actions.ticks(reply["seconds"])
        self._clock.used += min(prediction.steps, self._clock.left)
        prediction.steps_left = self._clock.left
        prediction.blocked = drive["blocked"]
        prediction.err_mm = 1000 * math.dist(prediction.at, drive["target"])
        prediction.err_deg = abs(wrap_deg(f.heading - drive["target_heading"]))
        prediction.reached = drive["reached"]
        prediction.notes = list(drive["notes"])
        self.rec.event(
            dict(kind="mobile_drive", request=command, actual=reply["planar"], steps=prediction.steps, drive=drive)
        )
        return prediction
