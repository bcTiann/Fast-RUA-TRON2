"""Sample native MoveJ using the OEM meshes and measured table."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import mujoco
import numpy as np

from . import GRASP_OFFSETS_MM
from .calibration import Tron2Calibration
from .tabletop import LOCAL_HALF_XY, Tabletop


# OEM fixed TCP mount relative to wrist_roll. Also used by the calibrated IK sites.
_WRIST_TO_SDK_TCP_M = np.array([-0.0338, 0.0, -0.2125])
_TABLE_HALF_HEIGHT = 0.5  # protect the footprint below the surface, not just a thin lid
_ROBOT_XML = Path(__file__).resolve().parents[2] / "assets/tron2/DACH_TRON2A/xml/robot_grasper.xml"
_SAMPLE_STEP_RAD = 0.02
# Match the existing TRON2 mesh checks and ignore numerical contact noise.
_PENETRATION_TOLERANCE_M = 0.0001
# Geometry allowance, not measured compression or a contact-force guarantee.
_SOFT_TIP_OVERLAP_M = 0.030
# Distal 10 mm relative to the jaw link. All four OEM collision meshes end
# at local z=-66.60 mm, independent of the four-bar opening or grasp offset.
_TIP_BAND_END_Z_M = -0.0566
# Same SDK-opening conversion and four-bar angles as the lab-scene replay.
_CLAW_OPEN_RAD = 0.72
_CLAW_JOINTS = (
    ("drive", 1), ("crank_right", 1), ("bar_left", 1), ("bar_right", 1),
    ("tip_left", -1), ("tip_right", -1),
)


@dataclass
class MoveJTrace:
    """Base-frame geometry of the accepted path, sampled in joint order."""
    centers: np.ndarray | None = None
    rotations: np.ndarray | None = None
    fingertips: np.ndarray | None = None


@dataclass(frozen=True)
class MoveJPath:
    arm: str
    mode: str
    offset_mm: int
    table: Tabletop
    # Optional output for worker-side advisories. Never part of the SDK request.
    trace: MoveJTrace | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.arm not in ("left", "right") or self.mode not in ("auto", "swing"):
            raise ValueError("Invalid MoveJ arm or path")
        if self.offset_mm not in GRASP_OFFSETS_MM or not isinstance(self.table, Tabletop):
            raise ValueError("MoveJ requires a valid grasp offset and a measured table")


def swing_curve(points) -> tuple[float, float]:
    """URAI distance to the finite chord and drop below its lower endpoint (m)."""
    points = np.asarray(points, dtype=float)
    delta = points[-1] - points[0]
    length2 = float(delta @ delta)
    projections = np.zeros(len(points))
    if length2 >= 1e-12:
        projections = np.clip((points - points[0]) @ delta / length2, 0., 1.)
    deviation = points - (points[0] + projections[:, None] * delta)
    dip = min(points[0, 2], points[-1, 2]) - points[:, 2].min()
    return float(np.linalg.norm(deviation, axis=1).max()), float(max(0., dip))


def _trajectory_gap(corners):
    """Exact minimum over the same 20 subdivisions per link, across all frames."""
    # Bound each link pair by the distance between its axis-aligned boxes.
    # Only the advisory metric uses pruning. All contacts have already been checked.
    best = np.inf
    t = np.arange(20) / 20.
    for start in range(0, len(corners), 512):
        c = corners[start:start + 512]
        lo = np.minimum(c[:, :, :-1], c[:, :, 1:])
        hi = np.maximum(c[:, :, :-1], c[:, :, 1:])
        gap = np.maximum(lo[:, 0, :, None] - hi[:, 1, None], lo[:, 1, None] - hi[:, 0, :, None])
        np.maximum(gap, 0., out=gap)
        lower = np.einsum('...i,...i->...', gap, gap)
        # An endpoint pair provides an attainable upper bound.
        diff = c[:, 0, :, None] - c[:, 1, None]
        best = min(best, np.einsum('...i,...i->...', diff, diff).min())
        frames, left, right = np.nonzero(lower <= best + 1e-14)
        for i in range(0, len(frames), 256):
            sl = slice(i, i + 256)
            def points(side, idx):
                a = c[frames[sl], side, idx[sl]]
                b = c[frames[sl], side, idx[sl] + 1]
                return np.concatenate((a[:, None] + (b - a)[:, None] * t[:, None], b[:, None]), axis=1)
            delta = points(0, left)[:, :, None] - points(1, right)[:, None, :]
            best = min(best, np.einsum('...i,...i->...', delta, delta).min())
    return float(np.sqrt(best))


class MoveJRefused(RuntimeError):
    reason = "path_refused"

    def details(self) -> dict:
        return {}


class MeshCollision(MoveJRefused):
    label = "collision"

    def __init__(self, links: tuple[str, str], fraction: float, penetration_m: float):
        self.links = links
        self.fraction = fraction
        self.penetration_m = penetration_m
        phase = {0.0: "measured start", 1.0: "target"}.get(
            fraction, f"{fraction:.1%} of joint interpolation",
        )
        super().__init__(
            f"{self.label}: {links[0]} hits {links[1]} at {phase} "
            f"({1000.0 * penetration_m:.2f} mm model overlap)"
        )

    def details(self) -> dict:
        return {"links": list(self.links), "fraction": self.fraction, "penetration_m": self.penetration_m}


class Tron2SelfCollision(MeshCollision):
    reason = "self_collision"
    label = "self-collision"


class TableCollision(MeshCollision):
    reason = "table_collision"
    label = "table collision"


def _add_wrist_hardware(spec, calibration):
    """Match Studio reach/world.py (D405 case and mounting plate, metres)."""
    names = set()
    for side, letter in (("left", "L"), ("right", "R")):
        wrist = spec.body(f"wrist_roll_{letter}_Link")
        if getattr(calibration, "cameras", None):
            camera = calibration.cameras[side + "_wrist"]
            if camera.parent_link != wrist.name:
                raise ValueError(f"Unexpected {side} camera mount: {camera.parent_link}")
            optical = camera.mount_cv
            rotation = optical[:3, :3]
            center = optical[:3, 3] + rotation @ [0.009, 0., -0.0078]
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, rotation.flatten())
        else:
            # URDF-only offline models use Studio's nominal 15 degree mount.
            center = (.073195, 0., -.089676)
            quat = (math.cos(math.radians(7.5)), 0., math.sin(math.radians(7.5)), 0.)
        case, plate = "D405_" + letter, "plate_" + letter
        wrist.add_geom(name=case, type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, quat=quat,
                       size=np.array([.042, .042, .023]) / 2, density=0)
        wrist.add_geom(name=plate, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[.04245, 0., -.07625],
                       size=np.array([.1045, .045, .0141]) / 2, density=0)
        names.update((case, plate))
    return names


class Tron2MoveJCollisionCheck:
    """Use the OEM contact rules with measured arm, head and claw positions."""

    def __init__(self, joint_names: tuple[str, ...], calibration: Tron2Calibration | None = None):
        self._calibration = calibration
        self._joint_names = joint_names
        self._shape = None
        self._compiled = None

    @property
    def _model(self):
        if self._compiled is None:
            self._compile(None)
        return self._compiled

    def _compile(self, shape):
        try:
            spec = mujoco.MjSpec.from_file(str(_ROBOT_XML))
            hardware = _add_wrist_hardware(spec, self._calibration) if self._calibration is not None else ()
            if shape is not None:
                table = spec.worldbody.add_body(name="measured_table", mocap=True)
                if shape == LOCAL_HALF_XY:
                    table.add_geom(name="table_volume", type=mujoco.mjtGeom.mjGEOM_BOX,
                                   size=[*LOCAL_HALF_XY, _TABLE_HALF_HEIGHT], margin=0)
                else:
                    table.add_geom(name="table_volume", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                   size=[shape, _TABLE_HALF_HEIGHT, 0], margin=0)
            model = spec.compile()
        except ValueError as error:
            raise RuntimeError(
                f"Cannot load the OEM TRON2 collision model at {_ROBOT_XML}. "
                f"Install its meshes with harness/scripts/tron2/fetch_mujoco_assets.py. {error}"
            ) from error
        self._hardware = {model.geom(name).id: name for name in hardware}
        self._table_id = model.geom("table_volume").id if shape is not None else -1
        self._jaw_ids = {model.body(f"grasper_{side}_jaw_{finger}_Link").id
                         for side in ("L", "R") for finger in ("left", "right")}
        self._base_id = model.body("base_Link").id
        self._wrists = {s: model.body(f"wrist_roll_{s[0].upper()}_Link").id for s in ("left", "right")}
        self._sdk_qpos = [int(model.joint(name).qposadr[0]) for name in self._joint_names]
        self._claw_qpos = [
            [int(model.joint(f"grasper_{side}_{joint}_Joint").qposadr[0]) for joint, _ in _CLAW_JOINTS]
            for side in ("L", "R")
        ]
        self._claw_signs = np.array([sign for _, sign in _CLAW_JOINTS])
        base = self._base_id
        shoulders = {model.body(f"proximal_pitch_{side}_Link").id for side in ("L", "R")}
        on_robot = np.zeros(model.nbody, dtype=bool)
        on_arm = np.zeros_like(on_robot)
        for body in range(1, model.nbody):
            parent = model.body_parentid[body]
            on_robot[body] = body == base or on_robot[parent]
            on_arm[body] = body in shoulders or on_arm[parent]
        self._robot_geoms = on_robot[model.geom_bodyid]
        self._arm_geoms = on_arm[model.geom_bodyid]

        self._compiled, self._shape = model, shape

    def check(self, measured: np.ndarray, goal: np.ndarray, openings: tuple[float, float],
              path: MoveJPath | None = None, *, samples: np.ndarray | None = None) -> dict:
        """Studio can request body-only. Fast-RUA always supplies a scene and path."""
        # Round outward to 5 mm for mesh reuse. Center and normal use each new
        # frame, via mocap, without mutating the model's broad-phase bounds.
        radius = math.ceil(path.table.radius_m * 200) / 200 if path and path.table.radius_m is not None else None
        shape = LOCAL_HALF_XY if path and radius is None else radius
        if shape != self._shape:
            self._compile(shape)
        model = self._model
        data = mujoco.MjData(model)
        if path:
            mujoco.mj_kinematics(model, data)
            base_rotation = data.xmat[self._base_id].reshape(3, 3).copy()
            origin = data.xpos[self._base_id].copy()
            up = base_rotation @ path.table.normal
            mocap = model.body("measured_table").mocapid[0]
            data.mocap_pos[mocap] = origin + base_rotation @ path.table.center - _TABLE_HALF_HEIGHT * up
            mujoco.mju_quatZ2Vec(data.mocap_quat[mocap], up)
            wrist = self._wrists[path.arm]
            grasp = _WRIST_TO_SDK_TCP_M - [0., 0., path.offset_mm / 1000]
        for positions, opening in zip(self._claw_qpos, openings, strict=True):
            data.qpos[positions] = self._claw_signs * (_CLAW_OPEN_RAD * opening)
        target = measured.copy()
        target[:14] = goal
        delta = target - measured
        segments = max(1, math.ceil(float(np.max(np.abs(delta))) / _SAMPLE_STEP_RAD))
        if path:
            segments = max(segments, 8)
        if samples is not None:
            # Keep every native 300 Hz sample, including excursions that an endpoint
            # interpolation misses. Preserve measured head angles throughout.
            if path is None or samples.ndim != 2 or samples.shape[1] != 14 or len(samples) < 2:
                raise ValueError("Expected an arm trajectory and scene")
            segments = len(samples) - 1
            states = np.broadcast_to(measured, (len(samples), 16)).copy()
            states[:, :14] = samples
            axes = np.asarray([model.joint(n).id for n in self._joint_names[:14]]).reshape(2, 7)
            wrists = [self._wrists[a] for a in ("left", "right")]
            corners = np.empty((len(samples), 2, 8, 3))
            tip_offset = grasp - [0., 0., .02]
            wrist_ids = np.asarray(wrists)
            anchors = axes.ravel()
        curve = np.empty((segments + 1, 3)) if path else None
        trace = path.trace if path else None
        if trace is not None:
            trace.centers = trace.rotations = trace.fingertips = None
            rotations = np.empty((segments + 1, 3, 3))
        tip_overlap = 0.
        # Normally test both endpoints first. If an accessory already touches
        # the robot, check separation in order, at Studio's smaller exit step.
        departing = {}

        def indices():
            yield 0
            if departing:
                yield from range(1, segments + 1)
            else:
                yield segments
                yield from range(1, segments)

        for sample in indices():
            fraction = sample / segments
            q = measured + fraction * delta if samples is None else states[sample]
            if departing:
                step = delta / segments if samples is None else q - states[sample - 1]
                subdivisions = math.ceil(float(np.max(np.abs(step))) / .001)
                for j in range(1, subdivisions):
                    t = (sample - 1 + j / subdivisions) / segments
                    tip_overlap = max(tip_overlap, self._check_pose(data, q - (1 - j / subdivisions) * step, t, departing))
            if (self._hardware and sample == 0) or (departing and sample < segments):
                overlap = self._check_pose(data, q, fraction, departing)
            else:
                overlap = self._check_pose(data, q, fraction)
            if samples is not None:
                # Advisory centre-line distance, independent of mesh contacts.
                corners[sample, :, :7] = data.xanchor.take(anchors, axis=0).reshape(2, 7, 3)
                corners[sample, :, 7] = (data.xpos.take(wrist_ids, axis=0)
                                         + data.xmat.take(wrist_ids, axis=0).reshape(2, 3, 3) @ tip_offset)
            if path:
                tip_overlap = max(tip_overlap, overlap)
                point = data.xpos[wrist] + data.xmat[wrist].reshape(3, 3) @ grasp
                curve[sample] = (point - origin) @ base_rotation
                if trace is not None:
                    rotations[sample] = base_rotation.T @ data.xmat[wrist].reshape(3, 3)
                    if sample == 0:
                        # The opening is fixed during MoveJ. Save distal pad points in
                        # the wrist frame once, then rotate them with the wrist.
                        pads = []
                        for finger, sign in (("left", -1), ("right", 1)):
                            body = model.body(f"grasper_{path.arm[0].upper()}_jaw_{finger}_Link").id
                            local = np.array([[x, sign * .007, -.0666] for x in (-.009, 0., .009)])
                            world = data.xpos[body] + local @ data.xmat[body].reshape(3, 3).T
                            pads.extend((world - point) @ data.xmat[wrist].reshape(3, 3))
        if not path:
            return {}
        if trace is not None:
            tips = curve[:, None, :] + np.asarray(pads) @ rotations.transpose(0, 2, 1)
            trace.centers, trace.rotations, trace.fingertips = curve, rotations, tips
        # Retain path geometry for offline logs only. Both modes use the same collision checks.
        off, dip = swing_curve(curve)
        return {**({"arm_gap_m": _trajectory_gap(corners)} if samples is not None else {}), "off_m": off, "dip_m": dip, "samples": segments + 1,
                "table_radius_m": radius, "tip_overlap_m": tip_overlap}

    def _soft_tip_contact(self, data, contact, arm_geom):
        """Apply the overlap allowance only to a distal jaw tip on the top face."""
        body = self._model.geom_bodyid[arm_geom]
        if body not in self._jaw_ids or -contact.dist > _SOFT_TIP_OVERLAP_M:
            return False
        up = data.geom_xmat[self._table_id].reshape(3, 3)[:, 2]
        # MuJoCo normals point from geom1 into geom2, regardless of ID order.
        outward = contact.frame[:3] if contact.geom1 == self._table_id else -contact.frame[:3]
        if outward @ up < .999:
            return False
        top = data.geom_xpos[self._table_id] + _TABLE_HALF_HEIGHT * up
        if (data.xpos[body] - top) @ up <= 0:
            return False
        jaw_z = data.xmat[body].reshape(3, 3)[:, 2]
        return (contact.pos - data.xpos[body]) @ jaw_z <= _TIP_BAND_END_Z_M

    def _check_pose(self, data: mujoco.MjData, q16: np.ndarray, fraction: float, departing=None) -> float:
        model = self._model
        current = {} if departing is not None else None
        data.qpos[self._sdk_qpos] = q16
        mujoco.mj_fwdPosition(model, data)
        # The measured table can overlap the stationary stand. Check the bulk
        # geom IDs first to avoid creating a Python object for each ignored pair.
        # A frame without arm contacts also ends any previous separation allowance.
        if data.ncon == 0 or not self._arm_geoms[data.contact.geom].any():
            if departing is not None:
                departing.clear()
            return 0.
        tip_overlap = 0.
        deepest = None
        for contact in data.contact:
            if contact.dist >= -_PENETRATION_TOLERANCE_M:
                continue
            first, second = contact.geom1, contact.geom2
            if not self._arm_geoms[first]:
                first, second = second, first
            if not self._arm_geoms[first]:
                continue
            if second == self._table_id:
                if self._soft_tip_contact(data, contact, first):
                    tip_overlap = max(tip_overlap, -float(contact.dist))
                    continue  # Another contact at this same pose may still be rigid.
                collision = TableCollision
            elif self._robot_geoms[second]:
                # Only existing camera/plate contacts may recede. Never allow
                # a new pair, deeper overlap, re-entry, or contact at the goal.
                if departing is not None and (first in self._hardware or second in self._hardware):
                    pair = tuple(sorted((first, second)))
                    depth = -float(contact.dist)
                    if fraction == 0 or depth <= departing.get(pair, 0.) + 1e-9:
                        current[pair] = max(current.get(pair, 0.), depth)
                        continue
                collision = Tron2SelfCollision
            else:
                continue
            if deepest is None or -contact.dist > deepest.penetration_m:
                links = tuple(self._hardware.get(g) or model.body(model.geom_bodyid[g]).name
                              for g in (first, second))
                deepest = collision(links, fraction, -float(contact.dist))
        if deepest is not None:
            raise deepest
        if departing is not None:
            departing.clear()
            departing.update(current)
        return tip_overlap
