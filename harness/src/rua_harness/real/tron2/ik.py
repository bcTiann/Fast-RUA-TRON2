"""MuJoCo/Mink endpoint inverse kinematics for OEM TRON2 SDK TCP poses."""

from __future__ import annotations

import math
from copy import copy
from functools import cached_property

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import Tron2Calibration
from .mink_model import build_mink_model
from .workspace import ArmEnvelope
from .self_collision import MoveJPath, Tron2MoveJCollisionCheck, _WRIST_TO_SDK_TCP_M


_ARM_JOINTS = ("proximal_pitch", "proximal_roll", "proximal_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
_ARM_SLICES = {"left": slice(0, 7), "right": slice(7, 14)}
# DACH_TRON2A 2.8.7 manipulation_base_v2. The coupled wrist budget
# includes the estimated 0.03 rad margin from the controller package.
WRIST_BUDGET_RAD = math.pi / 2 - 0.03
_OEM_BOUNDS_RAD = {
    "left": (
        [-3.14159, -0.15, -3.66519, -2.61799, -math.radians(100), -math.pi / 4, -math.pi / 2],
        [2.60054, 2.96706, math.radians(85), math.pi / 6, 1.3962634, math.pi / 4, math.pi / 2],
    ),
    "right": (
        [-3.14159, -2.96706, -math.radians(85), -2.61799, -1.3962634, -math.pi / 4, -math.pi / 2],
        [2.60054, 0.15, 3.66519, math.pi / 6, math.radians(100), math.pi / 4, math.pi / 2],
    ),
}
# The preferred thresholds terminate individual QP iterations. Only the maximum
# residuals determine eligibility across seeds. Travel ranks eligible solutions.
_PREFERRED_POSITION_M = 0.0005
_PREFERRED_ROTATION_DEG = 0.2
_MAX_POSITION_RESIDUAL_M = 0.002
_MAX_ROTATION_RESIDUAL_DEG = 1.0
_ANGLE_CHORD = 2. * math.sin(math.radians(_MAX_ROTATION_RESIDUAL_DEG) / 2)
_POSTURE_COST = 0.001
_QP_DAMPING = 1e-7
_MAX_ITERATIONS = 60
_GLOBAL_PROBE_ITERATIONS = 8
# Solve for a joint displacement. This unit timestep is unrelated to SDK motion timing.
_IK_DT = 1.0


def project_arm(q, lower, upper):
    """Bound solver iterates only. Accept a single arm or a batch of arms."""
    bounded = np.clip(q, lower, upper)
    wrist = bounded[..., 5:7]
    # Projection onto |pitch| + |roll| <= budget after the single-axis box.
    magnitude = np.abs(wrist)
    excess = np.maximum(magnitude.sum(axis=-1, keepdims=True) - WRIST_BUDGET_RAD, 0.0)
    trim = np.maximum(excess / 2, excess - magnitude[..., ::-1])
    wrist[:] = np.sign(wrist) * np.maximum(magnitude - trim, 0.0)
    return bounded


class _WristLimit(mink.Limit):
    """Each sign pair is one half-plane on the active wrist's next q."""

    _signs = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])

    def __init__(self, nv, dofs, positions):
        self.positions = positions
        self.G = np.zeros((4, nv))
        self.G[:, dofs] = self._signs

    def compute_qp_inequalities(self, configuration, dt):
        # Mink solves for displacement before dividing by dt.
        current = configuration.data.qpos[self.positions]
        return mink.Constraint(G=self.G, h=WRIST_BUDGET_RAD - self._signs @ current)


class IKUnreachable(RuntimeError):
    """No solver seed yielded a sufficiently accurate endpoint."""

    def __init__(self, side: str, position_error_m: float, rotation_error_deg: float):
        self.position_error_m = position_error_m
        self.rotation_error_deg = rotation_error_deg
        super().__init__(
            f"{side} endpoint IK residual is {1000 * position_error_m:.2f} mm and {rotation_error_deg:.2f} deg"
        )


def _vector(values, size: int, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} requires {size} finite values")
    return vector


def _wrist_elbow_seeds(seed: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Sample alternate wrist postures and elbow branches inside the OEM limits."""
    midpoint = (lower + upper) / 2.0
    quarter_span = (upper - lower) / 4.0
    for joint in (4, 5, 6):
        for direction in (-1.0, 1.0):
            initial = seed.copy()
            initial[joint] = midpoint[joint] + direction * quarter_span[joint]
            yield initial
    for elbow in (-1.0, 1.0):
        for wrist in (-1.0, 1.0):
            initial = seed.copy()
            # Pair both elbow bends with two different wrist yaw/pitch/roll configurations.
            directions = np.array([elbow, wrist, elbow * wrist, -wrist])
            initial[3:] = midpoint[3:] + directions * quarter_span[3:]
            yield initial


def _precise(errors: tuple[float, float]) -> bool:
    return errors[0] <= _PREFERRED_POSITION_M and errors[1] <= _PREFERRED_ROTATION_DEG


def _excess(errors: tuple[float, float]) -> float:
    return max(errors[0] / _MAX_POSITION_RESIDUAL_M, errors[1] / _MAX_ROTATION_RESIDUAL_DEG)


def _starts(seed: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Retry the measured branch first, then use different shoulder, elbow and wrist branches."""
    yield (seed + (lower + upper) / 2.0) / 2.0
    for index in (2, 3):
        for direction in (-1.0, 1.0):
            initial = seed.copy()
            initial[index] += direction * 0.6
            yield np.clip(initial, lower, upper)
    yield from _wrist_elbow_seeds(seed, lower, upper)


class Tron2EndpointIK:
    """Solve one SDK TCP pose, preserving the other arm and head encoder angles."""

    def __init__(self, calibration: Tron2Calibration):
        self.calibration = calibration
        self._names = {
            side: tuple(f"{joint}_{side[0].upper()}_Joint" for joint in _ARM_JOINTS)
            for side in _ARM_SLICES
        }
        self._bounds = {side: np.asarray(bounds) for side, bounds in _OEM_BOUNDS_RAD.items()}
        names = (*self._names["left"], *self._names["right"], "head_pitch_Joint", "head_yaw_Joint")
        arm_bounds = {
            joint: bounds
            for side in _ARM_SLICES
            for joint, bounds in zip(self._names[side], self._bounds[side].T, strict=True)
        }
        self._joint_names = names
        self._model = build_mink_model(calibration, names, arm_bounds, _WRIST_TO_SDK_TCP_M)
        self._qpos_addresses = np.array([self._model.joint(name).qposadr[0] for name in names])
        dof_addresses = np.array([self._model.joint(name).dofadr[0] for name in names])
        joint_ids = np.array([self._model.joint(name).id for name in names])

        self._sites = {side: self._model.site(f"sdk_tcp_{side}").id for side in _ARM_SLICES}
        self._freeze = {}
        self._limit = {}
        for side, arm in _ARM_SLICES.items():
            held = np.ones(len(names), dtype=bool)
            held[arm] = False
            self._freeze[side] = mink.DofFreezingTask(self._model, dof_addresses[held].tolist())
            # Firmware readback on a held axis can be just outside its command
            # bounds. Apply inequalities to the commanded arm and retain the
            # measured values of all frozen axes, even in that case.
            limit_model = copy(self._model)
            limit_model.jnt_limited[joint_ids[held]] = 0
            self._limit[side] = (
                mink.ConfigurationLimit(limit_model, gain=1.0),
                _WristLimit(self._model.nv, dof_addresses[arm][-2:], self._qpos_addresses[arm][-2:]),
            )

    def _configuration(self, measured: np.ndarray) -> np.ndarray:
        qpos = self._model.qpos0.copy()
        qpos[self._qpos_addresses] = measured
        return qpos

    @staticmethod
    def _site_wxyz(data, site: int) -> np.ndarray:
        wxyz = np.empty(4)
        mujoco.mju_mat2Quat(wxyz, data.site_xmat[site])
        return wxyz

    def pose(self, side: str, joint_q_rad) -> tuple[np.ndarray, np.ndarray]:
        """Return base_Link XYZ metres and WXYZ quaternion for exactly one arm."""
        if side not in _ARM_SLICES:
            raise ValueError("side must be left or right")
        measured = _vector(joint_q_rad, 16, "measured SDK joint_q_rad")
        data = mujoco.MjData(self._model)
        data.qpos[:] = self._configuration(measured)
        mujoco.mj_kinematics(self._model, data)
        site = self._sites[side]
        return data.site_xpos[site].copy(), self._site_wxyz(data, site)

    @cached_property
    def _move_j_collision(self) -> Tron2MoveJCollisionCheck:
        return Tron2MoveJCollisionCheck(self._joint_names, self.calibration)

    def check_move_j(self, joint_q_rad, target_q_rad, openings: tuple[float, float],
                     path: MoveJPath | None = None):
        """Studio checks the body alone. The Fast-RUA host also supplies the measured scene."""
        measured = _vector(joint_q_rad, 16, "measured SDK joint_q_rad")
        target = _vector(target_q_rad, 14, "MoveJ target_q_rad")
        return self._move_j_collision.check(measured, target, openings, path)

    @cached_property
    def _envelopes(self):
        return {s: ArmEnvelope.from_model(self._model, names, s, self._bounds[s])
                for s, names in self._names.items()}

    def excluded_poses(self, side, sdk_xyz, sdk_rotation):
        """Reject only if even the permitted TCP and angular error cannot reach W."""
        envelope = self._envelopes[side]
        if envelope is None:
            return np.zeros(np.shape(sdk_xyz)[:-1], dtype=bool)
        delta = envelope.wrist_center - _WRIST_TO_SDK_TCP_M
        allowance = _MAX_POSITION_RESIDUAL_M + _ANGLE_CHORD * np.linalg.norm(delta)
        return envelope.wrist_gap(sdk_xyz + sdk_rotation @ delta) > allowance

    @cached_property
    def _global_seeds(self):
        # Only FK for the bank. Do not run hundreds of QPs per candidate.
        from scipy.stats import qmc

        samples = qmc.Sobol(7, seed=238).random_base2(8)
        bank = {}
        for side, arm in _ARM_SLICES.items():
            lo, hi = self._bounds[side]
            seeds = project_arm(lo + samples * (hi - lo), lo, hi)
            data = mujoco.MjData(self._model)
            site = self._sites[side]
            poses = []
            for q in seeds:
                data.qpos[self._qpos_addresses[arm]] = q
                mujoco.mj_kinematics(self._model, data)
                poses.append((data.site_xpos[site].copy(), self._site_wxyz(data, site)))
            positions, quats = map(np.array, zip(*poses))
            bank[side] = seeds, positions, quats
        return bank

    def _global_starts(self, side, xyz, quat):
        seeds, positions, quats = self._global_seeds[side]
        # Quaternion sign is immaterial. Include broad shoulder branches as
        # well as starts near this pose in task space.
        score = np.sum((positions - xyz)**2, axis=1) + .10 * (1. - np.abs(quats @ quat))
        indices = dict.fromkeys([*np.argsort(score)[:6], 0, 1, 2, 3])
        return seeds[list(indices)]

    def position_probe(self, side, xyz, offset_mm):
        """Free orientation, Grasp Point only. Never returns a joint command."""
        from scipy.optimize import minimize

        target = _vector(xyz, 3, "grasp xyz")
        offset = offset_mm / 1000.
        local = _WRIST_TO_SDK_TCP_M - [0., 0., offset]
        envelope = self._envelopes[side]
        gap = max(0., float(envelope.position_gap(target, local))) if envelope else 0.
        lower, upper = self._bounds[side]
        active = self._qpos_addresses[_ARM_SLICES[side]]
        body = self._model.site(self._sites[side]).bodyid[0]
        data = mujoco.MjData(self._model)
        jac = np.empty((3, self._model.nv))
        seeds, positions, quats = self._global_seeds[side]
        points = positions - offset * Rotation.from_quat(quats, scalar_first=True).as_matrix()[:, :, 2]
        nearest = np.argsort(np.linalg.norm(points - target, axis=1))[:4]
        planes = np.pad(_WristLimit._signs, ((0, 0), (5, 0)))
        constraint = dict(type="ineq", fun=lambda q: WRIST_BUDGET_RAD - planes @ q, jac=lambda q: -planes)

        def objective(q):
            data.qpos[active] = q
            mujoco.mj_kinematics(self._model, data)
            point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
            mujoco.mj_comPos(self._model, data)
            mujoco.mj_jac(self._model, data, jac, None, point, body)
            error = point - target
            return .5 * (error @ error), error @ jac[:, active]

        best = math.inf
        for initial in seeds[nearest]:
            result = minimize(objective, initial, jac=True, method="SLSQP", constraints=constraint,
                              bounds=list(zip(lower, upper)), options={"maxiter": 60, "ftol": 1e-12})
            # Check FK on projected joints. Optimizer failure is not evidence of impossibility.
            value, _ = objective(project_arm(result.x, lower, upper))
            if math.isfinite(value) and value < best:
                best = value
                witness = self._site_wxyz(data, self._sites[side]).tolist()
                if best < 0.5 * _PREFERRED_POSITION_M**2:
                    break
        error = math.sqrt(2 * best)
        if gap > _MAX_POSITION_RESIDUAL_M + offset * _ANGLE_CHORD:
            status = "outside"
        elif error <= _MAX_POSITION_RESIDUAL_M:
            status = "reachable"
        else:
            status = "unresolved"
        return dict(status=status, lower_bound_m=gap, best_error_m=error if math.isfinite(error) else None,
                    orientation_wxyz=witness if math.isfinite(error) else None)

    def solve(self, side: str, xyz_m, wxyz, joint_q_rad) -> list[float]:
        """Return native q14, retaining the other arm's SDK-measured joint angles."""
        return next(self.solve_candidates(side, xyz_m, wxyz, joint_q_rad))

    def solve_candidates(self, side, xyz_m, wxyz, joint_q_rad):
        """Yield same-pose q14s by travel, probing global seeds only once locals run out."""
        if side not in _ARM_SLICES:
            raise ValueError("side must be left or right")
        xyz = _vector(xyz_m, 3, "target xyz_m")
        quat = _vector(wxyz, 4, "target wxyz")
        quat = Rotation.from_quat(quat, scalar_first=True).as_quat(scalar_first=True)
        measured = _vector(joint_q_rad, 16, "measured SDK joint_q_rad")
        arm = _ARM_SLICES[side]
        active = self._qpos_addresses[arm]
        lower, upper = self._bounds[side]
        seed = project_arm(measured[arm], lower, upper)
        measured_qpos = self._configuration(measured)
        posture_qpos = measured_qpos.copy()
        posture_qpos[active] = seed

        configuration = mink.Configuration(self._model)
        site = self._sites[side]
        tcp = mink.FrameTask(
            self._model.site(site).name, "site",
            position_cost=1.0, orientation_cost=float(np.linalg.norm(_WRIST_TO_SDK_TCP_M)),
            lm_damping=0.001,
        )
        tcp.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(quat), xyz))
        posture = mink.PostureTask(self._model, cost=_POSTURE_COST)
        posture.set_target(posture_qpos)
        tasks = (tcp, posture)
        constraints = (self._freeze[side],)
        limits = self._limit[side]

        def residual() -> tuple[float, float]:
            data = configuration.data
            position = float(np.linalg.norm(data.site_xpos[site] - xyz))
            dot = abs(float(self._site_wxyz(data, site) @ quat))
            rotation = math.degrees(2.0 * math.acos(min(1.0, dot)))
            return position, rotation

        def fit(initial: np.ndarray, *, global_restart=False) -> tuple[np.ndarray, tuple[float, float]]:
            current = project_arm(initial, lower, upper)
            qpos = measured_qpos.copy()
            qpos[active] = current
            configuration.update(qpos)
            best = (current, residual())
            for step in range(_MAX_ITERATIONS):
                # Only spend a full solve on new global branches that get close.
                # The measured and local restarts keep their full iteration budget.
                if global_restart and step == _GLOBAL_PROBE_ITERATIONS and _excess(best[1]) > 2.0:
                    break
                if _precise(best[1]):
                    break
                try:
                    velocity = mink.solve_ik(
                        configuration, tasks, _IK_DT, solver="daqp", damping=_QP_DAMPING,
                        limits=limits, constraints=constraints,
                    )
                except mink.NoSolutionFound:
                    break
                integrated = configuration.integrate(velocity, _IK_DT)
                next_arm = project_arm(integrated[active], lower, upper)
                # Stop stalled, far-off branches at 10 microradians. Near the
                # acceptance threshold retain the original convergence check.
                delta = np.max(np.abs(next_arm - current))
                if delta < 1e-8 or (delta < 1e-5 and _excess(best[1]) > 2.0):
                    break
                # Restore the exact measured frozen axes each iteration. Clip
                # only the commanded arm to absorb QP floating-point tolerance.
                qpos[active] = next_arm
                configuration.update(qpos)
                current = next_arm
                errors = residual()
                if _precise(errors) or _excess(errors) < _excess(best[1]):
                    best = (current, errors)
            return best

        candidates = [fit(seed)]
        if _excess(candidates[0][1]) > 1.0 and self.excluded_poses(
            side, xyz, Rotation.from_quat(quat, scalar_first=True).as_matrix()
        ):
            raise IKUnreachable(side, *candidates[0][1])
        # A precise answer from the measured seed can still be on a distant
        # branch. Compare all distinct restarts unless travel is already zero.
        if _excess(candidates[0][1]) > 1.0 or not np.array_equal(candidates[0][0], measured[arm]):
            tried = [seed]
            for initial in _starts(seed, lower, upper):
                if any(np.allclose(initial, previous, rtol=0.0, atol=1e-8) for previous in tried):
                    continue
                tried.append(initial)
                candidates.append(fit(initial))
        # OEM MoveJ interpolates encoder angles, not modulo 2*pi. Keep the
        # historical first choice and never change the measured passive arm.
        yielded = set()

        def ranked(batch):
            valid = [item for item in batch if _excess(item[1]) <= 1.0]
            for angles, _ in sorted(valid, key=lambda item: (np.linalg.norm(item[0] - measured[arm]),
                                                            _excess(item[1]))):
                key = tuple(angles)
                if key in yielded:
                    continue
                yielded.add(key)
                command = measured[:14].copy()
                command[arm] = angles
                yield command.tolist()

        yield from ranked(candidates)
        extra = [fit(initial, global_restart=True) for initial in self._global_starts(side, xyz, quat)]
        yield from ranked(extra)
        if not yielded:
            _, errors = min(candidates + extra, key=lambda item: _excess(item[1]))
            raise IKUnreachable(side, *errors)
