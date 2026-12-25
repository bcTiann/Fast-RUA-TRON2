"""Conservative, orientation-independent geometry for the TRON2 arm.

This is an outer bound. Only a positive gap proves exclusion. It says nothing
about the free space along MoveJ or whether a payload fits.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ArmEnvelope:
    shoulder: np.ndarray
    axis: np.ndarray
    axial_max: float
    radial_max: float
    forearm_m: float
    wrist_center: np.ndarray

    @classmethod
    def from_model(cls, model, names, side, bounds):
        """Derive from the loaded chain. Disable pruning on other geometries."""
        joints = [model.joint(name) for name in names]
        bodies = [model.body(j.bodyid[0]) for j in joints]
        base = model.body("base_Link")
        if base.parentid[0] != 0 or any(
            b.parentid[0] != parent.id for b, parent in zip(bodies, [base, *bodies[:-1]], strict=True)
        ):
            return None
        if (np.any(base.pos) or any(np.any(j.pos) for j in joints)
                or any(not np.array_equal(b.quat, [1, 0, 0, 0]) for b in [base, *bodies])):
            return None
        if not np.array_equal([j.axis for j in joints[1:]], np.eye(3)[[0, 2, 1, 2, 1, 0]]):
            return None
        a, b, c, d, e, f, g = [body.pos.copy() for body in bodies]
        sign = 1 if side == "right" else -1
        axis = sign * joints[0].axis.copy()
        if (axis[0] or c[1] or g[2] or f[0] or abs(f[1]+g[1]) > 1e-10
                or c[2] + d[2] >= 0):
            return None

        # Reflect left onto right. J1 only rotates about the shoulder axis.
        # Move the elbow reference along J4's own axis by -d.y. In J2's
        # frame the upper-arm vector now has Z=c.z+d.z and transverse
        # uncertainty <= |d.x| from J3. Enclose it by a coaxial cylinder.
        tilt = math.atan2(axis[2], sign * axis[1])
        lo, hi = sorted(sign * bounds[:, 1] - tilt)
        if not -math.pi <= lo <= 0 <= hi <= math.pi / 2:
            return None
        length = -c[2] - d[2]
        axial = b @ axis + length * math.sin(hi) + abs(d[0])
        radial = math.hypot(abs(b[0]+c[0]) + abs(d[0]),
                            math.hypot(length, d[0]) + abs(b[2]*axis[1] - b[1]*axis[2]))

        # J5, J6 and J7 intersect at W. E->W has fixed length, even when
        # J4 rotates. W in the wrist_roll link frame is (-g.x, 0, 0).
        forearm = np.linalg.norm(e + [0., d[1], f[2]])
        return cls(a, axis, float(axial), radial, float(forearm), np.array([-g[0], 0., 0.]))

    def wrist_gap(self, points):
        vec = np.asarray(points) - self.shoulder
        axial = vec @ self.axis
        radial = np.linalg.norm(vec - axial[..., None] * self.axis, axis=-1)
        distance = np.hypot(np.maximum(0., axial - self.axial_max),
                            np.maximum(0., radial - self.radial_max))
        return distance - self.forearm_m - 1e-8

    def position_gap(self, xyz, grasp_local):
        return self.wrist_gap(xyz) - np.linalg.norm(grasp_local - self.wrist_center)
