"""Mobile TRON2. All public 3-D quantities are in the fixed episode frame."""

import math
from dataclasses import replace

import numpy as np

from rua_harness.benches.arm import planar, planar_pose
from rua_harness.geometry import wrap_deg


class Frames:
    def __init__(self, initial):
        w = np.asarray(initial, float)
        # Same yaw-only reset as CasaSim.reset, at the TRON2 shoulder datum.
        self.to_start = np.linalg.inv(planar_pose(*planar(w), float(w[2, 3])))
        self.update(w)

    def update(self, mount):
        t = self.to_start @ np.asarray(mount, float)
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
        ):
            raise ValueError("Invalid measured arm mount")
        self.base = t
        self.local = np.linalg.inv(t)
        self.x, self.y, self.yaw = planar(t)
        self.heading = math.degrees(self.yaw)

    def point(self, p):
        return tuple((self.base @ np.r_[p, 1.0])[:3].tolist())

    def goal(self, xyz, by):
        # A displacement has w=0. Never translate it or treat it as drive(forward=...).
        p = None if xyz is None else (self.local @ np.r_[xyz, 1.0])[:3]
        d = None if by is None else self.local[:3, :3] @ by
        return p, d

    def table(self, fixed):
        return replace(
            fixed,
            center=tuple(self.goal(fixed.center, None)[0]),
            normal=tuple(self.local[:3, :3] @ fixed.normal),
        )

    def angles(self, a):
        return a[0], wrap_deg(a[1] + self.heading), a[2]
