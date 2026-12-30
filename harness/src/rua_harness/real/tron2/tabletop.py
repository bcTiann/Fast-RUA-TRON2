"""Table geometry in base_Link from the rectified head RGB-D observation."""

from __future__ import annotations

from dataclasses import dataclass

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


# Both halves must agree on the mandatory pre-dispatch checks.
MOVE_J_CHECKS = "body-wrist-table-v5"
TABLE_PATH = Path(__file__).resolve().parents[5] / "output/fast_rua/tron2_table.json"
# Front manipulation region in arm-local axes, matching the head depth ROI.
# This is a collision guard, not an estimate of the physical table edges.
LOCAL_HALF_XY = (0.60, 0.85)


def is_mobile(robot_id: str) -> bool:
    return bool(re.fullmatch(r"DACH_TRON2B_[A-Za-z0-9_-]+", robot_id))


def mobile_table_path(robot_id: str) -> Path:
    if not is_mobile(robot_id):
        raise ValueError("Expected a mobile controller ID")
    suffix = robot_id.removeprefix("DACH_TRON2B_")
    return TABLE_PATH.with_name(f"tron2_table_{suffix}.json")


class TableUnavailable(ValueError):
    """The current view does not support a trustworthy table estimate."""


@dataclass(frozen=True)
class Tabletop:
    """Top center (m), upward unit normal and enclosing radius in base_Link."""

    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    radius_m: float | None

    @classmethod
    def local_height(cls, z):
        if isinstance(z, bool) or not isinstance(z, (int, float)) or not -0.9 < z < 0.15:
            raise TableUnavailable("invalid mobile tabletop height")
        return cls((0.65, 0., float(z)), (0., 0., 1.), None)

    def __post_init__(self):
        if self.radius_m is None:
            if (self.center[:2] != (0.65, 0.) or self.normal != (0., 0., 1.)
                    or not -0.9 < self.center[2] < 0.15):
                raise TableUnavailable("invalid local tabletop geometry")
            return
        if (not np.isfinite([*self.center, *self.normal, self.radius_m]).all()
                or not np.isclose(np.linalg.norm(self.normal), 1)
                or self.normal[2] <= 0 or self.radius_m <= 0):
            raise TableUnavailable("invalid tabletop geometry")

    def record(self, timestamp_ns):
        if self.radius_m is None:
            return {"head_timestamp_ns": timestamp_ns, "local_z_m": self.center[2]}
        return {"head_timestamp_ns": timestamp_ns, "center_m": list(self.center),
                "normal": list(self.normal), "radius_m": self.radius_m}

    def height(self, x, y):
        cx, cy, cz = self.center
        nx, ny, nz = self.normal
        return cz - ((x - cx) * nx + (y - cy) * ny) / nz


def _support(mask):
    # Connect small depth holes, but never include the filled pixels in the fit.
    joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    if n < 2:
        raise TableUnavailable("no connected support in head depth")
    component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    support = mask & (labels == component)
    if support.sum() < 350:
        raise TableUnavailable("too few connected tabletop depth samples")
    return support


def _points(calibration, head):
    if head.depth is None:
        raise TableUnavailable("missing head depth")
    v, u = np.mgrid[:head.depth.shape[0]:3, :head.depth.shape[1]:3]
    depth = head.depth[v, u]
    valid = np.isfinite(depth) & (depth > 0)
    rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(head.matrix).T
    pose = calibration.pose_cv("head", head.joints)
    points = (rays * np.where(valid, depth, 0)[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    x, y, z = np.moveaxis(points, -1, 0)
    # Region for plane detection only. Exclude the floor, behind the robot and
    # distant furniture. These are not bounds on arm targets or allowed joints.
    valid &= (x > 0.05) & (x < 1.25) & (abs(y) < 0.85) & (z > -0.9) & (z < 0.15)
    return points, valid


def _fit_plane(calibration, head):
    points, valid = _points(calibration, head)
    x, y, z = np.moveaxis(points, -1, 0)
    counts, edges = np.histogram(z[valid], bins=np.arange(-0.9, 0.16, 0.005))
    peak = np.convolve(counts, np.ones(5), mode="same").argmax()
    support = _support(valid & (abs(z - (edges[peak] + 0.0025)) < 0.025))
    # Refit in base coordinates, rejecting clutter and depth outliers.
    for tolerance in (0.018, 0.012, 0.012):
        design = np.column_stack((x[support], y[support], np.ones(support.sum())))
        (a, b, c), _, rank, _ = np.linalg.lstsq(design, z[support], rcond=None)
        if rank != 3 or np.hypot(a, b) > 0.15:
            raise TableUnavailable("no near-horizontal tabletop in head depth")
        support = _support(valid & (abs(z - (a * x + b * y + c)) < tolerance))
    return points, support, a, b, c


def fit_table(calibration, head) -> Tabletop:
    """Fit a broad near-horizontal surface from the current frame."""
    points, support, a, b, c = _fit_plane(calibration, head)
    xy = np.ascontiguousarray(points[support, :2], dtype=np.float32)
    hull = cv2.convexHull(xy)
    # Require support in both directions, not just a narrow strip of returns.
    if cv2.contourArea(hull) < 0.06 or min(cv2.minAreaRect(hull)[1]) < 0.20:
        raise TableUnavailable("visible surface too small to establish a table footprint")
    # The lab table is circular. Enclose the support in its own tilted plane,
    # spanning the gaps behind arms and objects instead of treating them as holes.
    normal = np.array([-a, -b, 1.0])
    normal /= np.linalg.norm(normal)
    tangent = np.array([1.0, 0.0, a])
    tangent /= np.linalg.norm(tangent)
    axes = np.stack([tangent, np.cross(normal, tangent)])
    origin = np.array([0., 0., c])
    uv = (points[support] - origin) @ axes.T
    center, radius = cv2.minEnclosingCircle(np.float32(uv))
    if cv2.contourArea(hull) < 0.5 * np.pi * radius**2:
        raise TableUnavailable("fragmented or partial tabletop footprint")
    center = origin + center @ axes
    return Tabletop(tuple(center.tolist()), tuple(normal.tolist()), float(radius))


def table_from_record(record):
    if "local_z_m" in record:
        return Tabletop.local_height(record["local_z_m"])
    return Tabletop(tuple(record["center_m"]), tuple(record["normal"]), record["radius_m"])


class TableTracker:
    """Fixed base-frame table shared by preview and dispatch for the whole session."""

    def __init__(self, calibration, path: Path | None = None, *, height_only=False):
        self.height_only = height_only
        if height_only and (not is_mobile(calibration.provenance["robot_accid"]) or path == TABLE_PATH):
            raise TableUnavailable("mobile height requires its own calibration and file")
        self.calibration = calibration
        self.path = path
        self.table = None
        self.fitted_ns = None
        if path is not None and path.exists():
            try:
                saved = json.loads(path.read_text())
                info = calibration.provenance
                if (saved["robot"] == info["robot_accid"]
                        and saved["bundle"] == info["bundle"]["sha256"]):
                    fitted = int(saved["head_timestamp_ns"])
                    table = table_from_record(saved)
                    if (table.radius_m is None) != height_only:
                        raise TableUnavailable("wrong tabletop calibration type")
                    self.table = table
                    self.fitted_ns = fitted
            except (ValueError, TypeError, KeyError, IndexError):
                self.table = None  # Invalid cache requires a fresh fit.

    def observe(self, head):
        if self.table is None:
            if self.height_only:
                raise TableUnavailable("Missing or mismatched mobile height. Run calibrate-table --prompt tron2-mobile.")
            return self.calibrate(head)
        return self.table

    def calibrate(self, head):
        """First use or explicit refresh. A failed replacement leaves the old fit intact."""
        if self.height_only:
            points, support, *_ = _fit_plane(self.calibration, head)
            table = Tabletop.local_height(float(np.median(points[support, 2])))
        else:
            table = fit_table(self.calibration, head)
        if self.path is not None:
            info = self.calibration.provenance
            data = dict(table.record(head.timestamp_ns), robot=info["robot_accid"],
                        bundle=info["bundle"]["sha256"])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=self.path.parent, delete=False) as stream:
                json.dump(data, stream, allow_nan=False)
            Path(stream.name).replace(self.path)
        self.table = table
        self.fitted_ns = head.timestamp_ns
        return table
