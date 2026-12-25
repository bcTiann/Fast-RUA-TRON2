"""Tentative carries and non-blocking MoveJ advice from Fast-RUA RGB-D measurements."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from rua_harness.motion.driver import CARRY_HANG_M, Solid, first_hit, hit_words


def pose(arm):
    """SDK axes at the selected grasp point, in base coordinates."""
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(arm.wxyz, scalar_first=True).as_matrix()
    result[:3, 3] = arm.grasp_xyz
    return result


def estimates(scene, arm):
    """Keep the original Thing (a measurement) separate from a rigid carry prediction."""
    if scene is None:
        return []
    result = []
    for i in scene._held_by(arm):
        rec = scene.records[i]
        center = scene._place(i, rec)
        if center is not None:
            result.append(dict(id=i, label=rec.thing.label, center_m=center.tolist()))
    return result


def _solid(scene, thing):
    # DepthScene's default closing yaw is zero for closure along Y, hence
    # the long axis is X at yaw zero (unlike RoboDojo's RGB-only convention).
    rec = scene.records[thing.id]
    center = scene._place(thing.id, rec)
    length, width, height = thing.size
    heading = thing.grip_yaw or 0.
    if rec.moved is not None:
        heading += np.degrees(np.arctan2(rec.moved[1, 0], rec.moved[0, 0]))
    return Solid(thing.id, thing.label, tuple(center[:2]), (length / 2, width / 2), heading,
                 thing.round, center[2] - height / 2, center[2] + height / 2, len(thing.views))


def _hang(scene, arm):
    """Estimate the vertical drop at grasp time, as in Fast-RUA's driver."""
    # One grasp may match several measurements. Prefer the smallest footprint.
    candidates = []
    for i in scene._held_by(arm):
        rec = scene.records[i]
        if rec.thing.size is None or rec.thing.center_xyz is None:
            continue
        center = np.asarray(rec.thing.center_xyz)
        if rec.moved is not None:
            center = rec.moved[:3, :3] @ center + rec.moved[:3, 3]
        length, width, height = rec.thing.size
        hang = scene.carried[i][2, 3] - (center[2] - height / 2)
        if 0 < hang <= CARRY_HANG_M:
            candidates.append((length * width, float(hang)))
    return min(candidates)[1] if candidates else None


def path_advice(scene, arm, trace, *, dry_run):
    """Apply the pinned Fast-RUA path test to TRON2's sampled MoveJ geometry."""
    if trace is None or trace.centers is None:
        return []
    obstacles = [_solid(scene, t) for t in scene.things()
                 if t.found and t.id not in scene.carried and t.size and t.center_xyz is not None]
    if not obstacles:
        return []

    # first_hit uses the grasp point in column zero to check entry at the
    # destination. A load is represented by one point below that grasp.
    grasp = trace.centers[:, None, :]
    tracks = [grasp, trace.fingertips]
    kinds = ["fingers"] * (1 + trace.fingertips.shape[1])
    hang = _hang(scene, arm)
    if hang is not None:
        tracks.append(grasp - [0., 0., hang])
        kinds.append("held")
    hit = first_hit(np.concatenate(tracks, axis=1), kinds, obstacles, trace.centers[-1])
    if hit is None:
        return []
    if dry_run:
        return [f"On the way {hit_words(hit)} and may hit it - lift first, or come from above."]
    return [f"Pre-move prediction for this MoveJ: {hit_words(hit)}. Contact was not measured."]


# Dec 22 experiment only. Advisory text never changes path acceptance.
def _sweep(scene, arm, trace):
    xyz, rotations, tips = trace.centers, trace.rotations, trace.fingertips
    yield "fingertips", tips, None
    for i in scene._held_by(arm):
        rec = scene.records[i]
        if rec.thing.size is None or rec.thing.center_xyz is None:
            continue
        # Follow the original off-centre grasp, including any roll or pitch.
        transform = np.linalg.inv(scene.carried[i])
        if rec.moved is not None:
            transform = transform @ rec.moved
        local = transform[:3, :3] @ rec.thing.center_xyz + transform[:3, 3]
        centers = xyz + rotations @ local
        # Enclose the rotated visible box by a horizontal radius and a
        # vertical interval. Include all three dimensions when tilted.
        yaw = np.radians(rec.thing.grip_yaw or 0.)
        c, s = np.cos(yaw), np.sin(yaw)
        axes = rotations @ transform[:3, :3] @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        half = np.asarray(rec.thing.size) / 2
        dz = np.abs(axes[:, 2]) @ half
        radius = float(np.linalg.norm(half))
        ends = np.repeat(centers[:, None, :], 2, axis=1)
        ends[:, 0, 2] -= dz
        ends[:, 1, 2] += dz
        yield f"possible load Thing#{i}", ends, radius


def dec22_path_advice(scene, arm, trace):
    """Report lateral entries from outside. Leave vertical placements and exits alone."""
    if trace is None or trace.centers is None:
        return []
    obstacles = [_solid(scene, t) for t in scene.things()
                 if t.found and t.id not in scene.carried and t.size and t.center_xyz is not None]
    if not obstacles:
        return []
    # A mostly vertical pickup/put-down can drift across a footprint
    # boundary. Reserve near-miss advice for lateral transport.
    delta = np.diff(trace.centers, axis=0)
    crossing = np.linalg.norm(delta[:, :2], axis=1) > np.abs(delta[:, 2])
    band = np.where(crossing[:, None], 0.020, 0.)
    warnings = []
    for part, points, radius in _sweep(scene, arm, trace):
        for solid in obstacles:
            # Like Fast-RUA, allow empty fingers to approach the pickup
            # target itself. Other obstacles still warrant a warning.
            if not scene.carried and solid.over(trace.centers[-1]):
                continue
            loaded = radius is not None
            over = solid.over(points, grow=radius or 0.)
            bottom = points[:, :1, 2] if loaded else points[:, :, 2]
            top = points[:, 1:, 2] if loaded else bottom
            gap = bottom - solid.top
            low = (gap[1:] <= band) & (top[1:] >= solid.bottom)
            entry = ~over[:-1] & over[1:] & low
            if entry.any():
                row, col = np.argwhere(entry)[0]
                k = int(row) + 1
                clearance = gap[k, 0 if loaded else col]
                risk = (f"only ~{1000 * clearance:.0f} mm estimated clearance above"
                        if clearance > 0 else "possible side contact with")
                warnings.append((clearance > 0, k, f"{part}: {risk} Thing#{solid.id} ({solid.label}) "
                                  f"at {k/(len(points)-1):.0%} of MoveJ"))
    if not warnings:
        return []
    return [f"Last measured geometry: {min(warnings)[2]}. Check the scene and preview a higher crossing."]
