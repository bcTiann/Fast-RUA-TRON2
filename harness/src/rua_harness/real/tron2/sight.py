"""Optional evidence for chapter-mode measure(). No actuation or object tracker."""
from __future__ import annotations

import time

import numpy as np
from rua_harness.benches.pose import rotation_of
from rua_harness.robot.results import Thing
from rua_harness.vision import rgbd, scene as dojo
from rua_harness.vision.cameras import Camera


def _support(thing, scene, table):
    """Use the measured bottom and current observations, never a simulated support ID."""
    x, y, _ = thing.center
    bottom = thing.on_z
    if bottom is None:
        return
    if table is not None and (table.radius_m is None
                              or np.linalg.norm(np.array([x, y]) - table.center[:2]) <= table.radius_m):
        height = table.height(x, y)
        if abs(bottom - height) <= dojo.ON_TABLE:
            thing.on, thing.on_z = "table", round(float(height), 4)
            return
    best = None
    for rec in scene.records.values():
        base = rec.thing
        if (base.id == thing.id or base.id in scene.carried or rec.moved is not None
                or not base.found or base.top is None or not base.size
                or base.step is None or base.step != thing.step or base.center[2] >= thing.center[2]
                or abs(bottom - base.top) > dojo.STACK_GAP):
            continue
        if dojo._box_gap((x, y, base.center[2]), base.center, base.size, base.grip_yaw or 0.) > .01:
            continue
        if best is None or abs(base.top - bottom) < abs(best.top - bottom):
            best = base
    if best is not None:
        thing.on, thing.on_z = f"Thing#{best.id}", best.top


def _carry_before(scene, target):
    # DepthScene rebases its carry transform on a successful remeasurement.
    if isinstance(target, Thing) and target.id in scene.carried:
        rec = scene.records.get(target.id)
        if rec is not None:
            predicted = scene._place(target.id, rec)
            if predicted is not None:
                return scene.by_hand.get(target.id), predicted, rec.thing.center_xyz
    return None


def _carry_note(thing, prior, arms):
    if prior is None:
        return None
    arm, predicted, last = prior
    error = float(np.linalg.norm(predicted - thing.center))
    if error > rgbd.MOVED:
        thing.notes.append(f"Measured centre is {1000*error:.0f} mm from the no-slip estimate. "
                           "Check the outline and fingers before assuming it is still held.")
    elif (arm in arms and np.linalg.norm(predicted - last) > rgbd.MOVED
          and dojo._box_gap(arms[arm].grasp_xyz, thing.center, thing.size,
                            thing.grip_yaw or 0.) <= dojo.HELD_GAP):
        thing.notes.append(f"Consistent with being held by {arm}. Verify in the pictures.")
        if thing.on.startswith("z "):
            thing.on = f"possibly held by {arm}"
    return error


def _robot(checker, q, openings):
    import mujoco
    from .self_collision import _CLAW_OPEN_RAD

    model = checker._model
    data = mujoco.MjData(model)
    # Only the robot matters for these rays. Do not leave the movable table at the origin.
    if model.nmocap:
        data.mocap_pos[:, 2] = -10.
    data.qpos[checker._sdk_qpos] = q
    for indices, opening in zip(checker._claw_qpos, openings, strict=True):
        data.qpos[indices] = checker._claw_signs * (_CLAW_OPEN_RAD * opening)
    mujoco.mj_forward(model, data)
    return data


def _visibility(checker, data, camera, solid, depth=None):
    """Sample the projected solid. Only arm geometry in front can hide it."""
    import mujoco

    region, _ = dojo.silhouette(camera, solid)
    if region is None or not region.any():
        return 0., {}
    y, x = np.nonzero(region)
    pick = np.linspace(0, len(y) - 1, min(len(y), 384), dtype=int)
    y, x = y[pick], x[pick]
    rays = camera.rays(np.column_stack((x, y)))
    model = checker._model
    base = checker._base_id
    rot = data.xmat[base].reshape(3, 3)
    origin = data.xpos[base] + rot @ camera.position
    ignore = checker._wrists.get(camera.name.removesuffix("_wrist"), -1)
    ids, distances = np.empty(len(x), np.int32), np.empty(len(x))
    mujoco.mj_multiRay(model, data, origin, (rays @ rot.T).ravel(), None, True, ignore,
                       ids, distances, None, len(x), 4.)
    z = distances * (rays @ camera.axis)
    front = float(camera.project(solid)[1].min())
    blocked = (ids >= 0) & checker._arm_geoms[ids] & (z > 0) & (z < front)
    if depth is not None:
        observed = depth[y, x]
        blocked &= np.isfinite(observed) & (observed > 0) & (observed < front)
    hits = model.geom_bodyid[ids[blocked]]
    cover = {}
    for arm in ("left", "right"):
        shoulder = model.body(f"proximal_pitch_{arm[0].upper()}_Link").id
        count = 0
        for body, n in zip(*np.unique(hits, return_counts=True)):
            while body and body != shoulder:
                body = model.body_parentid[body]
            if body == shoulder:
                count += int(n)
        if count:
            cover[arm] = count / len(x)
    # Count projected area outside the frame as hidden (not the number of
    # corners outside it). Match RoboDojo's area metric for framing.
    inside = dojo._free_share(camera, solid, np.zeros_like(region))
    return float(inside * (1 - blocked.mean())), cover


def _joints(session, frame):
    positions = dict(zip(session._sdk_state["joint_names"], session._sdk_state["joint_q_rad"], strict=True))
    for spec in session.calibration.cameras.values():
        for ros, urdf in spec.ros_to_urdf:
            if ros in frame.joints:
                positions[urdf] = frame.joints[ros]
    return [positions[name] for name in session._sdk_state["joint_names"]]


def _hover(session, thing, solid, sdk_from_tool, openings, free, report):
    from scipy.spatial.transform import Rotation
    from .ik import IKUnreachable
    from .self_collision import MoveJPath, MoveJRefused, _WRIST_TO_SDK_TCP_M

    views = session.observer.views
    target = np.array([*thing.center[:2], thing.top])
    rotation = rotation_of(90., 180., 0.)
    sdk = rotation @ sdk_from_tool.T
    quat = Rotation.from_matrix(sdk).as_quat(scalar_first=True)
    seed = _joints(session, session.observer.frames["head"])
    offset = session._sdk_tcp_to_grasp_m
    checker = session._limx.checker
    for arm in sorted(free, key=lambda a: (a == "left") != (target[1] >= 0)):
        name = arm + "_wrist"
        view = views[name]
        mount = session.calibration.cameras[name].mount_cv
        lens = sdk @ (mount[:3, 3] - _WRIST_TO_SDK_TCP_M - offset)
        axis = sdk @ mount[:3, 2]
        if axis[2] >= 0:
            continue
        cam = view.camera
        fit = np.sqrt(cam.fx * cam.fy * thing.size[0] * thing.size[1]
                      / (dojo.HOVER_SHARE * cam.width * cam.height))
        distance = max(fit, (dojo.HOVER_ABOVE + lens[2]) / -axis[2])
        point = np.round(target - distance * axis - lens, 4)
        trial = {"arm": arm, "xyz": point.tolist()}
        report["previews"].append(trial)
        try:
            # As in RoboDojo, check this viewpoint, not a path to it. Use a
            # zero-length collision query so no arbitrary interpolation is tested.
            goal = session._view_ik.solve(arm, point - sdk @ offset, quat, seed)
            q = np.asarray([*goal, *seed[14:]])
            path = MoveJPath(arm, "auto", session._grasp_offset_mm, session._table)
            checker.check(q, q[:14], openings, path)
        except (IKUnreachable, MoveJRefused) as exc:
            trial["reason"] = str(exc)
            continue
        data = _robot(checker, q, openings)
        keyed = dict(zip(session._sdk_state["joint_names"], q, strict=True))
        ros = {a: keyed[b] for a, b in session.calibration.cameras[name].ros_to_urdf}
        pose = session.calibration.pose_cv(name, ros)
        wrist = Camera.from_cv(name, session.observer.frames[name].matrix, pose, cam.width, cam.height)
        for camera in (views["head"].camera, wrist):
            trial[camera.name] = _visibility(checker, data, camera, solid)[0]
        if min(trial["head"], trial[name]) >= dojo.LOOK_CLEAR:
            xyz = tuple(float(x) for x in point)
            return f"robot.goto('{arm}', {xyz}, pitch=90, yaw=180, roll=0, path='auto', dry_run=True)"
    return None


def _advise(session, thing, sdk_from_tool, openings, free, report):
    obs = session.observer
    checker = session._limx.checker
    solid = dojo.solid_points(thing.center, thing.size, thing.grip_yaw, thing.round,
                              thing.top - thing.size[2], thing.top)
    for name in obs.depth_cameras:
        view = obs.views[name]
        data = _robot(checker, _joints(session, obs.frames[name]), openings)
        _, cover = _visibility(checker, data, view.camera, solid, view.depth)
        report["cover"][name] = cover
        for arm, share in cover.items():
            if share >= dojo.HIDDEN_WARN:
                thing.notes.append(f"Possibly partly hidden by the {arm} arm in {name}.")
    if thing.id in obs.scene.carried or not free or session._table is None:
        return
    if any(name.endswith("_wrist") for name in thing.views) and not thing.warning:
        return
    command = _hover(session, thing, solid, sdk_from_tool, openings, free, report)
    if command:
        report["suggestion"] = command
        hint = f"Check a possible closer view: {command}. After moving, re-measure Thing#{thing.id}."
        thing.warning = " ".join(filter(None, (thing.warning, hint)))


def measure(session, target, cams, sdk_from_tool, still_open):
    observer = session.observer
    scene = observer.scene
    prior = _carry_before(scene, target) if scene is not None else None
    thing = observer.measure(target, cams=cams)
    if not isinstance(thing, Thing) or not thing.found or not thing.size or thing.top is None:
        return thing
    start = time.monotonic()
    _support(thing, scene, session._table)
    error = _carry_note(thing, prior, session._arms)
    report = dict(kind="measure_context", id=thing.id, frames=thing.frame_ids, on=thing.on,
                  carry_error_m=error, cover={}, previews=[])
    if session._limx is not None:
        arms = ("left", "right")
        free = [a for a in arms if min(session._arms[a].opening, session._grip_goals.get(a, 1.)) >= still_open
                and not scene._held_by(a) and a + "_wrist" in observer.depth_cameras]
        openings = tuple(session._arms[a].opening for a in arms)
        try:
            _advise(session, thing, sdk_from_tool, openings, free, report)
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            report["unavailable"] = str(exc)
    report["s"] = round(time.monotonic() - start, 4)
    session.rec.event(report)
    return thing
