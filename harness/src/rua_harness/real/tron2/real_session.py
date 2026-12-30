"""Official Fast-RUA episode tools for TRON2 through the authenticated SDK bridge."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NoReturn
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from rua_harness.benches.armhost import ArmHost, opening_of, point_of, vector_of
from rua_harness.benches.pose import angles_of, rotation_of, shown_angles
from rua_harness.errors import Refused
from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.motion.driver import GRIP_ACTIONS, HELD_SHIFT_M, REACH_DEG, REACH_M
from rua_harness.real.urai import texts
from rua_harness.robot import results as robot_results
from rua_harness.runtime.session import Session
from rua_harness.vision import overlay
from rua_harness.vision.cameras import check_cam

from . import CHAPTER_PROMPTS, MOBILE_PROMPT, DEFAULT_GRASP_OFFSET_MM, DEFAULT_PROMPT, GRASP_OFFSETS_MM, PROMPT_FOLDERS, carry, grasp_offset
from .calibration import Tron2Calibration
from . import native_actions as actions
from . import fast_snapshot
from .observer import CAMERAS, Tron2Observer
from .tabletop import MOVE_J_CHECKS, TableUnavailable, fit_table, is_mobile, table_from_record
from .snapshot import _SNAPSHOT_FILES, _WRIST_DEPTH_FILES, _WRIST_DEPTH_HEADER, load_snapshot


_ARMS = ("left", "right")
_MOVE_LABELS = {"move-j": "SDK MoveJ", "move-p": "SDK MoveP"}
# Fast-RUA's +X is the approach axis. Both OEM TCPs approach along -Z.
_SDK_FROM_RUA_TOOL = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
_GRASP_REFERENCE_POINT = "grasp_point"
_MOVE_J_RATE_RAD_S = 0.48  # Nominal rate for choosing the duration sent to OEM MoveJ.
_MOVE_J_MIN_S = 1.2
_MOVE_J_MAX_S = 4.5
_MOVE_P_DEFAULT_S = 2.0
_LIMX_FALLBACK_S = 3.5
# OEM DACH_TRON2A/xml/robot_grasper.xml: the two opposed jaw slides each travel
# from -0.0045 m to 0.0375 m, for 84 mm of relative travel at the pads.
_CLAW_TRAVEL_M = 0.084
_CLAW_CLOSE_GOAL = 0.05
_CLAW_STILL_OPEN = 0.90


class _BridgeError(RuntimeError):
    """Bridge or SDK feedback is unavailable or malformed."""


class _Bridge:
    def __init__(
        self,
        url: str,
        token: str,
        abort: Callable[[_BridgeError], NoReturn],
        transport: httpx.BaseTransport | None = None,
    ):
        parsed = urlsplit(url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or
                parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}):
            raise ValueError("TRON2 bridge URL must be an HTTP(S) origin without credentials")
        if not token:
            raise ValueError("A TRON2 bridge token is required")
        self._token = token
        self._abort = abort
        self.http = httpx.Client(
            base_url=url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=30.0,
            trust_env=False,
            transport=transport,
        )

    def request(self, method: str, path: str, *, data: dict | None = None, timeout=30.0) -> httpx.Response:
        headers = {_WRIST_DEPTH_HEADER: "1"} if path == "/capture" else None
        if headers and fast_snapshot.available():
            headers[fast_snapshot.HEADER] = fast_snapshot.FORMAT
        try:
            response = self.http.request(method, path, json=data, timeout=timeout, headers=headers)
        except httpx.HTTPError as cause:
            error = _BridgeError(f"{method} {path} failed: {type(cause).__name__}: {cause}")
            if isinstance(cause, (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ConnectTimeout)):
                self._abort(error)
            raise error from cause
        if response.status_code != 200:
            detail = response.text.replace(self._token, "[redacted]")
            error = _BridgeError(f"{method} {path} returned HTTP {response.status_code}: {detail}")
            if response.status_code == 401:
                self._abort(error)
            raise error
        return response

    def json(self, method: str, path: str, **kwargs) -> dict:
        response = self.request(method, path, **kwargs)
        try:
            value = response.json()
        except ValueError as error:
            raise _BridgeError(f"{method} {path} did not return a JSON object") from error
        if not isinstance(value, dict):
            raise _BridgeError(f"{method} {path} did not return a JSON object")
        return value


@dataclass(frozen=True)
class _ArmFeedback:
    grasp_xyz: np.ndarray
    wxyz: np.ndarray
    rotation: np.ndarray
    joints: tuple[float, ...]
    opening: float


def _vector(values, size: int, label: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise _BridgeError(f"Invalid SDK {label}") from error
    if array.shape != (size,) or not np.isfinite(array).all():
        raise _BridgeError(f"Invalid SDK {label}")
    return array


def _arm_feedback(state: dict, sdk_tcp_to_grasp_m: np.ndarray) -> dict[str, _ArmFeedback]:
    joints = _vector(state.get("joint_q_rad"), 16, "joint feedback")
    names = state.get("joint_names")
    if (not isinstance(names, list) or len(names) != 16 or
            any(not isinstance(name, str) or not name for name in names) or len(set(names)) != 16):
        raise _BridgeError("Invalid SDK joint names")
    grippers = state.get("grippers")
    if not isinstance(grippers, dict) or grippers.get("result") != "success":
        raise _BridgeError(f"Invalid SDK gripper feedback: {grippers}")
    arms = {}
    for index, arm in enumerate(_ARMS):
        pose = state.get(arm)
        if not isinstance(pose, dict):
            raise _BridgeError(f"Missing SDK {arm} TCP")
        xyz = _vector(pose.get("xyz_m"), 3, f"{arm} TCP position")
        wxyz = _vector(pose.get("wxyz"), 4, f"{arm} TCP quaternion")
        if not math.isclose(float(np.linalg.norm(wxyz)), 1.0, abs_tol=1e-3):
            raise _BridgeError(f"SDK {arm} TCP quaternion is not normalized")
        sdk_rotation = Rotation.from_quat(wxyz, scalar_first=True).as_matrix()
        grasp_xyz = xyz + sdk_rotation @ sdk_tcp_to_grasp_m
        opening = grippers.get(f"{arm}_opening")
        if (type(opening) not in (int, float) or not math.isfinite(opening) or
                not 0 <= opening <= 100):
            raise _BridgeError(f"Invalid SDK {arm} gripper opening")
        opening = float(opening) / 100.0
        arms[arm] = _ArmFeedback(grasp_xyz, wxyz, sdk_rotation @ _SDK_FROM_RUA_TOOL,
                                 tuple(map(float, joints[index * 7:(index + 1) * 7])), opening)
    return arms


def _claw_holding(goal: float | None) -> bool | None:
    # A bent soft tip can hold an object even when the encoder reaches zero.
    # Only the agent can identify the target in the before/after views.
    return False if goal == 1.0 else None


@dataclass
class _LiftCheck:
    snapshot: int = 0
    images: dict[str, np.ndarray] | None = None
    stamps: dict[str, int] | None = None
    rise_m: float = 0.0


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(Rotation.from_matrix(first.T @ second).magnitude() * 180 / math.pi)


_ALIGNED_TURN_DEG = 15.
_BRANCH_JUMP_DEG = 90.


def _local_orientations(requested, measured, adjust):
    """Shortest 3D rotation toward the readback. Euler differences are singular at pitch 90."""
    yield 0., requested
    if adjust:
        toward = Rotation.from_matrix(measured @ requested.T).as_rotvec()
        degrees = float(np.degrees(np.linalg.norm(toward)))
        if degrees > 1e-6:
            for step in sorted({min(degrees, 1.), min(degrees, 2.)}):
                yield step, Rotation.from_rotvec(toward * (step / degrees)).as_matrix() @ requested


class _RealObservationHost(ArmHost):
    """Reuse stock camera and segmentation tool behavior over checked snapshots."""

    public = ("look", "measure", "find", "to_world", "to_pixel", "camera", "image", "things")
    cams = CAMERAS

    def views(self, cams=None):
        views = self.session.observer.views
        return views if cams is None else {cam: views[cam] for cam in cams}

    def _look(self, *args, masks=None, **kwargs):
        if self.session._chapters and masks is not None:
            masks, skipped = self.session.observer.current_outlines(masks)
            picture = super()._look(*args, masks=masks, **kwargs)
            if skipped:
                picture.notes.append("Skipped outlines from an earlier frame. Re-measure the Thing or find it again.")
            return picture
        return super()._look(*args, masks=masks, **kwargs)

    def _to_world(self, cam, xy, *, z=None, pair=None):
        return self.session.observer.to_world(cam, xy, z=z, pair=pair)

    def _measure(self, target, *, cams="auto"):
        if self.session._chapters:
            from . import sight
            return sight.measure(self.session, target, cams, _SDK_FROM_RUA_TOOL, _CLAW_STILL_OPEN)
        return self.session.observer.measure(target, cams=cams)


class Tron2RealSession(Session):
    bench = "tron2-real"
    proxy = "rua_harness.real.tron2.tron2_proxy"

    def __init__(
        self,
        info: dict,
        bridge_url: str,
        bridge_token: str,
        calibration: Tron2Calibration,
        *,
        transport: httpx.BaseTransport | None = None,
    ):
        super().__init__(info)
        self.calibration = calibration
        self._prompt_version = self.info.get("prompt_version", DEFAULT_PROMPT)
        if self._prompt_version not in PROMPT_FOLDERS:
            raise ValueError(f"Unknown TRON2 prompt version: {self._prompt_version!r}")
        self._chapters = self._prompt_version in CHAPTER_PROMPTS
        if self._chapters:
            self.proxy = "rua_harness.real.tron2.chapter_proxy"
        self._grasp_offset_mm = grasp_offset(self._prompt_version, self.info.get("grasp_offset_mm"))
        if type(self._grasp_offset_mm) is not int or self._grasp_offset_mm not in GRASP_OFFSETS_MM:
            raise ValueError(f"TRON2 grasp_offset_mm must be one of {GRASP_OFFSETS_MM}")
        self.info["grasp_offset_mm"] = self._grasp_offset_mm
        # The selected grasp reference is fixed in the OEM TCP frame, along its approach axis.
        self._sdk_tcp_to_grasp_m = np.array([0.0, 0.0, -self._grasp_offset_mm / 1000.0])
        self._motion_backend = info.get("motion_backend", "move-j")
        self._limx = None
        if self._motion_backend == "limx" and not self._chapters:
            raise ValueError("limx requires --prompt tron2")
        self._symmetric_ik = self._motion_backend == "limx" or info.get("symmetric_ik") is True
        self._no_repeat_lift_hint = info.get("no_repeat_lift_hint") is True
        self._dec22_feedback = info.get("dec22_feedback") is True
        self._release_hint = info.get("release_hint") is True
        self._reach_m, self._reach_deg = (0.004, 3.0) if self._dec22_feedback else (REACH_M, REACH_DEG)
        if self._symmetric_ik and self._motion_backend == "move-p":
            raise ValueError("symmetric_ik requires MoveJ")
        if self._motion_backend not in (*_MOVE_LABELS, "limx"):
            raise ValueError("TRON2 motion_backend must be move-j, move-p or limx")
        self._ik = None
        self._alternatives = None
        self._table = None
        self._table_error = "no head observation"
        configured_duration = info.get("move_duration_s")
        self._fixed_duration = float(configured_duration) if configured_duration is not None else None
        if self._fixed_duration is not None and (
            not math.isfinite(self._fixed_duration) or self._fixed_duration <= 0
        ):
            raise ValueError("SDK move duration must be finite and positive")
        self._authorize_motion = info.get("allow_motion") is True
        self._bridge = _Bridge(bridge_url, bridge_token, self._stop_episode, transport)
        self._finished = False
        self._fault = None
        self._commands = 0
        self._clock = None
        self._widths = {}
        self._snapshots = 0
        self._snapshot_writer = None
        self._views_dirty = False
        self._new_turn = False
        self._arms = {}
        self._grip_goals: dict[str, float] = {}
        self._lift_checks: dict[str, _LiftCheck] = {}
        self.observer: Tron2Observer | None = None
        self.host = None

    def prompt_folder(self) -> str:
        return PROMPT_FOLDERS[self._prompt_version]

    def prompt_variant(self) -> str | None:
        if self._chapters or self._grasp_offset_mm == DEFAULT_GRASP_OFFSET_MM:
            return None
        return f"grasp{self._grasp_offset_mm}"

    @property
    def instruction(self) -> str:
        return self.info.get("instruction") or "Report what you can verify from the TRON2 cameras and state."

    def open(self, settings, rec, attach) -> None:
        self.rec, self._attach = rec, attach
        health = self._bridge.json("GET", "/health")
        provenance = self.calibration.provenance
        if (health.get("robot_accid") != provenance["robot_accid"] or
                health.get("calibration_sha256") != provenance["bundle"]["sha256"]):
            raise RuntimeError("TRON2 bridge robot identity or calibration bundle hash differs")
        if self._authorize_motion and health.get("allow_motion") is not True:
            raise RuntimeError("The TRON2 bridge has not enabled native motion")
        self._start = self._read_state()
        self._start_head = tuple(self._sdk_state["joint_q_rad"][14:])
        if self._authorize_motion and self._motion_backend == "move-j":
            from .alternatives import AlternativeSearch
            from .ik import Tron2EndpointIK

            if health.get("move_j_checks") != MOVE_J_CHECKS:
                raise RuntimeError("MoveJ requires a matching bridge with grasp-path and table checks")
            self._ik = Tron2EndpointIK(self.calibration)
            self._alternatives = AlternativeSearch(self.calibration, _SDK_FROM_RUA_TOOL, solver=self._ik)
        self._asked = {arm: angles_of(s.rotation) for arm, s in self._start.items()}
        if self._motion_backend == "limx":
            from .limx_motion import WristMemory
            from .limx_planner import LimXPlanner

            if self._authorize_motion and not health.get("limx_pose"):
                raise RuntimeError("Native MoveL/MoveP requires an updated TRON2 bridge")
            mac = health.get("limx_preview") == "mac-arm64-v1"
            self._bridge.batch_preview = (health.get("limx_batch") == 1 and fast_snapshot.enabled("BATCH_PREVIEW"))
            self._limx = LimXPlanner(self._sdk_state["joint_names"], self.calibration,
                                     bridge=self._bridge if mac else None)
            rec.event({"kind": "limx_preview_backend", "backend": "mac-arm64" if mac else "worker"})
            from .ik import Tron2EndpointIK

            if self._authorize_motion and not health.get("limx_actions"):
                raise RuntimeError("The Mac bridge must support LimX coordinated actions")
            limit = self.info.get("max_steps")
            self._clock = actions.ActionClock(actions.DEFAULT_STEPS if limit is None else limit, rec.event)
            self._wrist = WristMemory()
            # Prepare, not the arbitrary connection pose, is the home reference.
            model = Tron2EndpointIK(self.calibration)
            self._view_ik = model
            home = dict(self._sdk_state, joint_q_rad=[*actions.PREPARE, *self._start_head])
            for side in _ARMS:
                pos, quat = model.pose(side, home["joint_q_rad"])
                home[side] = dict(xyz_m=list(pos), wxyz=list(quat))
            self._prepare = _arm_feedback(home, self._sdk_tcp_to_grasp_m)
            self._asked = {arm: shown_angles(s.rotation) for arm, s in self._start.items()}
        self._refresh(settings.sam3_url)
        self.perception = self.observer.scene is not None
        # ArmHost's reading tools use only the observation and the scene.
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = self._start["left"].rotation, self._start["left"].grasp_xyz
        self.host = _RealObservationHost(self, {"start": {"tcp": pose}}, log=rec.event, attach=attach)
        if self._chapters:
            self.host.check_cam = check_cam
        self.host.scene = self.observer.scene
        if self.perception:
            self.host.scene.bind(self.host.views, hands={
                side: (lambda side=side: carry.pose(self._arms[side])) for side in _ARMS
            })
        self._first = {name: view.image for name, view in self.observer.views.items()}

    def _read_state(self) -> dict[str, _ArmFeedback]:
        state = self._bridge.json("GET", "/state")
        arms = _arm_feedback(state, self._sdk_tcp_to_grasp_m)
        self._arms = arms
        self._sdk_state = state
        self.rec.state({"command": self._commands, **self.verdict, **state})
        return arms

    def _refresh(self, sam3_url: str | None = None) -> None:
        response = self._bridge.request("GET", "/capture")
        parent = self.rec.dir / "snapshots"
        parent.mkdir(exist_ok=True)
        name = f"{self._snapshots + 1:04d}"
        try:
            with TemporaryDirectory(prefix=".capture-", dir=parent) as temporary, ZipFile(BytesIO(response.content)) as archive:
                files = archive.namelist()
                staged = Path(temporary) / name
                staged.mkdir()
                pngs = {}
                memory = "head.png.zst" in files and fast_snapshot.enabled("MEMORY_FRAMES")
                if memory:
                    if self._snapshot_writer is None:
                        self._snapshot_writer = fast_snapshot.SnapshotWriter()
                    metadata, frames, pngs = self._snapshot_writer.receive(archive, self.calibration, staged)
                elif "head.png.zst" in files:
                    metadata, pngs = fast_snapshot.restore(archive, self.calibration, staged)
                else:
                    names = set(files)
                    if len(files) != len(names) or not _SNAPSHOT_FILES <= names <= _SNAPSHOT_FILES | _WRIST_DEPTH_FILES:
                        raise ValueError("Unexpected files in TRON2 capture")
                    for file in files:
                        content = archive.read(file)
                        (staged / file).write_bytes(content)
                        if file.endswith(".png"):
                            pngs[file[:-4]] = content
                    if self._ik is not None or self._chapters:
                        metadata = json.loads(archive.read("snapshot.json"))
                if not memory:
                    frames = load_snapshot(self.calibration, staged)
                if self._ik is not None or self._chapters:
                    table = table_from_record(metadata["table"]) if "table" in metadata else None
                    # Never use a legacy circle or fit a new one from a mobile check frame.
                    if (self._prompt_version == MOBILE_PROMPT and table is not None and table.radius_m is not None
                            and is_mobile(self.calibration.provenance["robot_accid"])):
                        table = None
                        metadata["table_error"] = "Mobile mode requires a saved table height from the mobile bridge"
                    if (self._chapters and self._prompt_version != MOBILE_PROMPT
                            and not self._authorize_motion and table is None):
                        try:
                            table = fit_table(self.calibration, frames["head"])
                            metadata["table"] = table.record(frames["head"].timestamp_ns)
                        except TableUnavailable as exc:
                            metadata["table_error"] = str(exc)
                current = Tron2Observer(self.calibration, frames, self._attach, sam3_url, self.rec.event,
                                        multiview=self._chapters, sequence=self._snapshots + 1)
                staged.rename(parent / name)
        except (BadZipFile, KeyError, ValueError, TypeError, AttributeError, OSError, RuntimeError) as error:
            raise _BridgeError(f"Invalid TRON2 capture: {error}") from error
        if self.observer is None:
            self.observer = current
        else:
            self.observer.frames = current.frames
            self.observer.views = current.views
        if self.observer.scene is not None and fast_snapshot.use_png():
            sam = getattr(self.observer.scene, "sam", None)
            if hasattr(sam, "bind_snapshot_pngs"):
                sam.bind_snapshot_pngs((frames[cam].rgb, png) for cam, png in pngs.items())
        self._snapshots += 1
        self._views_dirty = False
        self._new_turn = False
        event = {"kind": "camera_capture", "snapshot": f"snapshots/{name}", "cameras": self.observer.report()}
        if self._ik is not None or self._chapters:
            self._table = table
            if table is None:
                self._table_error = metadata.get("table_error", "missing bridge table")
                event["table_error"] = self._table_error
            else:
                event["table"] = metadata["table"]
                event["table_fit_ns"] = metadata.get("table_fit_ns", frames["head"].timestamp_ns)
        self.rec.event(event)
        self._observe_lift()

    def _observe_lift(self) -> None:
        """Pair camera observations around a model-commanded lift, once per grasp."""
        for arm, check in list(self._lift_checks.items()):
            cams = ("head", f"{arm}_wrist")
            frames = self.observer.frames
            if check.images is None:
                check.snapshot = self._snapshots
                check.images = {cam: frames[cam].rgb for cam in cams}
                check.stamps = {cam: frames[cam].timestamp_ns for cam in cams}
                continue
            if check.rise_m <= 0 or any(frames[c].timestamp_ns <= check.stamps[c] for c in cams):
                continue
            rows = []
            for cam in cams:
                before, _ = overlay.render(check.images[cam], cam=f"{cam} before")
                after, _ = overlay.render(frames[cam].rgb, cam=f"{cam} after")
                rows.append(overlay.side_by_side([before, after]))
            width = max(row.shape[1] for row in rows)
            pair = np.vstack([np.pad(row, ((0, 0), (0, width - row.shape[1]), (0, 0))) for row in rows])
            caption = (f"{arm} grasp check, measured rise {check.rise_m * 1000:.1f} mm. "
                       "Left before, right after. Did the target follow the fingers and leave the support?")
            self._attach("lift_check", pair, caption)
            self.rec.event({"kind": "lift_check", "arm": arm, "rise_m": check.rise_m,
                            "before": f"snapshots/{check.snapshot:04d}",
                            "after": f"snapshots/{self._snapshots:04d}"})
            del self._lift_checks[arm]

    def _native(self, path: str, request: dict, *, timeout=30.0, cost=0) -> dict:
        if not self._authorize_motion:
            raise CallFailed("NotExecuted", "Motion is disabled for this TRON2 session")
        if self._clock:
            self._clock.require(cost)
        try:
            response = self._bridge.json("POST", path, data=request, timeout=timeout)
        except _BridgeError as error:
            self._stop_episode(error)
        if path == "/move-j" and response.get("result") == "not_executed":
            message = response["message"]
            self.rec.event({
                "kind": "ik_refused", "reason": response.get("reason", "self_collision"), "arm": request["side"],
                "dry_run": False, "stage": "bridge", "message": message, "table": response.get("table"),
                **response.get("details", response.get("self_collision", {})),
            })
            raise CallFailed("NotExecuted", message)
        self.rec.event({"kind": "sdk_motion", "operation": path, "request": request, "response": response})
        result = response.get("result")
        if result == "success" and response.get("success") is not False:
            self._commands += 1
            if self._clock:
                claw = response.get("grip_reply")
                if isinstance(claw, dict) and claw.get("result") == "success" and claw.get("success") is not False:
                    self._commands += 1
                self._clock.used += cost
                self.rec.event(dict(kind="action_steps", operation=path, steps=cost, **self.verdict))
            self._views_dirty = True
            return response
        message = response.get("message")
        if self._clock and result in {"not_executed", "rejected"} and not message:
            message = result
        if not isinstance(result, str) or not isinstance(message, str) or not message:
            self._stop_episode(_BridgeError(f"Invalid SDK response for {path}: {response}"))
        if self._clock and result in {"not_executed", "rejected"}:
            raise CallFailed("NotExecuted", "Native command refused: " + message)
        if path == "/limx-pose":
            # A generic controller error does not prove zero movement.
            self._views_dirty = True
            message = f"Controller returned {result}: {message}. Check actual state before continuing."
        raise CallFailed("RobotError", message)

    def _after_motion(self, arm: str) -> _ArmFeedback:
        try:
            return self._read_state()[arm]
        except _BridgeError as error:
            self._stop_episode(error)

    def _stop_episode(self, error: _BridgeError) -> NoReturn:
        self.fail(str(error))
        raise Stop(str(error)) from error

    def _scene_trace(self, trace):
        return trace

    def _limx_goto(self, arm, xyz, by, supplied, path, dry_run, grip, contact, gentle, *, suggest=True):
        from rua_harness.motion.driver import NEAR_ARM_M
        from .limx_motion import Search
        from .limx_planner import HZ, OfflineError

        if path not in ("auto", "line", "swing"):
            raise Refused("path must be auto, line or swing")
        if not all(v is None or math.isfinite(float(v)) for v in supplied):
            raise Refused("pitch, yaw and roll must be finite degrees")
        goal = None if grip is None else actions.opening(grip) / 100.
        feedback = self._read_state()
        before = feedback[arm]
        point = before.grasp_xyz.copy() if xyz is None else point_of(xyz)
        if by is not None:
            point = point + vector_of(by, "by")
        want, rotation, flip, kept = self._wrist.resolve(
            arm, self._asked[arm], before, supplied, self._grip_goals.get(arm, before.opening))
        if goal is not None and goal < .9:
            flip = False
        check = self._lift_checks.get(arm)
        if not dry_run and (self._views_dirty or (
                check and check.images is None and point[2] > before.grasp_xyz[2])):
            self._refresh()
        q = self._sdk_state["joint_q_rad"]

        def duration_for(base):
            if not gentle:
                return base
            turn = math.radians(_angle_deg(before.rotation, rotation))
            return actions.gentle_duration(base, np.linalg.norm(point - before.grasp_xyz), turn)

        duration = duration_for(self._fixed_duration or _MOVE_P_DEFAULT_S)
        move = robot_results.Move(arm, False, False, tuple(point), want, tuple(before.grasp_xyz),
                                  shown_angles(before.rotation), dry_run=dry_run)
        move.steps_left = self._clock.left
        log = dict(arm=arm, target_m=point.tolist(), requested_path=path, dry_run=dry_run,
                   grip=goal, contact=contact, gentle=gentle, duration_s=duration,
                   target_angles=want, start=q[:14], grasp_offset_mm=self._grasp_offset_mm)
        route = None
        if self._table is None:
            if self._prompt_version == MOBILE_PROMPT:
                message = (f"Table height unavailable ({self._table_error}). Reachability was not evaluated. "
                           "No motion sent. Moving the base will not update the saved height.")
                self.rec.event(dict(log, kind="limx_unavailable", reason="table_unavailable", message=message))
                raise CallFailed("NotExecuted", message)
            move.notes.append(f"No measured table: {self._table_error}. Take a fresh head view.")
        else:
            search = Search(self._limx, q, tuple(feedback[a].opening for a in _ARMS), self._table,
                            duration, _SDK_FROM_RUA_TOOL, self._sdk_tcp_to_grasp_m, self.rec.event, grip=goal)
            try:
                route, reasons = search.choose(arm, point, rotation, path, flip)
                # Retry only offline planning, never a dispatched SDK command.
                if route is None and self._fixed_duration is None:
                    duration = duration_for(_LIMX_FALLBACK_S)
                    self.rec.event(dict(log, kind="limx_duration_fallback",
                                        fallback_duration_s=duration, reasons=list(reasons)))
                    log["duration_s"] = search.duration = duration
                    route, reasons = search.choose(arm, point, rotation, path, flip)
                if route is None:
                    move.notes.extend(reasons)
                    if suggest:
                        move.alternatives = search.alternative(arm, point, want, rotation, path)
            except OfflineError as exc:
                self.rec.event(dict(log, kind="limx_unavailable", message=str(exc)))
                raise CallFailed("RobotError", f"LimX preview unavailable. No motion sent. {exc}") from exc
            finally:
                if hasattr(self._limx, "pending"):
                    self._limx.pending.clear()
        if route is None:
            self.rec.event(dict(log, kind="limx_refused", notes=move.notes, alternatives=move.alternatives))
            if dry_run:
                return move
            raise CallFailed("NotExecuted", str(move))
        plan = route.preview
        move.path = "line" if plan.method == "MoveL" else "swing"
        seconds = 0. if plan.skipped else (len(plan.samples) - 1) / HZ
        move.steps = max(actions.ticks(max(seconds, duration)) if not plan.skipped else 0,
                         GRIP_ACTIONS if goal is not None else 0)
        move.notes.append(f"{plan.method}, predicted {seconds:.2f} s.")
        if goal is not None:
            move.notes.append(f"Gripper goal {goal:.2f}.")
        if self._clock.left < move.steps:
            move.notes.append(f"Only {self._clock.left} action steps left.")
        if move.path == "swing":
            if path == "auto":
                move.notes.append("No straight route. " + reasons[0])
            move.notes.append(f"Predicted curve {100*plan.report['off_m']:.1f} cm off the line, "
                              f"{100*plan.report['dip_m']:.1f} cm below its lower end.")
        if route.flipped:
            move.notes.append(f"Open fingers turned half a turn. New yaw {shown_angles(route.rotation)[1]}°.")
        if kept:
            move.notes.append("Kept the previous half-turn while gripping.")
        if plan.report["arm_gap_m"] < NEAR_ARM_M:
            move.notes.append("Comes right next to the other arm on the way (they may touch).")
        scene = self.observer.scene
        if scene is not None:
            advice = carry.path_advice(scene, arm, self._scene_trace(plan.trace), dry_run=dry_run)
            move.notes.extend(note.replace("this MoveJ", "this " + plan.method) for note in advice)
        log.update(method=plan.method, tcp=plan.tcp, predicted_m=route.at.tolist(),
                   predicted_angles=route.angles, planned_s=seconds, flipped=route.flipped, **plan.report)
        self.rec.event(dict(log, kind="limx_selected"))
        if dry_run or plan.skipped:
            move.at, move.angles = tuple(route.at.tolist()), route.angles
            move.err_mm, move.err_deg = 1000 * route.error_m, route.error_deg
            move.reached = True
            move.notes.append(f"Predicted at {tuple(np.round(move.at, 4).tolist())} angles {move.angles}, "
                              f"error {move.err_mm:.1f} mm / {move.err_deg:.1f}°.")
            if plan.skipped:
                move.notes.append("Arm already at equivalent target.")
                if not dry_run and goal is not None:
                    result = self._gripper(arm, goal)
                    move.steps_left = self._clock.left
                    move.notes.extend(result.notes)
                move.moved = not dry_run and goal is not None
            return move

        request = dict(side=arm, method=plan.method, tcp=plan.tcp, duration_s=duration,
                       planned_s=seconds, start=q[:14])
        if goal is not None:
            request["grip"] = round(goal * 100)
        reply = self._native("/limx-pose", request, timeout=max(duration, seconds) + 30., cost=move.steps)
        move.steps_left = self._clock.left
        self._asked[arm] = self._wrist.remember(arm, want, route)
        after = self._after_motion(arm)
        if goal is not None:
            claw = reply.get("grip_reply") or {}
            if not isinstance(claw, dict) or claw.get("result") != "success" or claw.get("success") is False:
                raise CallFailed("RobotError", f"Arm accepted, gripper not confirmed: {claw}. Read state before continuing.")
            result = self._grip_result(arm, goal, before.opening, after, 0)
            move.notes.append(f"Measured opening {after.opening:.2f}, holding={result.holding}.")
            move.notes.extend(result.notes)
            check = self._lift_checks.get(arm)
        move.at, move.angles = tuple(after.grasp_xyz.tolist()), shown_angles(after.rotation)
        move.moved = True
        move.err_mm = float(1000 * np.linalg.norm(after.grasp_xyz - point))
        move.err_deg = _angle_deg(after.rotation, route.rotation)
        move.reached = move.err_mm <= 1000 * self._reach_m and move.err_deg <= self._reach_deg
        if goal is None and arm in self._widths:
            initial, previous = self._widths[arm]
            width = actions.width(after.opening)
            if abs(width - previous) > HELD_SHIFT_M:
                self._widths[arm] = (initial, width)
                if abs(width - initial) > HELD_SHIFT_M:
                    move.notes.append(f"Grip width changed from {previous*1000:.1f} to {width*1000:.1f} mm. Check visually.")
        actions.endpoint_feedback(move, route.at, before.grasp_xyz, after.grasp_xyz, contact)
        self.rec.event(dict(log, kind="sdk_pose_verification", actual_m=list(move.at),
                            estimated_lag_mm=move.lag_mm, blocked=move.blocked, steps=move.steps,
                            actual_angles=move.angles, reached=move.reached, motion_backend=plan.method,
                            error_m=move.err_mm / 1000., error_deg=move.err_deg))
        if move.halt == "Blocked":
            raise CallFailed("Blocked", f"{move}\nThe arm ran. Check the scene before continuing.")
        return self._motion_notes(move, arm, before, after, check, point)

    def _goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        self._check_arm(arm)
        if not self._authorize_motion and not (dry_run and self._limx is not None):
            raise CallFailed("NotExecuted", "Motion is disabled for this TRON2 session")
        if self._limx is not None:
            return self._limx_goto(arm, xyz, by, (pitch, yaw, roll), path, dry_run, grip, contact, gentle)
        if dry_run and self._motion_backend == "move-p":
            raise Refused("The SDK does not provide a read-only MoveP preview")
        if contact or gentle:
            raise Refused("Native TRON2 motion does not support contact or gentle toggles")
        if self._motion_backend == "move-j":
            if path not in {"auto", "swing"}:
                raise Refused("SDK MoveJ interpolates joints. Use path='auto' or 'swing'")
        elif path not in {"auto", "line"}:
            raise Refused("SDK MoveP uses path='auto' or 'line'")
        if grip is not None:
            raise Refused("Give gripper commands separately with robot.gripper(arm, opening)")
        feedback = self._read_state()
        before = feedback[arm]
        target = before.grasp_xyz.copy() if xyz is None else point_of(xyz)
        if by is not None:
            target = target + vector_of(by, "by")
        supplied = (pitch, yaw, roll)
        angles = tuple(current if value is None else float(value)
                       for current, value in zip(self._asked[arm], supplied))
        if not all(math.isfinite(value) for value in angles):
            raise Refused("pitch, yaw and roll must be finite degrees")
        if supplied == (None, None, None):
            target_rotation = before.rotation
            angles = angles_of(target_rotation)
            wxyz = before.wxyz
        else:
            target_rotation = rotation_of(*angles)
            wxyz = Rotation.from_matrix(target_rotation @ _SDK_FROM_RUA_TOOL.T).as_quat(scalar_first=True)
        sdk_rotation = target_rotation @ _SDK_FROM_RUA_TOOL.T
        sdk_target = target - sdk_rotation @ self._sdk_tcp_to_grasp_m
        target_log = {
            "arm": arm,
            "reference_point": _GRASP_REFERENCE_POINT,
            "grasp_offset_mm": self._grasp_offset_mm,
            "target_m": target.tolist(),
            "sdk_target_m": sdk_target.tolist(),
            "target_wxyz": wxyz.tolist(),
        }
        check = self._lift_checks.get(arm)
        # Normally the post-close look already supplied the baseline. Never use
        # a pre-close picture if the model commands the lift in the same cell.
        if check and check.images is None and not dry_run and target[2] > before.grasp_xyz[2]:
            self._refresh()
        advice = []
        symmetry_note = None
        duration = self._fixed_duration
        if self._motion_backend == "move-j":
            from .ik import IKUnreachable
            from .self_collision import MoveJPath, MoveJRefused, MoveJTrace

            target_log.update(path=path, snapshot=f"snapshots/{self._snapshots:04d}")
            if self._table is None:
                message = f"MoveJ table check: {self._table_error}. Use a fresh head view."
                self.rec.event({"kind": "ik_refused", **target_log, "reason": "table_unavailable",
                                "dry_run": bool(dry_run), "message": message})
                if not dry_run:
                    raise CallFailed("NotExecuted", message)
                move = self._endpoint_preview(arm, target, angles, before, False, None, None, ik_error=message)
                move.blocked = True
                return move
            scene = self.observer.scene
            trace = MoveJTrace() if scene is not None and scene.things() else None
            checks = MoveJPath(arm, path, self._grasp_offset_mm, self._table, trace)
            seed = self._sdk_state["joint_q_rad"]
            openings = (feedback["left"].opening, feedback["right"].opening)
            allow_flip = (
                self._symmetric_ik and any(v is not None for v in supplied)
                and before.opening >= _CLAW_STILL_OPEN
                and self._grip_goals.get(arm, 1.0) >= _CLAW_STILL_OPEN
            )
            delta = target - before.grasp_xyz
            vertical = path == "auto" and abs(delta[2]) > np.linalg.norm(delta[:2])
            # For an already aligned vertical approach, retain finger identity.
            # A repeated pre-swap command can itself be the distant orientation.
            opposite = target_rotation @ np.diag([1., -1., -1.])
            prefer_swap = vertical and allow_flip and _angle_deg(before.rotation, opposite) <= _ALIGNED_TURN_DEG
            aligned = vertical and (_angle_deg(before.rotation, target_rotation) <= _ALIGNED_TURN_DEG or prefer_swap)
            correct = aligned and allow_flip
            allow_flip = allow_flip and not aligned
            if self._symmetric_ik:
                target_log.update(symmetry_eligible=allow_flip or prefer_swap, symmetry_flipped=False)
            requested_angles = angles
            direct_prediction = None
            choices = (True,) if prefer_swap else ((False, True) if allow_flip else (False,))
            for flipped in choices:
                if flipped:
                    # Half-turn around the local approach axis, not world Z.
                    # The TCP-to-grasp vector is axial, so both positions stay fixed.
                    target_rotation = opposite
                    wxyz = Rotation.from_matrix(target_rotation @ _SDK_FROM_RUA_TOOL.T).as_quat(scalar_first=True)
                    angles = (angles[0], angles[1], angles[2] % 360.0 - 180.0)
                    target_log.update(requested_wxyz=target_log["target_wxyz"],
                                      target_wxyz=wxyz.tolist(), symmetry_attempted=True)
                try:
                    # Only search in memory. Recompute the SDK TCP from the same grasp point
                    # for each orientation, and validate every candidate from the same seed.
                    first_failure = None
                    for correction, candidate in _local_orientations(target_rotation, before.rotation, correct):
                        tcp, quat = sdk_target, wxyz
                        if correction:
                            sdk = candidate @ _SDK_FROM_RUA_TOOL.T
                            tcp = target - sdk @ self._sdk_tcp_to_grasp_m
                            quat = Rotation.from_matrix(sdk).as_quat(scalar_first=True)
                        try:
                            goals = self._ik.solve_candidates(arm, tcp, quat, seed)
                            for rank, goal in enumerate(goals, 1):
                                joints = _vector(goal, 14, "IK joint solution")
                                travel = float(np.rad2deg(np.abs(joints - seed[:14])).max())
                                try:
                                    report = self._ik.check_move_j(seed, joints, openings, checks)
                                    if aligned and travel >= _BRANCH_JUMP_DEG:
                                        raise MoveJRefused(f"Vertical move changes one joint by {travel:.1f} deg. "
                                                           "Preview a shorter step or realign at clearance.")
                                except MoveJRefused as failure:
                                    if first_failure is None:
                                        first_failure = (failure, joints)
                                    continue
                                break
                            else:
                                continue
                        except IKUnreachable as failure:
                            if first_failure is None:
                                first_failure = (failure, None)
                            continue
                        if rank > 1:
                            target_log["ik_candidate_rank"] = rank
                        target_log.update(path_check=report, max_joint_change_deg=travel)
                        if correction:
                            target_log.setdefault("requested_wxyz", target_log["target_wxyz"])
                            target_log.update(requested_sdk_target_m=target_log["sdk_target_m"],
                                              direct_refusal=str(first_failure[0]), correction_deg=correction,
                                              target_wxyz=quat.tolist(), sdk_target_m=tcp.tolist())
                            target_rotation = candidate
                            angles = angles_of(candidate)
                            symmetry_note = (f"Vertical approach adjusted {correction:.2f} deg toward measured "
                                             f"orientation, same grasp point. Max joint change {travel:.1f} deg.")
                        break
                    else:
                        failure, joints = first_failure
                        raise failure
                except (IKUnreachable, MoveJRefused) as error:
                    blocked = isinstance(error, MoveJRefused)
                    message = str(error) if blocked else f"SDK TCP: {error}"
                    if allow_flip and not flipped:
                        target_log["direct_refusal"] = message
                        if blocked:
                            direct_prediction = (joints, target_rotation)
                            target_log["direct_path_refusal"] = {"reason": error.reason, **error.details()}
                        continue
                    prediction = (joints, target_rotation) if blocked else None
                    details = ({"reason": error.reason, **error.details()} if blocked
                               else {"error_reference_point": "sdk_tcp"})
                    if flipped and not prefer_swap:
                        direct = target_log["direct_refusal"].rstrip(".")
                        message = f"Direct: {direct}. Finger exchange: {message}"
                        # A failed flip must not hide the requested pose's
                        # collision behind a second IK miss.
                        if direct_prediction is not None and not blocked:
                            details = target_log["direct_path_refusal"]
                            prediction = direct_prediction
                    return self._refused_move(
                        arm, target, requested_angles, feedback, seed, openings, dry_run,
                        target_log, details, message, error,
                        predicted=prediction if dry_run else None,
                    )
                break
            if flipped:
                swing = np.degrees(np.abs(joints - np.asarray(seed[:14])))
                target_log["max_joint_change_deg"] = float(swing.max())
                if swing.max() > 180.0:
                    message = (
                        f"Direct: {target_log['direct_refusal']}. Skipped automatic finger exchange: "
                        f"joint {int(swing.argmax()) % 7 + 1} would travel {swing.max():.1f} deg (>180)."
                    )
                    return self._refused_move(
                        arm, target, requested_angles, feedback, seed, openings, dry_run,
                        target_log, {"reason": "symmetry_detour"}, message,
                    )
                target_log["symmetry_flipped"] = True
                if prefer_swap:
                    symmetry_note = "Kept the closer equivalent finger orientation. " + (symmetry_note or "")
                else:
                    symmetry_note = (
                        f"Used finger exchange (180 deg about approach). Max joint change {swing.max():.1f} deg. "
                        "Wrist view follows the selected pose."
                    )
            if self._dec22_feedback:
                advice = carry.dec22_path_advice(scene, arm, trace)
            else:
                advice = carry.path_advice(scene, arm, trace, dry_run=dry_run)
            if advice:
                target_log["scene_advice"] = advice
            if dry_run:
                distance, turn = self._preview_error(arm, joints, seed, target, target_rotation)
                self.rec.event({"kind": "ik_preview", **target_log,
                                "error_m": distance, "error_deg": turn})
                preview = self._endpoint_preview(arm, target, angles, before, True, distance, turn)
                report = target_log["path_check"]
                preview.notes.append(f"Tool turn {_angle_deg(before.rotation, target_rotation):.1f} deg, "
                                     f"max joint change {travel:.1f} deg.")
                if report and "off_m" in report:
                    preview.notes.append(f"Predicted max deviation from straight path {1000 * report['off_m']:.1f} mm.")
                if report and report.get("tip_overlap_m", 0.) > 0:
                    preview.notes.append(f"Predicted fingertip contact: {1000 * report['tip_overlap_m']:.1f} mm "
                                         "model overlap with fitted top. Force is unknown.")
                if symmetry_note:
                    preview.notes.append(symmetry_note)
                preview.notes.extend(advice)
                return preview
            start = _ARMS.index(arm) * 7
            arm_goal = joints[start:start + 7]
            request = {"side": arm, "joints_rad": arm_goal.tolist(),
                       "path": path, "grasp_offset_mm": self._grasp_offset_mm}
            if duration is None:
                delta_rad = float(np.max(np.abs(arm_goal - before.joints)))
                duration = min(_MOVE_J_MAX_S, max(_MOVE_J_MIN_S, delta_rad / _MOVE_J_RATE_RAD_S))
            self.rec.event({"kind": "ik_solution", **target_log, "joints_rad": request["joints_rad"]})
        else:
            request = {arm: {"xyz_m": sdk_target.tolist(), "wxyz": wxyz.tolist()}}
            if duration is None:
                duration = _MOVE_P_DEFAULT_S
        # The bridge holds the other arm from its own current SDK feedback.
        request["duration_s"] = duration
        self._native(f"/{self._motion_backend}", request, timeout=duration + 30.0)
        after = self._after_motion(arm)
        distance = float(np.linalg.norm(after.grasp_xyz - target))
        turn = _angle_deg(after.rotation, target_rotation)
        reached = distance <= self._reach_m and turn <= self._reach_deg
        self._asked[arm] = angles if reached else angles_of(after.rotation)
        move = robot_results.Move(
            arm, reached, True, tuple(target), angles, tuple(after.grasp_xyz), shown_angles(after.rotation),
            err_mm=1000.0 * distance, err_deg=turn, path=_MOVE_LABELS[self._motion_backend],
        )
        self.rec.event({"kind": "sdk_pose_verification", **target_log,
                        "actual_m": after.grasp_xyz.tolist(), "reached": reached,
                        "motion_backend": self._motion_backend, "error_m": distance, "error_deg": turn})
        move.notes.extend(advice)
        return self._motion_notes(move, arm, before, after, check, target, symmetry_note)

    def _motion_notes(self, move, arm, before, after, check, target, symmetry_note=None):
        estimates = carry.estimates(self.observer.scene, arm)
        if estimates:
            item = estimates[0]
            center = tuple(round(x, 4) for x in item["center_m"])
            move.notes.append(f"If held without slip, Thing#{item['id']} center ~{center} m. Verify visually.")
        if symmetry_note:
            move.notes.append(symmetry_note)
        if check:
            rise = float(after.grasp_xyz[2] - before.grasp_xyz[2])
            if check.images is not None and target[2] > before.grasp_xyz[2] and rise > 0:
                check.rise_m += rise
                move.notes.append(f"Use robot.look(['head', '{arm}_wrist']) now to compare before/after lift.")
                if self._dec22_feedback and self._motion_backend == "move-j":
                    move.notes.append("Before crossing, print a dry run and inspect load and fingertip clearance.")
            else:
                self._lift_checks[arm] = _LiftCheck()
        return move

    def _preview_error(self, arm, joints, seed, target, target_rotation):
        sdk, wxyz = self._ik.pose(arm, np.concatenate((joints, seed[14:])))
        rotation = Rotation.from_quat(wxyz, scalar_first=True).as_matrix()
        grasp = sdk + rotation @ self._sdk_tcp_to_grasp_m
        return float(np.linalg.norm(grasp - target)), _angle_deg(rotation @ _SDK_FROM_RUA_TOOL, target_rotation)

    def _refused_move(self, arm, target, angles, feedback, seed, openings, dry_run,
                      target_log, details, message, error=None, *, predicted=None):
        """Report the original refusal and sampled options. Never dispatch a replacement."""
        from .alternatives import Request

        before = feedback[arm]
        request = Request(
            arm=arm, xyz=tuple(target), angles=angles, current_z=float(before.grasp_xyz[2]),
            q16=tuple(seed), openings=openings, offset_mm=self._grasp_offset_mm,
            path=target_log["path"], table=self._table,
            other_free=all(min(feedback[a].opening, self._grip_goals.get(a, 1.0)) >= _CLAW_STILL_OPEN
                           for a in _ARMS),
        )
        alternatives, stats = self._alternatives.suggest(request)
        self.rec.event({"kind": "ik_refused", **target_log, **details,
                        "dry_run": bool(dry_run), "message": message,
                        "alternatives": alternatives, "alternative_search": stats})
        if predicted is not None:
            joints, rotation = predicted
            distance, turn = self._preview_error(arm, joints, seed, target, rotation)
            move = self._endpoint_preview(arm, target, angles, before, False, distance, turn, collision=message)
        else:
            move = self._endpoint_preview(arm, target, angles, before, False, None,
                                          getattr(error, "rotation_error_deg", None), ik_error=message)
        move.alternatives = alternatives
        position = stats["position"]
        if position["status"] == "outside":
            move.notes.append(
                f"{arm} Grasp Point outside geometric reach even with orientation free "
                f"(at least {1000 * position['lower_bound_m']:.1f} mm short). "
                "Change XYZ. Rotating at this point cannot help."
            )
        elif position["status"] == "reachable":
            move.notes.append("Position-only IK found a fit. Orientation, path and collisions are separate.")
        else:
            move.notes.append("Position-only IK inconclusive. This does not prove XYZ is unreachable.")
        counts = stats["counts"]
        note = (f"Alternatives: {counts.get('ok', 0)}/{stats['tested']} passed, "
                f"{counts.get('outside', 0)} geometrically excluded, {counts.get('ik', 0)} IK misses, {counts.get('collision', 0)} self-collisions, "
                f"{counts.get('table_collision', 0)} table conflicts.")
        if stats["collisions"]:
            note += " " + ", ".join(f"{pair} ({n})" for pair, n in stats["collisions"].items())
        if not alternatives and position["status"] != "outside":
            note += " No hit on pitch 0..90 x full yaw at 15 deg, local grid or sampled nearby poses."
        if any(pose[1] != request.xyz for pose in stats["nearby"]):
            note += " Changed XYZ is a different target. Verify task fit, payload and clearance."
        move.notes.append(note)
        if not dry_run:
            move.dry_run = False
            raise CallFailed("NotExecuted", str(move)) from error
        return move

    @staticmethod
    def _endpoint_preview(arm, target, angles, before, reached, distance, turn, *,
                          collision=None, ik_error=None):
        error_mm = 1000.0 * distance if distance is not None else None
        notes = ([f"Grasp-point endpoint IK residual {error_mm:.2f} mm and {turn:.2f} degrees."]
                 if ik_error is None else [ik_error])
        if collision is not None:
            notes.insert(0, collision)
        elif reached:
            notes.append("Sampled MoveJ passed the path, body and fitted table checks. "
                         "Other obstacles, payload and OEM acceptance are unverified.")
        return robot_results.Move(
            arm, reached, False, tuple(target), angles, tuple(before.grasp_xyz), shown_angles(before.rotation),
            err_mm=error_mm, err_deg=turn, path="MoveJ preview", dry_run=True,
            blocked=collision is not None, notes=notes,
        )

    def _wait(self, n):
        result = self._clock.wait(n)
        self._views_dirty = True
        self.rec.event(dict(kind="action_steps", operation="wait", steps=result.steps, **self.verdict))
        return result

    def _home(self, arm="both"):
        if not self._authorize_motion:
            raise CallFailed("NotExecuted", "Motion is disabled for this TRON2 session")
        arms = _ARMS if arm in ("both", "all", None) else (arm,)
        for side in arms:
            self._check_arm(side)
        start = self.step
        notes = []
        current = self._read_state()
        heights = {a: self._sdk_state[a]["xyz_m"][2] for a in arms}
        stages = list(actions.prepare_stages(self._sdk_state["joint_q_rad"], arms, heights))
        stage_cost = actions.ticks(2.)
        self._clock.require(stage_cost * len(stages))
        try:
            # Folded and very low starts use the prescribed spread first.
            if len(stages) == 1:
                for side in arms:
                    if current[side].grasp_xyz[2] >= self._prepare[side].grasp_xyz[2] - .02:
                        continue
                    for dz in (.06, .04, .02):
                        args = (side, None, (0, 0, dz), shown_angles(current[side].rotation), "line")
                        preview = self._limx_goto(*args, True, None, False, False, suggest=False)
                        if preview.reached:
                            self._clock.require(preview.steps + stage_cost)
                            lift = self._limx_goto(*args, False, None, False, False, suggest=False)
                            if not lift.ok:
                                raise CallFailed("RobotError", f"Home lift incomplete: {lift}")
                            break
                    else:
                        notes.append(f"{side}: no straight lift. Checking the swing from here.")
            for stage, q in enumerate(stages):
                selected = "both" if len(arms) == 2 else arm
                target = q if selected == "both" else q[:7] if selected == "left" else q[7:]
                self._native("/move-j", dict(side=selected, prepare=True, path="swing",
                             grasp_offset_mm=self._grasp_offset_mm, duration_s=2.,
                             joints_rad=target.tolist()), cost=stage_cost)
                self._after_motion(arms[0])
                if stage + 1 < len(stages):
                    error = max(np.max(np.abs(self._arms[a].joints - q[i*7:i*7+7]))
                                for i, a in enumerate(_ARMS) if a in arms)
                    if error > np.deg2rad(1.):
                        raise CallFailed("RobotError", "Spread waypoint not reached. Prepare not sent.")
        except CallFailed as exc:
            if exc.kind == "Blocked":
                raise
            if self.step > start:
                raise CallFailed("RobotError", f"Home partially executed. Read current state. {exc}") from exc
            raise
        offsets = {}
        for side in arms:
            home, now = self._prepare[side], self._arms[side]
            offsets[side] = (1000 * float(np.linalg.norm(now.grasp_xyz - home.grasp_xyz)),
                             _angle_deg(now.rotation, home.rotation))
        result = robot_results.Homing(offsets, self.step - start, self._clock.left, notes)
        if result.ok:
            for side in arms:
                self._asked[side] = shown_angles(self._prepare[side].rotation)
                self._wrist.aim[side] = self._prepare[side].rotation.copy()
                self._wrist.alias.pop(side, None)
        self.rec.event(dict(kind="home", arms=offsets, steps=result.steps, **self.verdict))
        return result

    def _gripper(self, arm, opening, *, speed=50, force=50) -> robot_results.Grip | SimpleNamespace:
        self._check_arm(arm)
        if any(type(v) is not int or not 0 <= v <= 100 for v in (speed, force)):
            raise Refused("speed and force must be OEM integers in 0..100")
        native_opening = actions.opening(opening) if self._clock else round(100 * opening_of(opening))
        goal = native_opening / 100.0
        steps = GRIP_ACTIONS if self._clock else 1
        previous = self._arms[arm].opening if arm in self._arms else None
        self._native("/gripper", {"side": arm, "opening": native_opening, "speed": speed, "force": force}, cost=steps)
        return self._grip_result(arm, goal, previous, self._after_motion(arm), steps)

    def _grip_result(self, arm, goal, previous, after, steps):
        first_request = arm not in self._grip_goals
        previous = self._grip_goals.get(arm, previous)
        self._grip_goals[arm] = goal
        measured = after.opening
        grip = robot_results.Grip(
            arm=arm,
            opening=measured,
            width_m=actions.width(measured) if self._clock else measured * _CLAW_TRAVEL_M,
            holding=_claw_holding(goal),
            steps=steps,
            steps_left=self._clock.left if self._clock else None,
            goal=goal,
        )
        scene = self.observer.scene if self.observer is not None else None
        if self._clock:
            if goal == 1.:
                self._widths.pop(arm, None)
            else:
                self._widths[arm] = (grip.width_m, grip.width_m)
        if goal == 1. and measured < _CLAW_STILL_OPEN:
            grip.notes.append("Open stopped short. Check the fingers before moving.")
        if goal == 1. or (previous is not None and goal > previous):
            self._lift_checks.pop(arm, None)
            if scene is not None:
                scene.released(carry.pose(after), arm)
            if goal < 1.:
                grip.notes.append("Opening increased. Check visually whether the load was released.")
            return grip
        if goal <= _CLAW_CLOSE_GOAL and measured >= _CLAW_STILL_OPEN:
            self._lift_checks.pop(arm, None)
            return grip
        # A repeated setpoint must not replace a carried item with a nearby
        # destination, or restart a completed lift check.
        if first_request or goal < previous:
            self._lift_checks[arm] = _LiftCheck()
            if scene is not None and scene.things() and not scene._held_by(arm):
                scene.grasped(carry.pose(after), arm)
        if self._clock:
            grip.notes.append("Grasp unverified. Check visually, including at zero opening.")
            return grip
        # Stock Grip renders None as "the fingers did not close". Keep its
        # fields in a stdlib type importable by the isolated Harness worker.
        note = f"Grasp unverified. Soft tips may hold even at zero. Look at head and {arm}_wrist."
        repeated_goal = not first_request and goal == previous
        if not (self._no_repeat_lift_hint and repeated_goal):
            note += (
                " If contact looks plausible and the path is clear, keep closed for a small test lift "
                "and look again before deciding."
            )
        grip.notes.append(note)
        return SimpleNamespace(**vars(grip))

    @staticmethod
    def _check_arm(arm) -> None:
        if arm not in _ARMS:
            raise Refused("Use arm='left' or arm='right'")

    def _state(self):
        arms = self._read_state()
        result = {
            arm: {
                "tcp_m": s.grasp_xyz.tolist(),
                "pitch_yaw_roll_deg": shown_angles(s.rotation),
                "quaternion_wxyz": s.wxyz.tolist(),
                "joints_rad": s.joints,
                "opening": s.opening,
                "width_m": actions.width(s.opening) if self._clock else s.opening * _CLAW_TRAVEL_M,
                "requested_opening": self._grip_goals.get(arm),
                "holding": _claw_holding(self._grip_goals.get(arm)),
                "carry_estimates": carry.estimates(self.observer.scene if self.observer else None, arm),
            }
            for arm, s in arms.items()
        }
        result["head"] = {
            "joint_names": self._sdk_state["joint_names"][14:],
            "joints_rad": self._sdk_state["joint_q_rad"][14:],
        }
        if self._chapters:
            for arm, reading in arms.items():
                start = (self._prepare if self._clock else self._start)[arm]
                result[arm]["home_dist_m"] = float(np.linalg.norm(reading.grasp_xyz - start.grasp_xyz))
                result[arm]["home_turn_deg"] = _angle_deg(reading.rotation, start.rotation)
            result.update(step=self.step, step_limit=self.step_limit, table_z=self._table.center[2] if self._table else None)
        return result

    def _task(self):
        start = {arm: (tuple(s.grasp_xyz), shown_angles(s.rotation)) for arm, s in (self._prepare if self._clock else self._start).items()}
        return robot_results.TaskInfo(self.instruction, self.step if self._chapters else None, self.step_limit,
                                      start, self.info.get("task_name"), point="grasp point")

    def pictures_shown(self):
        super().pictures_shown()
        self._new_turn = True

    def dispatch(self, name: str, args: tuple, kwargs: Mapping):
        if self.over:
            raise Stop(self.over_text())
        try:
            if name in self.host.public:
                # Keep find -> look(masks=...) on one frame, unless the arm moved.
                overlay_current = self._chapters and kwargs.get("masks") is not None
                # A Thing can move without a command (e.g. rolling). A Mask,
                # unlike a Thing, is explicitly a reference to a particular image.
                target = args[0] if args else None
                remeasure = self._chapters and self._new_turn and (
                    (name == "measure" and isinstance(target, (robot_results.Thing, str)))
                    or (name == "find" and (kwargs.get("text") or (len(args) > 1 and args[1])))
                )
                if remeasure or (name == "look" and not overlay_current) or (name != "things" and self._views_dirty):
                    self._refresh()
                return self.host.dispatch(name, args, kwargs)
            actions = {"goto": self._goto, "gripper": self._gripper, "state": self._state, "task": self._task}
            if self._clock:
                actions.update(home=self._home, wait=self._wait)
                if self._prompt_version == MOBILE_PROMPT:
                    actions["drive"] = self._drive
            if name not in actions:
                raise Refused(f"robot.{name} is unavailable for the native TRON2 session")
            return actions[name](*args, **kwargs)
        except _BridgeError as error:
            raise CallFailed("RobotError", str(error)) from error
        except (Refused, ValueError, TypeError) as error:
            kind = "TypeError" if isinstance(error, TypeError) else "ValueError"
            raise CallFailed(kind, str(error)) from error

    def fail(self, message: str) -> None:
        self._fault = message
        self.errors.append(message)

    def over_text(self) -> str:
        if self._clock and not self._clock.left and not self._fault:
            return "TRON2 action step budget exhausted."
        return self._fault or "The TRON2 session has ended."

    def over_reason(self) -> str:
        return self.over_text()

    @property
    def step(self) -> int:
        return self._clock.used if self._clock else self._commands

    @property
    def step_limit(self) -> int | None:
        return self._clock.limit if self._clock else None

    @property
    def over(self) -> bool:
        return self._finished or self._fault is not None or (self._clock is not None and self._clock.left == 0)

    @property
    def verdict(self) -> dict:
        return {"step": self.step, "step_limit": self.step_limit}

    def start_pictures(self):
        return list(self._first.items())

    def frames(self) -> dict:
        # The Harness asks for recording frames after a motion cell. Record only
        # observations acquired by a tool since that motion, and never fetch here.
        if self._fault or self.observer is None or self._views_dirty:
            return {}
        return {name: view.image for name, view in self.observer.views.items()}

    def conclude(self, timeout_s: float) -> dict:
        self._finished = True
        return self.verdict

    def close(self) -> None:
        try:
            if self.observer is not None:
                self.observer.close()
        finally:
            if self._snapshot_writer is not None:
                self._snapshot_writer.close()
            self._bridge.http.close()
            if self._limx is not None:
                self._limx.close()
            if self._alternatives is not None:
                self._alternatives.close()

    def _chapter_card(self):
        lines = ["# Task card", "", f"Instruction: {self.instruction!r}"]
        if self._table:
            lines.append(f"Table top at its centre: z = {self._table.center[2]:.4f} m in base_Link (measured).")
        else:
            lines.append("Table height unavailable in this view.")
        lines.append("Measured start (the reach table assumes Prepare, with open grippers):")
        for side, arm in self._start.items():
            xyz, angles = tuple(round(float(x), 4) for x in arm.grasp_xyz), shown_angles(arm.rotation)
            lines.append(f"- {side}: grasp point {xyz}, pitch {angles[0]} yaw {angles[1]} roll {angles[2]}, "
                         f"gripper {arm.opening:.2f}")
        lines.append(f"Head joints (rad): {self._start_head}. Pictures 1–3: {', '.join(self._first)}. "
                     f"Depth at start: {', '.join(self.observer.depth_cameras)}.")
        if self._limx is not None:
            if not self._authorize_motion:
                lines.append("Observation only. Use dry_run=True to preview. Motion is disabled.")
            lines.append("LimX: line=MoveL, swing=MoveP, auto tries line first. Open fingers may turn half a "
                         "turn unless roll is given. A preview uses the local vendor planner. The controller "
                         "replans at execution. grip follows arm acceptance. home returns to Prepare, "
                         "not the connection pose. gentle extends long moves. lag_mm and blocked estimate "
                         "deviation from preview, not force. No mid-motion stall interrupt. contact suppresses "
                         "the final Blocked exception only, not controller errors.")
            lines.append(f"Action budget: {self.step_limit} steps at {actions.STEP_S:g} s per step. "
                         f"Standalone grip costs {GRIP_ACTIONS} steps. Grasp point: 30 mm beyond SDK TCP. "
                         "No automatic task evaluator.")
            return "\n".join(lines)
        elif not self._authorize_motion:
            lines.append("Observation only. Motion and motion previews are disabled.")
        else:
            mode = ("MoveJ, joint interpolation (auto or swing). Preview checks the sampled path."
                    if self._motion_backend == "move-j" else
                    "MoveP, point-to-point only. No straight-line mode or preview.")
            lines.append(f"Current TRON2 backend: {mode} Use gripper() separately. "
                         "home, wait, contact, gentle and stall detection are unavailable.")
            if self._symmetric_ik:
                lines.append("MoveJ may swap open fingers to reach an equivalent grasp. Check the reported angles.")
        lines.append("Grasp point: 30 mm beyond the SDK TCP. No automatic task evaluator or action-step limit.")
        return "\n".join(lines)

    def _legacy_card(self):
        if not self._authorize_motion:
            mode = "Observation only."
        elif self._motion_backend == "move-j":
            mode = (
                "robot.goto uses endpoint IK and OEM MoveJ with joint interpolation. The grasp-point path may curve. "
                "Use dry_run=True to check the endpoint and sampled path without sending a command."
            )
        else:
            mode = "robot.goto converts the grasp target for OEM Cartesian MoveP at the SDK TCP."
        if self._symmetric_ik and self._authorize_motion:
            mode += (
                " Symmetric IK on. For an explicit orientation with claw open (>=90%, also last goal if set),"
                " a refused pose may swap fingers by rotating 180 degrees about approach."
                " On aligned vertical auto moves, try up to 2 degrees toward measured orientation instead."
                " Preview reports this. Wrist images follow the selected pose. Omit angles to preserve orientation."
            )
        text = (
            f"# Task card\n\n{self.instruction}\n\n{mode}\n"
            "XYZ is the grasp point in base_Link metres (+X forward, +Y left, +Z up). "
            f"The grasp point for this episode is {self._grasp_offset_mm} mm forward of the OEM SDK TCP. "
            "Pitch 0/yaw 0 points forward, pitch 90/yaw 0 points down with jaws along +Y/−Y. "
            "Angles are in degrees. Command the left or right arm explicitly. "
            "Use robot.gripper(arm, opening, speed=50, force=50) separately. Opening 0 closed to 1 open. "
            "Speed and force are integer settings 0..100. "
            "State shows measured joints for both arms and the head, plus both arms' grasp points and openings. "
            "The head has RGB-D. Each wrist has RGB and uses depth when present in the snapshot. "
            "Soft fingertips may hold at zero opening. Verify grasp visually across a small lift. "
            "Never reopen solely because of the encoder or holding=None."
        )
        return text

    def card(self, settings):
        text = self._chapter_card() if self._chapters else self._legacy_card()
        if self._release_hint:
            text += (
                "\nWhen releasing an object, increase the gripper opening sufficiently to disengage both fingertips. "
                "Repeating the current opening does not release the object. Verify separation before withdrawing. "
                "After commanding release, call robot.look and end the cell. "
                "Inspect those images in the next reply before any withdrawal."
            )
        return text, {"task": self.info.get("task_name"), "motion_enabled": self._authorize_motion,
                      "symmetric_ik": self._symmetric_ik,
                      "motion_backend": self._motion_backend, "reference_point": _GRASP_REFERENCE_POINT,
                      "grasp_offset_mm": self._grasp_offset_mm}

    def tools(self):
        tools = deepcopy(super().tools())
        finish = next(tool["function"] for tool in tools if tool["function"]["name"] == "finish")
        finish["description"] = texts.FINISH
        status = finish["parameters"]["properties"]["status"]
        status["enum"] = ["done", *status["enum"]]
        status["description"] = texts.FINISH_STATUS
        finish["parameters"]["properties"]["summary"]["description"] = (
            "Report in English what was achieved, what was verified, and what remains incomplete or uncertain."
        )
        return tools

    def report(self, finish: dict | None) -> dict:
        return {**self.verdict, "success": None, "agent_report": finish, "evaluation": {"source": "none"},
                "motion_enabled": self._authorize_motion, "motion_backend": self._motion_backend,
                "symmetric_ik": self._symmetric_ik, "prompt_version": self._prompt_version,
                "no_repeat_lift_hint": self._no_repeat_lift_hint,
                "dec22_feedback": self._dec22_feedback, "release_hint": self._release_hint,
                "reach_m": self._reach_m, "reach_deg": self._reach_deg,
                "grasp_offset_mm": self._grasp_offset_mm, "sdk_commands": self._commands,
                "snapshots": self._snapshots, "calibration": self.calibration.provenance}

    def nudge_text(self) -> str:
        return texts.NUDGE

    def finished_text(self) -> str:
        return texts.FINISHED

    def timing_note(self) -> str:
        return "TRON2 stays on its last controller command while you think."
