"""Authenticated loopback bridge for the TRON2 SDK and synchronized cameras."""

from __future__ import annotations

from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
from threading import Lock
from time import monotonic, sleep, time_ns
from zipfile import ZipFile

import numpy as np
from websocket import WebSocketException

from .calibration import Tron2Calibration
from .live import LiveCaptureStream
from . import fast_snapshot
from .snapshot import _WRIST_DEPTH_HEADER, _snapshot_members
from .tabletop import MOVE_J_CHECKS, TABLE_PATH, TableUnavailable, TableTracker, mobile_table_path


_CLAW_STATE_REQUEST = "request_get_limx_2fclaw_state"
_CLAW_WAIT_S = 2.5
_CLAW_POLL_S = 0.10
_CLAW_READ_TIMEOUT_S = 0.25
_CLAW_STABLE_S = 0.30
_CLAW_OPENING_BAND = 1.0


def _sdk_module():
    from . import official_client
    return official_client


def _snapshot_archive(calibration, frames, table_info=None) -> bytes:
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, data in _snapshot_members(calibration, frames):
            if name == "snapshot.json" and table_info is not None:
                data = json.dumps({**json.loads(data), **table_info}, allow_nan=False).encode()
            archive.writestr(name, data)
    return output.getvalue()


def _number(value, label: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _vector(values, size: int, label: str) -> list[float]:
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"{label} must contain {size} numbers")
    return [_number(value, label) for value in values]


def _measured_poses(pose) -> dict:
    return {
        "left": {"xyz_m": pose.left_pos.tolist(), "wxyz": pose.left_quat.tolist()},
        "right": {"xyz_m": pose.right_pos.tolist(), "wxyz": pose.right_quat.tolist()},
    }


class _Bridge:
    def __init__(self, calibration, client, captures, joint_names, allow_motion: bool, table_path=None):
        self.calibration = calibration
        self.client = client
        self.captures = captures
        self.joint_names = list(joint_names)
        self.allow_motion = allow_motion
        self.mobile = None
        self.preview = None
        self.sdk_lock = Lock()
        self.tables = TableTracker(calibration, table_path)
        if allow_motion:
            from .self_collision import Tron2MoveJCollisionCheck

            self._move_j_collision = Tron2MoveJCollisionCheck(tuple(self.joint_names), calibration)

    def _check_mobile_motion(self) -> None:
        # Recheck at dispatch too. Stop can arrive during SDK feedback or between arm and claw.
        if self.mobile is not None and self.mobile.closed.is_set():
            raise RuntimeError("Mobile session ended. Start a new episode to resume motion.")

    def health(self) -> dict:
        return {
            "robot_accid": self.calibration.provenance["robot_accid"],
            "calibration_sha256": self.calibration.provenance["bundle"]["sha256"],
            "allow_motion": self.allow_motion and (self.mobile is None or not self.mobile.closed.is_set()),
            "move_j_checks": MOVE_J_CHECKS,
            "limx_pose": True, "limx_actions": True,
            "limx_batch": int(self.preview is not None and fast_snapshot.enabled("BATCH_PREVIEW")),
            "limx_preview": "mac-arm64-v1" if self.preview is not None else None,
        }

    def state(self) -> dict:
        with self.sdk_lock:
            joints = self.client.get_joint_state().tolist()
            poses = _measured_poses(self.client.get_move_pose())
            grippers = self.client.request(_CLAW_STATE_REQUEST, {})["data"]
            return {
                **({"planar": self.mobile.pose()} if self.mobile is not None else {}),
                "joint_q_rad": joints,
                "joint_names": self.joint_names,
                **poses,
                "grippers": grippers,
                "sampled_at_ns": time_ns(),
            }

    def capture(self, *, include_wrist_depth: bool, fast_rgbd=False) -> bytes:
        with self.sdk_lock:
            defer = (fast_rgbd and fast_snapshot.available() and fast_snapshot.enabled("DEFER_WRIST")
                     and isinstance(self.captures, LiveCaptureStream))
            if defer:
                frames = self.captures.capture(include_wrist_depth=include_wrist_depth, defer_wrist=True)
            else:
                frames = self.captures.capture(include_wrist_depth=include_wrist_depth)
            info = None
            if self.allow_motion or self.tables.path is not None:
                head = frames["head"]
                try:
                    table = self.tables.observe(head)
                except TableUnavailable as error:
                    info = {"table_error": str(error)}
                else:
                    info = {"table": table.record(self.tables.fitted_ns), "table_fit_ns": self.tables.fitted_ns}
        if fast_rgbd and fast_snapshot.available():
            return fast_snapshot.encode(self.calibration, frames, info, native_only=defer)
        return _snapshot_archive(self.calibration, frames, info)

    def drive(self, request: dict) -> dict:
        with self.sdk_lock:
            if self.mobile is None or not self.allow_motion:
                raise RuntimeError("Base motion disabled")
            return self.mobile.drive(request)

    def stop_drive(self, request: dict) -> dict:
        # /drive owns sdk_lock. Taking it here would queue stop behind motion.
        robot_id = self.calibration.provenance["robot_accid"]
        if request != {"robot_id": robot_id}:
            raise ValueError("Wrong chassis ID")
        self.mobile.interrupt()
        return {"robot_id": robot_id, "sending": False}

    def move_p(self, request: dict) -> dict:
        duration = _number(request.get("duration_s"), "duration_s")
        poses = {}
        for side in ("left", "right"):
            if side in request:
                supplied = request[side]
                if not isinstance(supplied, dict):
                    raise ValueError(f"{side} must be an SDK pose object")
                poses[side] = {
                    "xyz_m": _vector(supplied.get("xyz_m"), 3, f"{side}.xyz_m"),
                    "wxyz": _vector(supplied.get("wxyz"), 4, f"{side}.wxyz"),
                }
        if not poses:
            raise ValueError("Supply at least one arm pose")
        with self.sdk_lock:
            if len(poses) == 1:
                poses = {**_measured_poses(self.client.get_move_pose()), **poses}
            wire_pose = poses["left"]["xyz_m"] + poses["left"]["wxyz"] + poses["right"]["xyz_m"] + poses["right"]["wxyz"]
            return self._motion("request_movep", {"time": duration, "pos": wire_pose})

    def limx_pose(self, request: dict) -> dict:
        """One single-arm command using the 2.8.7 API, never a second motion on failure."""
        if not self.allow_motion:
            raise ValueError("Observation only")
        side, method = request.get("side"), request.get("method")
        if side not in ("left", "right") or method not in ("MoveL", "MoveP"):
            raise ValueError("Expected one arm and MoveL or MoveP")
        group = int(side == "right")
        tcp = _vector(request.get("tcp"), 7, "tcp")
        duration = _number(request.get("duration_s"), "duration_s")
        planned = _number(request.get("planned_s"), "planned_s")
        start = _vector(request.get("start"), 14, "start")
        if duration <= 0 or planned <= 0 or not np.isclose(np.linalg.norm(tcp[3:]), 1., atol=.001):
            raise ValueError("Invalid duration or TCP quaternion")
        grip = request.get("grip")
        if grip is not None and (type(grip) is not int or not 0 <= grip <= 100):
            raise ValueError("grip must be an integer percentage")
        if method == "MoveP":
            payload = {"target_group": group, "time": duration, "pos": tcp}
        else:
            payload = {"waypoints": [{"target_group": group, "execution_duration": duration,
                                      "execution_speed": 0., "execution_acc": 0.,
                                      "blending_radius": 0., "poses": tcp}]}
        with self.sdk_lock:
            # Same start agreement as Studio. A new state needs a new plan, never a replay.
            current = np.asarray(self.client.get_joint_state(), dtype=float)[:14]
            if current.shape != (14,) or not np.isfinite(current).all():
                raise ValueError("Invalid joint feedback")
            if np.max(np.abs(current - start)) > np.deg2rad(1.) + 1e-12:
                return {"result": "not_executed", "message": "Start changed since preview. Plan again."}
            key = side + "_opening"
            before = self._claw_reading(key, _CLAW_READ_TIMEOUT_S) if grip is not None else None
            started = monotonic()
            self._check_mobile_motion()
            reply = self.client.request("request_" + method.lower(), payload,
                                        timeout_sec=max(duration, planned) + 2.)["data"]
            if reply.get("result") == "success" and reply.get("success") is not False:
                if grip is not None:
                    # Never release on an arm rejection. The SDK has no atomic paired packet.
                    self._check_mobile_motion()
                    delay = monotonic() - started
                    try:
                        claw = self.client.request("request_set_limx_2fclaw_cmd", {
                            key: grip, side + "_speed": 50, side + "_force": 50})["data"]
                        if claw.get("result") == "success" and claw.get("success") is not False:
                            self._wait_for_claw(key, grip, before)
                    except (OSError, RuntimeError, KeyError, TypeError, ValueError, WebSocketException) as exc:
                        claw = {"result": "unknown", "message": str(exc)}
                    reply = dict(reply, grip_reply=claw, grip_delay_s=delay)
                sleep(max(0., started + max(duration, planned) - monotonic()))
            return reply

    def move_j(self, request: dict) -> dict:
        side = request.get("side")
        both = side == "both" and request.get("prepare") is True
        if not both and side not in ("left", "right"):
            raise ValueError("side must be left or right")
        duration = _number(request.get("duration_s"), "duration_s")
        joints = _vector(request.get("joints_rad"), 14 if both else 7, "joints_rad")
        start = 7 if side == "right" else 0
        from .self_collision import MoveJPath, MoveJRefused

        with self.sdk_lock:
            # The session uses the same fixed table for preview and dispatch.
            try:
                table = self.tables.table
                if table is None:
                    table = self.tables.observe(self.captures.capture(include_wrist_depth=False)["head"])
            except TableUnavailable as error:
                return {"result": "not_executed", "message": f"MoveJ table check: {error}",
                        "reason": "table_unavailable"}
            path = MoveJPath("left" if both else side, request.get("path"), request.get("grasp_offset_mm"), table)
            measured = self.client.get_joint_state()
            if measured.shape != (16,) or not np.isfinite(measured).all():
                raise RuntimeError("Invalid SDK joint feedback before MoveJ")
            target = measured[:14].copy()
            target[start:start + len(joints)] = joints
            grippers = self.client.request(_CLAW_STATE_REQUEST, {})["data"]
            if grippers.get("result") != "success":
                raise RuntimeError(f"Invalid SDK gripper feedback before MoveJ: {grippers}")
            openings = tuple(_number(grippers.get(f"{arm}_opening"), f"{arm} opening") / 100
                             for arm in ("left", "right"))
            if any(not 0 <= opening <= 1 for opening in openings):
                raise ValueError("SDK gripper openings must be in [0, 100]")
            try:
                report = self._move_j_collision.check(measured, target, openings, path)
            except MoveJRefused as error:
                return {"result": "not_executed", "message": str(error), "reason": error.reason,
                        "details": error.details(), "table": table.record(self.tables.fitted_ns)}
            response = self._motion("request_movej", {"time": duration, "joint": target.tolist()})
            return {**response, "path_check": report, "table": table.record(self.tables.fitted_ns)}

    def _motion(self, sdk_method: str, request: dict) -> dict:
        self._check_mobile_motion()
        reply = self.client.request(sdk_method, request)["data"]
        if reply.get("result") == "success" and request["time"] > 0:
            sleep(request["time"])
        return reply

    def gripper(self, request: dict) -> dict:
        side = request.get("side")
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        native = {
            f"{side}_opening": request.get("opening"),
            f"{side}_speed": request.get("speed", 50),
            f"{side}_force": request.get("force", 50),
        }
        if any(type(value) is not int or not 0 <= value <= 100 for value in native.values()):
            raise ValueError("opening, speed, and force use the OEM integer units")
        with self.sdk_lock:
            key = f"{side}_opening"
            before = self._claw_reading(key, _CLAW_READ_TIMEOUT_S)
            self._check_mobile_motion()
            reply = self.client.request("request_set_limx_2fclaw_cmd", native)["data"]
            if isinstance(reply, dict) and reply.get("result") == "success" and reply.get("success") is not False:
                self._wait_for_claw(key, native[key], before)
            return reply

    def _claw_reading(self, key: str, timeout_s: float) -> tuple[float, float] | None:
        try:
            data = self.client.request(_CLAW_STATE_REQUEST, {}, timeout_sec=timeout_s)["data"]
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, WebSocketException):
            return None
        if not isinstance(data, dict) or data.get("result") != "success":
            return None
        opening, stamp = data.get(key), data.get("timestamp")
        if type(opening) not in (float, int) or not 0 <= opening <= 100:
            return None
        if type(stamp) not in (float, int) or not isfinite(stamp):
            return None
        return float(opening), float(stamp)

    def _wait_for_claw(self, key: str, target: int, before: tuple[float, float] | None) -> None:
        deadline = monotonic() + _CLAW_WAIT_S
        initial, last_stamp = before if before is not None else (None, None)
        stable_since = None
        low = high = None
        started_moving = False
        while (remaining := deadline - monotonic()) > 0:
            reading = self._claw_reading(key, min(remaining, _CLAW_READ_TIMEOUT_S))
            now = monotonic()
            if reading is None or (last_stamp is not None and reading[1] <= last_stamp):
                stable_since = None
            else:
                opening, last_stamp = reading
                if initial is None:
                    initial = opening
                elif abs(opening - target) <= _CLAW_OPENING_BAND:
                    return
                else:
                    # Ignore a stable initial value while the device is still starting to move.
                    started_moving |= abs(initial - target) - abs(opening - target) > _CLAW_OPENING_BAND
                    if started_moving:
                        if stable_since is None or max(high, opening) - min(low, opening) > _CLAW_OPENING_BAND:
                            stable_since, low, high = now, opening, opening
                        else:
                            low, high = min(low, opening), max(high, opening)
                            if now - stable_since >= _CLAW_STABLE_S:
                                return
            if (remaining := deadline - monotonic()) > 0:
                sleep(min(_CLAW_POLL_S, remaining))

    def close(self) -> None:
        if self.mobile is not None:
            self.mobile.close()
        try:
            self.captures.close()
        finally:
            self.client.close()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 12
    disable_nagle_algorithm = True

    def parse_request(self):
        if not super().parse_request():
            return False
        if not fast_snapshot.enabled("KEEPALIVE"):
            self.close_connection = True
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) > 1:
            self._send(400, {"error": "Invalid request framing"})
            return False
        if self.command == "GET" and self.headers.get("Content-Length", "0") != "0":
            self._send(400, {"error": "GET body not supported"})
            return False
        return True

    def _send(self, status: int, value, content_type: str = "application/json") -> None:
        body = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
        if status != 200:
            self.close_connection = True
        self.send_response(status)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        supplied = self.headers.get("Authorization", "").encode("utf-8")
        if self.command == "POST" and self.path == "/drive/stop":
            if self.server.stop_auth and compare_digest(supplied, self.server.stop_auth):
                return True
        elif compare_digest(supplied, self.server.authorization):
            return True
        self._send(401, {"error": "A valid bridge bearer token is required"})
        return False

    def do_GET(self) -> None:
        if not self._authorized():
            return
        bridge = self.server.bridge
        try:
            if self.path == "/health":
                self._send(200, bridge.health())
            elif self.path == "/state":
                self._send(200, bridge.state())
            elif self.path == "/capture":
                wrist_depth = self.headers.get(_WRIST_DEPTH_HEADER) == "1"
                if self.headers.get(fast_snapshot.HEADER) == fast_snapshot.FORMAT and fast_snapshot.available():
                    data = bridge.capture(include_wrist_depth=wrist_depth, fast_rgbd=True)
                else:
                    data = bridge.capture(include_wrist_depth=wrist_depth)
                self._send(200, data, "application/zip")
            else:
                self._send(404, {"error": "Unknown bridge route"})
        except TimeoutError as error:
            self._send(504, {"error": str(error)})
        except (OSError, RuntimeError, ValueError, KeyError, WebSocketException) as error:
            self._send(503, {"error": str(error)})

    def do_POST(self) -> None:
        if not self._authorized():
            return
        bridge = self.server.bridge
        batch = self.path == "/limx-preview-batch"
        preview = self.path == "/limx-preview" or batch
        handler = {
            "/limx-preview": bridge.preview.plan if bridge.preview is not None else None,
            "/limx-preview-batch": bridge.preview.plan if bridge.preview is not None else None,
            "/drive/stop": bridge.stop_drive if getattr(bridge, "mobile", None) is not None else None,
            "/drive": bridge.drive if getattr(bridge, "mobile", None) is not None else None,
            "/move-p": bridge.move_p,
            "/limx-pose": bridge.limx_pose,
            "/move-j": bridge.move_j,
            "/gripper": bridge.gripper,
        }.get(self.path)
        if handler is None:
            self._send(404, {"error": "Unknown bridge route"})
            return
        if not preview and not bridge.allow_motion:
            self._send(403, {"error": "This bridge was started for observation only"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 64 * 1024:
                raise ValueError("Expected a small JSON request body")
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON request object")
            if not preview and self.path != "/drive/stop" and getattr(bridge, "mobile", None) is not None:
                bridge._check_mobile_motion()
            if batch:
                payloads = request.get("payloads")
                if not isinstance(payloads, list) or not 1 <= len(payloads) <= 3:
                    raise ValueError("Expected 1-3 offline previews")
                # Only Plan(), never an SDK endpoint. Preserve item boundaries and order.
                buf = BytesIO()
                for payload in payloads:
                    data = handler({"payload": payload})
                    buf.write(len(data).to_bytes(4, "big"))
                    buf.write(data)
                self._send(200, buf.getvalue(), "application/octet-stream")
            elif preview:
                self._send(200, handler(request), "application/octet-stream")
            else:
                self._send(200, handler(request))
        except TimeoutError as error:
            self._send(504, {"error": str(error)})
        except ValueError as error:
            self._send(400, {"error": str(error)})
        except (OSError, RuntimeError, KeyError, WebSocketException) as error:
            self._send(503, {"error": str(error)})


class _BridgeServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port: int, token: str, bridge: _Bridge):
        self.bridge = bridge
        self.stop_auth = None
        self.authorization = f"Bearer {token}".encode("ascii")
        super().__init__(("127.0.0.1", port), _Handler)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            self.bridge.close()


def make_bridge(
    calibration: Tron2Calibration,
    profile_path: Path,
    port: int,
    token: str,
    *,
    sdk_host: str,
    sdk_port: int = 5000,
    allow_motion: bool = False,
    preview=None,
    mobile=False,
    timeout_s: float = 15.0,
    max_camera_skew_ms: float | None = None,
) -> ThreadingHTTPServer:
    """Build a server bound to loopback. Pass port 0 to select an available port."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", token):
        raise ValueError("Generate the bridge token with secrets.token_urlsafe(32)")
    if mobile:
        path = mobile_table_path(calibration.provenance["robot_accid"])
        mobile_tables = TableTracker(calibration, path, height_only=True)
        mobile_tables.observe(None)  # Require a saved height before opening the SDK connection.
    sdk = _sdk_module()
    client = sdk.Tron2OfficialClient(
        host=sdk_host, port=sdk_port, accid=calibration.provenance["robot_accid"],
    )
    # The mobile 10 Hz wrist streams can be more than 30 ms out of phase.
    # Keep the per-camera RGB/depth and joint timestamp checks in live.py.
    if max_camera_skew_ms is None:
        max_camera_skew_ms = 60.0 if mobile else 30.0
    captures = LiveCaptureStream(calibration, profile_path, timeout_s, max_camera_skew_ms)
    bridge = _Bridge(calibration, client, captures, sdk.PROTOCOL_JOINT_NAMES, allow_motion,
                     table_path=None if mobile else TABLE_PATH)
    bridge.preview = preview
    if mobile:
        from .mobile_bridge import MobileBase
        robot = json.loads(profile_path.read_text())["robot"]
        options = {key: robot[key] for key in ("status_port", "pivot_m") if key in robot}
        bridge.mobile = MobileBase.load(calibration, client, sdk_host, **options)
        bridge.tables = mobile_tables
    try:
        client.connect()
        return _BridgeServer(port, token, bridge)
    except Exception:
        bridge.close()
        raise
