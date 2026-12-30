"""Exercise the real session and original cell proxy, with an offline SDK/vision fixture."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pytest
import test_tron2_real_session as fixtures

from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.real.tron2 import grasp_offset
from rua_harness.real.tron2.mobile_bridge import MobileBase
from rua_harness.real.tron2.mobile_proxy import Robot
from rua_harness.real.tron2.mobile_session import MobileSession
from rua_harness.real.tron2.self_collision import MoveJTrace
from rua_harness.runtime.card import system_prompt


@pytest.fixture
def mobile():
    case = fixtures.Tron2RealSessionTest()
    case.setUpClass()
    case.setUp()
    original = case.bridge
    case.planar = [0, 0, 0]
    case.moves = []

    def handle(request):
        path = request.url.path
        if path == "/drive":
            case.moves.append(json.loads(request.content))
            case.planar = [0.25, 0, 90]  # deliberately short of the requested translation
            return httpx.Response(
                200,
                json=dict(
                    result="success",
                    seconds=1.25,
                    planar=case.planar,
                    drive=dict(blocked=True, reached=False, target=[0.30, 0], target_heading=90, notes=[]),
                ),
            )
        response = original(request)
        if path == "/state":
            return httpx.Response(200, json=dict(response.json(), planar=case.planar))
        return response

    try:
        case.bridge = handle
        with (
            patch.object(case.live, "Tron2RealSession", MobileSession),
            patch("rua_harness.real.tron2.limx_planner.LimXPlanner"),
        ):
            s = case.open_session("limx", prompt_version="tron2-mobile")
        yield Robot(s.dispatch), s, case
    finally:
        case.doCleanups()


def test_mobile_prompt(mobile):
    robot, session, _ = mobile
    assert session.proxy.endswith(".mobile_proxy")
    assert "robot.drive(" in system_prompt(session.prompt_folder())
    assert "robot.drive(" not in system_prompt("tron2")
    assert grasp_offset("tron2-mobile") == 30
    with pytest.raises(ValueError):
        grasp_offset("tron2-mobile", 42)
    assert robot.state().base == (0, 0)


def test_move_then_use_old_point(mobile):
    robot, session, case = mobile
    before = robot.to_world("head", (8, 6))
    np.testing.assert_allclose(before.xyz, [0.25, 1 / 6, 1.0], atol=1e-4)
    start = robot.state().left.at
    prediction = robot.drive(forward=0.3, turn=90, dry_run=True)
    assert prediction.target == (0.3, 0.0) and prediction.hand and not case.moves
    out = robot.drive(forward=0.3, turn=90)
    assert out.blocked and not out.reached and out.err_mm == pytest.approx(50)
    assert len(case.moves) == 1 and session._views_dirty
    assert robot.state().heading == pytest.approx(90)
    np.testing.assert_allclose(robot.state().left.at, [0.25 - start[1], start[0], start[2]])
    # Same object, now at a different pixel. Confirm fresh extrinsics on all cameras.
    for cam in case.live.CAMERAS:
        np.testing.assert_allclose(robot.to_world(cam, (7, 4), z=1).xyz, before.xyz, atol=1e-4)
    np.testing.assert_allclose(session._table.center, [0.0, -0.33, -0.475], atol=1e-8)
    trace = MoveJTrace(centers=np.zeros((2, 3)), fingertips=np.zeros((2, 2, 3)))
    np.testing.assert_allclose(session._scene_trace(trace).fingertips[0, 0], [0.25, 0, 0])
    with (
        patch("rua_harness.real.tron2.limx_motion.Search.alternative", return_value=[]),
        patch("rua_harness.real.tron2.limx_motion.Search.choose", return_value=(None, [])) as plan,
    ):
        move = robot.goto("left", before, yaw=45, dry_run=True)
        np.testing.assert_allclose(plan.call_args.args[1], [1 / 6, 0.0, 1.0], atol=1e-4)
        np.testing.assert_allclose(move.target, before.xyz)
        assert move.target_angles[1] == pytest.approx(45)
        robot.goto("left", by=(0.1, 0, 0), dry_run=True)
        np.testing.assert_allclose(plan.call_args.args[1], np.array(start) + [0.0, -0.1, 0.0])
    assert len(case.moves) == 1


def test_no_commands(mobile):
    robot, session, case = mobile
    for params in (
        dict(about=(0, 0), turn=30),
        dict(forward=4.01),
        dict(forward=0.3, heading=0),
        dict(dry_run="false"),
    ):
        with pytest.raises(CallFailed):
            robot.drive(**params)
    session._authorize_motion = False
    assert robot.drive(to=(0.2, 0.3), heading=-30, dry_run=True).target == (0.2, 0.3)
    with pytest.raises(CallFailed):
        robot.drive(forward=0.3)
    assert not case.moves


def test_lost_odometry_stops_episode(mobile):
    robot, session, case = mobile
    case.planar = None
    with pytest.raises(Stop):
        robot.drive(forward=0.3)
    assert session.over and not case.moves


def test_interrupt_is_not_retried():
    ctl = Mock()
    ctl.drive.side_effect = [None, KeyboardInterrupt()]
    base = MobileBase(ctl, Mock())
    with pytest.raises(RuntimeError, match="interrupted"):
        base.drive(dict(forward=0.3))
    with pytest.raises(RuntimeError, match="ended"):
        base.drive(dict(forward=0.3))
    assert ctl.drive.call_count == 2
    assert ctl.drive.call_args_list[0].kwargs["dry_run"]


def test_wrong_device_never_connects():
    sdk = Mock(accid="DACH_TRON2B_OTHER")
    with pytest.raises(ValueError, match="IDs differ"):
        MobileBase.load(SimpleNamespace(provenance={"robot_accid": "DACH_TRON2B_TEST"}), sdk, "test.invalid")
    sdk.request.assert_not_called()


def test_mobile_requires_no_gui_or_external_driver(monkeypatch, tmp_path):
    from pathlib import Path
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    sdk = Mock(accid="DACH_TRON2B_TEST")
    base = MobileBase.load(SimpleNamespace(provenance={"robot_accid": sdk.accid}), sdk, "test.invalid")
    assert base.pose() == (0., 0., 0.)
    assert base.controller.drive(forward=.3, dry_run=True).target == (.3, 0.)
    assert base.drive({"forward": .001})["result"] == "not_executed"
    base.interrupt()
    with pytest.raises(RuntimeError, match="ended"):
        base.drive({"forward": .3})
    sdk.request.assert_not_called()


def test_mobile_launch(monkeypatch):
    from rua_harness.real.tron2 import closed_loop

    def inspect(args):
        assert args.worker_host == "wA800"
        command = closed_loop._remote_command(args)
        for flag in (
            "--prompt tron2-mobile",
            "--motion-backend limx",
            "--grasp-offset-mm 30",
            "--max-turns 50",
            "--check",
        ):
            assert flag in command
        return 0

    monkeypatch.setattr(closed_loop, "_run", inspect)
    args = [
        "run",
        "--prompt",
        "tron2-mobile",
        "--max-turns",
        "50",
        "--check",
        "--instruction",
        "Move forward about 0.3 m and pick up the carrot.",
    ]
    with pytest.raises(SystemExit):
        closed_loop.main(args)
    assert closed_loop.main([*args, "--motion-backend", "limx"]) == 0


@pytest.mark.parametrize("check", [True, False])
def test_mobile_calibration_defaults_and_overrides(monkeypatch, check):
    from pathlib import Path
    from unittest.mock import Mock

    from rua_harness.real.tron2 import closed_loop

    run = Mock(return_value=0)
    monkeypatch.setattr(closed_loop, "_run", run)
    args = ["run", "--motion-backend", "limx", "--instruction", "Observe."]
    if check:
        args.append("--check")
    mobile = [*args, "--prompt", "tron2-mobile"]
    assert closed_loop.main(mobile) == 0
    opts = run.call_args.args[0]
    rel = Path("sp_vision/data/final_calibration_20261230_560/calibration_bundle.json")
    assert opts.calibration == opts.calibration_root / rel
    assert opts.remote_calibration == opts.remote_calibration_root / rel
    assert f"--calibration {opts.remote_calibration}" in closed_loop._remote_command(opts)
    assert closed_loop.main([*mobile, "--calibration", "local.json", "--remote-calibration", "worker.json"]) == 0
    opts = run.call_args.args[0]
    assert (opts.calibration, opts.remote_calibration) == (Path("local.json"), Path("worker.json"))
    assert closed_loop.main([*args, "--prompt", "tron2"]) == 0
    opts = run.call_args.args[0]
    assert opts.calibration is None and opts.remote_calibration is None


def test_drive_http_permissions():
    from threading import Thread

    from rua_harness.real.tron2.bridge import _Bridge, _BridgeServer

    bridge = _Bridge(SimpleNamespace(), Mock(), Mock(), [], False)
    base = Mock()
    base.closed.is_set.return_value = False
    base.drive.return_value = dict(result="success", planar=[0.293, 0, 0])
    with _BridgeServer(0, "test-key", bridge) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                data = dict(forward=0.3)
                assert client.post("/drive", json=data).status_code == 401
                client.headers["Authorization"] = "Bearer test-key"
                assert client.post("/drive", json=data).status_code == 404
                bridge.mobile = base
                assert client.post("/drive", json=data).status_code == 403
                base.drive.assert_not_called()
                bridge.allow_motion = True
                assert client.post("/drive", json=data).json()["planar"] == [0.293, 0, 0]
                base.drive.assert_called_once_with(data)
        finally:
            server.shutdown()
            thread.join()
    base.close.assert_called_once()

def test_operator_stop_does_not_queue_behind_drive(monkeypatch):
    from threading import Event, Thread
    from concurrent.futures import ThreadPoolExecutor
    from rua_harness.real.tron2 import mobile_chassis as ch
    from rua_harness.real.tron2.bridge import _Bridge, _BridgeServer

    sn = "DACH_TRON2B_TEST"
    calibration = SimpleNamespace(provenance={"robot_accid": sn})
    moving = Event()
    commands = []
    class Feed:
        def __init__(self, *args):
            self.done = Event()
            self.stamp = 1.
            self.first = True

        def start(self):
            pass

        def sample(self, now):
            self.stamp += .025
            row = dict(vx=0., wz=0., stamp=self.stamp)
            samples = [(now, row)]
            if self.first:
                samples.insert(0, (now-.25, dict(row, stamp=self.stamp-.25)))
                self.first = False
            return {"mode":dict(sn=sn, working_mode="developer_mode", working_mode_valid=True,
                                robot_state="ST_DEVED"), ch.BASE:row,
                    "samples":samples}

    monkeypatch.setattr(ch, "Feedback", Feed)
    def sdk(title, data, **kw):
        assert title == ch.DRIVE
        commands.append(data)
        if data != ch.ZERO:
            moving.set()
        return dict(accid=sn, data={"result":"success"})

    client = Mock(accid=sn, request=sdk)
    bridge = _Bridge(calibration, client, Mock(), [], False)
    bridge.mobile = MobileBase.load(calibration, client, "test.invalid")
    bridge.allow_motion = True
    with _BridgeServer(0, "worker", bridge) as server, ThreadPoolExecutor(1) as pool:
        server.stop_auth = b"Bearer operator"
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as api:
                operator = {"Authorization":"Bearer operator"}
                worker = {"Authorization":"Bearer worker"}
                assert api.post("/drive", json={"forward":.3}, headers=operator).status_code == 401
                assert api.post("/drive/stop", json={"robot_id":sn}, headers=worker).status_code == 401
                assert api.post("/drive/stop", json={"robot_id":"wrong"}, headers=operator).status_code == 400
                future = pool.submit(api.post, "/drive", json={"forward":.3}, headers=worker)
                assert moving.wait(1), future.result().text
                response = api.post("/drive/stop", json={"robot_id":sn}, headers=operator)
                assert response.json() == {"robot_id":sn,"sending":False}
                assert commands[-1] == ch.ZERO
                n = len(commands)
                assert future.result().status_code == 503
                assert api.post("/drive", json={"forward":.3}, headers=worker).status_code == 503
                for path in ("/move-j", "/move-p", "/limx-pose", "/gripper"):
                    response = api.post(path, json={}, headers=worker)
                    assert response.status_code == 503 and "session ended" in response.json()["error"]
                # A second operator stop must still be acknowledged.
                assert api.post("/drive/stop", json={"robot_id":sn}, headers=operator).status_code == 200
                assert len(commands) == n
        finally:
            server.shutdown()
            thread.join()


def test_operator_stop_invalidates_only_this_episode():
    from rua_harness.real.tron2.bridge import _Bridge

    sn = "DACH_TRON2B_TEST"
    calibration = SimpleNamespace(provenance={"robot_accid": sn, "bundle": {"sha256": "test"}})
    client = Mock(accid=sn)
    client.get_joint_state.return_value = [0.] * 14

    def episode():
        bridge = _Bridge(calibration, client, Mock(), [], False)
        bridge.mobile = MobileBase.load(calibration, client, "test.invalid")
        bridge.allow_motion = True
        bridge._claw_reading = Mock(return_value=None)
        bridge._wait_for_claw = Mock()
        return bridge

    old = episode()
    stop = {"robot_id": sn}
    hand = {"side": "left", "opening": 40}
    pose = dict(side="left", method="MoveL", tcp=[0, 0, 0, 1, 0, 0, 0],
                start=[0.] * 14, grip=40, duration_s=.01, planned_s=.01)

    def stop_after_arm(title, data, **kwargs):
        assert title == "request_movel"
        old.stop_drive(stop)
        return {"data": {"result": "success"}}

    client.request.side_effect = stop_after_arm
    with pytest.raises(RuntimeError, match="session ended"):
        old.limx_pose(pose)
    assert client.request.call_count == 1  # No paired release.
    assert not old.health()["allow_motion"]

    client.request.reset_mock(side_effect=True)
    client.request.return_value = {"data": {"result": "success"}}
    new = episode()
    assert new.health()["allow_motion"] and not new.mobile.closed.is_set()
    for action in (lambda: old.gripper(hand), lambda: old.limx_pose(pose),
                   lambda: old._motion("request_movej", {"time": 0})):
        with pytest.raises(RuntimeError, match="session ended"):
            action()
    client.request.assert_not_called()
    assert new.gripper(hand)["result"] == "success"
    client.request.assert_called_once()


def test_stop_during_gripper_feedback_blocks_dispatch():
    from rua_harness.real.tron2.bridge import _Bridge

    sn = "DACH_TRON2B_TEST"
    calibration = SimpleNamespace(provenance={"robot_accid": sn})
    client = Mock(accid=sn)
    bridge = _Bridge(calibration, client, Mock(), [], False)
    bridge.mobile = MobileBase.load(calibration, client, "test.invalid")
    bridge.allow_motion = True
    bridge._claw_reading = lambda *_: bridge.stop_drive({"robot_id": sn})
    with pytest.raises(RuntimeError, match="session ended"):
        bridge.gripper({"side": "left", "opening": 30})
    client.request.assert_not_called()
