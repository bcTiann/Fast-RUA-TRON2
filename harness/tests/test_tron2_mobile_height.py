"""Offline 560 calibration, arm-local collision guard and planner feedback."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from test_tron2_mobile import mobile  # noqa: F401
from test_tron2_move_j_collision import _NEAR, _START

from rua_harness.kernel.host import CallFailed
from rua_harness.real.tron2 import calibration, closed_loop, live, snapshot, tabletop
from rua_harness.real.tron2.bridge import _sdk_module
from rua_harness.real.tron2.self_collision import MoveJPath, TableCollision, Tron2MoveJCollisionCheck


def test_manual_height_only(tmp_path, monkeypatch):
    path = tmp_path / "tron2_table_TEST.json"
    old = tmp_path / "206.json"
    old.write_text("unchanged")
    monkeypatch.setattr(tabletop, "TABLE_PATH", old)
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [.56, 0., .3]
    cal = SimpleNamespace(provenance={"robot_accid": "DACH_TRON2B_TEST", "bundle": {"sha256": "560"}},
                          pose_cv=lambda *_: pose)
    head = SimpleNamespace(timestamp_ns=123, joints={}, depth=np.zeros((240, 320)),
                           matrix=np.array([[230., 0., 160.], [0., 230., 120.], [0., 0., 1.]]))
    head.depth[90:130] = .735  # Narrow strip, insufficient for a footprint.
    monkeypatch.setattr(calibration, "Tron2Calibration", lambda *_: cal)
    monkeypatch.setattr(live, "capture_live", lambda *_: pytest.fail("live capture"))
    monkeypatch.setattr(snapshot, "load_snapshot", lambda *_: {"head": head})
    monkeypatch.setattr(tabletop.cv2, "minEnclosingCircle", lambda *_: pytest.fail("circle fit"))
    args = ["calibrate-table", "--prompt", "tron2-mobile", "--snapshot", str(tmp_path)]
    assert closed_loop.main(args) == 0
    saved = path.read_bytes()
    assert set(json.loads(saved)) == {"local_z_m", "head_timestamp_ns", "robot", "bundle"}
    head.depth[:] = 0.
    tracker = tabletop.TableTracker(cal, path, height_only=True)
    assert tracker.observe(head).height(.8, -.25) == pytest.approx(-.435)
    assert closed_loop.main(args) == 2
    assert path.read_bytes() == saved
    head.depth[90:130] = .7
    assert closed_loop.main(args) == 0
    assert json.loads(path.read_text())["local_z_m"] == pytest.approx(-.4)
    assert old.read_text() == "unchanged"
    cal.provenance["bundle"]["sha256"] = "other"
    with pytest.raises(tabletop.TableUnavailable, match="calibrate-table"):
        tabletop.TableTracker(cal, path, height_only=True).observe(head)


def test_local_height_follows_arm_frame(mobile):  # noqa: F811
    robot, session, case = mobile
    guard = tabletop.Tabletop.local_height(-.435)
    case.table_metadata = {"table": guard.record(123)}
    session._refresh()
    assert session._table == guard
    robot.drive(forward=.3, turn=90)
    robot.state()
    assert session._table == guard
    session._refresh()
    assert session._table == guard


@pytest.mark.parametrize("dry_run", [True, False])
def test_missing_height_is_not_ik_failure(mobile, dry_run):  # noqa: F811
    robot, session, case = mobile
    case.table_metadata = {"table_error": "height missing"}
    session._authorize_motion = not dry_run
    with patch("rua_harness.real.tron2.real_session.fit_table", side_effect=AssertionError("refit")):
        session._refresh()
    with patch("rua_harness.real.tron2.limx_motion.Search.choose") as search:
        with pytest.raises(CallFailed, match="Reachability was not evaluated") as err:
            robot.goto("left", (.55, .15, -.3), dry_run=dry_run)
        assert "NOT reachable" not in str(err.value)
        search.assert_not_called()


def test_guard_allows_soft_tip_and_blocks_deep_contact():
    checker = Tron2MoveJCollisionCheck(_sdk_module().PROTOCOL_JOINT_NAMES)
    touching = np.r_[_NEAR, _START[7:]]
    above = touching.copy()
    above[0] -= .02
    path = MoveJPath("left", "auto", 30, tabletop.Tabletop.local_height(-.404))
    report = checker.check(above, touching[:14], (.94, 0.), path)
    assert .0027 < report["tip_overlap_m"] < .003
    with pytest.raises(TableCollision):
        checker.check(above, touching[:14], (.94, 0.),
                      MoveJPath("left", "auto", 30, tabletop.Tabletop.local_height(-.37)))

def test_mobile_table_is_device_local():
    assert tabletop.mobile_table_path("DACH_TRON2B_560").name == "tron2_table_560.json"
    assert tabletop.mobile_table_path("DACH_TRON2B_OTHER").name == "tron2_table_OTHER.json"
    for invalid in ("DACH_TRON2A_TEST", "DACH_TRON2B_../wrong", "DACH_TRON2B_"):
        with pytest.raises(ValueError):
            tabletop.mobile_table_path(invalid)
