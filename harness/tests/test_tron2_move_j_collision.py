"""Replay a real collision and a path-only collision with the OEM meshes."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.real.tron2.bridge import _Bridge, _sdk_module
from rua_harness.real.tron2.ik import Tron2EndpointIK
from rua_harness.real.tron2.self_collision import (
    MoveJPath, TableCollision,
    Tron2MoveJCollisionCheck, Tron2SelfCollision, swing_curve,
)
from rua_harness.real.tron2.tabletop import TableUnavailable, Tabletop, TableTracker, fit_table


_TABLE = Tabletop((.57827, -.00025, -.47829), (.0212495, -.0078302, .99974354), .40596)
# Final untouched SDK frame and actual left MoveJ from 144213, turn 3.
_START = np.array([
    2.5957000256, 2.8839998245, -3.4471993446, -1.1146000624, .5847001076, .4351999760, .8069000244,
    .006600067, -.268499970, .015899897, -1.554700255, -.252899945, -.018799607, .064300001,
    1.037299633, .071099997,
])
_OLD = [1.9863172351, 2.4761181769, 1.2481805957, -1.2516774623, 1.3962634, .224176668, .1208442302]
_NEAR = [2.56737444, 2.67625911, -3.66519, -1.24644141, .11422601, .78539816, -.54496283]


class Tron2MoveJCollisionTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = Tron2MoveJCollisionCheck(_sdk_module().PROTOCOL_JOINT_NAMES)

    def test_calibrated_camera_and_mount_persist_after_table_rebuild(self):
        cameras = {}
        for side, letter, y in (("left", "L", -.007), ("right", "R", .007)):
            mount = np.eye(4)
            mount[:3, 3] = (.07, y, -.096)
            mount[:3, :3] = [[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]]
            cameras[side + "_wrist"] = SimpleNamespace(parent_link=f"wrist_roll_{letter}_Link", mount_cv=mount)
        checker = Tron2MoveJCollisionCheck(_sdk_module().PROTOCOL_JOINT_NAMES, SimpleNamespace(cameras=cameras))
        for radius in (None, .41):
            checker._compile(radius)
            for letter, y in (("L", -.007), ("R", .007)):
                case = checker._model.geom("D405_" + letter)
                np.testing.assert_allclose(case.pos, [.07, y - .009, -.0882])
                np.testing.assert_allclose(case.size, [.021, .021, .0115])
                plate = checker._model.geom("plate_" + letter)
                np.testing.assert_allclose(plate.pos, [.04245, 0., -.07625])

    def test_131003_wrist_camera_sweep_and_separating_exit(self):
        # Nominal Studio mounts, recorded q16 and left target rounded to 0.1 mrad.
        checker = Tron2MoveJCollisionCheck(_sdk_module().PROTOCOL_JOINT_NAMES, SimpleNamespace())
        q = np.array([.026, .2532, -.0233, -1.5485, .2659, .0175, -.0599,
                      .0213, -.3287, .0944, -1.5529, -.305, -.0479, .0055, 1.0385, .0711])
        goal = q.copy()
        goal[:7] = [-.6607, -.0214, -1.1746, -1.4687, .3418, .276, -1.2648]
        op = (.94, .94)
        path = MoveJPath("left", "auto", 30, _TABLE)
        self.checker.check(q, goal[:14], op, path)  # OEM meshes alone miss the sweep.
        with self.assertRaises(Tron2SelfCollision) as error:
            checker.check(q, goal[:14], op, path)
        self.assertIn("D405_R", error.exception.links)
        self.assertTrue(.65 < error.exception.fraction < .8)
        touching = q + .71 * (goal - q)
        checker.check(touching, q[:14], op, path)
        for bad in (touching, goal):
            with self.assertRaises(Tron2SelfCollision):
                checker.check(touching, bad[:14], op, path)

    def test_201236_right_wrist_hits_column_at_target(self):
        # SDK state and actual MoveJ target from Turn 7, before any movement.
        start = np.array([
            0.0259000063, 0.2633998394, -0.0267997980, -1.5482000113, 0.2656002045,
            0.0183000565, -0.0613001026, 0.0086000413, -0.2695995569, 0.0196998119,
            -1.5570000410, -0.2534001470, -0.0209997334, 0.0643999875, 1.0383000374,
            0.2474999428,
        ])
        target = start[:14].copy()
        target[7:] = [
            0.1191177298, 0.261799, 0.6720119706, -1.2981124524, 0.2843576902,
            -0.1942283187, -0.7329798771,
        ]
        self.checker.check(start, start[:14], (0.01, 0.94))
        with self.assertRaises(Tron2SelfCollision) as refused:
            self.checker.check(start, target, (0.01, 0.94))
        error = refused.exception
        self.assertEqual(error.links, ("wrist_yaw_R_Link", "base_2_Link"))
        self.assertEqual(error.fraction, 1.0)
        self.assertGreater(error.penetration_m, 0.08)

    def test_bridge_rechecks_fresh_sdk_state_under_lock_before_move_j(self):
        measured = np.arange(16, dtype=float) / 100
        request = Mock(return_value={"data": {"result": "success", "left_opening": 94, "right_opening": 1}})
        client = SimpleNamespace(get_joint_state=lambda: measured.copy(), request=request)
        cameras = Mock()
        cameras.capture.return_value = {"head": SimpleNamespace(timestamp_ns=123)}
        bridge = _Bridge(None, client, cameras, _sdk_module().PROTOCOL_JOINT_NAMES, True)
        goal = [0.5] * 7
        error = Tron2SelfCollision(("wrist_yaw_R_Link", "base_2_Link"), 1.0, 0.003)

        def refuse(q16, q14, openings, path):
            self.assertEqual(path, MoveJPath("right", "auto", 42, _TABLE))
            self.assertTrue(bridge.sdk_lock.locked())
            np.testing.assert_array_equal(q16, measured)
            np.testing.assert_array_equal(q14, [*measured[:7], *goal])
            self.assertEqual(openings, (0.94, 0.01))
            raise error

        bridge._move_j_collision = SimpleNamespace(check=refuse)
        bridge.tables.table, bridge.tables.fitted_ns = _TABLE, 123
        with patch.object(bridge.tables, "observe", side_effect=AssertionError("refit")):
            response = bridge.move_j({"side": "right", "joints_rad": goal, "duration_s": 1.2,
                                      "path": "auto", "grasp_offset_mm": 42})
        cameras.capture.assert_not_called()
        self.assertEqual(response["result"], "not_executed")
        self.assertEqual(response["message"], str(error))
        request.assert_called_once_with("request_get_limx_2fclaw_state", {})

    def test_clear_endpoints_can_collide_during_interpolation(self):
        # Synthetic left-arm sweep with the right arm and head held in place.
        start = np.array([
            -2.815481, -0.169533, -3.380638, -2.374699, -1.325104, -0.384529, 0.562134,
            -0.7087000, 0.08940017, 0.63209993, -0.73720008, -0.32799989, -0.17139989,
            -0.43749982, 1.03830004, 0.24749994,
        ])
        target = start.copy()
        target[:7] = [1.384272, 0.103360, 0.703231, -0.942299, 0.034185, -0.663393, -0.584105]
        self.checker.check(start, start[:14], (0, 0))
        self.checker.check(target, target[:14], (0, 0))
        with self.assertRaises(Tron2SelfCollision) as refused:
            self.checker.check(start, target[:14], (0, 0))
        self.assertGreater(refused.exception.fraction, 0)
        self.assertLess(refused.exception.fraction, 1)

    def test_ready_pose_and_small_motion_with_measured_openings(self):
        start = np.array([
            -0.40, 0.37, 0, -1.77, 0.236, 0, 0,
            0, -0.50, 0, -1.57, -0.236, 0, 0,
            1.0383, 0.2475,
        ])
        target = start[:14].copy()
        target[7] -= 0.05
        self.checker.check(start, target, (0.94, 0.01))

    def test_144213_nearest_eligible_ik_and_independent_sweep_checks(self):
        # Regression independent of the private episode directory. Replay the
        # SDK target derived from (+.54, +.085, -.39), 45/-40/0, grasp +30 mm.
        urdf = Path(__file__).resolve().parents[1] / "src/rua_harness/assets/tron2/DACH_TRON2A/urdf/robot_grasper.urdf"
        ik = Tron2EndpointIK(SimpleNamespace(base_link="base_Link", provenance={"urdf": {"path": str(urdf)}}))
        target = [.523749743387409, .09863558433016131, -.3687867965644036]
        quat = [.8681627791959909, -.13088544238586686, -.3596047974904981, -.31598541012516207]
        near = np.asarray(ik.solve("left", target, quat, _START))
        far = np.r_[_OLD, _START[7:14]]
        np.testing.assert_allclose(near[:7], _NEAR, atol=2e-4)
        np.testing.assert_array_equal(near[7:], _START[7:14])
        self.assertAlmostEqual(np.degrees(near[2] - _START[2]), -12.49, places=2)
        self.assertAlmostEqual(np.degrees(far[2] - _START[2]), 269.03, places=2)
        fits = []
        for goal in (near, far):
            pos, wxyz = ik.pose("left", np.r_[goal, _START[14:]])
            fits.append(np.linalg.norm(pos - target))
            self.assertLess(fits[-1], .002)
            self.assertGreater(abs(np.dot(wxyz, quat)), np.cos(np.deg2rad(.5)))
        self.assertGreater(fits[0], fits[1])  # Smaller travel wins over excess precision.

        def check(goal, mode, table=_TABLE):
            return self.checker.check(_START, goal, (.94, 0.), MoveJPath("left", mode, 30, table))

        # Both endpoints clear the real table. Only the intermediate arc hits it.
        check(_START[:14], "auto")
        self.checker.check(np.r_[far, _START[14:]], far, (.94, 0.), MoveJPath("left", "auto", 30, _TABLE))
        for mode in ("auto", "swing"):
            with self.assertRaises(TableCollision) as collision:
                check(far, mode)
            self.assertIn("measured_table", collision.exception.links)
            self.assertTrue(.75 < collision.exception.fraction < .95)
        # With the table out of the way even the large arc passes both modes.
        away = Tabletop((.58, 1.7, -.48), (0., 0., 1.), _TABLE.radius_m)
        large = check(far, "auto", away)
        self.assertEqual(large, check(far, "swing", away))
        self.assertAlmostEqual(large["off_m"], .5527, places=3)
        self.assertAlmostEqual(large["dip_m"], .2166, places=3)
        small = check(near, "auto")
        self.assertEqual(small, check(near, "swing"))
        self.assertAlmostEqual(small["off_m"], .0609, places=3)
        self.assertEqual(small["dip_m"], 0.)

    def test_bridge_cannot_send_a_previously_clear_swing_after_table_moves(self):
        # A raised surface intersects a finger even with the grasp point above it.
        table = Tabletop((.58, 0., -.370), (0., 0., 1.), _TABLE.radius_m)
        request = Mock(return_value={"data": {"result": "success", "left_opening": 94, "right_opening": 0}})
        client = SimpleNamespace(get_joint_state=lambda: _START.copy(), request=request)
        camera = Mock()
        camera.capture.return_value = {"head": SimpleNamespace(timestamp_ns=11)}
        bridge = _Bridge(None, client, camera, _sdk_module().PROTOCOL_JOINT_NAMES, True)
        payload = {"side": "left", "joints_rad": _NEAR, "duration_s": 1.2,
                   "path": "swing", "grasp_offset_mm": 30}
        with patch.object(bridge.tables, "observe",
                   side_effect=[table, TableUnavailable("depth missing"), _TABLE]):
            refused = bridge.move_j(payload)
            self.assertEqual(refused["reason"], "table_collision")
            self.assertIn("jaw", refused["details"]["links"][0])
            self.assertEqual(bridge.move_j(payload)["reason"], "table_unavailable")
            self.assertTrue(all(c.args[0] == "request_get_limx_2fclaw_state" for c in request.call_args_list))
            with patch("rua_harness.real.tron2.bridge.sleep"):
                response = bridge.move_j(dict(payload, path="auto"))
            self.assertEqual(response["result"], "success")
            self.assertGreater(response["path_check"]["off_m"], .03)
            self.assertEqual(request.call_args.args[0], "request_movej")
        self.assertEqual(camera.capture.call_count, 3)

    def test_soft_tip_contact_and_lift_respect_configured_overlap(self):
        # Isolate the last small movement with the real jaws, pitched at 45 degrees.
        touching = np.r_[_NEAR, _START[7:]]
        above = touching.copy()
        above[0] -= .02
        table = Tabletop((.58, 0., -.404), (0., 0., 1.), _TABLE.radius_m)
        for mode in ("auto", "swing"):
            for offset in (30, 42):
                path = MoveJPath("left", mode, offset, table)
                for start, end in ((above, touching), (touching, above)):
                    report = self.checker.check(start, end[:14], (.94, 0.), path)
                    self.assertTrue(.0027 < report["tip_overlap_m"] < .003)
                raised = Tabletop((.58, 0., -.403), (0., 0., 1.), _TABLE.radius_m)
                raised_path = MoveJPath("left", mode, offset, raised)
                report = self.checker.check(above, touching[:14], (.94, 0.), raised_path)
                self.assertTrue(.0037 < report["tip_overlap_m"] < .004)
                self.assertAlmostEqual(self.checker.check(touching, above[:14], (.94, 0.), raised_path)["tip_overlap_m"],
                                 report["tip_overlap_m"])

    def test_curve_matches_pinned_urai_including_degenerate_segments(self):

        from rua_harness.real.urai import host

        rng = np.random.default_rng(13)
        for length in (0., 1e-8, 1., 3.):
            points = rng.normal(size=(80, 3))
            points[-1] = points[0] + [length, 0., 0.]
            np.testing.assert_allclose(swing_curve(points), host.swing_curve(points), atol=1e-12)

    def test_dip_is_only_recorded_in_path_metrics(self):
        mode = MoveJPath("right", "auto", 42, _TABLE)
        with patch("rua_harness.real.tron2.self_collision.swing_curve", return_value=(.015, .011)):
            report = self.checker.check(_START, _START[:14], (.94, 0.), mode)
        self.assertEqual(report["dip_m"], .011)

    def test_calibrated_fit_is_not_fixed_to_a_nominal_height(self):
        # Rectified downward camera at (.56, 0, .30) in base_Link.
        transform = np.diag([1., -1., -1., 1.])
        transform[:3, 3] = [.56, 0., .30]
        calibration = SimpleNamespace(pose_cv=lambda name, joints: transform)
        v, u = np.mgrid[:240, :320]
        matrix = np.array([[230., 0., 160.], [0., 230., 120.], [0., 0., 1.]])
        head = SimpleNamespace(joints={}, matrix=matrix)
        for height in (-.48, -.32):
            z = (.30 - height) / (1. + .025 * (u - 160) / 230.)
            head.depth = np.where(((u - 160)**2 + (v - 120)**2) * (z / 230.)**2 < .28**2, z, 1.5)
            head.depth[100:140, 115:145] -= .085  # clutter
            head.depth[:105, 148:162] = 0.       # occlusion
            result = fit_table(calibration, head)
            self.assertAlmostEqual(result.height(.56, 0), height, places=4)
            self.assertAlmostEqual(result.height(.76, 0), height + .005, places=4)
            self.assertAlmostEqual(result.radius_m, .28, places=2)
        head.timestamp_ns = 11
        tracker = TableTracker(calibration)
        first = tracker.observe(head)
        saved = head.depth.copy()
        head.depth[:, :160] = 0.
        head.timestamp_ns += 1
        with patch("rua_harness.real.tron2.tabletop.fit_table", side_effect=AssertionError("unexpected refit")):
            self.assertIs(tracker.observe(head), first)
        head.depth = saved - .06
        self.assertIs(tracker.observe(head), first)
        updated = tracker.calibrate(head)
        self.assertAlmostEqual(updated.height(.56, 0), -.26, places=3)
        head.depth[:] = 0
        self.assertIs(tracker.observe(head), updated)
        with self.assertRaises(TableUnavailable):
            tracker.calibrate(head)
        self.assertIs(tracker.observe(head), updated)
        with self.assertRaises(TableUnavailable):
            fit_table(calibration, head)


    def test_fixed_table_persists_and_manual_failure_preserves_previous_fit(self):
        cal = SimpleNamespace(provenance={"robot_accid": "test", "bundle": {"sha256": "v1"}})
        head = SimpleNamespace(timestamp_ns=123)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "table.json"
            with patch("rua_harness.real.tron2.tabletop.fit_table", return_value=_TABLE):
                TableTracker(cal, path).observe(head)
            original = path.read_bytes()
            loaded = TableTracker(cal, path)
            head.timestamp_ns = 222
            with patch("rua_harness.real.tron2.tabletop.fit_table", side_effect=TableUnavailable("bad depth")):
                self.assertEqual(loaded.observe(head), _TABLE)
                with self.assertRaises(TableUnavailable):
                    loaded.calibrate(head)
            self.assertEqual(loaded.fitted_ns, 123)
            self.assertEqual(path.read_bytes(), original)
            new = Tabletop((.5, 0., -.43), (0., 0., 1.), .4)
            with patch("rua_harness.real.tron2.tabletop.fit_table", return_value=new):
                loaded.calibrate(head)
            reloaded = TableTracker(cal, path)
            self.assertEqual(reloaded.fitted_ns, 222)
            self.assertEqual(reloaded.table, new)
            cal.provenance["bundle"]["sha256"] = "v2"
            self.assertIsNone(TableTracker(cal, path).table)


class LimXTransportTest(TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.get_joint_state.return_value = _START
        self.client.request.return_value = {"data": {"result": "success"}}
        self.bridge = _Bridge(None, self.client, None, _sdk_module().PROTOCOL_JOINT_NAMES, True)
        self.tcp = [.4, .2, -.415, 0., 0., 0., 1.]
        self.data = dict(start=_START[:14].tolist(), duration_s=2., planned_s=2.5, tcp=self.tcp)

    @patch("rua_harness.real.tron2.bridge.sleep")
    def test_single_arm_native_protocol(self, sleep):
        self.bridge.limx_pose(dict(self.data, side="right", method="MoveL"))
        self.client.request.assert_called_once_with("request_movel", {"waypoints": [{
            "target_group": 1, "execution_duration": 2., "execution_speed": 0.,
            "execution_acc": 0., "blending_radius": 0., "poses": self.tcp}]}, timeout_sec=4.5)
        self.assertAlmostEqual(sleep.call_args.args[0], 2.5, delta=.1)
        self.client.request.reset_mock()
        self.bridge.limx_pose(dict(self.data, side="left", method="MoveP"))
        self.client.request.assert_called_once_with("request_movep", {"target_group": 0, "time": 2., "pos": self.tcp}, timeout_sec=4.5)

    def test_start_changed_or_network_failure_no_resend(self):
        self.client.get_joint_state.return_value = _START + .05
        cmd = dict(self.data, side="right", method="MoveP")
        self.assertEqual(self.bridge.limx_pose(cmd)["result"], "not_executed")
        self.client.request.assert_not_called()
        self.client.get_joint_state.return_value = _START
        self.client.request.side_effect = TimeoutError("no reply")
        with self.assertRaises(TimeoutError):
            self.bridge.limx_pose(cmd)
        self.client.request.assert_called_once()

    def test_check_uses_interior_native_samples_not_endpoint_chord(self):
        checker = Tron2MoveJCollisionCheck(_sdk_module().PROTOCOL_JOINT_NAMES)
        samples = np.tile(_START[:14], (5, 1))
        samples[2, 2] += .01
        def check(data, q, fraction, *args):
            if fraction == .5 and q[2] == samples[2, 2]:
                raise Tron2SelfCollision(("arm", "other"), fraction, .01)
            return 0.
        with patch.object(checker, "_check_pose", side_effect=check), self.assertRaises(Tron2SelfCollision):
            checker.check(_START, samples[-1], (.94,.94), MoveJPath("left", "auto", 30, _TABLE),
                          samples=samples)

    @patch("rua_harness.real.tron2.bridge.sleep")
    def test_grip_only_after_acceptance_before_motion_wait(self, sleep):
        cmd = dict(self.data, side="left", method="MoveL", grip=47)
        with patch.object(self.bridge, "_claw_reading", return_value=None), patch.object(self.bridge, "_wait_for_claw"):
            self.client.request.return_value = {"data": {"result":"rejected"}}
            self.bridge.limx_pose(cmd)
            self.client.request.assert_called_once()
            sleep.assert_not_called()
            self.client.request.reset_mock()
            self.client.request.return_value = {"data": {"result":"success"}}
            result = self.bridge.limx_pose(cmd)
            self.assertEqual(result["grip_reply"]["result"], "success")
            self.assertEqual([c.args[0] for c in self.client.request.call_args_list],
                             ["request_movel", "request_set_limx_2fclaw_cmd"])
            self.assertEqual(self.client.request.call_args.args[1], {
                "left_opening": 47, "left_speed": 50, "left_force": 50,
            })
            sleep.assert_called_once()

    @patch("rua_harness.real.tron2.bridge.sleep")
    def test_dual_prepare_uses_real_collision_model_and_preserves_head(self, sleep):
        from rua_harness.real.tron2.native_actions import PREPARE, SPREAD
        camera = Mock()
        camera.capture.return_value = {"head": SimpleNamespace(timestamp_ns=123)}
        self.bridge.captures = camera
        q = np.r_[np.deg2rad([0,0,85,0,0,0,0,0,0,-85,0,0,0,0]), 1.04, 0.]
        self.client.request.return_value = {"data": {"result":"success", "left_opening":50,"right_opening":94}}
        for goal in (SPREAD, PREPARE):
            self.client.get_joint_state.return_value = q.copy()
            with patch.object(self.bridge.tables, "observe", return_value=_TABLE):
                response = self.bridge.move_j(dict(side="both",prepare=True,joints_rad=list(goal),
                                                    duration_s=2.,path="swing",grasp_offset_mm=30))
            self.assertEqual(response["result"], "success", response)
            self.client.request.assert_called_with("request_movej", {"time":2., "joint":list(goal)})
            q[:14] = goal
