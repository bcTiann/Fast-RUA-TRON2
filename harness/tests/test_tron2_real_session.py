"""Check live-session tool behavior with in-memory bridge and camera fixtures."""

from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from rua_harness.real.tron2.replay import Observation
from rua_harness.real.tron2.self_collision import MoveJPath, TableCollision
from rua_harness.real.tron2.tabletop import MOVE_J_CHECKS, Tabletop


_TABLE = Tabletop((.58, 0., -.475), (0., 0., 1.), .4)


class _Scene:
    """Return the bound observation identifier without contacting SAM3."""

    def __init__(self, _url, **_kwargs):
        pass

    def bind(self, views, **kwargs):
        self.views = views

    def _held_by(self, arm):
        return []

    def released(self, tcp, arm):
        pass

    def find(self, cam, text, **_kwargs):
        return self.views([cam])[cam].frame_id

    def measure(self, target, **_kwargs):
        return self.views(["head"])["head"].frame_id

    def things(self):
        return []

    def close(self):
        pass


class Tron2RealSessionTest(TestCase):
    @classmethod
    def setUpClass(cls):
        from rua_harness.real.tron2 import observer, real_session

        cls.observer_module = observer
        cls.live = real_session

    def setUp(self):
        self.calls = []
        self.events = []
        self.states = []
        self.captures = 0
        self.depth_m = {"head": 1.0}
        self.joints = [0.0] * 16
        self.sdk_poses = {
            "left": {"xyz_m": [0.45, 0.14, 0.10], "wxyz": [1.0, 0.0, 0.0, 0.0]},
            "right": {
                "xyz_m": [0.45, -0.14, 0.10],
                "wxyz": [math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0],
            },
        }
        self.ik_targets = []
        self.predicted_wxyz = None
        self.actual_wxyz = None
        self.opening = 94
        self.joint_change = 0.0
        self.rejection = None
        self.bridge_fault = None
        specs = {
            name: SimpleNamespace(size=(12, 10), frame_id=f"{name}_optical")
            for name in self.live.CAMERAS
        }
        self.calibration = SimpleNamespace(
            provenance={"robot_accid": "offline-tron2", "bundle": {"sha256": "test"}},
            cameras=specs,
            pose_cv=lambda _name, _joints: np.eye(4),
        )
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        self.resources.enter_context(patch.object(self.live, "load_snapshot", self.load_snapshot))
        self.resources.enter_context(patch.object(self.observer_module, "DepthScene", _Scene))
        self.table_metadata = {"table": _TABLE.record(1), "table_fit_ns": 1}
        self.session = self.open_session("move-j")

    def open_session(self, motion_backend, sam3_url="offline", **info):
        record = SimpleNamespace(
            dir=Path(self.resources.enter_context(TemporaryDirectory())),
            event=self.events.append,
            state=self.states.append,
        )
        session = self.live.Tron2RealSession(
            {"allow_motion": True, "motion_backend": motion_backend, **info},
            "http://bridge.invalid",
            "test-token",
            self.calibration,
            transport=httpx.MockTransport(self.bridge),
        )
        self.addCleanup(session.close)
        ik = SimpleNamespace(
            solve=self.solve, pose=self.pose, check_move_j=lambda *_: None,
            solve_candidates=lambda *args: [ik.solve(*args)],
            position_probe=lambda *_: dict(status="unresolved", orientation_wxyz=None),
            excluded_poses=lambda arm, xyz, rot: np.zeros(np.shape(xyz)[:-1], dtype=bool),
        )
        with patch("rua_harness.real.tron2.ik.Tron2EndpointIK", return_value=ik):
            session.open(SimpleNamespace(sam3_url=sam3_url), record, lambda *_: None)
        if session._alternatives is not None:
            session._alternatives._map = lambda jobs: (("ik", None) for _ in jobs)
        return session

    def bridge(self, request):
        path = request.url.path
        payload = json.loads(request.content) if request.content else None
        self.calls.append((request.method, path, payload))
        if self.bridge_fault is not None:
            failure = self.bridge_fault(request)
            if failure is not None:
                return failure
        if path == "/health":
            return httpx.Response(200, json={
                "robot_accid": "offline-tron2", "calibration_sha256": "test", "allow_motion": True,
                "move_j_checks": MOVE_J_CHECKS, "limx_pose": True, "limx_actions": True,
            })
        if path == "/capture":
            self.captures += 1
            archive = BytesIO()
            with ZipFile(archive, "w") as bundle:
                for filename in self.live._SNAPSHOT_FILES:
                    bundle.writestr(filename, json.dumps(self.table_metadata) if filename == "snapshot.json" else b"stub")
            return httpx.Response(200, content=archive.getvalue())
        if request.method == "POST":
            if self.rejection:
                return httpx.Response(200, json={"result": "error", "message": self.rejection})
            if path == "/move-j" and payload.get("prepare"):
                start = 7 if payload["side"] == "right" else 0
                self.joints[start:start+len(payload["joints_rad"])] = payload["joints_rad"]
                for a in ("left", "right"):
                    if payload["side"] in ("both", a):
                        self.sdk_poses[a]["xyz_m"] = [.45, .14 if a == "left" else -.14, .10]
            elif path == "/move-j":
                side = payload["side"]
                start = 7 if side == "right" else 0
                self.joints[start:start + 7] = payload["joints_rad"]
                solved_side, sdk_xyz, sdk_wxyz = self.ik_targets[-1]
                self.assertEqual(side, solved_side)
                if self.actual_wxyz is not None:
                    sdk_wxyz = self.actual_wxyz
                self.sdk_poses[side] = {"xyz_m": sdk_xyz.tolist(), "wxyz": sdk_wxyz.tolist()}
            elif path == "/limx-pose":
                self.sdk_poses[payload["side"]] = {"xyz_m": payload["tcp"][:3], "wxyz": payload["tcp"][3:]}
                self.sdk_poses[payload["side"]]["xyz_m"][2] += getattr(self, "lag", 0.)
                if "grip" in payload:
                    self.opening = payload["grip"]
                    return httpx.Response(200, json={"result": "success", "grip_reply": {"result": "success"}})
            elif path == "/move-p":
                for side in self.sdk_poses:
                    if side in payload:
                        self.sdk_poses[side] = payload[side]
            elif path == "/gripper":
                self.opening = payload["opening"]
            else:
                self.fail(f"Unexpected motion {path}")
            return httpx.Response(200, json={"result": "success"})
        self.assertEqual(path, "/state")
        return httpx.Response(200, json={
            "joint_q_rad": self.joints,
            "joint_names": [f"joint_{index}" for index in range(16)],
            **self.sdk_poses,
            "grippers": {"result": "success", "left_opening": self.opening, "right_opening": 0},
        })

    def load_snapshot(self, _calibration, _path):
        k = np.array([[12, 0, 5], [0, 12, 4], [0, 0, 1]], dtype=float)
        rgb = np.full((10, 12, 3), self.captures, dtype=np.uint8)
        return {
            name: Observation(
                rgb.copy(),
                np.full((10, 12), self.depth_m[name], dtype=np.float32) if name in self.depth_m else None,
                {}, k, self.captures, f"{name}_optical",
            )
            for name in self.live.CAMERAS
        }

    def solve(self, arm, target, wxyz, seed):
        self.ik_targets.append((arm, np.asarray(target).copy(), np.asarray(wxyz).copy()))
        start = 7 if arm == "right" else 0
        goal = list(seed[:14])
        goal[start] += self.joint_change / 2
        goal[start + 2] -= self.joint_change
        return goal

    def pose(self, arm, _q):
        if not self.ik_targets:
            return self.sdk_poses[arm]["xyz_m"], self.sdk_poses[arm]["wxyz"]
        solved_side, sdk_xyz, sdk_wxyz = self.ik_targets[-1]
        self.assertEqual(arm, solved_side)
        if self.predicted_wxyz is not None:
            sdk_wxyz = self.predicted_wxyz
        return sdk_xyz, sdk_wxyz

    def call(self, name, *args, **kwargs):
        return self.session.dispatch(name, args, kwargs)

    def test_start_and_state_report_grasp_coordinates_while_records_keep_raw_sdk(self):
        state = self.call("state")
        task = self.call("task")
        self.assertEqual(task.point, "grasp point")
        expected = {"left": (0.45, 0.14, 0.058), "right": (0.492, -0.14, 0.10)}
        for side, xyz in expected.items():
            with self.subTest(side=side):
                np.testing.assert_allclose(state[side]["tcp_m"], xyz, atol=1e-12)
                np.testing.assert_allclose(task.start[side][0], xyz, atol=1e-12)
                self.assertEqual(self.states[0][side], self.sdk_poses[side])
                self.assertEqual(self.states[-1][side], self.sdk_poses[side])

    def test_vertical_alignment_tries_small_correction_before_exchange(self):
        self.session = self.open_session("move-j", symmetric_ik=True, grasp_offset_mm=30)
        target = (.453, .139, -.02)
        kwargs = dict(pitch=90, yaw=6, roll=0)
        original = self.live.rotation_of(90, 6, 0)
        def solve(side, xyz, quat, seed):
            rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()
            self.joint_change = math.radians(151 if np.allclose(rotation @ self.live._SDK_FROM_RUA_TOOL, original) else 15)
            np.testing.assert_allclose(xyz + rotation @ [0., 0., -.03], target, atol=1e-10)
            return self.solve(side, xyz, quat, seed)

        self.session._ik.solve = solve
        self.session._ik.check_move_j = lambda *_: {"off_m": .0036}
        preview = self.call("goto", "left", target, dry_run=True, **kwargs)
        self.assertTrue(preview.reached)
        self.assertIn("3.6 mm", str(preview))
        self.assertFalse(any(verb == "POST" for verb, *_ in self.calls))
        move = self.call("goto", "left", target, **kwargs)
        self.assertTrue(move.reached)
        self.assertIn("adjusted 1.00 deg", str(move))
        self.assertFalse(self.events[-1]["symmetry_flipped"])
        self.assertEqual(sum(verb == "POST" for verb, *_ in self.calls), 1)
        self.assertAlmostEqual(self.events[-1]["max_joint_change_deg"], 15.)

    def test_vertical_aligned_no_half_turn_if_all_local_trials_fail(self):
        from rua_harness.real.tron2.ik import IKUnreachable

        self.session = self.open_session("move-j", symmetric_ik=True)
        with patch.object(self.session._ik, "solve", side_effect=IKUnreachable("left", .01, 1.)) as solve:
            move = self.call("goto", "left", by=(0., 0., -.03), pitch=90, yaw=6, roll=0, dry_run=True)
            self.assertFalse(move.reached)
            self.assertEqual(solve.call_count, 3)
            for args, _ in solve.call_args_list:
                self.assertLess(Rotation.from_quat(args[2], scalar_first=True).magnitude(), math.radians(7))
        self.assertFalse(any(verb == "POST" for verb, *_ in self.calls))

    def test_vertical_repeated_opposite_angle_keeps_aligned_open_wrist(self):
        self.session = self.open_session("move-j", symmetric_ik=True)
        move = self.call("goto", "left", by=(0., 0., -.03), pitch=90, yaw=180, roll=0, dry_run=True)
        self.assertTrue(move.reached)
        self.assertIn("closer equivalent", str(move))
        self.assertEqual(len(self.ik_targets), 1)
        self.assertLess(Rotation.from_quat(self.ik_targets[0][2], scalar_first=True).magnitude(), 1e-6)

    def test_symmetric_preview_move_and_relative_followup_use_selected_frame(self):
        from rua_harness.real.tron2.ik import IKUnreachable

        self.session = self.open_session("move-j", symmetric_ik=True, grasp_offset_mm=30)
        target = (0.41, 0.12, -0.32)
        angles = dict(pitch=45, yaw=-30, roll=15)
        original = self.live.rotation_of(45, -30, 15)
        requested = self.session._asked["left"]
        checks = []

        def solve(side, xyz, quat, seed):
            goal = self.solve(side, xyz, quat, seed)
            rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()
            if np.allclose(rotation @ self.live._SDK_FROM_RUA_TOOL, original):
                raise IKUnreachable(side, 0.01, 2.)
            return goal

        self.session._ik.solve = solve
        self.session._ik.check_move_j = lambda q, goal, op, path: checks.append((goal.tolist(), op, path))
        preview = self.call("goto", "left", target, dry_run=True, **angles)
        self.assertTrue(preview.reached)
        self.assertIn("finger exchange", str(preview))
        self.assertEqual(requested, self.session._asked["left"])
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))
        move = self.call("goto", "left", target, **angles)
        self.assertTrue(move.reached)
        self.assertIn("finger exchange", str(move))
        self.assertEqual([path for verb, path, _ in self.calls if verb == "POST"], ["/move-j"])
        self.assertEqual(checks[0], checks[1])
        self.assertEqual(checks[0][1], (0.94, 0.0))
        self.assertTrue(self.events[-1]["symmetry_flipped"])
        self.assertAlmostEqual(move.err_mm, 0.)
        self.assertLess(move.err_deg, 1e-5)
        np.testing.assert_allclose(self.ik_targets[0][1], self.ik_targets[1][1])
        expected = original @ np.diag([1., -1., -1.])
        np.testing.assert_allclose(self.live.rotation_of(*self.session._asked["left"]), expected, atol=1e-12)
        self.assertAlmostEqual(self.call("state")["left"]["opening"], .94)
        self.call("goto", "left", by=(0., 0., .01), dry_run=True)
        np.testing.assert_allclose(self.ik_targets[-1][2], self.ik_targets[-2][2], atol=1e-12)

    def test_symmetric_fallback_is_opt_in_and_only_for_open_explicit_targets(self):
        from rua_harness.real.tron2.ik import IKUnreachable

        for enabled, opening, last, kwargs in [
            (False, 94, None, {"pitch": 90}), (True, 31, 0., {"pitch": 90}),
            (True, 94, 0., {"pitch": 90}), (True, 94, None, {"by": (0., 0., .02)}),
        ]:
            with self.subTest(enabled=enabled, opening=opening, last=last, kwargs=kwargs):
                self.opening = opening
                self.session = self.open_session("move-j", symmetric_ik=enabled)
                if last is not None:
                    self.session._grip_goals["left"] = last
                with patch.object(self.session._ik, "solve", side_effect=IKUnreachable("left", .01, 1.)) as solve:
                    self.assertFalse(self.call("goto", "left", dry_run=True, **kwargs).reached)
                    self.assertEqual(solve.call_count, 1)

    def test_same_pose_branch_precedes_flip_and_only_clear_branch_is_dispatched(self):
        from rua_harness.real.tron2.self_collision import Tron2SelfCollision

        self.session = self.open_session("move-j", symmetric_ik=True)
        def candidates(*args):
            first = self.solve(*args)
            yield first
            yield [*first[:1], .12, *first[2:]]
            self.fail("must stop searching on a clear path")

        def check(seed, goal, openings, path):
            if goal[1] == 0:
                raise Tron2SelfCollision(("D405_R", "jaw_L"), .7, .005)
            return {"off_m": .01}

        self.session._ik.solve_candidates = candidates
        self.session._ik.check_move_j = check
        for preview in (True, False):
            move = self.call("goto", "left", (.42, .13, -.35), pitch=90, dry_run=preview)
            self.assertTrue(move.reached)
            self.assertEqual(self.events[-1]["ik_candidate_rank"], 2)
            self.assertFalse(self.events[-1]["symmetry_flipped"])
            self.assertEqual(sum(verb == "POST" for verb, *_ in self.calls), int(not preview))
        self.assertEqual(self.joints[1], .12)
        self.assertEqual(len(self.ik_targets), 2)

    def test_symmetric_collision_retry_and_no_retry_after_bridge_rejection(self):
        from rua_harness.real.tron2.self_collision import Tron2SelfCollision

        self.session = self.open_session("move-j", symmetric_ik=True)
        fail = Tron2SelfCollision(("wrist", "base"), .5, .02)
        with patch.object(self.session._ik, "check_move_j", side_effect=[fail, None, fail, fail, fail, fail]):
            preview = self.call("goto", "left", pitch=90, dry_run=True)
            self.assertTrue(preview.reached)
            self.assertIn("finger exchange", str(preview))
            preview = self.call("goto", "left", pitch=90, dry_run=True)
            self.assertTrue(preview.blocked)
            self.assertIn("Direct:", str(preview))
            with self.assertRaisesRegex(self.live.CallFailed, "Finger exchange"):
                self.call("goto", "left", pitch=90)
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))
        self.rejection = "controller denied"
        with self.assertRaisesRegex(self.live.CallFailed, "controller denied"):
            self.call("goto", "left", pitch=90)
        self.assertEqual([path for verb, path, _ in self.calls if verb == "POST"], ["/move-j"])

    def test_symmetric_detour_exceeding_half_turn_is_not_sent(self):
        from rua_harness.real.tron2.self_collision import Tron2SelfCollision

        self.session = self.open_session("move-j", symmetric_ik=True)
        self.joint_change = math.radians(207)
        fail = Tron2SelfCollision(("wrist", "base"), .5, .02)
        with patch.object(self.session._ik, "check_move_j", side_effect=[fail, None, fail, None]):
            preview = self.call("goto", "left", pitch=90, dry_run=True)
            self.assertFalse(preview.reached)
            self.assertIn("207.0", str(preview))
            with self.assertRaisesRegex(self.live.CallFailed, "207.0"):
                self.call("goto", "left", pitch=90)
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))

    def test_move_j_preview_and_execution_agree_on_grasp_target(self):
        target = (0.52, -0.13, -0.38)
        preview = self.call("goto", "right", target, pitch=90, yaw=0, roll=0, dry_run=True)
        self.assertTrue(preview.reached)
        self.assertFalse(preview.moved)
        np.testing.assert_allclose(preview.at, (0.492, -0.14, 0.10), atol=1e-12)
        self.assertAlmostEqual(preview.err_mm, 0.0)
        self.assertTrue(all(method != "POST" for method, _, _ in self.calls))

        move = self.call("goto", "right", target, pitch=90, yaw=0, roll=0)
        expected_sdk = (0.52, -0.13, -0.338)
        for arm, sdk_xyz, sdk_wxyz in self.ik_targets:
            self.assertEqual(arm, "right")
            np.testing.assert_allclose(sdk_xyz, expected_sdk, atol=1e-12)
            np.testing.assert_allclose(sdk_wxyz, (1.0, 0.0, 0.0, 0.0), atol=1e-12)
        self.assertTrue(move.reached)
        np.testing.assert_allclose(move.at, target, atol=1e-12)
        self.assertAlmostEqual(move.err_mm, 0.0)
        np.testing.assert_allclose(self.states[-1]["right"]["xyz_m"], expected_sdk, atol=1e-12)
        for kind in ("ik_preview", "ik_solution", "sdk_pose_verification"):
            with self.subTest(event=kind):
                event = next(event for event in self.events if event["kind"] == kind)
                self.assertEqual(event["reference_point"], "grasp_point")
                np.testing.assert_allclose(event["target_m"], target, atol=1e-12)
                if kind == "sdk_pose_verification":
                    np.testing.assert_allclose(event["actual_m"], target, atol=1e-12)
                else:
                    np.testing.assert_allclose(event["sdk_target_m"], expected_sdk, atol=1e-12)

    def test_30_mm_option_is_consistent_across_state_motion_and_records(self):
        self.assertIsNone(self.session.prompt_variant())
        self.assertEqual(self.session.report(None)["grasp_offset_mm"], 42)
        self.session = self.open_session("move-j", grasp_offset_mm=30)
        self.assertEqual(self.session.prompt_variant(), "grasp30")

        for side, expected in {"left": (0.45, 0.14, 0.07), "right": (0.48, -0.14, 0.10)}.items():
            with self.subTest(side=side):
                np.testing.assert_allclose(self.call("state")[side]["tcp_m"], expected, atol=1e-12)
                np.testing.assert_allclose(self.call("task").start[side][0], expected, atol=1e-12)
                self.assertEqual(self.states[-1][side], self.sdk_poses[side])
        _, card = self.session.card(None)
        self.assertEqual(card["grasp_offset_mm"], 30)
        self.assertEqual(self.session.report(None)["grasp_offset_mm"], 30)

        target = (0.52, -0.13, -0.38)
        preview = self.call("goto", "right", target, pitch=90, yaw=0, roll=0, dry_run=True)
        self.assertTrue(preview.reached)
        self.assertFalse(preview.moved)
        self.assertAlmostEqual(preview.err_mm, 0.0)
        self.assertTrue(all(method != "POST" for method, _, _ in self.calls))
        np.testing.assert_allclose(self.ik_targets[-1][1], (0.52, -0.13, -0.35), atol=1e-12)

        move = self.call("goto", "right", target, pitch=90, yaw=0, roll=0)
        self.assertTrue(move.reached)
        self.assertAlmostEqual(move.err_mm, 0.0)
        np.testing.assert_allclose(move.at, target, atol=1e-12)
        np.testing.assert_allclose(self.states[-1]["right"]["xyz_m"], (0.52, -0.13, -0.35), atol=1e-12)

        moved = self.call("goto", "right", by=(0.01, -0.02, 0.04))
        np.testing.assert_allclose(moved.at, (0.53, -0.15, -0.34), atol=1e-12)
        np.testing.assert_allclose(self.ik_targets[-1][1], (0.53, -0.15, -0.31), atol=1e-12)
        for kind in ("ik_preview", "ik_solution", "sdk_pose_verification"):
            with self.subTest(event=kind):
                event = next(event for event in self.events if event["kind"] == kind)
                self.assertEqual(event["grasp_offset_mm"], 30)

    def test_v2_a_prompt_snapshot(self):
        from rua_harness.runtime.card import system_prompt

        for offset in (30, 42):
            with self.subTest(offset=offset):
                session = self.open_session("move-j", prompt_version="v2-a", grasp_offset_mm=offset)
                prompt = system_prompt(session.prompt_folder(), variant=session.prompt_variant())
                self.assertEqual(session.report(None)["prompt_version"], "v2-a")
                self.assertIn(f"{offset} mm forward of the OEM SDK TCP", prompt)
                if offset == 30:
                    # Public snapshot with the device identifier removed.
                    self.assertEqual(
                        hashlib.sha256(prompt.encode()).hexdigest(),
                        "f75d36e2c64f9d2549c669a1c7612b8655fd9b10df1e90ad07c8ec3a114940e8",
                    )

    def test_prompt_choice_is_independent_of_grasp_offset(self):
        from rua_harness.runtime.card import system_prompt

        self.assertEqual(self.session.report(None)["prompt_version"], "v1")
        for version in ("v1", "v2"):
            for offset in (30, 42):
                with self.subTest(version=version, offset=offset):
                    session = self.open_session("move-j", prompt_version=version, grasp_offset_mm=offset)
                    prompt = system_prompt(session.prompt_folder(), variant=session.prompt_variant())
                    self.assertEqual(session.report(None)["prompt_version"], version)
                    self.assertEqual("cams=['head','right_wrist']" in prompt, version == "v2")
                    self.assertIn("Use `z=` for a known horizontal plane", prompt)
                    self.assertIn("to triangulate.", prompt)
                    self.assertIn(f"{offset} mm forward of the OEM SDK TCP", prompt)
                    self.assertNotRegex(prompt, r"z_pick|table_z\s*\+\s*[0-9.]|22 mm above|3 mm lowering")
                    self.assertNotIn("applicable pickup height", prompt)
                    self.assertIn("within 10 mm and 5°", prompt)
                    self.assertIn("retreat toward its own side", prompt)
                    self.assertIn("by=(dx, dy, dz)", prompt)
                    self.assertIn("branch on the returned Move in the same cell", prompt)
                    for obsolete in ("by=(0,0,0.03)", "Preview each MoveJ", "print a dry run"):
                        self.assertNotIn(obsolete, prompt)
                    self.assertIn("Pad center XYZ (mm) | Tip XYZ (mm)", prompt)
                    tip_z = "−20.40" if offset == 30 else "−8.40"
                    self.assertIn(f"(2.10, ±39.02, {tip_z})", prompt)
                    self.assertEqual(prompt.count("### Top-down yaw from OpenPI Prepare"), 1)

    def test_both_live_prompts_explain_grasp_and_verification(self):
        from rua_harness.runtime.card import system_prompt

        for offset in (30, 42):
            with self.subTest(offset=offset):
                session = self.open_session("move-j", grasp_offset_mm=offset)
                prompt = system_prompt(session.prompt_folder(), variant=session.prompt_variant())
                yaw = "### Top-down yaw from OpenPI Prepare"
                self.assertEqual(prompt.count(yaw), 1)
                self.assertLess(prompt.index("Start-specific MoveJ yaw"), prompt.index(yaw))
                self.assertLess(prompt.index(yaw), prompt.index("# 3."))
                self.assertNotIn("allows wider curves", prompt)
                self.assertNotIn("usually means empty", prompt)
                self.assertIn("holding=None", prompt)
                self.assertIn("small test lift", prompt)
                self.assertIn("before on the left", prompt)
                headings = [line for line in prompt.splitlines() if line.startswith("# ")]
                self.assertEqual([h.split()[1] for h in headings], [f"{i}." for i in range(1, 7)])
                for term in ("thing.found", "thing.grip_yaw", "yaw=thing.grip_yaw", "short axis",
                             "robot.to_pixel", "marks=", "grip.width_m", "move.reached",
                             "Move.alternatives", "table check", "self-collision", "finish("):
                    self.assertIn(term, prompt)
                for call in ("robot.home(", "robot.wait(", "robot.depth("):
                    self.assertNotIn(call, prompt)

    def test_short_axis_yaw_matches_tron2_finger_line(self):
        from rua_harness.vision.rgbd import closing_yaw_robocasa

        # The SDK's two pads lie on opposite sides of local Y. Reversing
        # their order changes the sign of this vector, not the closing line.
        for axis in ((1., 0.), (0., 1.), (.6, .8), (-.8, .6)):
            yaw = closing_yaw_robocasa(axis)
            tool = self.live.rotation_of(90, yaw, 0)
            sdk = tool @ self.live._SDK_FROM_RUA_TOOL.T
            self.assertAlmostEqual(abs(float(sdk[:2, 1] @ axis)), 1.0, places=6)

    def test_harness_assembles_world_prompt_for_the_selected_offset(self):
        from rua_harness.runtime.card import system_prompt

        baseline = system_prompt(self.session.prompt_folder(), variant=self.session.prompt_variant())
        alternate = self.open_session("move-j", grasp_offset_mm=30)
        alternate_prompt = system_prompt(alternate.prompt_folder(), variant=alternate.prompt_variant())

        self.assertIn("42 mm forward", baseline)
        self.assertIn("30 mm forward", alternate_prompt)
        self.assertNotIn("42 mm forward", alternate_prompt)
        for prompt, offset in ((baseline, 42), (alternate_prompt, 30)):
            self.assertIn(f"Grasp Point reach by joint limits (+{offset} mm)", prompt)
            self.assertIn("2.8.7", prompt)
            self.assertIn("88.28", prompt)
            self.assertNotIn("±0.7505", prompt)
            self.assertIn("Forward X", prompt)
            self.assertIn("Across", prompt)
            self.assertIn("201236", prompt)
            self.assertIn("−0.380", prompt)
            self.assertIn("−0.200", prompt)
        self.assertIn("| 30 / 0 | 0.00…0.68 | 0.00…0.74 |", baseline)
        self.assertIn("| 90 / 180 | 0.17…0.51", baseline)
        self.assertIn("| 90 / 180 | 0.16…0.51", alternate_prompt)

    def test_rotation_only_holds_grasp_point_and_by_is_in_base_frame(self):
        turned = self.call("goto", "right", pitch=90, yaw=0, roll=0)
        np.testing.assert_allclose(turned.at, (0.492, -0.14, 0.10), atol=1e-12)
        np.testing.assert_allclose(self.ik_targets[-1][1], (0.492, -0.14, 0.142), atol=1e-12)
        moved = self.call("goto", "right", by=(0.01, -0.02, -0.03))
        np.testing.assert_allclose(moved.at, (0.502, -0.16, 0.07), atol=1e-12)
        np.testing.assert_allclose(self.ik_targets[-1][1], (0.502, -0.16, 0.112), atol=1e-12)

    def test_measured_arrival_uses_harness_limits_and_keeps_exact_errors(self):
        from dataclasses import replace
        from rua_harness.motion.driver import REACH_DEG, REACH_M

        read = self.session._after_motion
        for mm, deg in ((6.12, .62), (9.99, 4.99), (10.01, 0.), (0., 5.01)):
            with self.subTest(mm=mm, deg=deg):
                def offset(arm):
                    state = read(arm)
                    turn = Rotation.from_euler("z", deg, degrees=True).as_matrix()
                    return replace(state, grasp_xyz=state.grasp_xyz + [mm / 1000, 0., 0.],
                                   rotation=turn @ state.rotation)

                with patch.object(self.session, "_after_motion", side_effect=offset):
                    move = self.call("goto", "left", by=(0, 0, -.01))
                self.assertEqual(move.reached, mm / 1000 <= REACH_M and deg <= REACH_DEG)
                self.assertAlmostEqual(move.err_mm, mm)
                self.assertAlmostEqual(move.err_deg, deg)

    def test_dec22_feedback_and_release_hint_are_independent(self):
        from dataclasses import replace

        base = self.session.card(None)[0]
        for legacy in (False, True):
            for hint in (False, True):
                self.session = self.open_session("move-j", dec22_feedback=legacy, release_hint=hint)
                card = self.session.card(None)[0]
                if hint:
                    self.assertTrue(card.startswith(base + "\nWhen releasing an object"))
                    self.assertIn("Repeating the current opening does not release the object.", card)
                    self.assertIn("call robot.look and end the cell.", card)
                    self.assertIn("next reply before any withdrawal.", card)
                else:
                    self.assertEqual(card, base)
                report = self.session.report(None)
                self.assertEqual(report["dec22_feedback"], legacy)
                self.assertEqual(report["release_hint"], hint)
                read = self.session._after_motion

                def offset(arm):
                    state = read(arm)
                    return replace(state, grasp_xyz=state.grasp_xyz + [.006, 0., 0.])

                with patch.object(self.session, "_after_motion", side_effect=offset):
                    move = self.call("goto", "left", by=(0, 0, -.01))
                self.assertEqual(move.reached, not legacy)
                self.assertEqual("short of target" in str(move), legacy)
                self.call("gripper", "left", .35)
                self.call("look", "head")
                lift = self.call("goto", "left", by=(0, 0, .02))
                self.assertEqual("Before crossing" in str(lift), legacy)

    def test_preview_and_readback_residual_use_their_actual_orientation(self):
        target = (0.52, -0.13, -0.38)
        self.predicted_wxyz = Rotation.from_euler("y", -1, degrees=True).as_quat(scalar_first=True)
        self.actual_wxyz = Rotation.from_euler("y", -2, degrees=True).as_quat(scalar_first=True)

        preview = self.call("goto", "right", target, pitch=90, yaw=0, roll=0, dry_run=True)
        self.assertAlmostEqual(preview.err_mm, 84 * math.sin(math.radians(0.5)), places=6)
        self.assertAlmostEqual(preview.err_deg, 1.0, places=6)
        move = self.call("goto", "right", target, pitch=90, yaw=0, roll=0)
        self.assertTrue(move.reached)
        self.assertAlmostEqual(move.err_mm, 84 * math.sin(math.radians(1.0)), places=6)
        self.assertAlmostEqual(move.err_deg, 2.0, places=6)

    def test_move_p_keeps_sdk_wire_pose_and_returns_grasp_coordinates(self):
        self.session = self.open_session("move-p")
        target = (0.52, -0.13, -0.38)
        move = self.call("goto", "left", target, pitch=0, yaw=90, roll=0)
        payload = self.calls[-2][2]
        self.assertEqual(self.calls[-2][:2], ("POST", "/move-p"))
        np.testing.assert_allclose(payload["left"]["xyz_m"], (0.52, -0.172, -0.38), atol=1e-12)
        self.assertTrue(move.reached)
        np.testing.assert_allclose(move.at, target, atol=1e-12)
        self.assertAlmostEqual(move.err_mm, 0.0)

    def measured_scene(self, objects):
        # Keep the real DepthScene carry, measurement history and arm callbacks.
        # Only the segmentation service and the measured input are fixtures.
        from rua_harness.vision.rgbd import DepthScene, Thing, _Record

        client = SimpleNamespace(health=lambda: {"ok": True}, close=lambda: None)
        with (patch.object(self.observer_module, "DepthScene", DepthScene),
              patch("rua_harness.vision.rgbd.Sam3Client", return_value=client)):
            self.session = self.open_session("move-j")
        scene = self.session.observer.scene
        for i, (center, size) in enumerate(objects, start=1):
            thing = Thing(i, f"object {i}", True, center, center[2] + size[2]/2, size,
                          grip_yaw=0., on_z=center[2] - size[2]/2)
            scene.records[i] = _Record(thing, np.empty((0, 3)), thing.label)
        scene.next_thing = len(objects) + 1
        return scene

    def test_repeat_lift_hint_is_opt_in_and_uses_per_arm_goal(self):
        full = self.call("gripper", "left", .42)
        self.assertIn("small test lift", str(full))
        self.assertEqual(vars(self.call("gripper", "left", .42)), vars(full))
        self.session = self.open_session("move-j", no_repeat_lift_hint=True)
        self.assertEqual(vars(self.call("gripper", "left", .42)), vars(full))
        self.call("gripper", "right", .80)
        self.assertIn("small test lift", str(self.call("gripper", "right", .42)))
        short = self.call("gripper", "left", .42)
        self.assertEqual(vars(short), dict(vars(full), notes=[
            "Grasp unverified. Soft tips may hold even at zero. Look at head and left_wrist."
        ]))
        # The mock right encoder reads zero despite a nonzero requested opening.
        right = self.call("gripper", "right", .42)
        self.assertNotEqual(right.opening, right.goal)
        self.assertNotIn("small test lift", str(right))
        self.assertIn("small test lift", str(self.call("gripper", "left", .35)))
        self.assertIn("Opening increased", str(self.call("gripper", "left", .60)))
        self.assertIn("small test lift", str(self.call("gripper", "left", .42)))
        self.assertTrue(self.session.report(None)["no_repeat_lift_hint"])

    def test_partial_closure_lift_once_regrip_release_and_arm_isolation(self):
        scene = self.measured_scene([((.46, .14, .058), (.03, .025, .02))])
        pictures = []
        self.session._attach = lambda *args: pictures.append(args)
        for goal in (.7, .5, .38):
            grip = self.call("gripper", "left", goal, speed=15, force=20)
            self.assertIsNone(grip.holding)
            self.assertIn("Grasp unverified", str(grip))
            self.call("look", "head")
        self.assertFalse(pictures)
        self.call("goto", "left", by=(0, 0, .02), dry_run=True)
        self.assertFalse(pictures)
        move = self.call("goto", "left", by=(0, 0, .02))
        self.assertIn("If held without slip", str(move))
        self.call("look", "head")
        state = self.call("state")
        self.assertIsNone(state["left"]["holding"])
        self.assertEqual(state["right"]["carry_estimates"], [])
        np.testing.assert_allclose(state["left"]["carry_estimates"][0]["center_m"], (.46, .14, .078))
        self.assertEqual(scene.things()[0].center, (.46, .14, .058))
        self.call("gripper", "left", .38)
        self.call("goto", "left", by=(0, 0, .02))
        self.call("look", "head")
        self.assertEqual(len(pictures), 1)
        self.assertEqual(pictures[0][0], "lift_check")
        self.call("gripper", "left", .34)
        self.call("look", "head")
        self.call("goto", "left", by=(0, 0, .02))
        self.call("look", "head")
        self.assertEqual(len(pictures), 2)
        self.call("gripper", "left", .60)
        self.assertEqual(self.call("state")["left"]["carry_estimates"], [])
        placed = scene._place(1, scene.records[1])
        np.testing.assert_allclose(placed, (.46, .14, .118))
        self.call("goto", "left", by=(.10, 0, 0))
        np.testing.assert_allclose(scene._place(1, scene.records[1]), placed)
        self.assertFalse(self.call("gripper", "left", "open").holding)

    def test_rotation_of_off_center_right_hand_estimate(self):
        self.measured_scene([((.492, -.13, .10), (.03, .025, .02))])
        self.call("gripper", "right", "open")
        self.call("gripper", "right", .55)
        start = Rotation.from_quat(self.sdk_poses["right"]["wxyz"], scalar_first=True)
        self.sdk_poses["right"]["wxyz"] = (Rotation.from_euler("z", 90, degrees=True) * start
                                         ).as_quat(scalar_first=True).tolist()
        state = self.call("state")
        self.assertEqual(state["left"]["carry_estimates"], [])
        np.testing.assert_allclose(state["right"]["carry_estimates"][0]["center_m"], (.44, -.098, .1))

    def test_harness_load_advice_has_no_effect_on_dispatch(self):
        self.measured_scene([((.45, .14, .04), (.04, .03, .08)),
                             ((.55, .14, .03), (.08, .06, .06))])
        self.call("gripper", "left", .38)
        self.call("look", "head")

        def sample(q, goal, op, path):
            trace = path.trace
            trace.centers = np.linspace([.45, .14, .058], [.65, .14, .058], 21)
            trace.rotations = np.tile(np.eye(3), (21, 1, 1))
            trace.fingertips = trace.centers[:, None, :] + [0., 0., .1]
            return {}

        self.session._ik.check_move_j = sample
        preview = self.call("goto", "left", (.65, .14, .058), dry_run=True)
        self.assertIn("what it holds goes", str(preview))
        self.assertIn("Thing#2", str(preview))
        self.assertIn("lift first", str(preview))
        self.assertTrue(preview.reached)
        self.assertFalse(any(call[1] == "/move-j" for call in self.calls))
        move = self.call("goto", "left", (.65, .14, .058))
        self.assertTrue(move.reached)
        self.assertIn("what it holds goes", str(move))
        self.assertIn("Pre-move prediction", str(move))
        self.assertNotIn("lift first", str(move))
        for event in self.events:
            if event["kind"] in ("ik_solution", "sdk_pose_verification"):
                self.assertNotIn("lift first", str(event))
        self.assertEqual(sum(call[1] == "/move-j" for call in self.calls), 1)

    def test_carried_load_clears_obstacle_by_12mm(self):
        from rua_harness.real.tron2.carry import path_advice
        from rua_harness.real.tron2.self_collision import MoveJTrace

        # Grasp at 58 mm, bottom at 30 mm. At a 90 mm grasp height
        # the load clears the 50 mm obstacle by 12 mm.
        scene = self.measured_scene([((.58, .14, .025), (.08, .06, .05)),
                                     ((.45, .14, .05), (.04, .03, .04))])
        self.call("gripper", "left", .38)
        self.assertIn(2, scene.carried)
        xyz = np.linspace([.45, .14, .090], [.70, .14, .090], 26)
        trace = MoveJTrace(centers=xyz, fingertips=xyz[:, None, :] + [0., 0., .1])
        for preview in (True, False):
            self.assertFalse(path_advice(scene, "left", trace, dry_run=preview))
        from rua_harness.real.tron2.carry import dec22_path_advice

        trace.rotations = np.tile(np.eye(3), (len(xyz), 1, 1))
        self.assertIn("only ~12 mm", dec22_path_advice(scene, "left", trace)[0])
        # One-view margin plus held-object slack: 40 mm total.
        for depth in (.001, .039):
            xyz[:, 2] = .050 + .028 - depth
            self.assertFalse(path_advice(scene, "left", trace, dry_run=True))
        xyz[:, 2] = .050 + .028 - .041
        self.assertIn("what it holds goes", path_advice(scene, "left", trace, dry_run=True)[0])

    def test_fingertip_warning_requires_entering_below_top(self):
        from rua_harness.real.tron2.carry import path_advice
        from rua_harness.real.tron2.self_collision import MoveJTrace
        scene = self.measured_scene([((.5, 0., .02), (.08, .06, .04))])

        def check(start, end):
            xyz = np.linspace(start, end, 20)
            trace = MoveJTrace(xyz, np.tile(np.eye(3), (20, 1, 1)), xyz[:, None, :])
            return path_advice(scene, "left", trace, dry_run=True)

        for z in (.040, .041, .052, .053, .060):
            self.assertFalse(check((.4, 0, z), (.6, 0, z)))
        self.assertFalse(check((.4, 0, .025), (.6, 0, .025)))
        self.assertIn("the fingers go", check((.4, 0, .015), (.6, 0, .015))[0])
        self.assertFalse(check((.4, 0, .15), (.6, 0, .15)))
        self.assertFalse(check((.5, 0, .01), (.6, 0, .01)))
        self.assertFalse(check((.5, 0, .1), (.5, 0, .01)))

    def test_closed_soft_grasp_pairs_real_lift_once_without_extra_motion(self):
        pictures = []
        self.session._attach = lambda *args: pictures.append(args)
        self.call("gripper", "right", "close")
        self.call("look", ["head", "right_wrist"])
        self.call("goto", "right", by=(0, 0, .02), dry_run=True)
        self.call("look", "head")
        self.assertFalse(pictures)
        move = self.call("goto", "right", by=(0, 0, .02))
        self.assertIn("right_wrist", str(move))
        self.call("look", ["head", "right_wrist"])
        self.call("look", "head")
        (kind, image, caption), = pictures
        self.assertEqual(kind, "lift_check")
        self.assertEqual(image.shape, (20, 30, 3))
        self.assertIn("20.0 mm", caption)
        event, = [e for e in self.events if e["kind"] == "lift_check"]
        self.assertEqual((event["arm"], event["before"], event["after"]),
                         ("right", "snapshots/0002", "snapshots/0004"))
        self.assertIsNone(self.call("state")["right"]["holding"])
        self.assertEqual([path for method, path, _ in self.calls if method == "POST"],
                         ["/gripper", "/move-j"])

    def test_unobserved_close_captures_baseline_and_open_cancels_check(self):
        self.call("gripper", "left", "close")
        self.call("goto", "left", by=(0, 0, .025), dry_run=True)
        self.assertEqual(self.captures, 1)
        self.call("goto", "left", by=(0, 0, .025))
        self.assertEqual(self.captures, 2)
        self.call("gripper", "left", "open")
        self.call("look", "head")
        self.assertFalse(any(e["kind"] == "lift_check" for e in self.events))

    def test_static_vision_reuses_one_frame_then_refreshes_once_after_each_motion(self):
        self.assertEqual(self.captures, 1, "open captures exactly once")
        self.call("look", "head")
        self.assertEqual(self.captures, 2, "look always requests an explicit fresh capture")
        for _ in range(10):
            self.assertIsNotNone(self.call("to_world", "head", (5, 4)).xyz)
        self.assertEqual(self.call("to_pixel", (0, 0, 1), "head"), (5.0, 4.0))
        self.call("camera", "head")
        self.assertEqual(int(self.call("image", "head")[0, 0, 0]), 2)
        self.assertEqual(self.call("find", "head", "target"), "head:2")
        self.assertEqual(self.call("measure", "target"), "head:2")
        self.assertEqual(self.captures, 2, "static projection and measurements share the displayed frame")

        self.call("gripper", "left", "close")
        self.call("state")
        self.call("things")
        self.assertEqual(self.session.frames(), {}, "automatic cell recording never captures or relabels stale frames")
        self.assertEqual(self.captures, 2)
        self.assertEqual(self.call("measure", "target"), "head:3")
        self.assertEqual(int(self.session.frames()["head"][0, 0, 0]), 3)
        self.assertEqual(self.call("find", "head", "target"), "head:3")

        self.joint_change = 0.2
        self.call("goto", "right")
        self.assertEqual(self.captures, 3)
        self.assertEqual(int(self.call("image", "head")[0, 0, 0]), 4)
        self.call("look", "all")
        self.session.conclude(0)
        self.assertEqual(self.captures, 5, "conclude does not capture")

    def test_wrist_to_world_works_without_sam3_and_tracks_capture_availability(self):
        self.session = self.open_session("move-j", sam3_url=None)
        missing = self.call("to_world", "right_wrist", (5, 4))
        self.assertIsNone(missing.xyz)
        self.assertIn("right_wrist depth is unavailable", missing.warning)

        self.depth_m.update(left_wrist=0.22, right_wrist=0.32)
        self.call("look", "right_wrist")
        for camera, expected in self.depth_m.items():
            with self.subTest(camera=camera):
                point = self.call("to_world", camera, (5, 4))
                self.assertEqual(point.xyz, (0.0, 0.0, expected))
                self.assertEqual(point.cam, camera)

        del self.depth_m["right_wrist"]
        self.call("look", "right_wrist")
        self.assertIsNone(self.call("to_world", "right_wrist", (5, 4)).xyz)
        self.assertEqual(self.call("to_world", "right_wrist", (5, 4), z=0.28).xyz, (0.0, 0.0, 0.28))
        self.assertTrue(all(method == "GET" for method, _, _ in self.calls))

    def test_scene_measures_the_wrist_pixel_without_searching_other_cameras(self):
        from rua_harness.vision.rgbd import DepthScene
        from rua_harness.vision.sam3_client import Segment

        sam_calls = []
        mask = np.zeros((10, 12), dtype=bool)
        mask[2:8, 2:9] = True

        def segment(_image, **prompt):
            sam_calls.append(prompt)
            return [Segment(mask, 0.9, (2, 2, 8, 7), int(mask.sum()))]

        client = SimpleNamespace(health=lambda: {"ok": True}, close=lambda: None, segment=segment)
        self.depth_m["right_wrist"] = 0.32
        with (patch.object(self.observer_module, "DepthScene", DepthScene),
              patch("rua_harness.vision.rgbd.Sam3Client", return_value=client)):
            self.session = self.open_session("move-j")
        wrist = self.call("measure", ("right_wrist", (5, 4)))
        self.assertTrue(wrist.found)
        self.assertEqual(wrist.views, ["right_wrist"])
        self.assertAlmostEqual(wrist.center_xyz[2], 0.32)
        self.assertEqual([call.get("points") for call in sam_calls], [[(5.0, 4.0)]])
        head = self.call("measure", "object")
        self.assertEqual(head.views, ["head"])
        self.assertAlmostEqual(head.center_xyz[2], 1.0)
        self.assertEqual(len(sam_calls), 2)

        del self.depth_m["right_wrist"]
        self.call("look", "right_wrist")
        missing = self.call("measure", ("right_wrist", (5, 4)))
        self.assertFalse(missing.found)
        self.assertIn("right_wrist depth is unavailable", missing.why_missing)
        self.assertEqual(len(sam_calls), 2)
        self.assertTrue(all(method == "GET" for method, _, _ in self.calls))

    def test_projection_modes_are_exclusive_and_recoverable(self):
        pair = ("left_wrist", (4, 4))
        with self.assertRaisesRegex(self.live.CallFailed, "z and pair are mutually exclusive"):
            self.call("to_world", "head", (5, 4), pair=pair, z=0.0)
        self.assertFalse(self.session.over)
        self.assertIsNotNone(self.call("to_world", "head", (5, 4)).xyz)
        self.assertEqual(self.call("to_world", "head", (5, 4), z=0.25).xyz[2], 0.25)
        self.assertIn("two views", self.call("to_world", "head", (5, 4), pair=pair).source)
        self.assertTrue(all(method == "GET" for method, _, _ in self.calls))

    def test_projection_rejects_pixels_outside_either_camera(self):
        outside = [
            ("right_wrist", (12, 4), {"z": 1.0}, "right_wrist"),
            ("right_wrist", (5, 10), {}, "right_wrist"),
            ("head", (5, 4), {"pair": ("left_wrist", (-1, 4))}, "left_wrist"),
        ]
        for cam, pixel, options, invalid_cam in outside:
            with self.subTest(cam=cam, pixel=pixel, options=options):
                with self.assertRaisesRegex(self.live.CallFailed, f"outside {invalid_cam} image"):
                    self.call("to_world", cam, pixel, **options)
        self.assertIsNotNone(self.call("to_world", "right_wrist", (5, 4), z=1.0).xyz)
        self.assertIsNotNone(self.call("to_world", "head", (5, 4)).xyz)

    def test_preview_and_rejected_motion_leave_clean_frames(self):
        self.call("goto", "left", dry_run=True)
        self.rejection = "OEM rejected motion"
        with self.assertRaisesRegex(self.live.CallFailed, self.rejection):
            self.call("goto", "left")
        self.call("camera", "head")
        self.assertEqual(self.captures, 1)
        self.assertFalse(self.session.over)

    def test_preview_and_execution_both_refuse_self_collision_before_sdk_write(self):
        from rua_harness.real.tron2.self_collision import Tron2SelfCollision

        self.joint_change = 0.2
        collision = Tron2SelfCollision(("wrist_yaw_R_Link", "base_2_Link"), 0.75, 0.003)
        checked = []

        def check(seed, goal, openings, path):
            self.assertEqual(path, MoveJPath("right", "auto", 42, _TABLE))
            self.assertEqual(self.calls[-1][:2], ("GET", "/state"))
            checked.append((list(seed), goal.tolist(), openings))
            raise collision

        self.session._ik.check_move_j = check
        preview = self.call("goto", "right", dry_run=True)
        self.assertFalse(preview.reached)
        self.assertTrue(preview.blocked)
        self.assertFalse(preview.moved)
        self.assertIn(str(collision), str(preview))
        with self.assertRaisesRegex(self.live.CallFailed, "wrist_yaw_R_Link hits base_2_Link"):
            self.call("goto", "right")
        self.assertEqual(len(checked), 2)
        self.assertEqual(checked[0], checked[1])
        self.assertEqual(checked[0][2], (0.94, 0.0))
        self.assertTrue(all(method != "POST" for method, _, _ in self.calls))
        refusals = [event for event in self.events if event["kind"] == "ik_refused"]
        self.assertEqual([event["dry_run"] for event in refusals], [True, False])
        self.assertEqual(refusals[0]["links"], ["wrist_yaw_R_Link", "base_2_Link"])
        self.assertFalse(self.session.over)
        self.assertEqual(self.captures, 1)

    def test_alternatives_scan_full_pitch_yaw_grid_plus_local_patch_across_wrap(self):
        from rua_harness.real.tron2.alternatives import Request, candidates

        req = Request("left", (.4, .1, -.2), (37., 178., 12.), -.3, (0.,) * 16, (.94, .94), 30, True, "auto", _TABLE)
        poses = list(candidates(req))
        self.assertEqual(len(poses), len(set(poses)))
        same = {(p, y) for arm, z, p, y, r in poses if arm == "left" and z == -.2 and r == 12.}
        for p in [*range(0, 91, 15), 37]:
            for y in [*range(-180, 180, 15), 178]:
                self.assertEqual((p, y) in same, (p, y) != (37, 178))
        self.assertIn((42, -177), same)
        self.assertIn((27, 168), same)
        self.assertIn(("right", -.2, 37, 178, 12), poses)

    def test_refusal_returns_all_checked_options_without_executing_them(self):
        from rua_harness.real.tron2.ik import IKUnreachable

        self.session = self.open_session("move-j", grasp_offset_mm=30)
        target = (.48, .106, -.05)
        calls = []
        allowed = {(-180, 0): 2., (-165, 0): 1., (-135, 0): 3., (165, 90): 4.}
        # At vertical pitch, compare rotations directly (Euler angles are ambiguous).
        expected = [(self.live.rotation_of(p, y, 12), d) for (y, p), d in allowed.items()]

        def evaluate(jobs):
            calls.append(len(jobs))
            for arm, sdk, quat, q, openings, path in jobs:
                self.assertEqual(path, MoveJPath(arm, "auto", 30, _TABLE))
                self.assertEqual(arm, "right")  # one closed claw
                self.assertEqual(tuple(self.joints), q)
                self.assertEqual(openings, (self.opening / 100, 0.))
                rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()
                tool = rotation @ self.live._SDK_FROM_RUA_TOOL
                grasp = sdk - .030 * rotation[:, 2]
                np.testing.assert_allclose(grasp[:2], target[:2], atol=1e-12)
                if abs(grasp[2] - target[2]) > 1e-9:
                    yield "ik", None
                elif np.allclose(tool, self.live.rotation_of(0, -150, 12)):
                    yield "collision", ("wrist", "base")
                else:
                    yield next((("ok", d) for rot, d in expected if np.allclose(tool, rot)), ("ik", None))

        self.session._alternatives._map = evaluate
        kwargs = dict(pitch=90, yaw=0, roll=12)
        with patch.object(self.session._ik, "solve", side_effect=IKUnreachable("right", .01, 1.)):
            preview = self.call("goto", "right", target, dry_run=True, **kwargs)
            self.assertFalse(preview.reached)
            self.assertIn("pitch=0, yaw=-165", preview.alternatives[0])
            self.assertIn("pitch 0: yaw -180..-165, -135", preview.alternatives)
            self.assertIn("pitch 90: yaw 165", preview.alternatives)
            self.assertIn("wrist / base", str(preview))
            event = self.events[-1]
            self.assertEqual(event["alternatives"], preview.alternatives)
            self.assertEqual(event["alternative_search"]["counts"]["ok"], 4)
            self.assertGreaterEqual(calls[0], 7 * 24 - 1 + 24)
            with self.assertRaisesRegex(self.live.CallFailed, "reachable instead:"):
                self.call("goto", "right", target, **kwargs)
            self.assertTrue(self.events[-1]["alternative_search"]["cache_hit"])
            self.joints[0] += .001
            self.call("goto", "right", target, dry_run=True, **kwargs)
            self.opening = 60
            self.call("goto", "right", target, dry_run=True, **kwargs)
        self.assertEqual(len(calls), 3)
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))

    def test_only_passed_move_j_paths_become_alternatives(self):
        from rua_harness.real.tron2 import alternatives
        from rua_harness.real.tron2.self_collision import Tron2SelfCollision

        q, goal, openings = (0.,) * 16, [.1] * 14, (.94, 0.)
        path = MoveJPath("left", "auto", 30, _TABLE)
        job = ("left", [.4, .1, -.2], [1., 0., 0., 0.], q, openings, path)
        with patch.object(alternatives, "_solver", create=True) as solver:
            solver.solve_candidates.return_value = [goal]
            solver.check_move_j.side_effect = Tron2SelfCollision(("wrist", "base"), .4, .003)
            self.assertEqual(alternatives._evaluate(job), ("collision", ("wrist", "base")))
            solver.check_move_j.assert_called_once_with(q, goal, openings, path)
            solver.check_move_j.side_effect = TableCollision(("jaw", "measured_table"), .9, .003)
            self.assertEqual(alternatives._evaluate(job), ("table_collision", ("jaw", "measured_table")))

    def test_failed_flip_preserves_direct_collision_and_residual(self):
        from rua_harness.real.tron2.ik import IKUnreachable

        self.session = self.open_session("move-j", symmetric_ik=True)

        def solve(side, xyz, quat, seed):
            if self.ik_targets:
                raise IKUnreachable(side, .038, 24.)
            return self.solve(side, xyz, quat, seed)

        self.session._ik.solve = solve
        collision = TableCollision(("jaw", "measured_table"), .9, .003)
        with patch.object(self.session._ik, "check_move_j", side_effect=collision):
            result = self.call("goto", "left", pitch=45, yaw=-40, dry_run=True)
        self.assertTrue(result.blocked)
        self.assertFalse(result.moved or result.reached)
        self.assertAlmostEqual(result.err_mm, 0.)
        self.assertIn("jaw hits measured_table", str(result))
        self.assertIn("38.00 mm", str(result))
        self.assertEqual(self.events[-1]["reason"], "table_collision")
        self.assertNotIn("curve", str(result))
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))

    def test_soft_touch_is_disclosed_in_the_preview(self):
        with patch.object(self.session._ik, "check_move_j", return_value={"tip_overlap_m": .0028}):
            result = self.call("goto", "left", dry_run=True)
        self.assertTrue(result.reached)
        self.assertIn("2.8 mm", str(result))
        self.assertFalse(result.blocked or result.moved)

    def test_invalid_head_fit_cannot_reuse_old_table_or_send_a_move(self):
        self.table_metadata = {"table_error": "no table"}
        self.call("look", "head")
        move = self.call("goto", "right", dry_run=True)
        self.assertTrue(move.blocked)
        self.assertIn("no table", str(move))
        self.assertFalse(move.reached or move.moved)
        with self.assertRaisesRegex(self.live.CallFailed, "no table"):
            self.call("goto", "right", path="swing")
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))

    def test_curve_metrics_are_reported_only_in_preview(self):
        metrics = {"off_m": .1586, "dip_m": .024, "tip_overlap_m": 0.}
        with patch.object(self.session._ik, "check_move_j", return_value=metrics):
            for dry_run in (True, False):
                move = self.call("goto", "left", dry_run=dry_run)
                self.assertTrue(move.reached)
                self.assertEqual(move.moved, not dry_run)
                self.assertEqual("158.6 mm" in str(move), dry_run)
        post, = [payload for method, _, payload in self.calls if method == "POST"]
        self.assertEqual(post["path"], "auto")

    def test_table_preview_dispatch_and_alternatives_keep_the_same_policy(self):
        self.session = self.open_session("move-j", grasp_offset_mm=30)
        for mode in ("auto", "swing"):
            problem = TableCollision(("jaw", "measured_table"), .9, .003)

            def evaluate(jobs):
                for *_, path in jobs:
                    self.assertEqual(path, MoveJPath("left", mode, 30, _TABLE))
                    yield problem.reason, getattr(problem, "links", None)

            self.session._alternatives._map = evaluate
            with patch.object(self.session._ik, "check_move_j", side_effect=problem):
                move = self.call("goto", "left", dry_run=True, path=mode)
                self.assertFalse(move.moved or move.reached)
                self.assertTrue(move.blocked)
                self.assertIn(str(problem), str(move))
                self.assertFalse(move.alternatives)
                self.assertFalse(self.events[-1]["alternative_search"]["cache_hit"])
                with self.assertRaises(self.live.CallFailed):
                    self.call("goto", "left", path=mode)
                self.assertEqual(self.events[-1]["reason"], problem.reason)
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))
        self.call("goto", "left", path="swing")
        post, = [payload for method, _, payload in self.calls if method == "POST"]
        self.assertEqual((post["path"], post["grasp_offset_mm"]), ("swing", 30))

    def test_preview_refusal_labels_sdk_residual_and_does_not_invent_grasp_error(self):
        from rua_harness.real.tron2.ik import IKUnreachable

        def solve_failure(side, _xyz, _wxyz, _seed):
            raise IKUnreachable(side, 0.012, 1.5)

        self.session._ik.solve = solve_failure
        target = (0.52, -0.13, -0.38)
        preview = self.call("goto", "right", target, pitch=90, yaw=0, roll=0, dry_run=True)
        self.assertFalse(preview.reached)
        self.assertIsNone(preview.err_mm)
        self.assertAlmostEqual(preview.err_deg, 1.5)
        self.assertIn("12.00 mm", str(preview))
        self.assertEqual(preview.alternatives, [])
        self.assertIn("Alternatives: 0/", str(preview))
        self.assertIn("pitch 0..90 x full yaw", str(preview))
        self.assertTrue(all(method != "POST" for method, _, _ in self.calls))
        event = self.events[-1]
        self.assertEqual(event["kind"], "ik_refused")
        self.assertEqual(event["reference_point"], "grasp_point")
        self.assertEqual(event["error_reference_point"], "sdk_tcp")
        np.testing.assert_allclose(event["target_m"], target, atol=1e-12)
        np.testing.assert_allclose(event["sdk_target_m"], (0.52, -0.13, -0.338), atol=1e-12)

    def test_bridge_collision_refusal_is_not_logged_as_sdk_motion(self):
        message = "self-collision: wrist_yaw_R_Link hits base_2_Link at measured start"
        response = httpx.Response(200, json={
            "result": "not_executed", "message": message,
            "self_collision": {"links": ["wrist_yaw_R_Link", "base_2_Link"],
                               "fraction": 0.0, "penetration_m": 0.003},
        })
        self.bridge_fault = lambda request: response if request.url.path == "/move-j" else None
        with self.assertRaisesRegex(self.live.CallFailed, message):
            self.call("goto", "right")
        self.assertFalse(any(event["kind"] == "sdk_motion" for event in self.events))
        self.assertEqual(self.events[-1]["stage"], "bridge")
        self.assertFalse(self.session.over)
        self.assertEqual(self.captures, 1)

    def test_capture_failure_keeps_dirty_frame_until_success(self):
        self.call("gripper", "left", "close")
        self.bridge_fault = lambda req: httpx.Response(503) if req.url.path == "/capture" else None
        with self.assertRaisesRegex(self.live.CallFailed, "HTTP 503"):
            self.call("image", "head")
        self.assertEqual(self.session.frames(), {})
        self.bridge_fault = None
        self.assertEqual(int(self.call("image", "head")[0, 0, 0]), 2)

    def test_move_j_duration_uses_largest_joint_delta_and_duration_bounds(self):
        for distance, expected in ((0.12, 1.2), (0.96, 2.0), (2.5, 4.5)):
            with self.subTest(distance=distance):
                self.joint_change = distance
                self.call("goto", "right")
                move = next(payload for _, path, payload in reversed(self.calls) if path == "/move-j")
                self.assertAlmostEqual(move["duration_s"], expected)
                self.assertFalse(any(self.joints[:7]))

    def test_http_401_aborts_instead_of_retrying_with_other_vision_tools(self):
        self.bridge_fault = lambda _: httpx.Response(401, text="invalid test-token")
        with self.assertRaisesRegex(self.live.Stop, r"HTTP 401: invalid \[redacted\]"):
            self.call("look", "head")
        self.assertTrue(self.session.over)
        self.assertEqual(len(self.session.errors), 1)
        count = len(self.calls)
        with self.assertRaises(self.live.Stop):
            self.call("state")
        self.assertEqual(len(self.calls), count)

    def test_connection_refusal_stops_from_read_only_state(self):
        def refused(request):
            raise httpx.ConnectError("Connection refused", request=request)

        self.bridge_fault = refused
        with self.assertRaisesRegex(self.live.Stop, "Connection refused"):
            self.call("state")
        self.assertTrue(self.session.over)

    def test_disconnected_peer_stops_from_capture(self):
        def disconnected(request):
            raise httpx.RemoteProtocolError("Server disconnected", request=request)

        self.bridge_fault = disconnected
        with self.assertRaisesRegex(self.live.Stop, "Server disconnected"):
            self.call("look", "head")
        self.assertTrue(self.session.over)

    def chapter_robot(self, backend="move-j"):
        """Official RGB-D geometry and proxy, with synthetic depth and deterministic SAM3."""
        from rua_harness.vision.rgbd import DepthScene
        from rua_harness.vision.sam3_client import Segment
        from rua_harness.real.tron2.chapter_proxy import Robot

        pixels = np.zeros((10, 12), dtype=bool)
        pixels[2:8, 2:9] = True
        segment = Segment(pixels, .9, (2, 2, 8, 7), int(pixels.sum()))
        client = SimpleNamespace(health=lambda: {"ok": True}, close=lambda: None,
                                 segment=lambda _image, **kwargs: [segment])
        with (patch.object(self.observer_module, "DepthScene", DepthScene),
              patch("rua_harness.vision.rgbd.Sam3Client", return_value=client)):
            self.session = self.open_session(backend, prompt_version="tron2", instruction="Observe only")
        self.assertIsInstance(self.session.observer.scene, DepthScene)
        return Robot(self.session.dispatch)

    def test_chapter_card_status_and_aliases(self):
        from rua_harness.runtime.card import system_prompt
        from rua_harness.robot.results import Status

        robot = self.chapter_robot()
        s = self.session
        from rua_harness.runtime.card import PROMPTS
        folder = PROMPTS / s.prompt_folder()
        self.assertEqual(folder.name, "tron2")
        prompt = system_prompt(str(folder), variant=s.prompt_variant())
        self.assertEqual(len(sorted(folder.glob("*.md"))), 6)
        self.assertEqual([line.split()[1] for line in prompt.splitlines() if line.startswith("# ")],
                         ["1.", "2.", "3.", "4.", "5.", "6."])
        card, info = s.card(None)
        self.assertEqual(info["grasp_offset_mm"], 30)
        for text in ("Prepare", "Observe only", "-0.475", "left:", "right:", "MoveJ", "30 mm"):
            self.assertIn(text, card)
        self.assertIn("along Y", robot.goto.__doc__)
        state = robot.state()
        self.assertIsInstance(state, Status)
        self.assertEqual(state.left.at, robot.task.start["left"][0])
        self.assertEqual(state.left.gripper, .94)
        self.assertIsNone(state.left.holding)
        self.assertEqual(state.right.home_dist_m, 0)
        self.assertEqual(state.table_z, -.475)
        self.assertEqual(state["left"]["opening"], .94)
        self.assertEqual(len(state.head["joints_rad"]), 2)
        for name in ("left", "right"):
            cam = name + "_wrist"
            self.assertEqual(robot.look(name).cams, [cam])
            self.assertEqual(robot.camera(name).name, cam)
            self.assertEqual(robot.find(name, "object")[0].cam, cam)
            np.testing.assert_array_equal(robot.image(name), robot.image(cam))
            self.assertEqual(robot.to_pixel((0, 0, 1), name), robot.to_pixel((0, 0, 1), cam))
            self.assertEqual(robot.to_world(name, (5, 4), z=1).xyz, robot.to_world(cam, (5, 4), z=1).xyz)
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))

    def test_chapter_remeasure_adds_wrist_views_and_keeps_id(self):
        robot = self.chapter_robot()
        item = robot.measure("object")
        self.assertEqual(item.views, ["head"])
        self.assertIn("head only", str(item))
        self.depth_m.update(left_wrist=1., right_wrist=1.)
        self.session.pictures_shown()
        new = robot.measure(item)
        self.assertEqual(item.id, new.id)
        self.assertEqual(new.views, list(self.live.CAMERAS))
        self.assertNotEqual(new.frame_ids["head"], item.frame_ids["head"])
        self.assertEqual(robot.measure("object", cams=["left"]).views, ["left_wrist"])
        mask = robot.find("left", "object")[0]
        for target in [mask, ("right", (5, 4)), "object"]:
            self.assertEqual(robot.measure(target).views, new.views)
        self.assertEqual(robot.measure([mask, robot.find("head", "object")[0]]).views, ["head", "left_wrist"])
        del self.depth_m["left_wrist"]
        robot.look("all")
        self.assertEqual(robot.measure(new).views, ["head", "right_wrist"])
        self.assertFalse(robot.measure(("left", (5, 4))).found)

    def test_chapter_old_mask_cannot_supply_old_depth_or_cover_new_image(self):
        robot = self.chapter_robot()
        mask = robot.find("head", "object")[0]
        item = robot.measure(mask)
        before = self.captures
        self.assertFalse(robot.look("head", masks=[mask, item]).notes)
        self.assertEqual(self.captures, before)
        self.depth_m["head"] = .8
        robot.look("all")
        self.assertIn("earlier frame", str(robot.look("head", masks=[item])))
        for target in (mask, [mask]):
            self.assertFalse(robot.measure(target).found)
        updated = robot.measure(item)
        self.assertAlmostEqual(updated.center[2], .8, places=4)
        self.assertEqual(updated.id, item.id)
        self.assertEqual(robot.things[0].center, updated.center)
        self.assertEqual(item.center[2], 1.)
        self.assertNotIn("earlier frame", str(robot.look("head", masks=updated)))

    def test_chapter_state_in_official_worker(self):
        import sys
        if sys.platform != "linux":
            self.skipTest("official cell worker requires Linux")
        from rua_harness.kernel.host import Kernel

        self.chapter_robot()
        with TemporaryDirectory() as root:
            kernel = Kernel(Path(root) / "workspace", self.session.dispatch, proxy=self.session.proxy)
            try:
                result = kernel.run("s = robot.state()\nprint(s, s.left.at, s.right.holding)\n"
                                    "help(robot.goto)\nprint(robot.measure('object').views, robot.camera('left').name)")
            finally:
                kernel.close()
        self.assertIsNone(result.error)
        self.assertIn("along Y", result.output)
        self.assertIn("left_wrist", result.output)
        self.assertIn("holding=None", result.output)

    def test_chapter_two_instances_new_measurement_beats_changed_ranking(self):
        from rua_harness.vision.sam3_client import Segment

        robot = self.chapter_robot()
        self.depth_m.update(left_wrist=1., right_wrist=1.)
        robot.look("all")

        def instance(x, score):
            pixels = np.zeros((10, 12), dtype=bool)
            pixels[2:8, x:x+4] = True
            return Segment(pixels, score, (x, 2, x+3, 7), 24)

        scene = self.session.observer.scene
        scene.sam.segment = lambda *_a, **_kw: [instance(1, .97), instance(7, .82)]
        original = robot.measure("object")
        self.assertLess(original.center[0], 0)
        self.assertIn("other 'object'", str(original.notes))
        self.session.pictures_shown()
        scene.sam.segment = lambda *_a, **_kw: [instance(7, .97), instance(2, .82)]
        moved = robot.measure(original)
        self.assertEqual(moved.id, original.id)
        self.assertLess(moved.center[0], 0)
        self.assertGreater(moved.center[0], original.center[0])
        self.assertIn("moved", str(moved.notes))
        self.assertEqual(moved.views, list(self.live.CAMERAS))
        self.assertGreater(robot.measure("object").center[0], 0)
        self.session.pictures_shown()
        count = self.captures
        mask = robot.find("left", "object")[0]
        self.assertEqual(self.captures, count + 1)
        self.assertTrue(robot.measure(mask).found)
        self.assertEqual(self.captures, count + 1)

    def test_chapter_check_mode_table_and_unavailable_actions(self):
        from rua_harness.real.tron2.chapter_proxy import Robot

        self.table_metadata = {}
        with patch.object(self.live, "fit_table", return_value=_TABLE):
            session = self.open_session("move-j", allow_motion=False, prompt_version="tron2")
        robot = Robot(session.dispatch)
        self.assertEqual(robot.state().table_z, -.475)
        self.assertIn("Observation only", session.card(None)[0])
        for action in (lambda: robot.goto("left", by=(0, 0, .01)),
                       lambda: robot.gripper("left", .5), robot.home, lambda: robot.wait(1)):
            with self.assertRaises(self.live.CallFailed):
                action()
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))
        with patch.object(self.live, "fit_table", side_effect=self.live.TableUnavailable("no table")):
            robot.look("head")
        self.assertIsNone(robot.state().table_z)

    def test_chapter_mock_move_invalidates_outlines_and_refreshes_the_rig(self):
        robot = self.chapter_robot()
        old = robot.measure("object")
        self.depth_m.update(left_wrist=1., right_wrist=1.)
        before = self.captures
        self.assertTrue(robot.goto("left", by=(0, 0, .03)).reached)
        self.assertAlmostEqual(robot.state().left.home_dist_m, .03)
        new = robot.measure(old)
        self.assertEqual(self.captures, before + 1)
        self.assertEqual(new.views, list(self.live.CAMERAS))
        self.assertEqual(new.id, old.id)
        self.assertFalse(robot.measure(old.masks["head"]).found)
        robot.gripper("left", .5, speed=25, force=30)
        state = robot.state()
        self.assertEqual(state.left.gripper, .5)
        self.assertEqual(state.left.goal, .5)
        self.assertEqual(state.step, 2)
        self.assertEqual(robot.task.step, 2)
        self.assertEqual(robot.image("left")[0, 0, 0], before + 2)
        self.assertEqual([path for method, path, _ in self.calls if method == "POST"], ["/move-j", "/gripper"])

    def native_robot(self, *, allow=True, limit=None):
        from rua_harness.real.tron2.chapter_proxy import Robot
        from rua_harness.real.tron2.limx_planner import Preview
        from rua_harness.real.tron2.self_collision import MoveJTrace
        from scipy.spatial.transform import Rotation

        self.session = self.open_session("limx", sam3_url=None, prompt_version="tron2", allow_motion=allow, max_steps=limit)
        self.plans = []
        self.report = {"arm_gap_m": .3, "off_m": .001, "dip_m": .001}
        self.deny = set()

        def solve(arm, method, tcp, duration, q, openings, table, offset):
            self.plans.append((method, arm, tcp))
            if method in self.deny:
                return None, method + " rejected"
            sdk = Rotation.from_quat(tcp[3:], scalar_first=True).as_matrix()
            at = np.array(tcp[:3]) - sdk[:, 2] * offset / 1000
            trace = MoveJTrace(np.array([at]), np.array([sdk]), None)
            rows = np.zeros((301, 14))
            # Prefer the half-turn at yaw 0.
            rows[:, 6] = np.linspace(0, .6 if sdk[0, 0] > 0 else .1, 301)
            return Preview(method, tcp, duration, rows, trace, self.report), ""

        self.session._limx.solve = solve
        return Robot(self.session.dispatch)

    def test_limx_duration_retry_preview_and_dispatch(self):
        robot = self.native_robot()
        solve = self.session._limx.solve

        def reject_fast(arm, method, tcp, duration, *args):
            if duration == 2.:
                return None, "too fast"
            return solve(arm, method, tcp, duration, *args)

        self.session._limx.solve = reject_fast
        for path, method in (("line", "MoveL"), ("swing", "MoveP")):
            for dry in (True, False):
                start = len(self.events)
                result = robot.goto("left", by=(0, 0, .03), path=path, roll=0, dry_run=dry)
                attempts = [(e["method"], e["duration_s"]) for e in self.events[start:]
                            if e["kind"] == "limx_preview"]
                self.assertEqual(attempts, [(method, 2.), (method, 3.5)])
                self.assertEqual(result.steps, 88)
        posts = [(d["method"], d["duration_s"]) for m, p, d in self.calls if p == "/limx-pose"]
        self.assertEqual(posts, [("MoveL", 3.5), ("MoveP", 3.5)])
        self.assertEqual(robot.task.step, 176)

    def test_limx_auto_retry_keeps_gentle_multiplier(self):
        robot = self.native_robot()
        solve = self.session._limx.solve
        attempts = []

        def reject_first_pass(arm, method, tcp, duration, *args):
            attempts.append((method, duration))
            if len(attempts) <= 2:
                return None, "too fast"
            return solve(arm, method, tcp, duration, *args)

        self.session._limx.solve = reject_first_pass
        robot.goto("left", by=(.25, 0, 0), path="auto", roll=0, gentle=True)
        self.assertEqual([m for m, _ in attempts], ["MoveL", "MoveP", "MoveL"])
        fast, other, slow = [t for _, t in attempts]
        self.assertGreater(fast, 2.)
        self.assertEqual(fast, other)
        self.assertAlmostEqual(slow / fast, 3.5 / 2.)
        self.assertEqual([d["duration_s"] for _, p, d in self.calls if p == "/limx-pose"], [slow])

    def test_limx_duration_retry_rechecks_budget_and_respects_override(self):
        robot = self.native_robot(limit=60)
        solve = self.session._limx.solve

        def reject_fast(arm, method, tcp, duration, *args):
            if duration < 3.5:
                return None, "too fast"
            return solve(arm, method, tcp, duration, *args)

        self.session._limx.solve = reject_fast
        with self.assertRaisesRegex(self.live.CallFailed, "only 60"):
            robot.goto("left", by=(0, 0, .03), path="line", roll=0)
        self.session._fixed_duration = 2.5
        move = robot.goto("left", by=(0, 0, .03), path="line", roll=0, dry_run=True)
        self.assertFalse(move.reached)
        self.assertEqual([e["duration_s"] for e in self.events
                          if e["kind"] == "limx_preview" and not e["suggestion"]], [2., 3.5, 2.5])
        self.assertFalse(any(m == "POST" for m, _, _ in self.calls))

    def test_limx_unavailable_is_not_a_duration_rejection(self):
        from rua_harness.real.tron2.limx_planner import OfflineError
        robot = self.native_robot()
        with patch.object(self.session._limx, "solve", side_effect=OfflineError("offline")) as solve:
            with self.assertRaisesRegex(self.live.CallFailed, "No motion sent"):
                robot.goto("left", by=(0, 0, .03), path="line", roll=0)
            solve.assert_called_once()
        self.assertFalse(any(m == "POST" for m, _, _ in self.calls))

    def test_limx_preview_only_in_check_mode(self):
        robot = self.native_robot(allow=False)
        before = robot.state().left.at
        self.report["arm_gap_m"] = .075
        result = robot.goto("left", by=(0, 0, .03), path="line", dry_run=True)
        self.assertTrue(result.reached)
        self.assertFalse(result.moved)
        self.assertEqual(result.steps, 50)
        self.assertIn("other arm", str(result))
        self.assertAlmostEqual(result.at[2], before[2] + .03)
        self.assertEqual(robot.state().step, 0)
        self.assertEqual(robot.state().left.at, before)
        self.assertFalse(self.session._wrist.aim)
        with self.assertRaises(self.live.CallFailed):
            robot.goto("left", by=(0, 0, .03))
        self.assertFalse(any(m == "POST" for m, _, _ in self.calls))

    def test_limx_auto_swing_and_line_are_distinct(self):
        robot = self.native_robot()
        self.deny.add("MoveL")
        target = [.3, .2, -.42]
        move = robot.goto("left", target, pitch=90, yaw=180, roll=0, dry_run=True)
        self.assertEqual(move.path, "swing")
        self.assertEqual([p[0] for p in self.plans], ["MoveL", "MoveP"])
        self.assertAlmostEqual(self.plans[-1][2][2], -.39)
        self.assertFalse(robot.goto("left", target, path="line", roll=0, dry_run=True).reached)
        for key, excess in (("off_m", .031), ("dip_m", .011)):
            self.report[key] = excess
            self.assertFalse(robot.goto("left", target, roll=0, dry_run=True).reached)
            self.report[key] = .001
        self.report["off_m"] = .06
        accepted = robot.goto("left", target, path="swing", roll=0)
        self.assertTrue(accepted.reached)
        self.assertEqual([p["method"] for m, _, p in self.calls if m == "POST"], ["MoveP"])

    def test_limx_symmetry_and_partial_grasp_preserve_selected_wrist(self):
        robot = self.native_robot()
        pt = [.4, .2, -.445]
        first = robot.goto("left", pt, pitch=90, yaw=0, dry_run=True)
        self.assertEqual(len(self.plans), 2)
        self.assertIn("half a turn", str(first))
        self.assertFalse(self.session._wrist.alias)
        actual = robot.goto("left", pt, pitch=90, yaw=0)
        self.assertEqual(actual.path, "line")
        self.assertAlmostEqual(abs(actual.angles[1]), 180)
        robot.gripper("left", .5)
        self.plans.clear()
        for i in range(4):
            step = robot.goto("left", by=(0, 0, (-1)**i * .02), yaw=0 if i % 2 else None)
            self.assertAlmostEqual(abs(step.angles[1]), 180)
        self.assertEqual(len(self.plans), 4)
        self.assertAlmostEqual(robot.goto("left", pt, yaw=0, roll=0).angles[1], 0)
        self.assertNotIn("left", self.session._wrist.alias)

    def test_limx_rejection_and_failure_never_fallback_after_send(self):
        robot = self.native_robot()
        self.rejection = "controller rejected"
        with self.assertRaisesRegex(self.live.CallFailed, "controller rejected"):
            robot.goto("left", by=(0, 0, .01))
        self.assertEqual(self.session.step, 0)
        self.assertEqual([p[0] for p in self.plans], ["MoveL", "MoveL"])
        self.assertFalse(self.session._wrist.aim)
        self.deny.add("MoveP")
        failed = robot.goto("right", by=(0, 0, .015), path="swing", dry_run=True)
        self.assertFalse(failed.reached)
        self.assertIn("path='line'", failed.alternatives[0])
        with self.assertRaises(self.live.CallFailed):
            robot.goto("right", by=(0, 0, .015), path="swing")
        self.assertEqual(len([m for m, _, _ in self.calls if m == "POST"]), 1)

    def test_limx_wait_and_action_budget(self):
        robot = self.native_robot(limit=60)
        before = self.captures
        with patch("rua_harness.real.tron2.native_actions.time.sleep"):
            for n in (0, 201, 1.5, True):
                with self.assertRaises(self.live.CallFailed):
                    robot.wait(n)
            result = robot.wait(3)
        self.assertEqual((result.step_s, result.steps, result.steps_left), (.04, 3, 57))
        robot.image("head")
        self.assertGreater(self.captures, before)
        grip = robot.gripper("left", .5, force=12, speed=5)
        self.assertEqual(grip.steps, 12)
        self.assertEqual(grip.steps_left, robot.state().steps_left)
        self.assertEqual(robot.task.steps_left, 45)
        self.assertIsNone(grip.holding)
        self.assertIn("unverified", str(grip))
        self.assertAlmostEqual(grip.width_m, .0425)
        with self.assertRaisesRegex(self.live.CallFailed, "only 45"):
            robot.goto("left", by=(0., 0., .02))
        self.assertEqual([p for m, p, data in self.calls if m == "POST"], ["/gripper"])
        with patch("rua_harness.real.tron2.native_actions.time.sleep"):
            self.assertEqual(robot.wait(45).steps_left, 0)
        self.assertTrue(self.session.over)
        self.assertEqual(self.session.report(None)["step"], 60)

    def test_limx_combined_grip_and_gentle(self):
        robot = self.native_robot()
        short = robot.goto("left", by=(0, 0, .01), gentle=True, dry_run=True)
        fast = robot.goto("left", by=(.25, 0, 0), dry_run=True)
        slow = robot.goto("left", by=(.25, 0, 0), dry_run=True, gentle=True, grip=.5)
        self.assertEqual(short.steps, fast.steps)
        self.assertGreater(slow.steps, fast.steps)
        self.assertEqual(robot.state().step, 0)
        self.assertEqual(self.opening, 94)
        move = robot.goto("left", by=(.25, 0, 0), gentle=True, grip=.5)
        self.assertEqual(move.steps, slow.steps)
        self.assertEqual(robot.task.step, slow.steps)
        self.assertIsNone(robot.state().left.holding)
        self.assertEqual(robot.state().left.goal, .5)
        self.assertEqual([p for m,p,_ in self.calls if m == "POST"], ["/limx-pose"])
        self.assertEqual(self.session.report(None)["sdk_commands"], 2)

    def test_limx_contact_deviation_and_controller_error(self):
        robot = self.native_robot()
        self.lag = .012
        small = robot.goto("left", by=(0, 0, -.04))
        self.assertEqual(small.lag_mm, 12)
        self.assertTrue(small.blocked)
        self.lag = .03
        with self.assertRaisesRegex(self.live.CallFailed, "BLOCKED"):
            robot.goto("left", by=(0, 0, -.04))
        result = robot.goto("left", by=(0, 0, -.04), contact=True)
        self.assertTrue(result.blocked)
        self.assertFalse(result.ok)
        self.assertEqual(result.lag_mm, 30)
        self.rejection = "controller error"
        with self.assertRaisesRegex(self.live.CallFailed, "controller error"):
            robot.goto("left", by=(0, 0, -.04), contact=True)
        self.assertEqual(self.session.step, 150)

    def test_limx_home_preserves_gripper_and_other_arm(self):
        from rua_harness.real.tron2.native_actions import SPREAD, PREPARE
        robot = self.native_robot()
        self.session._wrist.alias = {"left": (0,180), "right": (0,180)}
        robot.gripper("left", .47)
        result = robot.home("left")
        self.assertTrue(result.ok)
        self.assertEqual(self.opening, 47)
        self.assertEqual(result.steps, 100)
        self.assertEqual(self.session._wrist.alias, {"right": (0,180)})
        goals = [p["joints_rad"] for m,u,p in self.calls if u == "/move-j"]
        self.assertEqual(goals, [list(SPREAD[:7]), list(PREPARE[:7])])
        self.assertEqual(self.joints[7:], [0.]*9)
        self.assertEqual(robot.home("left").steps, 0)

    def test_limx_home_lifts_low_arm_first(self):
        from rua_harness.real.tron2.native_actions import PREPARE
        robot = self.native_robot()
        self.joints[:14] = list(PREPARE)
        self.joints[1] += .2
        self.sdk_poses["left"]["xyz_m"][2] -= .08
        result = robot.home()
        posts = [(p,data) for m,p,data in self.calls if m == "POST"]
        self.assertEqual([p for p,data in posts], ["/limx-pose", "/move-j"])
        self.assertEqual(posts[0][1]["method"], "MoveL")
        self.assertEqual(posts[1][1]["side"], "both")
        self.assertEqual(result.steps, 100)
        self.assertTrue(result.ok)

    def test_limx_actions_in_stock_kernel(self):
        import sys
        if sys.platform != "linux":
            self.skipTest("official cell worker requires Linux")
        from rua_harness.kernel.host import Kernel

        self.native_robot(limit=1000)
        with TemporaryDirectory() as root:
            kernel = Kernel(Path(root) / "workspace", self.session.dispatch, proxy=self.session.proxy)
            try:
                result = kernel.run("print(robot.home(), robot.wait(1), robot.gripper('left','close'))\n"
                                    "print(robot.state().steps_left,robot.task.steps_left)")
                self.lag = .03
                blocked = kernel.run("robot.goto('left',by=(0,0,-.04))\nrobot.gripper('left','open')")
                pressed = kernel.run("print(robot.goto('left',by=(0,0,-.04),contact=True).blocked)")
            finally:
                kernel.close()
        self.assertIsNone(result.error)
        self.assertIn("887 887", result.output)
        self.assertNotIn("did not close", result.output)
        self.assertIn("Blocked", blocked.error)
        self.assertEqual(self.opening, 0)
        self.assertIn("True", pressed.output)

    def test_limx_gripper_gap_and_uncommanded_shift(self):
        robot = self.native_robot()
        for value, mm in ((.5, 42.5), (.6, 51.1), (.8, 68.), (.94, 79.3)):
            result = robot.gripper("left", value)
            self.assertAlmostEqual(result.width_m * 1000, mm)
            self.assertEqual(robot.state().left.width_m, result.width_m)
        robot.gripper("left", .5)
        self.opening = 56
        move = robot.goto("left", by=(0., 0., .02))
        self.assertIn("Grip width changed", str(move))
        self.assertFalse(move.dropped)
        self.assertIsNone(robot.state().left.holding)
        self.assertNotIn("Grip width changed", str(robot.goto("left", by=(0., 0., .02))))
        robot.gripper("left", .45)
        self.assertNotIn("Grip width changed", str(robot.goto("left", by=(0., 0., .02))))

    def test_limx_pair_partial_failure_is_not_clean_rejection(self):
        robot = self.native_robot()
        def fail_claw(req):
            if req.url.path == "/limx-pose":
                return httpx.Response(200, json={"result":"success","grip_reply":{"result":"rejected"}})
        self.bridge_fault = fail_claw
        with self.assertRaisesRegex(self.live.CallFailed, "Arm accepted") as caught:
            robot.goto("left", by=(0, 0, .02), grip=.4)
        self.assertEqual(caught.exception.kind, "RobotError")
        self.assertEqual(self.session.step, 50)
        self.assertNotIn("left", self.session._grip_goals)
        self.assertEqual([m for m,p,d in self.calls if m == "POST"], ["POST"])

    def test_limx_read_only_refuses_home_and_grip_but_allows_goto_preview(self):
        robot = self.native_robot(allow=False)
        for call in (robot.home, lambda: robot.gripper("left", .5),
                     lambda: robot.goto("right", by=(0, 0, .02), grip="open")):
            with self.assertRaises(self.live.CallFailed):
                call()
        move = robot.goto("left", by=(0., 0., .05), grip="close", dry_run=True, gentle=True)
        self.assertTrue(move.reached)
        self.assertEqual(robot.state().step, 0)
        self.assertFalse(any(m == "POST" for m, _, _ in self.calls))

    def test_limx_home_requires_budget_for_both_stages(self):
        robot = self.native_robot(limit=99)
        with self.assertRaisesRegex(self.live.CallFailed, "100 action steps"):
            robot.home()
        self.assertFalse(any(m == "POST" for m, _, _ in self.calls))

    def test_chapter_support_only_uses_current_unmoved_objects(self):
        from rua_harness.real.tron2.sight import _support
        from rua_harness.robot.results import Thing

        def box(i, x, z):
            return Thing(i, "object", True, (x, 0., z + .02), z + .04, (.06, .06, .04),
                         on="z ?", on_z=z, step=2)
        base = box(1, .43, -.472)
        rec = SimpleNamespace(thing=base, moved=None)
        scene = SimpleNamespace(records={1: rec}, carried={})
        _support(base, scene, _TABLE)
        self.assertEqual((base.on, base.on_z), ("table", -.475))
        top = box(2, .43, base.top)
        _support(top, scene, _TABLE)
        self.assertEqual((top.on, top.on_z), ("Thing#1", base.top))
        for x, step, carried, moved in [(.53, 2, {}, None), (.43, 1, {}, None),
                                         (.43, 2, {1: np.eye(4)}, None), (.43, 2, {}, np.eye(4))]:
            other = box(3, x, base.top)
            other.step, scene.carried, rec.moved = step, carried, moved
            _support(other, scene, _TABLE)
            self.assertEqual(other.on, "z ?")

    def test_chapter_carry_discrepancy_does_not_overrule_remeasurement(self):
        from rua_harness.real.tron2 import sight
        from rua_harness.robot.results import Thing

        robot = self.chapter_robot()
        thing = robot.measure("object")
        scene = self.session.observer.scene
        scene.carried[thing.id] = scene.hands["left"]().copy()
        scene.by_hand[thing.id] = "left"
        scene.carried[thing.id][2, 3] -= .06
        self.session.pictures_shown()
        fresh = robot.measure(thing)
        self.assertEqual(fresh.center, thing.center)
        self.assertIn("60 mm from the no-slip estimate", str(fresh))
        self.assertIn(thing.id, scene.carried)
        self.assertNotIn("dropped", str(fresh))
        moved = Thing(1, "object", True, (.4, 0., -.3), -.27, (.06, .06, .06), on="z -0.33", on_z=-.33)
        arm = SimpleNamespace(grasp_xyz=np.array(moved.center))
        prior = ("left", np.array(moved.center), (.4, 0., -.36))
        sight._carry_note(moved, prior, {"left": arm})
        self.assertIn("possibly held by left", str(moved))
        self.assertIn("Verify", str(moved))

    def test_chapter_arms_in_front_of_object_only_and_never_edit_depth(self):
        from rua_harness.real.tron2 import sight
        from rua_harness.vision.cameras import Camera
        import mujoco

        model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body name="base">
        <body name="proximal_pitch_L_Link"><geom type="sphere" pos="0 0 .4" size=".06"/></body>
        <body name="proximal_pitch_R_Link"><geom type="sphere" pos="1 0 .4" size=".06"/></body>
        </body></worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        checker = SimpleNamespace(_model=model, _base_id=model.body('base').id,
                                  _arm_geoms=np.ones(2, bool), _wrists={})
        camera = Camera.from_cv("head", [[100, 0, 50], [0, 100, 50], [0, 0, 1]], np.eye(4), 100, 100)
        depth = np.full((100, 100), .35)
        solid = sight.dojo.solid_points((0, 0, 1), (.1, .1, .1), 0, False, .95, 1.05)
        self.assertEqual(sight._visibility(checker, data, camera, solid, depth)[1], {"left": 1.})
        self.assertTrue((depth == .35).all())
        self.assertFalse(sight._visibility(checker, data, camera, solid - [0, 0, .79])[1])
        self.assertFalse(sight._visibility(checker, data, camera, solid, depth + 1)[1])

    def test_chapter_view_advice_never_drives_an_arm_or_charges_steps(self):
        from rua_harness.real.tron2 import sight

        self.depth_m.update(left_wrist=1., right_wrist=1.)
        robot = self.chapter_robot("limx")
        for spec in self.calibration.cameras.values():
            spec.ros_to_urdf = ()
            spec.mount_cv = np.diag([1., -1., -1., 1.])
            spec.mount_cv[2, 3] = -.09
        state = self.session.step
        with (patch.object(sight, "_robot"),
              patch.object(sight, "_visibility", return_value=(.95, {})) as visible,
              patch.object(self.session._view_ik, "solve", return_value=[0.] * 14) as solve,
              patch.object(self.session._limx.checker, "check"),
              patch.object(self.session._limx, "solve") as planner):
            one = robot.measure("object", cams=["head"])
            self.assertIn("robot.goto('left'", one.warning)
            self.assertIn("dry_run=True", one.warning)
            self.assertEqual(solve.call_count, 1)
            self.assertEqual(solve.call_args.args[0], "left")
            visible.return_value = (.2, {"left": .8})
            hidden = robot.measure(one, cams=["head"])
            self.assertNotIn("robot.goto", str(hidden))
            self.assertIn("hidden by the left arm", str(hidden))
            visible.return_value = (.95, {})
            solve.reset_mock()
            self.session._grip_goals["left"] = .5
            self.assertNotIn("robot.goto", str(robot.measure(one, cams=["head"])))
            solve.assert_not_called()
            planner.assert_not_called()
        self.assertEqual(self.session.step, state)
        self.assertFalse(any(method == "POST" for method, _, _ in self.calls))

    def test_chapter_missing_wrist_depth_and_preview_failure_preserve_measurement(self):
        from rua_harness.real.tron2 import sight

        robot = self.chapter_robot("limx")
        for spec in self.calibration.cameras.values():
            spec.ros_to_urdf = ()
        with (patch.object(sight, "_robot"),
              patch.object(sight, "_visibility", return_value=(1., {})),
              patch.object(sight, "_hover") as hover):
            thing = robot.measure("object")
            hover.assert_not_called()
            self.assertEqual(thing.views, ["head"])
            self.depth_m.update(left_wrist=1.)
            self.session.pictures_shown()
            hover.side_effect = RuntimeError("test unavailable")
            other = robot.measure(thing, cams=["head"])
            hover.assert_called_once()
            self.assertEqual(other.center, thing.center)
            self.assertEqual(other.id, thing.id)
            self.assertTrue(any(e.get("unavailable") == "test unavailable" for e in self.events))
