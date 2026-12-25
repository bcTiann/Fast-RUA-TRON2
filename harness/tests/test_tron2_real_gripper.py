"""Exercise the native Fast-RUA Grip result with mocked TRON2 bridge feedback."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import httpx



class Tron2RealGripperTest(TestCase):
    @classmethod
    def setUpClass(cls):
        from rua_harness.real.tron2 import real_session

        cls.session_class = real_session.Tron2RealSession
        cls.result_class = real_session.robot_results.Grip

    def setUp(self):
        self.openings = {"left": 0, "right": 94}
        self.events = []
        self.states = []
        self.session = self.session_class(
            {"allow_motion": True},
            "http://mock-tron2.invalid",
            "test-token",
            None,
            transport=httpx.MockTransport(self.bridge),
        )
        self.session.rec = SimpleNamespace(event=self.events.append, state=self.states.append)
        self.session.host = SimpleNamespace(public=())
        self.addCleanup(self.session.close)

    def bridge(self, request):
        if request.method == "POST" and request.url.path == "/gripper":
            self.claw_request = json.loads(request.content)
            return httpx.Response(200, json={"result": "success"})
        self.assertEqual((request.method, request.url.path), ("GET", "/state"))
        pose = {"xyz_m": [0.45, 0.0, 0.1], "wxyz": [1, 0, 0, 0]}
        return httpx.Response(200, json={
            "joint_q_rad": [0] * 16,
            "joint_names": [f"joint_{index}" for index in range(16)],
            "left": pose,
            "right": pose,
            "grippers": {
                "result": "success",
                "left_opening": self.openings["left"],
                "right_opening": self.openings["right"],
            },
        })

    def test_native_grip_and_consistent_state(self):
        cases = (
            ("close", 0, 0, None, "Grasp unverified"),
            ("close", 1, 0, None, "Grasp unverified"),
            ("close", 50, 0, None, "Grasp unverified"),
            ("close", 94, 0, None, "the fingers did not close"),
            ("open", 94, 100, False, "open 0.94 (gap ~7.9 cm)"),
            (0.05, 8, 5, None, "Grasp unverified"),
            (0.05, 9, 5, None, "Grasp unverified"),
        )
        for command, measured, target, holding, description in cases:
            with self.subTest(command=command, measured=measured):
                self.openings["left"] = measured
                grip = self.session.dispatch("gripper", ("left", command), {})
                if description == "Grasp unverified":
                    self.assertNotRegex(str(grip), "empty|did not close|closed on something")
                    self.assertIn("left_wrist", grip.notes[0])
                else:
                    self.assertIs(type(grip), self.result_class)
                self.assertIs(grip.holding, holding)
                self.assertAlmostEqual(grip.opening, measured / 100)
                self.assertAlmostEqual(grip.goal, target / 100)
                self.assertAlmostEqual(grip.width_m, 0.084 * measured / 100)
                self.assertIn(description, str(grip))

                state = self.session.dispatch("state", (), {})
                self.assertIs(state["left"]["holding"], holding)
                self.assertIsNone(state["right"]["holding"])
                self.assertEqual(state["left"]["width_m"], grip.width_m)
                self.assertEqual(state["left"]["requested_opening"], grip.goal)

                # The dashboard reads native SDK percentages from these same records.
                self.assertEqual(self.events[-1]["request"], {"side": "left", "opening": target,
                                                               "speed": 50, "force": 50})
                self.assertEqual(self.claw_request, self.events[-1]["request"])
                self.assertEqual(self.states[-1]["grippers"]["left_opening"], measured)
                self.assertNotIn("holding", self.states[-1]["left"])

    def test_gripper_settings_through_proxy(self):
        from rua_harness.kernel.host import CallFailed
        from rua_harness.real.tron2.tron2_proxy import Robot

        robot = Robot(self.session.dispatch)
        robot.gripper("right", .7, speed=40, force=70)
        self.assertEqual(self.claw_request, dict(side="right", opening=70, speed=40, force=70))
        robot.gripper("left", "close", force=0)
        self.assertEqual(self.claw_request, dict(side="left", opening=0, speed=50, force=0))
        robot.gripper("right", "open", speed=100)
        self.assertEqual(self.claw_request, dict(side="right", opening=100, speed=100, force=50))
        for invalid in (True, 101, -1, .4):
            with self.assertRaises(CallFailed):
                robot.gripper("left", .5, force=invalid)
        self.assertEqual(self.session.step, 3)

    def test_bridge_passes_selected_arm_to_sdk(self):
        from unittest.mock import Mock, patch
        from rua_harness.real.tron2.bridge import _Bridge

        client = Mock()
        client.request.return_value = {"data": {"result": "success"}}
        bridge = _Bridge(None, client, None, [], False)
        self.session.dispatch("gripper", ("right", "close"), dict(speed=35, force=68))
        with patch.object(bridge, "_claw_reading"), patch.object(bridge, "_wait_for_claw"):
            bridge.gripper(self.claw_request)
        client.request.assert_called_once_with("request_set_limx_2fclaw_cmd", {
            "right_opening": 0, "right_speed": 35, "right_force": 68,
        })

    def test_encoder_changes_do_not_decide_holding(self):
        before = self.session.dispatch("state", (), {})
        self.assertIsNone(before["left"]["holding"])
        self.assertIsNone(before["right"]["holding"])

        self.openings["right"] = 50
        grip = self.session.dispatch("gripper", ("right", "close"), {})
        self.assertIsNone(grip.holding)

        self.openings["right"] = 1
        after = self.session.dispatch("state", (), {})
        self.assertIsNone(after["left"]["holding"])
        self.assertIsNone(after["right"]["holding"])
        self.assertEqual(after["right"]["opening"], .01)

    @skipUnless(sys.platform == "linux", "official cell worker requires Linux")
    def test_printed_feedback_in_official_isolated_worker(self):
        from rua_harness.kernel.host import Kernel

        self.openings["right"] = 1

        with TemporaryDirectory() as directory:
            kernel = Kernel(Path(directory) / "workspace", self.session.dispatch, proxy=self.session.proxy)
            try:
                result = kernel.run("g = robot.gripper('right', 'close', speed=40, force=70)\nprint(g, g.opening, g.holding)")
            finally:
                kernel.close()
        self.assertIsNone(result.error)
        self.assertEqual(self.claw_request, dict(side="right", opening=0, speed=40, force=70))
        self.assertIn("Grasp unverified", result.output)
        self.assertIn("0.01 None", result.output)
        self.assertNotRegex(result.output, "empty|did not close")
        self.assertEqual([e["operation"] for e in self.events if e["kind"] == "sdk_motion"], ["/gripper"])
