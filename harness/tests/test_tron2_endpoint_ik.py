"""Exercise Mink/DAQP against a mesh-free fixture with the SDK joint layout."""

from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mink
import numpy as np
from scipy.spatial.transform import Rotation

from rua_harness.real.tron2.ik import IKUnreachable, Tron2EndpointIK, WRIST_BUDGET_RAD, _OEM_BOUNDS_RAD, project_arm


# Position (m), RPY (rad), and hinge axis in each joint's own frame.
_CHAIN = (
    ("proximal_pitch", (0, 0, 0), (0.01, 0, 0), (0, 1, 0)),
    ("proximal_roll", (0, 0, -0.025), (0, 0, 0), (1, 0, 0)),
    ("proximal_yaw", (0, 0, -0.03), (0, 0.02, 0), (0, 0, 1)),
    ("elbow", (0, 0, -0.28), (0, 0, 0), (0, 1, 0)),
    ("wrist_yaw", (0, 0, -0.235), (0, 0, 0), (0, 0, 1)),
    ("wrist_pitch", (0, 0, -0.015), (0, 0, 0), (0, 1, 0)),
    ("wrist_roll", (0, 0, -0.02), (0, 0, 0), (1, 0, 0)),
)
_SDK_NAMES = tuple(f"{joint}_{side}_Joint" for side in "LR" for joint, *_ in _CHAIN) + (
    "head_pitch_Joint", "head_yaw_Joint",
)
_TCP_OFFSET = np.array([-0.0338, 0, -0.2125])
_SLICE = {"left": slice(0, 7), "right": slice(7, 14)}


def _vec(values):
    return " ".join(map(str, values))


def _mount(side):
    sign = 1 if side == "left" else -1
    return (0.035, sign * 0.22, 0.13), (0.02, -0.03, sign * 0.15)


def _write_robot(path):
    robot = ET.Element("robot", name="fixture_tron2")
    ET.SubElement(robot, "link", name="world")

    def link(name, joint, parent, xyz, rpy, axis=None):
        ET.SubElement(robot, "link", name=name)
        element = ET.SubElement(robot, "joint", name=joint, type="fixed" if axis is None else "revolute")
        ET.SubElement(element, "parent", link=parent)
        ET.SubElement(element, "child", link=name)
        ET.SubElement(element, "origin", xyz=_vec(xyz), rpy=_vec(rpy))
        if axis is not None:
            ET.SubElement(element, "axis", xyz=_vec(axis))
            # Deliberately different from SDK limits. MuJoCo must use the OEM bounds.
            ET.SubElement(element, "limit", lower="-4", upper="4", effort="1", velocity="1")

    # SDK poses are base-relative, even when the calibrated URDF locates the base in a lab.
    link("base_Link", "world_to_base", "world", (0.9, 1.2, 0.7), (0.1, 0.2, 0.3))
    link("head_yaw_Link", "head_yaw_Joint", "base_Link", (0, 0, 0.35), (0, 0, 0), (0, 0, 1))
    link("head_pitch_Link", "head_pitch_Joint", "head_yaw_Link", (0, 0, 0.02), (0, 0, 0), (0, 1, 0))
    # Populate branches in an order that does not match the SDK's wire order.
    for side in ("right", "left"):
        suffix = side[0].upper()
        position, rpy = _mount(side)
        parent = f"arm_mount_{suffix}_Link"
        link(parent, f"arm_mount_{suffix}_Joint", "base_Link", position, rpy)
        for joint, xyz, rpy, axis in _CHAIN:
            child = f"{joint}_{suffix}_Link"
            link(child, f"{joint}_{suffix}_Joint", parent, xyz, rpy, axis)
            parent = child
    ET.ElementTree(robot).write(path)


def _reference_tcp(side, joints):
    xyz, rpy = _mount(side)
    position = np.array(xyz)
    rotation = Rotation.from_euler("xyz", rpy)
    for (_, xyz, rpy, axis), angle in zip(_CHAIN, joints, strict=True):
        position += rotation.apply(xyz)
        rotation = rotation * Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(angle * np.array(axis))
    return position + rotation.apply(_TCP_OFFSET), rotation


class Tron2EndpointIKTest(TestCase):
    @classmethod
    def setUpClass(cls):
        output = TemporaryDirectory()
        cls.addClassCleanup(output.cleanup)
        urdf = Path(output.name) / "fixture_tron2.urdf"
        _write_robot(urdf)
        cls.calibration = SimpleNamespace(base_link="base_Link", provenance={"urdf": {"path": str(urdf)}})

    def setUp(self):
        self.ik = Tron2EndpointIK(self.calibration)
        self.seed = np.array([
            -0.45, 0.37, 0.21, -1.04, 0.37, -0.22, 0.13,
            -0.71, -0.34, -0.22, -1.12, -0.26, 0.26, -0.21,
            0.9, 0.1,
        ])

    def test_fk_matches_independent_transform_and_exact_sdk_model(self):
        model = self.ik._model
        self.assertEqual((model.nq, model.nv), (16, 16))
        for side, suffix in (("left", "L"), ("right", "R")):
            with self.subTest(side=side):
                site = model.site(f"sdk_tcp_{side}")
                self.assertEqual(model.body(int(site.bodyid[0])).name, f"wrist_roll_{suffix}_Link")
                np.testing.assert_allclose(site.pos, _TCP_OFFSET, rtol=0, atol=1e-12)
                for name, bounds in zip(_SDK_NAMES[_SLICE[side]], zip(*_OEM_BOUNDS_RAD[side], strict=True), strict=True):
                    joint = model.joint(name)
                    self.assertEqual(int(joint.limited[0]), 1)
                    np.testing.assert_allclose(joint.range, bounds, rtol=0, atol=1e-12)

                xyz, quat = self.ik.pose(side, self.seed)
                expected_xyz, expected_orientation = _reference_tcp(side, self.seed[_SLICE[side]])
                np.testing.assert_allclose(xyz, expected_xyz, rtol=0, atol=1e-11)
                actual_orientation = Rotation.from_quat(quat[[1, 2, 3, 0]])
                self.assertLess((expected_orientation.inv() * actual_orientation).magnitude(), 1e-10)

    def test_local_ik_uses_frame_posture_limit_and_exact_freezing_on_both_arms(self):
        solver = mink.solve_ik
        solve_signature = signature(solver)
        for side, other in (("left", "right"), ("right", "left")):
            with self.subTest(side=side):
                active = _SLICE[side]
                held = _SLICE[other]
                seed = self.seed.copy()
                seed[held.stop - 1] = 1.58  # Frozen feedback outside the 2.8.7 command envelope.
                reference = seed.copy()
                reference[active] += [-0.03, 0.02, 0.03, -0.04, 0.03, 0.01, -0.015]
                xyz, quat = self.ik.pose(side, reference)
                frozen_joint_names = _SDK_NAMES[held] + _SDK_NAMES[14:]
                frozen_dofs = sorted(
                    int(self.ik._model.joint(name).dofadr[0]) for name in frozen_joint_names
                )

                def inspect_qp(*args, **kwargs):
                    arguments = solve_signature.bind(*args, **kwargs).arguments
                    self.assertEqual(arguments["solver"], "daqp")
                    self.assertTrue(any(isinstance(task, mink.FrameTask) for task in arguments["tasks"]))
                    self.assertTrue(any(isinstance(task, mink.PostureTask) for task in arguments["tasks"]))
                    self.assertTrue(any(isinstance(limit, mink.ConfigurationLimit) for limit in arguments["limits"]))
                    constraints = arguments["constraints"]
                    freeze = next(task for task in constraints if isinstance(task, mink.DofFreezingTask))
                    np.testing.assert_array_equal(freeze.dof_indices, frozen_dofs)
                    return solver(*args, **kwargs)

                with patch.object(mink, "solve_ik", side_effect=inspect_qp) as qp:
                    command = np.asarray(self.ik.solve(side, xyz, quat, seed))

                self.assertGreater(qp.call_count, 0)
                np.testing.assert_array_equal(command[held], seed[held])
                lower, upper = _OEM_BOUNDS_RAD[side]
                self.assertTrue(np.all(command[active] >= lower))
                self.assertTrue(np.all(command[active] <= upper))
                self.assertPoseClose(side, command, seed[14:], xyz, quat)

    def test_clips_out_of_range_active_seed_and_preserves_other_readback(self):
        seed = self.seed.copy()
        seed[5:7] = [0., 1.58]
        seed[13] = -1.58
        expected = seed.copy()
        expected[6] = WRIST_BUDGET_RAD
        xyz, quat = self.ik.pose("left", expected)
        command = np.asarray(self.ik.solve("left", xyz, quat, seed))

        self.assertLessEqual(command[6], expected[6])
        np.testing.assert_array_equal(command[7:], seed[7:14])
        self.assertPoseClose("left", command, seed[14:], xyz, quat)

    def test_controller_287_wrist_and_shoulder_limits(self):
        self.assertAlmostEqual(WRIST_BUDGET_RAD, np.pi / 2 - .03)
        for side, sign in (("left", 1), ("right", -1)):
            lo, hi = np.array(_OEM_BOUNDS_RAD[side])
            self.assertEqual(lo[1] if side == "left" else -hi[1], -.15)
            np.testing.assert_allclose(hi[5:], np.deg2rad([45, 90]))
            np.testing.assert_array_equal(lo[5:], -hi[5:])
            batch = np.zeros((4, 7))
            batch[:, 5:] = [[.7, 1.1], [.7, -1.1], [-.7, 1.1], [-.7, -1.1]]
            projected = project_arm(batch, lo, hi)
            np.testing.assert_allclose(abs(projected[:, 5:]).sum(1), WRIST_BUDGET_RAD)
            np.testing.assert_array_equal(np.sign(projected), np.sign(batch))

            arm = _SLICE[side]
            seed = self.seed.copy()
            seed[arm][5:] = [.12, sign * 1.05]
            target = seed.copy()
            target[arm][6] = sign * 1.15
            xyz, quat = self.ik.pose(side, target)
            command = np.array(self.ik.solve(side, xyz, quat, seed))
            self.assertGreater(abs(command[arm][6]), np.deg2rad(43))
            self.assertLessEqual(abs(command[arm][5:]).sum(), WRIST_BUDGET_RAD + 1e-12)
            self.assertPoseClose(side, command, seed[14:], xyz, quat)

    def test_qp_no_solution_restarts_from_a_deterministic_alternate_seed(self):
        desired = self.seed.copy()
        desired[:7] += [-0.06, 0.08, 0.04, -0.18, 0.08, -0.09, 0.03]
        xyz, quat = self.ik.pose("left", desired)
        real_solve = mink.solve_ik

        def solve_after_primary_failure():
            samples = []

            def fail_once(*args, **kwargs):
                configuration = kwargs.get("configuration", args[0] if args else None)
                samples.append(configuration.q.copy())
                if len(samples) == 1:
                    raise mink.NoSolutionFound("daqp")
                return real_solve(*args, **kwargs)

            with patch.object(mink, "solve_ik", side_effect=fail_once):
                result = self.ik.solve("left", xyz, quat, self.seed)
            return np.asarray(result), samples

        first, samples = solve_after_primary_failure()
        second, repeat_samples = solve_after_primary_failure()

        self.assertGreater(len(samples), 1)
        self.assertGreater(np.linalg.norm(samples[0] - samples[1]), 0.001)
        np.testing.assert_allclose(samples, repeat_samples, rtol=0, atol=1e-12)
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)
        self.assertPoseClose("left", first, self.seed[14:], xyz, quat)

    def test_unreachable_target_has_finite_endpoint_residual(self):
        with self.assertRaises(IKUnreachable) as context:
            self.ik.solve("right", (3.0, -2.0, 4.0), (1, 0, 0, 0), self.seed)

        error = context.exception
        self.assertGreater(error.position_error_m, 4.0)
        self.assertTrue(np.isfinite(error.position_error_m))
        self.assertTrue(0 <= error.rotation_error_deg <= 180)
        self.assertIn("right endpoint IK residual", str(error))

    def assertPoseClose(self, side, q14, head, xyz, quat):
        actual_xyz, actual_quat = self.ik.pose(side, np.r_[q14, head])
        actual_orientation = Rotation.from_quat(actual_quat[[1, 2, 3, 0]])
        target_orientation = Rotation.from_quat(quat[[1, 2, 3, 0]])
        self.assertLessEqual(np.linalg.norm(actual_xyz - xyz), 0.0005)
        self.assertLessEqual((target_orientation.inv() * actual_orientation).magnitude(), np.deg2rad(0.2))
