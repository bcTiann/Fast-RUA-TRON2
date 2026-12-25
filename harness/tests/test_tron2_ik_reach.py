"""Offline IK diagnosis and regression checks with the OEM TRON2 geometry."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from rua_harness.real.tron2 import alternatives
from rua_harness.real.tron2.ik import (
    IKUnreachable, Tron2EndpointIK, _WRIST_TO_SDK_TCP_M, project_arm,
)
from rua_harness.real.tron2.self_collision import MoveJPath
from rua_harness.real.tron2.tabletop import Tabletop


class Tron2ReachTest(TestCase):
    @classmethod
    def setUpClass(cls):
        from rua_harness.real.tron2.real_session import _SDK_FROM_RUA_TOOL

        cls.sdk_from_tool = _SDK_FROM_RUA_TOOL
        urdf = Path(__file__).resolve().parents[1] / "src/rua_harness/assets/tron2/DACH_TRON2A/urdf/robot_grasper.urdf"
        cls.cal = SimpleNamespace(base_link="base_Link", provenance={"urdf": {"path": str(urdf)}})
        cls.ik = Tron2EndpointIK(cls.cal)

    def test_envelope_keeps_fk_poses_and_tolerated_pose_errors(self):
        rng = np.random.default_rng(71)
        for side, start in (("left", 0), ("right", 7)):
            env = self.ik._envelopes[side]
            self.assertIsNotNone(env)
            lo, hi = self.ik._bounds[side]
            seeds = project_arm(np.vstack([lo, hi, rng.uniform(lo, hi, (128, 7))]), lo, hi)
            q = np.zeros(16)
            for joints in seeds:
                q[start:start + 7] = joints
                xyz, quat = self.ik.pose(side, q)
                rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()
                self.assertFalse(self.ik.excluded_poses(side, xyz, rotation))
                perturbed = rotation @ Rotation.from_euler("x", 1., degrees=True).as_matrix()
                self.assertFalse(self.ik.excluded_poses(side, xyz + [.002, 0., 0.], perturbed))
                for offset in (.030, .042):
                    grasp = xyz - offset * rotation[:, 2]
                    local = _WRIST_TO_SDK_TCP_M - [0., 0., offset]
                    self.assertLessEqual(env.position_gap(grasp, local), 0.)

    def test_position_only_fit_exclusion_and_inconclusive_are_distinct(self):
        point = (.535, .255, -.36)
        excluded = self.ik.position_probe("right", point, 30)
        self.assertEqual(excluded["status"], "outside")
        self.assertGreater(excluded["lower_bound_m"], .012)
        self.assertLessEqual(excluded["lower_bound_m"], excluded["best_error_m"])
        self.assertEqual(self.ik.position_probe("right", point, 42)["status"], "reachable")
        with patch("scipy.optimize.minimize", return_value=SimpleNamespace(x=np.zeros(7))):
            unknown = self.ik.position_probe("right", (.586, -.1, -.16), 30)
        self.assertEqual(unknown["status"], "unresolved")

    def test_164720_turn_25_global_fallback_recovers_original_pose_and_path(self):
        q = (.0252, .2531, -.0194, -1.5484, .2662, .0186, -.0599,
             -.5447, -.1725, .5984, -1.7069, -.6740, .6860, -.7616, 1.0372, .0711)
        xyz = (.55702222521, -.1, -.15223542865)  # OEM TCP for requested (.586, -.1, -.16)
        quat = (.79335334029, 0., -.60876142901, 0.)
        table = Tabletop((.5842413, .0872171, -.4774226), (.01776415, -.00956232, .99979648), .4056987)
        with patch.object(self.ik, "_global_starts", return_value=[]), self.assertRaises(IKUnreachable):
            self.ik.solve("right", xyz, quat, q)
        command = self.ik.solve("right", xyz, quat, q)
        self.assertEqual(command[:7], list(q[:7]))
        self.ik.check_move_j(q, command, (.94, .19), MoveJPath("right", "auto", 30, table))
        arrived = (*command, *q[14:])
        measured, wxyz = self.ik.pose("right", arrived)
        self.assertLess(np.linalg.norm(measured - xyz), .002)
        self.assertLess(2 * np.arccos(min(1., abs(wxyz @ quat))), np.deg2rad(1.))
        with patch.object(self.ik, "_global_starts", side_effect=AssertionError("unexpected restart")):
            self.ik.solve("right", measured, wxyz, arrived)

    def test_173416_turn_12_nearby_options_are_rechecked_from_new_state(self):
        q = (.0263, .2536, -.0326, -1.5439, .2664, .0213, -.0599,
             -.7945, -.2346, .5528, -.9561, -.2528, .7801, .3798, 1.0372, .0711)
        table = Tabletop((.5907744, .0712613, -.4777644), (.0182821, -.0094481, .9997882), .4156165)
        req = alternatives.Request("right", (.535, .255, -.36), (45., 28., 0.), -.35725,
                                   q, (.94, .32), 30, False, "auto", table)
        search = alternatives.AlternativeSearch(self.cal, self.sdk_from_tool, solver=self.ik)
        self.addCleanup(search.close)
        search._map = lambda jobs: map(alternatives._evaluate, jobs)
        with patch.object(alternatives, "_solver", self.ik, create=True):
            lines, stats = search.suggest(req)
        self.assertEqual(stats["position"]["status"], "outside")
        self.assertTrue(any(line.startswith("changed XYZ: right") for line in lines))
        self.assertTrue(all(arm == "right" and xyz != req.xyz for arm, xyz, *_ in stats["nearby"]))
        self.assertTrue(search.suggest(req)[1]["cache_hit"])
        shifted = replace(req, q16=(q[0] + .1, *q[1:]), table=replace(table, radius_m=.46))

        def refuse(jobs):
            for arm, _, _, current, openings, path in jobs:
                self.assertEqual((arm, current, openings), ("right", shifted.q16, shifted.openings))
                self.assertEqual(path.table, shifted.table)
                yield "table_collision", ("wrist", "table")

        search._map = refuse
        lines, stats = search.suggest(shifted)
        self.assertFalse(stats["cache_hit"])
        self.assertGreater(stats["counts"]["table_collision"], 0)
        self.assertEqual(lines, [])
