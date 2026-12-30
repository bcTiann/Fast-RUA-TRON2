"""Check the pinned mesh installer without starting services or accessing the network."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from harness.scripts.tron2 import fetch_mujoco_assets as installer


_COMMIT = "1" * 40
_FILES = {"left.STL": b"left mesh bytes", "right.STL": b"right mesh bytes"}


class MujocoAssetsTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.asset_dir = Path(self.tmp.name)
        self.mesh_dir = self.asset_dir / "meshes"
        self.manifest = self.asset_dir / "mujoco_meshes.json"
        self.robot = self.asset_dir / "xml/robot_grasper.xml"
        self.robot.parent.mkdir()
        self.robot.write_text(
            '<mujoco><asset><mesh file="left.STL"/><mesh file="right.STL"/></asset></mujoco>',
            encoding="utf-8",
        )
        self.payload = {
            "schema_version": 1,
            "upstream": {
                "repository": "https://github.com/limxdynamics/tron2-robot-description",
                "commit": _COMMIT,
                "mesh_path": "tron2a/DACH_TRON2A/meshes",
                "robot_xml_path": "tron2a/DACH_TRON2A/xml/robot_grasper.xml",
                "robot_xml_sha256": hashlib.sha256(self.robot.read_bytes()).hexdigest(),
            },
            "meshes": {
                name: {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for name, data in _FILES.items()
            },
        }
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.payload), encoding="utf-8")

    def test_shipped_manifest_covers_the_pinned_robot_xml(self):
        commit, entries = installer._manifest(installer._ASSET_DIR)
        self.assertEqual(commit, "9939c22e69d27653ec0ba8a505859a2903dd1a71")
        meshes = [entry for entry in entries if entry.folder == "meshes"]
        self.assertEqual(len(meshes), 40)
        self.assertEqual(sum(entry.size_bytes for entry in meshes), 52_520_360)
        self.assertEqual([entry.name for entry in entries if entry.folder == "urdf"], ["robot_grasper.urdf"])

    def test_urdf_install_and_offline_verification(self):
        self.mesh_dir.mkdir()
        for name, data in _FILES.items():
            (self.mesh_dir / name).write_bytes(data)
        source = b"<robot/>"
        self.payload["urdf"] = {"size_bytes": len(source), "sha256": hashlib.sha256(source).hexdigest()}
        self.write_manifest()
        target = self.asset_dir / "urdf/robot_grasper.urdf"
        with patch.object(installer._OPENER, "open", return_value=BytesIO(source)) as open_:
            with self.assertRaisesRegex(ValueError, "urdf missing"):
                installer.install_assets(self.asset_dir, check=True)
            open_.assert_not_called()
            self.assertEqual(installer.install_assets(self.asset_dir), (3, 1))
            self.assertEqual(installer.install_assets(self.asset_dir, check=True), (3, 0))
            self.assertEqual(target.read_bytes(), source)
            target.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "left in place"):
                installer.install_assets(self.asset_dir)
            self.assertEqual(target.read_bytes(), b"existing")
        open_.assert_called_once_with(
            f"https://raw.githubusercontent.com/limxdynamics/tron2-robot-description/{_COMMIT}/"
            "tron2a/DACH_TRON2A/urdf/robot_grasper.urdf", timeout=installer._TIMEOUT_SEC,
        )

    def test_downloads_only_missing_mesh_from_pinned_location(self):
        self.mesh_dir.mkdir()
        (self.mesh_dir / "right.STL").write_bytes(_FILES["right.STL"])
        unrelated = self.mesh_dir / "not_in_the_manifest.STL"
        unrelated.write_bytes(b"untouched")
        with patch.object(installer._OPENER, "open", return_value=BytesIO(_FILES["left.STL"])) as open_:
            self.assertEqual(installer.install_assets(self.asset_dir), (2, 1))
            self.assertEqual(installer.install_assets(self.asset_dir), (2, 0))
            self.assertEqual(installer.install_assets(self.asset_dir, check=True), (2, 0))
        open_.assert_called_once_with(
            "https://raw.githubusercontent.com/limxdynamics/tron2-robot-description/"
            f"{_COMMIT}/tron2a/DACH_TRON2A/meshes/left.STL",
            timeout=30,
        )
        self.assertEqual((self.mesh_dir / "left.STL").read_bytes(), _FILES["left.STL"])
        self.assertEqual(unrelated.read_bytes(), b"untouched")
        self.assertFalse(list(self.mesh_dir.glob("*.part")))

    def test_verification_never_downloads_or_alters_a_mismatched_existing_file(self):
        self.mesh_dir.mkdir()
        right = self.mesh_dir / "right.STL"
        right.write_bytes(b"X" * len(_FILES["right.STL"]))
        with patch.object(installer._OPENER, "open") as open_:
            with self.assertRaisesRegex(ValueError, "Existing .*right.STL.*left in place"):
                installer.install_assets(self.asset_dir)
        open_.assert_not_called()
        self.assertEqual(right.read_bytes(), b"X" * len(_FILES["right.STL"]))
        self.assertFalse((self.mesh_dir / "left.STL").exists())

    def test_offline_check_reports_missing_files_without_creating_directory(self):
        with patch.object(installer._OPENER, "open") as open_:
            with self.assertRaisesRegex(ValueError, "2 meshes missing"):
                installer.install_assets(self.asset_dir, check=True)
        open_.assert_not_called()
        self.assertFalse(self.mesh_dir.exists())

    def test_corrupt_short_or_long_response_is_never_published(self):
        valid = _FILES["left.STL"]
        for response, error in ((b"x" * len(valid), "SHA-256"), (valid[:-1], "smaller"), (valid + b"x", "exceeds")):
            with self.subTest(error=error), patch.object(installer._OPENER, "open", return_value=BytesIO(response)):
                with self.assertRaisesRegex(ValueError, error):
                    installer.install_assets(self.asset_dir)
                self.assertEqual(list(self.mesh_dir.iterdir()), [])

    def test_atomic_publication_does_not_replace_a_late_arrival(self):
        path = self.mesh_dir / "left.STL"

        def open_with_existing_file(*_args, **_kwargs):
            path.write_bytes(b"concurrent different file")
            return BytesIO(_FILES["left.STL"])

        with patch.object(installer._OPENER, "open", side_effect=open_with_existing_file):
            with self.assertRaisesRegex(ValueError, "Existing .*left.STL.*left in place"):
                installer.install_assets(self.asset_dir)
        self.assertEqual(path.read_bytes(), b"concurrent different file")
        self.assertEqual(list(self.mesh_dir.iterdir()), [path])

    def test_changed_xml_or_manifest_paths_are_rejected_before_network(self):
        with patch.object(installer._OPENER, "open") as open_:
            self.robot.write_bytes(self.robot.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "does not match the manifest"):
                installer.install_assets(self.asset_dir)
            self.payload["meshes"]["../left.STL"] = self.payload["meshes"].pop("left.STL")
            self.write_manifest()
            with self.assertRaisesRegex(ValueError, "Invalid mesh manifest entry"):
                installer.install_assets(self.asset_dir)
        open_.assert_not_called()
