"""Install the pinned LimX STL meshes referenced by the TRON2 MuJoCo model."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import HTTPRedirectHandler, build_opener
from xml.etree import ElementTree


_ASSET_DIR = Path(__file__).resolve().parents[2] / "src/rua_harness/assets/tron2/DACH_TRON2A"
_REPO = "limxdynamics/tron2-robot-description"
_MESH_PATH = "tron2a/DACH_TRON2A/meshes"
_ROBOT_XML_PATH = "tron2a/DACH_TRON2A/xml/robot_grasper.xml"
_CHUNK_BYTES = 1024 * 1024
_TIMEOUT_SEC = 30


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        # The raw file is already addressed by repository, commit and path.
        return None


_OPENER = build_opener(_NoRedirect())


@dataclass(frozen=True)
class _Mesh:
    name: str
    size_bytes: int
    sha256: str


def _manifest(asset_dir: Path) -> tuple[str, list[_Mesh]]:
    with (asset_dir / "mujoco_meshes.json").open(encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported MuJoCo mesh manifest version")

    upstream = manifest.get("upstream")
    rows = manifest.get("meshes")
    if not isinstance(upstream, dict) or not isinstance(rows, dict):
        raise ValueError("The MuJoCo manifest requires upstream details and mesh checksums")
    commit = upstream.get("commit", "")
    if (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or upstream.get("repository") != f"https://github.com/{_REPO}"
            or upstream.get("mesh_path") != _MESH_PATH
            or upstream.get("robot_xml_path") != _ROBOT_XML_PATH):
        raise ValueError("The MuJoCo manifest must pin an exact LimX robot-description commit and path")

    meshes = []
    for name, row in sorted(rows.items()):
        if (not re.fullmatch(r"[A-Za-z0-9_]+\.STL", name) or not isinstance(row, dict)
                or type(row.get("size_bytes")) is not int or row["size_bytes"] <= 0
                or not isinstance(row.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
            raise ValueError(f"Invalid mesh manifest entry for {name!r}")
        meshes.append(_Mesh(name, row["size_bytes"], row["sha256"]))

    robot_xml = (asset_dir / "xml/robot_grasper.xml").read_bytes()
    if hashlib.sha256(robot_xml).hexdigest() != upstream.get("robot_xml_sha256"):
        raise ValueError("robot_grasper.xml does not match the manifest's pinned LimX model")
    robot = ElementTree.fromstring(robot_xml)
    references = {node.get("file") for node in robot.findall(".//asset/mesh")}
    if not meshes or references != set(rows):
        raise ValueError("The manifest must match the STL files referenced by robot_grasper.xml")
    return commit, meshes


def _verify_stream(source, mesh: _Mesh, output=None) -> None:
    checksum = hashlib.sha256()
    remaining = mesh.size_bytes
    while remaining:
        chunk = source.read(min(_CHUNK_BYTES, remaining))
        if not chunk:
            raise ValueError(f"{mesh.name} is smaller than the pinned size ({mesh.size_bytes} bytes)")
        checksum.update(chunk)
        if output is not None:
            output.write(chunk)
        remaining -= len(chunk)
    if source.read(1):
        raise ValueError(f"{mesh.name} exceeds the pinned size ({mesh.size_bytes} bytes)")
    if checksum.hexdigest() != mesh.sha256:
        raise ValueError(f"{mesh.name} does not match the pinned SHA-256")


def _verify_existing(path: Path, mesh: _Mesh) -> None:
    try:
        if not path.is_file():
            raise ValueError("not a readable regular file")
        with path.open("rb") as source:
            _verify_stream(source, mesh)
    except (OSError, ValueError) as error:
        raise ValueError(f"Existing {path} failed verification and was left in place: {error}") from error


def _download(mesh_dir: Path, mesh: _Mesh, commit: str) -> bool:
    url = f"https://raw.githubusercontent.com/{_REPO}/{commit}/{_MESH_PATH}/{mesh.name}"
    path = mesh_dir / mesh.name
    # A same-directory hard link publishes the completed file atomically and
    # fails instead of replacing an existing file, even during two installs.
    output = NamedTemporaryFile(dir=mesh_dir, prefix=f".{mesh.name}.", suffix=".part", delete=False)
    temporary = Path(output.name)
    try:
        with output, _OPENER.open(url, timeout=_TIMEOUT_SEC) as source:
            _verify_stream(source, mesh, output)
        temporary.chmod(0o644)
        try:
            os.link(temporary, path)
        except FileExistsError:
            _verify_existing(path, mesh)
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def install_assets(asset_dir: Path, *, check: bool = False) -> tuple[int, int]:
    """Verify all existing assets, then install missing ones unless checking offline."""
    commit, meshes = _manifest(asset_dir)
    mesh_dir = asset_dir / "meshes"
    missing = []
    for mesh in meshes:
        path = mesh_dir / mesh.name
        if os.path.lexists(path):
            _verify_existing(path, mesh)
        else:
            missing.append(mesh)

    if not missing:
        return len(meshes), 0
    if check:
        raise ValueError(f"{len(missing)} meshes missing from {mesh_dir}. Run without --check to install them")
    if mesh_dir.is_symlink():
        raise ValueError(f"Will not install missing files through the linked directory {mesh_dir}")
    mesh_dir.mkdir(parents=True, exist_ok=True)
    installed = sum(_download(mesh_dir, mesh, commit) for mesh in missing)
    return len(meshes), installed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, default=_ASSET_DIR,
                        help="Directory containing the pinned XML and manifest. Defaults to the checkout.")
    parser.add_argument("--check", action="store_true", help="Verify installed meshes without network access.")
    args = parser.parse_args()
    try:
        verified, installed = install_assets(args.asset_dir.expanduser(), check=args.check)
    except (OSError, ValueError, HTTPException, ElementTree.ParseError) as error:
        parser.exit(1, f"TRON2 MuJoCo assets: {error}\n")
    print(f"Verified {verified} TRON2 MuJoCo meshes ({installed} downloaded).")


if __name__ == "__main__":
    main()
