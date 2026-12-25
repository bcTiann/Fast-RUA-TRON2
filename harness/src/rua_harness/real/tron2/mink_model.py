"""Build the TRON2 SDK kinematic model without robot meshes or collision proxies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    import mujoco

    from .calibration import Tron2Calibration


_TCP_LINKS = {"left": "wrist_roll_L_Link", "right": "wrist_roll_R_Link"}


def _kinematic_urdf(path: Path, base_link: str, joint_names: Sequence[str]) -> str:
    """Prune the calibrated URDF to the SDK joints and their fixed ancestors."""
    source = ET.parse(path).getroot()
    joints = {joint.attrib["name"]: joint for joint in source.iterfind("joint")}
    by_child = {joint.find("child").attrib["link"]: joint for joint in joints.values()}
    sdk_names = set(joint_names)
    if missing := sdk_names - joints.keys():
        raise ValueError(f"Missing TRON2 SDK joints in {path}: {sorted(missing)}")

    links = {base_link}
    selected = set()
    for name in joint_names:
        child = joints[name].find("child").attrib["link"]
        visited = set()
        while child not in links:
            if child in visited or child not in by_child:
                raise ValueError(f"No URDF chain from {base_link} to the TRON2 SDK joint {name}")
            visited.add(child)
            joint = by_child[child]
            if joint.attrib["name"] not in sdk_names and joint.attrib["type"] != "fixed":
                raise ValueError(f"Unexpected movable joint {joint.attrib['name']} in the TRON2 SDK chain")
            selected.add(joint.attrib["name"])
            child = joint.find("parent").attrib["link"]
        links.update(visited)

    robot = ET.Element("robot", name=source.attrib["name"])
    compiler = ET.SubElement(robot, "mujoco")
    ET.SubElement(
        compiler, "compiler",
        discardvisual="true", fusestatic="false", boundmass="1e-6", boundinertia="1e-6",
    )
    for link in source.iterfind("link"):
        name = link.attrib["name"]
        if name in links:
            stripped = ET.SubElement(robot, "link", name=name)
            if (inertial := link.find("inertial")) is not None:
                stripped.append(deepcopy(inertial))
    for name, joint in joints.items():
        if name in selected:
            robot.append(deepcopy(joint))
    return ET.tostring(robot, encoding="unicode")


def build_mink_model(
    calibration: Tron2Calibration,
    joint_names: Sequence[str],
    bounds: Mapping[str, tuple[float, float]],
    offset_m: Sequence[float],
) -> mujoco.MjModel:
    """Compile the calibrated chains in base_Link and mount the two SDK TCP sites."""
    import mujoco

    path = Path(calibration.provenance["urdf"]["path"])
    spec = mujoco.MjSpec.from_string(_kinematic_urdf(path, calibration.base_link, joint_names))
    spec.compiler.degree = False
    for name in joint_names:
        joint = spec.joint(name)
        if name in bounds:
            joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            joint.range = bounds[name]
        else:
            # The measured head angles are frozen by the IK solver.
            joint.limited = mujoco.mjtLimited.mjLIMITED_FALSE

    for side, wrist in _TCP_LINKS.items():
        body = spec.body(wrist)
        if body is None:
            raise ValueError(f"Missing wrist link {wrist} in {path}")
        body.add_site(name=f"sdk_tcp_{side}", pos=offset_m, quat=(1.0, 0.0, 0.0, 0.0))

    model = spec.compile()
    if model.nq != len(joint_names) or model.nv != len(joint_names) or any(
        model.joint(name).type[0] != mujoco.mjtJoint.mjJNT_HINGE for name in joint_names
    ):
        raise ValueError("Expected exactly one MuJoCo hinge per TRON2 SDK joint")
    return model
