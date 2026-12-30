"""URDF routines from zengxiong111/tron2_camera_calibration, 840c8a3.
Copyright (c) 2026 Jerry Lo. MIT, see harness/config/tron2-reference/LICENSE.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def vector(text: str, count: int) -> np.ndarray:
    values = np.fromstring(text, sep=" ", dtype=float)
    if values.size == 0 and count:
        values = np.zeros(count)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"expected {count} finite values, received {text!r}")
    return values


def transform(rotation=None, translation=None) -> np.ndarray:
    result = np.eye(4)
    if rotation is not None:
        result[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    if translation is not None:
        result[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return result


def origin_transform(node: ET.Element) -> np.ndarray:
    origin = node.find("origin")
    if origin is None:
        return np.eye(4)
    xyz = vector(origin.get("xyz", "0 0 0"), 3)
    rpy = vector(origin.get("rpy", "0 0 0"), 3)
    # URDF fixed-axis roll, pitch, yaw is Rz(yaw) Ry(pitch) Rx(roll).
    rotation = Rotation.from_euler("xyz", rpy).as_matrix()
    return transform(rotation, xyz)


class UrdfKinematics:
    """Small URDF FK reader; visual meshes and ROS are intentionally ignored."""

    def __init__(self, urdf: Path):
        root = ET.parse(urdf).getroot()
        self.by_child = {}
        self.names = set()
        for node in root.findall("joint"):
            parent_node, child_node = node.find("parent"), node.find("child")
            if parent_node is None or child_node is None:
                raise ValueError(f"joint {node.get('name')} has no parent/child")
            child = child_node.get("link")
            axis_node = node.find("axis")
            axis = vector(axis_node.get("xyz", "1 0 0") if axis_node is not None else "1 0 0", 3)
            kind = node.get("type", "fixed")
            norm = float(np.linalg.norm(axis))
            if kind != "fixed" and norm == 0:
                raise ValueError(f"joint {node.get('name')} has a zero axis")
            item = {
                "name": node.get("name"),
                "type": kind,
                "parent": parent_node.get("link"),
                "child": child,
                "origin": origin_transform(node),
                "axis": axis / norm if norm else np.zeros(3),
            }
            if child in self.by_child:
                raise ValueError(f"URDF link {child} has multiple parent joints")
            self.by_child[child] = item
            self.names.add(item["name"])

    def matrix(self, base_link: str, target_link: str, positions: dict[str, float]) -> np.ndarray:
        chain = []
        current = target_link
        seen = set()
        while current != base_link:
            if current in seen:
                raise ValueError("cycle in URDF joint tree")
            seen.add(current)
            joint = self.by_child.get(current)
            if joint is None:
                raise ValueError(f"no URDF chain from {base_link} to {target_link}")
            chain.append(joint)
            current = joint["parent"]
        result = np.eye(4)
        for joint in reversed(chain):
            result = result @ joint["origin"]
            kind = joint["type"]
            if kind in ("revolute", "continuous"):
                if joint["name"] not in positions:
                    raise ValueError(f"missing state for movable joint {joint['name']}")
                motion = transform(Rotation.from_rotvec(joint["axis"] * positions[joint["name"]]).as_matrix())
                result = result @ motion
            elif kind == "prismatic":
                if joint["name"] not in positions:
                    raise ValueError(f"missing state for movable joint {joint['name']}")
                result = result @ transform(translation=joint["axis"] * positions[joint["name"]])
            elif kind != "fixed":
                raise ValueError(f"unsupported URDF joint type {kind}")
        return result
