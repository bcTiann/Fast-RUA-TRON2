"""Fast-RUA camera observations from measured TRON2 frames."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import cv2
import numpy as np

from rua_harness.errors import Refused
from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Mask, Picture, Spot, Thing, mask_items
from rua_harness.vision import overlay
from rua_harness.vision.cameras import Camera, check_cam
from rua_harness.vision.rgbd import DepthScene, DepthView, _pixel, spot

from .calibration import Tron2Calibration
from .replay import Observation


CAMERAS = ("head", "left_wrist", "right_wrist")


class Tron2Observer:
    """A frozen observation with a host allowlist for the Fast-RUA tools."""

    def __init__(
        self,
        calibration: Tron2Calibration,
        frames: Mapping[str, Observation],
        attach: Callable,
        sam3_url: str | None = None,
        log: Callable | None = None,
        *,
        multiview: bool = False,
        sequence: int = 0,
    ):
        self.multiview = multiview
        self.frames = {name: frames[name] for name in CAMERAS}
        self.attach = attach
        self.views = {}
        for name, frame in self.frames.items():
            spec = calibration.cameras[name]
            height, width = frame.rgb.shape[:2]
            if frame.frame_id != spec.frame_id:
                raise ValueError(f"{name} optical frame {frame.frame_id!r} must match {spec.frame_id!r}")
            if (width, height) != spec.size:
                raise ValueError(f"{name} image size differs from its calibration")
            if name == "head" and frame.depth is None:
                raise ValueError("TRON2 observation requires head depth")
            depth = frame.depth if frame.depth is not None else np.zeros((height, width), dtype=np.float32)
            if depth.shape != (height, width):
                raise ValueError(f"{name} depth must be aligned to its RGB image")
            pose = calibration.pose_cv(name, frame.joints)
            camera = Camera.from_cv(name, frame.matrix, pose, width, height)
            self.views[name] = DepthView(
                name, frame.rgb, depth, camera, np.zeros((height, width), dtype=bool),
                step=sequence if multiview else 0, frame_id=f"{name}:{frame.timestamp_ns}",
            )
        self.scene = None
        if sam3_url:
            # Size the official SAM3 pool for the rig, including wrists that may
            # only start returning depth after this snapshot.
            cams = list(CAMERAS) if multiview else ["head"]
            self.scene = DepthScene(sam3_url, cams=cams, check_cam=self._depth_camera, log=log)
            self.scene.bind(lambda names: {name: self.views[name] for name in names})

    @property
    def depth_cameras(self) -> list[str]:
        return [name for name, frame in self.frames.items() if frame.depth is not None]

    def _depth_camera(self, name: str) -> str:
        camera = check_cam(name)
        if self.frames[camera].depth is None:
            raise Refused(f"{camera} depth is unavailable in this snapshot")
        return camera

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        if name == "look":
            tool = self.look
        elif name == "measure":
            tool = self.measure
        elif name == "to_world":
            tool = self.to_world
        else:
            raise CallFailed("RobotError", "This TRON2 session permits look, measure and to_world only")
        try:
            return tool(*args, **kwargs)
        except (Refused, ValueError, TypeError) as exc:
            raise CallFailed(type(exc).__name__ if not isinstance(exc, Refused) else "ValueError", str(exc)) from None

    def look(
        self, cams="head", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None,
    ) -> Picture:
        names = list(CAMERAS) if cams in ("all", None) else [cams] if isinstance(cams, str) else list(cams)
        names = [check_cam(name) for name in names]
        if not names or (crop is not None and len(names) != 1):
            raise Refused("look needs at least one camera; crop applies to one camera")
        rendered, notes = [], []
        for name in names:
            view = self.views[name]
            outlines = []
            for mask in mask_items(masks.masks if isinstance(masks, Thing) else masks):
                if self.scene is None:
                    raise Refused("mask overlays require an active measurement session")
                actual, mask_view = self.scene.known(mask)
                if mask_view is view:
                    outlines.append((actual.pixels, actual.label))
            image, more = overlay.render(
                view.image, cam=name, grid=grid, marks=marks, outlines=outlines, crop=crop,
                zoom=zoom, project=view.camera.pixel,
            )
            rendered.append(image)
            notes.extend(more)
        if tile and len(rendered) > 1:
            self.attach("look", overlay.side_by_side(rendered), note or "TRON2 cameras")
        else:
            for name, image in zip(names, rendered):
                self.attach("look", image, note or name)
        return Picture(cams=names, what=", ".join(names), notes=notes)

    def _image_pixel(self, cam: str, xy) -> tuple[float, float]:
        camera = self.views[cam].camera
        x, y = _pixel(xy, "to_world: give a pixel (x, y)")
        if not (0 <= x < camera.width and 0 <= y < camera.height):
            raise Refused(
                f"to_world: pixel ({x:g}, {y:g}) is outside {camera.name} "
                f"image ({camera.width} × {camera.height}). Use a pixel from the current image."
            )
        return x, y

    def to_world(self, cam, xy, *, z=None, pair=None) -> Spot:
        if pair is not None and z is not None:
            raise Refused(
                "to_world: z and pair are mutually exclusive. Omit both for measured depth, "
                "use z alone for a known plane, or pair alone for the same visible point in two views."
            )
        camera = check_cam(cam)
        pixel = self._image_pixel(camera, xy)
        if pair is not None:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise Refused("to_world: pair must be (camera, (x, y))")
            other = check_cam(pair[0])
            pair = other, self._image_pixel(other, pair[1])
        if z is None and pair is None and self.frames[camera].depth is None:
            return Spot(xyz=None, cam=camera, px=pixel, source="the depth picture",
                        warning=f"{camera} depth is unavailable in this snapshot")
        return spot(self.views, camera, pixel, z=z, pair=pair, check_cam=check_cam)

    def current_outlines(self, masks):
        """Keep only masks tied to this exact observation, including Thing overlays."""
        current, skipped = [], False
        for item in mask_items(masks):
            if isinstance(item, Thing):
                valid, stale = self.current_outlines(item.masks)
                if stale:
                    current.extend(valid)
                else:
                    current.append(item)  # Preserve the official T<number> label.
                skipped |= stale
            elif isinstance(item, Mask):
                view = self.views.get(item.cam)
                if view is not None and item.frame_id == view.frame_id:
                    current.append(item)
                else:
                    skipped = True
            else:
                raise Refused("look: use the Masks or Things returned by find or measure")
        return current, skipped

    def _measure_current(self, target, cams):
        # An upstream Mask retains the DepthView from find(). Never blend an old
        # cloud into a new capture or silently choose a different same-colour item.
        if isinstance(target, Mask) or (isinstance(target, (list, tuple)) and target
                                       and all(isinstance(m, Mask) for m in target)):
            masks = [target] if isinstance(target, Mask) else target
            for mask in masks:
                original, view = self.scene.known(mask)
                if view is not self.views[original.cam] or mask.frame_id != view.frame_id:
                    return Thing(id=0, label=original.label, found=False,
                                 why_missing=f"Mask#{mask.id} belongs to an earlier frame. "
                                             "Run find again or measure the previous Thing.")
                if self.frames[original.cam].depth is None:
                    return Thing(id=0, label=original.label, found=False,
                                 why_missing=f"{original.cam} depth is unavailable in this snapshot")
        if isinstance(target, Thing):
            # A Python variable can predate later successful measurements of that ID.
            latest = self.scene.records.get(target.id)
            if latest is not None:
                target = latest.thing
        if cams in (None, "auto", "all"):
            cams = self.depth_cameras
        return self.scene.measure(target, cams=cams)

    def measure(self, target, *, cams="auto") -> Thing:
        if self.scene is None:
            raise Refused("measurement requires a Fast-RUA SAM3 endpoint")
        source_camera = None
        if isinstance(target, (tuple, list)) and len(target) == 2 and isinstance(target[0], str):
            source_camera = check_cam(target[0])
            if self.frames[source_camera].depth is None:
                x, y = _pixel(target[1], "measure((cam, (x, y))): (x, y) is a pixel")
                return Thing(id=0, label=f"at ({x:.0f}, {y:.0f})", found=False,
                             why_missing=f"{source_camera} depth is unavailable in this snapshot")
        if self.multiview:
            return self._measure_current(target, cams)
        if cams == "all":
            cams = self.depth_cameras
        elif cams in (None, "auto"):
            if source_camera is not None:
                cams = [source_camera]
            elif isinstance(target, Mask):
                cams = [target.cam]
            elif isinstance(target, Thing) and target.views:
                available = self.depth_cameras
                cams = [cam for cam in target.views if cam in available] or ["head"]
        return self.scene.measure(target, cams=cams)

    def report(self) -> dict:
        return {
            name: {
                "timestamp_ns": self.frames[name].timestamp_ns,
                "frame_id": self.frames[name].frame_id,
                "joint_skew_ms": self.frames[name].joint_skew_ms,
                "rgb_depth_skew_ms": self.frames[name].rgb_depth_skew_ms,
                "depth_timestamp_ns": self.frames[name].depth_timestamp_ns,
                "camera_in_base_cv": (
                    view.camera.pose @ np.diag([1.0, -1.0, -1.0, 1.0])
                ).tolist(),
                "rectified_intrinsics": view.camera.k.tolist(),
                "valid_depth_fraction": (
                    float(view.valid().mean()) if self.frames[name].depth is not None else None
                ),
            }
            for name, view in self.views.items()
        }


def checkerboard(view: DepthView, columns: int, rows: int, square_m: float) -> dict:
    """Measure the checkerboard pose and head depth residuals."""

    gray = cv2.cvtColor(view.image, cv2.COLOR_RGB2GRAY)
    pattern = (columns, rows)
    scale = 1
    found, corners = cv2.findChessboardCornersSB(gray, pattern)
    if not found:
        scale = 2
        enlarged = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        found, corners = cv2.findChessboardCornersSB(enlarged, pattern)
    if not found:
        return {"found": False}
    # cv2.resize maps pixel centers. Keep PnP and depth indexing in the original image.
    pixels = (corners.reshape(-1, 2).astype(np.float64) + 0.5) / scale - 0.5
    board = np.zeros((rows * columns, 3), dtype=np.float64)
    board[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_m
    board -= board.mean(axis=0)
    k = view.camera.k
    passed, rvec, tvec = cv2.solvePnP(board, pixels, k, None)
    if not passed:
        raise ValueError(f"checkerboard pose could not be solved for {view.cam}")
    board_rotation = cv2.Rodrigues(rvec)[0]
    projected, _ = cv2.projectPoints(board, rvec, tvec, k, None)
    base_from_cv = view.camera.pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    center = base_from_cv @ tvec.ravel() + view.camera.position
    rotation_base = base_from_cv @ board_rotation
    residual = pixels - projected.reshape(-1, 2)
    result = {
        "found": True,
        "center_base_m": center.tolist(),
        "normal_base": rotation_base[:, 2].tolist(),
        "rotation_base": rotation_base.tolist(),
        "detector_scale": scale,
        "reprojection_rms_px": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
    }
    if view.cam == "head":
        x, y = np.rint(pixels).astype(int).T
        z = view.depth[y, x]
        valid = view.valid()[y, x]
        result["valid_depth_corners"] = int(valid.sum())
        if np.any(valid):
            measured = view.back_project(pixels[valid, 0], pixels[valid, 1], z[valid])
            expected = board[valid] @ rotation_base.T + center
            errors = 1000.0 * np.linalg.norm(measured - expected, axis=1)
            result["depth_vs_pnp_mm"] = {
                "median": float(np.median(errors)),
                "p95": float(np.percentile(errors, 95)),
                "max": float(np.max(errors)),
            }
    return result


def compare_board(head: dict, wrist: dict) -> dict:
    """Compare board poses allowing reversal of the complete corner order."""

    if not head["found"] or not wrist["found"]:
        return {"comparable": False}
    distance = np.linalg.norm(np.asarray(head["center_base_m"]) - wrist["center_base_m"])
    alignment = abs(float(np.dot(head["normal_base"], wrist["normal_base"])))
    relative = np.asarray(head["rotation_base"]).T @ np.asarray(wrist["rotation_base"])
    # Reversing the corner order rotates the board axes by 180 degrees about its normal.
    flipped = relative @ np.diag([-1.0, -1.0, 1.0])
    cosine = (max(np.trace(relative), np.trace(flipped)) - 1.0) / 2.0
    return {
        "comparable": True,
        "center_difference_mm": float(1000.0 * distance),
        "normal_difference_deg": float(np.degrees(np.arccos(np.clip(alignment, 0.0, 1.0)))),
        "orientation_difference_deg": float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))),
    }
