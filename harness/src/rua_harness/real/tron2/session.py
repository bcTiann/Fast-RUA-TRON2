"""Run the official Fast-RUA episode on a stationary TRON2 camera observation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.session import Session

from .calibration import Tron2Calibration
from .live import capture_live
from .observer import Tron2Observer


class Tron2RealReadOnlySession(Session):
    """Expose one calibrated observation and its joint feedback to Fast-RUA."""

    bench = "tron2-real-observe"
    proxy = "rua_harness.benches.libero.proxy"

    def __init__(
        self,
        info,
        *,
        calibration_root: Path,
        calibration_path: Path,
        profile_path: Path,
        timeout_s: float = 15.0,
        max_camera_skew_ms: float = 30.0,
        capture=None,
    ):
        super().__init__(info)
        self.calibration_root = Path(calibration_root).expanduser()
        self.calibration_path = Path(calibration_path).expanduser()
        self.profile_path = Path(profile_path).expanduser()
        self.timeout_s = timeout_s
        self.max_camera_skew_ms = max_camera_skew_ms
        self.capture = capture_live if capture is None else capture
        self.capture_source = "live" if capture is None else "provided"
        self.observer = None
        self.observation = None
        self.finished = False

    def prompt_folder(self) -> str:
        return "tron2_observe"

    @property
    def instruction(self) -> str:
        return self.info.get("instruction") or (
            "Describe the objects and workspace you can see across the three TRON2 cameras. "
            "Report a position in base_Link only when the observation supports it."
        )

    def open(self, settings, rec, attach) -> None:
        calibration = Tron2Calibration(self.calibration_path, self.calibration_root)
        frames = self.capture(calibration, self.profile_path, self.timeout_s, self.max_camera_skew_ms)
        self.observer = Tron2Observer(calibration, frames, attach, settings.sam3_url, rec.event)
        self.perception = self.observer.scene is not None
        state = {
            name: {
                "image_timestamp_ns": frame.timestamp_ns,
                "joint_timestamp_ns": frame.joint_timestamp_ns,
                "depth_timestamp_ns": frame.depth_timestamp_ns,
                "depth_available": frame.depth is not None,
                "joint_angles_rad": dict(frame.joints),
            }
            for name, frame in self.observer.frames.items()
        }
        state["sam3_available"] = self.perception
        stamps = [frame.timestamp_ns for frame in self.observer.frames.values()]
        stamps.extend(frame.depth_timestamp_ns for frame in self.observer.frames.values()
                      if frame.depth_timestamp_ns is not None)
        self.observation = {
            "calibration": calibration.provenance,
            "base_frame": calibration.base_link,
            "cameras": self.observer.report(),
            "camera_skew_ms": (max(stamps) - min(stamps)) / 1_000_000,
            "state": state,
        }
        rec.state(state)

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        if self.observer is None or self.finished:
            raise CallFailed("RobotError", "The TRON2 observation is closed.")
        if name == "state":
            if args or kwargs:
                raise CallFailed("TypeError", "state() takes no arguments")
            return self.observation["state"]
        if name in {"look", "measure", "to_world"}:
            return self.observer.dispatch(name, args, kwargs)
        raise CallFailed("RobotError", "TRON2 observation tools are look(), state(), to_world(), and measure().")

    def start_pictures(self) -> list:
        return list(self.frames().items())

    def frames(self) -> dict:
        if self.observer is None:
            return {}
        return {name: frame.rgb for name, frame in self.observer.frames.items()}

    def card(self, settings) -> tuple[str, dict]:
        tools = "Use robot.look() and robot.state()."
        if self.observer is not None:
            cameras = ", ".join(self.observer.depth_cameras)
            tools += f" Use robot.to_world(cam, pixel) for surface points from {cameras}."
        if self.perception:
            tools += " Use robot.measure(target) for an object or name its camera and pixel."
        return (
            f"# Task card\n\n{self.instruction}\n\n"
            f"Camera views and joint feedback come from one {self.capture_source} snapshot. {tools}",
            {"task": self.info.get("task_name"), "skill": False},
        )

    @property
    def step(self) -> None:
        return None

    @property
    def step_limit(self) -> None:
        return None

    @property
    def over(self) -> bool:
        return self.finished

    @property
    def verdict(self) -> None:
        return None

    def conclude(self, timeout_s: float) -> None:
        self.finished = True
        return self.verdict

    def close(self) -> None:
        if self.observer is not None:
            self.observer.close()
            self.observer = None

    def report(self, finish: dict | None) -> dict:
        return {
            "execution_mode": "read_only",
            "capture_source": self.capture_source,
            "observation_success": self.observation is not None,
            "observation": self.observation,
        }

    def tools(self) -> list[dict]:
        tools = deepcopy(super().tools())
        finish = tools[1]["function"]
        finish["description"] = "End the read-only episode and report your observations."
        status = finish["parameters"]["properties"]["status"]
        status.update(enum=["observed", "keep_partial", "stuck", "no_budget"],
                      description="Use observed if you can give a grounded summary of the requested observation.")
        return tools

    def over_text(self) -> str:
        return "The TRON2 observation episode has ended."

    def finished_text(self) -> str:
        return "The observations have been recorded."

    def nudge_text(self) -> str:
        return "Use the python tool to inspect the snapshot, or finish with a summary of what you observed."

    def timing_note(self) -> str:
        return "Every tool reads the original stationary snapshot."
