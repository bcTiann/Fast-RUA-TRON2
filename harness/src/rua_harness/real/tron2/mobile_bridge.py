"""One mobile episode. Cancellation never waits on the arm SDK lock."""

from dataclasses import asdict
from threading import Event, Lock
from time import monotonic

from .mobile_chassis import Chassis
from .mobile_drive import PIVOT, RoboCasaDrive
from .deployment import port


class MobileBase:
    @classmethod
    def load(cls, calibration, client, host, *, status_port=8888, pivot_m=PIVOT):
        robot_id = calibration.provenance["robot_accid"]
        if not robot_id.startswith("DACH_TRON2B_") or client.accid != robot_id:
            raise ValueError("Mobile base and calibration robot IDs differ")
        chassis = Chassis(client, host, port(status_port))
        return cls(RoboCasaDrive(chassis.run, pivot_m=pivot_m), chassis.cancelled.set)

    def __init__(self, controller, stop):
        self.controller = controller
        self.stop = stop
        self.closed = Event()
        self.busy = Lock()

    def pose(self):
        return self.controller.state()

    def drive(self, request):
        with self.busy:
            if self.closed.is_set():
                raise RuntimeError("Mobile session ended")
            if request.keys() - {"forward", "left", "turn", "to", "heading"}:
                raise ValueError("Unsupported drive argument")
            # Validate without opening a socket. A fault after this point may
            # represent a partial move and must not trigger a retry.
            try:
                self.controller.drive(**request, dry_run=True)
            except (ValueError, TypeError) as exc:
                return {"result": "not_executed", "message": str(exc)}
            started = monotonic()
            try:
                result = self.controller.drive(**request)
            except (KeyboardInterrupt, InterruptedError) as exc:
                self.closed.set()
                raise RuntimeError("Drive interrupted. Position no longer reliable.") from exc
            except Exception as exc:
                self.closed.set()
                raise RuntimeError(f"Drive failed: {exc}") from exc
            return dict(
                result="success", drive=asdict(result), planar=self.pose(), seconds=monotonic() - started
            )

    def interrupt(self):
        self.closed.set()
        self.stop()
        # Acknowledge only after any in-flight drive has left its final zero.
        if not self.busy.acquire(timeout=0.75):
            raise TimeoutError("Drive has not exited yet")
        self.busy.release()

    def close(self):
        self.closed.set()
        self.stop()
        with self.busy:
            pass
