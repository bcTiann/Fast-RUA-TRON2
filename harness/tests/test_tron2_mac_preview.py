"""Offline tests for the LimX preview route. No robot or guest required."""
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from rua_harness.real.tron2.bridge import _Bridge, _BridgeServer
from rua_harness.real.tron2.limx_planner import LimXPlanner, OfflineError
from rua_harness.real.tron2.mac_preview import MacPreview, preview_runtime
from rua_harness.real.tron2.tabletop import Tabletop


def test_auto_and_explicit_backend(monkeypatch, tmp_path):
    root = tmp_path / "runtime"
    monkeypatch.setenv("TRON2_PREVIEW_DIR", str(root))
    monkeypatch.delenv("TRON2_LIMX_PREVIEW", raising=False)
    monkeypatch.setattr("rua_harness.real.tron2.mac_preview.sys.platform", "darwin")
    monkeypatch.setattr("rua_harness.real.tron2.mac_preview.platform.machine", lambda: "arm64")
    assert preview_runtime() is None
    root.mkdir()
    assert preview_runtime() == root
    monkeypatch.setenv("TRON2_LIMX_PREVIEW", "qemu")
    assert preview_runtime() is None


def test_read_only_bridge_accepts_only_authenticated_preview():
    sdk = Mock()
    cal = SimpleNamespace(provenance={"robot_accid": "test", "bundle": {"sha256": "test"}})
    bridge = _Bridge(cal, sdk, Mock(), [], False)
    bridge.preview = Mock()
    bridge.preview.plan.return_value = b"MOVE 11 0 IK failed\n"
    with _BridgeServer(0, "local-test", bridge) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                assert client.post("/limx-preview", json={}).status_code == 401
                client.headers["Authorization"] = "Bearer local-test"
                assert client.get("/health").json()["limx_preview"] == "mac-arm64-v1"
                response = client.post("/limx-preview", json={"payload": [0]})
                assert response.content == bridge.preview.plan.return_value
                assert client.post("/limx-pose", json={}).status_code == 403
                bridge.preview.plan.assert_called_once_with({"payload": [0]})
                assert not sdk.mock_calls
        finally:
            server.shutdown()
            thread.join()


def test_trajectory_and_rejection_keep_worker_collision_review():
    bridge = Mock()
    planner = LimXPlanner([], None, bridge=bridge)
    planner.checker = Mock()
    rows = np.zeros((3, 14), dtype="<f8")
    rows[1, 2] = 0.2
    bridge.request.return_value.content = b"MOVE 0 3\n" + rows.tobytes()
    table = Tabletop((.5, 0., -.48), (0., 0., 1.), .4)
    for width in [0.1, 0.7]:
        plan, _ = planner.solve("left", "MoveL", [0.] * 7, 2., [0.] * 16, (width, 1.), table, 30)
        np.testing.assert_array_equal(plan.samples, rows)
    assert planner.checker.check.call_count == 2
    assert bridge.request.call_count == 1
    assert bridge.request.call_args.args == ("POST", "/limx-preview")
    bridge.request.return_value.content = b"MOVE 13 0 wrist\n"
    assert planner._exchange([]) == (13, None, "wrist")
    bridge.request.return_value.content = b"MOVE 0 3\n" + rows[0].tobytes()
    with pytest.raises(OfflineError):
        planner._exchange([])
    bridge.request.side_effect = RuntimeError("offline")
    with pytest.raises(OfflineError):
        planner._exchange([])
    assert planner.proc is None


def test_invalid_input_does_not_reach_guest(tmp_path):
    preview = MacPreview(tmp_path)
    for values in ([], [0, 1] + [0.] * 20, [4, 1] + [0.] * 21, [0, 1] + [float('nan')] * 21):
        with pytest.raises(ValueError):
            preview.plan({"payload": values})
