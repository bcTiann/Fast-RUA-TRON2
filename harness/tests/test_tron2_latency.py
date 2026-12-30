"""Paired, SDK-free regression tests for the TRON2 fast path."""
from io import BytesIO
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile
import json

import httpx
import numpy as np
import pytest

from rua_harness.real.tron2 import fast_snapshot as wire
from rua_harness.real.tron2.bridge import _BridgeServer
from rua_harness.real.tron2.limx_planner import LimXPlanner, OfflineError
from rua_harness.real.tron2.live import _decode_capture
from rua_harness.real.tron2.snapshot import load_snapshot
from rua_harness.real.tron2.tabletop import Tabletop
from test_tron2_wrist_capture import _capture_packet


@pytest.mark.parametrize("async_save", ["0", "1"])
@pytest.mark.parametrize("wrists", [(), ("left_wrist",), ("left_wrist", "right_wrist")])
def test_live_and_archive(tmp_path, monkeypatch, async_save, wrists):
    if not wire.available():
        pytest.skip("requires libzstd")
    monkeypatch.setenv("FAST_RUA_TRON2_ASYNC_SAVE", async_save)
    cal, packet, _ = _capture_packet()
    packet["wrist_depth"] = {k: packet["wrist_depth"][k] for k in wrists}
    ref = _decode_capture(cal, packet, 30.)
    cam = _decode_capture(cal, packet, 30., defer_wrist=True)
    assert all(cam[n].depth is None for n in wrists)
    payload = wire.encode(cal, cam, {}, native_only=True)
    writer = wire.SnapshotWriter()
    try:
        with ZipFile(BytesIO(payload)) as z:
            meta, frames, png = writer.receive(z, cal, tmp_path)
        assert meta == json.loads((tmp_path / "snapshot.json").read_bytes())
        for data in (frames, load_snapshot(cal, tmp_path)):
            for name, old in ref.items():
                assert png[name] == (tmp_path / (name + ".png")).read_bytes()
                np.testing.assert_array_equal(data[name].rgb, old.rgb)
                np.testing.assert_array_equal(data[name].depth, old.depth)
                assert data[name].timestamp_ns == old.timestamp_ns
        monkeypatch.setattr(wire, "_persist", Mock(side_effect=OSError("disk full")))
        with ZipFile(BytesIO(payload)) as z, pytest.raises(OSError, match="disk full"):
            writer.receive(z, cal, tmp_path)
    finally:
        writer.close()


def test_batch_keeps_bytes_and_runs_collision_checks():
    preview = Mock()
    bridge = SimpleNamespace(preview=preview, allow_motion=False, close=Mock(),
                             move_p=None, limx_pose=Mock(), move_j=None, gripper=None)
    rows = np.zeros((4, 14), dtype="<f8")
    rows[2, 0] = 0.23
    preview.plan.side_effect = [b"MOVE 0 4\n" + rows.tobytes(), b"MOVE 9 0 IK\n"]
    with _BridgeServer(0, "key", bridge) as server:
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False,
                              headers={"Authorization": "Bearer key"}) as client:
                class Reader:
                    batch_preview = True

                    def request(self, method, path, data, timeout):
                        assert path == "/limx-preview-batch"
                        return client.request(method, path, json=data).raise_for_status()

                planner = LimXPlanner([], None, bridge=Reader())
                planner.checker = Mock()
                table = Tabletop((.5, 0., -.48), (0., 0., 1.), .4)
                a, b = [0.] * 7, [1.] * 7
                planner.prefetch([[2, 3.5, *([0.] * 14), *tcp] for tcp in (a, b)])
                for width in (.2, .8):
                    p, _ = planner.solve("left", "MoveL", a, 3.5, [0.] * 16, (width, 1.), table, 30)
                    assert p.samples.tobytes() == rows.tobytes()
                assert planner.checker.check.call_count == 2
                assert planner.solve("left", "MoveL", b, 3.5, [0.] * 16, (1., 1.), table, 30)[0] is None
                assert preview.plan.call_count == 2
                assert client.post("/limx-preview-batch", json={"payloads": []}).status_code == 400
                assert client.post("/limx-pose", json={}).status_code == 403
        finally:
            server.shutdown()
            t.join()


def test_truncated_batch_fails_closed():
    bridge = Mock(batch_preview=True)
    bridge.request.return_value.content = b"\0\0\0\5MOVE"
    planner = LimXPlanner([], None, bridge=bridge)
    with pytest.raises(OfflineError):
        planner.prefetch([[i, 1.] + [0.] * 21 for i in range(2)])
    assert not planner.pending and not planner.cache
    assert bridge.request.call_count == 1
