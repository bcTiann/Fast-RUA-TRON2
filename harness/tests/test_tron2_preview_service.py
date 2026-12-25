"""Offline tests of VM reuse and exact advisory distances."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from rua_harness.real.tron2.preview_service import SharedPreview, control
from rua_harness.real.tron2.self_collision import _trajectory_gap


def test_shared_preview_lifecycle(monkeypatch):
    # Use a short path for the macOS Unix socket limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        monkeypatch.setenv("HOME", tmp)
        folder = Path(tmp)
        fake = folder / "preview"
        fake.write_text("""#!/usr/bin/env python3
import base64, sys
print("ARM64_READY", flush=True)
for packet in sys.stdin.buffer:
    if packet == b'QUIT\\n':
        break
    key, digest, body = packet.split(b' ', 2)
    sys.stdout.buffer.write(b' '.join((key, digest, base64.b64encode(body))) + b'\\n')
    sys.stdout.buffer.flush()
""")
        fake.chmod(0o700)
        assert control(folder, "status") == "stopped"
        try:
            with ThreadPoolExecutor(2) as pool:
                clients = list(pool.map(SharedPreview, [folder, folder]))
                assert sum(c.status.startswith("started") for c in clients) == 1
                assert all(c.status.endswith(control(folder, "status")) for c in clients)
                requests = [{"payload": [i, 1] + [0] * 21} for i in (0, 1)]
                results = list(pool.map(lambda c, r: c.plan(r), clients, requests))
                assert [x[:1] for x in results] == [b"0", b"1"]
            with pytest.raises(RuntimeError, match="Expected group"):
                clients[0].plan({"payload": []})
            assert clients[1].plan(requests[1]) == results[1]
        finally:
            control(folder, "stop")
        assert control(folder, "status") == "stopped"


def test_gap_matches_exhaustive_search():
    rng = np.random.default_rng(97)
    for frames in (1, 13, 514):
        c = rng.normal(size=(frames, 2, 8, 3))
        t = np.arange(20) / 20
        points = c[:, :, :-1, None] + np.diff(c, axis=2)[:, :, :, None] * t[:, None]
        points = np.concatenate((points.reshape(frames, 2, -1, 3), c[:, :, -1:]), axis=2)
        expected = min(cdist(a, b).min() for a, b in points)
        assert _trajectory_gap(c) == pytest.approx(expected, abs=1e-12, rel=0)
    assert _trajectory_gap(np.zeros((2, 2, 8, 3))) == 0.
