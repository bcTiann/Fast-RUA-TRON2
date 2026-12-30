"""Offline checks. No robot, live camera or SAM3 server required."""
from dataclasses import replace
import base64
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from rua_harness.real.tron2 import fast_snapshot as wire
from rua_harness.real.tron2.bridge import _snapshot_archive
from rua_harness.real.tron2.live import _decode_capture
from rua_harness.real.tron2.snapshot import load_snapshot
from rua_harness.vision.sam3_client import Sam3Client, Sam3Error, image_id
from test_tron2_wrist_capture import _capture_packet


@pytest.fixture
def codec(monkeypatch):
    monkeypatch.setenv("FAST_RUA_TRON2_FAST_RGBD", "1")
    if not wire.available():
        pytest.skip("system libzstd not present")
    return wire


@pytest.mark.parametrize("wrists", ((), ("left_wrist",), ("right_wrist",), ("left_wrist", "right_wrist")))
def test_wire_is_lossless(tmp_path, codec, wrists):
    cal, pkt, _ = _capture_packet()
    pkt["wrist_depth"] = {k: pkt["wrist_depth"][k] for k in wrists}
    original = _decode_capture(cal, pkt, 30.)
    rng = np.random.default_rng(0)
    for k, frame in original.items():
        original[k] = replace(frame, rgb=rng.integers(0, 256, size=frame.rgb.shape, dtype=np.uint8))
    original["head"].depth[1, 2] = np.nextafter(np.float32(.14), np.float32(.15))
    table = {"table_fit_ns": 42, "table_error": "absent"}
    with ZipFile(BytesIO(_snapshot_archive(cal, original, table))) as old:
        names = sorted(old.namelist())
        meta = json.loads(old.read("snapshot.json"))
    with ZipFile(BytesIO(codec.encode(cal, original, table))) as new:
        saved, pngs = codec.restore(new, cal, tmp_path)
    assert meta == saved == json.loads((tmp_path / "snapshot.json").read_bytes())
    assert sorted(p.name for p in tmp_path.iterdir()) == names
    result = load_snapshot(cal, tmp_path)
    for k, frame in result.items():
        assert (tmp_path / (k + ".png")).read_bytes() == pngs[k]
        assert frame.rgb.tobytes() == original[k].rgb.tobytes()
        if original[k].depth is not None:
            assert frame.depth.dtype == original[k].depth.dtype
            assert frame.depth.tobytes() == original[k].depth.tobytes()
        else:
            assert frame.depth is None
        if k in wrists:
            assert frame.native_depth.depth_mm.tobytes() == original[k].native_depth.depth_mm.tobytes()


@pytest.mark.parametrize("fault", ["size", "dtype", "version", "file", "truncated", "overflow"])
def test_reject_invalid_wire(tmp_path, codec, fault):
    cal, pkt, _ = _capture_packet()
    with ZipFile(BytesIO(codec.encode(cal, _decode_capture(cal, pkt, 30.), {}))) as z:
        files = {name: z.read(name) for name in z.namelist()}
    meta = json.loads(files["snapshot.json"])
    if fault in ("size", "overflow"):
        meta["cameras"]["left_wrist"]["native_depth"]["size"] = [1, 2 if fault == "size" else 10**12]
    if fault == "dtype":
        meta["_wire"]["types"]["head.png"] = "|O"
    if fault == "version":
        meta["_wire"]["format"] = "v0"
    if fault == "file":
        files["../unexpected"] = files.pop("head_depth.npz.zst")
    if fault == "truncated":
        files["head.png.zst"] = files["head.png.zst"][:-1]
    files["snapshot.json"] = json.dumps(meta).encode()
    data = BytesIO()
    with ZipFile(data, "w") as z:
        for name, value in files.items():
            z.writestr(name, value)
    with ZipFile(data) as z, pytest.raises(ValueError):
        codec.restore(z, cal, tmp_path)


def test_fallback_settings(monkeypatch):
    monkeypatch.setenv("FAST_RUA_TRON2_FAST_RGBD", "0")
    monkeypatch.setenv("FAST_RUA_TRON2_SAM_PNG", "0")
    assert not wire.available() and not wire.use_png()
    monkeypatch.setenv("FAST_RUA_TRON2_FAST_RGBD", "1")
    monkeypatch.setattr(wire, "_library", lambda: None)
    assert not wire.available()


def test_sam_png_cache_and_identity(monkeypatch):
    rgb = np.zeros((18, 20, 3), np.uint8)
    rgb[:, :, 2] = 128
    f = BytesIO()
    Image.fromarray(rgb).save(f, "PNG")
    png = f.getvalue()
    sent = []
    def post(path, body):
        assert path == "/image"
        sent.append(body)
        if "png_b64" in body:
            pixels = np.asarray(Image.open(BytesIO(base64.b64decode(body["png_b64"]))))
        else:
            pixels = np.frombuffer(base64.b64decode(body["rgb_b64"]), np.uint8).reshape(*body["shape"], 3)
        return 200, {"image_id": image_id(pixels)}

    with Sam3Client(remember=1) as sam:
        monkeypatch.setattr(sam, "_post", post)
        sam.bind_snapshot_pngs([(rgb, png)])
        assert sam.upload(rgb.copy()) == sam.upload(rgb) == image_id(rgb)
        assert len(sent) == 1 and "png_b64" in sent[-1]
        assert sam.upload(rgb + 1) == image_id(rgb + 1) and "rgb_b64" in sent[-1]
        sam.bind_snapshot_pngs([])
        assert sam.upload(rgb) == image_id(rgb) and "rgb_b64" in sent[-1]
        sam.bind_snapshot_pngs([(rgb + 2, png)])
        with pytest.raises(Sam3Error, match="expected"):
            sam.upload(rgb + 2)
        assert not sam._has(image_id(rgb + 2))
        sam.bind_snapshot_pngs([(rgb + 3, b"a" * rgb.nbytes)])
        assert sam.upload(rgb + 3) == image_id(rgb + 3) and "rgb_b64" in sent[-1]
