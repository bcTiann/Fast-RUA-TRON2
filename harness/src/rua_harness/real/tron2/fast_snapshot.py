"""Lossless TRON2 wire encoding. Disk snapshots keep their PNG/NPZ schema."""
from __future__ import annotations

import ctypes as ct
from ctypes.util import find_library
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
import json
import os
from zipfile import ZipFile, ZIP_STORED

import cv2
import numpy as np

from .snapshot import _NAMES, _WRIST_DEPTH_FRAMES, _snapshot_metadata

HEADER = 'X-TRON2-Snapshot'
FORMAT = 'zstd-rgbd-v1'
# Input dimensions originate in the calibrated camera configuration or the
# sensor's native depth record. Bound allocations even on malformed input.
_MAX_DIM = 4096
_MAX_PIXELS = 4096 * 2160
_MAX_BYTES = 96 * 1024 * 1024


@lru_cache(maxsize=1)
def _library():
    lib = find_library('zstd')
    if not lib and os.path.isfile('/opt/homebrew/lib/libzstd.dylib'):
        lib = '/opt/homebrew/lib/libzstd.dylib'
    if not lib:
        return None
    try:
        z = ct.CDLL(lib)
        ptr, size = ct.c_void_p, ct.c_size_t
        for name, args in (
            ('compressBound', (size,)), ('compress', (ptr, size, ptr, size, ct.c_int)),
            ('decompress', (ptr, size, ptr, size)), ('isError', (size,)),
        ):
            f = getattr(z, 'ZSTD_' + name)
            f.restype = ct.c_uint if name == 'isError' else size
            f.argtypes = args
        return z
    except (OSError, AttributeError):
        return None


def available():
    return os.getenv('FAST_RUA_TRON2_FAST_RGBD', '1') != '0' and _library() is not None


def _checked_shape(wh):
    if (len(wh) != 2 or any(type(v) is not int or not 0 < v <= _MAX_DIM for v in wh)
            or wh[0] * wh[1] > _MAX_PIXELS):
        raise ValueError("Invalid snapshot dimensions")
    return wh[1], wh[0]


def _compress(a):
    z = _library()
    if a.ndim == 3:
        # Subtract green, then predict from the preceding column modulo 256.
        y = a.copy(order='C')
        np.subtract(a[:, :, 0], a[:, :, 1], out=y[:, :, 0])
        np.subtract(a[:, :, 2], a[:, :, 1], out=y[:, :, 2])
        buf = np.empty_like(y)
        buf[:, 0] = y[:, 0]
        np.subtract(y[:, 1:], y[:, :-1], out=buf[:, 1:])
    else:
        # Split numeric byte planes. Never quantize float32 metres or uint16 mm.
        buf = np.ascontiguousarray(a).view(np.uint8).reshape(-1, a.itemsize).T.copy()
    dest = ct.create_string_buffer(z.ZSTD_compressBound(buf.nbytes))
    n = z.ZSTD_compress(dest, len(dest), buf.ctypes.data, buf.nbytes, 1)
    if z.ZSTD_isError(n):
        raise ValueError("Snapshot compression failed")
    return dest[:n]


def _unpack(job):
    name, compressed, shape, dtype = job
    z = _library()
    y = np.empty(shape, dtype=dtype)
    n = z.ZSTD_decompress(y.ctypes.data, y.nbytes, compressed, len(compressed))
    if z.ZSTD_isError(n) or n != y.nbytes:
        raise ValueError("Incorrect decompressed size for " + name)
    if len(shape) == 3:
        np.add.accumulate(y, axis=1, dtype=np.uint8, out=y)
        np.add(y[:, :, 0], y[:, :, 1], out=y[:, :, 0])
        np.add(y[:, :, 2], y[:, :, 1], out=y[:, :, 2])
        return name, y
    return name, y.view(np.uint8).reshape(y.itemsize, -1).T.copy().view(dtype).reshape(shape)


def encode(calibration, frames, table_info, *, native_only=False):
    meta = _snapshot_metadata(calibration, frames, native_only=native_only)
    meta.update(table_info or {})
    arrays = {name + '.png': frames[name].rgb for name in _NAMES}
    arrays['head_depth.npz'] = frames['head'].depth
    for name in _WRIST_DEPTH_FRAMES:
        native = frames[name].native_depth
        if native is not None:
            arrays[name + '_depth.npz'] = native.depth_mm
    # The metadata captures byte order as well as type.
    meta['_wire'] = dict(format=FORMAT, types={n: a.dtype.str for n, a in arrays.items()})
    out = BytesIO()
    with ThreadPoolExecutor(max_workers=len(arrays)) as pool, ZipFile(out, 'w') as z:
        payloads = pool.map(_compress, arrays.values())
        z.writestr('snapshot.json', json.dumps(meta, allow_nan=False).encode())
        for name, data in zip(arrays, payloads, strict=True):
            z.writestr(name + '.zst', data)
    return out.getvalue()


def _persist(pair):
    name, a = pair
    if name.endswith('.png'):
        ok, b = cv2.imencode('.png', cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                             [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise ValueError('PNG encoding failed')
        return name, b.tobytes()
    stream = BytesIO()
    key = 'depth_m' if name == 'head_depth.npz' else 'depth_mm'
    np.savez_compressed(stream, **{key: a})
    return name, stream.getvalue()


def _jobs(archive, calibration):
    """Validate member names before reading. Only canonical filenames go to disk."""
    members = archive.infolist()
    if (not available() or not 5 <= len(members) <= 7 or
            any(x.compress_type != ZIP_STORED for x in members) or
            sum(x.file_size for x in members) > _MAX_BYTES or
            archive.getinfo('snapshot.json').file_size > 256 * 1024):
        raise ValueError("Unsupported or oversized RGB-D payload")
    meta = json.loads(archive.read('snapshot.json'))
    wire = meta.pop('_wire')
    if wire['format'] != FORMAT:
        raise ValueError("Unexpected RGB-D wire version")
    specs = {name+'.png': (_checked_shape(calibration.cameras[name].size)+(3,), 'u', 1) for name in _NAMES}
    specs['head_depth.npz'] = (specs['head.png'][0][:2], 'f', 4)
    for name in _WRIST_DEPTH_FRAMES:
        native = meta['cameras'][name].get('native_depth')
        if native is not None:
            specs[name+'_depth.npz'] = (_checked_shape(native['size']), 'u', 2)
    if (sorted(archive.namelist()) != sorted(['snapshot.json'] + [k+'.zst' for k in specs])
            or set(wire['types']) != set(specs)):
        raise ValueError("Inconsistent RGB-D members")
    jobs = []
    for name, (shape, kind, size) in specs.items():
        dtype = wire['types'][name]
        if dtype not in (('|u1',) if size == 1 else ('<'+kind+str(size), '>'+kind+str(size))):
            raise ValueError('Invalid RGB-D data type')
        jobs.append((name, archive.read(name+'.zst'), shape, np.dtype(dtype)))
    return meta, jobs


def restore(archive, calibration, staged):
    meta, jobs = _jobs(archive, calibration)
    (staged/'snapshot.json').write_text(json.dumps(meta, allow_nan=False), encoding='utf-8')
    pngs = {}
    def restore_one(job):
        return _persist(_unpack(job))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        for n, data in pool.map(restore_one, jobs):
            (staged/n).write_bytes(data)
            if n.endswith('.png'):
                pngs[n[:-4]] = data
    return meta, pngs



def use_png():
    return os.getenv('FAST_RUA_TRON2_SAM_PNG', '1') != '0'


def enabled(flag):
    return os.getenv("FAST_RUA_TRON2_" + flag, "1") != "0"


def _publish(staged, meta, arrays):
    (staged / "snapshot.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")
    pngs = {}
    with ThreadPoolExecutor(max_workers=len(arrays)) as pool:
        for name, data in pool.map(_persist, arrays.items()):
            (staged / name).write_bytes(data)
            if name.endswith(".png"):
                pngs[name[:-4]] = data
    return pngs


class SnapshotWriter:
    """One outstanding save. Overlap compression and I/O with wrist alignment."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot")

    def receive(self, archive, calibration, dest):
        from .snapshot import _frames
        meta, jobs = _jobs(archive, calibration)
        with ThreadPoolExecutor(max_workers=len(jobs)) as decoders:
            arrays = dict(decoders.map(_unpack, jobs))
        if enabled("ASYNC_SAVE"):
            # Both consumers only read the decoded arrays. Join before the caller publishes or reuses them.
            future = self.pool.submit(_publish, dest, meta, arrays)
            try:
                frames = _frames(calibration, meta, arrays=arrays)
            finally:
                pngs = future.result()
        else:
            pngs = _publish(dest, meta, arrays)
            frames = _frames(calibration, meta, arrays=arrays)
        return meta, frames, pngs

    def close(self):
        self.pool.shutdown(wait=True)
