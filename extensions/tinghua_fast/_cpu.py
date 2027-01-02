"""Host double-precision TPS evaluator. Contract arrays are C-contiguous."""

import atexit
import ctypes as ct
from pathlib import Path
from threading import Lock

import numpy as np

_lib = ct.CDLL(str(Path(__file__).resolve().with_name("transport.dll")))
_ptr, _int = ct.c_void_p, ct.c_int
_lib.create.argtypes = [_int]
_lib.create.restype = _ptr
_lib.dispose.argtypes = [_ptr]
_lib.dispose.restype = None
_lib.evaluate.argtypes = [_ptr] * 6 + [_int] * 4
_lib.evaluate.restype = None
_pool = None
_lock = Lock()


@atexit.register
def _close():
    global _pool
    with _lock:
        if _pool is not None:
            _lib.dispose(_pool)
            _pool = None


def _call(xy, slot, nodes, params, count, threads, grain):
    global _pool
    n = len(xy)
    if (
        xy.dtype != np.float64
        or slot.dtype != np.int32
        or nodes.dtype != np.float64
        or params.dtype != np.complex128
        or xy.shape != (n, 2)
        or slot.shape != (n,)
        or params.shape != (len(params), 4)
        or nodes.shape != (len(params) * (count + 3), 4)
        or any(not a.flags.c_contiguous for a in (xy, slot, nodes, params))
    ):
        raise ValueError("invalid TPS buffer layout")
    if (
        count < 1
        or count > 2147483644
        or n > 2147000000
        or (n and (slot.min() < 0 or slot.max() >= len(params)))
    ):
        raise ValueError("invalid TPS bounds")
    out = np.empty((n, 2), dtype=np.float64)
    with _lock:
        if _pool is None:
            _pool = _lib.create(31)
            if not _pool:
                raise OSError("cannot create private Windows worker pool")
        _lib.evaluate(
            _pool,
            xy.ctypes.data,
            slot.ctypes.data,
            nodes.ctypes.data,
            params.ctypes.data,
            out.ctypes.data,
            n,
            count,
            threads,
            grain,
        )
    return out


def run(xy, slot, nodes, params, count):
    count = int(count)
    # Keep enough tickets to balance the unequal core speeds.
    n = len(xy)
    grain = 256 if n >= 65000 else 128
    threads = min(32, 1 + n * count // 12500, (n + grain - 1) // grain)
    return _call(xy, slot, nodes, params, count, max(1, threads), grain)
