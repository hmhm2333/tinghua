"""Optional locally built Windows backends. No shared library is loaded until requested."""

import numpy as np

from tinghua.motion.poses import _parts, _readout


def cpu(*args):
    from ._cpu import run

    return run(*args)


def opencl(*args):
    from ._opencl import run

    return run(*args)


def grouped(keys, xy, width, offsets, query):
    k, p, w, a, q, back, j, u, s = _parts(keys, xy, width, offsets, query)
    if len(k) > 32:
        raise ValueError("the native backend supports at most 32 key drawings")
    if p.shape[1] > 46340:
        raise ValueError("native point pair index overflow")
    from . import _joints as lib

    z = np.ascontiguousarray(p[..., 0] + 1j * p[..., 1])
    t = (k - k[0]) / np.ptp(k)
    pred, known, turn, path = lib._scaffold(z, t, q, k, a)
    if not known.all():
        lib._extend(z, t, q, k, a, pred, known, turn, path)
    pred[np.searchsorted(q, k)] = z
    if not np.isfinite(pred).all():
        raise FloatingPointError("non-finite native reconstruction")
    return _readout(k, p, w, q, back, j, s, pred)
