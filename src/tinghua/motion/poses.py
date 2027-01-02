"""Solvers for corresponding points under an eased motion clock."""

import numpy as np

from . import _flexible as n
from . import _grouped as o
from ._arrays import validate


def _parts(keys, xy, width, offsets, query):
    k, p, w, a, q = validate(keys, xy, width, offsets, query)
    if len(k) < 4:
        raise ValueError("at least 4 observed poses required")
    grid, back = np.unique(np.r_[q, k], return_inverse=True)
    j = np.clip(np.searchsorted(k, grid, side="right") - 1, 0, len(k) - 2)
    u = (grid - k[j]) / (k[j + 1] - k[j])
    s = u * u * (3 - 2 * u)
    return k, p, w, a, grid, back[: len(q)], j, u, s


def _readout(k, p, w, grid, back, j, s, pred):
    idx = np.searchsorted(grid, k)
    xy = np.stack([pred.real, pred.imag], axis=-1)
    widths = w[j] + s[:, None] * (w[j + 1] - w[j])
    xy[idx] = p
    widths[idx] = w
    return xy[back], widths[back]


def flexible(keys, xy, width, offsets, query):
    """Try on mixtures of jointed elements and flexible drawing regions."""
    k, p, w, a, grid, back, j, u, s = _parts(keys, xy, width, offsets, query)
    z = p[..., 0] + 1j * p[..., 1]
    t = (k - k[0]) / np.ptp(k)
    model = n._mechanism(z, t, j, u, s)
    if not model[1].any():
        model = n._noisy(z, t, a, j, u, s, model)
    pred, direct = model[:2]
    if not direct.all():
        pred = n._fill(z, t, a, j, u, s, *model)
    return _readout(k, p, w, grid, back, j, s, pred)


def grouped(keys, xy, width, offsets, query):
    """Use inferred pivot relations where possible, then fill the free graph."""
    k, p, w, a, grid, back, j, u, s = _parts(keys, xy, width, offsets, query)
    z = p[..., 0] + 1j * p[..., 1]
    t = (k - k[0]) / np.ptp(k)
    pred, known, turn, path = o._scaffold(z, t, grid, k, a)
    if not known.all():
        o._extend(z, t, grid, k, a, pred, known, turn, path)
    return _readout(k, p, w, grid, back, j, s, pred)
