"""One isolated bounce, same normal and exposure times per batch.
Analytic least squares on every possible split, including knot optima.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(32)
def _maps(times):
    k = np.array(times)
    p = np.vander(k, 3)
    maps = []
    bounds = []
    for j in range(1, len(k) - 2):
        post = (k > k[j]).astype(float)
        M = np.column_stack([p, post, k * post])
        maps.append(np.linalg.pinv(M))
        bounds.append((k[j], k[j + 1]))
    for v in k[1:-1]:
        A = np.linalg.pinv(np.column_stack([p, np.maximum(k - v, 0)]))
        maps.append(np.vstack([A[:3], -v * A[3], A[3]]))
        bounds.append((v, v))
    return np.stack(maps), np.asarray(bounds)


@lru_cache(1)
def _engine():
    from tinghua._opencl import _Engine

    return _Engine(str(Path(__file__).with_name("single_hit.cl").resolve()))


def fit(keys, heights, *, device):
    """Return t, quadratic coefficients, jump intercept and slope, squared error.
    Rows without a physically admissible minimum have infinite error and NaN parameters.
    """
    k = np.ascontiguousarray(keys, dtype="d")
    y = np.ascontiguousarray(heights, dtype="d")
    if (
        k.ndim != 1
        or len(k) < 6
        or y.ndim != 2
        or not len(y)
        or y.shape[1] != len(k)
        or (np.diff(k) <= 0).any()
        or not np.isfinite(k).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected six or more shared times and finite coordinate series")
    maps, bounds = _maps(tuple(k))
    out = np.full((len(y), 7), np.nan)
    if device == "gpu":
        _engine().run(out, [k, y, maps, bounds], (len(y), 1, len(k), len(maps)))
        return out
    if device != "cpu":
        raise ValueError("explicit cpu or gpu")
    out[:, -1] = np.inf
    for A, (a, b) in zip(maps, bounds):
        r = y @ A.T
        g, s, c, v, j = r.T
        t = np.divide(-v, j, out=np.full_like(j, -1.0), where=j != 0.0)
        before = 2 * g * t + s
        ok = (
            (g > 0) & (j < 0) & (t >= a - 1.0e-10) & (t <= b + 1.0e-10) & (before > 0) & (before + j < 0)
        )
        i = np.flatnonzero(ok)
        if not len(i):
            continue
        z = r[i, :3] @ np.vander(k, 3).T + j[i, None] * np.maximum(0.0, k - t[i, None])
        e = ((z - y[i]) ** 2).sum(axis=1)
        better = e < out[i, -1]
        out[i[better]] = np.column_stack([t[i], r[i], e])[better]
    return out


def height(rows, q):
    if not np.isfinite(rows).all():
        raise ValueError("a path has no admissible bounce")
    return rows[:, 1:4] @ np.vander(q, 3).T + rows[:, 5, None] * np.maximum(0.0, q - rows[:, 0, None])
