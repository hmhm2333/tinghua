"""Checks on double sheets. A local orientation test cannot rule out distant contacts."""

from dataclasses import dataclass

import numpy as np

from .stroke import _kernel


@dataclass(frozen=True)
class CornerReport:
    """Values: frame, layer, row, column, corner. Bounds: one per time interval."""

    values: np.ndarray
    lower: np.ndarray


def _triple(x, y, d):
    return np.einsum("...i,...i->...", np.cross(x, y), d)


def _mixed(x, y, d, u, v, e):
    return (_triple(u, y, d) + _triple(x, v, d) + _triple(x, y, e)) / 3


def _reference(p, periodic, orientation):
    if periodic:
        p = np.concatenate((p, p[:, :, :, :1]), axis=3)
    a, b, c, d = p[:, :, :-1, :-1], p[:, :, 1:, :-1], p[:, :, :-1, 1:], p[:, :, 1:, 1:]
    values = []
    bounds = []
    for x, y, z in (
        (c - a, b - a, a),
        (c - a, d - c, c),
        (d - b, b - a, b),
        (d - b, d - c, d),
    ):
        delta = (z[:, 1:] - z[:, :1]) * orientation
        j = _triple(x, y, delta)
        v = (x[:-1], y[:-1], delta[:-1])
        w = (x[1:], y[1:], delta[1:])
        low = np.minimum(
            np.minimum(j[1:], j[:-1]), np.minimum(_mixed(*v, *w), _mixed(*w, *v))
        )
        values.append(j)
        bounds.append(low.min(axis=(1, 2, 3)))
    return CornerReport(np.stack(values, -1), np.minimum.reduce(bounds))


def corner_check(track, *, device="cpu", orientation=1):
    """Positive when (column x row) points from layer 0 to 1; pass -1 for opposite winding.
    A nonpositive lower bound flags an interval for review, not a proven inversion.
    """
    if orientation not in (1, -1):
        raise ValueError("orientation must be +1 or -1")
    p = np.ascontiguousarray(track.positions, dtype=np.float64)
    if device == "cpu":
        return _reference(p, track.periodic, orientation)
    if device != "gpu":
        raise ValueError("expected cpu or gpu")
    f, _, r, c, _ = p.shape
    cols = c - 1 + int(track.periodic)
    out = np.empty((f, 2, r - 1, cols, 4, 2))
    _kernel("corners").run(
        out,
        [p, np.array([r * c, orientation], np.int32)],
        (8 * (r - 1) * cols, f, c, cols),
    )
    return CornerReport(out[..., 0].copy(), out[:-1, ..., 1].min(axis=(1, 2, 3, 4)))


def boundary(track):
    """Directed edges of the first layer's boundary including open sides only."""
    _, _, r, c, _ = track.positions.shape
    a = np.arange(c - 1 + int(track.periodic), dtype=np.int32)
    top = np.stack([a, (a + 1) % c], 1)
    edges = [top, top[:, ::-1] + (r - 1) * c]
    if not track.periodic:
        left = np.arange(r - 1, dtype=np.int32) * c
        side = np.stack([left + c, left], 1)
        edges.extend((side, side[:, ::-1] + c - 1))
    return np.vstack(edges)


def fixed_crossings(track, ids, *, frame=0, tolerance=1.0e-10):
    """Return disjoint, fully prescribed rim-edge pairs in contact (two layers)."""
    _, _, r, c, _ = track.positions.shape
    indices = np.asarray(ids)
    if (
        indices.ndim != 1
        or (
            indices.size
            and (
                indices.dtype.kind not in "iu"
                or (indices < 0).any()
                or (indices >= 2 * r * c).any()
            )
        )
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid fixed ids or tolerance")
    e = boundary(track)
    e = np.vstack((e, e + r * c))
    e = e[np.isin(e, indices).all(1)]
    i, j = np.triu_indices(len(e), 1)
    keep = ~(e[i, :, None] == e[j, None, :]).any((1, 2))
    i, j = i[keep], j[keep]
    p = track.positions[frame].reshape(-1, 3).astype(float)
    a, b = p[e[i]].transpose(1, 0, 2)
    c, d = p[e[j]].transpose(1, 0, 2)
    x, y = b - a, d - c
    z = c - a
    n = np.cross(x, y)

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    def point_distance(q, edge):
        den = dot(edge, edge)
        t = np.divide(dot(q, edge), den, out=np.zeros_like(den), where=den > 0)
        return np.linalg.norm(q - np.clip(t, 0, 1)[:, None] * edge, axis=1)

    dist = np.minimum.reduce(
        [
            point_distance(a - c, y),
            point_distance(b - c, y),
            point_distance(c - a, x),
            point_distance(d - a, x),
        ]
    )
    det = dot(n, n)
    s = dot(np.cross(z, y), n)
    t = dot(np.cross(z, x), n)
    inside = (det > 0) & (s >= 0) & (t >= 0) & (s <= det) & (t <= det)
    dist[inside] = np.minimum(
        dist[inside], abs(dot(z, n)[inside]) / np.sqrt(det[inside])
    )
    return np.stack([e[i], e[j]], axis=1)[dist <= tolerance]
