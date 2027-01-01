"""Rebind drawn marks to observed carrier strips, retaining the original key drawings."""
from collections import defaultdict

import numpy as np

from tinghua.topology import NeedsDrawing
from .stroke import _kernel, _slopes
from .surface import StrokeSurface


def _dot(a, b):
    return (a*b).sum(axis=-1)


def _turn(n):
    return np.stack((n[..., 1], -n[..., 0]), axis=-1)


def _fit(x, spine, section, knots):
    """Invert each key's bilinear strip locally. Prefer the nearest spine branch."""
    a = spine[:, None, :-1]
    d = spine[:, None, 1:] - a
    r = section[:, None, :-1]
    dr = section[:, None, 1:] - r
    rel = x[:, :, None] - a
    # Solve cross(rel - t*d, r + t*dr) == 0. Only accept forward cells.
    c = _dot(rel, _turn(r))
    b = _dot(rel, _turn(dr)) - _dot(d, _turn(r))
    h = -_dot(d, _turn(dr))
    disc = b*b - 4*h*c
    den = -b + np.sqrt(np.maximum(0., disc))
    t = np.divide(2*c, den, out=np.zeros_like(c), where=den != 0)
    # The conjugate expression avoids losing a root at a tight outside corner.
    np.divide(-b - np.sqrt(np.maximum(0., disc)), 2*h, out=t, where=(b > 0) & (h != 0))
    valid = (disc >= 0) & (t >= 0) & (t <= 1) & (b + 2*h*t < 0)
    foot = np.clip(_dot(rel, d)/_dot(d, d), 0., 1.)
    t = np.where(valid, t, foot)
    rem = rel - t[..., None]*d
    dist = _dot(rem, rem)
    # A point beyond a cap may have no inverse. Keep its overhang in the local frame.
    best = np.argmin(dist, axis=2)
    ii, jj = np.indices(best.shape)
    f = t[ii, jj, best]
    v = section[ii, best]*(1-f[..., None]) + section[ii, best+1]*f[..., None]
    diff = rem[ii, jj, best]
    side = np.clip(_dot(v, diff)/_dot(v, v), -1., 1.)
    normal = v/np.linalg.norm(v, axis=-1, keepdims=True)
    extra = diff - side[..., None]*v
    u = knots[best]+f*(knots[best+1]-knots[best])
    return np.stack([u, side, _dot(extra, _turn(normal)), _dot(extra, normal)], axis=-1)


def _between(keys, path, count):
    slope = _slopes(keys, path)
    rows = np.arange(count)
    j = np.clip(np.searchsorted(keys, rows, "right")-1, 0, len(keys)-2)
    h = (keys[j+1]-keys[j])[:, None, None]
    u = (rows-keys[j])[:, None, None]/h
    v = 1-u
    return (path[j] + u*u*(3-2*u)*(path[j+1]-path[j])
            + h*u*v*(v*slope[j]-u*slope[j+1]))


def transport(points, spans, offsets, ids, key_rows, parents, *, device="cpu"):
    """Return a new point array and keyed (u,v,tangent overhang,normal overhang) records.

    The inputs are the motion take's aligned buffers. Only child samples on key rows
    are read for fitting. All other child samples are replaced. One carrier layer.
    """
    if device not in ("cpu", "gpu"):
        raise ValueError("device must be cpu or gpu")
    keys = np.asarray(key_rows)
    p = np.ascontiguousarray(points, dtype=float)
    n = len(p)
    if (keys.ndim != 1 or keys.dtype.kind not in "iu" or len(keys) < 2
            or keys[0] != 0 or keys[-1] != n-1 or np.any(keys[1:] <= keys[:-1])):
        raise ValueError("use increasing key rows including first and last")
    if (p.ndim != 3 or p.shape[2] != 2 or spans.shape != p.shape[:2]
            or len(offsets) != len(ids)+1 or offsets[0] != 0 or offsets[-1] != p.shape[1]
            or np.any(np.diff(offsets) < 2) or len(set(ids)) != len(ids)):
        raise ValueError("inconsistent stroke buffers")
    if not parents or set(parents) & set(parents.values()):
        raise ValueError("assign decorations to independent carriers")
    by_id = {s: slice(a, b) for s, a, b in zip(ids, offsets, offsets[1:])}
    groups = defaultdict(list)
    for child, parent in parents.items():
        if parent not in by_id or child not in by_id:
            raise NeedsDrawing(f"unknown decoration or carrier {child} / {parent}")
        groups[parent].append(child)

    section = np.zeros_like(p)
    charts, columns, cells = [], [], []
    records = {}
    for parent, names in groups.items():
        sl = by_id[parent]
        if not np.all(np.isfinite(spans[:, sl]) & (spans[:, sl] > 0)):
            raise ValueError("positive finite carrier spans required")
        surf = StrokeSurface(parent, p[:, sl], spans[:, sl], 0)
        knots, r = surf._basis()
        section[:, sl] = r
        idx = np.concatenate([np.arange(by_id[s].start, by_id[s].stop) for s in names])
        coords = _fit(p[keys[:, None], idx], surf.center[keys], r[keys], knots)
        at = 0
        for name in names:
            length = by_id[name].stop - by_id[name].start
            records[name] = coords[:, at:at+length]
            at += length
        chart = _between(keys, coords, n)
        u = chart[..., 0]
        j = np.searchsorted(knots, u, "right").clip(1, len(knots)-1)-1
        chart[..., 0] = (u-knots[j])/(knots[j+1]-knots[j])
        charts.append(chart)
        cells.append(j+sl.start)
        columns.append(idx)

    idx = np.concatenate(columns)
    chart = np.ascontiguousarray(np.concatenate(charts, axis=1))
    left = np.ascontiguousarray(np.concatenate(cells, axis=1), dtype=np.int32)
    if device == "gpu":
        xy = np.empty((n, len(idx), 2))
        _kernel("texture").run(xy, [p, section, left, chart], (len(idx), n, p.shape[1], 0))
    else:
        row = np.arange(n)[:, None]
        f, v, along, across = np.moveaxis(chart[..., None], 2, 0)
        centre = (1-f)*p[row, left] + f*p[row, left+1]
        r = (1-f)*section[row, left] + f*section[row, left+1]
        normal = r/np.linalg.norm(r, axis=-1, keepdims=True)
        xy = centre + v*r + along*_turn(normal) + across*normal
    if not np.isfinite(xy).all() or not np.allclose(
            xy[keys], p[keys[:, None], idx], rtol=0, atol=1.e-8):
        raise NeedsDrawing("material path does not reproduce original samples")
    out = p.copy()
    out[:, idx] = xy
    out[keys] = p[keys]
    return out, records


class DecoratedTake:
    """A readout of an observed take. The original motion and brushes stay intact."""

    def __init__(self, take, parents, *, device):
        self.source = take
        self.query = take.query
        self.ids = take.ids
        self.offsets = take.offsets
        self.parents = dict(parents)
        self.points, self.charts = transport(
            take.points, take.spans, take.offsets, take.ids,
            take.keys - take.keys[0], self.parents, device=device,
        )

    def draw(self, i):
        return self.source._draw_points(i, self.points)
