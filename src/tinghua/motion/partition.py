"""Partition editable stroke centre lines across a local change of layer."""
from dataclasses import replace

import numpy as np

from tinghua.topology import NeedsDrawing

from .passage import _device, _points, paper_distance
from .stroke import _kernel


def _cuts(seg, edges, device):
    if device == "gpu":
        z = np.empty((len(seg), len(edges)))
        _kernel("cuts").run(z, [seg, edges], (*z.shape, 0, 0))
        return z

    def det(a, b):
        return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]

    p, q = seg[:, None, 0], edges[None, :, 0]
    u, v = seg[:, None, 1]-p, edges[None, :, 1]-q
    den = det(u, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        t, s = det(q-p, v)/den, det(q-p, u)/den
    return np.where((den != 0) & (t > 0) & (t < 1) & (s >= 0) & (s <= 1), t, -1.)


def split_strokes(rows, rings, canvas, *, device="cpu"):
    """Return outside and inside runs in source order, using arc-length attributes.

    Split the source polyline, not the painted footprint. Assign pieces shorter
    than the native half-unit knot spacing to an adjacent run. Keep tangencies
    intact. The caller arranges the two groups around the occluder.
    """
    _device(device)
    rows = list(rows)
    if not rows:
        return [], []
    if any(r.until is not None or r.charge is not None or r.angle for r in rows):
        raise NeedsDrawing("partition requires complete, uncharged strokes without nib angles")
    rings = [_points(r, 2) for r in rings]
    if not rings or min(map(len, rings)) < 3:
        raise ValueError("expected closed patch rings")
    edges = np.concatenate([np.stack((r, np.roll(r, -1, 0)), 1) for r in rings])
    points = [np.array(r.mark.xy).reshape(-1, 2) for r in rows]
    seg = np.concatenate([np.stack((p[:-1], p[1:]), 1) for p in points])
    counts = [len(p)-1 for p in points]
    step = max(1, 524288//len(edges))
    params = [np.arange(len(seg), dtype=float)]
    for offset in range(0, len(seg), step):
        t = _cuts(seg[offset:offset+step], edges, device)
        i, j = np.nonzero(t > 0)
        params.append(offset+i+t[i, j])
    z = np.unique(np.concatenate([*params, [len(seg)]]))
    mid = (z[1:]+z[:-1])*.5
    idx = np.minimum(mid.astype(int), len(seg)-1)
    samples = seg[idx, 0]+(mid-idx)[:, None]*(seg[idx, 1]-seg[idx, 0])
    inside = paper_distance([samples], [rings], device=device)[0] >= 0
    result = ([], [])
    start = 0
    for row, p, count in zip(rows, points, counts):
        a, b = np.searchsorted(z, [start, start+count])
        side = inside[a:b]
        changes = np.flatnonzero(side[1:] != side[:-1])+1
        start += count
        if not len(changes):
            result[int(side[0])].append(row)
            continue
        arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        cuts = np.interp(z[a+changes]-z[a], np.arange(count+1), arc)
        bounds = [0.]
        front = bool(side[0])
        for cut in cuts:
            if cut-bounds[-1] >= .5:
                bounds.append(cut)
            elif len(bounds) == 1:
                front = not front
            else:
                bounds.pop()
        if len(bounds) > 1 and arc[-1]-bounds[-1] < .5:
            bounds.pop()
        if len(bounds) == 1:
            result[int(front)].append(row)
            continue
        bounds.append(arc[-1])
        for j, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            x = np.r_[lo, arc[(arc >= lo+.5) & (arc <= hi-.5)], hi]
            path = np.column_stack([np.interp(x, arc, col) for col in p.T])
            if np.any(np.linalg.norm(np.diff(path, axis=0), axis=1) < .5):
                raise NeedsDrawing(f"unrepresentable cut in {row.mark.id}")

            def curve(values):
                return tuple(np.interp(np.linspace(lo, hi, len(values)),
                                       np.linspace(0, arc[-1], len(values)), values).tolist())

            label = f"{row.mark.id}.cut{j}"
            if len(label) > 64:
                raise NeedsDrawing("shorten source identity to allow a unique split suffix")
            mark = replace(row.mark, xy=tuple(path.ravel().tolist()), w=curve(row.mark.w), p=curve(row.mark.p),
                           canvas=canvas, id=label)
            result[int(front) ^ (j % 2)].append(replace(row, mark=mark))
    names = [r.mark.id for group in result for r in group]
    if len(names) != len(set(names)):
        raise NeedsDrawing("split generated a duplicate mark identity")
    return result
