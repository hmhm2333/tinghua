"""Stroke-local geometry, exposure clocks and directed material attachments."""
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from tinghua.topology import NeedsDrawing


# Internal names come from the finite set of packaged kernels.
# A mixed take can dispatch more than four on every exposure.
@cache
def _kernel(name):
    from tinghua._opencl import _Engine

    return _Engine("motion/" + name + ".cl")


def _slopes(k, x):
    """Shape-preserving cubic tangents on the nonuniform exposure grid."""
    h = np.diff(k).reshape((-1,) + (1,) * (x.ndim - 1))
    d = np.diff(x, axis=0) / h
    if len(k) == 2:
        return np.repeat(d, 2, axis=0)
    m = np.zeros_like(x)
    a, b = d[:-1], d[1:]
    u, v = 2*h[1:] + h[:-1], 2*h[:-1] + h[1:]
    np.divide((u+v)*a*b, u*b+v*a, out=m[1:-1], where=a*b > 0)
    for i, j in ((0, 1), (-1, -2)):
        z = ((2*h[i]+h[j])*d[i]-h[i]*d[j])/(h[i]+h[j])
        m[i] = np.where(z*d[i] <= 0, 0, np.sign(z)*np.minimum(abs(z), 3*abs(d[i])))
    return m


def _interpolate(take, spans, rates, strength, gpu):
    k, q, cuts = take.keys, take.query, take.offsets
    xy = take.input["xy"]
    n, count = xy.shape[1], len(take.ids)
    # Two double4 records per knot: point/section and incoming length/heading.
    data = np.zeros((len(k), 2, n, 4))
    data[:, 0, :, :2] = xy
    data[:, 0, :, 2] = spans
    d = np.diff(xy, axis=1, prepend=xy[:, :1])
    d[:, cuts[:-1]] = 0
    data[:, 1, :, 0] = np.linalg.norm(d, axis=-1)
    data[:, 1, :, 1] = np.unwrap(np.arctan2(d[..., 1], d[..., 0]), axis=0)
    slopes = _slopes(k, data)
    j = (np.searchsorted(k, q, "right")-1).clip(0, len(k)-2).astype(np.int32)
    h = k[j+1]-k[j]
    f = (q-k[j])/h
    clock = np.empty((len(q), count, 4))
    clock[..., 0], clock[..., 1] = f[:, None], h[:, None]
    clock[..., 2], clock[..., 3] = rates[j], rates[j+1]
    if gpu:
        out = np.empty((len(q), n, 4))
        _kernel("stroke").run(out, [data, slopes, cuts.astype(np.int32), j, clock, strength],
                              (count, len(q), n, 0))
        p, w = out[..., :2].copy(), out[..., 2].copy()
    else:
        p = np.empty((len(q), n, 2))
        w = np.empty((len(q), n))
        for s, (a, b) in enumerate(zip(cuts, cuts[1:])):
            u = f*f*(3-2*f)+f*(1-f)*((1-f)*rates[j, s]-f*rates[j+1, s])
            u = u[:, None, None, None]
            v = 1-u
            x, y = data[j, :, a:b], data[j+1, :, a:b]
            z = x+u*u*(3-2*u)*(y-x)+h[:, None, None, None]*u*v*(
                v*slopes[j, :, a:b]-u*slopes[j+1, :, a:b])
            base, edge = z[:, 0, :, :2], z[:, 1]
            w[:, a:b] = z[:, 0, :, 2]
            delta = edge[..., :1]*np.stack([np.cos(edge[..., 1]), np.sin(edge[..., 1])], -1)
            local = delta.cumsum(axis=1)
            p[:, a:b] = base+strength[s]*(local-base+(base-local).mean(axis=1, keepdims=True))
    p[k-k[0]], w[k-k[0]] = xy, spans
    return p, w


@dataclass(frozen=True)
class Attachment:
    """Bind a child end to a parent material coordinate or keyed sliding path.

    u is measured along the parent's first drawing. A pair of equal u values
    stays on the same material point. An explicit offset is in paper units.
    """
    child: str
    parent: str
    u: float | dict[int, float]
    radius: float
    end: int = 0
    offset: tuple[float, float] = (0., 0.)
    active: tuple[int, int] | None = None


def _attachments(take, points, pins, gpu):
    q, k, cut = take.query, take.keys, take.offsets
    index = {name:i for i, name in enumerate(take.ids)}
    n = points.shape[1]
    tasks = {}
    log = []
    for pin in pins:
        if pin.child not in index or pin.parent not in index or pin.child == pin.parent:
            raise ValueError("attachment requires two different active stroke IDs")
        if pin.end not in (0, -1) or not np.isfinite(pin.radius) or pin.radius <= 0:
            raise ValueError("attach the first or last knot with a positive radius")
        first, last = pin.active if pin.active is not None else (q[0], q[-1])
        if first not in q or last not in q or first>last:
            raise ValueError("invalid attachment interval")
        if isinstance(pin.u, dict):
            times = sorted(pin.u)
            if not times or times[0] != first or times[-1] != last or any(t not in q for t in times):
                raise ValueError("sliding path must span the active interval")
            u = np.interp(q, times, [pin.u[t] for t in times])
        else:
            u = np.full(len(q), pin.u, float)
        if not np.isfinite(u).all() or np.any((u<0)|(u>1)):
            raise ValueError("material coordinate must be in [0,1]")
        shift = np.asarray(pin.offset, float)
        if shift.shape != (2,) or not np.isfinite(shift).all():
            raise ValueError("expected a finite 2D offset")
        a, b = cut[index[pin.parent]:index[pin.parent]+2]
        path = points[0, a:b]
        arc = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        arc /= arc[-1]
        j = np.searchsorted(arc, u, "right").clip(1, len(arc)-1)-1
        frac = (u-arc[j])/(arc[j+1]-arc[j])
        lo, hi = cut[index[pin.child]:index[pin.child]+2]
        start, stop, step = (lo, hi, 1) if pin.end == 0 else (hi-1, lo-1, -1)
        for t in np.flatnonzero((q >= first)&(q <= last)&~np.isin(q, k)):
            key = (t, pin.child)
            if key in tasks:
                raise ValueError("overlapping attachments on a child stroke")
            tasks[key] = ((t, pin.parent), (start+t*n, stop+t*n, a+j[t]+t*n, step),
                          (frac[t], *shift, pin.radius))
    # Resolve parent chains before children. Dependencies only apply while active.
    while tasks:
        ready = [key for key, (parent, _, _) in tasks.items() if parent not in tasks]
        if not ready:
            raise ValueError("cyclic attachments")
        batch = [tasks.pop(key) for key in ready]
        ref = np.array([r for _, r, _ in batch], np.int32)
        params = np.array([p for _, _, p in batch], float)
        flat = points.reshape(-1, 2)
        x, _, z, _ = ref.T
        target = flat[z]+params[:, :1]*(flat[z+1]-flat[z])+params[:, 1:3]
        delta = target-flat[x]
        if gpu:
            out = points.copy()
            _kernel("attach").run(out, [points, ref, params], (len(batch), 1, 0, 0))
            points[:] = out
        else:
            for (i, j, _, step), amount, radius in zip(ref, delta, params[:, 3]):
                ix = np.arange(i, j, step)
                d = np.linalg.norm(np.diff(flat[ix], axis=0), axis=1)
                u = np.minimum(1, np.r_[0., d.cumsum()]/radius)
                flat[ix] += (1-u*u*(3-2*u))[:, None]*amount
        for (t, name), before, after in zip(ready, np.linalg.norm(delta, axis=1),
                                         np.linalg.norm(target-flat[x], axis=1)):
            log.append((int(q[t]), name, float(before), float(after)))
    return log

def _strip(points, w, cuts, gpu):
    t, n = w.shape
    out = np.zeros((t, n, 4))
    if gpu:
        _kernel("strip").run(out, [points, w, cuts.astype(np.int32)], (len(cuts)-1, t, n, 0))
    else:
        def cross(a, b):
            return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
        for a, b in zip(cuts, cuts[1:]):
            d = np.diff(points[:, a:b], axis=1)
            tangent = d/np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1.e-20)
            mid = tangent[:, 1:]+tangent[:, :-1]
            mid /= np.maximum(np.linalg.norm(mid, axis=-1, keepdims=True), 1.e-20)
            tangent = np.concatenate((tangent[:, :1], mid, tangent[:, -1:]), axis=1)
            v = np.stack([-tangent[..., 1], tangent[..., 0]], axis=-1)
            left, right = cross(d, v[:, :-1]), cross(d, v[:, 1:])
            c = abs(cross(v[:, :-1], v[:, 1:]))
            u, z = w[:, a:b-1], w[:, a+1:b]
            row = out[:, a:b-1]
            row[..., 0] = np.minimum(u*(left-z*c), z*(right-u*c))
            row[..., 1] = np.minimum(u, .98*right/np.maximum(c, 1.e-30))
            row[..., 2] = np.minimum(z, .98*left/np.maximum(c, 1.e-30))
            row[..., 3] = np.minimum(left, right)
    valid = np.ones(n, bool)
    valid[cuts[1:]-1] = False
    invalid = (out[..., 3] <= 1.e-10)&valid
    if invalid.any():
        f, i = np.argwhere(invalid)[0]
        raise NeedsDrawing(f"collapsed or reversed stroke at exposure offset {f}, point {i}")
    return out, (out[..., 0] <= 0)&valid


def _maintain(p, w, offsets, keys, gpu, repair):
    """Audit cells and optionally limit non-key transverse spans in place."""
    stats, bad = _strip(p, w, offsets, gpu)
    if repair and bad.any():
        active = bad.copy()
        active[keys] = False
        f, i = np.where(active)
        # Both adjacent cells can cap the same cross-section. Keep the tighter bound.
        np.minimum.at(w, (f, i), stats[f, i, 1])
        np.minimum.at(w, (f, i+1), stats[f, i, 2])
        _, remaining = _strip(p, w, offsets, gpu)
    else:
        remaining = bad
    return stats, bad, remaining


@dataclass(frozen=True)
class StrokeMotion:
    """Blend point and intrinsic edge motion, then constrain and audit the strips."""
    strength: float = 0.0
    shapes: dict[str, float] = field(default_factory=dict)
    rates: dict[str, dict[int, float]] = field(default_factory=dict)
    attachments: tuple[Attachment, ...] = ()
    repair: bool = True
    device: str = "cpu"

    def solve(self, take, spans):
        if self.device not in ("cpu", "gpu"):
            raise ValueError("device must be cpu or gpu")
        gpu = self.device == "gpu"
        ids, k = take.ids, take.keys
        if (set(self.rates)|set(self.shapes))-set(ids):
            raise ValueError("unknown motion stroke")
        strength = np.array([self.shapes.get(s, self.strength) for s in ids], float)
        rates = np.ones((len(k), len(ids)))
        for i, s in enumerate(ids):
            for t, value in self.rates.get(s, {}).items():
                if t not in k:
                    raise ValueError("clock rates are specified at drawing times")
                rates[np.searchsorted(k, t), i] = value
        if not np.all((strength >= 0)&(strength <= 1)) or not np.all((rates >= 0)&(rates <= 2)):
            raise ValueError("shape strength in [0,1], clock rate in [0,2]")
        p, w = _interpolate(take, spans, rates, strength, gpu)
        take.contacts = _attachments(take, p, self.attachments, gpu)
        stats, bad, remaining = _maintain(p, w, take.offsets, k-k[0], gpu, self.repair)
        take.folds = []
        for t, i in np.argwhere(bad):
            s = np.searchsorted(take.offsets, i, "right")-1
            take.folds.append((int(take.query[t]), ids[s], int(i-take.offsets[s]),
                               float(stats[t, i, 0]), bool(not remaining[t, i])))
        return p, w
