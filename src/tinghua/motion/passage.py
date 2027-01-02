"""Passage through moving openings in an observed 2D material chart."""

from dataclasses import dataclass
from math import copysign, sqrt

import numpy as np

from tinghua.topology import NeedsDrawing

from .material import _numbers
from .stroke import _kernel


def _points(x, rank):
    p = np.ascontiguousarray(x, dtype=np.float64)
    if p.ndim != rank or p.shape[-1] != 2 or not np.isfinite(p).all():
        raise ValueError("expected finite planar coordinates")
    return p


def _device(device):
    if device not in ("cpu", "gpu"):
        raise ValueError("expected cpu or gpu")


def _distance(p, edges):
    a, b = (edges[None] - p[:, None, None, :]).transpose(2, 0, 1, 3)
    v = b - a
    det = a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
    up = (a[..., 1] <= 0) & (b[..., 1] > 0) & (det > 0)
    down = (a[..., 1] > 0) & (b[..., 1] <= 0) & (det < 0)
    inside = up.sum(1) != down.sum(1)
    den = (v*v).sum(-1)
    t = np.divide(-(a*v).sum(-1), den, out=np.zeros_like(den), where=den > 0)
    d = np.linalg.norm(a + t.clip(0, 1)[..., None]*v, axis=-1).min(1)
    return np.where(inside, d, -d)


def paper_distance(points, faces, *, device="cpu"):
    """Signed distance to oriented rings per exposure. Positive inside, zero on an edge.

    Each face is a sequence of rings. Wind holes opposite their exterior.
    Point counts and ring sampling may vary between drawings.
    """
    _device(device)
    if not len(points) or len(points) != len(faces):
        raise ValueError("point and face exposure counts must match")
    pts = [_points(p, 2) for p in points]
    edges = []
    for rings in faces:
        if not len(rings) or any(len(r) < 3 for r in rings):
            raise ValueError("expected closed faces with at least three points per ring")
        parts = [_points(r, 2) for r in rings]
        edges.append(np.concatenate([np.stack((r, np.roll(r, -1, 0)), 1) for r in parts]))
    if device == "cpu":
        result = []
        for p, e in zip(pts, edges):
            size = max(1, 131072 // len(e))
            d = np.empty(len(p))
            for i in range(0, len(p), size):
                d[i:i+size] = _distance(p[i:i+size], e)
            result.append(d)
        return result
    ids = np.repeat(np.arange(len(pts), dtype=np.int32), list(map(len, pts)))
    offsets = np.cumsum([0] + list(map(len, edges)), dtype=np.int32)
    result = np.empty(len(ids))
    if len(ids):
        _kernel("winding").run(result, [np.concatenate(pts), np.concatenate(edges), ids, offsets],
                               (len(ids), 1, 0, 0))
    return np.split(result, np.cumsum(list(map(len, pts)))[:-1])


@dataclass(frozen=True)
class Crossing:
    time: float
    interval: int
    probe: int
    gate: str
    edge: int
    direction: int
    room: float
    status: str


def _det(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _roots(out, a, b, u, v):
    h, s = b-a, v-u
    z = np.clip(-(h@s)/max(s@s, 1e-28), 0., 1.)
    if np.linalg.norm(h+s*z) < 1e-9:
        out[0] = z, 0, 0, -2
        return
    if (np.minimum.reduce([a, b, a+u, b+v]) > 1e-10).any() or (
        np.maximum.reduce([a, b, a+u, b+v]) < -1e-10
    ).any():
        return
    A, B, C = _det(u, v), _det(a, v)+_det(u, b), _det(a, b)
    tol = 1e-12*(abs(A)+abs(B)+abs(C)+1)
    tangent = False
    if abs(A) <= tol:
        if abs(B) <= tol:
            if abs(C) <= tol:
                out[0, 3] = -1
            return
        roots = [-C/B]
    else:
        disc = B*B-4*A*C
        eps = 1e-13*(B*B+abs(4*A*C)+1)
        if disc < -eps:
            return
        tangent = disc <= eps
        if tangent:
            roots = [-.5*B/A]
        else:
            x = -.5*(B+copysign(sqrt(disc), B))
            roots = [x/A, C/x]
    for j, z in enumerate(roots):
        if not -1e-10 <= z <= 1+1e-10:
            continue
        z = np.clip(z, 0, 1)
        e = h+z*s
        r = -((a+z*u)@e)/(e@e)
        if not -1e-9 <= r <= 1+1e-9:
            continue
        slope = 2*A*z+B
        ambiguous = (tangent or abs(slope) < 10*tol or min(z, 1-z) < 1e-10
                     or min(r, 1-r) < 1e-9)
        out[j] = z, r, np.linalg.norm(e), -1 if ambiguous else (1 if slope > 0 else 2)


def _room(point, line, j, z, r, length):
    edge = line[0] + z*(line[1]-line[0])
    d = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    along = d[:j].sum() + r*length
    # Also test the closest approach to either lip over the entire linear step.
    a, b = line[:, [0, -1]] - point[:, None]
    step = b-a
    t = (-(a*step).sum(1)/np.maximum((step*step).sum(1), 1e-28)).clip(0, 1)
    rim = np.linalg.norm(a+t[:, None]*step, axis=1).min()
    return float(max(0, min(along, d.sum()-along, rim)))


def moving_crossings(points, gates, *, device="cpu"):
    """Ordered point/polyline events. Corresponding vertices move linearly per interval."""
    _device(device)
    x = _points(points, 3)
    t, n, _ = x.shape
    if not gates or t < 2 or not n:
        raise ValueError("need probes, moving boundaries and at least two exposures")
    pieces, index = [], []
    lines = {name: _points(v, 3) for name, v in gates.items()}
    for name, v in lines.items():
        if not isinstance(name, str) or not name or len(v) != t or v.shape[1] < 2:
            raise ValueError("expected named, aligned boundary tracks")
        pieces.append(np.stack((v[:, :-1], v[:, 1:]), 2))
        index.extend((name, i) for i in range(v.shape[1]-1))
    edges = np.concatenate(pieces, 1)
    m = len(index)
    events = []
    # Bound the temporary dense output over long takes. Share the joining exposure.
    batch = max(1, 524288 // (m*n))
    for first in range(0, t-1, batch):
        count = min(batch, t-1-first)
        out = np.zeros((count, n, m, 2, 4))
        if device == "gpu":
            block = slice(first, first+count+1)
            _kernel("passage").run(out, [x[block], edges[block]], (n*m, count, n, m))
        else:
            for f, k, e in np.ndindex(count, n, m):
                i = first+f
                a, b = edges[i, e] - x[i, k]
                c, d = edges[i+1, e] - x[i+1, k]
                _roots(out[f, k, e], a, b, c-a, d-b)
        for f, k, e, h in zip(*np.nonzero(out[..., 3])):
            z, r, length, flag = out[f, k, e, h]
            i = int(first+f)
            name, j = index[e]
            room = _room(x[i:i+2, k], lines[name][i:i+2], j, z, r, length) if flag > 0 else 0.
            status = "cross" if flag > 0 else ("collapsed" if flag == -2 else "ambiguous")
            events.append(Crossing(float(i+z), i, int(k), name, j,
                                   {1: 1, 2: -1}.get(flag, 0), room, status))
    return tuple(sorted(events, key=lambda e: e.time))

@dataclass(frozen=True)
class DrawingRequest:
    probe: int
    first: int
    last: int
    reason: str
    gate: str = ""
    kind: str = ""


@dataclass(frozen=True)
class PassageReport:
    """Diagnostics use local, zero-based exposures. Progress counts matched transitions."""
    events: tuple[Crossing, ...]
    requests: tuple[DrawingRequest, ...]
    progress: np.ndarray
    depth: np.ndarray | None
    clearance: np.ndarray | None

    @property
    def clear(self):
        return not self.requests

    def require(self):
        """Stop before accepting a conflicting take. Callers can inspect all requests."""
        if self.requests:
            r = self.requests[0]
            raise NeedsDrawing(f"probe {r.probe}, frames {r.first}–{r.last}: {r.reason} {r.gate}".strip())
        return self


def _runs(mask, reason, kind=""):
    for k, row in enumerate(mask.T):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        for a, b in edges.reshape(-1, 2):
            yield DrawingRequest(k, int(a), int(b)-1, reason, kind=kind)


def _routes(events, routes, margins, solid, t):
    requests = []
    progress = np.zeros((t, len(routes)), dtype=int)
    last = np.full(len(routes), -np.inf)
    step = np.zeros(len(routes), dtype=int)
    for event in events:
        k, f = event.probe, event.interval
        expected = routes[k]
        if event.status != "cross":
            reason = event.status
        elif event.time-last[k] < 1e-8:
            reason = "simultaneous"
        elif event.gate in solid:
            reason = "wall"
        elif event.room <= margins[k]:
            reason = "rim"
        elif step[k] == len(expected) or tuple(expected[step[k]]) != (event.gate, event.direction):
            reason = "unexpected crossing"
        else:
            step[k] += 1
            progress[f+1, k] += 1
            reason = None
        last[k] = event.time
        if reason:
            requests.append(DrawingRequest(k, f, f+1, reason, event.gate))
    for k, route in enumerate(routes):
        if step[k] < len(route):
            requests.append(DrawingRequest(k, 0, t-1, "missing crossing", route[step[k]][0]))
    return progress.cumsum(axis=0), requests


def _foreground(ink, faces, locked, tolerance, device):
    if len(ink) != len(locked) or any(len(frame) != locked.shape[1] for frame in ink):
        raise ValueError("expected foreground points for every exposure and probe")
    points = [np.concatenate([_points(group, 2) for group in frame]) for frame in ink]
    distances = paper_distance(points, faces, device=device)
    conflict = np.zeros_like(locked)
    for i, (row, frame) in enumerate(zip(distances, ink)):
        for k, d in enumerate(np.split(row, np.cumsum(list(map(len, frame)))[:-1])):
            conflict[i, k] = locked[i, k] and np.any(d > tolerance)
    return _runs(conflict, "foreground before passage", "ink")


def passage_check(paths, gates, routes, *, faces=None, radii=None, margin=0.,
                  solid=(), foreground=None, tolerance=0., enclosed=None, samples=17,
                  device="cpu"):
    """Check ordered passages and optional source ink and containment in one chart.

    paths[frame, probe, control, xy] ends at the tracked point. Each route is an
    ordered sequence of (gate, direction) pairs. A solid is a forbidden edge.
    Optional foreground[frame][probe] holds marks drawn above the protected face
    which should stay behind it until the route completes. An empty route never
    unlocks that layer. Only an explicit enclosed mask mandates full containment.
    """
    x = _points(paths, 4)
    t, n, p, _ = x.shape
    if not p or n != len(routes):
        raise ValueError("one route per nonempty path")
    if (set(solid) - set(gates) or any(name not in gates or name in solid or sign not in (-1, 1)
                                      for route in routes for name, sign in route)):
        raise ValueError("expected known, directed openings")
    margins = _numbers(np.broadcast_to(margin, (n,)), (n,))
    if (margins < 0).any() or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("expected nonnegative margins and ink tolerance")
    events = moving_crossings(x[:, :, -1], gates, device=device)
    progress, requests = _routes(events, routes, margins, solid, t)
    depth = clearance = None
    if faces is not None:
        depth = np.array(paper_distance(x.reshape(t, n*p, 2), faces, device=device)).reshape(t, n, p)
    elif any(v is not None for v in (radii, foreground, enclosed)):
        raise ValueError("face observations required")
    if foreground is not None:
        lengths = np.array(list(map(len, routes)))
        locked = (lengths == 0) | (progress < lengths)
        requests.extend(_foreground(foreground, faces, locked, tolerance, device))
    if radii is not None:
        if type(samples) is not int or samples < 2 or p < 2:
            raise ValueError("need segments with at least two samples")
        r = _numbers(np.broadcast_to(radii, (n, p)), (n, p))
        if (r < 0).any():
            raise ValueError("negative stroke radius")
        u = np.linspace(0, 1, samples)
        probes = x[:, :, :-1, None, :] + np.diff(x, axis=2)[:, :, :, None, :]*u[:, None]
        w = r[:, :-1, None] + np.diff(r, axis=1)[:, :, None]*u
        d = paper_distance(probes.reshape(t, -1, 2), faces, device=device)
        clearance = (np.array(d).reshape(t, n, p-1, samples) - w).min(axis=(2, 3))
    if enclosed is not None:
        mask = np.asarray(enclosed)
        if mask.shape != (t, n) or mask.dtype != bool or clearance is None:
            raise ValueError("expected stroke radii and a boolean exposure by probe mask")
        requests.extend(_runs(mask & (clearance <= 0), "insufficient clearance"))
    return PassageReport(events, tuple(sorted(requests, key=lambda r: r.first)), progress,
                         depth, clearance)
