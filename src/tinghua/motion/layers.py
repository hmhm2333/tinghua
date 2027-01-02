"""Layer changes on tracked sections of an observed brush surface."""
from dataclasses import dataclass

import numpy as np

from tinghua.topology import NeedsDrawing

from .passage import DrawingRequest, paper_distance, _points


@dataclass(frozen=True)
class Visibility:
    switches: np.ndarray
    popped: int
    changes: np.ndarray
    requests: tuple[DrawingRequest, ...]

    def require(self):
        if self.requests:
            raise NeedsDrawing(str(self.requests))
        return self.switches


def section_distance(sections, faces, *, device="cpu"):
    """[time, section, material sample, xy] against oriented rings at each time."""
    p = _points(sections, 4)
    if min(p.shape[:-1]) == 0:
        raise ValueError("empty sections")
    return np.asarray(paper_distance(p.reshape(len(p), -1, 2), faces, device=device)).reshape(p.shape[:-1])


def visibility(distance, switches, *, clearance=0.):
    """Measure actual hidden-to-front pops separately from ordinary silhouette motion.

    A time of len(distance) keeps a section behind. Reverse the exposure
    order before planning a front-to-back transition.
    """
    d = np.asarray(distance, float)
    sw = np.asarray(switches)
    if (d.ndim != 3 or min(d.shape) < 1 or not np.isfinite(d).all() or
            sw.shape != (d.shape[1],) or sw.dtype.kind not in "iu" or
            np.any(sw < 0) or np.any(sw > len(d)) or not np.isfinite(clearance) or clearance < 0):
        raise ValueError("invalid exposure, section or clearance")
    front = np.arange(len(d))[:, None] >= sw
    visible = (d <= 0) | front[:, :, None]
    flip = front[1:] != front[:-1]
    popped = (d[1:] > 0) & (d[:-1] > 0) & flip[:, :, None]
    unsafe = np.maximum(d[1:], d[:-1]).max(2) > -clearance
    requests = tuple(DrawingRequest(int(i), int(t), int(t+1), "insufficient switch clearance")
                     for t, i in zip(*np.nonzero(unsafe & flip)))
    return Visibility(sw.copy(), int(popped.sum()), (visible[1:] != visible[:-1]).sum((1, 2)), requests)


def layer_plan(distance, window, *, clearance=0., ordered=False):
    """Choose a whole group or a distal-first monotone sequence of layer changes.

    Minimize failures first, then soft overlap, seam duration and distance
    from the middle of the artist's inclusive switch window.
    """
    d = np.asarray(distance, float)
    lo, hi = window
    if (d.ndim != 3 or min(d.shape) < 1 or not np.isfinite(d).all() or
            not 1 <= lo <= hi < len(d) or not np.isfinite(clearance) or clearance < 0):
        raise ValueError("expected an interior inclusive switch window")
    t = np.arange(lo, hi+1)
    a, b = d[t-1], d[t]
    hit = np.mean(np.clip((np.minimum(a, b)+1.4)/2, 0, 1), axis=2)
    bad = np.maximum(a, b).max(2) > -clearance
    local = hit*8+.11*((t[:, None]-(lo+hi)*.5)/max(1, hi-lo))**2
    local += bad * (1+d.shape[1]*(9+.017*len(t)**2+.19*len(t)))
    if not ordered:
        return visibility(d, np.full(d.shape[1], t[local.sum(1).argmin()]), clearance=clearance)
    cost = local[:, 0]
    prev = []
    dt = t[:, None]-t[None, :]
    for i in range(1, local.shape[1]):
        cut = np.r_[0., np.cumsum(hit[:-1, i])]
        pair = np.where(dt >= 0, .017*dt**2+.19*(cut[:, None]-cut[None, :]), np.inf)
        h = cost[:, None]+pair
        prev.append(h.argmin(0))
        cost = h.min(0)+local[:, i]
    path = [cost.argmin()]
    for p in reversed(prev):
        path.append(p[path[-1]])
    return visibility(d, t[path[::-1]], clearance=clearance)
