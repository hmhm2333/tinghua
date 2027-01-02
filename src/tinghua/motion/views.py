"""Decide between proposed paper trajectories using withheld drawings."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from tinghua.topology import NeedsDrawing

from .passage import DrawingRequest, _device, _points
from .stroke import _interpolate


@dataclass(frozen=True)
class ViewDecision:
    first: int
    last: int
    method: str | None
    scores: dict[str, tuple[float, float]]
    request: DrawingRequest | None


@dataclass(frozen=True)
class ViewPlan:
    xy: np.ndarray
    decisions: tuple[ViewDecision, ...]

    def require(self):
        requests = [d.request for d in self.decisions if d.request]
        if requests:
            raise NeedsDrawing(str(requests))
        return self.xy


def _series(k, xy, device):
    # A single batch of independent paper coordinates. No segment-length prior.
    take = SimpleNamespace(keys=k, query=np.arange(k[0], k[-1]+1), ids=(0,),
                           offsets=np.array([0, xy.shape[1]]), input={"xy": xy})
    return _interpolate(take, np.ones(xy.shape[:2]), np.ones((len(k), 1)),
                        np.zeros(1), device == "gpu")[0]


def _indices(index, n):
    a = np.asarray(index)
    if not a.size:
        return np.empty(0, dtype=int)
    if (a.ndim != 1 or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n
            or len(np.unique(a)) != len(a)):
        raise ValueError("expected distinct exposure indices")
    return np.sort(a.astype(int))


def route_views(keys, checks, *, tolerance, others=None, calibration=None, provider=None,
                gain=.1, review=None, device="cpu"):
    """Route each closed gap by independent witness error in paper units.

    keys and checks map exposure to [point, xy]. Calibration lists key IDs. Keys
    start at 0. Other views are dense [time, point, view, xy]. Provider receives
    only the paired calibration data and the other views. Ordered proposals
    must improve both mean and worst error to displace a simpler safe choice.
    Witnesses are used for selection only. Optional independent review
    observations can veto the winner but never select a replacement.
    Rejected interiors stay undefined.
    """
    _device(device)
    if not np.isfinite([tolerance, gain]).all() or tolerance <= 0 or not 0 <= gain < 1:
        raise ValueError("invalid tolerance or gain")
    if len(keys) < 2 or min(keys) != 0:
        raise ValueError("expected at least two drawings starting at exposure zero")
    n = max(keys)+1
    k, w = _indices(list(keys), n), _indices(list(checks), n)
    if set(keys) & set(checks):
        raise ValueError("witnesses must be independent of keys")
    review = {} if review is None else review
    audit = _indices(list(review), n)
    if set(review) & (set(keys) | set(checks)):
        raise ValueError("review must be independent of keys and witnesses")
    xy = _points([keys[i] for i in k], 3)
    if not xy.shape[1]:
        raise ValueError("expected at least one matched point")
    own = _series(k, xy, device)
    bank = {"local": own}
    if provider is not None:
        other = _points(others, 4)
        if other.shape[:2] != own.shape[:2] or not other.shape[2]:
            raise ValueError("views must have matching exposure and point counts")
        c = _indices([] if calibration is None else list(calibration), n)
        if np.any(~np.isin(c, k)):
            raise ValueError("calibration inside a gap is not independent")
        if len(c):
            for name, track in provider(own[c], other[c], other, device=device).items():
                p = _points(track, 3)
                if not isinstance(name, str) or not name or p.shape != own.shape or name in bank:
                    raise ValueError("invalid prediction or duplicate proposal")
                bank[name] = own + .5*(p - _series(k, p[k], device))
    elif others is not None or calibration is not None:
        raise ValueError("provide a projection extension for cross-view input")
    out = np.full_like(own, np.nan)
    out[k] = xy
    decisions = []
    for a, b in zip(k[:-1].tolist(), k[1:].tolist()):
        if b == a+1:
            continue
        ids = w[(w > a) & (w < b)]
        scores, winner, request = {}, None, None
        if not len(ids):
            request = DrawingRequest(-1, a, b, "missing independent observation")
        else:
            truth = _points([checks[i] for i in ids], 3)
            if truth.shape != own[ids].shape:
                raise ValueError("witness point counts must match")
            errors = {}
            for name, p in bank.items():
                d = np.linalg.norm(p[ids]-truth, axis=-1)
                errors[name] = d
                avg, peak = float(d.mean()), float(d.max())
                scores[name] = avg, peak
                if peak <= tolerance and (winner is None or (
                        avg < (1-gain)*scores[winner][0] and peak <= scores[winner][1])):
                    winner = name
            if winner is None:
                best = min(errors, key=lambda s: scores[s][1])
                j, i = np.unravel_index(errors[best].argmax(), errors[best].shape)
                request = DrawingRequest(int(i), a, b, f"over tolerance at {ids[j]} ({best})")
            else:
                exposed = audit[(audit > a) & (audit < b)]
                if len(exposed):
                    ref = _points([review[i] for i in exposed], 3)
                    if ref.shape != own[exposed].shape:
                        raise ValueError("review point counts must match")
                    err = np.linalg.norm(bank[winner][exposed]-ref, axis=-1)
                    if err.max() > tolerance:
                        j, i = np.unravel_index(err.argmax(), err.shape)
                        request = DrawingRequest(int(i), a, b, f"review failed at {exposed[j]} ({winner})")
                        winner = None
                if winner is not None:
                    out[a+1:b] = bank[winner][a+1:b]
        decisions.append(ViewDecision(a, b, winner, scores, request))
    return ViewPlan(out, tuple(decisions))
