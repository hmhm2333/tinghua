"""Sparse observation requests and exact pruning on a fixed drawing set."""
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice

import numpy as np

from tinghua.topology import NeedsDrawing

from .passage import DrawingRequest, _device, _points
from .stroke import _kernel
from .views import _series


def _read(keys, device):
    _device(device)
    k = np.asarray(sorted(keys))
    if len(k) < 2 or k.dtype.kind not in "iu":
        raise ValueError("at least two integer exposures required")
    x = _points([keys[t] for t in k], 3)
    if not x.shape[1]:
        raise ValueError("empty drawings")
    return k.astype(np.int64), x


def interpolate_keys(keys, *, device="cpu"):
    """Map keyed [point, xy] observations to all frames from first to last."""
    k, x = _read(keys, device)
    return _series(k, x, device)


@dataclass(frozen=True)
class Transition:
    """A signed observation must become positive once in [first,last]."""
    name: str
    first: int
    last: int
    measure: Callable[[np.ndarray], np.ndarray]
    kind: str = "passage"


@dataclass(frozen=True)
class SparsePlan:
    candidate: np.ndarray
    requests: tuple[DrawingRequest, ...]

    def require(self):
        if self.requests:
            raise NeedsDrawing(str(self.requests))
        return self.candidate


def _project(y, project):
    p = y if project is None else _points(project(y), 3)
    if len(p) != len(y) or not p.shape[1]:
        raise ValueError("invalid projection")
    return p


def assess_sparse(keys, tolerance, *, transitions=(), project=None, device="cpu"):
    """Flag disagreement with constant-speed transport and missed one-way cues.

    The envelope is a sensitivity test in projected paper units, not an error
    bound. No omitted observations enter this path. Times are absolute.
    """
    k, x = _read(keys, device)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tolerance")
    y = _series(k, x, device)
    times = np.arange(k[0], k[-1]+1)
    p = _project(y, project)
    rows = []
    for a, b in zip(k[:-1].tolist(), k[1:].tolist()):
        if b-a <= 1:
            continue
        curve = p[a-k[0]:b-k[0]+1]
        line = np.linspace(curve[0], curve[-1], len(curve))
        err = np.linalg.norm(curve-line, axis=-1)
        f, i = np.unravel_index(err.argmax(), err.shape)
        if err[f, i] > tolerance:
            rows.append(DrawingRequest(int(i), a, b,
                        f"transport spread {err[f, i]:.3f} at {a+f} exceeds {tolerance}", kind="turn"))
    for cue in transitions:
        v = np.asarray(cue.measure(y), float)
        if (v.shape != times.shape or not np.isfinite(v).all()
                or not k[0] < cue.first <= cue.last <= k[-1]):
            raise ValueError("invalid transition observation")
        actual = v > 0
        flips = times[1:][actual[1:] != actual[:-1]]
        if actual[0] or len(flips) != 1 or not cue.first <= flips[0] <= cue.last:
            ends = [cue.first-1, cue.last, *flips]
            a = int(k[k <= min(ends)][-1])
            b = int(k[k >= max(ends)][0])
            rows.append(DrawingRequest(-1, a, b,
                        f"expected one rise in [{cue.first},{cue.last}], "
                        f"initial={int(actual[0])}, changes={flips.tolist()}", cue.name, cue.kind))
    return SparsePlan(y, tuple(rows))


def _windows(n, locked):
    # Repeat outer indices to denote the two one-sided tangent cases.
    def onward(i):
        for j in range(i+1, n):
            yield j
            if j in locked:
                break
    for b in range(n-1):
        for c in onward(b):
            for a in (range(b-1, -1, -1) if b else [0]):
                for d in (onward(c) if c+1 < n else [c]):
                    yield a, b, c, d
                if a in locked:
                    break


def _batch(k, x, windows, device):
    if device == "cpu":
        for a, b, c, d in windows:
            ids = sorted({a, b, c, d})
            y = _series(k[ids], x[ids], device)
            yield y[k[b]-k[a]:k[c]-k[a]+1]
        return
    w = np.array(windows, np.int32)
    lengths = k[w[:, 2]]-k[w[:, 1]]+1
    pos = lengths.cumsum()-lengths
    ids = np.repeat(w, lengths, axis=0)
    ticks = (np.arange(len(ids))-np.repeat(pos, lengths)).astype(np.int32)
    out = np.empty((len(ids), *x.shape[1:]))
    _kernel("prune").run(out, [x, (k-k[0]).astype(float), ids, ticks], (len(ids), x.shape[1], 0, 0))
    for start, count in zip(pos, lengths):
        yield out[start:start+count]


def reduce_keys(keys, tolerance, *, locked=(), check=None, project=None, device="cpu"):
    """Minimum subset of existing keys under per-interval constraints.

    check(first_time, inclusive_xy) must be a pure interval-local predicate.
    project(xy) optionally maps each frame independently into paper points.
    End keys are compulsory. Lock every other key to test one removal.
    Use short, identity-stable spans. Four consecutive knots determine a
    complete interval including both derivatives. DP retains its last three.
    """
    k, x = _read(keys, device)
    locked = set(locked)
    if not locked.issubset(keys) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid locked times or tolerance")
    ref = _series(k, x, device)
    paper = _project(ref, project)
    n = len(k)
    windows = _windows(n, {i for i, t in enumerate(k) if t in locked})
    states = {}
    best = None
    batch = max(1, min(2048, 1000000 // (len(ref)*len(x[0]))))
    while block := list(islice(windows, batch)):
        for (a, b, c, d), y in zip(block, _batch(k, x, block, device)):
            path = (0, c) if not b else states.get((a, b, c))
            if path is None:
                continue
            target = ref[k[b]-k[0]:k[c]-k[0]+1]
            # An unchanged window uses the exact production result, even at zero tolerance.
            if (a, b, c, d) == (max(0, b-1), b, b+1, min(n-1, c+1)):
                y = target
            proposed = _project(y, project)
            expected = paper[k[b]-k[0]:k[c]-k[0]+1]
            if proposed.shape != expected.shape:
                raise ValueError("projection must keep point identities")
            if np.linalg.norm(proposed-expected, axis=-1).max() > tolerance:
                continue
            if check is not None and not check(int(k[b]), y):
                continue
            if c == d:
                best = min(best, path, key=lambda z: (len(z), z)) if best else path
            else:
                key = b, c, d
                proposal = (*path, d)
                if key not in states or (len(proposal), proposal) < (len(states[key]), states[key]):
                    states[key] = proposal
    if best is None:
        raise NeedsDrawing("no feasible subset under interval constraints")
    return tuple(int(k[i]) for i in best)


def replaceable(keys, time, tolerance, *, check=None, project=None, device="cpu"):
    """Test removal while retaining every other drawing and its exposure."""
    if time not in keys:
        raise ValueError("unknown exposure")
    keep = reduce_keys(keys, tolerance, locked=set(keys)-{time}, check=check, project=project, device=device)
    return time not in keep
