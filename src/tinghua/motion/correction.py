"""Turn the repaired positions of a material back into complete editable pages."""

from copy import deepcopy

import numpy as np

from tinghua.inbetween import thaw
from tinghua.topology import NeedsDrawing

from ._rings import _rings


def _group(raw, aliases):
    result = {}
    for f in raw:
        result.setdefault(aliases.get(f["name"], f["name"]), []).append(f)
    return result


def boundary(faces):
    if len(faces) == 2:
        if any(
            len(f["contours"]) != 1 or [l[3] for l in f["contours"][0]] != [False, True, False, True]
            for f in faces
        ):
            raise NeedsDrawing("expected two split faces joined at two seams")
    elif len(faces) != 1 or any(l[3] for g in faces[0]["contours"] for l in g):
        raise NeedsDrawing("need a whole face or both parts of one material")
    if len(faces) == 2:
        thaw(faces)
    result = []
    for ring in _rings(faces):
        a = ring.z[:-1]
        a = a[a != np.roll(a, 1)]
        if len(a) < 3:
            raise NeedsDrawing("invalid closed outline")
        result.append(np.column_stack((a.real, a.imag)))

    def area(p):
        a, b = p.T
        return abs(np.dot(a, np.roll(b, 1)) - np.dot(b, np.roll(a, 1)))

    return sorted(result, key=area, reverse=True)


def observe(raw, *, aliases=None, samples=(32, 20), materials=None):
    """Collect outlines only from a whole drawing. The caller identifies split faces."""
    thaw(raw)
    groups = _group(raw, aliases or {})
    selected = groups if materials is None else materials
    result = {}
    for k in selected:
        if k not in groups:
            raise NeedsDrawing("unknown material: " + k)
        loops = boundary(groups[k])
        if len(loops) > 2 or len(samples) < len(loops):
            raise NeedsDrawing("need one outer loop and at most one hole")
        result[k] = []
        for xy, n in zip(loops, samples):
            if type(n) is not int or n < 4:
                raise ValueError("need at least four samples")
            p = np.vstack((xy, xy[0]))
            u = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
            result[k].append(np.column_stack([np.interp(np.arange(n) / n * u[-1], u, a) for a in p.T]))
    return result


def _flat(faces):
    return [l for f in faces for g in [*f["contours"], f["details"]] for l in g]


def _unique(x, y):
    if (
        not isinstance(y, np.ndarray)
        or y.dtype != np.float64
        or y.shape != x.shape
        or not np.isfinite(y).all()
    ):
        raise ValueError("material point output changed format")
    a = np.lexsort((x[:, 1], x[:, 0]))
    i, j = a[:-1], a[1:]
    same = (x[i] == x[j]).all(axis=1)
    if not np.array_equal(y[i[same]], y[j[same]]):
        raise NeedsDrawing("one source point was sent to two destinations")


def revise(pages, guides, *, at, aliases=None, solver="outline", device="cpu"):
    """Pages is an increasing sequence of (time, raw) pairs. Return new pages with corrected geometry.

    guides maps material names to a list of equally spaced arc samples per boundary, outer first.
    No point correspondences are needed. Omit any uncorrected material. aliases only combines
    two faces that the author has explicitly identified as one material.
    """
    aliases = aliases or {}
    pages = list(pages)
    times = np.asarray([t for t, _ in pages], float)
    if (
        not 0 < at < 1
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
        or (times < 0).any()
        or (times > 1).any()
    ):
        raise ValueError("expected strictly increasing times in [0,1] and an interior observation")
    if not pages or not guides:
        raise ValueError("expected pages and observations")
    if [t for t, _ in pages].count(at) != 1:
        raise ValueError("observation not in timeline")
    work = [(t, deepcopy(raw)) for t, raw in pages]
    for _, raw in work:
        thaw(raw)
    groups = [_group(raw, aliases) for _, raw in work]
    if any(a == b or b in aliases for a, b in aliases.items()):
        raise ValueError("use direct aliases only")
    if not callable(solver):
        if solver not in ("outline", "rough", "calibrated"):
            raise ValueError("unknown correction solver")
        from . import _transport

        if callable(device):
            apply = device
        elif device == "gpu":
            apply = _transport.opencl
        elif device == "cpu":
            apply = _transport.cpu
        else:
            raise ValueError("expected cpu, gpu or an evaluation function")
    elif device != "cpu":
        raise ValueError("custom solver owns its device choice")
    for name, outlines in guides.items():
        track = []
        for (t, _), m in zip(work, groups):
            if name not in m:
                raise NeedsDrawing("material absent at a query")
            faces = m[name]
            points = np.concatenate([np.asarray(l[0], float) for l in _flat(faces)])
            track.append((t, boundary(faces), points))
        targets = [np.asarray(g, dtype=float).copy() for g in outlines]
        if len(targets) not in (1, 2) or any(len(loops) != len(targets) for _, loops, _ in track):
            raise NeedsDrawing("changed hole count or unsupported material")
        for x in targets:
            if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 or not np.isfinite(x).all():
                raise ValueError("give at least four finite XY samples per guide loop")
            if (
                np.any(np.linalg.norm(x - np.roll(x, 1, axis=0), axis=1) < 1e-11)
                or np.linalg.matrix_rank(x - x[0]) < 2
            ):
                raise NeedsDrawing("collapsed or repeated guide samples")
        for _, loops, p in track:
            for a in [*loops, p]:
                a.setflags(write=False)
        for x in targets:
            x.setflags(write=False)
        if callable(solver):
            values = solver(track, targets, at=at)
        else:
            values = _transport.correct(track, targets, at=at, method=solver, apply=apply)
            for i, (t, _, p) in enumerate(track):
                if t in (0, 1):
                    values[i] = p
        if not isinstance(values, list) or len(values) != len(track):
            raise ValueError("one array per exposure required")
        for (t, _, before), after, m in zip(track, values, groups):
            _unique(before, after)
            if t in (0, 1) and not np.array_equal(before, after):
                raise NeedsDrawing("cannot move an endpoint")
            i = 0
            for line in _flat(m[name]):
                j = i + len(line[0])
                line[0] = after[i:j].tolist()
                i = j
    for _, raw in work:
        thaw(raw)
    return work
