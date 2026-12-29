"""Distance-based plain-paper playback and legacy editable frame alternatives."""
from dataclasses import replace
from math import ceil, dist

import numpy as np

from .brush import Stroke, _fraction, _path, _smooth, _travel, _validate_paint
from .model import Canvas


def prefix(stroke: Stroke, canvas: Canvas, fraction: float) -> Stroke:
    """Render each stop against the same base. Replay saved stops atomically."""
    fraction = _fraction(fraction)
    _validate_paint(stroke, canvas)
    canvas.check(stroke.mark.xy)
    if fraction == 1 or stroke.until is not None:
        return stroke
    if canvas.paper != "plain":
        raise ValueError("a stroke prefix requires plain paper")
    return replace(stroke, until=fraction)


def steps(stroke: Stroke, canvas: Canvas) -> int:
    """Suggested display count at the current resolution, without a frame cap."""
    _validate_paint(stroke, canvas)
    canvas.check(stroke.mark.xy)
    if canvas.paper != "plain" or stroke.until is not None:
        return 1
    pixels = _travel(_path(stroke.mark, canvas))[-1]
    if pixels < canvas.transform[2]:
        return 1  # a dab shorter than one design unit, even when zoomed in
    return ceil(pixels / (28 - 12 * max(stroke.mark.p)))


def _profile(values, tolerance):
    t, v = _smooth(np.linspace(0., 1., len(values)), np.array(values)[:, None], tolerance)
    return t, v[:, 0]


def _controls(points, anchors):
    """Keep every original turn. Spend spare Mark slots on the flattened curve."""
    if len(points) == len(anchors):
        return anchors
    slots = 32 - len(anchors)
    extra = np.linspace(0, len(points)-1, slots+2, dtype=int)[1:-1]
    keep = [0]
    for i in np.union1d(anchors, extra)[1:]:
        j = anchors[np.searchsorted(anchors, i)]
        if i == j or (dist(points[keep[-1]], points[i]) >= .5
                      and dist(points[i], points[j]) >= .5):
            keep.append(i)
    return np.array(keep)


def frames(stroke: Stroke, canvas: Canvas) -> tuple[Stroke, ...]:
    """Render each alternative against the same base. Only the last is exact.

    Each alternative has its own controls and endpoint tangents. Use prefix()
    to preserve contacts instead. Materials and saved stops stay atomic.
    """
    _validate_paint(stroke, canvas)
    if canvas.paper != "plain" or stroke.until is not None:
        return (stroke,)
    mark = stroke.mark
    canvas.check(mark.xy)
    scale = canvas.transform[2]
    xy = np.array(mark.xy).reshape(-1, 2)
    knots = _travel(xy)
    knots /= knots[-1]
    # Same parameter and pixel tolerance as brush._path, in design space.
    t, points = _smooth(knots, xy, .26 / scale)
    arc = _travel(points)
    # A light touch travels farther per frame. Never split a tiny dab.
    pixels = arc[-1] * scale
    count = min(12, ceil(pixels / (28 - 12 * max(mark.p))))
    if count <= 1 or arc[-1] < 1:
        return (stroke,)

    anchors = np.searchsorted(t, knots)
    keep = _controls(points, anchors)
    width = _profile(mark.w, .16)
    pressure = _profile(mark.p, .03)
    result = []
    for stop in np.linspace(0., arc[-1], count+1)[1:-1]:
        tip = tuple(float(np.interp(stop, arc, axis)) for axis in points.T)
        ids = keep[arc[keep] < stop]
        # Never discard a reversal to make room for a sub-.5 terminal leg.
        while len(ids) and dist(points[ids[-1]], tip) < .5:
            i = ids[-1]
            ids = ids[:-1]
            if i in anchors:
                tip, stop = points[i], arc[i]
        if not len(ids):
            continue
        path = np.vstack((points[ids], tip))
        # The new Mark spaces its profiles uniformly along its own control
        # polygon. Map those distances back through arc length to the full
        # brush parameter, including deceleration on either side of a turn.
        chord = _travel(path)
        samples = 2 if len(xy) == 2 and max(len(mark.w), len(mark.p)) <= 2 else 32
        s = np.interp(np.linspace(0., chord[-1], samples), chord, np.r_[arc[ids], stop])
        u = np.interp(s, arc, t)
        w = np.interp(u, *width).tolist() if len(mark.w) > 1 else mark.w
        p = np.interp(u, *pressure).tolist() if len(mark.p) > 1 else mark.p
        prefix = canvas.mark(mark.id, mark.owner, path.ravel().tolist(), w, p, mark.pen)
        if not result or result[-1].mark != prefix:
            result.append(replace(stroke, mark=prefix))
    return (*result, stroke)
