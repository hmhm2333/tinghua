"""GPU-first colour brushes with a NumPy reference path on opaque white paper.

A Mark uses the work’s design grid, with x right and y down from the upper
left. Width is a half-width. Width and pressure curves span the path from
start to end at equally spaced fractions of the control polygon's length.
Pressure controls contact size. Side and dry also vary pigment deposition.
Colors are sRGB bytes, mixed in linear light. Lift ignores the supplied RGB.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor

import numpy as np

from .model import DEFAULT, PAPERS, Canvas, Mark

BRUSH_VERSION = 1
_ROWS = 32


@dataclass(frozen=True, slots=True)
class Stroke:
    """A mark with straight RGB and opacity. On plain paper, until stops
    at a fraction of the full contact path without altering the source mark.
    """

    mark: Mark
    rgb: tuple[int, int, int]
    opacity: float = 1.0
    charge: float | None = None
    angle: tuple[float, ...] = ()
    until: float | None = None

    def __post_init__(self):
        if not isinstance(self.mark, Mark) or self.mark.pen == "nib":
            raise ValueError("expected a supported brush mark")
        if self.charge is not None:
            if type(self.charge) not in (float, int) or not 0 <= self.charge <= 1:
                raise ValueError("charge must be in [0, 1]")
            object.__setattr__(self, "charge", float(self.charge))
        if (type(self.angle) not in (list, tuple) or len(self.angle) > 32
                or any(type(a) not in (int, float) or not -1000 <= a <= 1000 for a in self.angle)):
            raise ValueError("expected up to 32 angles in radians within [-1000, 1000]")
        object.__setattr__(self, "angle", tuple(map(float, self.angle)))
        if self.until is not None:
            object.__setattr__(self, "until", _fraction(self.until))
        if (type(self.rgb) not in (tuple, list) or len(self.rgb) != 3
                or any(type(c) is not int or not 0 <= c <= 255 for c in self.rgb)):
            raise ValueError("expected three integer sRGB channels in [0, 255]")
        if type(self.opacity) not in (float, int) or not 0 <= self.opacity <= 1:
            raise ValueError("opacity must be in [0, 1]")
        object.__setattr__(self, "rgb", tuple(self.rgb))
        object.__setattr__(self, "opacity", float(self.opacity))

    def score(self):
        return dict(mark=self.mark.data(), **self.load())

    def load(self):
        value = dict(rgb=list(self.rgb), opacity=self.opacity)
        if self.charge is not None:
            value["charge"] = self.charge
        if self.angle:
            value["angle"] = list(self.angle)
        if self.until is not None:
            value["until"] = self.until
        return value


def _fraction(value):
    if type(value) not in (float, int) or not 0 < value <= 1:
        raise ValueError("until must be a fraction in (0, 1]")
    return float(value)


def _linear(c):
    return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4


# Integer blending avoids drift in deep stacks. Encode by looking up which
# half-step thresholds the linear intensity has crossed.
_DECODE = np.array([round(_linear(i / 255) * 65535) for i in range(256)], np.uint32)
_CUTS = [ceil(_linear((i + .5) / 255) * 65535) for i in range(255)]
_ENCODE = np.searchsorted(_CUTS, np.arange(65536), side="right").astype(np.uint8)


def _smooth(knots, values, tolerance):
    """Flatten shape-preserving cubic Hermite spans to a subpixel tolerance."""
    if len(knots) <= 2:
        return knots, values
    spans = np.diff(knots)[:, None]
    delta = np.diff(values, axis=0)
    slopes = delta / spans
    before, after = slopes[:-1], slopes[1:]
    # Harmonic mean on monotone runs, horizontal tangents at extrema.
    tangent = np.zeros_like(values)
    tangent[0], tangent[-1] = slopes[0], slopes[-1]
    np.divide(2*before*after, before+after, out=tangent[1:-1], where=before*after > 0)
    m = tangent[:-1] * spans
    c = m + tangent[1:] * spans - 2*delta
    b = delta - m - c
    # For a cubic the largest absolute second derivative is at an endpoint.
    curvature = np.maximum(abs(2*b), abs(2*b + 6*c)).max(axis=1)
    steps = np.maximum(1, np.ceil(np.sqrt(curvature / (8*tolerance))).astype(int))
    i = np.repeat(np.arange(len(steps)), steps)
    u = (np.arange(len(i)) - np.repeat(steps.cumsum() - steps, steps)) / steps[i]
    t = knots[i] + u * spans[i, 0]
    u = u[:, None]
    out = values[i] + u * (m[i] + u * (b[i] + u * c[i]))
    return np.r_[t, 1.], np.vstack((out, values[-1]))


def _path(mark, canvas):
    ox, oy, scale = canvas.transform
    xy = np.array(mark.xy).reshape(-1, 2) * scale + (ox, oy)
    knots = np.r_[0., np.cumsum(np.sqrt(np.sum(np.diff(xy, axis=0)**2, axis=1)))]
    pos, xy = _smooth(knots / knots[-1], xy, .26)
    widths, w = _smooth(np.linspace(0, 1, len(mark.w)), np.array(mark.w)[:, None], .16)
    forces, f = _smooth(np.linspace(0, 1, len(mark.p)), np.array(mark.p)[:, None], .03)
    t = np.unique(np.round(np.concatenate((pos, widths, forces)), 12))
    p = np.interp(t, forces, f[:, 0])
    r = np.interp(t, widths, w[:, 0]) * (.5 + 1.5 * np.sqrt(p))
    r *= scale / 2
    return np.column_stack((np.interp(t, pos, xy[:, 0]), np.interp(t, pos, xy[:, 1]), r, p))


def _travel(path):
    return np.r_[0., np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))]


def _stroke_path(stroke, canvas):
    """Clip the original contacts by pixel arc length, including a partial last span."""
    path = _path(stroke.mark, canvas)
    if stroke.until is None or stroke.until == 1:
        return path
    arc = _travel(path)
    stop = arc[-1] * stroke.until
    end = max(1, arc.searchsorted(stop))
    # Cumulative rounding at an exact turn can create a spurious span
    # below the strand direction floor in _contact and color.cl. Its cap
    # would compete with the real one using a different dry-brush track.
    if end > 1 and stop - arc[end-1] < 1e-9:
        return path[:end]
    if arc[end] - stop >= 1e-9:
        # Even a long straight stroke may have only two samples. Interpolate
        # the actual radius and pressure, never re-fit the source profiles.
        u = (stop - arc[end-1]) / (arc[end] - arc[end-1])
        path[end] = path[end-1] + u * (path[end] - path[end-1])
    return path[:end+1]


def _contact(x, y, a, b, pen):
    # Use the same arithmetic when the pen doubles back.
    if (a[0], a[1]) > (b[0], b[1]):
        a, b = b, a
    ax, ay, ar, ap = a
    bx, by, br, bp = b
    u, v = x - ax, y - ay
    dx, dy, dr = bx - ax, by - ay, br - ar
    if pen == "side":
        # A tilted elliptical nib. Transform its contact patch to a disk.
        u, v = .8*u - .6*v, 2.4*(.6*u + .8*v)
        dx, dy = .8*dx - .6*dy, 2.4*(.6*dx + .8*dy)

    # Minimize |(u,v) - t*(dx,dy)|² - (ar + t*dr)² on this segment.
    k = dx*dx + dy*dy - dr*dr
    if k <= 0:
        t = float(dr > 0)
    else:
        t = np.clip((u*dx + v*dy + ar*dr) / k, 0, 1)
    radius = ar + t*dr
    distance = np.sqrt((u - t*dx)**2 + (v - t*dy)**2)
    depth = radius - distance
    if pen == "side":
        # Convert only the edge ramp to pixels. Rank competing contacts in
        # nib space so a cap never displaces a closer point on the same line.
        scale = np.sqrt(1 + 4.76 * ((v - t*dy) / np.maximum(distance, .001))**2)
        edge = np.clip(depth / scale + .5, 0, 1) - np.maximum(.5 - (distance+radius)/scale, 0)
        depth = depth / 2.4
    else:
        edge = np.minimum(depth + .5, 1) - np.maximum(depth + .5 - 2*radius, 0)
    if pen in ("ink", "lift"):
        return edge, None
    # Measure lateral position along the straight strand even at round caps.
    along = max((dx*dx + dy*dy)**.5, 1e-9)
    track = abs(u*dy - v*dx) / along
    return depth, (edge, radius, ap + t*(bp - ap), track)


@lru_cache(maxsize=1)
def _grain(width, height):
    """Fixed paper tooth at two scales, independent of drawing order and ids."""
    rng = np.random.PCG64(321)
    fine = (rng.random_raw((height, width)) >> 48).astype(np.float32) / 65536
    coarse = (rng.random_raw(((height+2)//3, (width+3)//4)) >> 48).astype(np.float32) / 65536
    coarse = coarse.repeat(3, 0).repeat(4, 1)[:height, :width]
    fibers = (rng.random_raw(64) >> 48).astype(np.float32) / 65536
    # Slow changes in the paper surface break up long straight grooves.
    lattice = (rng.random_raw(((height+15)//16 + 1, (width+15)//16 + 1)) >> 48).astype(np.float32) / 65536
    ix, fx = np.divmod(np.arange(width), 16)
    iy, fy = np.divmod(np.arange(height), 16)
    fx = fx.astype(np.float32) / 16
    fy = fy.astype(np.float32)[:, None] / 16
    bands = lattice[:, ix]*(1-fx) + lattice[:, ix+1]*fx
    drift = bands[iy]*(1-fy) + bands[iy+1]*fy - .5
    return .68*fine + .32*coarse - .5, fibers, drift


def _texture(pen, radius, pressure, track, rows, cols, size):
    grain, fibers, drift = _grain(*size)
    tooth = grain[rows, cols]
    if pen == "side":
        return np.clip(.72 + .28*pressure + .13*tooth - .08*track/radius, 0, 1)

    # Uneven bundles spread apart as the brush widens. Paper tooth nudges
    # individual strands, leaving small white skips under light pressure.
    variation = drift[rows, cols]
    offset = track / (.47 + .026*radius) + .85*tooth + 1.9*variation
    load = np.interp(offset, np.arange(len(fibers)), fibers)
    return np.clip(.17 + .61*pressure + 1.09*(load - .4) + .83*tooth + .38*variation, 0, 1)


def _paint(paper, stroke, canvas, box, *, emit=None):
    l, t, right_edge, bottom_edge = box
    path = _stroke_path(stroke, canvas)
    x, y, r, _ = path.T
    left, top = max(l, floor(min(x-r)-.5)), max(t, floor(min(y-r)-.5))
    right, bottom = min(right_edge, ceil(max(x+r)+.5)), min(bottom_edge, ceil(max(y+r)+.5))
    if bottom <= top or right <= left:
        return
    # Keep contact masks and compositing temporaries bounded for long diagonals.
    bands = max(1, 1_048_576 // (right-left))
    for first in range(top, bottom, bands):
        _band(paper, stroke, path, left, first, right, min(bottom, first+bands),
              l, t, canvas.pixels, emit)


def _band(paper, stroke, path, left, top, right, bottom, origin_x, origin_y, size, emit=None):
    mark = stroke.mark
    textured = mark.pen in ("side", "dry")
    mask = np.full((bottom-top, right-left), -.5 if textured else 0, np.float32)
    if textured:
        fields = [np.empty_like(mask) for _ in range(4)]
    for a, b in zip(path, path[1:]):
        ax, ay, ar, _ = a
        bx, by, br, _ = b
        reach = max(ar, br) + .5
        lo = max(left, floor(min(ax, bx) - reach))
        hi = min(right, ceil(max(ax, bx) + reach))
        start = max(top, floor(min(ay, by) - reach))
        stop = min(bottom, ceil(max(ay, by) + reach))
        if start >= stop or lo >= hi:
            continue
        for first in range(start, stop, _ROWS):
            last = min(first + _ROWS, stop)
            x0, x1 = lo, hi
            if by != ay and stop - start > _ROWS:
                # Bound each strip by centers within one brush reach of it.
                slope = (bx - ax) / (by - ay)
                u = ax + (first - reach - ay) * slope
                v = ax + (last + reach - ay) * slope
                x0 = max(lo, floor(min(u, v) - reach))
                x1 = min(hi, ceil(max(u, v) + reach))
            if x0 >= x1:
                # A diagonal may miss this strip of a cropped replay entirely.
                continue
            xs = np.arange(x0, x1) + .5
            ys = np.arange(first, last)[:, None] + .5
            area = np.s_[first-top:last-top, x0-left:x1-left]
            weight, samples = _contact(xs, ys, a, b, mark.pen)
            patch = mask[area]
            if textured:
                closer = weight > patch
                for field, sample in zip(fields, samples):
                    np.copyto(field[area], sample, where=closer)
            np.maximum(patch, weight, out=patch)

    # Composite exactly once, even on a self-intersection.
    rows, cols = np.nonzero(mask > -.5 if textured else mask)
    if textured:
        edge, radius, pressure, track = (field[rows, cols] for field in fields)
        edge *= _texture(mark.pen, radius, pressure, track, rows + top, cols + left, size)
    else:
        edge = mask[rows, cols]
    rows += top - origin_y
    cols += left - origin_x
    alpha = np.rint(edge * (stroke.opacity * 255)).astype(np.uint32)[:, None]
    color = 65535 if mark.pen == "lift" else _DECODE[list(stroke.rgb)]
    if emit is not None:
        emit(rows, cols, alpha, color)
        return
    old = paper[rows, cols].astype(np.uint32)
    paper[rows, cols] = (old * (255 - alpha) + color * alpha + 127) // 255


def _validate_paint(s, canvas):
    pen = s.mark.pen
    if s.until is not None and canvas.paper != "plain":
        raise ValueError("until requires plain paper")
    if pen not in PAPERS[canvas.paper]:
        raise ValueError(f"{pen} unavailable on {canvas.paper} paper")
    if canvas.paper == "plain" and max(s.mark.w) > 14:
        raise ValueError("plain paper limits half-width to 14")
    if s.charge is not None and (canvas.paper not in ("xuan", "oil") or pen == "lift"):
        raise ValueError("charge requires a xuan or oil paint brush")
    if s.angle and canvas.paper == "plain":
        raise ValueError("angle requires material paper")


def _ordered(strokes, canvas):
    """Validate as we consume the iterable, including duplicates in generators."""
    seen = set()
    for s in strokes:
        if not isinstance(s, Stroke):
            raise ValueError("expected strokes")
        _validate_paint(s, canvas)
        if s.mark.id in seen:
            raise ValueError("duplicate mark id")
        seen.add(s.mark.id)
        canvas.check(s.mark.xy)
        yield s


def render(strokes: Iterable[Stroke], canvas: Canvas = DEFAULT) -> bytes:
    """Render a finite score in order to packed RGB, top row first."""
    return _raster(tuple(_ordered(strokes, canvas)), canvas)


def _bounds(mark, transform):
    # Shape-preserving spans stay within their control extents. At full
    # pressure the contact radius is at most the scaled half-width.
    ox, oy, scale = transform
    x, y = mark.xy[::2], mark.xy[1::2]
    pad = max(mark.w) * scale + 1
    return (floor(ox + min(x)*scale - pad), floor(oy + min(y)*scale - pad),
            ceil(ox + max(x)*scale + pad), ceil(oy + max(y)*scale + pad))


def _repaint(previous, rgb, items, canvas):
    """Replay from white inside the union of old and new footprints."""
    if canvas.paper != "plain":
        # Transfer and raking light can affect pixels outside both old and
        # new bounds. RGB alone cannot seed a material continuation.
        return render(items, canvas)
    old = {s.mark.id: s for s in previous}
    new = {s.mark.id: s for s in items}
    if [k for k in old if k in new] != [k for k in new if k in old]:
        return _raster(items, canvas)
    transform = canvas.transform
    width, height = canvas.pixels
    l, t, r, b = width, height, 0, 0
    for source, other in ((old, new), (new, old)):
        for key, stroke in source.items():
            if stroke.opacity and other.get(key) != stroke:
                x, y, u, v = _bounds(stroke.mark, transform)
                l, t = max(0, min(l, x)), max(0, min(t, y))
                r, b = min(width, max(r, u)), min(height, max(b, v))
    if l >= r or t >= b:
        return rgb
    if (l, t, r, b) == (0, 0, width, height):
        return _raster(items, canvas)

    def intersects(s):
        x, y, u, v = _bounds(s.mark, transform)
        return x < r and y < b and u > l and v > t

    patch = _region((s for s in items if intersects(s)), canvas, (l, t, r, b))
    result = np.frombuffer(rgb, np.uint8).reshape(height, width, 3).copy()
    result[t:b,l:r] = patch
    return result.tobytes()


def _raster(items, canvas):
    if canvas.paper != "plain":
        if canvas.paper == "graphite":
            from ._graphite import render as paint
        elif canvas.paper == "xuan":
            from ._xuan import render as paint
        else:
            from ._oil import render as paint
        rgb = paint(items, canvas)
        ox, oy, _ = canvas.transform
        w, h = canvas.pixels
        if round(ox) or round(oy):
            page = np.frombuffer(rgb, np.uint8).reshape(h, w, 3).copy()
            for pad, view in ((round(oy), page), (round(ox), page.transpose(1,0,2))):
                margin = min(pad, (len(view)-1)//2)
                if margin:
                    view[:margin] = view[-margin:] = 255
            return page.tobytes()
        return rgb
    return _region(items, canvas, (0, 0, *canvas.pixels)).tobytes()


def _region(items, canvas, box):
    l, t, r, b = box
    width, height = canvas.pixels
    paper = np.full((b-t, r-l, 3), 65535, np.uint16)
    from ._opencl import select_plain
    engine, _ = select_plain()
    if engine is None:
        for stroke in items:
            if stroke.opacity:
                _paint(paper, stroke, canvas, box)
    elif getattr(engine, 'backend', None) == 'metal':
        engine.paint(paper, items, canvas, box)
    else:
        from ._tiles import paint
        paint(engine, paper, items, canvas, box)
    ox, oy, _ = canvas.transform
    for offset, size, origin, view in ((ox, width, l, paper.transpose(1, 0, 2)),
                                       (oy, height, t, paper)):
        margin = min(round(offset), (size-1)//2)
        if margin:
            view[:max(0, margin-origin)] = 65535
            view[max(0, size-margin-origin):] = 65535
    return _ENCODE[paper]
