"""Wet oil. Store the paint surface separately from the light falling on it."""
from math import ceil, dist, exp

import numpy as np

from ._footprint import contact
from .brush import _DECODE, _ENCODE


def _ground(canvas):
    return _DECODE[list(canvas.ground or (249, 247, 240))].astype(np.uint16)


# Contact aspect, default load, film thickness, pickup at full pressure.
_TOOLS = {
    "blade": (4.5, .85, 1.15, .86),
    "hog": (1.65, .80, .75, .42),
    "ink": (1., .90, .50, .22),
    "side": (2.4, .68, .48, .49),
    "dry": (1.35, .37, .36, .31),
    "lift": (1., 0., 0., 0.),
}


def _bands(shape):
    rows, cols = shape
    step = 131072 // max(cols, 1)
    for y in range(0, rows, step):
        yield slice(y, min(y + step, rows))


def _profile(pen, cross, travel):
    if pen == "blade":
        # Two beads squeezed out either side of a nearly level knife face.
        return .88 + .53 * np.exp(-((abs(cross) - .87) / .09)**2)
    if pen in ("hog", "dry"):
        # Tufts follow the stroke, with some splay over the length of the mark.
        x = 26 * cross + .7 * np.sin(8 * cross + 5 * travel)
        strands = .68 + .26 * np.sin(x) + .18 * np.sin(2.37 * x + .4)
        strands += .14 * np.sin(1.65*x + np.sin(x + 13*travel)) + .08 * np.sin(3*x - 7*travel)
        return strands if pen == "hog" else np.maximum(0, 1.8 * strands - 1)
    return np.ones_like(cross)


def _reservoir(h, color, coverage, pressure, travel, cross, count, decay, pickup, pen):
    """Collect old paint before writing. Keep five separate tracks across the tool."""
    bins = count * 5
    sums = np.zeros((bins, 5), np.float64)
    for b in _bands(h.shape):
        rows, cols = np.nonzero(coverage[b] > 0)
        t, x = travel[b][rows, cols], cross[b][rows, cols]
        along = np.minimum((t * count).astype(np.int32), count - 1)
        index = along * 5 + np.clip(((x + 1) * 2.5).astype(np.int32), 0, 4)
        weight = coverage[b][rows, cols]
        cut = pickup * pressure[b][rows, cols] * np.minimum(1, _profile(pen, x, t))
        mass = weight * cut * h[b][rows, cols]
        sums[:, 0] += np.bincount(index, weight, bins)
        sums[:, 1] += np.bincount(index, mass, bins)
        for i in range(3):
            sums[:, 2+i] += np.bincount(index, mass * color[b][rows, cols, i], bins)

    # The reservoir entering bin i contains only pigment picked up upstream.
    carried = np.zeros((count + 1, 5, 4), np.float32)
    # Some of the scraped film stays on the tool instead of being laid back down.
    samples = (.65 * sums[:, 1:] / np.maximum(1, sums[:, :1])).reshape(count, 5, 4)
    for i in range(count):
        carried[i+1] = decay * carried[i] + (1 - decay) * samples[i]
    return carried


def _load(carried, t, x):
    # Interpolate behind the tip, so pigment cannot bleed ahead of contact.
    u = np.maximum(0, t * (len(carried) - 1) - 1)
    v = np.clip(2.5*x + 2, 0, 4)
    i = u.astype(np.int32)
    j = np.minimum(3, v.astype(np.int32))
    du, dv = (u - i.astype(np.float32))[:, None], (v - j.astype(np.float32))[:, None]
    a = (1 - dv) * carried[i, j] + dv * carried[i, j+1]
    b = (1 - dv) * carried[i+1, j] + dv * carried[i+1, j+1]
    return (1 - du) * a + du * b


def _paint(height, color, stroke, canvas):
    mark = stroke.mark
    pen = mark.pen
    aspect, default, thickness, pickup = _TOOLS[pen]
    ys, xs, coverage, pressure, travel, cross = contact(stroke, canvas, aspect=aspect)
    h, rgb = height[ys, xs], color[ys, xs]
    if pen == "lift":
        for b in _bands(h.shape):
            alpha = coverage[b] * stroke.opacity
            h[b] *= 1 - alpha
            rgb[b] = np.rint(rgb[b] + (_ground(canvas).astype(np.float32) - rgb[b]) * alpha[..., None])
        return

    charge = default if stroke.charge is None else stroke.charge
    pigment = _DECODE[list(stroke.rgb)].astype(np.float32)
    points = list(zip(mark.xy[::2], mark.xy[1::2]))
    length = sum(dist(a, b) for a, b in zip(points, points[1:]))
    width = max(mark.w)
    count = min(512, max(4, ceil(length / max(.6, .15 * width))))
    decay = exp(-length / (count * (4 + 1.4 * width)))
    carried = None
    if h.any():
        carried = _reservoir(h, rgb, coverage, pressure, travel, cross, count, decay, pickup, pen)
    elif not charge:
        return

    for b in _bands(h.shape):
        rows, cols = np.nonzero(coverage[b] > 0)
        t, x = travel[b][rows, cols], cross[b][rows, cols]
        p = pressure[b][rows, cols]
        alpha = coverage[b][rows, cols] * stroke.opacity
        profile = _profile(pen, x, t)
        # The old layer is pressed down even if the tool starts out empty.
        cut = pickup * p * np.minimum(1, profile)
        fresh = thickness * charge * profile * (.55 + .45*p) * (1 - .42*t)
        if pen in ("blade", "hog"):
            # Parallel ridges follow the tool through turns. Width sets the
            # pitch in design units, attenuating detail below pixel scale.
            u = x * width
            phase = u * 2.7 + .9*np.sin(u*.73 + 9*t) + .37*np.sin(31*t + u)
            corrugation = .19*np.sin(phase) + .11*np.sin(phase*1.69 + 4*t)
            fresh *= 1 + min(1, width/12) * min(1, canvas.transform[2]/1.7) * corrugation
        mix = fresh[:, None] * pigment
        film = fresh
        if carried is not None:
            load = _load(carried, t, x) * np.minimum(1, profile)[:, None]
            film = fresh + load[:, 0]
            mix += load[:, 1:]
        old = h[b][rows, cols]
        h[b][rows, cols] = old * (1 - alpha*cut) + alpha*film
        # Premultiplied pigment mass, with thin paint showing the surface below.
        paint = rgb[b][rows, cols].astype(np.float32)
        strength = alpha * (-np.expm1(-7 * film)) / np.maximum(film, 1e-8)
        paint += strength[:, None] * (mix - film[:, None] * paint)
        rgb[b][rows, cols] = np.rint(np.clip(paint, 0, 65535))


def material(strokes, canvas):
    """Return height in design units and unlit linear RGB16, in raster order."""
    w, h = canvas.pixels
    height = np.zeros((h, w), np.float32)
    color = np.full((h, w, 3), _ground(canvas), np.uint16)
    for stroke in strokes:
        if stroke.opacity:
            _paint(height, color, stroke, canvas)
    return height, color


def illuminate(height, color, canvas, *, light=True):
    """Read the surface without modifying it. Light comes from the upper left."""
    if not light:
        return _ENCODE[color].tobytes()
    scale = canvas.transform[2]
    distances = sorted({1, *(round(i*scale) for i in (.5, 1, 1.5, 2, 3))})
    result = np.empty(color.shape, np.uint8)
    for b in _bands(height.shape):
        h = height[b]
        # Central differences with replicated edges, including one-pixel canvases.
        y = np.arange(b.start, b.stop)
        dx = np.diff(np.pad(h, ((0, 0), (1, 1)), mode="edge"), axis=1)
        dx = (dx[:, 1:] + dx[:, :-1]) * (.9 * scale)
        dy = (height[np.minimum(y+1, len(height)-1)] - height[np.maximum(y-1, 0)]) * (.9 * scale)
        inv = 1 / np.sqrt(1 + dx*dx + dy*dy)
        slope = dx + dy
        gain = .56 + .44 * np.clip((1 + 1.25*slope) * inv, 0, 1.95)
        specular = np.clip((.864 + .356*slope) * inv, 0, 1)**32 * np.minimum(1, 3*h)
        # Trace a short ray toward the source. Never wrap around paper edges.
        shade = np.zeros_like(h)
        for d in distances:
            if d <= 0 or d >= h.shape[1] or d >= b.stop:
                continue
            start = max(d, b.start)
            target = np.s_[start-b.start:, d:]
            blocker = height[start-d:b.stop-d, :-d] - h[target] - .8*d/scale
            np.maximum(shade[target], blocker, out=shade[target])
        lightness = 1 - .36 * np.minimum(1, shade * 1.8)
        for i in range(3):
            channel = (color[b, :, i] * gain + 10500 * specular) * lightness
            result[b, :, i] = _ENCODE[np.rint(np.clip(channel, 0, 65535)).astype(np.uint16)]
    return result.tobytes()


def render(strokes, canvas):
    return illuminate(*material(strokes, canvas), canvas)
