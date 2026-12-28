"""Dry media on warm drawing paper. Store powder, never a composited preview."""
from __future__ import annotations

import numpy as np

from ._footprint import contact, _noise


def _paper(canvas):
    ox, oy, scale = canvas.transform
    w, h = canvas.pixels
    x = (np.arange(w) + .5 - ox) / scale
    tooth = np.empty((h, w), np.float32)
    # Fine pits and longer fibres. Fade unresolved relief below a pixel.
    for top in range(0, h, 128):
        band = tooth[top:top+128]
        y = (np.arange(top, top+len(band))[:, None] + .5 - oy) / scale
        band[:] = 1.6 * min(1., .86*scale) * _noise(x/.86, y/.86)
        band += .82 * min(1., 1.7*scale) * _noise(x/2.9, y/1.7)
    return tooth


def _rub(patch, strength, travel, radius):
    """Exchange powder within the contact, preferentially along the stroke."""
    rows, cols = np.nonzero(strength)
    h, w = strength.shape
    for fraction in (.18, .39, .65):
        step = max(1, round(radius * fraction))
        # Each axis exchanges at most two shares of .09 * 1.85 per donor.
        for dy, dx in ((0, step), (step, 0), (step, step), (step, -step)):
            inside = (rows+dy < h) & (cols+dx >= 0) & (cols+dx < w)
            a = rows[inside], cols[inside]
            b = a[0]+dy, a[1]+dx
            rate = .09 * np.minimum(strength[a], strength[b])
            drift = .85 * np.sign(travel[b] - travel[a])
            flux = (rate*(1+drift))[:, None] * patch[a]
            flux -= (rate*(1-drift))[:, None] * patch[b]
            patch[a] -= flux
            patch[b] += flux


def _spread(field, ys, xs, shape, radius):
    """Loose dust scatters beyond the core before catching on paper peaks."""
    # Two box passes per axis approximate a soft footprint. Only expand
    # within the sheet, even for a nib wider than the design.
    y = slice(max(0, ys.start-2*radius), min(shape[0], ys.stop+2*radius))
    x = slice(max(0, xs.start-2*radius), min(shape[1], xs.stop+2*radius))
    out = np.zeros((y.stop-y.start, x.stop-x.start), np.float32)
    out[ys.start-y.start:ys.stop-y.start, xs.start-x.start:xs.stop-x.start] = field
    for axis in (out, out.T):
        pos = np.arange(len(axis))
        lo, hi = np.maximum(0, pos-radius), np.minimum(len(axis), pos+radius+1)
        # Limit the working set on long diagonal strokes.
        width = 262144 // len(axis)
        for first in range(0, axis.shape[1], width):
            strip = axis[:, first:first+width]
            total = np.zeros((len(axis)+1, strip.shape[1]), np.float64)
            for _ in range(2):
                np.cumsum(strip, axis=0, out=total[1:], dtype=np.float64)
                strip[:] = (total[hi] - total[lo]) / (2*radius+1)
    return out, y, x


def _mark(powder, tooth, stroke, canvas):
    pen = stroke.mark.pen
    aspect = {"side": 1.35, "coal": 1.16}.get(pen, 1.)
    ys, xs, coverage, pressure, travel, cross = contact(stroke, canvas, aspect=aspect)
    radius = canvas.transform[2] * np.mean(stroke.mark.w)
    if pen == "rub":
        _rub(powder[ys, xs], coverage * pressure * stroke.opacity, travel, radius)
        return

    if pen in ("side", "coal"):
        if pen == "side":
            load = 1.79 * pressure**2.38
            reach = round(radius * 1.1)
        else:
            load = 2.73 * pressure**2.2
            reach = round(radius * .67)
        field, ys, xs = _spread(coverage * load, ys, xs, tooth.shape, reach)
        at = np.nonzero(field)
        amount = field[at]
        texture = 1.25 - np.minimum(1, amount)
    else:
        if pen == "lift":
            # A pliant eraser feathers its contact. Firm pressure can still
            # clear the entire core down to the untouched stock.
            pickup, ys, xs = _spread(coverage * pressure**2.3, ys, xs, tooth.shape,
                                     round(radius * .24))
            powder[ys, xs] *= (1 - stroke.opacity * pickup)[:, :, None]
            return
        at = np.nonzero(coverage)
        p = pressure[at]
        if pen == "dry":
            texture = 3.4
            amount = coverage[at] * .94 * p
        else:  # HB, including ordinary linework on this stock
            texture = (1.25-p) * 1.62
            edge = np.minimum(1, np.abs(cross[at]))
            amount = coverage[at] * 1.94 * p**3.1 * (1 - .32*edge**2)

    # Light strokes catch the peaks. Firmer contact seats powder in the
    # hollows too. Filled areas offer less bite to subsequent passes.
    patch = powder[ys, xs]
    old = patch[at]
    relief = tooth[ys, xs][at]
    grip = np.maximum(0, 1 + texture*relief)
    mass = stroke.opacity * amount * grip / (1 + .18*old[:, 0])
    pigment = np.asarray(stroke.rgb, np.float32) + max(0, 18-max(stroke.rgb))
    old[:, 0] += mass
    old[:, 1:] += mass[:, None] * pigment
    patch[at] = old


def render(strokes, canvas) -> bytes:
    tooth = _paper(canvas)
    # Total mass, then the three pigment moments (mass times each channel).
    powder = np.zeros((*tooth.shape, 4), np.float32)
    for stroke in strokes:
        if stroke.opacity:
            _mark(powder, tooth, stroke, canvas)

    rgb = np.empty((*tooth.shape, 3), np.uint8)
    for top in range(0, len(rgb), 128):
        band = slice(top, top+128)
        mass, tint = powder[band, :, :1], powder[band, :, 1:]
        np.divide(tint, mass, out=tint, where=mass > 0)
        paper = np.array([249, 242, 230], np.float32) + 5*tooth[band, :, None]
        # Transmission falls exponentially as powder builds up.
        color = tint + (paper - tint) * np.exp(-mass)
        rgb[band] = np.rint(color).clip(0, 255)
    return rgb.tobytes()
