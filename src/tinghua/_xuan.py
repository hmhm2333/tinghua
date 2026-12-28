"""Xuan paper. Pigment binds locally while the mobile fraction wicks out."""
from __future__ import annotations

from math import hypot

import numpy as np

from ._footprint import contact, _noise
from .brush import _DECODE, _ENCODE


def _wick(field, steps):
    """Successive separable binomial passes, with no wrap at paper edges."""
    for stride in steps:
        for a in (field, field.T):
            spread = .5 * a
            spread[stride:] += .25 * a[:-stride]
            spread[:-stride] += .25 * a[stride:]
            a[:] = spread


def _fibres(canvas):
    """Fixed absorbency noise with longer horizontal paper fibres."""
    width, height = canvas.pixels
    rng = np.random.default_rng(7182)
    fine = rng.random((height, width), dtype=np.float32) - .5
    coarse = fine.copy()
    _wick(coarse, (1, 2, 3))
    fine[:, 1:] += .55 * fine[:, :-1]
    return np.clip(.58 * fine + 5 * coarse, -1, 1)


def _deposit(stroke, pressure, travel, cross, grain, distance, charge):
    # Water leaves faster than bound pigment. The slower power law keeps
    # dry ink visible even many strokes after the last dip.
    pen = stroke.mark.pen
    water = charge / (1 + distance / 320) ** .78
    ink = charge / (1 + distance / 170) ** .09
    pigment = ink * (.84 + .22 * pressure) * (1 + .12 * grain)
    if pen == "wash":
        pigment *= .55 + .07 * np.clip(cross, -1, 1) + .37 * grain
    elif pen in ("dry", "split"):
        # Unequal bundles follow the signed transverse coordinate of the
        # travelling brush. The tips splay as the brush loses water.
        track = cross / (1.12 - .19 * water) + .024 * grain
        if pen == "split":
            track += .052 * np.sin(7 * travel + 5 * cross)
            strands = np.cos(15 * track) + .49 * np.sin(25 * track + 2 * travel)
            strands += .24 * np.sin(67 * track + 4 * travel)
        else:
            strands = np.cos(37 * track + 2 * travel) + .66 * np.sin(58 * track)
            strands += .46 * np.cos(17 * track - 8 * travel)
        pigment *= np.clip(.34 + .26 * pressure + .77 * strands + .97 * grain, 0, 1)
        water *= .14 if pen == "split" else .045
    elif pen == "side":
        pigment *= .74 + .21 * np.clip(cross, -1, 1)
    # Optical density saturates at high pigment loads.
    return 1 - (1 - np.minimum(pigment, 1)) ** 2, water


def render(strokes, canvas):
    """Replay in order. Only actual marks advance the paper drying clock."""
    width, height = canvas.pixels
    scale = canvas.transform[2]
    paper = np.full((height, width, 3), 65535, np.uint16)
    dry_at = np.zeros((height, width), np.float32)
    grain = _fibres(canvas)
    clock = 0
    # Evaluate both reserves from distance since the last dip, including
    # travel within the current stroke, independent of raster resolution.
    charge, spent = 1., 0.
    for stroke in strokes:
        if not stroke.opacity:
            continue
        mark = stroke.mark
        pen = mark.pen
        if stroke.charge is not None:
            charge, spent = stroke.charge, 0.
        if not charge and pen != "lift":
            continue
        aspect = {"side": 2.4, "split": 1.8, "dry": 1.35}.get(pen, 1.)
        ys, xs, coverage, pressure, travel, cross = contact(stroke, canvas, aspect=aspect)
        clock += 1
        if pen == "lift":
            amount = coverage * stroke.opacity
            dry_at[ys, xs] -= amount * np.maximum(0, dry_at[ys, xs] - clock)
            region = paper[ys, xs]
            alpha = amount[..., None]
            region[:] = np.rint(region * (1 - alpha) + 65535 * alpha)
            continue

        xy = mark.xy
        length = sum(hypot(xy[i] - xy[i-2], xy[i+1] - xy[i-1]) for i in range(2, len(xy), 2))
        cost = length * (.65 + sum(mark.w) / len(mark.w) / 12) * stroke.opacity
        density, water = _deposit(stroke, pressure, travel, cross, grain[ys, xs],
                                  spent + travel * cost, charge)
        spent += cost
        density *= coverage * stroke.opacity

        # A previously damp surface keeps more of the new ink mobile. On a
        # dry join most binds on contact and the overlap has a sharper edge.
        wet = np.maximum(0, (dry_at[ys, xs] - clock) / 6)
        mobility = .84 if pen == "wash" else .46
        if pen == "wash":
            # A flooded brush holds a larger reservoir. Paper sizing varies
            # over patches much larger than individual fibres.
            water = np.sqrt(np.sqrt(water))
            mobility = 1.23
        moving = density * np.minimum(.99, mobility * water + .65 * wet)
        spread = min(48, 3.7 + .53 * max(mark.w)) if pen == "wash" else 2.2
        pad = max(2, round(scale * spread))
        steps = [1]
        while sum(steps) < pad:
            steps.append(min(pad - sum(steps), 2 * steps[-1]))
        top, left = max(0, ys.start - pad), max(0, xs.start - pad)
        area = np.s_[top:min(height, ys.stop + pad), left:min(width, xs.stop + pad)]
        core = np.s_[ys.start-top:ys.stop-top, xs.start-left:xs.stop-left]
        flow = np.zeros_like(grain[area])
        flow[core] = moving
        _wick(flow, steps)
        # Store expiry times so untouched parts of the page dry lazily.
        lifetime = dry_at[area]
        lifetime[core] = np.maximum(lifetime[core], clock + 6 * water * coverage * stroke.opacity)
        np.maximum(lifetime, clock + 5 * flow, out=lifetime)
        # Fibre variations act on the net transfer at a wet edge, leaving
        # the already saturated interior of a broad stroke intact.
        flow[core] -= moving
        # A thirsty fibre can collect extra ink but cannot draw more than
        # the source had available to release.
        flow *= 1 + (.18 if pen == "wash" else .95) * grain[area]
        np.maximum(flow[core], -moving, out=flow[core])
        flow[core] += density
        if pen == "wash":
            ox, oy, _ = canvas.transform
            x = (left + .5 + np.arange(flow.shape[1]) - ox) / scale
            y = (top + .5 + np.arange(flow.shape[0])[:, None] - oy) / scale
            sizing = _noise(x/24, y/19) + .54*_noise(x/9, y/7)
            flow *= np.clip(1 + .57*grain[area] + .85*sizing, .24, 1.58)
        alpha = np.clip(flow, 0, 1)[..., None]
        patch = paper[area]
        color = _DECODE[list(stroke.rgb)].astype(np.float32)
        # Mix in optical density. A one-unit floor keeps black finite.
        old = np.log1p(patch.astype(np.float32))
        mixed = np.expm1(old + alpha * (np.log1p(color) - old))
        patch[:] = np.rint(mixed).clip(0, 65535)

    # The paper tint shows through all the layers, including lifted areas.
    rgb = _ENCODE[paper]
    for channel, white in zip(rgb.transpose(2, 0, 1), (249, 247, 240)):
        channel[:] = np.rint(channel * ((white + 4 * grain) / 255))
    return rgb.tobytes()
