"""Recipe 2 on xuan: persistent per-tool charge, water and optical density.

Each render owns its entire mutable page. Contact geometry is sampled by the
existing brush. Quantized inputs let the OpenCL and NumPy paths agree exactly.
"""
from contextlib import ExitStack
from hashlib import sha256
from math import ceil, exp, hypot, log

import numpy as np

from . import _opencl
from ._footprint import contact, _noise
from ._xuan import _fibres

# Packed optical depths (10 bits per channel) and absolute drying deadlines.
_DEPTH = tuple(round(-180 * log((v+1)/256)) for v in range(256))
_LIGHT = np.array([round(256*exp(-v/180)-1) for v in range(1024)], np.uint8)
_NIB = {'ink': 0, 'wash': 1, 'side': 2, 'dry': 3, 'split': 4, 'lift': 5}


def _mul(a, b):
    return (a*b+127)//255


def _paper(canvas):
    w, h = canvas.pixels
    ox, oy, scale = canvas.transform
    stock = np.empty((h, w, 2), np.uint8)
    stock[:, :, 0] = np.rint((_fibres(canvas)+1)*127.5)
    x = (np.arange(w)+.5-ox)/scale
    for top in range(0, h, 128):
        y = (np.arange(top, min(h, top+128))[:, None]+.5-oy)/scale
        size = _noise(x/23, y/18)+.55*_noise(x/8, y/6)
        stock[top:top+128, :, 1] = np.clip(np.rint(128+196*size), 0, 255)
    return stock


def _blur(field, step):
    """One separable 1:2:1 pass with zero extension and a single rounding."""
    a = field * 2
    a[step:] += field[:-step]
    a[:-step] += field[step:]
    b = a * 2
    b[:, step:] += a[:, :-step]
    b[:, :-step] += a[:, step:]
    return (b+8)//16


class _Reference:
    def __init__(self, grain):
        self.grain = grain
        self.state = np.zeros(grain.shape, np.uint32)

    def water(self, box, amount, clock):
        l, t, r, b = box
        end = self.state[t:b, l:r, 1]
        end[:] = np.minimum(clock+255, np.maximum(clock, end)+amount)

    def ink(self, box, fields, args, steps):
        l, t, r, b = box
        clock, pen, start, stop, opacity, *depth = args
        layer, deadline = self.state[t:b, l:r].transpose(2, 0, 1)
        old = np.maximum(deadline.astype(np.int32)-clock, 0)
        grain, sizing = self.grain[t:b, l:r].astype(np.int32).transpose(2, 0, 1)
        edge, pressure, travel, cross = fields.astype(np.int32).transpose(2, 0, 1)
        alpha = _mul(edge, opacity)
        if pen == 5:
            water = _mul(old, 255-alpha)
        else:
            load = start-_mul(start-stop, travel)
            ink = _mul(load, 184+pressure//4)
            fluid = _mul(load, load)
            if pen == 1:
                ink = _mul(ink, 178+grain//3)
                mobility = 222
                fluid = np.minimum(4*load, 200+load//5)
            elif pen == 2:
                ink = _mul(ink, 122+cross//16)
                mobility = 66
            elif pen in (3, 4):
                period = 166 if pen == 3 else 384
                band = (cross+travel//3+grain//4) % period
                ridges = np.abs(2*band-period)*255//period
                ink = _mul(ink, np.clip(2*ridges+grain-238, 0, 255))
                mobility = 9 if pen == 3 else 24
            else:
                mobility = 62
                band = (cross+travel//3+grain//6) % 180
                ridges = np.abs(2*band-180)*255//180
                loss = _mul(np.clip(320-2*pressure, 0, 255),
                            np.clip(290-grain//2-2*ridges, 0, 255))
                ink = _mul(ink, 255-loss)
            ink = np.minimum(255, _mul(ink, 212+grain//3))
            mass = _mul(alpha, 255-_mul(255-ink, 255-ink))
            mobile = _mul(mass, np.minimum(254, _mul(fluid, mobility)+_mul(old, 196)))
            free = np.stack((mobile, _mul(alpha, _mul(fluid, mobility))), axis=2)*8
            for step in steps:
                free = _blur(free, step)
            spread, damp = ((free+4)//8).transpose(2, 0, 1)
            gain = np.clip(2*grain+sizing-114, 32, 490) if pen == 1 else 183+grain*9//16
            alpha = np.minimum(255, mass-mobile+_mul(spread, gain))
            water = np.minimum(255, old+damp)
        packed = np.zeros_like(layer)
        for i, target in enumerate(depth):
            prev = ((layer >> (10*i)) & 1023).astype(np.int32)
            mixed = (prev*(255-alpha)+target*alpha+127)//255
            packed |= mixed.astype(np.uint32) << (10*i)
        layer[:] = packed
        deadline[:] = clock+water

    def finish(self, clock, margins):
        mx, my = margins
        packed, end = self.state.transpose(2, 0, 1)
        result = np.full_like(packed, 0xa5000000)
        grain = self.grain[:, :, 0].astype(np.int32)
        for i, white in enumerate((249, 247, 240)):
            tint = white+grain//32-4
            value = _LIGHT[(packed >> (10*i)) & 1023].astype(np.int32)
            result |= _mul(value, tint).astype(np.uint32) << (8*i)
        packed[:] = result
        end[:] = np.maximum(end, clock)-clock
        for pad, view in ((mx, self.state.transpose(1, 0, 2)), (my, self.state)):
            if pad:
                view[:pad] = view[-pad:] = (0xa5ffffff, 0)
        return self.state


def _deposit(page, stroke, canvas, charge, clock, extra=()):
    m = stroke.mark
    pen = _NIB[m.pen]
    aspect = {'side': 2.4, 'split': 1.8, 'dry': 1.35}.get(m.pen, 1.)
    ys, xs, cover, pressure, travel, cross = contact(stroke, canvas, aspect=aspect)
    length = sum(hypot(x-u, y-v) for x,y,u,v in zip(m.xy[::2], m.xy[1::2], m.xy[2::2], m.xy[3::2]))
    cost = length * (.55+sum(m.w)/len(m.w)/32) * stroke.opacity
    remaining = charge*exp(-cost/1100) if pen != 5 else charge
    radius = min(48, 3.7+.53*max(m.w)) if pen == 1 else 2.5
    pad = max(1, round(radius*canvas.transform[2])) if pen != 5 else 0
    steps = []
    while sum(steps) < pad:
        steps.append(min(pad-sum(steps), 1 << len(steps)))
    w,h = canvas.pixels
    l,t = max(0, xs.start-pad), max(0, ys.start-pad)
    r,b = min(w, xs.stop+pad), min(h, ys.stop+pad)
    fields = np.zeros((b-t, r-l, 4), np.uint16)
    core = fields[ys.start-t:ys.stop-t, xs.start-l:xs.stop-l]
    for i, src in enumerate((cover, pressure, travel)):
        core[:, :, i] = np.rint(np.clip(src, 0, 1)*255)
    core[:, :, 3] = np.rint((np.clip(cross, -2, 2)+2)*1024)
    depth = (0, 0, 0) if pen == 5 else tuple(_DEPTH[v] for v in stroke.rgb)
    args = (clock, pen, round(255*charge), round(255*remaining), round(255*stroke.opacity), *depth)
    page.ink((l,t,r,b), fields, args+extra, steps)
    return remaining


def render(pairs, canvas):
    """Replay validated, resolved actions. Positions refer to half-open design boxes."""
    if canvas.paper != 'xuan':
        raise ValueError('wet recipe requires xuan paper')
    with ExitStack() as stack:
        return _replay(pairs, canvas, stack)


def _replay(pairs, canvas, stack):
    engine, reason = _opencl.select()
    w,h = canvas.pixels
    ox,oy,scale = canvas.transform
    margins = (min(round(ox), (w-1)//2), min(round(oy), (h-1)//2))
    grain = _paper(canvas)
    if engine is not None:
        from .wet_runtime import Page
        page = Page(stack, grain, _LIGHT)
    else:
        page = _Reference(grain)
    tools = {}
    clock = count = 0
    for action, stroke in pairs:
        kind = action['kind']
        if kind == 'wet':
            x,y,u,v = action['box']
            box = (ceil(ox+x*scale-.5), ceil(oy+y*scale-.5),
                   ceil(ox+u*scale-.5), ceil(oy+v*scale-.5))
            amount = round(255*action['water'])
            if amount and box[0] < box[2] and box[1] < box[3]:
                page.water(box, amount, clock)
            continue
        tool = action.get('tool', 'default')
        charge = tools.get(tool, 1.)
        if kind == 'dip':
            tools[tool] = action['amount']
        elif kind == 'blot':
            tools[tool] = max(0., charge-action['amount'])
        elif kind == 'paint':
            if not stroke.opacity:
                continue
            if stroke.charge is not None:
                charge = stroke.charge
            if charge or stroke.mark.pen == 'lift':
                charge = _deposit(page, stroke, canvas, charge, clock)
                count += 1
                clock += 24
            tools[tool] = charge
        else:
            raise ValueError('unsupported xuan action')
    state = page.finish(clock, margins)
    color, water = state.transpose(2, 0, 1)
    if np.any(color >> 24 != 0xa5) or water.max() > 255:
        raise RuntimeError('invalid xuan readback')
    rgb = color.copy().view(np.uint8).reshape(h, w, 4)[:, :, :3].tobytes()
    wetness = water.astype(np.uint8)
    backend = 'gpu' if engine is not None else 'cpu'
    info = dict(recipe=2, backend=backend, device=page.device if engine else 'NumPy',
                reason=reason, tools=tools, contact=backend if count else None,
                medium=backend, display=backend, strokes=count, clock=clock,
                wet_pixels=int(np.count_nonzero(wetness)), water_sum=int(wetness.sum()),
                water_sha256=sha256(wetness).hexdigest(), rgb_sha256=sha256(rgb).hexdigest(),
                kernels=page.kernels if engine else 0)
    return rgb, info
