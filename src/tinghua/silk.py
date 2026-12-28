"""Recipe 3: woven silk with bounded dye washes and optical-depth mixing.

A sealed rectangle labels pixels until that action is edited out. A brush
belongs to the region of its first control point, even if the path leaves it.
Last seal wins at overlaps. This is a dye boundary, not an edit permission.
"""
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from math import ceil

import numpy as np

from . import _opencl
from .wet import _DEPTH, _LIGHT, _mul, _blur, _deposit
from .wet_runtime import Page


@lru_cache(maxsize=1)
def _program():
    return _opencl._Engine('silk.cl')


def _weave(canvas):
    """Two offset thread families, anchored to the design grid."""
    w,h = canvas.pixels
    ox,oy,scale = canvas.transform
    x = (np.arange(w)+.5-ox)/scale
    y = (np.arange(h)+.5-oy)/scale
    warp = np.cos(x*2*np.pi/3.2).astype(np.float32)
    weft = np.cos(y*2*np.pi/3.7).astype(np.float32)[:, None]
    thread = np.empty((h,w,2), np.uint8)
    rng = np.random.default_rng(910)
    for top in range(0, h, 128):
        band = thread[top:top+128]
        fill = weft[top:top+128]
        noise = rng.integers(-20, 21, size=band.shape[:2], dtype=np.int16)
        band[:, :, 0] = np.rint(128+min(1, scale)*(38*warp+31*fill+24*warp*fill)+noise)
        band[:, :, 1] = np.rint(128+min(1, scale)*(56*warp-46*fill)+noise)
    return thread


class _Silk:
    def __init__(self, thread):
        self.thread = thread
        self.state = np.zeros((*thread.shape[:2], 4), np.uint32)

    def water(self, box, amount, clock, seal):
        l,t,r,b = box
        patch = self.state[t:b, l:r]
        end = patch[:, :, 1]
        end[:] = np.minimum(clock+255, np.maximum(clock, end)+amount)
        if seal:
            patch[:, :, 2] = seal

    def ink(self, box, fields, args, steps):
        l,t,r,b = box
        clock, pen, start, stop, opacity = args[:5]
        first, second, ratio, zone = args[5:8], args[8:11], args[11], args[12]
        layer, end, labels, _ = self.state[t:b, l:r].transpose(2, 0, 1)
        inside = labels == zone
        old = np.maximum(0, end.astype(np.int32)-clock)
        g, sizing = self.thread[t:b, l:r].astype(np.int32).transpose(2, 0, 1)
        edge, pressure, travel, cross = fields.astype(np.int32).transpose(2, 0, 1)
        alpha = _mul(edge, opacity)*inside
        if pen == 5:
            water = _mul(old, 255-alpha)
            scatter = alpha
        else:
            load = start-_mul(start-stop, travel)
            mass = _mul(alpha, _mul(load, 176+pressure*79//255))
            if pen == 1:
                mass = _mul(mass, 233-travel//3)
            elif pen == 2:
                mass = _mul(mass, 125+cross//32)
            elif pen in (3, 4):
                width = 154 if pen == 3 else 336
                ridges = np.abs(2*((cross+travel//4+sizing//5) % width)-width)*255//width
                mass = _mul(mass, np.clip(2*ridges+g-210, 0, 255))
            fraction = np.minimum(248, (80 if pen == 1 else 7)+old*3//4)
            mobile = _mul(mass, fraction)
            free = np.stack((mobile, _mul(mass, 100 if pen == 1 else 18)), axis=2)*8
            for step in steps:
                free = _blur(free, step)
                free[~inside] = 0
            spread, damp = ((free+4)//8).transpose(2, 0, 1)
            water = np.minimum(255, old+damp)
            alpha = np.minimum(255, _mul(mass-mobile+spread, 221+sizing//4))
            scatter = _mul(alpha, 64+3*alpha//4)
        packed = np.zeros_like(layer)
        for i,(a,b) in enumerate(zip(first, second)):
            dye = (a*(4096-ratio)+b*ratio+2048)//4096 if pen != 5 else 0
            prev = ((layer >> (10*i)) & 1023).astype(np.int32)
            density = np.minimum(1023, (prev*(255-scatter)+dye*alpha+127)//255)
            packed |= density.astype(np.uint32) << (10*i)
        layer[:] = packed
        end[:] = clock+water

    def finish(self, clock, margins):
        dye, end, _, rgb = self.state.transpose(2, 0, 1)
        g = self.thread[:, :, 0].astype(np.int32)
        rgb[:] = 0xa5000000
        for i, white in enumerate((246, 238, 219)):
            value = _LIGHT[(dye >> (10*i)) & 1023].astype(np.int32)
            rgb |= _mul(value, white+g//16-8).astype(np.uint32) << (8*i)
        end[:] = np.maximum(end, clock)-clock
        for pad, view in ((margins[0], self.state.transpose(1, 0, 2)), (margins[1], self.state)):
            if pad:
                view[:pad] = view[-pad:] = (0, 0, 0, 0xa5ffffff)
        return self.state


def render(pairs, canvas):
    """Render resolved actions on xuan-format geometry using silk recipe 3."""
    if canvas.paper != 'xuan':
        raise ValueError('silk requires xuan geometry')
    engine, reason = _opencl.select()
    thread = _weave(canvas)
    with ExitStack() as stack:
        page = Page(stack, thread, _LIGHT, program=_program(), channels=4) if engine else _Silk(thread)
        return _replay(pairs, canvas, page, engine, reason)


def _replay(pairs, canvas, page, engine, reason):
    w,h = canvas.pixels
    ox,oy,scale = canvas.transform
    margins = (min(round(ox), (w-1)//2), min(round(oy), (h-1)//2))
    tools, seals = {}, []
    clock = count = mixed = 0
    for action, stroke in pairs:
        kind = action['kind']
        if kind == 'wet':
            x,y,u,v = action['box']
            box = (ceil(ox+x*scale-.5), ceil(oy+y*scale-.5),
                   ceil(ox+u*scale-.5), ceil(oy+v*scale-.5))
            seal = 0
            if action.get('seal'):
                seals.append((x,y,u,v))
                seal = len(seals)
            if box[0] < box[2] and box[1] < box[3]:
                page.water(box, round(255*action['water']), clock, seal)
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
                a,b = stroke.mark.xy[:2]
                zone = next((i+1 for i in reversed(range(len(seals)))
                             if seals[i][0] <= a < seals[i][2] and seals[i][1] <= b < seals[i][3]), 0)
                second, ratio = (0,0,0), 0
                if action.get('mode', 'glaze') == 'mix':
                    if stroke.mark.pen == 'lift':
                        raise ValueError('cannot mix dye while lifting')
                    second = tuple(_DEPTH[v] for v in action['second'])
                    ratio = round(4096*action['ratio'])
                    mixed += 1
                charge = _deposit(page, stroke, canvas, charge, clock, (*second, ratio, zone))
                count += 1
                clock += 24
            tools[tool] = charge
        else:
            raise ValueError('unsupported silk action')
    state = page.finish(clock, margins)
    dye, water, labels, color = state.transpose(2, 0, 1)
    if (np.any(color >> 24 != 0xa5) or water.max() > 255
            or dye.max() >= 1 << 30 or labels.max() > len(seals)):
        raise RuntimeError('invalid silk readback')
    rgb = color.copy().view(np.uint8).reshape(h, w, 4)[:, :, :3].tobytes()
    wetness = water.astype(np.uint8)
    backend = 'gpu' if engine is not None else 'cpu'
    info = dict(recipe=3, backend=backend, device=page.device if engine else 'NumPy',
                reason=reason, tools=tools, contact=backend if count else None,
                medium=backend, display=backend, stock='silk', strokes=count, clock=clock,
                wet_pixels=int(np.count_nonzero(wetness)), water_sum=int(wetness.sum()),
                water_sha256=sha256(wetness).hexdigest(), rgb_sha256=sha256(rgb).hexdigest(),
                dye_sha256=sha256(dye.copy()).hexdigest(), seals=len(seals),
                seal_sha256=sha256(labels.copy()).hexdigest(), sealed_pixels=int(np.count_nonzero(labels)),
                mixed_strokes=mixed, kernels=page.kernels if engine else 0)
    return rgb, info
