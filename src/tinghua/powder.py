"""Graphite recipe 2. Ordered contact batches separated by conservative rubs."""
from functools import lru_cache
from hashlib import sha256
from math import ceil, floor
import numpy as np

from . import _opencl
from ._footprint import _segments, _cpu, contact
from ._graphite import _paper
from .brush import _ordered

_TILE = 16
_KIND = {"ink": 0, "hb": 0, "dry": 1, "side": 2, "coal": 3, "lift": 4}


@lru_cache(maxsize=1)
def _kernel():
    return _opencl._Engine("powder.cl")


def _trace(stroke, canvas):
    pen = stroke.mark.pen
    seg = _segments(stroke, canvas, {"side": 1.35, "coal": 1.16}.get(pen, 1.))
    if pen in ("side", "coal"):
        # Loose powder extends beyond the nominal core. A compact radial
        # profile feathers both the flank and the end caps before deposition.
        seg[:, (2, 6)] *= 2
    x, y, r = seg[:, :3].T
    dx, dy, dr = seg[:, 4:7].T
    w, h = canvas.pixels
    box = (max(0, floor(np.minimum(x-r, x+dx-r-dr).min()-.5)),
           max(0, floor(np.minimum(y-r, y+dy-r-dr).min()-.5)),
           min(w, ceil(np.maximum(x+r, x+dx+r+dr).max()+.5)),
           min(h, ceil(np.maximum(y+r, y+dy+r+dr).max()+.5)))
    return seg, box


def _dose(seg, box):
    """Accumulate the length inside each swept disk, including return passes.

    Approximate radius and force by their values at the nearest point on
    each flattened segment. Combine half-pixel sampling spread and physical
    radius in quadrature so large erasers retain their design width.
    """
    l, t, r, b = box
    dose = np.zeros((b-t, r-l))
    for x,y,radius,pressure,dx,dy,dr,dp in seg[:, :8]:
        length = np.sqrt(dx*dx+dy*dy)
        if not length:
            continue
        pad = max(radius, radius+dr)+.5
        x0, x1 = max(l, floor(min(x,x+dx)-pad)), min(r, ceil(max(x,x+dx)+pad))
        y0, y1 = max(t, floor(min(y,y+dy)-pad)), min(b, ceil(max(y,y+dy)+pad))
        u = np.arange(x0, x1)+.5-x
        v = np.arange(y0, y1)[:, None]+.5-y
        along = (u*dx+v*dy)/length
        cross = (v*dx-u*dy)/length
        fraction = np.clip(along/length, 0., 1.)
        radius_here = radius+fraction*dr
        p = pressure+fraction*dp
        reach = np.sqrt(radius_here*radius_here+.25)
        chord = np.sqrt(np.maximum(0., reach*reach-cross*cross))
        lo = np.maximum(-along, -chord)
        hi = np.minimum(length-along, chord)
        # Integrate a parabolic contact from lo to hi, so a grazing
        # touch removes less than a pass through the centre of the tip.
        mean = (chord*chord-(hi*hi+hi*lo+lo*lo)/3.)/(reach*reach)
        # Normalize by the mean 2/3 over a diameter. Dilute subpixel
        # contacts by physical width / resolved width.
        dose[y0-t:y1-t, x0-l:x1-l] += (1.5*np.maximum(0., hi-lo)*mean*p*p
                                      * radius_here/(reach*reach))
    return dose


def _soft(field, seg, l, t):
    h, w = field.shape[:2]
    for ax,ay,ar,ap,dx,dy,dr,dp,_,_,c,s,ratio in seg:
        pad = max(ar, ar+dr)+1
        x0, x1 = max(l, floor(min(ax,ax+dx)-pad)), min(l+w, ceil(max(ax,ax+dx)+pad))
        y0, y1 = max(t, floor(min(ay,ay+dy)-pad)), min(t+h, ceil(max(ay,ay+dy)+pad))
        x = np.arange(x0,x1)+.5-ax
        y = np.arange(y0,y1)[:, None]+.5-ay
        u, v = x*c+y*s, (y*c-x*s)*ratio
        a, b = dx*c+dy*s, (dy*c-dx*s)*ratio
        k = a*a+b*b-dr*dr
        f = np.clip((u*a+v*b+ar*dr)/k,0.,1.) if k>0 else float(dr>0)
        r = ar+f*dr
        du, dv = u-a*f, v-b*f
        falloff = np.maximum(0., 1.-(du*du+dv*dv)/((r+.5)*(r+.5)))
        weight = (falloff*falloff*r/(r+.5)).astype('f')
        patch = field[y0-t:y1-t, x0-l:x1-l]
        win = weight > patch[..., 0]
        np.copyto(patch[..., 0], weight, where=win)
        np.copyto(patch[..., 1], ap+f*dp, where=win)


def _deposit(state, paper, s, seg, box):
    l, t, r, b = box
    patch = state[t:b, l:r]
    kind = _KIND[s.mark.pen]
    if kind == 4:
        patch *= np.exp(-s.opacity*_dose(seg, box)).astype('f')[:, :, None]
        return
    field = np.zeros((*patch.shape[:2], 4), 'f')
    if kind in (2, 3):
        _soft(field, seg, l, t)
    else:
        _cpu(field, seg, l, t)
    at = np.nonzero(field[:, :, 0] > 0)
    cover, p, _, across = field[at].astype(float).T
    edge = np.minimum(1., np.abs(across))
    if kind == 1:
        load, texture = .94*p, 3.4
    elif kind in (2, 3):
        load = (1.79 if kind == 2 else 2.73)*p*p
        texture = 1.25-np.minimum(1., load)
    else:
        load, texture = 1.94*p*p*p*(1.-.32*edge*edge), (1.25-p)*1.62
    grip = np.maximum(0., 1.+texture*paper[t:b, l:r][at].astype(float))
    old = patch[at]
    mass = (s.opacity*cover*load*grip/(1.+.18*old[:, 0].astype(float))).astype('f')
    pigment = np.array(s.rgb, 'f') + max(0, 18-max(s.rgb))
    old[:, 0] += mass
    old[:, 1:] += mass[:, None]*pigment
    patch[at] = old


def _batch(engine, state, paper, strokes, canvas):
    """One readback per batch. Each tile visits its intersecting marks in order."""
    h, w = paper.shape
    cols = (w+_TILE-1)//_TILE
    bins = [[] for _ in range(cols*((h+_TILE-1)//_TILE))]
    records, lines = [], []
    start = 0
    for i, s in enumerate(strokes):
        seg, (l,t,r,b) = _trace(s, canvas)
        for y in range(t//_TILE, (b-1)//_TILE+1):
            for x in range(l//_TILE, (r-1)//_TILE+1):
                bins[y*cols+x].append(i)
        lines.append(seg)
        records.append((start, start+len(seg), _KIND[s.mark.pen], s.opacity, *s.rgb))
        start += len(seg)
    offsets = np.empty(len(bins)+1, np.int32)
    offsets[0] = 0
    np.cumsum([len(a) for a in bins], out=offsets[1:])
    ids = np.fromiter((i for a in bins for i in a), np.int32, int(offsets[-1]))
    engine.run(state, [paper, np.concatenate(lines), np.array(records, float), offsets, ids],
               (w, h, _TILE, 0))


def _rub(state, s, canvas, engine):
    ys, xs, cover, pressure, travel, _ = contact(s, canvas)
    strength = (cover*pressure)*np.float32(s.opacity)
    patch = state[ys, xs]
    src = patch.copy()
    h, w = strength.shape
    step = max(1, round(.35*canvas.transform[2]*np.mean(s.mark.w)))
    if engine:
        # The input copy is immutable. No thread reads another thread's output.
        result = np.empty_like(src)
        dummy = np.zeros(1, np.int32)
        engine.run(result, [strength, src, np.ascontiguousarray(travel), dummy, dummy],
                   (w, h, step, 1))
        patch[:] = result
        return
    # Symmetric exchange, with a bias in the direction of motion. Each
    # donor transfers at most 4 * 1.5/8 of its powder and colour moments.
    for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
        if abs(dx) >= w or abs(dy) >= h:
            continue
        a = np.s_[max(0,-dy):min(h,h-dy), max(0,-dx):min(w,w-dx)]
        b = np.s_[max(0,dy):min(h,h+dy), max(0,dx):min(w,w+dx)]
        rate = .125*np.minimum(strength[a], strength[b])
        bias = .5*np.sign(travel[b]-travel[a])
        patch[a] += rate[..., None]*((1-bias[..., None])*src[b]-(1+bias[..., None])*src[a])


def _material(strokes, canvas, engine, paper=None):
    if paper is None:
        paper = _paper(canvas)
    state = np.zeros((*paper.shape, 4), 'f')
    batch = []
    calls = 0
    for s in strokes:
        if not s.opacity:
            continue
        if s.mark.pen == "rub":
            if batch:
                _batch(engine, state, paper, batch, canvas)
                batch.clear()
                calls += 1
            _rub(state, s, canvas, engine)
            calls += 1
        elif engine:
            batch.append(s)
        else:
            _deposit(state, paper, s, *_trace(s, canvas))
            calls += 1
    if batch:
        _batch(engine, state, paper, batch, canvas)
        calls += 1
    return state, paper, calls


def _display(state, paper, base=None):
    image = np.empty((*paper.shape, 3), np.uint8)
    for top in range(0, len(paper), 128):
        sl = slice(top, top+128)
        m = state[sl, :, :1]
        tint = np.divide(state[sl, :, 1:], m, out=np.zeros_like(state[sl, :, 1:]), where=m>0)
        stock = np.array([249,242,230], 'f')+5*paper[sl, :, None] if base is None else base[sl]
        image[sl] = np.rint(tint+(stock-tint)*np.exp(-m)).clip(0, 255)
    return image.tobytes()


def render(pairs, canvas, *, textured=False):
    """Paint actions only. Powder is carried on paper, not in an ink reservoir."""
    if canvas.paper != "graphite":
        raise ValueError("powder requires graphite paper")

    def marks():
        for action, stroke in pairs:
            if action["kind"] != "paint":
                raise ValueError("graphite only supports paint")
            yield stroke

    strokes = tuple(_ordered(marks(), canvas))
    device, reason = _opencl.select()
    engine = _kernel() if device is not None else None
    base = tooth = None
    if textured:
        from .stock import fields
        base,relief,_ = fields(canvas)
        # Graphite uses the neutral sheet value as the index of a warm stock.
        level = np.arange(256)[:,None]
        tint = np.clip((level-18)/215,0,1)*(15,-3,-26)
        palette = np.floor(level+tint+.5).clip(0,255).astype(np.uint8)
        base = palette[base[:,:,0]]
        tooth = relief.astype(np.float32)*(.63/1024)
    state, paper, calls = _material(strokes, canvas, engine, tooth)
    info = dict(backend="gpu" if engine else "cpu", device=engine.name if engine else reason,
                recipe=4 if textured else 2, strokes=len(strokes), material_passes=calls,
                mass=float(state[:, :, 0].sum(dtype=float)), state_sha256=sha256(state).hexdigest(),
                stock="cpu", display="cpu")
    return _display(state, paper, base), info
