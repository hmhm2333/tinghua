"""Oil recipe 2. Wet film in Q10 design units, unlit linear RGB16.

Contact, removal, film mixing and side light are independent pixel passes.
The host reduces removed pigment in travel order across five separate lanes.
An explicit charge or dip replaces the load. A blot drains it. With no reload,
both remaining fresh paint and picked-up colour follow the tool, not the owner.
"""
from functools import lru_cache
from hashlib import sha256
from math import ceil, exp, hypot

import numpy as np

from . import _opencl
from ._footprint import contact
from ._oil import _TOOLS, _ground
from .brush import _DECODE, _ENCODE, _validate_paint


@lru_cache(maxsize=1)
def _kernel():
    return _opencl._Engine("impasto.cl")


def _grain(u):
    """Interpolate a non-periodic track profile across the working edge."""
    i, t = np.divmod(u, 256)

    def knot(n):
        x = n * 157 + 17
        return ((x * x % 65521) * 113 % 509) - 254

    return (knot(i) * (256-t) + knot(i+1) * t + 65536) // 256 - 256


def _cut(old, field, args):
    pen, width, detail, pickup, load, end, depth, opacity = args[:8]
    a, p, t, x = field.T
    alpha = a * opacity // 1024
    if pen == 3:
        return np.column_stack((old[:, 3] * alpha // 1024, alpha, 0*a, 0*a))
    profile = 1024
    if pen:
        # Fine channels are tied to design width. Broad undulations survive
        # minification, and the narrow rim is squeezed above the knife face.
        u = (x+1024) * width // 1024
        wander = _grain(t*3 + u//7)
        wide = _grain(u//5 + t//6)
        fine = _grain(u + wide//3 + wander//4 + 160 + t//5)
        relief = wide*3//4 + fine*detail//1024
        if pen == 1:
            rim = np.maximum(0, 520 - 4*np.abs(np.abs(x)-880))
            profile = 905 + rim + relief
        else:
            profile = np.maximum(0, 775 + relief * (3 if pen == 4 else 2))
    # Raised lips escape the full pressure of the blade belly.
    if args[11]:
        # The weave catches thin paint. Built-up film gradually buries it.
        tooth = args[13:] * 1024 // (1024 + old[:, 3])
        # Move the broad paint bundles with the knife, not the canvas grid.
        along = t*args[12]//1024
        u = (x+1024)*min(7168,width+1024)//1024 + 512 + p//3
        u += _grain(along+u//8)//2
        bundle = _grain(u//4 + along//9)
        groove = _grain(u + along//6 + bundle//2)
        profile = np.clip(1000 + (profile-1024)//3 + bundle + groove + x//6 + tooth//16, 80, 2048)
        alpha = alpha*np.clip(964 + p//6 + tooth//14 + groove//3, 0, 1024)//1024
        pickup = pickup*2//5
    face = np.clip(1810-profile, 300, 1024) if pen == 1 else np.minimum(1024, profile)
    press = pickup * p // 1024 * face // 1024
    removed = old[:, 3] * (alpha * press // 1024) // 1024
    fresh = (load * (1024-t) + end * t) // 1024
    fresh = fresh * depth // 1024 * profile // 1024 * (560 + p*464//1024) // 1024
    return np.column_stack((removed, alpha, fresh, np.minimum(1024, profile) + 0*a))


def _mix(old, cut, carried, args):
    removed, alpha, fresh, factor = cut.T
    result = np.empty_like(old)
    result[:, 3] = old[:, 3] - removed
    pigment = args[8:11]
    if args[0] == 3:
        if args[11]:
            pigment = args[13:].reshape(-1,3)
        result[:, :3] = (old[:, :3]*(1024-alpha[:, None]) + pigment*alpha[:, None]) // 1024
        return result
    stain = carried[:, 3] * factor // 1024
    film = fresh + stain
    result[:, 3] = np.minimum(65535, result[:, 3] + alpha * film // 1024)
    tint = (fresh[:, None]*pigment + stain[:, None]*carried[:, :3]) // np.maximum(1, film[:, None])
    cover = alpha * np.minimum(1024, film*8192 // (7*film+170)) // 1024
    result[:, :3] = (old[:, :3]*(1024-cover[:, None]) + tint*cover[:, None]) // 1024
    return result


def _carry(old, cut, field, stored, count, decay):
    """Advect only upstream pickup. Compute pixel sums before replacing any film."""
    t, x = field[:, 2], field[:, 3]
    section = np.minimum(count-1, t*count//1024)
    lane = np.minimum(4, (x+1024)*5//2048)
    index = section*5 + lane
    if not cut[:, 0].any() and not stored.any():
        return np.zeros_like(old), stored
    # Each bin's pickup is averaged over contact area, not over painted pixels.
    # Cap transfer to the tool and leave part of the scraped mass on the rag.
    def sums(values):
        return np.bincount(index, values, minlength=count*5).reshape(count, 5)

    area = np.maximum(1, sums(cut[:, 1]))
    mass = np.minimum(cut[:, 1], cut[:, 0])
    samples = np.stack([sums(mass.astype(float)*old[:, i]) for i in range(3)]
                       + [sums(mass)], axis=2) * (650 / area[:, :, None])
    trail = np.empty((count+1, 5, 4), float)
    trail[0] = stored
    for j in range(count):
        trail[j+1] = decay*trail[j] + (1-decay)*samples[j]
    # Interpolate behind the current section only. Smooth across lanes so the
    # pickup remains streaked without imprinting the five-bin grid on the film.
    along = np.maximum(0., t*(count/1024.)-1)
    across = np.clip(x*(2.5/1024)+2, 0, 4)
    i = along.astype(np.int32)
    j = np.minimum(3, across.astype(np.int32))
    u, v = (along-i)[:, None], (across-j)[:, None]
    a = (1-v)*trail[i, j] + v*trail[i, j+1]
    b = (1-v)*trail[i+1, j] + v*trail[i+1, j+1]
    load = (1-u)*a + u*b
    color = np.divide(load[:, :3], load[:, 3:], out=np.zeros_like(load[:, :3]),
                      where=load[:, 3:] > 0)
    return np.column_stack((np.rint(color), np.rint(load[:, 3]))).astype(np.int32), trail[-1].copy()


def _stroke(state, canvas, s, load, stored, engine, stock=None):
    m = s.mark
    aspect, _, depth, pick = _TOOLS[m.pen]
    ys, xs, a, p, t, x = contact(s, canvas, aspect=aspect)
    patch = state[ys, xs]
    at = np.nonzero(a > 0)
    if not len(at[0]):
        return load, stored, 0
    old = patch[at]
    field = np.rint(np.column_stack([v[at] for v in (a, p, t, x)]).clip(-1, 1)*1024).astype(np.int32)
    length = sum(hypot(u-x, v-y) for x, y, u, v in zip(m.xy[::2], m.xy[1::2], m.xy[2::2], m.xy[3::2]))
    width = max(m.w)
    end = load * exp(-s.opacity * length / (150 + 10*width))
    pen = {"blade": 1, "hog": 2, "lift": 3, "dry": 4}.get(m.pen, 0)
    pigment = _ground(canvas) if pen == 3 else _DECODE[list(s.rgb)]
    detail = min(1, canvas.transform[2]/1.7) * min(1, width/5)
    args = np.array([pen, round(width*256), round(detail*1024), round(pick*1024),
                     round(load*1024), round(end*1024), round(depth*1024),
                     round(s.opacity*1024), *pigment, int(stock is not None)], np.int32)
    if stock is not None:
        ground, relief = stock
        values = (_DECODE[ground[ys,xs][at]].ravel() if pen==3 else relief[ys,xs][at])
        args = np.concatenate((args, np.array([min(6144,round(length*9))],np.int32), values.astype(np.int32)))
    if engine:
        cut = np.empty_like(old)
        engine.run(cut, [old, field, args], (len(old), 1, 0, 0))
    else:
        cut = _cut(old, field, args)
    if pen == 3:
        carried = np.zeros_like(old)
        end = load
    else:
        count = min(512, max(4, ceil(length/max(1, width*.2))))
        decay = exp(-length / (count * (3 + width)))
        carried, stored = _carry(old, cut, field, stored, count, decay)
    if engine:
        engine.run(cut, [old, carried, args], (len(old), 1, 1, 0))
        patch[at] = cut
    else:
        patch[at] = _mix(old, cut, carried, args)
    return end, stored, 1


def _light(state, canvas, engine, woven=False):
    """Display only. Replicate at the edges, including single-pixel canvases."""
    h, w = state.shape[:2]
    scale = max(1, min(8192, round(canvas.transform[2]*256)))
    radius = max(2, round(1.5*scale/256))
    if engine:
        out = np.empty((h, w, 4), np.uint8)
        engine.run(out, [state, _ENCODE, np.array([radius, int(woven)], np.int32)], (w, h, 2, scale))
        return out[:, :, :3].tobytes()
    height = state[:, :, 3]
    rgb = np.empty((h, w, 3), np.uint8)
    x = np.arange(w)
    for top in range(0, h, 128):
        y = np.arange(top, min(top+128, h))[:, None]
        def sample(dx, dy):
            return height[np.clip(y+dy, 0, h-1), np.clip(x+dx, 0, w-1)]
        def at(dx, dy):
            z = sample(dx,dy)
            if not woven:
                return z
            return (4*z+sample(dx-1,dy)+sample(dx+1,dy)+sample(dx,dy-1)+sample(dx,dy+1))//8
        near = at(1, 0) - at(-1, 0) + at(0, 1) - at(0, -1)
        # Average the light-facing gradient over the diagonal as well. A
        # one-pixel notch should not turn into an isolated mirror highlight.
        near = (near + at(1, 1) - at(-1, -1)) // 2
        far = (at(radius, 0) - at(-radius, 0) + at(0, radius) - at(0, -radius))
        slope = (near + far//radius)*scale//512
        shade = np.clip((at(-radius, -radius)-at(0, 0)-radius*98304//scale)//4, 0, 220)
        gain = 1024 + 680*slope//(640+np.abs(slope)) - shade
        shine = np.maximum(0, 620-np.abs(slope-700))*np.minimum(1300, at(0, 0))//(270 if woven else 128)
        linear = state[top:top+128, :, :3] * gain[:, :, None] // 1024 + shine[:, :, None]
        rgb[top:top+128] = _ENCODE[np.clip(linear, 0, 65535)]
    return rgb.tobytes()


def _material(pairs, canvas, engine, stock=None):
    w, h = canvas.pixels
    state = np.empty((h, w, 4), np.int32)
    if stock is None:
        state[:] = (*_ground(canvas), 0)
    else:
        state[:, :, :3] = _DECODE[stock[0]]
        state[:, :, 3] = 0
    loads, residues = {}, {}
    count = contacts = 0
    for action, stroke in pairs:
        key = action.get("tool", "default")
        kind = action["kind"]
        if kind in ("dip", "blot"):
            amount = action["amount"]
            if type(amount) not in (int, float) or not 0 <= amount <= 1 or stroke is not None:
                raise ValueError("invalid oil load")
            if kind == "dip":
                loads[key] = amount
                residues.pop(key, None)
            else:
                loads[key] = max(0., loads.get(key, 1.) - amount)
                if key in residues:
                    bag = residues[key]
                    bag *= np.maximum(0., 1-amount*1024/np.maximum(1., bag[:, 3:]))
            continue
        if kind != "paint" or stroke is None:
            raise ValueError("unsupported oil action")
        _validate_paint(stroke, canvas)
        if not stroke.opacity:
            continue
        if stroke.charge is not None:
            loads[key] = stroke.charge
            residues.pop(key, None)
        load = loads.get(key, 1.)
        stored = residues.get(key, np.zeros((5, 4), float))
        load, stored, passes = _stroke(state, canvas, stroke, load, stored, engine, stock)
        if stroke.mark.pen != "lift":
            loads[key], residues[key] = load, stored
        contacts += 1
        count += passes
    return state, loads, residues, count, contacts


def render(pairs, canvas, *, woven=False):
    """Replay recipe 2 or recipe 4 with a woven ground."""
    if canvas.paper != "oil":
        raise ValueError("impasto requires oil paper")
    device, reason = _opencl.select()
    engine = _kernel() if device is not None else None
    stock = None
    if woven:
        from .stock import fields
        stock = fields(canvas)[:2]
    state, loads, reservoirs, count, contacts = _material(pairs, canvas, engine, stock)
    rgb = _light(state, canvas, engine, woven)
    backend = "gpu" if engine else "cpu"
    height = state[:, :, 3]
    info = dict(recipe=4 if woven else 2, backend=backend, device=engine.name if engine else "NumPy",
                reason=reason, contact=backend if contacts else None, medium=backend if count else None,
                display=backend, reservoir="cpu", strokes=count, tools=loads,
                picked={key: float(v[:, 3].mean()/1024) for key, v in reservoirs.items()},
                height_sum=int(height.sum(dtype=np.int64)), height_max=int(height.max()),
                height_unit=1/1024, state_sha256=sha256(state).hexdigest(),
                rgb_sha256=sha256(rgb).hexdigest(), contact_passes=contacts,
                material_passes=2*count, kernels=contacts+2*count+1 if engine else 0)
    return rgb, info
