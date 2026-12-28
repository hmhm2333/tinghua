"""Dry, asymmetric contact integrated over travel in a fixed design frame."""
import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache
from threading import Lock

import numpy as np

from ._opencl import Bits, I, P, Z, _Engine, check


_lock = Lock()


@lru_cache(maxsize=1)
def _kernel():
    return _Engine("bristle.cl")


def _path(mark, scale):
    # Remove only redundant samples along a run. Keep turns and reversals.
    points = np.asarray(mark.xy).reshape(-1, 2)
    delta = np.diff(points, axis=0)
    directions = delta / np.linalg.norm(delta, axis=1)[:, None]
    turns = np.max(abs(np.diff(directions, axis=0)), axis=1) > 1e-12
    points = points[np.r_[True, turns, True]]
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    d = delta / lengths[:, None]
    bend = np.sum(d[:-1]*d[1:], axis=1)
    tangent = np.vstack((d[0], .485*(d[:-1]+d[1:])*np.clip(.6+.44*bend, 0, 1)[:, None], d[-1]))

    # The study has already converted its old radii. The old sampling step
    # used the unconverted radius. Limit refinement below a raster sample.
    mid = np.mean(mark.w)/6
    step = max(.52, .48+.165*mid, .5/scale)
    count = max(5, len(mark.w)-1, len(mark.p)-1)
    n = np.ceil(lengths / min(step, lengths.sum()/count)).astype(int)
    i = np.repeat(np.arange(len(n)), n)
    t = ((np.arange(len(i))-np.repeat(n.cumsum()-n, n))/n[i])[:, None]
    m = tangent[i]*lengths[i,None]
    c = 3*delta[i]-2*m-tangent[i+1]*lengths[i,None]
    b = m+tangent[i+1]*lengths[i,None]-2*delta[i]
    xy = np.vstack((points[i]+t*(m+t*(c+t*b)), points[-1])) * 2
    dist = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    travel = dist/dist[-1]
    entry = min(.33, (3.1+.6*mid)/lengths.sum()+.047)
    exit_ = min(.38, (4+.5*mid)/lengths.sum()+.05)
    press = (1-.17*np.exp(-1.8*travel/entry))*(1-.45*np.exp(-1.6*(1-travel)/exit_))
    width = 2*np.interp(travel, np.linspace(0, 1, len(mark.w)), mark.w)*(.43+.57*press)
    pressure = np.interp(travel, np.linspace(0, 1, len(mark.p)), mark.p)*press
    return xy, dist, width, pressure


def _segments(mark, canvas):
    ox, oy, scale = canvas.transform
    xy, dist, width, pressure = _path(mark, scale)
    # All nib lengths, including the texture wavelengths, use two samples
    # per design unit. Only the pixel centres and clipped bounds are raster.
    length = np.diff(dist)
    d = np.diff(xy, axis=0)/length[:, None]
    center = (xy[:-1]+xy[1:])*.5
    depth = 1.3+.115*1.01*(width[:-1]+width[1:])*.5+.22*length
    reach = 1.22*np.maximum(width[:-1], width[1:])*1.19 + 1/scale
    pad = abs(d[:, ::-1])*reach[:, None] + abs(d)*(.5*length+depth+_SKEW*reach)[:, None]
    lo = np.maximum(0, np.floor((center-pad)*(.5*scale)+(ox,oy))).astype(int)
    hi = np.minimum(canvas.pixels, np.ceil((center+pad)*(.5*scale)+(ox,oy))).astype(int)
    keep = (hi > lo).all(axis=1)
    data = np.column_stack((center, d, length, depth, dist[:-1], width[:-1],
                            np.diff(width), pressure[:-1], np.diff(pressure), lo, hi))
    return np.ascontiguousarray(data[keep]), dist[-1]


_LEAN = (1.22-.8)/(1.22+.8)
_SKEW = .16+.13*_LEAN
_FORCE = 3.52*(np.arange(4097)/4096)**1.9


def _step(lo, hi, x):
    u = np.clip((x-lo)/(hi-lo), 0., 1.)
    return u*u*(3-2*u)


def _random(a):
    a = (a ^ (a >> 16))*0x7feb352d
    a = (a ^ (a >> 15))*0x846ca68b
    return ((a ^ (a >> 16)) >> 8)/16777216.-.5


def _lobe(x, y, key):
    i, j = np.floor(x), np.floor(y)
    index = i.astype(np.uint32)+j.astype(np.uint32)*23417+key
    u, v = x-i, y-j
    u, v = u*u*(3-2*u), v*v*(3-2*v)

    def row(k):
        r = _random(k)
        return r+u*(_random(k+1)-r)

    a = row(index)
    return a+v*(row(index+23417)-a)


def _split(t, v, width, height, grain, rock):
    # Three unequal partings wander, open and close in the moving frame.
    spread = np.interp(t, (0,.21,.54,.8,1), (.21,.85,.62,1,.13))
    z = v/(1.01*width+1.8)+.085*rock
    gap = np.minimum(abs(z-.46+.23*t)-.11*spread+.18*grain,
                     abs(z+.53-.11*t)-.16*spread-.19*rock-.08*grain)
    gap = np.minimum(gap, abs(z+.12-.19*t)-.042*spread+.074*t+.13*grain)
    return np.clip(.54+10*gap+.22*height, .025, 1.32)


def _integrate(out, relief, seg, bounds, args):
    left, top = bounds
    ox, oy, unit, total, load, end, split = args[:7]
    # Batch ragged segment rectangles. Most candidate pixels are outside
    # the slanted foot, so evaluate noise only after the geometric test.
    rect = seg[:, 11:15].astype(np.int64)
    sizes = (rect[:,2]-rect[:,0])*(rect[:,3]-rect[:,1])
    offsets = np.r_[0, sizes.cumsum()]
    for start in range(0, offsets[-1], 131072):
        index = np.arange(start, min(start+131072, offsets[-1]))
        i = np.searchsorted(offsets, index, side="right")-1
        a, b, r, _ = rect[i].T
        dy, dx = np.divmod(index-offsets[i], r-a)
        ix, iy = a+dx, b+dy
        x, y = (ix+.5-ox)*unit, (iy+.5-oy)*unit
        cx, cy, nx, ny, length, depth = seg[i, :6].T
        v = (x-cx)*ny-(y-cy)*nx
        u = (x-cx)*nx+(y-cy)*ny-_SKEW*v
        f = np.clip(.5+u/length, 0, 1)
        width = seg[i,7]+f*seg[i,8]
        # On hairlines a pixel can straddle both edges. Integrate its
        # transverse overlap and sample pressure at the covered midpoint.
        aa = np.clip(2-width/unit, 0, 1)
        low = np.maximum(v-.5*unit, -1.22*width)
        high = np.minimum(v+.5*unit, .8*width)
        cover = 1+aa*(np.maximum(0., high-low)/unit-1)
        cross = v+aa*(.5*(low+high)-v)
        z = cross/(np.where(cross>0, .8, 1.22)*width)
        hit = (abs(z)<=1.19) & (abs(u)<depth+.5*length) & (cover>0)
        i, u, v, f, width, z = (a[hit] for a in (i, u, v, f, width, z))
        length, depth, arc = seg[i,4:7].T
        p = seg[i,9]+f*seg[i,10]
        t = (arc+f*length)/total
        s = 1+arc+u+.5*length
        pad = _step(-depth,depth,u+.5*length)-_step(-depth,depth,u-.5*length)
        x, y = x[hit]-.5, y[hit]-.5
        at = (iy[hit]-top, ix[hit]-left)
        h = relief[at]/1024.
        grain = _lobe(s*.061,v*.037,7821)+.55*_lobe(s*.325,v*.158,12155)
        rock = _lobe(v*.094,s*.016,53391)+.54*_lobe(v*.34,s*.045,77191)
        chip = _lobe(.39*x+.06*y,.45*y-.09*x,2381)+.65*_lobe(.116*x,.13*y,94013)
        face = z*_LEAN
        rim = 1-abs(z)+.113*grain+.037*chip+.025*h
        edge = _step(-.016,np.clip(.19-.47*face,.038,.61),rim)
        lip = 1+.64*_step(.09,.42,face)*_step(.71,.94,abs(z))
        compression = p*(1+.84*face-.095*z*z)
        valley = .265*h+.49*chip+.32*rock+.105*grain
        skips = _step(-.26,.21,compression-.34+valley)
        dust = np.clip(1+.42*valley+.38*rock,.13,1.64)
        mass = _FORCE[np.rint(p*4096).astype(int)]*pad*edge*lip
        mass *= np.clip(1+1.42*face,.115,1.8)*dust*(.028+.972*skips)
        mass *= (load+(end-load)*t)*cover[hit]
        if split:
            mass *= _split(t, v, width, h, grain, rock)
        np.add.at(out, at, np.rint(mass*65536).astype(np.uint32))


def _gpu(out, relief, seg, bounds, args, taps):
    # Keep accumulated mass and both separable passes on the device.
    # Only the final local Q16 patch is read back.
    gpu = _kernel()
    h, w = out.shape
    with _lock, ExitStack() as stack:
        for i, a in enumerate((out, relief, seg, args, _FORCE, taps)):
            buf = gpu.create(stack, "Buffer", (P, Bits, Z, P), gpu.context,
                             33 if i == 0 else 36, a.nbytes, a.ctypes.data, release="MemObject")
            if i == 0:
                result = buf
            check(gpu.set_arg(gpu.kernel, i, ct.sizeof(P), ct.byref(buf)))
        scratch = gpu.create(stack, "Buffer", (P, Bits, Z, P), gpu.context,
                             1, w*h*8, None, release="MemObject")
        check(gpu.set_arg(gpu.kernel, 6, ct.sizeof(P), ct.byref(scratch)))
        for stage, size in enumerate(((128, len(seg)), (w,h), (w,h))):
            job = (I*4)(*bounds, stage, len(taps)//2)
            check(gpu.set_arg(gpu.kernel, 7, ct.sizeof(job), job))
            check(gpu.enqueue(gpu.queue, gpu.kernel, 2, None, (Z*2)(*size), None, 0, None, None))
        check(gpu.read(gpu.queue, result, 1, 0, out.nbytes, out.ctypes.data, 0, None, None))


def _finish(mass, height, taps):
    # Dry pigment settles locally. Use zero outside the stroke, not a
    # replicated edge. Match device accumulation and rounding order.
    radius = len(taps)//2
    if radius:
        blurred = mass.astype(float)
        for field in (blurred, blurred.T):
            tmp = np.zeros_like(field)
            for i, weight in enumerate(taps):
                d = i-radius
                if d < 0:
                    tmp[:d] += field[-d:]*weight
                elif d > 0:
                    tmp[d:] += field[:-d]*weight
                else:
                    tmp += field*weight
            field[:] = tmp
        amount = .31*mass+.69*blurred
    else:
        amount = mass
    gain = np.clip(1.+.28*(height/1024.), .12, 1.6)
    return np.rint(amount*gain).astype(np.uint32)


def deposit(stroke, canvas, relief, load, end, engine):
    """Return global slices and local Q16 mass, before colour or opacity."""
    mark = stroke.mark
    if mark.pen not in ("dry", "split"):
        raise ValueError("bristle requires a dry or split mark")
    if not 0 <= load <= 1 or not 0 <= end <= 1:
        raise ValueError("load and end must be in [0, 1]")
    if relief.shape != canvas.pixels[::-1] or relief.dtype != np.int16:
        raise ValueError("expected a signed Q10 relief map at output resolution")
    seg, total = _segments(mark, canvas)
    ox, oy, scale = canvas.transform
    sigma = .585*scale
    border = int(3*sigma+.5)
    taps = np.exp(-.5*(np.arange(-border,border+1)/sigma)**2)
    taps /= taps.sum()
    left, top = np.maximum(0, seg[:,11:13].min(axis=0).astype(int)-border).tolist()
    right, bottom = np.minimum(canvas.pixels, seg[:,13:15].max(axis=0).astype(int)+border).tolist()
    ys, xs = slice(top,bottom), slice(left,right)
    patch = np.ascontiguousarray(relief[ys,xs])
    mass = np.zeros(patch.shape, np.uint32)
    args = np.array([ox,oy,2/scale,total,load,end,mark.pen=="split",right-left], dtype=float)
    if engine is None:
        _integrate(mass, patch, seg, (left,top), args)
        mass = _finish(mass, patch, taps)
    else:
        _gpu(mass, patch, seg, (left,top), args, taps)
    return ys, xs, mass
