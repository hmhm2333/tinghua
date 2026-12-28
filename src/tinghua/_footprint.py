"""Contact fields on a material page. CPU and OpenCL share the same nib samples."""
from functools import lru_cache
from math import ceil, floor

import numpy as np

from . import _opencl
from .brush import _path


def _noise(x, y):
    # Hash lattice coordinates directly, so neither raster extent nor a crop
    # changes a given patch of paper. Smoothly interpolate between vertices.
    i, u = np.divmod(x, 1)
    j, v = np.divmod(y, 1)
    i, j = i.astype(np.uint32), j.astype(np.uint32)
    u, v = u.astype(np.float32), v.astype(np.float32)

    def row(k):
        def sample(col):
            h = col * 0x92D68CA3 + k * 0xB5297A4D
            h ^= h >> 16
            h *= 0x7FEB352D
            h ^= h >> 15
            return (h >> 8).astype(np.float32) / 16777216 - .5

        return sample(i) * (1-u) + sample(i+1) * u

    return row(j) * (1-v) + row(j+1) * v


@lru_cache(maxsize=1)
def _kernel():
    return _opencl._Engine('contact.cl')


def _segments(stroke, canvas, aspect):
    samples = _path(stroke.mark, canvas)
    delta = np.diff(samples[:, :2], axis=0)
    distance = np.hypot(*delta.T).cumsum()
    t = np.r_[0., distance / distance[-1]]
    # A turn of the nib can require samples even on a perfectly straight path.
    angles = stroke.angle or (-.64,)
    if aspect != 1 and len(angles) > 1:
        knots = np.linspace(0, 1, len(angles))
        turns = [np.linspace(a, b, 1+min(64, ceil(abs(y-x)*12)))
                 for a,b,x,y in zip(knots, knots[1:], angles, angles[1:])]
        u = np.unique(np.concatenate([t, knots, *turns]))
        samples = np.column_stack([np.interp(u, t, c) for c in samples.T])
        t = u
    angle = np.interp((t[1:]+t[:-1])/2, np.linspace(0,1,len(angles)), angles)
    if aspect == 1:
        angle.fill(0)
    return np.column_stack((samples[:-1], samples[1:]-samples[:-1], t[:-1], np.diff(t),
                            np.cos(angle), np.sin(angle), np.full(len(angle), aspect)))


def _cpu(target, segments, left, top):
    h, w = target.shape[:2]
    best = np.full((h, w), -np.inf)
    for ax,ay,ar,ap,dx,dy,dr,dp,start,span,c,s,ratio in segments:
        pad = max(ar,ar+dr)+1
        x0 = max(0, floor(min(ax,ax+dx)-pad)-left)
        x1 = min(w, ceil(max(ax,ax+dx)+pad)-left)
        y0 = max(0, floor(min(ay,ay+dy)-pad)-top)
        y1 = min(h, ceil(max(ay,ay+dy)+pad)-top)
        if x1 <= x0 or y1 <= y0:
            continue
        x = np.arange(x0,x1) + left + .5 - ax
        y = np.arange(y0,y1)[:,None] + top + .5 - ay
        u, v = x*c+y*s, (y*c-x*s)*ratio
        a, b = dx*c+dy*s, (dy*c-dx*s)*ratio
        k = a*a+b*b-dr*dr
        t = np.clip((u*a+v*b+ar*dr)/k, 0., 1.) if k>0 else float(dr>0)
        r = ar+t*dr
        du, dv = u-a*t, v-b*t
        d = np.sqrt(du*du+dv*dv)
        depth = r-d
        patch = best[y0:y1,x0:x1]
        win = (depth > patch) & (depth > -.5)
        norm = np.sqrt(1+(ratio*ratio-1)*(dv/np.maximum(d,.001))**2)
        edge = np.clip(depth/norm+.5,0.,1.) - np.maximum(.5-(r+d)/norm,0.)
        across = (a*v-b*u) / (max(np.sqrt(a*a+b*b),1e-10)*np.maximum(r,1e-10))
        fields = target[y0:y1,x0:x1]
        for dst, src in zip(fields.transpose(2,0,1), (edge, ap+t*dp, start+t*span, across)):
            np.copyto(dst, src, where=win)
        np.copyto(patch, depth, where=win)


def contact(stroke, canvas, *, aspect=1.):
    """Return global slices and local coverage, pressure, travel and signed cross-track."""
    segments = _segments(stroke, canvas, aspect)
    x,y,r = segments[:, :3].T
    l = max(0, floor(np.min(np.minimum(x-r,x+segments[:,4]-r-segments[:,6]))-.5))
    t = max(0, floor(np.min(np.minimum(y-r,y+segments[:,5]-r-segments[:,6]))-.5))
    right = min(canvas.pixels[0], ceil(np.max(np.maximum(x+r,x+segments[:,4]+r+segments[:,6]))+.5))
    bottom = min(canvas.pixels[1], ceil(np.max(np.maximum(y+r,y+segments[:,5]+r+segments[:,6]))+.5))
    buf = np.zeros((bottom-t, right-l, 4), np.float32)
    engine, _ = _opencl.select()
    if engine is None:
        _cpu(buf, segments, l, t)
    else:
        _kernel().run(buf, [segments, np.array([len(segments)], np.int32)], (right-l,bottom-t,l,t))
    buf[buf[:,:,0] <= 0] = 0
    return slice(t,bottom), slice(l,right), *buf.transpose(2,0,1)
