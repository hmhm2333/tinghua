"""Optional design-space handles and measurements for hand-written strokes."""
import numpy as np

from .agent import _image
from .curves import _numbers
from .decisions import pixel_box
from .model import Conflict
from .sheet import Drawing


def tangent(curve, t):
    """Unit tangent using Curve's own normal, including its reversal check."""
    x, y = curve.point(t)
    u, v = curve.point(t, 1.)
    return v-y, x-u


def local(curve, t, xy):
    """Map flat (along, across) pairs to a rigid frame at arc fraction t."""
    xy = _numbers(xy)
    if not xy or len(xy) % 2:
        raise ValueError('expected along, across pairs')
    x, y = curve.point(t)
    dx, dy = tangent(curve, t)
    result = []
    for a, b in zip(xy[::2], xy[1::2]):
        result.extend((x+a*dx-b*dy, y+a*dy+b*dx))
    return result


def coverage(work, draft, box, *, threshold=16):
    """Measure a horizontal swatch against its ground, excluding the ends via box.

    Count pixels with at least threshold change in any displayed RGB8 channel.
    At each column measure only the contiguous changed run through the middle
    row. Widths summarize those columns in design units, including zeroes.
    This measures visible contrast, not opacity or deposited material.
    """
    if draft is None or draft is not work._pending:
        raise Conflict('expected the current trial of this work')
    if type(threshold) is not int or not 1 <= threshold <= 255:
        raise ValueError('expected an RGB threshold in 1..255')
    l, t, r, b = pixel_box(box, work.canvas)
    if l >= r or t >= b:
        raise ValueError('swatch has no pixels')
    before = _image(work)[t:b, l:r]
    after = _image(Drawing((), draft.rgb, work.canvas))[t:b, l:r]
    changed = np.max(np.abs(after.astype(np.int16)-before), axis=2) >= threshold
    mid = (b-t)//2
    # Walk outwards from the center. A hole ends the run on that side.
    width = np.zeros(r-l, dtype=int)
    for side in (changed[mid:], changed[:mid][::-1]):
        active = changed[mid].copy()
        for row in side:
            active &= row
            width += active
            if not active.any():
                break
    scale = work.canvas.transform[2]
    return dict(pixel_box=[l, t, r, b], threshold=threshold,
                pixels=changed.size, below_pixels=int(changed.size-changed.sum()),
                width_min=int(width.min())/scale, width_median=float(np.median(width))/scale,
                width_max=int(width.max())/scale)

def variation(rng, intervals, low=-1., high=1.):
    """Return a smooth scalar profile along [0, 1], fixed before any sampling.

    Use the call's rng so a separate call can be redone independently. Reading
    the profile at a new resolution consumes no additional random numbers.
    """
    if type(intervals) is not int or intervals < 1:
        raise ValueError('expected a positive number of intervals')
    low, high = _numbers((low, high))
    if low > high:
        raise ValueError('expected an ordered range')
    values = tuple(rng.uniform(low, high) for _ in range(intervals + 1))

    def sample(t):
        if not 0 <= t <= 1:
            raise ValueError('expected a position in [0, 1]')
        x = t * intervals
        i = min(int(x), intervals-1)
        f = x-i
        return values[i] + (values[i+1]-values[i]) * f*f*(3-2*f)
    return sample
