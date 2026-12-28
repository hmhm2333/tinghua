"""Optional silk painting techniques on native, single-stroke contact data."""
import math

import cv2
import numpy as np

# Width and load relative to the native wet pen. These are artistic settings.
_CALIBRATION = {
    "勾": (.76, .72),
    "游": (.49, .32),
    "隐": (.39, .30),
    "毫": (.29, .38),
    "绢底": (1., .56),
    "平": (1., .56),
    "分": (1., .115),
    "罩": (1., .045),
    "丝": (.46, .48),
}
BRUSHES = frozenset(_CALIBRATION)


def adjust(mark, contact, kind):
    """Calibrate a stroke without changing the cached input pressure or width."""
    if kind not in BRUSHES:
        raise ValueError("unknown gongbi brush: " + kind)
    width, load = _CALIBRATION[kind]
    xy, sides, force = contact(mark)
    force = force.copy()
    force[:, 2] = 15 if kind in ("绢底", "游", "隐", "毫") else 4
    force[:, 3] *= load
    return xy, sides * width, force


def soften(plane, box, radius, kind):
    """Distribute a single wet stroke before pigment deposition, never over the RGB image."""
    if kind not in ("分", "罩"):
        raise ValueError("soften requires 分 or 罩")
    region = np.asarray(plane)[box]
    if not region.size:
        return
    x, y, width, height = cv2.boundingRect(cv2.compare(region, 0, cv2.CMP_GT))
    if not width:
        return
    sigma = max(.48, min(48., radius * (.55 if kind == "分" else .30)))
    pad = int(3 * sigma + 2)
    target = region[max(0, y-pad):y+height+pad, max(0, x-pad):x+width+pad]
    mass = target.astype("f")
    step = max(1, int(sigma / 2.5))
    if step > 1:
        h, w = target.shape
        mass = cv2.resize(mass, (max(1, w//step), max(1, h//step)), interpolation=cv2.INTER_AREA)
    wet = cv2.GaussianBlur(mass, (0, 0), sigma/step, borderType=cv2.BORDER_CONSTANT)
    if step > 1:
        wet = cv2.resize(wet, (w, h), interpolation=cv2.INTER_LINEAR)
    target[:] = np.rint(wet)


def handoff(points, widths, pressure, phase, edge, span, tilt=0.):
    """Taper a brush across x + tilt*y = edge. +1 grows to the right, -1 recedes."""
    if phase not in (-1, 1) or span <= 0:
        raise ValueError("expected phase ±1 and positive span")

    def gain(x, y):
        d = phase * (edge - x - y*tilt)
        t = min(1., max(0., .5 + .5*d/span))
        return t*t*(3-2*t)

    weights = [gain(x, y) for x, y in points]
    if max(weights) < .01:
        return None
    if min(weights) >= .999:
        return widths, pressure
    force = pressure if isinstance(pressure, (list, tuple)) else [pressure]
    count = max(len(points), len(widths), len(force))

    def sample(values, i):
        v = (len(values)-1)*i/(count-1)
        b = int(v)
        return values[b]*(1+b-v) + values[min(b+1, len(values)-1)]*(v-b)

    factors = [sample(weights, i) for i in range(count)]
    return ([sample(widths, i)*a**.46 for i, a in enumerate(factors)],
            [max(.015, min(1., round(sample(force, i)*a, 5))) for i, a in enumerate(factors)])

def _progress(xy, fraction):
    if not 0 <= fraction <= 1 or len(xy) < 4 or len(xy) % 2:
        raise ValueError("expected progress in [0,1] and a flat stroke")
    lengths = [math.hypot(xy[i]-xy[i-2], xy[i+1]-xy[i-1])
               for i in range(2, len(xy), 2)]
    target = sum(lengths) * fraction
    for j, length in enumerate(lengths):
        if length and target < length:
            t = target / length
            a, b = xy[2*j:2*j+2]
            return 2*j+2, (a+(xy[2*j+2]-a)*t, b+(xy[2*j+3]-b)*t)
        target -= length
    return len(xy)-2, tuple(xy[-2:])


def tip(xy, fraction):
    """Position a leading brush on the same source path as its partial mark."""
    return _progress(xy, fraction)[1]


def trace(xy, widths, pressure, fraction):
    """Return the part already written. The source profiles refer to path length."""
    stop, end = _progress(xy, fraction)
    if fraction == 0:
        return None
    if fraction == 1:
        return xy, widths, pressure

    def prefix(values):
        if isinstance(values, (float, int)) or len(values) == 1:
            return values
        count = len(values)-1
        partial = []
        for i in range(count + 1):
            v = fraction*i
            a = int(v)
            partial.append(values[a] + (values[a+1]-values[a])*(v-a))
        return partial

    coords = list(xy[:stop])
    if tuple(coords[-2:]) != end:
        coords.extend(end)
    if len(coords) < 4:
        return None
    return coords, prefix(widths), prefix(pressure)


def retain_tip(points, tip_xy, min_step):
    """Retain the live tip if spacing removed the end of a projected partial stroke."""
    if len(points) < 4 or tuple(points[-2:]) == tuple(tip_xy):
        return
    if math.dist(points[-4:-2], tip_xy) >= min_step:
        points[-2:] = tip_xy
