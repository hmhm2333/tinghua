"""Portable studies of older Tinghua tools. All output is ordinary editable ink."""
from math import cos, sin, ceil, exp, hypot

import numpy as np

from tinghua.brush import Stroke

from .shading import shade


def pen(canvas, key, group, xy, width, pressure, tool="ink", color="292630", alpha=1):
    """Let Canvas reject invalid input. Never drop a stroke or clip its pressure."""
    path = np.asarray(xy).ravel().tolist()
    w = np.atleast_1d(width).tolist()
    p = np.atleast_1d(pressure).tolist()
    mark = canvas.mark(key, group, path, w, p, tool)
    yield Stroke(mark, tuple(bytes.fromhex(color)), float(alpha))


# These are contact and value choices on the public paper, not the original
# pencil chemistry. Preserve authored width and pressure curves.
PENCIL = {
    "vine": ("dry", 1.03),
    "hb":   ("ink", .91),
    "coal": ("dry", 1.55),
    "side": ("side", 1.21),
    "dry":  ("dry", 1.33),
    "nib":  ("ink", 1.35),
    "ink":  ("ink", 2.8),
    "lift": ("lift", 1.5),
}


def pencil(canvas, key, group, xy, w, p, tool, *, load=1.):
    nib, strength = PENCIL[tool]
    opacity = 1 - exp(-strength * float(np.mean(p)) * load)
    yield from pen(canvas, key, group, xy, w, p, nib, "282623", opacity)


def spaced(path):
    """Decimate densely sampled controls, retaining the source indices."""
    keep = [0]
    for i in range(1, len(path)):
        if hypot(*(path[i] - path[keep[-1]])) >= .5:
            keep.append(i)
    return keep


def flat(canvas, key, group, xy, ends, angles, pressures, color):
    """Two independently turned edges of a broad brush, from the clock tower."""
    axis = np.reshape(xy, (2, 2))
    spans = np.array([[cos(a), sin(a)] for a in angles]) * np.array(ends)[:, None]
    load = np.reshape(pressures, (2, 2))
    count = max(2, ceil(max(ends)*1.8))
    for j, u in enumerate(np.linspace(-1, 1, count)):
        p = load @ np.array([(1-u)/2, (1+u)/2])
        yield from pen(canvas, f"{key}.{j}", group, axis + u*spans, 1., p, color=color)


# From the silk studies. Each tuft has its own root, waist, exit, start,
# end and pigment share. Some tips actually run beyond the guide's end.
TUFTS = {
    "open": [(-.29,-.47,-.71,.19,.74,.69), (-.11,-.26,-.45,0,.94,.88),
             (.15,-.05,-.32,.06,1.07,.99), (.08,.1,.18,.23,.88,.6),
             (.29,.24,.62,.09,.8,.85), (.3,.39,.49,.35,.68,.56)],
    "close": [(-.62,-.46,.05,0,.8,.81), (-.48,-.26,.11,.12,.89,1),
              (-.21,-.1,-.04,.02,1.05,.91), (.04,.05,-.11,.09,.95,.64),
              (.35,.19,.12,.23,.83,.8), (.52,.33,.06,.04,.64,.54)],
}


def silk(canvas, key, group, guide, spread, color, shape="open"):
    a, b, c = np.reshape(guide, (3, 2))
    for j, (u, v, z, lo, hi, share) in enumerate(TUFTS[shape]):
        path = []
        for t in np.linspace(lo, hi, 5):
            s = 1-t
            center = s*s*a + 2*s*t*b + t*t*c
            dx, dy = s*(b-a) + t*(c-b)
            normal = np.array([-dy, dx]) / hypot(dx, dy)
            path.append(center + normal*spread*(s*s*u + 2*s*t*v + t*t*z))
        r = min(1.32, .62 + .031*spread)
        yield from pen(canvas, f"{key}.{j}", group, path, [.13,.79*r,r,.62*r,.23,.1],
                       [.19,.59,.83,.66,.39,.085], color=color, alpha=share)


# Wet stone study, in order from first contact to release.
KNIFE = {"展": [.58,.85,.92,.64], "停": [.32,.72,.88,.99], "刮": [.89,.94,.48,.16],
         "提": [.68,.85,.58,.24], "耸": [.86,.57,.36,.27]}


def blade(canvas, key, group, xy, w, color, gesture):
    """Only the pressure and direction of the knife survive on flat paper."""
    yield from pen(canvas, key, group, xy, w, KNIFE[gesture], "side", color)
