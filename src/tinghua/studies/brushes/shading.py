"""Side shading. The caller supplies both the edge and the receiving side."""
from math import ceil

import numpy as np


def shade(canvas, key, group, path, spread, half_width, pressure, tool, toward=None):
    from . import pencil
    q = np.reshape(path, (-1, 2))
    n = np.gradient(q, axis=0)[:, ::-1] * [-1, 1]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    if toward is None:
        extent = (-.5, .5)
        fall = (.06, .66, 1., .67, .08)
    else:
        if np.sum((toward-q)*n) < 0:
            n = -n
        extent = (0., 1.)
        fall = (1., .92, .78, .34, .16)
    widths = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(spread)), spread)
    count = max(2, ceil(max(spread)/(1.45*half_width)))
    for j, u in enumerate(np.linspace(*extent, count)):
        a = np.interp(j/(count-1), np.linspace(0, 1, len(fall)), fall)
        xy = q + n * (widths*u)[:, None]
        yield from pencil(canvas, f"{key}.{j}", group, xy, half_width, pressure, tool, load=a)
