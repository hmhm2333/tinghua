"""听画单色技法。返回候选笔录，不触碰正式稿。"""
from __future__ import annotations

import math

from ...model import Mark, name, DEFAULT

__all__ = ["expand"]


def _path(canvas, xy):
    # 导线沿用画台的坐标和采样合同，不把它加入输出。
    return canvas.mark("guide", "guide", xy).xy


def _distances(value, n, label):
    values = [value] * n if type(value) in (float, int) else value
    if type(values) not in (tuple, list) or len(values) != n:
        raise ValueError(f"{label} needs one number or {n} distances")
    if any(type(d) not in (float, int) or not 0 <= d <= 600 for d in values):
        raise ValueError(f"{label} needs distances in [0, 600]")
    return values


def _stations(canvas, axis):
    a = _path(canvas, axis)
    points = list(zip(a[::2], a[1::2]))
    normals = []
    for (x, y), (u, v) in zip(points, points[1:]):
        length = math.hypot(u-x, v-y)
        normals.append(((y-v)/length, (u-x)/length))
    # 取相邻单位法向的角平分线，避免疏密不同的采样改变拐点方向。
    result = []
    for i, (x, y) in enumerate(points):
        ax, ay = normals[max(i-1, 0)]
        bx, by = normals[min(i, len(normals)-1)]
        scale = math.hypot(ax+bx, ay+by)
        if scale < 1e-10:
            raise ValueError("axis reverses direction; split the turn")
        result.append((x, y, (ax+bx)/scale, (ay+by)/scale))
    return result


def _sweep(canvas, *, xy, w=(1.2, 5, 4.2, 2.4, .2), p=(.36, .8, .63, .34, .045), pen="ink"):
    yield xy, w, p, pen


def _double(canvas, *, axis, plus, minus=None, w=.55, p=.42, pen="nib"):
    stations = _stations(canvas, axis)
    positive = _distances(plus, len(stations), "plus")
    negative = positive if minus is None else _distances(minus, len(stations), "minus")
    if not any(positive) and not any(negative):
        raise ValueError("both edges coincide along the entire axis")
    for sign, offsets in ((1, positive), (-1, negative)):
        xy = []
        for (x, y, nx, ny), d in zip(stations, offsets):
            xy.extend((x+sign*d*nx, y+sign*d*ny))
        yield xy, w, p, pen


def _hatch(canvas, *, first, last, count, w=(.28, .75, .38), p=(.16, .46, .2), pen="hb"):
    if type(count) is not int or not 2 <= count <= 32:
        raise ValueError("count must be an integer in [2, 32]")
    a, b = _path(canvas, first), _path(canvas, last)
    if len(a) != len(b) or a == b:
        raise ValueError("first and last must be distinct paths with matching point counts")
    yield a, w, p, pen
    for i in range(1, count-1):
        t = i/(count-1)
        yield [x+(y-x)*t for x, y in zip(a, b)], w, p, pen
    yield b, w, p, pen


def _daubs(canvas, *, axis, span, tilt=0, w=(1.6, 2.8, 2.1), p=(.42, .7, .5), pen="side"):
    if type(tilt) not in (float, int) or not -180 <= tilt <= 180:
        raise ValueError("tilt must be degrees in [-180, 180]")
    stations = _stations(canvas, axis)
    angle = math.radians(tilt)
    c, s = math.cos(angle), math.sin(angle)
    for (x, y, nx, ny), length in zip(stations, _distances(span, len(stations), "span")):
        dx = .5*length*(nx*c-ny*s)
        dy = .5*length*(nx*s+ny*c)
        yield (x-dx, y-dy, x+dx, y+dy), w, p, pen


_ACTIONS = {"sweep": _sweep, "double": _double, "hatch": _hatch, "daubs": _daubs}


def expand(kind: str, owner: str, prefix: str, *, canvas=DEFAULT, **params) -> tuple[Mark, ...]:
    """Expand one JSON-compatible action in contact order. Caller owns prefix uniqueness."""
    if type(kind) is not str or kind not in _ACTIONS:
        raise ValueError("kind must be sweep, double, hatch or daubs")
    name(owner)
    name(prefix)
    strokes = _ACTIONS[kind](canvas, **params)
    return tuple(canvas.mark(f"{prefix}.{index:02d}", owner, xy, w, p, pen)
                 for index, (xy, w, p, pen) in enumerate(strokes, 1))
