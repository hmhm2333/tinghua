"""Silk weave, brush contact and wet sizing."""
from functools import lru_cache

import cv2
import numpy as np

from tinghua.atelier import gongbi
from . import _check


# Width multiplier, pigment supply, diffusion radius relative to contact width.
_WASH = {"岚": (6, .049, 1.09), "石": (3, .072, .42), "霜": (1, .173, .16),
         "皴": (3, .118, .095)}
_BROAD_WASH = {**_WASH, "底": (6, .19, .22), "岩": (4, .87, .081), "涧": (1, .57, .035)}
_SCALE = {"毫": 1.43, "游": 1.86, "勾": 1.93, "隐": 1.74, "矾": 1.81}
_EDGE = ("缘", "内缘", "细缘")
_WET = (*_EDGE, "拓")
_DYE = {"烘": 1.05, "染": .73, "罩": .84, "染细": .88}
_WIDTH = {"拓": 6, "烘": 6, "染": 3, "罩": 6, "平": 1, "晕": 1, "染细": 1}


class Paper(np.ndarray):
    """The shared renderer only needs the current contact's bounding rectangle."""
    def nonzero(self):
        y, x = self.area
        r, c = np.asarray(self)[self.area].nonzero()
        return r + y.start, c + x.start


def _probe(options, shape):
    if options.keys() != {"probe_x", "probe_y"}:
        raise ValueError("矾路参数须给出完整的内点")
    x, y = options["probe_x"], options["probe_y"]
    if (type(x) not in (int, float) or type(y) not in (int, float)
            or not 0 <= x < shape[1]/2 or not 0 <= y < shape[0]/2):
        raise ValueError("矾路内点超出画幅")
    return int(y*2), int(x*2)


def _seal(graph):
    if not hasattr(graph, "boundary"):
        raise ValueError("须先写矾路")
    if graph.probe is None:
        raise ValueError("矾路须指定内点")
    # Start outside the canvas, even if the stroke crosses its top left corner.
    dry = cv2.copyMakeBorder(graph.boundary, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    cv2.floodFill(dry, None, (0, 0), 2, flags=4)
    dry = dry[1:-1, 1:-1]
    if dry[graph.probe] != 0:
        raise ValueError("矾路未接或内点不在封闭区域内")
    graph.sized = cv2.GaussianBlur((dry < 2).astype("f"), (9, 9), .96)


def setup(sheet, glaze, *, variant):
    _check(variant)
    fibres, native, original = sheet._fibres, sheet._contact, sheet.Graphite.apply
    silk = warp = None
    wash = _BROAD_WASH if variant == "silk" else _WASH

    def size_silk(base):
        nonlocal silk, warp
        h, b = fibres(base)
        def water(x, y):
            t = cv2.GaussianBlur(h, (0, 0), x, sigmaY=y)
            return t / t.std()

        silk = np.clip(.98 + .087*h + .064*water(1.6, 2.4) + .045*water(6., 5.)
                       + .028*water(17., 13.), .34, 1.66)
        y, x = np.ogrid[:h.shape[0], :h.shape[1]]
        bend = water(11.3, 16.7)
        a = np.sin(x.astype("f")*1.91 + .34*bend + .13*h)
        t = np.cos(y.astype("f")*2.21 + .28*bend + .23*h)
        warp = np.clip(.72 + .43*h + .36*a + .32*t + .064*bend, 0, 2.4)
        return h*.72, 233 + (b-233)*.42 + 1.25*a + .88*t + 1.13*bend

    sheet._fibres = size_silk
    glaze._PALETTE = np.rint(np.minimum(
        255, np.arange(256)[:, None] * np.array([[231, 213, 178]]) / 233)).astype("uint8")

    @lru_cache(12)
    def touch(m):
        k = m.brush
        if m.pen != "ink" or (m.params and k not in ("晕", "矾")):
            raise ValueError("绢本笔型或参数不符")
        if k == "晕":
            spread = m.params.get("spread", .48)
            if (m.params.keys() - {"spread", "within"}
                    or type(spread) not in (int, float) or not 0 < spread <= 1
                    or type(m.params.get("within", False)) is not bool):
                raise ValueError("晕染参数不符")
        split = variant == "silk" and k in ("劈", "背劈")
        sized_tip = split or k in wash or k in _EDGE or k in _WIDTH or k in ("托", "矾")
        xy, w, p = gongbi.adjust(m, native, "绢底" if sized_tip else k)
        if k in wash:
            width, supply, _ = wash[k]
            w *= width
            p[:, 3] *= supply
        elif k == "托":
            w *= 6
            p[:, 3] *= .39
        elif split:
            side = int(k == "背劈")
            w[:, side::2] *= 6
            w[:, 1-side::2] *= .21
            p[:, 3] *= .28
        elif k in _EDGE:
            side = int(k == "内缘")
            w[:, side::2] *= 1.35 if k == "细缘" else 4
            w[:, 1-side::2] = .5 + .025*w[:, 1-side::2]
        elif k in _WIDTH:
            w *= _WIDTH[k]
            p[:, 3] *= 1 if k in ("平", "拓") else .44
        elif k == "勾":
            p[:, 2] = 15
        if variant == "silk":
            w *= _SCALE.get(k, 2.56)
        return xy, w, p

    def deposit(self, q, m):
        xy, w, _ = touch(m)
        box = q.area = sheet._bounds(xy, w)
        original(self, q, m)
        k = m.brush
        a = np.asarray(q)[box]
        if k in wash:
            gongbi.soften(q, box, wash[k][2]*float(w.max()), "分")
            a[:] = np.rint(a*(.68 + .32*silk[box]))
            return
        if k in ("劈", "背劈"):
            gongbi.soften(q, box, 4.24, "分")
            a[:] = np.rint(a*(.75 + .23*silk[box] + .12*warp[box]))
            return
        if k == "矾":
            if hasattr(self, "sized"):
                del self.sized, self.wet, self.boundary
            if not hasattr(self, "boundary"):
                self.boundary = np.zeros(q.shape, "uint8")
                self.probe = None
            if m.params:
                self.probe = _probe(m.params, q.shape)
            self.boundary[box] |= (a > 5800).astype("uint8")
            return
        if k in _WET or k in _DYE:
            if not hasattr(self, "sized"):
                _seal(self)
        if k == "托":
            if not hasattr(self, "sized"):
                raise ValueError("托色前须先封矾路")
            gongbi.soften(q, box, float(w.max())*.68, "分")
            a[:] = np.rint(a*warp[box]*self.sized[box])
        elif k in _WET:
            if not hasattr(self, "wet"):
                self.wet = np.zeros(q.shape, "f")
            gongbi.soften(q, box, 1.48, "分")
            self.wet[box] = np.maximum(self.wet[box], np.minimum(1., a*(.83/65536.)))
            a[:] = np.rint(a*silk[box])
            a[:] = np.rint(a*self.sized[box])
        elif k in _DYE:
            if not hasattr(self, "wet"):
                raise ValueError("分染或罩色前须先润绢")
            gongbi.soften(q, box, float(w.max())*_DYE[k], "分")
            a[:] = np.rint(a*self.wet[box]*silk[box])
            a[:] = np.rint(a*self.sized[box])
        elif k == "晕":
            within = m.params.get("within", False)
            radius = float(w.max())*m.params.get("spread", .48)
            if within:
                if not hasattr(self, "sized"):
                    raise ValueError("界内晕染前须先封矾路")
                radius *= .64
            gongbi.soften(q, box, radius, "分")
            if within:
                a[:] = np.rint(a*self.sized[box])
            a[:] = np.rint(a*silk[box])
        elif k == "平" and not hasattr(self, "wet"):
            self.wet = np.zeros(q.shape, "f")

    sheet._contact = touch
    sheet.Graphite.apply = deposit

    class Atelier(glaze.ColourRenderer):
        def __init__(self, loads):
            super().__init__(loads)
            pad = self._sheet.blank().view(Paper)
            pad.area = np.s_[0:0, 0:0]

            def surface():
                pad[pad.area] = 0
                return pad
            self._sheet.blank = surface

        def close(self):
            nonlocal silk, warp
            silk = warp = None
            super().close()

    return Atelier
