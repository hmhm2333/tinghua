"""Native graphite on the original landscape sheet."""
from __future__ import annotations

import math

from ..base import _fibres, _contact, prefix
import numpy as np

from .opencl import OpenCL


def _bounds(xy, sides, width, height):
    # Conservative rectangle for the old kernel's longitudinal and lateral falloff.
    span = np.hypot(xy[:, 0] - xy[:, 2], xy[:, 1] - xy[:, 3])
    pad = (3.36 * np.maximum(sides.max(axis=1), span) + 6.)[:, None]
    low = np.minimum(xy[:, :2], xy[:, 2:]) - pad
    high = np.maximum(xy[:, :2], xy[:, 2:]) + pad
    x, y = np.maximum(np.floor(low.min(axis=0)), 0).astype(int)
    u, v = np.minimum(np.ceil(high.max(axis=0)), [width, height]).astype(int)
    return np.s_[y:v, x:u]


class Graphite:
    """GPU holds only immutable stock and per-contact scratch space."""

    def __init__(self, width, height):
        _W, _H = self.size = width * 2, height * 2
        capacity = math.ceil(31 * math.hypot(width, height) / .52)
        gpu = self._gpu = OpenCL(_W, _H)
        try:
            self.device = gpu.device
            pixels = _H * _W
            self._tooth = gpu.buffer(4 * pixels)
            gpu.call("stock", pixels, self._tooth)
            height, self._base = _fibres(gpu.get(self._tooth, (_H, _W), np.float32))
            gpu.put(self._tooth, height)
            self._scratch = gpu.buffer(4 * pixels)
            self._inputs = tuple(gpu.buffer(16 * capacity) for _ in range(3))
        except BaseException:
            gpu.close()
            raise

    def blank(self):
        return np.zeros(self.size[::-1], dtype=np.int32)

    def _deposit(self, xy, sides, pressure):
        area = _bounds(xy, sides, *self.size)
        h, w = (int(d.stop-d.start) for d in area)
        gpu = self._gpu
        for buf, a in zip(self._inputs, (xy, sides, pressure)):
            gpu.put(buf, a)
        gpu.call("empty", w * h, self._scratch)
        gpu.call("deposit", len(xy), self._scratch, self._tooth, *self._inputs,
                 0, area[1].start, area[0].start, w, h)
        depth = gpu.get(self._scratch, (h, w), np.int32)
        if depth.min() < 0:
            raise OverflowError("contact exceeds int32 capacity")
        depth.flags.writeable = False
        return area, depth

    def contact(self, mark):
        """An immutable local readback, before any lift, transfer or colour operation."""
        return self._deposit(*prefix(_contact(mark), mark.until))

    def apply(self, q, mark):
        self.apply_tile(q, mark, *self.contact(mark))

    @staticmethod
    def apply_tile(q, mark, area, depth):
        region = q[area]
        if mark.pen == "lift":
            # Only remove existing material. Do not lighten the stock itself.
            region[:] = np.rint(region * np.exp(depth.astype("f") * (-1 / 65536.)))
        else:
            region += depth
            if region.min() < 0:
                raise OverflowError("graphite deposit exceeds int32 capacity")

    def photo(self, q, area=None):
        paper = self._base if area is None else self._base[area]
        density = -np.expm1(q.astype("f") * (-1 / 65536.))
        return np.rint(paper - (paper - 18) * density).astype(np.uint8)

    def close(self):
        self._gpu.close()


def _tinted_palette(tint):
    level = np.arange(256, dtype="d")[:, None]
    amount = np.clip((level - 18) / (233 - 18), 0., 1.)
    return np.clip(np.floor(level + amount * tint + .5), 0, 255).astype(np.uint8)


_PALETTE = _tinted_palette((15, -3, -26))
