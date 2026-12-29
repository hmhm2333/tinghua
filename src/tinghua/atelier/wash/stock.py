"""A single GPU sheet. Each batch deposits, spreads and mixes before the next."""
from pathlib import Path

import numpy as np

from ..opencl import Program


_LANES = 32
_CAPACITY = 220_000


def _bounds(xy, sides, width, height):
    # Leave the same room for the contact footprint and the subsequent spread.
    lengths = np.hypot(xy[:, 0] - xy[:, 2], xy[:, 1] - xy[:, 3])
    pad = max(4, float(sides.max()) * 3.36 + 8, 3.36 * float(lengths.max())) + 56
    points = xy.reshape(-1, 2)
    left, top = np.maximum(0, np.floor(points.min(0) - pad))
    right, bottom = np.minimum((width, height), np.ceil(points.max(0) + pad))
    if right <= left or bottom <= top:
        return None
    return int(left), int(top), int(right - left), int(bottom - top)


def _steps(radius):
    if radius <= 0:
        return ()
    if radius < 320:
        return (1, 2, 1)
    if radius < 860:
        return (1, 3, 6, 3, 1)
    return (1, 2, 4, 8, 5, 2, 1)


class Stock:
    """Keep the committed float4 (RGB and moisture) on the device until close."""

    def __init__(self, width, height):
        if any(type(n) is not int or n <= 0 for n in (width, height)):
            raise ValueError('expected positive pixel dimensions')
        self.width, self.height = width, height
        root = Path(__file__).parent
        header = (f'#define W {width}\n#define H {height}\n'
                  f'#define LANES {_LANES}\n#define FIBRE 1\n')
        code = (header.encode() + (root.parent / 'grain.cl').read_bytes()
                + b'\n' + (root / 'wet.cl').read_bytes())
        gpu = self._gpu = Program(code, ('stock', 'empty', 'deposit', 'fibres', 'blank',
                                         'prep', 'clearall', 'spread', 'applyink', 'view'))
        try:
            self.device = gpu.device
            n = width * height
            self._tooth = gpu.buffer(4 * n)
            self._fibres = gpu.buffer(16 * n)
            self._sheet = gpu.buffer(16 * n)
            self._deposit = gpu.buffer(4 * n)
            self._raw = gpu.buffer(4 * n)
            self._masks = (gpu.buffer(4 * n), gpu.buffer(4 * n))
            self._display = gpu.buffer(3 * n)
            self._inputs = tuple(gpu.buffer(16 * _CAPACITY) for _ in range(3))
            gpu.call('stock', n, self._tooth)
            gpu.call('fibres', n, self._tooth, self._fibres)
            gpu.call('empty', n, self._deposit)
            gpu.call('clearall', n, self._raw, *self._masks, 0, 0, width)
            gpu.call('blank', n, self._sheet, self._fibres)
            self._preview = False
        except BaseException:
            self.close()
            raise

    def paint(self, xy, sides, pressure, rgb, depth, water, *, commit=True):
        """Mix one batch of float32 contacts with the last committed sheet.

        A trial replaces the previous preview. An empty batch clears it.
        """
        gpu = self._gpu
        if gpu is None:
            raise RuntimeError('stock is closed')
        contact = xy, sides, pressure
        if any(a.ndim != 2 or a.shape != (len(xy), 4) or a.dtype != np.float32
               or not np.isfinite(a).all() for a in contact):
            raise ValueError('expected matching finite float32 (N, 4) contact arrays')
        if type(rgb) is not int or not 0 <= rgb <= 0xffffff:
            raise ValueError('expected an RGB integer')
        opacity, radius = round(depth * 1000), round(water * 1000)
        self._preview = False
        bounds = _bounds(xy, sides, self.width, self.height) if len(xy) else None
        if bounds is None:
            return
        left, top, w, h = bounds
        n, box = w * h, (left, top, w)

        # Uploading in pieces must not split one batch into multiple washes.
        for start in range(0, len(xy), _CAPACITY):
            stop = min(start + _CAPACITY, len(xy))
            for buf, data in zip(self._inputs, contact):
                gpu.put(buf, data[start:stop])
            gpu.call('deposit', _LANES * (stop - start), self._deposit, self._tooth,
                     *self._inputs, 0, 0, 0, self.width, self.height)
        gpu.call('prep', n, self._deposit, self._raw, *box)
        src = self._raw
        for k, step in enumerate(_steps(radius)):
            dst = self._masks[k % 2]
            gpu.call('spread', n, src, dst, self._fibres, self._sheet, *box, step, radius)
            src = dst

        if not commit:
            gpu.call('view', self.width * self.height, self._sheet, self._display)
        # Metal device arguments must not alias. A dry contact reads raw directly.
        mask = self._masks[0] if src is self._raw else src
        gpu.call('applyink', n, self._sheet, self._fibres, self._raw, mask, *box,
                 rgb, opacity, radius, self._display, int(commit))
        gpu.call('clearall', n, self._raw, *self._masks, *box)
        self._preview = not commit

    def rgb(self):
        """Read the current display as tightly packed RGB8, including a trial mark."""
        if self._gpu is None:
            raise RuntimeError('stock is closed')
        if not self._preview:
            self._gpu.call('view', self.width * self.height, self._sheet, self._display)
        return self._gpu.get(self._display, (self.height, self.width, 3), np.uint8).tobytes()

    def close(self):
        if self._gpu is not None:
            self._gpu.close()
            self._gpu = None
