"""Resident xuan page. A local input is Q16 mass, never a coverage mask."""
import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache
from threading import Lock

import numpy as np

from . import _opencl
from ._opencl import P, Bits, Z, I, check
from .brush import _DECODE, _ENCODE

# Water deposited per unit of mass. Negative denotes removal, zero dry contact.
_WATER = {'ink': 62, 'wash': 222, 'side': 66, 'dry': 0, 'split': 0, 'lift': -1}
# Beyond optical depth 12, even the remaining transmission rounds to zero.
_LIMIT = 12 * 65536
_TRANS = np.rint(np.exp(np.arange(_LIMIT + 1) / -65536.) * 65535).astype(np.uint16)
# Both optical absorption curves use a Q12 multiplier, indexed by stock Q12.
_GAIN = np.rint((np.arange(65536)[:, None] / 4096.) ** (.42, .78) * 4096).astype(np.uint16)
_lock = Lock()


@lru_cache(maxsize=1)
def _program():
    return _opencl._Engine('deposition.cl')


class Page:
    """One replay owns its paper, linear RGB16 paint and drying deadlines."""

    def __init__(self, stack, canvas, rgb, absorb, engine):
        self.w, self.h = canvas.pixels
        for field, shape, dtype in ((rgb, (self.h, self.w, 3), np.uint8),
                                    (absorb, (self.h, self.w), np.uint16)):
            if field.shape != shape or field.dtype != dtype or not field.flags.c_contiguous:
                raise ValueError('invalid xuan stock field')
        self.kernels = 0
        self.engine = _program() if engine is not None else None
        self.device = self.engine.name if self.engine else 'NumPy'
        if self.engine is None:
            self.rgb, self.absorb = rgb, absorb
            self.linear = _DECODE.astype(np.uint16)[rgb]
            self.end = np.zeros(absorb.shape, np.uint32)
        else:
            n = self.w * self.h
            self.buffers = (self._buffer(stack, 6*n), self._buffer(stack, 4*n),
                            *(self._buffer(stack, a) for a in
                              (rgb, absorb, _DECODE, _ENCODE, _GAIN, _TRANS)))
            self._send(0, (0, 0, self.w, self.h), 0)

    def _buffer(self, stack, source):
        e = self.engine
        # Upload immutable inputs once. Writable device storage is uninitialized.
        if isinstance(source, int):
            flags, size, address = 1, source, None
        else:
            flags, size, address = 4 | 32, source.nbytes, source.ctypes.data
        return e.create(stack, 'Buffer', (P, Bits, Z, P), e.context,
                        flags, size, address, release='MemObject')

    def _send(self, op, box, clock, params=(), depth=0., data=None):
        l, t, r, b = box
        e = self.engine
        bounds = (I*4)(l, t, r-l, b-t)
        page = (I*4)(self.w, self.h, op, clock)
        args = (I*4)(*params)
        with _lock:
            for i, v in enumerate((*self.buffers, data or P(), bounds, page,
                                   args, ct.c_double(depth))):
                check(e.set_arg(e.kernel, i, ct.sizeof(v), ct.byref(v)))
            check(e.enqueue(e.queue, e.kernel, 2, None, (Z*2)(r-l, b-t), None, 0, None, None))
        self.kernels += 1

    def water(self, box, amount, clock):
        l, t, r, b = box
        if not (0 <= l <= r <= self.w and 0 <= t <= b <= self.h and 0 <= amount <= 255):
            raise ValueError('invalid water box or amount')
        if not amount or l == r or t == b:
            return
        if self.engine is not None:
            self._send(1, box, clock, (amount,))
        else:
            end = self.end[t:b, l:r]
            end[:] = np.minimum(clock+255, np.maximum(clock, end)+amount)

    def paint(self, ys, xs, mass, color, depth, pen, clock):
        l, r, sx = xs.indices(self.w)
        t, b, sy = ys.indices(self.h)
        if (sx != 1 or sy != 1 or mass.shape != (b-t, r-l) or mass.dtype != np.uint32
                or not mass.flags.c_contiguous or not 0 <= depth <= 100):
            raise ValueError('invalid xuan mass patch or depth')
        fluid = _WATER[pen]
        if not mass.size or not depth:
            return
        target = _DECODE[list(color)]
        if self.engine is not None:
            # The queue retains the local buffer until this dispatch completes.
            with ExitStack() as stack:
                self._send(2, (l, t, r, b), clock, (*target, fluid), depth,
                           self._buffer(stack, mass))
            return

        # Bound scratch space for large washes. No neighborhood reads here.
        for row in range(t, b, 128):
            stop = min(row+128, b)
            area = np.s_[row:stop, l:r]
            m = mass[row-t:stop-t]
            exposure = m.astype(np.float64) * depth
            if fluid:
                end = self.end[area]
                old = np.maximum(end, clock) - clock
            if fluid > 0:
                gain = _GAIN[self.absorb[area], int(pen == 'wash')]
                # Pre-existing water dilutes local pigment by up to one half.
                exposure *= gain.astype(np.uint32) * (4096-old*8)
                exposure *= 2.**-24
                # Even the least fluid wet pen saturates water before mass 5.
                added = (np.minimum(m, 5*65536)*fluid + 32768) >> 16
                end[:] = clock + np.minimum(old+added, 255)
            keep = _TRANS[np.minimum(exposure+.5, _LIMIT).astype(np.uint32)].astype(np.uint32)
            if fluid < 0:
                target = _DECODE[self.rgb[area]]
                end[:] = clock + (old*keep+32767)//65535
            layer = self.linear[area]
            k = keep[:, :, None]
            layer[:] = (layer*k + target*(65535-k) + 32767)//65535

    def finish(self, clock, margins):
        """Return a snapshot without consuming the page or advancing its clock."""
        mx, my = margins
        if self.engine is None:
            rgb = _ENCODE[self.linear]
            wet = (np.maximum(self.end, clock)-clock).astype(np.uint8)
            for pad, colors, water in ((mx, rgb.swapaxes(0, 1), wet.T), (my, rgb, wet)):
                if pad:
                    colors[:pad] = colors[-pad:] = 255
                    water[:pad] = water[-pad:] = 0
            return rgb.tobytes(), wet

        n = self.w * self.h
        out = np.empty(n+1, np.uint32)
        out[-1] = 0
        e = self.engine
        with ExitStack() as stack:
            result = self._buffer(stack, out.nbytes)
            self._send(3, (0, 0, self.w, self.h), clock, (mx, my), data=result)
            check(e.read(e.queue, result, 1, 0, out.nbytes, out.ctypes.data, 0, None, None))
        if out[-1] != 0xa5c0ffee:
            raise RuntimeError('invalid deposition readback')
        pixels = out[:-1].view(np.uint8)
        return pixels[:3*n].tobytes(), pixels[3*n:].copy().reshape(self.h, self.w)
