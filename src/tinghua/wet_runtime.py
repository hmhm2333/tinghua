"""One private xuan page per replay, sharing only the compiled kernel."""
import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache
from threading import Lock

import numpy as np

from ._opencl import _Engine, P, Bits, Z, I, check

_lock = Lock()


@lru_cache(maxsize=1)
def _program():
    return _Engine('wet.cl')


class Page:
    def __init__(self, stack, grain, light, *, program=None, channels=2):
        self.engine = _program() if program is None else program
        self.device = self.engine.name
        self.kernels = 0
        self.h, self.w = grain.shape[:2]
        self.result = np.zeros((self.h, self.w, channels), np.uint32)
        self.state = self._buffer(stack, self.result)
        self.grain = self._buffer(stack, grain)
        self.light = self._buffer(stack, light)

    def _buffer(self, stack, array):
        return self.engine.create(stack, 'Buffer', (P, Bits, Z, P), self.engine.context,
                                  33, array.nbytes, array.ctypes.data, release='MemObject')

    def _send(self, op, box, args, source=None, target=None):
        l,t,r,b = box
        e = self.engine
        bounds = (I*4)(l,t,r-l,b-t)
        params = (I*16)(op, self.w, *args)
        with _lock:
            for i, value in enumerate((self.state, self.grain, self.light,
                                       source or self.state, target or self.state, bounds, params)):
                check(e.set_arg(e.kernel, i, ct.sizeof(value), ct.byref(value)))
            check(e.enqueue(e.queue, e.kernel, 2, None, (Z*2)(r-l,b-t), None, 0, None, None))
        self.kernels += 1

    def water(self, box, amount, clock, seal=0):
        self._send(0, box, (clock, amount, seal))

    def ink(self, box, fields, args, steps):
        # Command queue retains all argument buffers through completion.
        with ExitStack() as stack:
            a = self._buffer(stack, fields)
            b = self.engine.create(stack, 'Buffer', (P, Bits, Z, P), self.engine.context,
                                   1, fields.nbytes, None, release='MemObject')
            self._send(1, box, args, a, b)
            for step in steps:
                self._send(2, box, (args[0], step, *args[2:]), b, a)
                a, b = b, a
            self._send(3, box, args, b)

    def finish(self, clock, margins):
        self._send(4, (0, 0, self.w, self.h), (clock, *margins))
        e = self.engine
        check(e.read(e.queue, self.state, 1, 0, self.result.nbytes,
                     self.result.ctypes.data, 0, None, None))
        return self.result
