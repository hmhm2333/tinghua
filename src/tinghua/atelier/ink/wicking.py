"""Optional OpenCL evolution of linear paint and residual water on xuan."""
from contextlib import closing
from pathlib import Path

import numpy as np

from ..opencl import Program


_STRIDES = (1, 2, 3, 1, 4, 1, 2, 1)


def advance(paint, water, absorb, ground, *, start, steps):
    """Evolve two float32 arrays in place. Resume with the cumulative step count.

    Each pixel holds its current linear RGB and wetness. The immutable paper
    supplies the unpainted RGB and absorption at that same position.
    """
    if type(start) is not int or start < 0 or type(steps) is not int or not 0 <= steps <= 256:
        raise ValueError('expected a nonnegative start and 0..256 material steps')
    if (water.ndim != 2 or absorb.shape != water.shape or
            paint.shape != water.shape + (3,) or ground.shape != paint.shape or
            paint.dtype != np.float32 or water.dtype != np.float32 or
            not paint.flags.writeable or not water.flags.writeable):
        raise ValueError('expected writable float32 RGB and water with matching paper arrays')
    if not steps:
        return

    # At most one stride per axis per step, including diagonal phases.
    # Outside this halo no pair can exchange colour or water.
    rows = np.flatnonzero(water.any(axis=1))
    if not rows.size:
        return
    cols = np.flatnonzero(water.any(axis=0))
    phases = range(start, start+steps)
    margin = sum(_STRIDES[k % 8] for k in phases)
    area = np.s_[max(0, rows[0]-margin):rows[-1]+margin+1,
                 max(0, cols[0]-margin):cols[-1]+margin+1]
    h, w = water[area].shape
    packed = np.empty((h, w, 4), np.float32)
    with closing(Program(Path(__file__).with_suffix('.cl').read_bytes(), ('wick',))) as gpu:
        current, other, field = (gpu.buffer(packed.nbytes) for _ in range(3))
        packed[..., :3], packed[..., 3] = paint[area], water[area]
        gpu.put(current, packed)
        packed[..., :3], packed[..., 3] = ground[area], absorb[area]
        gpu.put(field, packed)
        for k in phases:
            gpu.call('wick', w*h, current, other, field, w, h, _STRIDES[k % 8], int(k % 3 == 1))
            current, other = other, current
        result = gpu.get(current, packed.shape, np.float32)
    paint[area], water[area] = result[..., :3], result[..., 3]
