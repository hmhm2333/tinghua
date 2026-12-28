"""Sequential motion-paper replay. Each invocation owns the device and sheet."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import math
import re

import numpy as np

from ...model import Canvas
from .contact import _bounds, _TOOLS
from ..opencl import OpenCL
from .paper import WIDTH_FACTOR, modulate, touch, xuan
from ..pigment import Pigment, apply, decode_rgb, encode_rgb


@dataclass(frozen=True)
class Stroke:
    seed: str
    xy: tuple
    w: tuple
    p: tuple
    pen: str
    brush: str
    pigment: Pigment
    depth: float
    mode: str


def numbers(values, least, most, lo, hi, label):
    if type(values) not in (list, tuple) or not least <= len(values) <= most:
        raise ValueError(f'{label} needs {least}–{most} numbers')
    if any(type(x) not in (float, int) or not lo <= x <= hi for x in values):
        raise ValueError(f'invalid {label}')
    return tuple(map(float, values))


def parse(row, width, height):
    required = {'id', 'owner', 'xy', 'w', 'p', 'pen', 'brush', 'load'}
    if type(row) is not dict or set(row) - {'seed'} != required:
        raise ValueError('expected a marked stroke with brush, load and optional seed')
    seed = row.get('seed', row['id'])
    if any(type(s) is not str or not re.fullmatch(r'[\w.-]{1,64}', s) or s in ('.', '..')
           for s in (row['id'], row['owner'], seed)):
        raise ValueError('invalid id, owner or seed')
    if type(row['pen']) is not str or row['pen'] not in _TOOLS:
        raise ValueError('unknown colour pen or unsupported lift')
    if type(row['brush']) is not str or row['brush'] not in WIDTH_FACTOR:
        raise ValueError('unknown ink brush')
    xy = numbers(row['xy'], 4, 64, 0, max(width, height), 'xy')
    if len(xy) % 2 or max(xy[::2]) > width or max(xy[1::2]) > height:
        raise ValueError(f'expected complete {width} × {height} coordinates')
    if any(math.hypot(xy[i]-xy[i-2], xy[i+1]-xy[i-1]) < .5 for i in range(2, len(xy), 2)):
        raise ValueError('successive points must be at least .5 apart')
    w = numbers(row['w'], 1, 32, .1, 14, 'w')
    p = numbers(row['p'], 1, 32, .015, 1, 'p')
    load = row['load']
    if type(load) is not dict or set(load) != {'depth', 'mode', 'pigment'}:
        raise ValueError('load needs depth, mode and pigment')
    mode, depth, ink = load['mode'], load['depth'], load['pigment']
    if mode not in ('opaque', 'glaze', 'linear'):
        raise ValueError('unknown colour operation')
    if type(depth) not in (int, float) or not 0 < depth <= 100:
        raise ValueError('depth must be above 0 and up to 100')
    if type(ink) is not dict or set(ink) != {'k', 's'}:
        raise ValueError('pigment needs k and s')
    pigment = Pigment(*(numbers(ink[key], 3, 3, 0, np.finfo(float).max, key) for key in ('k', 's')))
    if mode == 'opaque' and any(k == s == 0 for k, s in zip(pigment.k, pigment.s)):
        raise ValueError('an inert channel has no opaque colour')
    return Stroke(seed, xy, w, p, row['pen'], row['brush'], pigment, depth, mode)


def colour(paint, q, mark):
    y, x = q.nonzero()
    if not y.size:
        return
    box = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    amount = q[box].astype('float64') * (mark.depth/65536.)
    if mark.mode != 'glaze':
        amount = -np.expm1(-amount)
    paint[box] = apply(paint[box], mark.pigment, amount, mark.mode)


def replay(rows, trace=None, *, width=1920, height=1080):
    if type(rows) is not list:
        raise ValueError('expected a list of ink strokes')
    pixels = Canvas(width, height, paper='xuan').pixels
    if min(width, height) < 64:
        raise ValueError('ink design dimensions must each be at least 64')
    marks = [parse(row, width, height) for row in rows]
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('duplicate mark id')
    shape = pixels[::-1]
    size = math.prod(pixels)
    # At most 31 diagonals sampled at the minimum step of .52 design units.
    capacity = math.ceil(31 * math.hypot(width, height) / .52)
    with closing(OpenCL(*pixels)) as gpu:
        tooth = gpu.buffer(4*size)
        gpu.call('stock', size, tooth)
        relief, tone, absorb, ridges = xuan(gpu.get(tooth, shape, np.float32))
        gpu.put(tooth, relief)
        palette = np.rint(np.minimum(255, np.arange(256)[:, None]*np.array([[247, 242, 228]])/233)).astype('uint8')
        paint = decode_rgb(palette[np.rint(tone).astype('uint8')]).astype('float32')
        if trace is not None:
            trace.ground(relief, tone, absorb, ridges, paint)
        water = np.zeros(shape, 'f')
        scratch = gpu.buffer(4*size)
        inputs = tuple(gpu.buffer(16*capacity) for _ in range(3))
        segments = 0
        for mark in marks:
            xy, sides, pressure = touch(mark)
            segments += len(xy)
            area = _bounds(xy, sides, pixels)
            y, x = area
            h, w = y.stop-y.start, x.stop-x.start
            for buf, data in zip(inputs, (xy, sides, pressure)):
                gpu.put(buf, data)
            gpu.call('empty', w*h, scratch)
            gpu.call('deposit', len(xy), scratch, tooth, *inputs, 0, x.start, y.start, w, h)
            q = gpu.get(scratch, (h, w), np.int32)
            if q.min() < 0:
                raise OverflowError('ink deposit exceeds int32 capacity')
            if trace is not None:
                trace.raw(area, xy, sides, pressure, q)
            modulate(q, area, mark.brush, xy, sides, absorb, ridges, water)
            colour(paint[area], q, mark)
            if trace is not None:
                trace.painted(area, q, water, paint)
        if trace is not None:
            trace.finish(water, paint)
        info = dict(backend='mixed', contact='gpu', api='OpenCL', device=gpu.device, pixels=list(pixels), count=len(marks),
                    segments=segments, wet_sha256=sha256(water).hexdigest(),
                    paint_sha256=sha256(paint).hexdigest())
    return encode_rgb(paint).tobytes(), info
