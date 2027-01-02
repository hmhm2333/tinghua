"""One xuan sheet for both sequential replay and interactive contact previews."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import math
import re

import numpy as np

from ...platform_backend import use_metal
from ...model import Canvas
from .contact import Xuan, _bounds, _TOOLS
from .paper import WIDTH_FACTOR, modulate, touch, xuan
from ..pigment import Pigment, apply, decode_rgb, encode_rgb


@dataclass(frozen=True)
class Stroke:
    id: str
    owner: str
    seed: str
    xy: tuple
    w: tuple
    p: tuple
    pen: str
    brush: str
    pigment: Pigment
    depth: float
    mode: str
    until: float | None
    water: float | None
    settle: int
    roll: tuple
    charge: tuple
    split: tuple


def numbers(values, least, most, lo, hi, label):
    if type(values) not in (list, tuple) or not least <= len(values) <= most:
        raise ValueError(f'{label} needs {least}–{most} numbers')
    if any(type(x) not in (float, int) or not lo <= x <= hi for x in values):
        raise ValueError(f'invalid {label}')
    return tuple(map(float, values))


def parse(row, width, height):
    required = {'id', 'owner', 'xy', 'w', 'p', 'pen', 'brush', 'load'}
    if type(row) is not dict or set(row) - {'seed', 'params'} != required:
        raise ValueError('expected a marked stroke with brush, load and optional seed and params')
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
    params = row.get('params', {})
    allowed = {'until', 'water', 'settle'}
    if row['brush'] == '运':
        if row['pen'] != 'ink':
            raise ValueError('运 uses pen=ink and roll for the brush angle')
        allowed.update(('roll', 'charge', 'split'))
    if type(params) is not dict or params.keys() - allowed:
        raise ValueError('invalid ink parameters')

    def profile(key, default, lo):
        values = params.get(key, default)
        if type(values) in (int, float):
            values = (values,)
        return numbers(values, 1, 32, lo, 1, key)

    until, water, settle = params.get('until'), params.get('water'), params.get('settle', 0)
    if 'until' in params and (type(until) not in (int, float) or not 0 < until <= 1):
        raise ValueError('until must be above 0 and up to 1')
    if 'water' in params and (type(water) not in (int, float) or not 0 <= water <= 1):
        raise ValueError('water must be in [0, 1]')
    if type(settle) is not int or not 0 <= settle <= 256:
        raise ValueError('settle must be an integer in [0, 256]')
    load = row['load']
    if type(load) is not dict or set(load) != {'depth', 'mode', 'pigment'}:
        raise ValueError('load needs depth, mode and pigment')
    mode, depth, ink = load['mode'], load['depth'], load['pigment']
    if mode not in ('opaque', 'glaze', 'linear'):
        raise ValueError('unknown colour operation')
    if type(depth) not in (int, float) or not 0 <= depth <= 100 or (depth == 0 and not water):
        raise ValueError('depth must be above 0 and up to 100, or 0 with positive water')
    if type(ink) is not dict or set(ink) != {'k', 's'}:
        raise ValueError('pigment needs k and s')
    pigment = Pigment(*(numbers(ink[key], 3, 3, 0, np.finfo(float).max, key) for key in ('k', 's')))
    if mode == 'opaque' and any(k == s == 0 for k, s in zip(pigment.k, pigment.s)):
        raise ValueError('an inert channel has no opaque colour')
    return Stroke(row['id'], row['owner'], seed, xy, w, p, row['pen'], row['brush'],
                  pigment, depth, mode, until, water, settle,
                  profile('roll', 0, -1), profile('charge', 1, 0), profile('split', 0, 0))


def _marks(rows, canvas):
    marks = [parse(row, canvas.width, canvas.height) for row in rows]
    if len({m.id for m in marks}) != len(marks):
        raise ValueError('duplicate mark id')
    return marks


def colour(paint, q, mark):
    y, x = q.nonzero()
    if not y.size:
        return
    box = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    amount = q[box].astype('float64') * (mark.depth/65536.)
    if mark.mode != 'glaze':
        amount = -np.expm1(-amount)
    paint[box] = apply(paint[box], mark.pigment, amount, mark.mode)


class _Contact:
    """Sample once. With a fractional stop, retain whole segments by travel."""

    def __init__(self, mark):
        self.full = touch(mark)
        self.ends = None

    def upload(self, mark):
        """Pack the moving brush face once, retaining real widths for bounds and water."""
        if mark.brush != '运':
            return self.full
        xy, sides, force = self.full
        lengths = np.hypot(xy[:, 2]-xy[:, 0], xy[:, 3]-xy[:, 1]).astype(float)
        self.ends = np.cumsum(lengths)
        mid = self.ends - .5 * lengths
        t = mid / self.ends[-1]

        def sample(values):
            return np.interp(t, np.linspace(0, 1, len(values)), values)

        # Keep the same bundle identity across edits and partial replay.
        phase = int.from_bytes(sha256(mark.seed.encode()).digest()[:2], 'big') / 32
        face = np.empty_like(sides)
        face[:, :2] = .5 * (sides[:, :2] + sides[:, 2:])
        face[:, 2] = sample(mark.charge)
        face[:, 3] = sample(mark.split)
        state = np.empty_like(force)
        state[:, 0] = force[:, :2].mean(axis=1)
        state[:, 1] = sample(mark.roll)
        state[:, 2] = 19
        state[:, 3] = mid + phase
        return xy, face, state

    def prefix(self, fraction):
        if fraction == 1:
            return self.full
        if self.ends is None:
            xy = self.full[0]
            self.ends = np.cumsum(np.hypot(xy[:, 2]-xy[:, 0], xy[:, 3]-xy[:, 1]))
        n = max(1, self.ends.searchsorted(self.ends[-1] * fraction, side='right'))
        return tuple(a[:n] for a in self.full)


class _Session:
    """GPU contact scratch and the committed float32 colour and wetness."""

    def __init__(self, canvas, trace=None):
        self.pixels = canvas.pixels
        self.trace = trace
        self.count = self.segments = self.steps = 0
        self.contact = None
        self.ground = None
        gpu = self.gpu = Xuan(*self.pixels)
        try:
            shape = self.pixels[::-1]
            size = math.prod(shape)
            self.tooth = gpu.buffer(4*size)
            gpu.call('stock', size, self.tooth)
            relief, tone, self.absorb, self.ridges = xuan(gpu.get(self.tooth, shape, np.float32))
            gpu.put(self.tooth, relief)
            rgb = np.minimum(255, np.arange(256)[:, None]*np.array([[247, 242, 228]])/233)
            self.palette = decode_rgb(np.rint(rgb).astype('uint8')).astype('float32')
            self.tone = np.rint(tone).astype('uint8')
            self.paint = self.palette[self.tone]
            if trace is not None:
                trace.ground(relief, tone, self.absorb, self.ridges, self.paint)
            self.water = np.zeros(shape, 'f')
            self.scratch = gpu.buffer(4*size)
            # At most 31 diagonals sampled at the minimum step of .52 design units.
            capacity = math.ceil(31 * math.hypot(canvas.width, canvas.height) / .52)
            self.inputs = tuple(gpu.buffer(16*capacity) for _ in range(3))
        except BaseException:
            gpu.close()
            raise

    def close(self):
        self.gpu.close()

    def deposit(self, mark, fraction=1.):
        """Return the affected rectangle and linear RGB. Only 1 commits a row."""
        gpu = self.gpu
        if self.contact is None:
            self.contact = _Contact(mark)
            for buf, data in zip(self.inputs, self.contact.upload(mark)):
                gpu.put(buf, data)
        stop = mark.until if mark.until is not None else fraction
        xy, sides, pressure = self.contact.prefix(stop)
        area = _bounds(xy, sides, self.pixels)
        y, x = area
        h, w = y.stop-y.start, x.stop-x.start
        gpu.call('empty', w*h, self.scratch)
        gpu.call('deposit', len(xy), self.scratch, self.tooth, *self.inputs, 0, x.start, y.start, w, h)
        q = gpu.get(self.scratch, (h, w), np.int32)
        if q.min() < 0:
            raise OverflowError('ink deposit exceeds int32 capacity')
        if self.trace is not None:
            self.trace.raw(area, xy, sides, pressure, q)

        # Only deposit the prefix, but keep the original stroke's split axis and
        # width scale. modulate writes wetness in-place inside this box only.
        trial = fraction < 1
        paint = self.paint[area]
        if trial:
            paint = paint.copy()
            saved = self.water[area].copy()
        try:
            options = {} if mark.water is None else {'moisture': mark.water}
            modulate(q, area, mark.brush, *self.contact.full[:2],
                     self.absorb, self.ridges, self.water, **options)
        finally:
            if trial:
                self.water[area] = saved
        if mark.depth:
            colour(paint, q, mark)
        if trial:
            return area, paint

        self.contact = None
        self.count += 1
        self.segments += len(xy)
        if stop == 1 and mark.settle:
            from .wicking import advance
            if self.ground is None:
                self.ground = self.palette[self.tone]
            advance(self.paint, self.water, self.absorb, self.ground, start=self.steps, steps=mark.settle)
            self.steps += mark.settle
        if self.trace is not None:
            self.trace.painted(area, q, self.water, self.paint)
        if stop == 1 and mark.settle:
            return np.s_[0:self.pixels[1], 0:self.pixels[0]], self.paint
        return area, paint


def replay(rows, trace=None, *, width=1920, height=1080):
    if type(rows) is not list:
        raise ValueError('expected a list of ink strokes')
    canvas = Canvas(width, height, paper='xuan')
    if min(width, height) < 64:
        raise ValueError('ink design dimensions must each be at least 64')
    marks = _marks(rows, canvas)
    with closing(_Session(canvas, trace)) as sheet:
        for mark in marks:
            sheet.deposit(mark)
        if trace is not None:
            trace.finish(sheet.water, sheet.paint)
        info = dict(backend='mixed', contact='gpu', api='Metal' if use_metal() else 'OpenCL', device=sheet.gpu.device,
                    pixels=list(sheet.pixels), count=sheet.count, segments=sheet.segments,
                    wet_sha256=sha256(sheet.water).hexdigest(), paint_sha256=sha256(sheet.paint).hexdigest())
    return encode_rgb(sheet.paint).tobytes(), info
