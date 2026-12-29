"""Motion 39bd2ec: one scoped contact program per canvas, with explicit materials."""
from __future__ import annotations
from dataclasses import dataclass, field
from types import SimpleNamespace
from .pigment import Pigment, decode_rgb, encode_rgb, apply
from . import opencl
from ..model import Canvas, Mark, name
import hashlib
import math

import numpy as np

_TOOLS = {"hb": 1, "side": 2, "ink": 4, "lift": 5, "coal": 7, "nib": 8, "dry": 12}
def _fibres(base):
    import cv2

    rng = np.random.default_rng(1729)

    def unit(x):
        return (x - x.mean()) / x.std()

    def fibre(k, sx, sy):
        noise = rng.standard_normal(base.shape, dtype="f")
        return unit(cv2.GaussianBlur(noise, (k, k), sigmaX=sx, sigmaY=sy))

    dent = fibre(7, .81, .96)
    fine = fibre(5, .41, .48)
    grain = 1.79 * unit(.85 * fine + .55 * dent + .32 * fibre(13, 1.45, 1.84) + .19 * base)
    height = unit(.26 * base + .56 * fibre(5, .46, .49) + .31 * fibre(7, .83, .74)
                  - .18 * fine + .22 * dent)
    tone = unit(.74 * fibre(5, .49, .55) + .60 * fibre(7, .86, 1.04) + .33 * fibre(13, 1.75, 1.46))
    body = 233 + 9.7 * tone - 2.45 * np.maximum(-tone - .82, 0)**2
    reflected = body + np.clip(grain * 4.75, -10, 10)
    return height * 1.02, np.clip(233 + .67 * (reflected - 233), 18, 252).astype("f")


def _travel(points):
    return np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def _path(points, distance):
    from scipy.interpolate import CubicHermiteSpline

    unit = np.diff(points, axis=0) / np.diff(distance)[:, None]
    tangents = np.gradient(points, distance, axis=0)
    bend = np.sum(unit[:-1] * unit[1:], axis=1)
    tangents[1:-1] = .5 * (unit[1:] + unit[:-1]) * np.clip(.6 + .44 * bend, 0, 1)[:, None] * .97
    length = distance[-1]
    return CubicHermiteSpline(distance / length, points, tangents * length)


def _curve(values, t):
    return np.interp(t, np.linspace(0, 1, len(values)), values)


def _pairs(a):
    return np.c_[a[:-1], a[1:]].astype("f")


def _contact(mark):
    # Matches B8 Atelier.g(sample=id). Neither owner nor input order enters the stream.
    seed = hashlib.blake2s(("paired|" + mark.seed).encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(seed, "big"))
    points = np.asarray(mark.xy).reshape(-1, 2)
    distance = _travel(points)
    length = distance[-1]
    mid = float(np.mean(mark.w))
    step = max(.52, .48 + .165 * mid)
    count = max(6, len(points) * 3, len(mark.w), len(mark.p), math.ceil(length / step) + 1)
    t = np.linspace(0, 1, count)
    q = _path(points, distance)(t)
    radius = _curve(mark.w, t)
    force = _curve(mark.p, t)

    def vary(t, scale):
        return _curve(rng.standard_normal(max(2, int(length / scale + 1.5))), t)

    # Correlated wrist movement, fixed landmarks at entry and exit.
    v = np.gradient(q, axis=0)
    normal = (v / np.maximum(.00001, np.linalg.norm(v, axis=1)[:, None]))[:, ::-1] * [1, -1]
    error = .78 * vary(t, 62) + .42 * vary(t, 19) + .13 * vary(t, 6.2)
    error *= .36 * min(.88 + .076 * mid, .17 + .06 * math.sqrt(length), 1.45, length / 30)
    window = np.sin(t * np.pi).clip(min=0)**.68
    q += normal * (window * error)[:, None]
    t = _travel(q)
    t /= t[-1]
    f0 = min(.33, (3.1 + .6 * mid) / length + .047) * rng.uniform(.65, 1.35)
    f1 = min(.38, (4. + .5 * mid) / length + .05) * rng.uniform(.75, 1.4)
    entry = 1. - (1. - .83) * np.exp(-t / f0 * 1.8)
    exit_ = 1. - (1. - .55) * np.exp(-(1. - t) / f1 * 1.6)
    press = entry * exit_
    wobble, small = vary(t, 27), vary(t, 9)
    force *= press * np.clip(1. + .067 * wobble + .027 * small, .70, 1.27)
    tilt = np.tanh(vary(t, 48)) * (.045 if mark.pen == "ink" else .12)
    radius *= (.43 + .57 * press) * np.clip(1. + .082 * wobble + .04 * small, .63, 1.42)
    sides = np.c_[radius * (1. + tilt), radius * (1. - tilt)]
    pressure = np.empty((count - 1, 4), dtype="f")
    pressure[:, :2] = _pairs(np.clip(force, .015, 1.))
    pressure[:, 2:] = _TOOLS[mark.pen], 1.
    return _pairs(q * 2), _pairs(sides * 2), pressure


@dataclass(frozen=True, slots=True)
class Load:
    pigment: Pigment
    depth: float = 1.
    mode: str = "glaze"

    def __post_init__(self):
        if not isinstance(self.pigment,Pigment) or self.mode not in ('glaze','opaque','linear'):
            raise ValueError("choose one prepared paint and a valid layer operation")
        if type(self.depth) not in (int,float) or not 0 < self.depth <= 100:
            raise ValueError("depth must be above 0 and up to 100")



@dataclass(frozen=True)
class Touch:
    id: str
    owner: str
    xy: tuple
    w: tuple
    p: tuple
    pen: str
    seed: str
    brush: str
    params: dict = field(hash=False)
    until: float | None = None


def cutoff(params):
    """Read a persisted travel stop without passing it to the brush options."""
    if not isinstance(params, dict):
        raise ValueError('expected brush parameters')
    if 'until' not in params:
        return None
    stop = params.pop('until')
    if type(stop) is not float or not 0 < stop < 1:
        raise ValueError('until must be a fraction between zero and one')
    return stop


def prefix(contact, until):
    """Cut sampled contacts, keeping their original texture, widths and pressure."""
    if until is None:
        return contact
    xy = contact[0]
    ends = np.cumsum(np.hypot(xy[:, 2]-xy[:, 0], xy[:, 3]-xy[:, 1]))
    n = max(1, ends.searchsorted(ends[-1] * until, side='right'))
    return tuple(part[:n] for part in contact)


def _paper(WIDTH, HEIGHT):
    # The original adapters patch global functions. Bind them to a single run.
    _H, _W = HEIGHT * 2, WIDTH * 2
    _CAPACITY = math.ceil(31 * math.hypot(WIDTH, HEIGHT) / .52)
    sheet = SimpleNamespace(_H=_H, _W=_W, _CAPACITY=_CAPACITY, _fibres=_fibres,
        _contact=_contact, OpenCL=opencl.OpenCL, _travel=_travel,
        _path=_path, _pairs=_pairs, _curve=_curve)
    def _bounds(xy, sides):
        # Conservative rectangle for the old kernel's longitudinal and lateral falloff.
        span = np.hypot(xy[:, 0] - xy[:, 2], xy[:, 1] - xy[:, 3])
        pad = (3.36 * np.maximum(sides.max(axis=1), span) + 6.)[:, None]
        low = np.minimum(xy[:, :2], xy[:, 2:]) - pad
        high = np.maximum(xy[:, :2], xy[:, 2:]) + pad
        x, y = np.maximum(np.floor(low.min(axis=0)), 0).astype(int)
        u, v = np.minimum(np.ceil(high.max(axis=0)), [_W, _H]).astype(int)
        return np.s_[y:v, x:u]


    class Graphite:
        """GPU holds only immutable stock and per-contact scratch space."""

        def __init__(self):
            gpu = self._gpu = sheet.OpenCL(_W, _H)
            try:
                self.device = gpu.device
                pixels = _H * _W
                self._tooth = gpu.buffer(4 * pixels)
                gpu.call("stock", pixels, self._tooth)
                height, self._base = sheet._fibres(gpu.get(self._tooth, (_H, _W), np.float32))
                gpu.put(self._tooth, height)
                self._scratch = gpu.buffer(4 * pixels)
                self._inputs = tuple(gpu.buffer(16 * _CAPACITY) for _ in range(3))
            except BaseException:
                gpu.close()
                raise

        def blank(self):
            return np.zeros((_H, _W), dtype=np.int32)

        def apply(self, q, mark):
            xy, sides, pressure = prefix(sheet._contact(mark), mark.until)
            area = sheet._bounds(xy, sides)
            region = q[area]
            h, w = region.shape
            gpu = self._gpu
            for buf, a in zip(self._inputs, (xy, sides, pressure)):
                if len(a) > _CAPACITY:
                    raise ValueError("contact exceeds GPU capacity")
                gpu.put(buf, a)
            gpu.call("empty", w * h, self._scratch)
            gpu.call("deposit", len(xy), self._scratch, self._tooth, *self._inputs,
                     0, area[1].start, area[0].start, w, h)
            depth = gpu.get(self._scratch, (h, w), np.int32)
            if mark.pen == "lift":
                # Only remove existing material. Do not lighten the stock itself.
                region[:] = np.rint(region * np.exp(depth.astype("f") * (-1 / 65536.)))
            else:
                region += depth
                if region.min() < 0:
                    raise OverflowError("graphite deposit exceeds int32 capacity")

        def photo(self, q):
            density = -np.expm1(q.astype("f") * (-1 / 65536.))
            return np.rint(self._base - (self._base - 18) * density).astype(np.uint8)

        def close(self):
            self._gpu.close()

    sheet._bounds = _bounds
    sheet.Graphite = Graphite
    glaze = SimpleNamespace(apply=apply)

    class ColourRenderer:
        def __init__(self, loads):
            self._loads = loads
            self._sheet = Graphite()
            self.device = self._sheet.device
            self._last = ()
            try:
                self._base = decode_rgb(glaze._PALETTE[self._sheet.photo(
                    self._sheet.blank())]).astype('float32')
            except BaseException:
                self.close()
                raise

        def _contact(self, paint, mark, *, commit=True):
            if mark.pen=='lift':
                raise ValueError('colour lift has no calibrated model')
            if mark.owner not in self._loads:
                raise ValueError('missing colour for '+mark.owner)
            load=self._loads[mark.owner]
            q=self._sheet.blank()
            self._sheet.apply(q,mark)
            y,x=q.nonzero()
            if not y.size:
                return np.s_[0:1, 0:1], paint[:1, :1]
            box=np.s_[y.min():y.max()+1,x.min():x.max()+1]
            amount=q[box].astype('float64')*(load.depth/65536.)
            if load.mode!='glaze':
                amount=-np.expm1(-amount)
            patch = apply(paint[box], load.pigment, amount, load.mode)
            if commit:
                paint[box] = patch
            return box, patch


        def draw(self, marks):
            paint = self._base.copy()
            for mark in marks:
                self._contact(paint, mark)
            return encode_rgb(paint).tobytes()

        def close(self):
            self._sheet.close()

    glaze.ColourRenderer = ColourRenderer
    return sheet, glaze


def bounded_renderer(glaze):
    """Reuse one contact array. Each brush sets area before it deposits."""
    class Paper(np.ndarray):
        def nonzero(self):
            y, x = self.area
            r, c = np.asarray(self)[self.area].nonzero()
            return r + y.start, c + x.start

    class Bounded(glaze.ColourRenderer):
        def __init__(self, loads):
            super().__init__(loads)
            pad = self._sheet.blank().view(Paper)
            pad.area = np.s_[0:0, 0:0]

            def surface():
                pad[pad.area] = 0
                return pad

            self._sheet.blank = surface

    return Bounded


def _contacts(rows, width, height, *, travel=False):
    from ..platform_backend import require_atelier
    require_atelier()
    canvas = Canvas(width, height)
    marks, loads = [], {}
    for row in rows:
        data = dict(row)
        try:
            brush = name(data.pop('brush'))
            seed = name(data.pop('seed', data['id']))
            params = data.pop('params', {})
            value = dict(data.pop('load'))
            pigment = Pigment(**value.pop('pigment'))
            load = Load(pigment, **value)
            m = Mark(**data, canvas=canvas)
        except (KeyError, TypeError) as exc:
            raise ValueError('invalid historical brush or paint') from exc
        if type(params) is not dict or m.pen not in _TOOLS or m.pen == 'lift':
            raise ValueError('invalid colour contact')
        # Load identity is per stroke, independent of author/group name.
        loads[m.id] = load
        params = params.copy()
        until = cutoff(params) if travel else None
        marks.append(Touch(m.id, m.id, m.xy, m.w, m.p, m.pen, seed, brush, params, until))
    return loads, marks


def _prepare(rows, width, height, setup, *, travel=False):
    loads, marks = _contacts(rows, width, height, travel=travel)
    sheet, glaze = _paper(width, height)
    return setup(sheet, glaze)(loads), marks


def run(rows, width, height, setup, *, travel=False):
    renderer, marks = _prepare(rows, width, height, setup, travel=travel)
    try:
        rgb = renderer.draw(marks)
        info = dict(backend='mixed', contact='gpu', device=renderer.device,
                    pixels=[2*width, 2*height])
        return rgb, info
    finally:
        renderer.close()
