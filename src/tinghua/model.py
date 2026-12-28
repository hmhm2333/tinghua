"""Immutable values shared at the drawing boundary. All dimensions are design units."""
from __future__ import annotations

import math
import re
from dataclasses import InitVar, dataclass, asdict, field
from collections.abc import Sequence

COMMON = frozenset(("ink", "side", "dry", "lift"))
PAPERS = {"plain": COMMON, "graphite": COMMON | {"hb", "coal", "rub"},
          "xuan": COMMON | {"wash", "split"}, "oil": COMMON | {"blade", "hog"}}
PENS = frozenset.union(*PAPERS.values()) | {"nib"}  # legacy read-only geometry
WIDTH, HEIGHT = 480, 360


@dataclass(frozen=True, slots=True)
class Canvas:
    """Logical paper and independent raster extent. Unequal ratios use centered fit."""
    width: int = WIDTH
    height: int = HEIGHT
    pixels: tuple[int, int] | None = None
    paper: str = "plain"
    ground: tuple[int, int, int] | None = None

    def __post_init__(self):
        if type(self.paper) is not str or self.paper not in PAPERS:
            raise ValueError("unknown paper")
        if self.ground is not None:
            if (self.paper != "oil" or type(self.ground) not in (tuple, list) or len(self.ground) != 3
                    or any(type(n) is not int or not 0 <= n <= 255 for n in self.ground)):
                raise ValueError("ground requires oil paper and three RGB bytes")
            object.__setattr__(self, "ground", tuple(self.ground))
        if any(type(n) is not int or not 1 <= n <= 1_000_000 for n in (self.width, self.height)):
            raise ValueError('design dimensions must be integers in 1..1000000')
        size = (2*self.width, 2*self.height) if self.pixels is None else self.pixels
        if (type(size) not in (tuple, list) or len(size) != 2
                or any(type(n) is not int or not 1 <= n <= 32768 for n in size)
                or size[0]*size[1] > 2**25):
            raise ValueError('expected two positive pixel dimensions, up to 32768 per edge and 33554432 pixels')
        object.__setattr__(self, 'pixels', tuple(size))

    @property
    def transform(self):
        w, h = self.pixels
        scale = min(w / self.width, h / self.height)
        return (w - scale*self.width)/2, (h - scale*self.height)/2, scale

    def info(self):
        ox, oy, scale = self.transform
        info = dict(design=[self.width, self.height], pixels=list(self.pixels),
                    offset=[ox, oy], scale=scale)
        if self.paper != "plain":
            info.update(paper=self.paper, pens=sorted(PAPERS[self.paper]), max_half_width=144)
        if self.ground is not None:
            info["ground"] = list(self.ground)
        return info

    def mark(self, *args, **kwargs):
        return Mark(*args, **kwargs, canvas=self)

    def check(self, xy):
        if max(xy[::2]) > self.width or max(xy[1::2]) > self.height:
            raise ValueError(f'expected complete {self.width} × {self.height} coordinates')


DEFAULT = Canvas()


def name(value: str) -> str:
    if type(value) is not str or not re.fullmatch(r"[\w.-]{1,64}", value) or value in (".", ".."):
        raise ValueError("identifier must be 1–64 letters, digits, dots, underscores or hyphens")
    return value


def _numbers(values, least, most, lo, hi, label):
    if type(values) not in (tuple, list):
        raise ValueError(f"{label} must be a sequence")
    if not least <= len(values) <= most:
        raise ValueError(f"{label} needs {least}–{most} entries")
    if any(type(x) not in (float, int) or not lo <= x <= hi for x in values):
        raise ValueError(f"{label} outside [{lo}, {hi}]")
    return tuple(float(x) for x in values)


def curve(values, lo, hi, label):
    if type(values) in (int, float):
        values = (values,)
    return _numbers(values, 1, 32, lo, hi, label)


@dataclass(frozen=True, slots=True)
class Mark:
    id: str
    owner: str
    xy: tuple[float, ...]
    w: tuple[float, ...] = (1.0,)
    p: tuple[float, ...] = (.45,)
    pen: str = "ink"

    canvas: InitVar[Canvas] = field(default=DEFAULT, kw_only=True)

    def __post_init__(self, canvas):
        if not isinstance(canvas, Canvas):
            raise ValueError('expected a Canvas')
        name(self.id)
        name(self.owner)
        if type(self.pen) is not str or self.pen not in PENS:
            raise ValueError("unknown pen")
        a = _numbers(self.xy, 4, 64, 0, max(canvas.width, canvas.height), "coordinates")
        if len(a) % 2:
            raise ValueError("expected complete coordinate pairs")
        canvas.check(a)
        if any(math.hypot(a[i]-a[i-2], a[i+1]-a[i-1]) < .5 for i in range(2, len(a), 2)):
            raise ValueError("successive points must be at least .5 apart")
        object.__setattr__(self, "xy", a)
        object.__setattr__(self, "w", curve(self.w, .1, 14 if canvas.paper == "plain" else 144, "half-width"))
        object.__setattr__(self, "p", curve(self.p, .015, 1, "pressure"))

    def data(self):
        return asdict(self)


def ordered(marks: Sequence[Mark]) -> tuple[Mark, ...]:
    items = tuple(marks)
    if not all(isinstance(m, Mark) for m in items):
        raise ValueError("expected marks")
    if len({m.id for m in items}) != len(items):
        raise ValueError("duplicate mark id")
    return items


@dataclass(frozen=True, slots=True)
class Frame:
    png: bytes
    material: str
    count: int


class Conflict(ValueError):
    """The operation cannot be committed against the observed scene."""


@dataclass(frozen=True, slots=True)
class Ticket:
    session: str
    intent: int
    revision: int
    control: int


@dataclass(frozen=True, slots=True)
class View:
    ticket: Ticket
    text: str
    paused: bool
    marks: tuple[Mark, ...]
    frame: Frame


def protected_owners(protected, owners):
    if isinstance(protected, (str, bytes)):
        raise ValueError('protected must be a sequence of names')
    keep = {name(x) for x in protected}
    if not keep <= owners:
        raise Conflict("unknown protected owner")
    return keep
