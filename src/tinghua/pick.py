"""Viewport mapping and geometric picking on a snapshot of design-space marks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from typing import Literal

from .model import DEFAULT, Canvas, Mark, ordered

_EPS = 1e-10  # Only for design-space distances, never viewport clipping.


def _finite(*values: float) -> None:
    if any(type(v) not in (int, float) or not isfinite(v) for v in values):
        raise ValueError("expected finite coordinates or dimensions")


def _check_paper(x: float, y: float, canvas: Canvas) -> None:
    _finite(x, y)
    if not (0 <= x <= canvas.width and 0 <= y <= canvas.height):
        raise ValueError("point outside the paper")


@dataclass(frozen=True, slots=True)
class Viewport:
    """Screen-space content box. Fit, zoom about its center, then pan in screen units."""

    left: float
    top: float
    width: float
    height: float
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    canvas: Canvas = DEFAULT

    def __post_init__(self) -> None:
        _finite(self.left, self.top, self.width, self.height, self.zoom, self.pan_x, self.pan_y)
        if min(self.width, self.height, self.zoom) <= 0:
            raise ValueError("width, height and zoom must be positive")
        ox, oy, scale = self._transform()
        _finite(ox, oy, scale, ox + self.canvas.width * scale, oy + self.canvas.height * scale)
        if ox + self.canvas.width * scale <= ox or oy + self.canvas.height * scale <= oy:
            raise ValueError("paper has no representable extent")

    def _transform(self) -> tuple[float, float, float]:
        scale = min(self.width / self.canvas.width, self.height / self.canvas.height) * self.zoom
        ox = self.left + (self.width - self.canvas.width * scale) / 2 + self.pan_x
        oy = self.top + (self.height - self.canvas.height * scale) / 2 + self.pan_y
        return ox, oy, scale

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        """Project a paper point, including points currently clipped by the viewport."""
        _check_paper(x, y, self.canvas)
        ox, oy, scale = self._transform()
        return ox + x * scale, oy + y * scale

    def to_paper(self, x: float, y: float) -> tuple[float, float] | None:
        """Reject outside the viewport or the transformed paper, both half-open."""
        _finite(x, y)
        if not (self.left <= x < self.left + self.width and self.top <= y < self.top + self.height):
            return None
        ox, oy, scale = self._transform()
        if not (ox <= x < ox + self.canvas.width * scale and oy <= y < oy + self.canvas.height * scale):
            return None
        return (x - ox) / scale, (y - oy) / scale


@dataclass(frozen=True, slots=True)
class Candidate:
    owner: str
    score: float
    distance: float
    mark_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GeometryPick:
    """Only a unique geometric hit can suggest an owner. Visibility is unmeasured."""

    status: Literal["empty", "near", "ambiguous", "lift", "unique"]
    geometry_owner: str | None
    candidates: tuple[Candidate, ...]
    lift_ids: tuple[str, ...]


def _span_gap(along: float, across: float, length: float, w0: float, w1: float) -> float:
    """Minimum distance minus half-width along one straight, linearly tapered span."""
    delta = w1 - w0
    if delta >= length:  # The widest end disk contains the entire span.
        return hypot(along - length, across) - w1
    if delta <= -length:
        return hypot(along, across) - w0
    # Stationary point of hypot(along - t, across) - w(t), clamped to the span.
    t = along
    if delta:
        t += across * delta / sqrt((length - delta) * (length + delta))
    if t <= 0:
        return hypot(along, across) - w0
    if t >= length:
        return hypot(along - length, across) - w1
    return hypot(along - t, across) - (w0 + delta * t / length)


def _gap(mark: Mark, x: float, y: float) -> float:
    xy, widths = mark.xy, mark.w
    lengths = [hypot(xy[i] - xy[i-2], xy[i+1] - xy[i-1]) for i in range(2, len(xy), 2)]
    steps = len(widths) - 1
    total = sum(lengths)
    best = float("inf")
    start = 0.0
    knot = 1
    w0 = widths[0]
    for i, length in enumerate(lengths):
        j = 2 * i
        dx, dy = xy[j+2] - xy[j], xy[j+3] - xy[j+1]
        px, py = x - xy[j], y - xy[j+1]
        along = (px * dx + py * dy) / length
        across = abs(px * dy - py * dx) / length
        end = start + length
        # A width knot may lie inside an edge, or an edge may end between knots.
        pos = start
        while knot < steps and (boundary := total * knot / steps) <= end:
            if boundary > pos:
                best = min(best, _span_gap(along - (pos - start), across,
                                           boundary - pos, w0, widths[knot]))
            pos, w0 = boundary, widths[knot]
            knot += 1
        if end > pos:
            w1 = w0
            if steps:
                f = end / total * steps - (knot - 1)
                w1 = widths[knot-1] + f * (widths[knot] - widths[knot-1])
            best = min(best, _span_gap(along - (pos - start), across, end - pos, w0, w1))
            w0 = w1
        if best <= _EPS:  # Design-unit roundoff at a tangent.
            return 0.0
        start = end
    return best


def rank(marks: Sequence[Mark], x: float, y: float, *, radius: float = 3.0, canvas: Canvas = DEFAULT) -> GeometryPick:
    """Rank nearby owners by distance to the swept ink envelope, in design units."""
    _check_paper(x, y, canvas)
    _finite(radius)
    if radius < 0:
        raise ValueError("radius must be nonnegative")

    groups: dict[str, list[tuple[float, str]]] = {}
    lifts = []
    for mark in ordered(marks):
        reach = radius + max(mark.w) + _EPS
        xs, ys = mark.xy[::2], mark.xy[1::2]
        if (max(xs) < x - reach or min(xs) > x + reach or
                max(ys) < y - reach or min(ys) > y + reach):
            continue
        gap = _gap(mark, x, y)
        if gap > radius + _EPS:
            continue
        if mark.pen == "lift":
            if gap == 0:
                lifts.append(mark.id)
            continue
        groups.setdefault(mark.owner, []).append((gap, mark.id))

    nearby = []
    for owner, hits in groups.items():
        hits.sort()
        distance = hits[0][0]
        nearby.append(Candidate(owner, 1 / (1 + distance), distance, tuple(mid for _, mid in hits)))
    nearby.sort(key=lambda c: (c.distance, c.owner))

    owner = None
    if lifts:
        status = "lift"
    elif not nearby:
        status = "empty"
    elif nearby[0].distance > 0:
        status = "near"
    elif len(nearby) > 1 and nearby[1].distance <= 0.5 + _EPS:
        status = "ambiguous"
    else:
        status = "unique"
        owner = nearby[0].owner
    return GeometryPick(status, owner, tuple(nearby), tuple(sorted(lifts)))
