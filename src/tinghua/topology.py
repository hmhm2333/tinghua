"""Ordered paper faces. The artist supplies identity, connections and depth.

Rings are closed polylines in paper units. Holes use even/odd parity. A seam
is a straight shared edge. It participates in clipping but takes no ink.
Geometry is independent of brushes, camera models and subject vocabulary.
"""

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from math import ceil, isfinite

import numpy as np


class GeometryError(ValueError):
    """An input or generated face cannot be used as drawn."""


class NeedsDrawing(ValueError):
    """No supported correspondence. Supply a drawing or choose an exposure."""


@dataclass(frozen=True, eq=False)
class Line:
    points: object
    style: str = ""
    width: float = 1.0
    seam: bool = False

    def __post_init__(self):
        q = np.array(self.points, dtype=float, copy=True)
        if (
            q.ndim != 2
            or q.shape[1] != 2
            or len(q) < 2
            or not np.isfinite(q).all()
            or not np.any(q[1:] != q[0])
        ):
            raise GeometryError("expected a non-degenerate finite polyline")
        if (
            type(self.width) is bool
            or not isfinite(self.width)
            or self.width <= 0
            or not isinstance(self.style, str)
        ):
            raise GeometryError("invalid line style or width")
        if type(self.seam) is not bool:
            raise GeometryError("seam must be a boolean")
        if self.seam:
            d = q[-1] - q[0]
            if not np.any(d) or not np.allclose(q, np.linspace(q[0], q[-1], len(q))):
                raise GeometryError("use a straight seam with distinct endpoints")
        q.flags.writeable = False
        object.__setattr__(self, "points", q)

    def pen_paths(self):
        """Flat xy sequences for Canvas.mark, with shared chunk endpoints.

        Sub-half-unit movements cannot be separate Mark points. A run smaller
        than this throughout yields no path. Style, taper and pressure are the
        painter's decision, independent of chunk boundaries.
        """
        keep = [self.points[0]]
        for pt in self.points[1:]:
            if np.linalg.norm(pt - keep[-1]) >= 0.5:
                keep.append(pt)
                if len(keep) == 32:
                    yield np.ravel(keep).tolist()
                    keep = [pt]
        if len(keep) > 1:
            yield np.ravel(keep).tolist()


@dataclass(frozen=True, eq=False)
class Face:
    name: str
    contours: tuple
    details: tuple = ()
    rings: tuple = field(init=False, repr=False)

    def __post_init__(self):
        contours = tuple(tuple(c) for c in self.contours)
        details = tuple(self.details)
        if not isinstance(self.name, str) or not self.name or not contours:
            raise GeometryError("a face needs an identity and contours")
        if any(l.seam for l in details):
            raise GeometryError("a seam belongs on a contour")
        rings = []
        for edges in contours:
            if not edges or all(e.seam for e in edges):
                raise GeometryError(f"{self.name}: missing outline")
            for a, b in zip(edges, edges[1:] + edges[:1]):
                if not np.allclose(a.points[-1], b.points[0], atol=1e-6, rtol=0):
                    raise GeometryError(f"{self.name}: open contour")
            q = np.vstack([e.points for e in edges])
            if np.linalg.matrix_rank(q - q[0]) < 2:
                raise GeometryError(f"{self.name}: collapsed contour")
            q[-1] = q[0]
            q.flags.writeable = False
            rings.append(q)
        object.__setattr__(self, "contours", contours)
        object.__setattr__(self, "details", details)
        object.__setattr__(self, "rings", tuple(rings))

    def contains(self, point):
        """Interior only. The boundary remains available for drawing."""
        return self.distance(point) < 0

    def distance(self, point):
        """Signed point-to-edge distance. Negative inside, positive in holes."""
        p = np.asarray(point, dtype=float)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise GeometryError("expected a finite point")
        a, b = _segments(self.rings)
        d = b - a
        u = np.clip(((p - a) * d).sum(1) / (d * d).sum(1), 0, 1)
        gap = np.linalg.norm(p - a - u[:, None] * d, axis=1).min()
        if gap < 1e-9:
            return 0.0
        return float(-gap if np.count_nonzero(_cuts(a, b, p[1]) > p[0]) % 2 else gap)

    def spans(self, step):
        """Yield left, right, y and row spacing for artist-defined fill strokes."""
        if not isfinite(step) or step <= 0:
            raise GeometryError("expected positive spacing")
        a, b = _segments(self.rings)
        lo, hi = a[:, 1].min(), a[:, 1].max()
        n = ceil((hi - lo) / step)
        dy = (hi - lo) / n
        for i in range(n):
            y = lo + (i + 0.5) * dy
            xx = np.sort(_cuts(a, b, y))
            for x, z in zip(xx[::2], xx[1::2], strict=True):
                if z > x:
                    yield float(x), float(z), float(y), float(dy)


def _segments(rings):
    a = np.vstack([r[:-1] for r in rings])
    b = np.vstack([r[1:] for r in rings])
    good = (a != b).any(1)
    return a[good], b[good]


def _cuts(a, b, y):
    hit = (a[:, 1] > y) != (b[:, 1] > y)
    x = a[hit]
    d = b[hit] - x
    return x[:, 0] + (y - x[:, 1]) * d[:, 0] / d[:, 1]


def drawing(faces):
    """Validate a back-to-front drawing, including hidden shared edges."""
    faces = tuple(faces)
    connections(faces)
    return faces


def _connections(faces):
    joints = defaultdict(list)
    for f in faces:
        for ring in f.contours:
            for edge in ring:
                if edge.seam:
                    a, b = map(tuple, edge.points[[0, -1]].astype(np.float32))
                    if a == b:
                        raise GeometryError("seam below paper precision")
                    joints[tuple(sorted((a, b)))].append((f.name, a))
    for pair in joints.values():
        if len(pair) != 2 or pair[0][0] == pair[1][0] or pair[0][1] == pair[1][1]:
            raise GeometryError(f"unpaired or reversed seam: {[k for k, _ in pair]}")
    return [tuple(sorted([p[0][0], p[1][0]])) for p in joints.values()]


def connections(faces):
    """Pairs of distinct faces joined by a seam, once per seam."""
    faces = tuple(faces)
    if len({f.name for f in faces}) != len(faces):
        raise GeometryError("duplicate face identity")
    return _connections(faces)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def clip(line, covers, *, inside=False):
    """Cut a path at actual intersections, including holes and sparse two-point lines.

    Return ordered runs. The default keeps points outside all covers. With
    inside=True keep the union of the interiors (e.g. clip a hatch to its face).
    """
    covers = tuple(covers)
    if not covers:
        if not inside:
            yield line
        return
    a, b = _segments([r for f in covers for r in f.rings])
    run = []
    for p, q in zip(line.points, line.points[1:]):
        if np.array_equal(p, q):
            continue
        d = q - p
        e = b - a
        div = _cross(d, e)
        ok = div != 0
        t = _cross(a[ok] - p, e[ok]) / div[ok]
        u = _cross(a[ok] - p, d) / div[ok]
        knots = np.unique(np.r_[0.0, t[(t > 0) & (t < 1) & (u >= 0) & (u <= 1)], 1.0])
        for s, z in itertools.pairwise(knots):
            if z - s < 1e-12:
                continue
            mid = p + ((s + z) / 2) * d
            if any(f.contains(mid) for f in covers) == inside:
                if not run:
                    run.append(p + s * d)
                run.append(p + z * d)
            elif run:
                yield Line(run, line.style, line.width)
                run = []
    if run:
        yield Line(run, line.style, line.width)


def visible(faces):
    """Yield (owner, visible centreline) in paint order, leaving brush choice open."""
    faces = drawing(faces)
    for i, f in enumerate(faces):
        front = faces[i + 1 :]
        for ring in f.contours:
            for e in ring:
                if not e.seam:
                    for piece in clip(e, front):
                        yield f.name, piece
        for mark in f.details:
            for part in clip(mark, [f], inside=True):
                for piece in clip(part, front):
                    yield f.name, piece
