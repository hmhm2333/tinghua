"""Material coordinates on moving strokes, independent of deposition and brush load."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from tinghua.topology import NeedsDrawing


def _group_indices(ids, owners, groups):
    # An explicit partition replaces the owner partition. Never bridge missing labels.
    if groups is not None and set(groups) != set(ids):
        raise ValueError("give one material group for each active stroke")
    by_group = {}
    for j, (name, owner) in enumerate(zip(ids, owners, strict=True)):
        key = owner if groups is None else groups[name]
        by_group.setdefault(key, []).append(j)
    return tuple(np.array(indices) for indices in by_group.values())


def _gather(offsets, indices):
    sizes = np.diff(offsets)[indices]
    cuts = np.r_[0, sizes.cumsum()]
    points = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in indices])
    return points, cuts


def _links(pairs, ids, offsets):
    # Existing numerical callers can still supply flat point indices.
    start = {name: (offsets[i], offsets[i + 1]) for i, name in enumerate(ids)}

    def knot(ref):
        if isinstance(ref, (int, np.integer)):
            return ref
        name, j = ref
        if name not in start:
            raise NeedsDrawing("missing stroke at junction " + name)
        a, b = start[name]
        if not isinstance(j, (int, np.integer)) or not 0 <= j < b - a:
            raise ValueError("junction outside stroke " + name)
        return a + j

    return [(knot(a), knot(b)) for a, b in pairs]


def _sections(ids, offsets, nkeys, sections):
    """Half span at each material knot. Never infer a physical span from the brush."""
    spans = np.ones((nkeys, offsets[-1]), float)
    index = {name: i for i, name in enumerate(ids)}
    for name, value in (sections or {}).items():
        if name not in index:
            raise ValueError("unknown section " + name)
        j = index[name]
        part = spans[:, offsets[j]:offsets[j + 1]]
        a = np.asarray(value, float)
        if a.shape not in ((), (part.shape[1],), part.shape):
            raise ValueError("expected scalar, knot profile or one profile per key")
        if not np.isfinite(a).all() or (a <= 0).any():
            raise ValueError("positive finite half spans required")
        part[:] = a
    return spans


@dataclass(frozen=True)
class StrokeSurface:
    """A sampled strip. u follows the anchor path, v is signed transverse span."""
    name: str
    center: np.ndarray
    span: np.ndarray
    anchor: int

    def _basis(self):
        d = np.diff(self.center, axis=1)
        length = np.linalg.norm(d, axis=2)
        if np.any(length <= 1.e-10):
            raise NeedsDrawing("collapsed surface edge " + self.name)
        tangent = d / length[..., None]
        mid = tangent[:, 1:] + tangent[:, :-1]
        norm = np.linalg.norm(mid, axis=2, keepdims=True)
        if np.any(norm <= 1.e-10):
            raise NeedsDrawing("ambiguous reversal " + self.name)
        tangent = np.concatenate([tangent[:, :1], mid / norm, tangent[:, -1:]], axis=1)
        normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=2)
        u = np.r_[0., length[self.anchor].cumsum()]
        return u / u[-1], normal * self.span[..., None]

    def edges(self):
        """Both sampled edges for all exposures, before brush effects."""
        _, r = self._basis()
        return self.center - r, self.center + r

    def trace(self, uv):
        """Transport a path inside the strip without remeasuring arc length in each frame."""
        coords = np.asarray(uv, float)
        if (coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 2
                or not np.isfinite(coords).all() or np.any(abs(coords[:, 1]) > 1)
                or np.any((coords[:, 0] < 0) | (coords[:, 0] > 1))):
            raise ValueError("expected (u,v) in [0,1] x [-1,1]")
        knots, r = self._basis()
        u, v = coords.T
        j = np.searchsorted(knots, u, side="right").clip(1, len(knots)-1)
        t = ((u - knots[j-1]) / (knots[j] - knots[j-1]))[:, None]
        left = self.center[:, j-1] + v[:, None] * r[:, j-1]
        right = self.center[:, j] + v[:, None] * r[:, j]
        return left + t * (right - left)


class SurfaceTake:
    """Shared source geometry for the two observation modes."""

    def surface(self, name):
        j = self.ids.index(name)
        sl = slice(self.offsets[j], self.offsets[j+1])
        center, span = self.points[:, sl], self.spans[:, sl]
        center.setflags(write=False)
        span.setflags(write=False)
        return StrokeSurface(name, center, span, self.anchor - int(self.query[0]))

    def bind(self, template, *, paths=None):
        """Bind a new drawing at the anchor. Extra or split marks use explicit material paths."""
        return BoundTake(self, template, paths or {})


class BoundTake:
    def __init__(self, take, template, paths):
        from .source import _rows, painting

        self.query = take.query
        self.template = deepcopy(painting(template))
        canvas, _, rows = _rows(self.template)
        if (canvas.width, canvas.height) != (take.canvas.width, take.canvas.height):
            raise NeedsDrawing("different paper coordinates")
        lookup = {row["id"]: row for row in rows}
        if len(lookup) != len(rows) or set(paths) - lookup.keys():
            raise NeedsDrawing("missing or repeated styled stroke")
        self.ids = []
        parts = []
        direct = {name: j for j, name in enumerate(take.ids)}
        represented = set()
        anchor = take.anchor - int(take.query[0])
        for row in rows:
            name = row["id"]
            if name in paths:
                parent, uv = paths[name]
                track = take.surface(parent).trace(uv)
            elif name in direct:
                j = direct[name]
                parent = name
                track = take.points[:, take.offsets[j]:take.offsets[j+1]]
            else:
                continue  # Unbound template marks stay on the paper.
            xy = np.asarray(row["xy"]).reshape(-1, 2)
            if xy.shape != track[anchor].shape or not np.allclose(xy, track[anchor], atol=1.e-7, rtol=0):
                raise NeedsDrawing("template disagrees with material path " + name)
            self.ids.append(name)
            parts.append(track)
            represented.add(parent)
        if represented != set(take.ids):
            raise NeedsDrawing("missing active stroke in new drawing")
        self.points = np.concatenate(parts, axis=1)
        self.offsets = np.cumsum([0] + [p.shape[1] for p in parts])

    def draw(self, i):
        from .source import transfer
        if type(i) is not int or i not in self.query:
            raise IndexError(i)
        return transfer(self.template, self.ids, self.offsets, self.points[i - self.query[0]])
