"""Oriented triangular bands. Only declared pairs of boundary edges join material."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from itertools import combinations
from math import dist, hypot, inf, isfinite
from sys import float_info

from ..model import name

XYZ = tuple[float, float, float]
Vertex = tuple[str, int]
Side = tuple[str, int, int]


def _number(x):
    if type(x) not in (float, int) or not -float_info.max <= x <= float_info.max:
        raise ValueError("expected a finite number")
    return float(x)


def _xyz(p):
    if type(p) is not tuple or len(p) != 3:
        raise ValueError("expected three coordinates")
    return tuple(map(_number, p))


def _triangles(band):
    c = band.columns
    for j in range(band.rows - 1):
        for i in range(j * c, j * c + c - 1):
            yield i, i + 1, i + c + 1
            yield i, i + c + 1, i + c


def _area2(a, b, c):
    x, y, z = (v - u for u, v in zip(a, b))
    p, q, r = (v - u for u, v in zip(a, c))
    return hypot(y * r - z * q, z * p - x * r, x * q - y * p)


@dataclass(frozen=True, slots=True)
class Band:
    key: str
    columns: int
    rows: int
    rest: tuple[XYZ, ...]
    pose: tuple[XYZ, ...]

    def __post_init__(self):
        name(self.key)
        if any(type(n) is not int or n < 2 for n in (self.columns, self.rows)):
            raise ValueError("a band needs at least two rows and columns")
        for attr in ("rest", "pose"):
            grid = getattr(self, attr)
            if type(grid) is not tuple or len(grid) != self.rows * self.columns:
                raise ValueError("wrong grid size")
            points = tuple(map(_xyz, grid))
            for a, b, c in _triangles(self):
                area = _area2(points[a], points[b], points[c])
                if not isfinite(area) or area == 0:
                    raise ValueError(f"degenerate triangle in {self.key} {attr}")
            object.__setattr__(self, attr, points)

    def _points(self, metric):
        if metric == "current":
            return self.pose
        if metric == "rest":
            return self.rest
        raise ValueError("expected rest or current metric")

    def _rim(self):
        c, n = self.columns, len(self.pose)
        loop = (
            *range(c - 1),
            *range(c - 1, n - 1, c),
            *range(n - 1, n - c, -1),
            *range(n - c, 0, -c),
        )
        for i, j in zip(loop, loop[1:] + loop[:1]):
            yield self.key, i, j


@dataclass(frozen=True, slots=True)
class Seam:
    a: Side
    b: Side

    def __post_init__(self):
        for side in (self.a, self.b):
            if (
                type(side) is not tuple
                or len(side) != 3
                or side[1] == side[2]
                or any(type(i) is not int or i < 0 for i in side[1:])
            ):
                raise ValueError("expected a band and two distinct vertex indices")
            name(side[0])


def _components(graph):
    remaining = set(graph)
    while remaining:
        stack = [remaining.pop()]
        group = set(stack)
        while stack:
            for v in graph[stack.pop()]:
                if v in remaining:
                    remaining.remove(v)
                    group.add(v)
                    stack.append(v)
        yield group


def _links(seams):
    links = defaultdict(set)
    for s in seams:
        for i in (1, 2):
            a, b = (s.a[0], s.a[i]), (s.b[0], s.b[i])
            links[a].add(b)
            links[b].add(a)
    return links


def _check_fans(bands, alias):
    # Each oriented triangle contributes one directed link at each joined corner.
    # The link must be one path (rim) or one cycle (interior).
    fans = defaultdict(dict)
    for b in bands:
        vertices = [alias.get((b.key, i), (b.key, i)) for i in range(len(b.pose))]
        for i, j, k in _triangles(b):
            a, p, q = vertices[i], vertices[j], vertices[k]
            for vertex, u, v in ((a, p, q), (p, q, a), (q, a, p)):
                if vertex in alias:
                    fan = fans[vertex]
                    if vertex == u or u == v or u in fan:
                        raise ValueError("collapsed or non-manifold edge")
                    fan[u] = v
    for fan in fans.values():
        ends = set(fan.values())
        starts = fan.keys() - ends
        if len(ends) != len(fan) or len(starts) > 1:
            raise ValueError("branched or disjoint vertex fan")
        v = next(iter(starts or fan))
        while v in fan:
            v = fan.pop(v)
        if fan:
            raise ValueError("disjoint vertex fans")


def _topology(bands, seams):
    if not seams:
        return len(bands), len(bands)
    sheets = {key: set() for key in bands}
    rim = {edge for b in bands.values() for edge in b._rim()}
    for seam in seams:
        forward = []
        for side in (seam.a, seam.b):
            key, i, j = side
            forward.append(side in rim)
            edge = side if side in rim else (key, j, i)
            if edge not in rim:
                raise ValueError("expected an unused boundary edge")
            rim.remove(edge)
        if forward[0] == forward[1]:
            raise ValueError("seam must oppose the two boundary windings")
        a, b = seam.a[0], seam.b[0]
        sheets[a].add(b)
        sheets[b].add(a)

    links = _links(seams)
    alias = {}
    for group in _components(links):
        for a, b in combinations(group, 2):
            if a[0] == b[0] and b not in links[a]:
                raise ValueError("implicit identification inside one band")
            if dist(bands[a[0]].pose[a[1]], bands[b[0]].pose[b[1]]) > 1e-6:
                raise ValueError("seam positions disagree")
        alias.update(dict.fromkeys(group, min(group)))

    boundary = defaultdict(set)
    for key, i, j in rim:
        a = alias.get((key, i), (key, i))
        b = alias.get((key, j), (key, j))
        if a == b or a in boundary[b]:
            raise ValueError("undeclared boundary edge identification")
        boundary[a].add(b)
        boundary[b].add(a)
    if any(len(adj) != 2 for adj in boundary.values()):
        raise ValueError("boundary must form disjoint loops")
    _check_fans(bands.values(), alias)
    return sum(1 for _ in _components(sheets)), sum(1 for _ in _components(boundary))


@dataclass(frozen=True, slots=True)
class Skin:
    bands: tuple[Band, ...]
    seams: tuple[Seam, ...] = ()
    components: int = field(init=False)
    boundaries: int = field(init=False)

    def __post_init__(self):
        if (
            type(self.bands) is not tuple
            or not self.bands
            or any(type(b) is not Band for b in self.bands)
            or type(self.seams) is not tuple
            or any(type(s) is not Seam for s in self.seams)
        ):
            raise ValueError("expected bands and seams")
        bands = {b.key: b for b in self.bands}
        if len(bands) != len(self.bands):
            raise ValueError("duplicate band key")
        components, boundaries = _topology(bands, self.seams)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "boundaries", boundaries)

    def point(self, key: str, s: float, u: float, *, metric="current") -> XYZ:
        """Barycentric position in the cell split from upper left to lower right."""
        band = next((b for b in self.bands if b.key == key), None)
        if band is None or not (0 <= _number(s) <= 1 and 0 <= _number(u) <= 1):
            raise ValueError("expected a known band and coordinates in [0, 1]")
        grid = band._points(metric)
        x, y = s * (band.columns - 1), u * (band.rows - 1)
        i, j = min(int(x), band.columns - 2), min(int(y), band.rows - 2)
        dx, dy = x - i, y - j
        a = j * band.columns + i
        mid = a + 1 if dx >= dy else a + band.columns
        return tuple(
            (1 - max(dx, dy)) * p + abs(dx - dy) * q + min(dx, dy) * r
            for p, q, r in zip(grid[a], grid[mid], grid[a + band.columns + 1])
        )

    def distances(self, source: Vertex, *, metric="rest") -> dict[Vertex, float]:
        """Graph geodesics on the six incident grid directions, plus zero-cost seam pairs."""
        bands = {b.key: b for b in self.bands}
        if (
            type(source) is not tuple
            or len(source) != 2
            or type(source[0]) is not str
            or source[0] not in bands
            or type(source[1]) is not int
            or not 0 <= source[1] < len(bands[source[0]].pose)
        ):
            raise ValueError("unknown source vertex")
        links = _links(self.seams)
        best = {source: 0.0}
        heap = [(0.0, source)]
        while heap:
            d, v = heappop(heap)
            if d != best[v]:
                continue
            key, i = v
            b = bands[key]
            grid = b._points(metric)
            row, col = divmod(i, b.columns)
            edges = [(w, 0.0) for w in links.get(v, ())]
            for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
                if 0 <= col + x < b.columns and 0 <= row + y < b.rows:
                    j = i + x + b.columns * y
                    edges.append(((key, j), dist(grid[i], grid[j])))
            for w, length in edges:
                if d + length < best.get(w, inf):
                    best[w] = d + length
                    heappush(heap, (best[w], w))
        return best

    def lift(
        self, source: Vertex, radius: float, delta_xyz: XYZ, *, metric="rest"
    ) -> Skin:
        """Displace current positions with a cubic falloff, flat at the center and rim."""
        if _number(radius) <= 0:
            raise ValueError("expected positive radius")
        delta = _xyz(delta_xyz)
        distances = self.distances(source, metric=metric)
        bands = []
        for b in self.bands:
            pose = list(b.pose)
            for i, p in enumerate(b.pose):
                d = distances.get((b.key, i), inf)
                if d < radius:
                    t = d / radius
                    weight = (1 - t) ** 2 * (1 + 2 * t)
                    pose[i] = tuple(x + weight * y for x, y in zip(p, delta))
            updated = tuple(pose)
            bands.append(replace(b, pose=updated) if updated != b.pose else b)
        return Skin(tuple(bands), self.seams)

    def to_data(self) -> dict:
        return {
            "bands": [
                {
                    "key": b.key,
                    "columns": b.columns,
                    "rows": b.rows,
                    "rest": list(map(list, b.rest)),
                    "pose": list(map(list, b.pose)),
                }
                for b in self.bands
            ],
            "seams": [{"a": list(s.a), "b": list(s.b)} for s in self.seams],
        }

    @classmethod
    def from_data(cls, data) -> Skin:
        def fields(value, keys):
            if type(value) is not dict or value.keys() != keys:
                raise ValueError("invalid skin record")

        def array(value):
            if type(value) is not list:
                raise ValueError("expected a JSON array")
            return tuple(value)

        fields(data, {"bands", "seams"})
        bands, seams = [], []
        for b in array(data["bands"]):
            fields(b, {"key", "columns", "rows", "rest", "pose"})
            bands.append(
                Band(
                    b["key"],
                    b["columns"],
                    b["rows"],
                    tuple(map(array, array(b["rest"]))),
                    tuple(map(array, array(b["pose"]))),
                )
            )
        for s in array(data["seams"]):
            fields(s, {"a", "b"})
            seams.append(Seam(array(s["a"]), array(s["b"])))
        return cls(tuple(bands), tuple(seams))
