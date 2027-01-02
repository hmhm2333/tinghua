"""Opt-in transport for matched native Tinghua drawings. No renderer edits."""

from copy import deepcopy
from dataclasses import replace

import numpy as np

from tinghua.atelier.works import BY_NUMBER
from tinghua.model import Canvas
from tinghua.painting import Painting
from tinghua.store import encode
from tinghua.topology import NeedsDrawing
from tinghua.work import Work

from ._arrays import validate
from .feedback import IdentityError
from .surface import SurfaceTake, _gather, _group_indices, _sections, _links


def _blend(keys, values, query):
    j = np.clip(np.searchsorted(keys, query, side="right") - 1, 0, len(keys) - 2)
    u = (query - keys[j]) / (keys[j + 1] - keys[j])
    u = u.reshape((len(query),) + (1,) * (values.ndim - 1))
    result = values[j] + u * (values[j + 1] - values[j])
    result[u.ravel() == 1] = values[j[u.ravel() == 1] + 1]
    return result


def linear(keys, xy, width, offsets, query):
    """Direct interpolation for settled motion, without joint or timing inference."""
    k, p, w, _, q = validate(keys, xy, width, offsets, query)
    return _blend(k, p, q), _blend(k, w, q)


def painting(w):
    if not isinstance(w, Work):
        return w
    p = Painting(BY_NUMBER[w.recipe], w.canvas.width, w.canvas.height)
    if p.canvas != w.canvas or p.recipe != w.recipe:
        raise NeedsDrawing("legacy material or changed sheet")
    p.actions = w.actions
    return p


def _rows(p):
    if isinstance(p, Painting):
        if any(a["kind"] != "contact" for a in p.actions):
            raise NeedsDrawing("only independent contacts may be transported")
        return p.canvas, p.material, p.actions
    if isinstance(p, tuple) and isinstance(p[0], Canvas) and p[0].paper == "plain":
        return p[0], "plain", [dict(**s.mark.data(), **s.load()) for s in p[1]]
    raise TypeError("use Painting, Work, or a plain (Canvas, strokes) tuple")


def _rest(row):
    return encode({k: v for k, v in row.items() if k not in ("xy", "w")})


class SourceTake(SurfaceTake):
    """Unchanged pose topology, explicit order and keyed widths.

    Supply a sequence of native drawings with the same ordered contact IDs.
    Each selected stroke keeps its own brush, material, pressure and seed.
    The half-width samples in a native action have their own arclength knots
    independent of the number and spacing of its XY control points.
    """

    def __init__(self, drawings, *, owners=None, solver=linear, junctions=(),
                 groups=None, sections=None, motion=None):
        keys = sorted(drawings)
        if len(keys) < 2 or keys[0] < 0 or not all(type(k) is int for k in keys):
            raise ValueError("two or more distinct, nonnegative exposure indices")
        self.anchor = keys[0]
        self.keys = np.asarray(keys)
        self.query = np.arange(keys[0], keys[-1] + 1)
        self.original = {k: deepcopy(painting(drawings[k])) for k in keys}
        page = self.original[keys[0]]
        self.canvas, self.material, base = _rows(page)
        ids = [r["id"] for r in base]
        if len(set(ids)) != len(ids):
            raise IdentityError(keys[0], "repeated contact identity")
        selected = None if owners is None else set(owners)
        if selected is not None and selected - set(r["owner"] for r in base):
            raise ValueError("unknown stroke owner")
        self.indices = [i for i, r in enumerate(base) if selected is None or r["owner"] in selected]
        if not self.indices:
            raise ValueError("no active strokes")
        moving = set(self.indices)
        self.offsets = np.cumsum([0] + [len(base[i]["xy"]) // 2 for i in self.indices])
        self.sizes = np.cumsum([0] + [len(base[i]["w"]) for i in self.indices])
        before = [_rest(r) if i in moving else encode(r) for i, r in enumerate(base)]
        xy = []
        widths = []
        samples = []
        for k in keys:
            canvas, material, rows = _rows(self.original[k])
            if canvas != self.canvas or material != self.material or [r["id"] for r in rows] != ids:
                raise IdentityError(k, f"changed sheet, order or identity at {k}")
            points = []
            values = []
            samples_at_key = []
            for i, r in enumerate(rows):
                if before[i] != (_rest(r) if i in moving else encode(r)):
                    raise IdentityError(
                        k, f"changed material, pressure, identity or unselected mark at {k}: {ids[i]}"
                    )
                if i not in moving:
                    continue
                if any(len(r[field]) != len(base[i][field]) for field in ("xy", "w")):
                    raise IdentityError(k, f"point or width correspondence required at {k}: {ids[i]}")
                curve = np.array(r["xy"]).reshape(-1, 2)
                s = np.r_[0.0, np.linalg.norm(np.diff(curve, axis=0), axis=1).cumsum()]
                points.append(curve)
                values.extend(r["w"])
                samples_at_key.extend(np.interp(s / s[-1], np.linspace(0, 1, len(r["w"])), r["w"]))
            xy.append(np.vstack(points))
            widths.append(values)
            samples.append(samples_at_key)
        # Original sampled brush profiles remain available for existing exporters.
        self.input = dict(
            keys=self.keys,
            xy=np.array(xy),
            width=np.array(samples),
            offsets=self.offsets,
            query=self.query,
        )
        for array in self.input.values():
            array.setflags(write=False)
        self.ids = [ids[i] for i in self.indices]
        self.owners = [base[i]["owner"] for i in self.indices]
        self.groups = _group_indices(self.ids, self.owners, groups)
        spans = _sections(self.ids, self.offsets, len(keys), sections)
        # Keep sampled brush widths available for diagnostics. Only the declared
        # cross-section belongs to the numerical domain.
        if motion is not None:
            if solver is not linear or len(junctions) or groups is not None:
                raise ValueError("use stroke motion separately from grouped solvers and junctions")
            points, sw = motion.solve(self, spans)
        else:
            points = np.empty((len(self.query), self.offsets[-1], 2))
            sw = np.empty(points.shape[:2])
            for group in self.groups:
                at, cuts = _gather(self.offsets, group)
                args = dict(keys=self.keys, xy=np.ascontiguousarray(self.input["xy"][:, at]),
                            width=np.ascontiguousarray(spans[:, at]),
                            offsets=cuts, query=self.query)
                for a in args.values():
                    a.setflags(write=False)
                pos, size = solver(**args)
                if pos.shape != (len(self.query), len(at), 2) or size.shape != pos.shape[:2]:
                    raise NeedsDrawing("invalid solver result")
                points[:, at] = pos
                sw[:, at] = size
        if not np.isfinite(points).all() or not np.isfinite(sw).all() or np.any(sw <= 0):
            raise NeedsDrawing("invalid solver result")
        if not np.array_equal(points[self.keys - keys[0]], self.input["xy"]):
            raise NeedsDrawing("solver moved an input drawing")
        if not np.array_equal(sw[self.keys - keys[0]], spans):
            raise NeedsDrawing("solver moved a material section at a key")
        self.spans = sw
        if len(junctions):
            from .junctions import project

            links = _links(junctions, self.ids, self.offsets)
            points, _ = project(points, self.offsets, self.keys - keys[0], links)
        self.points = points
        # Keep independent brush knots. A material section lives on a path knot.
        self.halfwidth = _blend(self.keys, np.asarray(widths), self.query)
        self.halfwidth[self.keys - keys[0]] = widths

    def decorate(self, parents, *, device="cpu"):
        """Fit existing decoration strokes on the keyed carrier surfaces."""
        from .texture import DecoratedTake

        return DecoratedTake(self, parents, device=device)

    def draw(self, i):
        return self._draw_points(i, self.points)

    def _draw_points(self, i, points):
        if type(i) is not int or not self.keys[0] <= i <= self.keys[-1]:
            raise IndexError(i)
        if i in self.original:
            return deepcopy(self.original[i])
        return transfer(
            self.original[int(self.keys[0])],
            self.ids,
            self.offsets,
            points[i - self.keys[0]],
            self.sizes,
            self.halfwidth[i - self.keys[0]],
        )


def transfer(template, ids, offsets, points, sizes=None, widths=None):
    """Move only the requested IDs on any matching material template."""
    page = deepcopy(painting(template))
    canvas, material, rows = _rows(page)
    lookup = {r["id"]: i for i, r in enumerate(rows)}
    if len(lookup) != len(rows) or len(set(ids)) != len(ids):
        raise NeedsDrawing("ambiguous contact identity")
    if (
        len(ids) + 1 != len(offsets)
        or offsets[0] != 0
        or offsets[-1] != len(points)
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError("inconsistent pen and point counts")
    if widths is not None and (
        sizes is None
        or len(sizes) != len(offsets)
        or sizes[0] != 0
        or sizes[-1] != len(widths)
        or np.any(np.diff(sizes) <= 0)
    ):
        raise ValueError("inconsistent width counts")
    if material == "plain":
        out = list(page[1])
    for j, name in enumerate(ids):
        if name not in lookup:
            raise NeedsDrawing("missing source " + name)
        i = lookup[name]
        a = rows[i]
        xy = points[offsets[j] : offsets[j + 1]].reshape(-1).tolist()
        if len(xy) != len(a["xy"]):
            raise NeedsDrawing("changed source sampling " + name)
        w = a["w"] if widths is None else widths[sizes[j] : sizes[j + 1]].tolist()
        try:
            mark = canvas.mark(name, a["owner"], xy, w, a["p"], a["pen"])
        except ValueError as exc:
            raise NeedsDrawing(f"{name}: {exc}") from exc
        if material == "plain":
            out[i] = replace(out[i], mark=mark)
        else:
            a.update(xy=mark.xy, w=mark.w)
    return (canvas, tuple(out)) if material == "plain" else page


def recover(xy, width, offsets, guides, tracks, index, *, solver):
    """Place a selected full pose first for a spatial solver. Restore time order."""
    if not isinstance(index, (int, np.integer)) or not 0 <= index < len(tracks):
        raise IndexError(index)
    order = np.r_[index, np.delete(np.arange(len(tracks)), index)]
    result = solver(xy=xy, width=width, offsets=offsets, guides=guides, tracks=tracks[order])
    return result[np.argsort(order)]


class GuideTake(SurfaceTake):
    """One complete painting and an exposure sequence of guide-only drawings.

    The order of active_ids is the material solver's order. The complete
    drawing's own contact order is used when redrawing. The sparse pages
    must contain exactly the guided strokes, in the selected material order.
    The spatial solver works within declared material groups. Template pressure,
    brush width and style do not become motion features.
    """

    def __init__(self, complete, exposure, active_ids, guides, *, solver=None, guide_solver=linear,
                 groups=None, sections=None):
        self.template = deepcopy(painting(complete))
        self.ids = list(active_ids)
        if len(set(self.ids)) != len(self.ids):
            raise NeedsDrawing("repeated material identity")
        if type(exposure) is not int or exposure not in guides:
            raise ValueError("the complete pose must coincide with an observed guide drawing")
        self.anchor = exposure
        canvas, material, rows = _rows(self.template)
        self.canvas = canvas
        lookup = {x["id"]: x for x in rows}
        if len(lookup) != len(rows) or not set(self.ids) <= set(lookup):
            raise NeedsDrawing("missing or repeated source marks")
        self.owners = [lookup[name]["owner"] for name in self.ids]
        self.groups = _group_indices(self.ids, self.owners, groups)
        subset = [r["id"] for r in _rows(painting(guides[exposure]))[2]]
        if not set(subset) <= set(self.ids):
            raise NeedsDrawing("guide outside moving strokes")
        partial = {name: groups[name] for name in subset} if groups is not None else None
        observed = {name: value for name, value in (sections or {}).items() if name in subset}
        self.guide = SourceTake(
            guides, solver=guide_solver, groups=partial, sections=observed
        )
        self.query = self.guide.query
        if canvas != self.guide.canvas or material != self.guide.material:
            raise NeedsDrawing("guide and finished sheet differ")
        positions = {name: i for i, name in enumerate(self.ids)}
        selected = np.asarray([positions[name] for name in self.guide.ids])
        if (np.diff(selected) <= 0).any():
            raise ValueError("give guides in material order")
        anchored = _rows(self.guide.original[exposure])[2]
        for name, row in zip(self.guide.ids, anchored):
            if encode(row) != encode(lookup[name]):
                raise NeedsDrawing("the observed stroke differs at " + name)
        if not np.all(self.guide.halfwidth == self.guide.halfwidth[0]):
            raise NeedsDrawing("animated guide inking requires a separate drawing template")
        xy = []
        width = []
        for name in self.ids:
            a = lookup[name]
            x = np.asarray(a["xy"], float).reshape(-1, 2)
            xy.append(x)
            dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
            width.extend(np.interp(dist / dist[-1], np.linspace(0.0, 1.0, len(a["w"])), a["w"]))
        self.offsets = np.r_[0, np.cumsum([len(x) for x in xy])]
        self.guides = selected
        self.input = dict(
            xy=np.concatenate(xy),
            width=np.asarray(width),
            offsets=self.offsets,
            guides=selected,
            tracks=self.guide.points,
        )
        for array in self.input.values():
            array.setflags(write=False)
        span = _sections(self.ids, self.offsets, 1, sections)[0]
        self.spans = np.broadcast_to(span, (len(self.query), len(span)))
        self.points = np.empty((*self.spans.shape, 2))
        for group in self.groups:
            local = np.flatnonzero(np.isin(selected, group))
            at, cuts = _gather(self.offsets, group)
            if len(local) < 3 and len(local) != len(group):
                raise NeedsDrawing("need three guides within each partially observed material")
            gi, _ = _gather(self.guide.offsets, local)
            tracks = np.ascontiguousarray(self.guide.points[:, gi])
            if len(local) == len(group):
                self.points[:, at] = tracks
                continue
            data = dict(xy=self.input["xy"][at], width=span[at], offsets=cuts,
                        guides=np.searchsorted(group, selected[local]), tracks=tracks)
            for array in data.values():
                array.setflags(write=False)
            if solver is None:
                try:
                    from .guided import predict as solver
                except ModuleNotFoundError as exc:
                    if exc.name != "scipy":
                        raise
                    raise RuntimeError("partial GuideTake needs the atelier extra or a solver") from exc
            recovered = recover(**data, index=exposure-int(self.query[0]), solver=solver)
            if recovered.shape != (len(self.query), len(at), 2):
                raise NeedsDrawing("invalid material result")
            self.points[:, at] = recovered
        m = np.concatenate([np.arange(self.offsets[g], self.offsets[g + 1]) for g in selected])
        if (
            self.points.shape != (len(self.query), self.offsets[-1], 2)
            or not np.isfinite(self.points).all()
            or not np.array_equal(self.points[:, m], self.guide.points)
            or not np.array_equal(self.points[exposure - self.query[0]], self.input["xy"])
        ):
            raise NeedsDrawing("solver changed the full pose or a supplied guide")

    def draw(self, i):
        if type(i) is not int or i not in self.query:
            raise IndexError(i)
        if i == self.anchor:
            return deepcopy(self.template)
        return transfer(self.template, self.ids, self.offsets, self.points[i - self.query[0]])
