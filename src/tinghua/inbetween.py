"""Short, reviewable paper intervals. No model, image resampling or frame clock."""

import itertools
from collections import Counter
from math import isfinite

import numpy as np

from .topology import Face, GeometryError, Line, NeedsDrawing, connections, drawing


def check_fraction(t):
    if not isfinite(t) or not 0 <= t <= 1:
        raise ValueError("expected fraction between zero and one")


def _arc(points):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return s / s[-1]


def _align(a, b):
    """Keep corners of both paths at their normalized arc-length positions."""
    if a.seam != b.seam or a.style != b.style:
        raise NeedsDrawing("line role changed")
    if a.seam:
        return a.points[[0, -1]], b.points[[0, -1]]
    s, u = _arc(a.points), _arc(b.points)
    knots = np.union1d(s, u)

    def sample(q, v):
        return np.column_stack([np.interp(knots, v, col) for col in q.T])

    return sample(a.points, s), sample(b.points, u)


class Interval:
    """Corresponding edges in author order with matching starts and direction.

    Use a different solver for reordered contours, depth changes or split faces.
    """

    def __init__(self, start, end):
        self.start, self.end = drawing(start), drawing(end)
        if [f.name for f in self.start] != [f.name for f in self.end]:
            raise NeedsDrawing("identity or depth order changed")
        self.groups = []
        for a, b in zip(self.start, self.end):
            if len(a.contours) != len(b.contours):
                raise NeedsDrawing(f"{a.name}: contour count changed")
            groups = []
            for x, y in zip((*a.contours, a.details), (*b.contours, b.details)):
                if len(x) != len(y):
                    raise NeedsDrawing(f"{a.name}: path count changed")
                groups.append([(u, v, *_align(u, v)) for u, v in zip(x, y)])
            self.groups.append(groups)

    def measures(self):
        """Largest tangent disagreement, averaged per path. No confidence claim."""
        score = 0.0
        for groups in self.groups:
            for group in groups:
                for _, _, a, b in group:
                    u, v = np.diff(a, axis=0), np.diff(b, axis=0)
                    scale = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
                    valid = scale > 1e-12
                    if valid.any():
                        dot = (u * v).sum(1)[valid] / scale[valid]
                        score = max(score, float(np.mean(1 - np.clip(dot, -1, 1))))
        return {"distortion": score}

    def draw(self, t):
        check_fraction(t)
        if t == 0:
            return self.start
        if t == 1:
            return self.end

        def blend(group):
            return tuple(
                Line(a * (1 - t) + b * t, u.style, u.width * (1 - t) + v.width * t, u.seam)
                for u, v, a, b in group
            )

        faces = []
        for f, groups in zip(self.start, self.groups):
            *rings, details = map(blend, groups)
            faces.append(Face(f.name, rings, details))
        return drawing(faces)


def freeze(faces):
    """A JSON recipe for sequence.propose. Keep the painter and brush settings too."""

    def record(l):
        return [l.points.tolist(), l.style, float(l.width), l.seam]

    return [
        {
            "name": f.name,
            "contours": [[record(e) for e in ring] for ring in f.contours],
            "details": [record(e) for e in f.details],
        }
        for f in drawing(faces)
    ]


def thaw(page):
    """Reopen solved geometry offline, without the extension used at creation."""
    return drawing(
        Face(
            f["name"],
            [[Line(*e) for e in r] for r in f["contours"]],
            [Line(*e) for e in f["details"]],
        )
        for f in page
    )


def review(measures, t):
    """Optional pencil-study heuristic. Flags for inspection, never edits."""
    check_fraction(t)
    limits = {"patches": 1 / 1.05, "visibility": 0.30, "rotation": 90.0, "distortion": 0.50}
    return [
        name for name, limit in limits.items() if measures.get(name, 0.0) * 4 * t * (1 - t) >= limit
    ]


class Take:
    """Time keys are integer exposure indices. Supply a solver factory explicitly.

    For each interval the factory receives two complete drawings. Its measures()
    supplies JSON observations and draw(t) returns a candidate drawing. A host
    can inspect candidates with sequence.propose, then apply its own choices.
    """

    def __init__(self, keys, count, *, solver=Interval, advise=review):
        if (
            type(count) is not int
            or count < 1
            or not keys
            or any(type(i) is not int or i < 0 or i >= count for i in keys)
            or 0 not in keys
        ):
            raise ValueError("expected in-range keys starting at zero")
        self.keys = {i: drawing(keys[i]) for i in sorted(keys)}
        self.count = count
        self._choices = {}
        self._solvers = {}
        times = list(self.keys)
        for start, end in itertools.pairwise(times):
            if end == start + 1:
                continue
            try:
                step = solver(self.keys[start], self.keys[end])
                metrics = step.measures()
            except (NeedsDrawing, GeometryError) as exc:
                for i in range(start + 1, end):
                    self._choices[i] = {"start": start, "end": end, "reason": str(exc)}
                continue
            self._solvers[start] = step
            for i in range(start + 1, end):
                t = (i - start) / (end - start)
                self._choices[i] = {
                    "start": start,
                    "end": end,
                    "t": t,
                    "measures": metrics,
                    "inspect": advise(metrics, t),
                }

    def structure(self, contacts=None):
        """Compare authored keys, even adjacent keys. This is a review scope, not a pose inference.

        Optional contacts map each annotated key to triples (first, second, state).
        Missing annotations mean unknown. An empty list explicitly asserts no contact.
        """
        annotated = {}
        for i, rows in ({} if contacts is None else contacts).items():
            if type(i) is not int or i not in self.keys or not isinstance(rows, (list, tuple)):
                raise ValueError("contacts must refer to authored keys")
            names = {f.name for f in self.keys[i]}
            annotated[i] = set()
            for item in rows:
                if (
                    not isinstance(item, (list, tuple))
                    or len(item) != 3
                    or not all(isinstance(x, str) and x for x in item)
                ):
                    raise ValueError("expected two face names and a contact state")
                a, b, state = item
                if a == b or not {a, b} <= names:
                    raise ValueError("unknown or repeated contact identity")
                annotated[i].add((a, b, state))

        result = []
        for start, end in itertools.pairwise(self.keys):
            a, b = self.keys[start], self.keys[end]
            left = {f.name: len(f.rings) for f in a}
            right = {f.name: len(f.rings) for f in b}
            rank = {name: i for i, name in enumerate(right)}
            order = [
                (x, y)
                for x, y in itertools.combinations(left, 2)
                if x in rank and y in rank and rank[x] > rank[y]
            ]
            rings = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
            old, new = Counter(connections(a)), Counter(connections(b))
            joins = sorted(p for p in old.keys() | new.keys() if old[p] != new[p])
            lost = gained = []
            if start in annotated and end in annotated:
                lost = sorted(annotated[start] - annotated[end])
                gained = sorted(annotated[end] - annotated[start])
            changed = set(rings)
            for x, y, *_ in [*order, *joins, *lost, *gained]:
                changed.update((x, y))
            if changed:
                adjacent = {
                    n for p in old.keys() | new.keys() if changed.intersection(p) for n in p
                }
                result.append(
                    {
                        "start": start,
                        "end": end,
                        "faces": sorted(changed),
                        "neighbors": sorted(adjacent - changed),
                        "ring_or_identity": rings,
                        "layer_reversals": order,
                        "seam_changes": joins,
                        "contacts_before_only": lost,
                        "contacts_after_only": gained,
                    }
                )
        return result

    def report(self, *, probe=False):
        """Return advisory readings, grouped by candidate exposure."""
        from copy import deepcopy

        rows = [dict(frame=i, **deepcopy(item)) for i, item in self._choices.items()]
        if probe:
            for row in rows:
                if "reason" not in row:
                    try:
                        self.candidate(row["frame"])
                    except NeedsDrawing as exc:
                        row["reason"] = str(exc)
        return rows

    def candidate(self, i):
        if type(i) is not int or not 0 <= i < self.count:
            raise IndexError(i)
        if i in self.keys:
            return self.keys[i]
        if i not in self._choices:
            return self.keys[max(self.keys)]
        item = self._choices[i]
        if "reason" in item:
            raise NeedsDrawing(item["reason"])
        try:
            return drawing(self._solvers[item["start"]].draw(item["t"]))
        except (GeometryError, NeedsDrawing) as exc:
            raise NeedsDrawing(f"frame {i}: {exc}") from exc

    def pages(self, *, hold=()):
        """Freeze every exposure. A hold extends the last chosen drawing.

        Add new drawings to keys and rebuild the take to change the neighboring
        intervals. Keys and final exposure length cannot be changed by a hold.
        """
        hold = set(hold)
        if any(type(i) is not int or i not in self._choices for i in hold):
            raise ValueError("hold only at intermediate exposures")
        pages = []
        for i in range(self.count):
            if i not in hold:
                scene = self.candidate(i)
            pages.append(freeze(scene))
        return pages


def next_steps(rows):
    """Disclose only relevant checks, once per take, linked to exposure indices."""
    checks = {
        "draw_or_hold": "Read reason. Repair the relation, insert a complete key or explicitly hold.",
        "patches": "Inspect both sides of the opening and confirm shared edges survive re-layering.",
        "visibility": "Compare the hidden construction with the visible outlines before and after the depth change.",
        "rotation": "Check the turn and its arc in motion. Add a key if a hold loses the turn.",
        "distortion": "Check path starts, direction and local folds against both keys.",
        "hold": "Play through the hold and the following change. Restore a drawing if contact or expression is lost.",
    }
    result = []
    for issue, instruction in checks.items():
        frames = [r["frame"] for r in rows if r["action"] == issue or issue in r.get("inspect", ())]
        if frames:
            result.append({"check": issue, "frames": frames, "next": instruction})
    return result


def inspect_take(data, output=None, *, match=False):
    """CLI data boundary. No network, model calls, scripts or automatic acceptance."""
    if not isinstance(data, dict) or set(data) - {"count", "keys", "hold"}:
        raise ValueError("expected count, keys and optional hold")
    solver = Interval
    if match:
        try:
            from .correspondence import Interval as solver
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"correspondence needs the atelier extra ({exc.name} missing)"
            ) from exc
    try:
        keys = {}
        contacts = {}
        for row in data["keys"]:
            if set(row) - {"contacts"} != {"frame", "faces"} or row["frame"] in keys:
                raise ValueError("expected unique frame and faces per key")
            keys[row["frame"]] = thaw(row["faces"])
            if "contacts" in row:
                contacts[row["frame"]] = row["contacts"]
        count = data["count"]
        hold = data.get("hold", [])
        if type(count) is not int or count > 4096:
            raise ValueError("use a short take of at most 4096 exposures per CLI request")
        if not isinstance(hold, list) or any(type(i) is not int for i in hold):
            raise ValueError("expected a list of integer hold indices")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid take or face data: {exc}") from exc
    take = Take(keys, count, solver=solver)
    rows = take.report(probe=True)
    if set(hold) - {r["frame"] for r in rows}:
        raise ValueError("hold only at intermediate exposures")
    for row in rows:
        row["action"] = (
            "hold"
            if row["frame"] in hold
            else "draw_or_hold"
            if "reason" in row
            else "inspect"
            if row["inspect"]
            else "candidate"
        )
    blocked = [r["frame"] for r in rows if r["action"] == "draw_or_hold"]
    result = {
        "count": count,
        "keys": sorted(keys),
        "blocked": blocked,
        "checks": next_steps(rows),
        "structure": take.structure(contacts),
        "next": (
            "Resolve blocked exposures before export."
            if blocked
            else "Render full pages and review adjacent frames with sequence.propose before accepting."
        ),
        "guide": "tinghua guide observation",
        "frames": rows,
    }
    if output is not None:
        if blocked:
            raise NeedsDrawing(
                f"supply new keys or explicit holds at {blocked}. Omit --output for reasons and checks"
            )
        import json

        raw = json.dumps(take.pages(hold=hold), allow_nan=False, separators=(",", ":"))
        with output.open("x", encoding="utf8") as stream:
            stream.write(raw)
        result["output"] = str(output)
    return result
