"""Register vector drawings. No key numbers, object names, pixel input or scene vocabulary."""

import itertools
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .inbetween import check_fraction
from .topology import Face, Line, NeedsDrawing, drawing


def length(q):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]


def at(q, u):
    return np.column_stack([np.interp(u, np.arange(len(q)), v) for v in q.T])


def uniform(q, n):
    s = length(q)
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, v) for v in q.T])


def unit(x):
    return x / np.maximum(1e-7, np.linalg.norm(x, axis=-1, keepdims=True))


def angle(x, y):
    return np.arctan2(x[0] * y[1] - x[1] * y[0], x @ y)


def rotate(x, d):
    c, s = np.cos(d), np.sin(d)
    return x @ np.array([[c, s], [-s, c]])


def closed(q):
    return np.linalg.norm(q[0] - q[-1]) < 1e-4


def bounds(q):
    return (q.max(0) + q.min(0)) / 2


def norm(q):
    return (q - bounds(q)) / max(1, np.linalg.norm(np.ptp(q, axis=0)))


def descriptor(q, loop):
    mode = "wrap" if loop else "nearest"
    z = gaussian_filter1d(q, 1.35, axis=0, mode=mode)
    v = unit(np.roll(z, -1, 0) - np.roll(z, 1, 0) if loop else np.gradient(z, axis=0))
    turn = np.roll(v, -2, 0) - np.roll(v, 2, 0)
    if not loop:
        turn[:2] = turn[-2:] = 0
    return np.c_[norm(q) * 2.65, v * 0.55, turn * 0.35]


def warp(cost):
    # Dynamic time warping, banded to preserve order. Average repeated correspondences.
    n = len(cost)
    band = n // 5
    dp = np.full((n + 1, n + 1), np.inf)
    dp[0, 0] = 0
    for i in range(1, n + 1):
        row = dp[i]
        prev = dp[i - 1]
        c = cost[i - 1]
        for j in range(max(1, i - band), min(n, i + band) + 1):
            row[j] = c[j - 1] + min(prev[j - 1], prev[j] + 0.023, row[j - 1] + 0.023)
    i = j = n
    path = []
    while i * j:
        path.append((i - 1, j - 1))
        k = np.argmin([dp[i - 1, j - 1], dp[i - 1, j] + 0.023, dp[i, j - 1] + 0.023])
        i -= int(k != 2)
        j -= int(k != 1)
    x, y = np.array(path).T

    def fit(a, b):
        r = np.bincount(a, b) / np.bincount(a)
        r = gaussian_filter1d(r, 1.35, mode="nearest")
        return (r - r[0]) * ((n - 1) / (r[-1] - r[0]))

    return fit(x, y), fit(y, x)


class Bridge:
    def __init__(self, a, b, hinge=False):
        self.a = a
        self.b = b
        self.hinge = hinge
        self.same = np.array_equal(a, b)
        if self.same:
            return
        loop = closed(a) and closed(b)
        n = int(np.clip(max(length(a)[-1], length(b)[-1]) / 2, 40, 192))
        x = uniform(a, n + 1)
        y = uniform(b, n + 1)
        ap = (a[0] + a[-1]) / 2
        bp = (b[0] + b[-1]) / 2
        self.d = angle(x.mean(0) - ap, y.mean(0) - bp) if hinge else 0.0
        if loop:

            def signed(q):
                return (q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]).sum()

            flip = signed(x) * signed(y) < 0
            if flip:
                y = y[::-1]
            da = descriptor(x[:-1], True)
            db = descriptor(y[:-1], True)
            D = cdist(da, db, "sqeuclidean")
            idx = np.arange(n)
            shift = D[idx[:, None], (idx[:, None] + idx) % n].sum(0).argmin()
            y = y[(np.arange(n + 1) + shift) % n]
            C = D[np.arange(n + 1)[:, None] % n, (np.arange(n + 1) + shift) % n]
        else:
            C = cdist(descriptor(rotate(x, self.d), False), descriptor(y, False), "sqeuclidean")
        r, s = warp(C)

        def mapto(q, dest, dense, fn):
            t = length(q)
            t = t / t[-1] * n
            u = np.interp(fn(t), np.arange(n + 1), dense)
            return at(dest, u)

        self.ab = mapto(a, y, r, lambda t: t)
        self.ba = mapto(
            b, x, s, (lambda t: ((-t if flip else t) - shift) % n) if loop else (lambda t: t)
        )
        if loop:
            self.ab[-1] = self.ab[0]
            self.ba[-1] = self.ba[0]

    def pair(self, t):
        if self.same:
            return self.a, self.b

        def blend(x, y):
            q = x * (1 - t) + y * t
            if self.hinge:
                a = (x[0] + x[-1]) / 2
                b = (y[0] + y[-1]) / 2
                z = (rotate(x - a, self.d * t) + a) * (1 - t) + (
                    rotate(y - b, self.d * (t - 1)) + b
                ) * t
                w = np.minimum(
                    1, np.linalg.norm(x - a, axis=1) / max(1, np.linalg.norm(x[-1] - x[0]))
                )
                w[[0, -1]] = 0
                q = q + (z - q) * w[:, None]
            return q

        return blend(self.a, self.ab), blend(self.ba, self.b)


def boundary(face):
    def item(mark):
        return mark.points, (mark.style, mark.width), mark.seam

    return ([item(e) for ring in face.contours for e in ring], [item(e) for e in face.details])


def key(q):
    return tuple(sorted([tuple(q[0].astype(np.float32)), tuple(q[-1].astype(np.float32))]))


def groups(scene):
    joint = defaultdict(list)
    for k, l in scene.items():
        for q, _, cut in boundary(l)[0]:
            if cut:
                joint[key(q)].append(k)

    return [p for p, n in Counter(tuple(sorted(v)) for v in joint.values()).items() if n > 1]


def cycles(scene, names):
    edges = {(k, i): q for k in names for i, (q, c, b) in enumerate(boundary(scene[k])[0]) if not b}
    result = []
    while edges:
        v = next(iter(edges))
        q = edges.pop(v)
        start = q[0]
        end = q[-1]
        parts = [(v, q)]
        while not np.allclose(start, end, rtol=0, atol=1e-6):
            links = [k for k, a in edges.items() if np.allclose(a[0], end, rtol=0, atol=1e-6)]
            if len(links) != 1:
                raise NeedsDrawing("ambiguous shared boundary")
            v = links[0]
            q = edges.pop(v)
            parts.append((v, q))
            end = q[-1]
        result.append((np.vstack([q for _, q in parts]), parts))
    return sorted(result, key=lambda u: -length(u[0])[-1])


def registered(A, B):
    # Join adjacent patches only where a double seam appears/disappears.
    active = set(A) ^ set(B)
    merged = []
    for pair in sorted(set(groups(A) + groups(B))):
        if active.intersection(pair):
            merged.append(pair)
    consumed = {k for pair in merged for k in pair}
    if sum(map(len, merged)) != len(consumed):
        raise NeedsDrawing("overlapping joins need explicit correspondence")
    for pair in merged:
        if not all(set(pair) & scene.keys() for scene in (A, B)):
            raise NeedsDrawing("both joined faces changed identity")
        aa = cycles(A, [k for k in A if k in pair])
        bb = cycles(B, [k for k in B if k in pair])
        if len(aa) != len(bb):
            raise NeedsDrawing("unmatched loops after joining shared edges")
        for (a, pa), (b, pb) in zip(aa, bb):
            yield Bridge(a, b), pa, pb
    if set(A) - consumed != set(B) - consumed:
        raise NeedsDrawing(f"unmatched faces: {sorted(active - consumed)}")
    for name in A:
        if name in consumed:
            continue
        a = boundary(A[name])[0]
        b = boundary(B[name])[0]
        if len(a) != len(b) or list(map(len, A[name].contours)) != list(map(len, B[name].contours)):
            raise NeedsDrawing(f"{name}: contour structure changed")
        for j, ((x, _, m), (y, _, k)) in enumerate(zip(a, b)):
            if k != m:
                raise NeedsDrawing(f"{name}: seam order changed")
            if not m:
                yield Bridge(x, y, len(a) == 2 and a[1][2]), [((name, j), x)], [((name, j), y)]


def unpack(parts, q, out):
    k = 0
    for (name, i), a in parts:
        out[name, i] = q[k : k + len(a)]
        k += len(a)


def edge_map(reg, t):
    a = {}
    b = {}
    for br, u, v in reg:
        x, y = br.pair(t)
        unpack(u, x, a)
        unpack(v, y, b)
    return a, b


def transport(bound, edges, name, strokes):
    # Inverse distance transport of internal curves to the interpolated boundary.
    if not strokes:
        return []
    x = []
    y = []
    for i, (v, c, b) in enumerate(bound):
        if not b:
            skip = max(1, len(v) // 110)
            x.extend(v[::skip])
            y.extend(edges[name, i][::skip])
    x = np.asarray(x)
    y = np.asarray(y)
    pts = np.vstack([v for v, _, _ in strokes])
    w = (cdist(pts, x, "sqeuclidean") + 16) ** -1.6
    w /= w.sum(1, keepdims=True)
    q = pts + w @ (y - x)
    return np.split(q, np.cumsum([len(v) for v, _, _ in strokes])[:-1])


def match_details(a, b, A, B):
    if not a or not b:
        return {}

    def desc(q):
        d = q[-1] - q[0]
        span = np.ptp(q, axis=0)
        return (
            bounds(q),
            np.linalg.norm(span),
            unit(d if not closed(q) else np.eye(2)[np.argmax(span)]),
        )

    def features(lines, U):
        p, z, v = map(np.array, zip(*(desc(q) for q in U)))
        return p, z, v, np.array([c[1] for _, c, _ in lines])

    x, l, v, h = features(a, A)
    y, m, w, k = features(b, B)
    scale = np.minimum(l[:, None], m)
    cost = (
        cdist(x, y) / (10 + scale * 0.21)
        + 0.4 * np.abs(np.log((l[:, None] + 1) / (m + 1)))
        + 0.5 * (1 - np.abs(v @ w.T))
        + 0.65 * np.abs(np.log(h[:, None] / k))
    )
    cost += np.array(
        [
            [0.42 * (c[0] != d[0]) + 0.22 * (closed(q) != closed(r)) for r, d, _ in b]
            for q, c, _ in a
        ]
    )
    u, r = linear_sum_assignment(np.c_[cost, np.full((len(a), len(a)), 1.4)])
    return {i: j for i, j in zip(u, r) if j < len(b)}


def morph(x, y, t):
    n = max(len(x), len(y))
    a = uniform(x, n)
    b = uniform(y, n)
    if closed(x) != closed(y):
        # Transition between a closed mark and an open stroke by folding along its long axis.
        loop, line = (a, b) if closed(x) else (b, a)
        g = loop @ unit(line[-1] - line[0])
        f = at(line, (g - g.min()) / max(1e-7, np.ptp(g)) * (n - 1))
        a, b = (a, f) if closed(x) else (f, b)
    elif not closed(x) and (a[-1] - a[0]) @ (b[-1] - b[0]) < 0:
        b = b[::-1]
    return a * (1 - t) + b * t


def inside(q, ring):
    p = np.ascontiguousarray(ring, np.float32)
    return np.array([cv2.pointPolygonTest(p, tuple(pt), False) >= 0 for pt in q])


def attached(lines, targets):
    # Preserve nesting within a small closed shape while that shape opens or closes.
    loops = [i for i, (q, _, _) in enumerate(lines) if closed(q) and i in targets]
    out = {}
    for i, (q, _, _) in enumerate(lines):
        if i in targets:
            continue
        for j in loops:
            path = lines[j][0]
            if not inside(np.array([bounds(q)]), path)[0]:
                continue
            target = targets[j]
            scale = np.ptp(target, axis=0) / np.maximum(0.001, np.ptp(path, axis=0))
            out[i] = (q - bounds(path)) * scale + bounds(target)
            break
    return out


def clip_detail(q, rings):
    valid = np.zeros(len(q), bool)
    for ring in rings:
        valid ^= inside(q, ring)
    if closed(q):
        if valid.all():
            yield q
    else:
        for ids in np.split(np.arange(len(q)), np.flatnonzero(np.diff(valid)) + 1):
            if len(ids) > 1 and valid[ids[0]]:
                yield q[ids]


def compose(A, B, E, F, t, plans):
    output = []
    for name, l in A.items():
        bd, st = boundary(l)
        ink = []
        rings = []
        contours = []
        parts = []
        for j, (q, c, b) in enumerate(bd):
            if b:
                x = E[name, j - 1][-1]
                count = len(l.contours[len(contours)])
                y = E[name, j + 1 if len(parts) + 1 < count else j - len(parts)][0]
                v = np.linspace(x, y, len(q))
            else:
                v = E[name, j]
            parts.append(Line(v, *c, seam=b))
            if len(parts) == len(l.contours[len(contours)]):
                contours.append(parts)
                rings.append(np.ascontiguousarray(np.vstack([p.points for p in parts]), np.float32))
                parts = []
        U = transport(bd, E, name, st)
        if name in B:
            bd2, st2 = boundary(B[name])
            V = transport(bd2, F, name, st2)
        else:
            st2 = []
            V = []
        matches = plans.get(name, {})
        targets = {i: morph(U[i], V[j], t) for i, j in matches.items()}
        local = attached(st, targets)
        remote = attached(st2, {j: targets[i] for i, j in matches.items()})

        def detail(v, c, w, rings=rings, ink=ink):
            if w >= 0.13:
                for sub in clip_detail(v, rings):
                    if np.any(sub[1:] != sub[0]):
                        ink.append(Line(sub, c[0], w))

        for i, (x, c, _) in enumerate(st):
            if i in matches:
                j = matches[i]
                v = targets[i]
                w = c[1] * (1 - t) + st2[j][1][1] * t
            else:
                v = local.get(i, U[i])
                w = c[1] * (1 - t)
            detail(v, c, w)
        for j, (y, c, _) in enumerate(st2):
            if j not in matches.values() and c[1] * t >= 0.13:
                detail(remote.get(j, V[j]), c, c[1] * t)
        output.append(Face(name, contours, ink))
    return output


def crossing(A, B):
    # A terminal patch joined by one seam can move around a larger border.
    # Only consider pairs whose relative depth actually reverses.
    order = list(A)
    other = list(B)
    pairs = []
    for k in A:
        if k not in B or sum(cut for _, _, cut in boundary(A[k])[0]) != 1:
            continue
        for h in A:
            if (
                h not in B
                or (order.index(k) - order.index(h)) * (other.index(k) - other.index(h)) >= 0
            ):
                continue
            if abs(cv2.contourArea(A[h].rings[0].astype(np.float32))) > 2 * abs(
                cv2.contourArea(A[k].rings[0].astype(np.float32))
            ):
                pairs.append((k, h))
    return pairs


def assembled(scene, E, k):
    parts = [E[k, i] for i, (_, _, cut) in enumerate(boundary(scene[k])[0]) if not cut]
    return np.ascontiguousarray(
        parts[0] if len(scene[k].rings) > 1 else np.vstack(parts), np.float32
    )


def excursions(A, B, reg):
    candidates = crossing(A, B)
    if not candidates:
        return {}, 0.5
    # Estimate clearance at midtime, limited by local patch width.
    e, _f = edge_map(reg, 0.5)
    lifts = {}
    scores = {}
    for k, h in candidates:
        q = assembled(A, e, k)
        z = assembled(A, e, h)
        # Ignore depth changes hidden behind a third opaque face at both ends.
        occluded = np.zeros(len(q), bool)
        for g in A:
            if g in B and all(
                list(S).index(g) > max(list(S).index(k), list(S).index(h)) for S in [A, B]
            ):
                occluded |= inside(q, assembled(A, e, g))
        if occluded.mean() > 0.65:
            continue
        centroid = q.mean(0)
        u = unit(centroid - bounds(z))
        if np.linalg.norm(u) < 0.1:
            continue
        width = np.ptp(q @ u)
        if width < 1:
            continue

        def overlap(p, z):
            return np.mean([max(0, cv2.pointPolygonTest(z, tuple(pt), True)) for pt in p[::4]])

        begin = overlap(q, z)
        if begin < 0.1:
            continue
        steps = np.linspace(0, min(width * 0.62, np.linalg.norm(np.ptp(q, axis=0)) * 0.24), 10)
        best = min(steps, key=lambda x: overlap(q + u * x, z) + 0.12 * x)
        gain = begin - overlap(q + u * best, z)
        if gain > scores.get(k, 0):
            lifts[k] = u * best
            scores[k] = gain

    def cost(t):
        e, _f = edge_map(reg, t)
        offset(A, e, lifts, t)
        loss = 0
        for k, h in candidates:
            q = assembled(A, e, k)
            z = assembled(A, e, h)
            loss += np.mean(inside(q[::4], z))
        return loss / len(candidates) + 0.64 * (t - 0.5) ** 2

    swap = min([0.5, 0.375, 0.625, 0.25, 0.75], key=cost)
    return lifts, swap


def offset(scene, E, lifts, t):
    if not lifts:
        return
    disp = {}
    for name, v in lifts.items():
        for q, _, cut in boundary(scene[name])[0]:
            if cut:
                for p in (q[0], q[-1]):
                    disp[tuple(p)] = v * (4 * t * (1 - t))
    for (k, i), q in list(E.items()):
        v = boundary(scene[k])[0][i][0]
        x = disp.get(tuple(v[0]))
        y = disp.get(tuple(v[-1]))
        if x is None and y is None:
            continue
        s = length(q)
        s = (s / s[-1])[:, None]
        E[k, i] = q + (0 if x is None else x) * (1 - s) + (0 if y is None else y) * s


class Interval:
    """Optional dense-outline matcher. Input faces use a common paper scale.

    A transition may split or join two patches across two shared seams.
    Other changes in identity or boundary structure require a new drawing.
    Width, distance and smoothing constants are pencil-study heuristics.
    """

    def __init__(self, start, end):
        self.a = {l.name: l for l in drawing(start)}
        self.b = {l.name: l for l in drawing(end)}
        for f in (*self.a.values(), *self.b.values()):
            for contour in f.contours:
                if contour[0].seam or any(
                    x.seam and y.seam for x, y in itertools.pairwise(contour)
                ):
                    raise NeedsDrawing(f"{f.name}: start contours with ink and separate seams")
        self.reg = list(registered(self.a, self.b))
        self.lifts, self.swap = excursions(self.a, self.b, self.reg)
        e, f = edge_map(self.reg, 0.5)
        self.plans = {}
        for k in self.a:
            if k in self.b:
                a, u = boundary(self.a[k])
                b, v = boundary(self.b[k])
                self.plans[k] = match_details(u, v, transport(a, e, k, u), transport(b, f, k, v))

    def measures(self):
        return measures(self)

    def draw(self, t):
        check_fraction(t)
        if t == 0:
            return tuple(self.a.values())
        if t == 1:
            return tuple(self.b.values())
        e, f = edge_map(self.reg, t)
        offset(self.a, e, self.lifts, t)
        offset(self.b, f, self.lifts, t)
        if t < self.swap:
            out = compose(self.a, self.b, e, f, t, self.plans)
        else:
            rev = {k: {j: i for i, j in v.items()} for k, v in self.plans.items()}
            out = compose(self.b, self.a, f, e, 1 - t, rev)
        return drawing(out)


def order_impact(I, t):
    m = {l.name: l for l in I.draw(t)}
    a = [k for k in I.a if k in I.b]
    b = [k for k in I.b if k in I.a]
    if a == b:
        return 0.0
    risk = 0
    for k in a:
        front = set(a[a.index(k) + 1 :])
        other = set(b[b.index(k) + 1 :])
        if front == other:
            continue
        q = uniform(m[k].rings[0], 96)

        def hidden(names, q=q):
            seen = np.zeros(len(q), bool)
            for n in names:
                mask = np.zeros(len(q), bool)
                for r in m[n].rings:
                    mask ^= inside(q, r)
                seen |= mask
            return seen

        risk = max(risk, np.mean(hidden(front) ^ hidden(other)))
    return float(risk)


def measures(I):
    topology = set(I.a) != set(I.b) or any(len(I.a[k].rings) != len(I.b[k].rings) for k in I.a)
    turn = 0.0
    bend = 0.0
    for br, _, _ in I.reg:
        if br.same:
            continue
        turn = max(turn, abs(br.d) * 180 / np.pi)
        for x, y in ((br.a, br.ab), (br.b, br.ba)):
            j = np.linspace(0, len(x) - 1, min(48, len(x)), dtype=int)
            a = unit(np.diff(x[j], axis=0))
            b = unit(np.diff(y[j], axis=0))
            bend = max(bend, float(np.mean(1 - (a * b).sum(1))))
    order = max(order_impact(I, t) for t in (0.33, 0.5, 0.67))
    return {
        "patches": bool(topology),
        "visibility": round(order, 3),
        "rotation": round(float(turn), 1),
        "distortion": round(bend, 3),
    }
