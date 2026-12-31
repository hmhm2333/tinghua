"""Two-key stroke interpolation for a hole with an optional pair of cuts.
weave(left, right, fractions, material=..., part=...) is stateless. No external geometry or packages for motion.
"""

from copy import deepcopy

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist

from tinghua.inbetween import thaw
from tinghua.topology import GeometryError, NeedsDrawing

from ._rings import _rings, _z
from .correction import boundary

_EPS = 1e-12
_TAU = 2 * np.pi


def _list(z):
    return z.view(float).reshape(-1, 2).tolist()


def _unit(z):
    return z / np.maximum(abs(z), _EPS)


def _arc(z):
    s = np.empty(len(z))
    s[0] = 0.0
    np.cumsum(abs(z[1:] - z[:-1]), out=s[1:])
    return s


def _open(z, u):
    d = _arc(z)
    return np.interp(u * d[-1], d, z)


def _line(pts, line):
    return [pts, line[1], float(line[2]), bool(line[3])]


class _Frame:
    """Area moments, independent of pen speed, initial sample or point count."""

    def __init__(self, z):
        c = z[:-1].mean()
        a, b = z[:-1] - c, z[1:] - c
        weights = (a.conj() * b).imag
        area = weights.sum()
        usable = abs(area) > 1e-6 * abs(weights).sum()
        if usable:
            weights = weights / area
            g = ((a + b) * weights).sum() / 3
            self.c = c + g
            # E[abs(Z-c)^2] and E[(Z-c)^2] describe the covariance.
            m = ((abs(a) ** 2 + abs(b) ** 2 + (a.conj() * b).real) * weights).sum() / 6 - abs(g) ** 2
            h = ((a * a + b * b + a * b) * weights).sum() / 6 - g * g
            usable = m > abs(h) and abs(g) < abs(a).max()
        if not usable:
            # Crossing lobes can cancel signed area under the even-odd rule.
            points = _samples(z, 256)
            self.c = points.mean()
            m = (abs(points - self.c) ** 2).mean()
            h = ((points - self.c) ** 2).mean()
        self.rx = np.sqrt(0.5 * (m + abs(h)))
        self.ry = np.sqrt(0.5 * max(m - abs(h), m * 0.00001))
        self.r = np.exp(0.5j * np.angle(h))
        self.size = np.sqrt(m)

    def norm(self, z):
        p = (z - self.c) * self.r.conjugate()
        return (p.real / self.rx + 1j * p.imag / self.ry) * self.r

    def world(self, p):
        z = p * self.r.conjugate()
        return self.c + (z.real * self.rx + 1j * z.imag * self.ry) * self.r


def _samples(z, n):
    return _open(z, np.arange(n) / n)


def _curves(r, s):
    """Use the source winding as canonical even when only one end was recut."""
    return r.z, s.z if s.sign == r.sign else s.z[::-1]


def _shifts(p, q):
    n = len(p)
    return np.fft.ifft(np.fft.fft(p).conj() * np.fft.fft(q)) / n


def _dir(z, k):
    return _unit(np.roll(z, -k) - np.roll(z, k))


def _orient(A, B, R, S, source, target):
    # Affine whitening makes the unknown pose a circular search. Each loop
    # can independently change its starting point. Local tangents constrain
    # long straight flanks even when the two ends have different sampling.
    n = 192
    rot = np.exp(1j * _TAU * np.arange(n) / n)
    cost = np.zeros(n)
    for i, (r, s) in enumerate(zip(R, S)):
        a, b = _curves(r, s)
        x, y = _samples(A.norm(a), n), _samples(B.norm(b), n)
        corr = _shifts(x, y) + 0.090 * _shifts(_dir(x, 4), _dir(y, 4))
        score = (rot[:, None].conj() * corr).real.max(axis=1)
        cost += (1.0 if not i else 0.68) * (score.max() - score) * 2

    # Ink marks inside the material distinguish poses of nearly circular loops.
    # Use a symmetric truncated distance to tolerate missing or newly drawn marks.
    def desc(lines, F):
        points = [_z(l[0]) for l in lines]
        v = F.norm(np.concatenate(points))
        off = np.cumsum([0] + list(map(len, points)))
        grid = np.arange(6) / 6
        a = _grid(v, off, grid)
        center = a.mean(1) + np.array([F.norm(complex(*l[0][-1])) for l in lines]) / 12 - a[:, 0] / 12
        return center, a[:, -1] - a[:, 0]

    # Weak priors on excessive turn and skew, not a ban on large rotations.
    ex = B.world(rot * A.norm(A.c + 1)) - B.c
    ey = B.world(rot * A.norm(A.c + 1j)) - B.c
    skew = np.log(np.maximum((abs(ex) ** 2 + abs(ey) ** 2) / (2 * (ex.conj() * ey).imag), 1))
    physical = _unit(ex - 1j * ey)
    prior = 0.010 * skew + 0.013 * (1.0 - physical.real)
    if source and target:
        x, u = desc(source, A)
        y, v = desc(target, B)
        cost = _angles(x, y, u, v, source, target, rot, cost, prior)
    else:
        cost += prior
    k = int(np.argmin(cost))
    d, e, f = cost[k - 1], cost[k], cost[(k + 1) % n]
    delta = 0.5 * (d - f) / max(d - 2 * e + f, _EPS)
    return np.exp(1j * _TAU * (k + np.clip(delta, -0.5, 0.5)) / n)


def _grid(v, off, grid):
    # A row-wise segmented prefix sum preserves local arclength rounding.
    # Interpolation remains NumPy's complex scalar-interval routine.
    n = np.diff(off)
    if n.max() > 48:
        return np.array([_open(v[i:j], grid) for i, j in zip(off, off[1:])])
    idx = off[:-1, None] + np.minimum(np.arange(n.max()), n[:, None] - 1)
    z = v[idx]
    length = np.empty(idx.shape, float)
    length[:, 0] = 0
    np.cumsum(abs(z[:, 1:] - z[:, :-1]), axis=1, out=length[:, 1:])
    q = length[:, -1, None] * grid
    return np.array([np.interp(h, s[:l], w[:l]) for l, h, s, w in zip(n, q, length, z)])


def _angles(x, y, u, v, source, target, rot, cost, prior):
    """Exact shortlist for the cyclic fit. Unvisited angles cannot win."""
    m, n = len(x), len(y)
    la = np.log([l[2] for l in source])
    lb = np.log([l[2] for l in target])
    sa = [l[1] for l in source]
    sb = [l[1] for l in target]
    labels = {s: i for i, s in enumerate(dict.fromkeys(sa + sb))}
    penalty = 0.14 * np.not_equal.outer([labels[s] for s in sa], [labels[s] for s in sb]) + 0.07 * abs(
        np.subtract.outer(la, lb)
    )
    weight = min(0.47, 0.13 + 0.07 * min(m, n))
    if m * n < 640:
        for k in range(0, len(rot), 16):
            z = rot[k : k + 16, None, None]
            D = abs(z * x[:, None] - y) ** 2 + penalty
            D += 0.19 * np.minimum(abs(z * u[:, None] - v) ** 2, abs(z * u[:, None] + v) ** 2)
            D = np.minimum(D, 0.47)
            cost[k : k + 16] += weight * (D.min(1).mean(1) + D.min(2).mean(1))
        return cost + prior

    # A Euclidean lower bound on the ink cost. Same-style points are
    # in the same bucket. For all other styles use at least the 0.14
    # penalty. |log ratio| >= log ratio squared / largest possible gap.
    from scipy.spatial import cKDTree

    F = np.sqrt(0.07 / max(np.ptp(np.r_[la, lb]), 1.0e-10))
    style = labels

    def cloud(z, l, s):
        return np.column_stack((z.real, z.imag, F * (l - la[0]), np.array([style[k] for k in s], float)))

    X = cloud(x, la, sa)
    Y = cloud(y, lb, sb)
    tx, ty = cKDTree(X, leafsize=12), cKDTree(Y, leafsize=12)

    def lower(P, other, a, rows):
        sub = P[rows]
        p = a[:, None] * (sub[:, 0] + 1j * sub[:, 1])
        pts = np.empty((len(a), len(rows), 4))
        pts[:, :, 0] = p.real
        pts[:, :, 1] = p.imag
        pts[:, :, 2:] = sub[:, 2:]
        if len(other.data) <= 128:
            # Small blocks are faster as one dense reduction.
            D = cdist(pts.reshape(-1, 4), other.data, "sqeuclidean")
            return np.minimum(D.min(1), 0.14).reshape(p.shape).sum(1)
        dist = other.query(pts, distance_upper_bound=0.375)[0]
        return np.minimum(dist * dist, 0.14).sum(axis=1)

    # Only the winner and its two angular neighbours need their scores
    # to machine precision. The final evaluations use the original arithmetic.
    base = cost + prior
    totals = np.full(len(rot), np.inf)

    def full(i):
        if np.isfinite(totals[i]):
            return totals[i]
        z = rot[i]
        a, b = z * x, z * u
        if m * n < 15000:
            D = abs(a[:, None] - y) ** 2 + penalty
            D += 0.19 * np.minimum(abs(b[:, None] - v) ** 2, abs(b[:, None] + v) ** 2)
            D = np.minimum(D, 0.47)
            val = D.min(0).mean() + D.min(1).mean()
        else:
            # Price a nearest-centre pair for every row and column to get
            # upper bounds. All remaining contenders are selected with a
            # strict rounding margin, then recomputed in complex128.
            M = cdist(a.view(float).reshape(-1, 2), y.view(float).reshape(-1, 2), "sqeuclidean")
            M += penalty

            def price(i, j):
                p = b[i]
                q = v[j]
                return (
                    abs(a[i] - y[j]) ** 2
                    + penalty[i, j]
                    + 0.19 * np.minimum(abs(p - q) ** 2, abs(p + q) ** 2)
                )

            rows = np.minimum(0.47, price(np.arange(m), M.argmin(1)))
            cols = np.minimum(0.47, price(M.argmin(0), np.arange(n)))
            ii, jj = np.nonzero((M <= rows[:, None] + 1.0e-10) | (M <= cols + 1.0e-10))
            d = price(ii, jj)
            np.minimum.at(rows, ii, d)
            np.minimum.at(cols, jj, d)
            val = cols.mean() + rows.mean()
        totals[i] = (cost[i] + weight * val) + prior[i]
        return totals[i]

    def perm(n):
        # Sampling affects work order only, never the admissible bound.
        return np.argsort((np.arange(n) * 0.618033988749895) % 1)

    px, py = perm(m), perm(n)
    ix = np.arange(len(rot))
    lower_score = base.copy()
    count = 0
    best = np.inf
    step = 8
    while len(ix):
        i1 = px[count:step]
        i2 = py[count:step]
        g1 = lower(X, ty, rot[ix], i1) if len(i1) else 0.0
        g2 = lower(Y, tx, rot[ix].conj(), i2) if len(i2) else 0.0
        lower_score[ix] += weight * (g1 / m + g2 / n)
        if count == 0:
            rough = base[ix] + weight * (g1 / len(i1) + g2 / len(i2))
            best = full(ix[rough.argmin()])
        count = step
        step *= 3
        ix = ix[lower_score[ix] <= best + 1.0e-10]
        if len(ix) <= 6 or count >= max(m, n):
            break
    for i in ix[np.argsort(lower_score[ix])]:
        if lower_score[i] > best + 1.0e-10:
            break
        best = min(best, full(i))
    i = totals.argmin()
    full((i - 1) % len(rot))
    full((i + 1) % len(rot))
    return totals


def _monotone(x, y):
    """Shortest path in a cyclically registered parameter rectangle."""
    n = len(x)
    x = np.r_[x, x[:1]]
    y = np.r_[y, y[:1]]

    def feat(z):
        p = z[:-1]
        v = np.column_stack((p, 0.27 * _dir(p, 6), 0.16 * _dir(p, 2)))
        return np.ascontiguousarray(np.vstack((v, v[0]))).view(float)

    u = np.arange(n + 1) / n
    D = cdist(feat(x), feat(y), "sqeuclidean") + 1.45 * (u[:, None] - u) ** 2
    # Exact admissible band. Moving away from the diagonal by k requires
    # traversing each intermediate offset twice. Every such visited node
    # pays at least its diagonal minimum, plus two slope-change edge costs.
    diag = np.trace(D) + 1.0e-10 * n
    minimum = np.full(2 * n + 1, np.inf)
    np.minimum.at(
        minimum, (np.arange(n + 1)[None, :] - np.arange(n + 1)[:, None] + n).ravel(), D.ravel()
    )

    def limit(d):
        return int(
            np.searchsorted(
                2 * np.cumsum(d) - d + 0.024 * np.arange(1, n + 1), diag + 1.0e-9, side="right"
            )
        )

    left, right = limit(minimum[:n][::-1]), limit(minimum[n + 1 :])
    if not left and not right:
        return u, u
    width = left + right + 1
    flat = np.arange(n + 1)[:, None]
    col = flat + np.arange(-left, right + 1)
    valid = (col >= 0) & (col <= n)
    offset = np.flatnonzero(valid)
    yy = col.ravel()[offset]
    xx = offset // width
    idx = np.full(col.shape, -1, np.int32)
    idx.ravel()[offset] = np.arange(len(offset), dtype=np.int32)
    rows = []
    cols = []
    weights = []
    for i, j in [(1, 1), (1, 2), (2, 1), (2, 3), (3, 2)]:
        before = slice(max(0, i - j), width - max(0, j - i))
        after = slice(max(0, j - i), width - max(0, i - j))
        aa = idx[:-i, before].ravel()
        bb = idx[i:, after].ravel()
        ok = (aa >= 0) & (bb >= 0)
        aa = aa[ok]
        bb = bb[ok]
        wt = (D[xx[aa], yy[aa]] + D[xx[bb], yy[bb]]) * 0.25 * (i + j)
        rows.append(aa)
        cols.append(bb)
        weights.append(wt + (0.012 if i != j else 1e-10))
    G = coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(offset), len(offset)),
    ).tocsr()
    _, prev = dijkstra(G, indices=0, return_predecessors=True)
    path = [len(offset) - 1]
    while path[-1]:
        path.append(prev[path[-1]])
    i, j = xx[path[::-1]], yy[path[::-1]]
    return u[i], u[j]


def _phase(p, q):
    C = (_shifts(p, q) + 0.066 * _shifts(_dir(p, 4), _dir(q, 4))).real
    k = int(C.argmax())
    a, b, c = C[k - 1], C[k], C[(k + 1) % len(p)]
    return (k + np.clip(0.5 * (c - a) / max(2 * b - a - c, _EPS), -0.5, 0.5)) / len(p)


def _corners(r, b, src, dst, phase):
    """Keep target corners on a monotone transported grid, without moving
    the source pen lifts or the two cuts. Coordinates are still vector paths."""
    v = b[:-1]
    tangents = _unit(np.roll(v, -1) - v)
    turns = abs(tangents - np.roll(tangents, 1))
    knots = dst[:-1][turns > 0.145]
    knots = phase[0] + (knots - phase[0]) % 1.0
    # Very long source chords also need samples of a rounded target flank.
    ds = abs(np.diff(r.z))
    if ds.max() > 4.0:
        mids = np.arange(0, 1, 1.0 / max(8, int(r.length / 2.4)))
        cand = phase[0] + (mids - phase[0]) % 1.0
        knots = np.r_[knots, cand[ds[np.searchsorted(phase[1:], cand).clip(0, len(ds) - 1)] > 4.0]]
    extra = np.interp(knots, phase, src)
    k = np.searchsorted(src, extra).clip(1, len(src) - 1)
    sep = np.minimum(extra - src[k - 1], src[k] - extra)
    extra = extra[sep * ds[k - 1] > 0.13 * (src[k] - src[k - 1])]
    if len(extra):
        grid = np.unique(np.r_[src, extra])
        r.cuts = np.searchsorted(grid, src[r.cuts])
        r.z = np.interp(grid, src, r.z)
        phase = np.interp(grid, src, phase)
    result = np.interp(phase % 1.0, dst, b)
    result[-1] = result[0]
    return result


def _register(A, B, rot, r, s):
    a, b = _curves(r, s)
    p, q = rot * A.norm(a), B.norm(b)
    # Exact vertex transport is valuable when it is geometrically supported.
    # Count alone does not imply alignment; compare to phase on uniform arcs.
    n = 176
    u = np.arange(n) / n
    x, y = _samples(p, n), _samples(q, n)
    shift = _phase(x, y)
    y = _open(q, (u + shift) % 1.0)
    diff = abs(x - y)
    # An elongated silhouette bending around its spine is poorly predicted
    # by whitening alone. Re-estimate the normalized arclength correspondence
    # in a metric closer to paper distance when the affine evidence is weak.
    anisotropy = max(A.rx / A.ry, B.rx / B.ry)
    if anisotropy > 2 and np.sqrt(np.mean(diff**2)) > 0.055:
        sx = (a - A.c) / A.size
        sy = (b - B.c) / B.size
        approx = B.world(rot * A.norm(a)) - B.c
        spin = _unit(np.vdot(sx, approx))
        wp = min(1.0, (anisotropy - 2) * 0.48) * np.clip((np.mean(diff) - 0.035) / 0.12, 0.0, 1.0)
        lp = np.cumsum(np.r_[0.0, (1.0 - wp) * abs(np.diff(p)) + wp * abs(np.diff(sx))])
        lq = np.cumsum(np.r_[0.0, (1.0 - wp) * abs(np.diff(q)) + wp * abs(np.diff(sy))])
        lp /= lp[-1]
        lq /= lq[-1]
        source = (1.0 - wp) * p + wp * spin * sx
        target = (1.0 - wp) * q + wp * sy
        x0 = np.interp(u, lp, source)
        y0 = np.interp(u, lq, target)
        h0 = _phase(x0, y0)
        return _corners(r, b, lp, lq, lp + h0)
    if len(a) == len(b):
        k = int(
            (_shifts(p[:-1], q[:-1]) + 0.085 * _shifts(_dir(p[:-1], 3), _dir(q[:-1], 3))).real.argmax()
        )
        v = np.roll(q[:-1], -k)
        gap = abs(p[:-1] - v)
        changes = abs(_dir(p[:-1], 2) - _dir(v, 2))
        # Validate coherency independent of drawing direction and first point.
        slack = _unit(np.vdot(p[:-1], v))
        exact = abs(slack - 1.0) < 0.085 and abs(slack * p[:-1] - v).max() < 0.0001
        if exact or (np.mean(gap**2) < 1.55 * np.mean(diff**2) + 0.001 and np.mean(changes) < 0.53):
            dest = np.roll(b[:-1], -k)
            return np.r_[dest, dest[0]]
    # A single-valued map with positive derivative. Start the path in the
    # most reliable matching region rather than at an arbitrary pen lift.
    cost = diff + 0.15 * abs(_dir(x, 5) - _dir(y, 5))
    cut = cost.argmin()
    start = u[cut]
    s0 = _arc(p)
    src = s0 / s0[-1]
    dst = _arc(q)
    dst /= dst[-1]
    h = (src - start) % 1.0
    if diff.max() > 0.008:
        ss, vv = _monotone(np.roll(x, -cut), np.roll(y, -cut))
        h = np.interp(h, ss, vv)
    phase = h + np.floor(src - start) + start + shift
    return _corners(r, b, src, dst, phase)


def _ease(t):
    # No exposure data. Hedge between constant speed and a full cubic ease.
    return t + 0.46 * t * (1.0 - t) * (2 * t - 1.0)


class _Motion:
    def __init__(self, source, target):
        self.source = source
        self.target = target
        self.rings = _rings(source)
        other = self.template = _rings(target)
        self.src = [d for f in source for d in f["details"]]
        self.dst = [d for f in target for d in f["details"]]
        A, B = _Frame(self.rings[0].z), _Frame(other[0].z)
        self.A, self.B = A, B
        rot = _orient(A, B, self.rings, other, self.src, self.dst)
        self.Y = [_register(A, B, rot, r, s) for r, s in zip(self.rings, other)]
        self.X = [r.z for r in self.rings]
        # A single co-rotating coordinate system transports the whole material.
        # It preserves off-centre holes, unlike rotating each path separately.
        x, y = self.X[0], self.Y[0]
        weights = abs(np.roll(x[:-1], -1) - np.roll(x[:-1], 1))
        weights /= weights.sum()
        a = x[:-1] - A.c
        b = y[:-1] - B.c
        cross = (weights * a.conj()) @ b
        quality = abs(cross) / np.sqrt((weights @ (abs(a) ** 2)) * (weights @ (abs(b) ** 2)))
        self.turn = np.angle(cross) * np.clip((quality - 0.32) / 0.47, 0.0, 1.0)
        # Only a sustained cluster of nearly stationary samples justifies
        # locating a pivot away from the area centre.
        travel = abs(y[:-1] - x[:-1])
        stationary = travel.argsort()[: max(2, len(travel) // 12)]
        near = travel[stationary].mean()
        far = np.quantile(travel, 0.88)
        scale = abs(np.expm1(1j * self.turn)) * A.size
        confidence = np.clip(1.0 - near / max(0.22 * far, _EPS), 0, 1) * min(
            1.0, scale / max(0.28 * far, _EPS)
        )
        confidence *= 0.2 if len(self.X) > 1 else 0.71
        self.cx = A.c + confidence * a[stationary].mean()
        self.cy = B.c + confidence * b[stationary].mean()
        self.rot = rot

    def tween(self, t, x, y):
        return (1 - t) * (self.cx + (x - self.cx) * np.exp(1j * t * self.turn)) + t * (
            self.cy + (y - self.cy) * np.exp(-1j * (1.0 - t) * self.turn)
        )

    def curves(self, t):
        return [self.tween(t, x, y) for x, y in zip(self.X, self.Y)]

    def transfer(self, z):
        # Exact transport under an affine fit, with smoothly weighted local
        # deviations for bending, including deviations along the hole.
        def bulk(q):
            return self.B.world(self.rot * self.A.norm(q))

        cx = []
        errors = []
        for x, y in zip(self.X, self.Y):
            u = np.arange(120) / 120
            s = _arc(x)
            p = _open(x, u)
            cx.extend(p)
            errors.extend(np.interp(u * s[-1], s, y) - bulk(p))
        cx = np.array(cx)
        errors = np.array(errors)
        out = bulk(z)

        def residual(start):
            end = min(start + 144, len(z))
            w = (abs(z[start:end, None] - cx) ** 2 + (0.066 * self.A.size) ** 2) ** (-1.56)
            out[start:end] += (w * errors).sum(1) / w.sum(1)

        ranges = range(0, len(z), 144)
        if len(z) > 3000:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(residual, ranges))
        else:
            for start in ranges:
                residual(start)
        return out

    def parts(self, z):
        # Original pen slices handle either choice of first arc. Both seams
        # come directly from the same endpoints, never a nearest-point snap.
        pieces = {}
        for ring, curve in zip(self.rings, z):
            for (name, i, _), j, k in zip(ring.pieces, ring.cuts, ring.cuts[1:]):
                pieces[name, i] = curve[j : k + 1]
        result = {}
        for f in self.source:
            n = f["name"]
            path = f["contours"][0]
            strokes = []
            for i, line in enumerate(path):
                if line[3]:
                    a = pieces[n, (i - 1) % len(path)][-1]
                    b = pieces[n, (i + 1) % len(path)][0]
                    strokes.append(np.array([a, b]))
                else:
                    strokes.append(pieces[n, i])
            result[n] = strokes
        return result

    def emit(self, t, split):
        z = self.curves(t)
        details = self.details(t)
        faces = {}
        if len(self.source) == 2 and split:
            offset = 0
            geometry = self.parts(z)
            for f in self.source:
                name = f["name"]
                ring = [_line(p, l) for p, l in zip(geometry[name], f["contours"][0])]
                end = offset + len(f["details"])
                faces[name] = dict(name=name, contours=[ring], details=details[offset:end])
                offset = end
        else:
            f = self.target[0] if len(self.source) == 2 else self.source[0]
            name = f["name"]
            if len(z) == 2:
                template = self.template
                contours = [[_line(v, rr.pieces[0][2])] for v, rr in zip(z, template)]
            else:
                ring = self.rings[0]
                contours = [
                    [
                        _line(z[0][j : k + 1], line)
                        for (_, _, line), j, k in zip(ring.pieces, ring.cuts, ring.cuts[1:])
                    ]
                ]
            faces[name] = dict(name=name, contours=contours, details=details)
        return faces


def _prepare(source, target, guide):
    """Bidirectional pen matching, with a dummy assignment per source line."""
    if not source:
        return lambda t: []
    raw = [_z(line[0]) for line in source]
    end = [_z(line[0]) for line in target]
    starts = np.cumsum([0] + list(map(len, raw)))
    P = np.concatenate(raw)
    far = guide.transfer(P)
    assignments = {}
    if end:
        u = np.linspace(0, 1, 11)
        stop = np.cumsum([0] + list(map(len, end)))
        endpoints = np.concatenate(end)
        query = _grid(far, starts, u)
        hits = _grid(endpoints, stop, u)
        # Robust symmetric geometric costs use the warped far sketch as a prior.
        scale = max(guide.B.size * 0.10, 1.1)
        len1 = abs(np.diff(query)).sum(axis=1)[:, None]
        len2 = abs(np.diff(hits)).sum(axis=1)
        # For both directions the mean sample distance is at least
        # the distance between stroke centroids (triangle inequality).
        # Any cost strictly over rejection cannot be chosen: every row
        # has its own available dummy column at fixed cost 2.2.
        reject = 2.2
        m, n = len(raw), len(end)
        cost = np.full((m, n + m), reject)
        C = cost[:, :n]
        C.fill(3.0)
        loops = {}
        closed1 = np.array([z[0] == z[-1] for z in raw])
        closed2 = np.array([z[0] == z[-1] for z in end])
        qc = query.mean(1)
        hc = hits.mean(1)
        lx = np.log([l[2] for l in source])
        ly = np.log([l[2] for l in target])
        fwd = np.ones((m, n), bool)
        styles = {s: i for i, s in enumerate(dict.fromkeys(l[1] for l in source + target))}
        sx = np.array([styles[l[1]] for l in source], np.int32)
        sy = np.array([styles[l[1]] for l in target], np.int32)
        has_closed = closed1.any() and closed2.any()
        if has_closed:
            loop_pairs = np.zeros((m, n), bool)
        bs = max(20, 65000 // n)
        Q = qc.view(float).reshape(-1, 2)
        H = hc.view(float).reshape(-1, 2)
        for lo in range(0, m, bs):
            sl = slice(lo, lo + bs)
            distance = cdist(Q[sl], H)
            denom = scale + 0.10 * np.sqrt(len1[sl] * len2)
            length = np.abs(np.log((len1[sl] + 0.3) / (len2 + 0.3)))
            style = sx[sl, None] != sy
            widths = abs(lx[sl, None] - ly)
            feasible = (
                distance / denom + 0.57 * length + 0.83 * style + 0.43 * widths <= reject + 1.0e-10
            )
            if has_closed:
                cyclic = (
                    closed1[sl, None]
                    & closed2
                    & (length < 0.85)
                    & (distance <= 3 * scale + 0.32 * len2 + 1.0e-10)
                )
                i, j = np.nonzero(cyclic)
                cyclic[i, j] = abs(qc[lo + i] - hc[j]) < 3 * scale + 0.32 * len2[j]
                loop_pairs[sl] = cyclic
                feasible &= ~cyclic
            i, j = np.nonzero(feasible)
            if not len(i):
                continue
            ii = i + lo
            f = np.zeros(len(i))
            r = np.zeros_like(f)
            for k in range(len(u)):
                q = query[ii, k]
                f += abs(q - hits[j, k])
                r += abs(q - hits[j, -1 - k])
            fwd[ii, j] = f <= r
            C[ii, j] = (
                np.minimum(f, r) / len(u) / denom[i, j]
                + 0.57 * length[i, j]
                + 0.83 * style[i, j]
                + 0.43 * widths[i, j]
            )
        if has_closed and loop_pairs.any():
            h = np.arange(64) / 64
            ca = _grid(far, starts, h)
            cb = _grid(endpoints, stop, h)
            fq = np.fft.fft(ca).conj()
            fb = np.fft.fft(cb)
            fbr = np.fft.fft(cb[:, (-np.arange(len(h))) % len(h)])
            na = (abs(ca) ** 2).mean(1)
            nb = (abs(cb) ** 2).mean(1)
            ix, jx = np.where(loop_pairs)
            shifts = np.empty((m, n), np.int16)
            # Cap temporary FFT storage even for thousands of closed marks.
            for start in range(0, len(ix), 3072):
                i = ix[start : start + 3072]
                j = jx[start : start + 3072]
                best = []
                for ft in (fb, fbr):
                    cc = np.fft.ifft(fq[i] * ft[j], axis=1).real / len(h)
                    best.append((cc.max(1), cc.argmax(1)))
                prior, flip = best
                normal = prior[0] >= flip[0]
                shifts[i, j] = np.where(normal, prior[1] + 1, -((-flip[1]) % len(h) + 1))
                val = np.sqrt(np.maximum(0, na[i] + nb[j] - 2 * np.maximum(prior[0], flip[0])))
                length = abs(np.log((len1[i, 0] + 0.3) / (len2[j] + 0.3)))
                C[i, j] = (
                    val * len(u) / len(u) / (scale + 0.10 * np.sqrt(len1[i, 0] * len2[j]))
                    + 0.57 * length
                    + 0.83 * (sx[i] != sy[j])
                    + 0.43 * abs(lx[i] - ly[j])
                )
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if j < n and C[i, j] < reject:
                if has_closed and loop_pairs[i, j]:
                    key = int(shifts[i, j])
                    loops[i, j] = ((abs(key) - 1) / 64, 1 if key > 0 else -1)
                assignments[i] = (j, 1 if fwd[i, j] else -1, min((reject - C[i, j]) / 0.69, 1.0))
    # Build dense motion tables once. Times affect neither the assignment
    # nor its confidence, sampling parameters, or stroke order.
    other = far.copy()
    confidence = np.zeros(len(raw))
    widths = np.array([l[2] for l in source], float)
    dw = np.zeros(len(raw))
    for i, (j, sign, conf) in assignments.items():
        l, h = starts[i : i + 2]
        a = raw[i]
        if (i, j) in loops:
            phase, sign = loops[i, j]
            b = end[j]
            sb = _arc(b)
            order = np.unique(np.r_[0.0, (sign * (sb / sb[-1] - phase)) % 1.0, 1.0])
            b = _open(b, (phase + sign * order) % 1.0)
            b[-1] = b[0]
        else:
            b = end[j][::sign]
        if len(a) != len(b):
            sa = _arc(a)
            b = _open(b, sa / sa[-1])
        other[l:h] = b
        confidence[i] = conf
        dw[i] = float(target[j][2]) - widths[i]
    repeat = np.repeat(confidence, np.diff(starts))
    marks = np.repeat(starts[:-1], np.diff(starts))
    layout = [(int(l), int(h), line[1]) for l, h, line in zip(starts, starts[1:], source)]

    def evaluate(t):
        base = guide.tween(t, P, far)
        z = base + repeat * (guide.tween(t, P, other) - base)
        extent = np.maximum.reduceat(abs(z - z[marks]), starts[:-1])
        for k in np.flatnonzero(extent < 1.0e-7):
            i, j = starts[k : k + 2]
            z[i:j] = z[i] + raw[k] - raw[k][0]
        xy = z.view(float).reshape(-1, 2).tolist()
        w = (widths + t * confidence * dw).tolist()
        return [[xy[i:j], style, a, False] for (i, j, style), a in zip(layout, w)]

    return evaluate


def _switch(split_page, whole_page, body, others):
    """Time for a split to close, measured starting at the split key.
    Depth can change freely in a gap. If no gap is supported, prefer halfway.
    """
    # Raster masks are used only for internal geometric overlap measurement.
    # Ink curves and the returned drawing never come from these masks.
    layers = {f["name"]: k + 2 for k, f in enumerate(whole_page)}
    band = body.target[0]["name"]
    half = {f["name"] for f in body.source}
    # Bound the overlap probe independently of the canvas origin and size.
    pts = np.concatenate([r.z for m in [body, *others.values()] for r in m.rings + m.template])
    low = complex(pts.real.min(), pts.imag.min())
    span = max(np.ptp(pts.real), np.ptp(pts.imag))
    scale = min(1.5, 480.0 / span)

    def poly(z):
        z = (z - low) * scale + 256 + 256j
        return np.rint(np.column_stack((z.real, z.imag))).astype(np.int32)

    times = np.linspace(0.25, 0.75, 17)
    overlap = []
    for tau in times:
        t = _ease(tau)
        paths = {n: poly(m.curves(t)[0]) for n, m in others.items()}
        cut = body.parts(body.curves(t))
        for n, arcs in cut.items():
            paths[n] = poly(np.concatenate(arcs))
        before = np.zeros((1024, 1024), np.int32)
        after = np.zeros_like(before)
        for f in split_page:
            n = f["name"]
            cv2.fillPoly(before, [paths[n]], layers[band if n in half else n])
        for f in whole_page:
            n = f["name"]
            if n == band:
                for key in half:
                    cv2.fillPoly(after, [paths[key]], layers[n])
            else:
                cv2.fillPoly(after, [paths[n]], layers[n])
        overlap.append(np.count_nonzero(before != after))
    cost = np.array(overlap, float)
    if cost.max() < 10 or cost.min() > 0.29 * cost.max():
        return 0.5
    risk = cost / cost.max()
    # Prefer the nearest low-change time to the centre. Do not extrapolate
    # uncertain contact events to the edges of the admissible time interval.
    best = np.argmin(risk + 0.47 * ((times - 0.5) / 0.25) ** 2)
    return 0.5 + 0.72 * (times[best] - 0.5)


def weave(left, right, fractions, *, material, part):
    """Interpolate a two-seam material and its other single-loop layers.

    A whole face with one hole corresponds to two explicitly named halves.
    The other layers must keep their names. Review the proposed depth change.
    """
    thaw(left)
    thaw(right)
    fractions = list(fractions)
    if not all(0 <= t <= 1 for t in fractions):
        raise ValueError("fractions outside [0,1]")
    if len(right) > len(left):
        left, right = right, left
        fractions = [1.0 - t for t in fractions]
    index = {f["name"]: f for f in right}
    if part in index or material not in index or {f["name"] for f in left} != set(index) | {part}:
        raise NeedsDrawing("expect a single declared split")
    whole = index[material]
    pieces = [f for f in left if f["name"] in (material, part)]
    if len(boundary(pieces)) != 2 or len(boundary([whole])) != 2:
        raise NeedsDrawing("require one hole")
    for f in left + right:
        if f["name"] not in (material, part) and len(boundary([f])) != 1:
            raise NeedsDrawing("other faces must be single loops")
    if any(len(r) != 1 for r in whole["contours"]):
        raise NeedsDrawing("use one pen path per whole ring")
    body = _Motion(pieces, [whole])
    others = {n: _Motion([f], [index[n]]) for f in left if (n := f["name"]) not in (material, part)}
    threshold = _switch(left, right, body, others)
    for motion in [body, *others.values()]:
        motion.details = _prepare(motion.src, motion.dst, motion)
    result = []
    for t in fractions:
        if t in (0, 1):
            result.append(deepcopy(left if t == 0 else right))
            continue
        split = t < threshold
        amount = _ease(t)
        predicted = body.emit(amount, split)
        for motion in others.values():
            predicted.update(motion.emit(amount, False))
        page = [predicted[f["name"]] for f in (left if split else right)]
        for face in page:
            for ring in face["contours"]:
                for line in ring:
                    line[0] = _list(line[0])
        try:
            thaw(page)
        except GeometryError as exc:
            raise NeedsDrawing(f"invalid interlace at {t}: {exc}") from exc
        result.append(page)
    return result
