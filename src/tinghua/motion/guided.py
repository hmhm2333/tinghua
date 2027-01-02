"""Sparse stroke motion inference, adapted from the independent Y submission.
The fixed 360 x 270 paper translation used in the contest is removed. All material assignments and all regression
weights are computed anew from the current first drawing and observed paths.
No image data or external structures are used.
"""

import numpy as np
from scipy.sparse.csgraph import connected_components


def _c(a):
    return a[..., 0] + 1j * a[..., 1]


class Bundle:
    def __init__(self, xy, width, offsets, guides, tracks):
        z = self.z = _c(xy)
        p = self.p = _c(tracks)
        self.o = o = np.asarray(offsets, int)
        self.ids = ids = np.asarray(guides, int)
        self.n = n = np.diff(o)
        self.sizes = n[ids]
        self.owner = np.repeat(np.arange(len(n)), n)
        self.active = np.isin(self.owner, ids)
        self.start = start = np.r_[0, self.sizes.cumsum()[:-1]]
        self.g = g = np.repeat(np.arange(len(ids)), self.sizes)
        self.center = center = np.add.reduceat(z, o[:-1]) / n
        self.c = c = np.add.reduceat(p, start, axis=1) / self.sizes
        self.arc = abs(np.diff(z, append=0.0))
        self.arc[o[1:] - 1] = 0.0
        self.length = np.add.reduceat(self.arc, o[:-1])
        local = p - c[:, g]
        r = np.add.reduceat(local * local[0].conj(), start, axis=1)
        self.r = r = r / np.maximum(abs(r), 1.0e-12)
        self.dev = (
            np.add.reduceat(np.mean(abs(local - r[:, g] * local[0]) ** 2, axis=0), start) / self.sizes
        )
        self.width = np.add.reduceat(width, o[:-1]) / n
        self.ref = z - center[self.owner]
        self.axis = np.add.reduceat(self.ref**2, o[:-1]) / (
            np.add.reduceat(abs(self.ref) ** 2, o[:-1]) + 1.0e-9
        )
        self.dir = (z[o[1:] - 1] - z[o[:-1]]) / np.maximum(self.length, 0.01)
        self.scale = scale = np.median(
            np.partition(abs(c[0, None, :] - c[0, :, None]), 1, axis=1)[:, 1]
        ).clip(1.0)
        self.a = abs(center[:, None] - c[0])
        self.d = abs(z[:, None] - p[0])
        self.closest = np.minimum.reduceat(self.d, start, axis=1)
        self.avg = np.add.reduceat(self.closest, o[:-1], axis=0) / n[:, None]
        self.dc = np.minimum.reduceat(abs(center[:, None] - p[0]), start, axis=1)
        self.least = np.minimum.reduceat(self.closest, o[:-1], axis=0)
        self.first = abs(self.dir[:, None] - self.dir[ids])
        self.axisgap = abs(self.axis[:, None] - self.axis[ids])
        self.dwidth = abs(np.log((self.width[:, None] + 0.01) / (self.width[ids] + 0.01)))
        self.dlen = abs(np.log((self.length[:, None] + 0.5) / (self.length[ids] + 0.5)))
        # Excess arc over chord reflects bending without using the number of
        # control points as evidence for material membership.
        bend = 1.0 - abs(self.dir)
        self.dbend = abs(bend[:, None] - bend[ids])
        # Departure from the rigid continuations of each guide
        dr = c[:, None, :] - c[:, :, None] - r[:, :, None] * (c[0, None, :] - c[0, :, None])
        self.breaks = np.mean(abs(dr) ** 2, axis=0) ** 0.5
        self.rotgap = np.mean(abs(r[:, :, None] - r[:, None, :]) ** 2, axis=0) ** 0.5
        self.depart = self.breaks / (self.a[ids] + 0.08 * scale)

    def carry(self, index):
        u = index[self.owner]
        return self.c[:, u] + self.r[:, u] * (self.z - self.c[0, u])


def _fit(a, kind, lam):
    # Kernel interpolation with an affine trend. Estimate choice of
    # smoothness by deleting an entire guide, not a single control point.
    src = a.p[0]
    p = a.p
    scale = a.scale
    s = (src - src.mean()) / scale
    delta = (a.z - src.mean()) / scale
    X = np.column_stack((np.ones(len(s)), s.real, s.imag))
    Z = np.column_stack((np.ones(len(delta)), delta.real, delta.imag))
    # A straight initial set cannot constrain the transverse affine term.
    # In that case a global similarity sets the null-space action.
    _, singular, basis = np.linalg.svd(X, full_matrices=False)
    keep = singular > singular[0] * 1.0e-5
    prior = 0.0
    if not keep.all():
        X = X @ basis[keep].T
        Z = Z @ basis[keep].T
        unit = (p @ s.conj()) / np.maximum(np.vdot(s, s).real, 1.0e-12)
        prior = unit[:, None] * delta
        p = p - unit[:, None] * s
    dim = X.shape[1]

    def gram(d):
        if kind == 1:
            return -d
        if kind == 2:
            return (d * d) * np.log(d + 1.0e-20)
        if kind == 3:
            return d**3
        d = d * (-kind)
        return (1 + d * (1 + d / 3)) * np.exp(-d)

    D = abs(s[:, None] - s)
    K = gram(D) + np.eye(len(s)) * lam
    mat = np.block([[K, X], [X.T, np.zeros((dim, dim))]])
    inv = np.linalg.inv(mat)
    weights = inv[:, : len(src)] @ p.T
    idx = np.r_[0, np.cumsum(a.sizes)]
    errors = []
    for i, j in zip(idx, idx[1:]):
        A = inv[i:j, i:j]
        r = np.linalg.solve(A + 1.0e-9 * np.eye(j - i), weights[i:j])
        errors.append(np.mean(abs(r)))
    F = gram(abs(delta[:, None] - s))
    pred = prior + (F @ weights[:-dim] + Z @ weights[-dim:]).T
    return pred, np.array(errors)


def globalfit(a):
    models = [(1, 0.0004), (2, 0.0006), (3, 0.0003), (-1.35, 0.00001), (-3, 0.0005)]
    candidates, errors = zip(*[_fit(a, *m) for m in models])
    E = np.asarray(errors)
    log = np.log(E + 0.08)
    risk = 0.67 * log.mean(1) + 0.33 * np.log(E.mean(1) + 0.08)
    prob = np.exp(-8 * (risk - risk.min())) * np.array([0.6, 1.4, 1.0, 0.85, 0.7])
    prob /= prob.sum()
    mean = sum(w * p for w, p in zip(prob, candidates))
    return mean


def relation(a):
    # For every guide pair compare the closest material points across time.
    count = len(a.ids)
    i, j = np.triu_indices(count, 1)
    arg = np.argmin(a.closest[a.active][:, j].T + 1.0e6 * (a.g[None, :] != i[:, None]), axis=1)
    d = abs(a.p[0, arg, None] - a.p[0]) + 1.0e6 * (a.g[None, :] != j[:, None])
    other = d.argmin(1)
    diff = a.p[:, arg] - a.p[:, other]
    gap = abs(diff[0])
    strain = np.sqrt(np.mean((abs(diff) - gap) ** 2, axis=0)) / (gap + a.scale * 0.09)
    stretch = a.depart[i, j] + a.depart[j, i]
    clash = 0.65 * strain + 0.16 * stretch + 0.11 * a.rotgap[i, j]
    dist = np.zeros((count, count))
    dist[i, j] = clash
    dist[j, i] = clash
    pure = (a.dev**0.5 / a.length[a.ids]) < 0.0002
    link = (dist < 0.0005) & pure[:, None] & pure[None, :]
    geom = connected_components(link, directed=False)[1]
    return dist, pure, geom


def affiliation(a, clash):
    # Material evidence in frame zero combines stroke centroids,
    # path support and similarities of local brush marks.
    scale = a.scale
    wh = np.exp(-4 * a.dwidth)
    agree = np.exp(-0.9 * a.dlen - 0.8 * a.dbend - 1.7 * a.dwidth)
    alike = np.exp(-1.4 * a.first - 0.8 * a.axisgap)
    style = 0.35 * wh + 0.4 * agree + 0.25 * alike + 1.45 * agree * alike
    base = (0.43 * a.a + 0.36 * a.avg + 0.14 * a.dc + 0.07 * a.least) / scale
    d = base / (1 + 0.26 * style)
    # A matching pair of guides also supports material between the two.
    left, right = np.where(np.triu((clash < 0.45) & (a.a[a.ids] < 2.35 * scale), 1))
    c = a.center
    for i, j in zip(left, right):
        v = a.c[0, j] - a.c[0, i]
        if abs(v) < 1.0e-9:
            continue
        x = (c - a.c[0, i]) / v
        proj = x.real.clip(0, 1)
        gap = abs(x - proj) * abs(v) / scale
        bridge = np.hypot(gap, 0.13 * abs(v) / scale + 0.52 * clash[i, j])
        orient = np.exp(-abs(a.axis - v * v / max(abs(v) ** 2, 1.0e-9)))
        bridge = bridge / (1 + 0.24 * orient + 0.08 * (style[:, i] + style[:, j]))
        d[:, i] = np.minimum(d[:, i], bridge + 0.18 * proj)
        d[:, j] = np.minimum(d[:, j], bridge + 0.18 * (1 - proj))
    return d, base


def stylemap(a, clash):
    # Compare local motion variation on guide pairs that support competing
    # notions of neighborhood. Infer orientation and style relevance only
    # when supported by correspondences.
    core = (0.58 * a.a + 0.42 * a.avg) / a.scale
    length = np.minimum(1.0, a.dlen) + 0.55 * a.dbend
    width = np.minimum(1.0, 2 * a.dwidth)
    shape = 0.46 * a.axisgap + 0.54 * a.first
    spaces = [
        core,
        0.32 * a.a / a.scale + 0.68 * a.avg / a.scale,
        core + 0.23 * shape,
        core + 0.70 * shape,
        core + 1.6 * shape,
        core + 0.68 * a.axisgap,
        core + 1.8 * a.axisgap,
        core + 0.9 * a.first,
        core + 3 * a.first,
        core + 4 * a.axisgap,
        core + 4 * shape,
        core + 0.45 * length,
        core + 0.72 * width,
        core + 0.39 * (length + width + shape),
        core + 0.6 * (length + width + shape) + 0.35 * (a.dbend > 0.1),
    ]
    M = np.asarray(spaces)
    D = M[:, a.ids, :].copy()
    D[:, np.arange(len(a.ids)), np.arange(len(a.ids))] = 1.0e4
    # Compare predictable error, adjusted for chance similarity.
    w = (D + 0.15) ** -8
    w /= w.sum(-1, keepdims=True)
    error = np.minimum(1.0, clash)
    loss = np.sum(w * error, axis=2)
    scores = 0.64 * np.log(loss.mean(1) + 0.055) + 0.36 * np.mean(np.log(loss + 0.08), axis=1)
    prior = np.array(
        [1.0, 0.7, 0.8, 0.55, 0.20, 0.55, 0.20, 0.35, 0.095, 0.085, 0.075, 0.35, 0.35, 0.55, 0.25]
    )
    prob = prior * np.exp(np.minimum(9, np.sqrt(len(a.ids)) * 2) * (scores.min() - scores))
    prob /= prob.sum()
    # Rescale distances to preserve the local sampling density.
    dist = np.einsum("k,kij->ij", prob, M)
    factor = np.median(np.partition(dist[a.ids], 1, axis=1)[:, 1])
    return dist / np.maximum(0.5, factor), prob


def region(a, clash, geom, style, score, th=0.405):
    # Connected neighborhoods in motion space are distinct sheets. Use a
    # covariance ellipse to resolve a pair of crossing elongated regions.
    adj = (clash < th) & (a.a[a.ids] < 2.6 * a.scale)
    adj |= geom[:, None] == geom[None, :]
    count, region = connected_components(adj, directed=False)
    if count == 1:
        return score, 0.0
    n = np.bincount(region)
    fit = np.zeros((len(a.n), count))
    evidence = np.zeros_like(fit)
    slender = []
    for i in range(count):
        member = np.flatnonzero(region == i)
        pts = a.p[0, np.isin(a.g, member)]
        center = pts.mean()
        local = np.column_stack(((pts - center).real, (pts - center).imag))
        cov = local.T @ local / len(local)
        cov += np.eye(2) * (0.10 * a.scale) ** 2
        lam = np.linalg.eigvalsh(cov)
        slender.append((1.0 - lam[0] / lam[1]) ** 3)
        Y = np.column_stack(((a.z - center).real, (a.z - center).imag))
        metric = np.linalg.solve(cov, Y.T).T
        fit[:, i] = np.sqrt(np.add.reduceat((metric * Y).sum(1), a.o[:-1]) / a.n)
        evidence[:, i] = np.sum((style[:, member] + 0.1) ** -5, axis=1) ** (-0.2)
    # Avoid penalizing a small component too heavily just because it
    # is represented by one observation.
    fit = np.minimum(5.0, fit)
    gain = 0.13 * np.minimum(1.0, n / 4.0)
    strength = np.average(slender, weights=n) * np.clip((np.partition(n, -2)[-2] - 2) / 3.0, 0.0, 1.0)
    cost = evidence * (1 - 0.45 * strength) + 0.095 * fit + (gain + 0.35 * strength) * (fit - 1.4)
    posterior = np.exp(-6.5 * (cost - cost.min(1, keepdims=True)))
    posterior /= posterior.sum(1, keepdims=True)
    shaped = score * (np.maximum(posterior[:, region], 0.003) ** (-0.34 - 0.31 * strength))
    confidence = (np.partition(n, -2)[-2] / max(2, 0.18 * len(region))).clip(0.05, 1.0)
    return shaped, confidence


def localfit(a, clash, score, threshold=0.21):
    z = a.z
    # Each anchor predicts a compact deformation around its own rigid
    # continuation. High relative motion reduces the data precision of a
    # neighboring guide without penalizing the anchor itself.

    dist = a.a[a.ids] / a.scale
    near = np.argsort(dist + 0.65 * np.minimum(clash, 2.0), axis=1)[:, :10]
    take = np.argsort(score, axis=1)[:, :4]
    rank = 1 / (0.11 + score) ** 5.5
    rank *= score <= np.take_along_axis(score, take[:, -1:], axis=1)
    rank /= rank.sum(1, keepdims=True)
    result = np.zeros_like(z[None, :] * a.p[:, :1])
    for j, group in enumerate(near):
        owned = np.flatnonzero(rank[:, j] > 0)
        if not len(owned):
            continue
        target = np.flatnonzero(rank[a.owner, j] > 0)
        col = np.flatnonzero(np.isin(a.g, group))
        src = a.p[0, col]
        dst = z[target]

        # Matérn 3/2, with distance measured in typical guide spacings.
        def covariance(x):
            u = 1.65 * x / a.scale
            return (1 + u) * np.exp(-u)

        base = a.c[:, j, None] + a.r[:, j, None] * (dst - a.c[0, j])
        residual = a.p[:, col] - a.c[:, j, None] - a.r[:, j, None] * (src - a.c[0, j])
        G = covariance(abs(src[:, None] - src))
        penalty = 0.02 * (clash[j, a.g[col]] / threshold) ** 6
        G.flat[:: len(G) + 1] += penalty + 0.00002
        X = covariance(abs(dst[:, None] - src))
        result[:, target] += (base + (X @ np.linalg.solve(G, residual.T)).T) * rank[a.owner[target], j]
    return result


def combo(a):
    conflict, pure, cluster = relation(a)
    score, dist = affiliation(a, conflict)
    matched, prob = stylemap(a, conflict)
    split, conflict_scale = region(a, conflict, cluster, matched, score)
    factor = np.clip((prob[2:].sum() - 0.53) * 1.7, 0, 1)
    score = (split * 0.7 + score * 0.3) ** (1 - 0.7 * factor) * matched ** (0.7 * factor)
    m = pure.mean()
    cls = np.bincount(cluster)[cluster]

    # Estimate degree of discontinuity from nearest different tracks.
    rel = np.where(a.a[a.ids] > 0.0001, conflict, 0.0)
    steep = (rel > 0.55) & (a.least[a.ids] < 0.8 * a.scale)
    risk = np.clip(1.7 * steep.any(1).mean(), 0, 1)
    risk = max(risk, conflict_scale)
    risk = 1.0 - (1.0 - risk) ** 1.5
    hard = m**1.6
    globalpred = globalfit(a)
    loc = localfit(a, conflict, score)
    dist2 = score * 0.83 + dist * 0.17
    weights = (dist2 + 0.07) ** -5
    weights /= weights.sum(1, keepdims=True)
    lik = weights @ ((cluster[:, None] == cluster[None, :]) * pure)
    win = lik.argmax(1)
    certainty = lik.max(1)
    # Guide groups that occupy more than one location and stay exactly
    # congruent give reliable support for a hidden rigid patch.
    rigid = a.carry(win)
    strength = 0.085 + 0.93 * risk + 0.12 * m
    sparse = np.clip(strength, 0.04, 0.997)
    blend = loc * sparse + globalpred * (1 - sparse)
    conf = np.clip((certainty - 0.53) / 0.40, 0, 1) ** 1.15
    conf *= np.where(cls[win] > 1, 0.9, 0.35) * np.minimum(1.0, m + 0.25 * risk)
    conf = conf + (1 - conf) * np.minimum(1.0, hard**4) * np.minimum(1.0, 1.5 * certainty)
    final = blend + (rigid - blend) * conf[a.owner]
    return final


def finish(a, cur):
    # Guide strain sets local limits. In case of a poorly constrained
    # derivative at a crossing, prefer the stroke's fitted rotation.
    o = a.o
    n = a.n
    start = o[:-1]
    t = np.arange(len(a.z) - 1)
    t = t[a.owner[t] == a.owner[t + 1]]
    own = a.owner[t]
    u = a.z[t + 1] - a.z[t]
    g = np.flatnonzero(a.active[t])
    x = cur[:, t + 1] - cur[:, t]
    mag = abs(x)
    gi = np.searchsorted(np.flatnonzero(a.active), t[g])
    dr = abs(a.p[:, gi + 1] - a.p[:, gi])
    ratio = np.log(np.maximum(dr / abs(u[g]), 0.01))
    power = np.add.reduceat(ratio**2, np.r_[0, (a.sizes[:-1] - 1).cumsum()], axis=1) / (a.sizes - 1)
    weights = (a.avg + a.scale * 0.18) ** -3
    weights /= weights.sum(1, keepdims=True)
    field = np.sqrt(power @ weights.T)
    over = np.minimum(0.86, 0.19 + 1.9 * field)
    floor = abs(u) * np.exp(-over[:, own])
    ceiling = abs(u) * np.exp(over[:, own])
    desired = np.maximum(0.750001, np.clip(mag, floor, ceiling))
    rot = np.add.reduceat(
        (cur - np.add.reduceat(cur, start, axis=1)[:, a.owner] / n[a.owner]) * a.ref.conj(),
        start,
        axis=1,
    )
    fit = np.exp(1j * np.angle(rot))[:, own] * u
    severe = np.maximum(0.0, 1 - mag / (0.70 * abs(u))) ** 2
    y = desired * np.exp(1j * np.angle(x + severe * fit))
    delta = np.zeros_like(cur)
    delta[:, t + 1] = y - x
    D = np.cumsum(delta, axis=1)
    cur = cur + D - (np.add.reduceat(D, start, axis=1) / n)[:, a.owner]
    # Return raw geometry. Let the artist or drawing host decide about the paper edge.
    return cur


def predict(xy, width, offsets, guides, tracks):
    """Recover paths from sparse guides. Width here is structural span, never brush size."""
    a = Bundle(
        np.asarray(xy, dtype=float),
        np.asarray(width, dtype=float),
        offsets,
        guides,
        np.asarray(tracks, dtype=float),
    )
    field = combo(a)
    field[:, a.active] = a.p
    cur = finish(a, field)
    result = np.stack((cur.real, cur.imag), axis=2)
    result[:, a.active] = tracks
    result[0] = xy
    return result
