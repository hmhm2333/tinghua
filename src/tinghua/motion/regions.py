"""Independent label-blind material transfer for a pair of region maps.

Coordinates are complex numbers (x + iy). Global pose maps b into a,
while the discrete assignment is many to one, with an explicit unknown.
"""

import cv2 as cv
import numpy as np
from scipy.ndimage import find_objects


def _sample(mask, n):
    y, x = np.nonzero(mask)
    if len(y) > n:
        pick = ((np.arange(n) + 0.5) * (len(y) / n)).astype(int)
        x, y = x[pick], y[pick]
    return x + 1j * y


def _edge(im):
    m = np.zeros_like(im, bool)
    m[1:] |= im[1:] != im[:-1]
    m[:, 1:] |= im[:, 1:] != im[:, :-1]
    m[:-1] |= im[1:] != im[:-1]
    m[:, :-1] |= im[:, 1:] != im[:, :-1]
    return m & (im > 0)


def _center(im):
    y, x = np.nonzero(im)
    return x.mean() + 1j * y.mean(), np.sqrt(x.var() + y.var() + 1.0)


def _lookup(z, im):
    y = np.rint(z.imag).astype(np.int32)
    x = np.rint(z.real).astype(np.int32)
    ok = (x >= 0) & (x < im.shape[1]) & (y >= 0) & (y < im.shape[0])
    return np.where(ok, im[y.clip(0, im.shape[0] - 1), x.clip(0, im.shape[1] - 1)], 0)


def _guide(mask, s):
    # Distance transform with nearest-source IDs for inexpensive symmetric ICP.
    yy, xx = np.nonzero(mask)
    if not yy.size:
        return None
    d, l = cv.distanceTransformWithLabels(
        (~mask).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(l.max() + 1, complex)
    lookup[l[yy, xx]] = xx + 1j * yy
    sigma = 0.048 * s + 1.0
    return (1 / (1 + (d / sigma) ** 2), lookup[l], _sample(mask, 1450))


def _visual(im, s):
    inside = im > 0
    outer = _edge(inside)
    boundary = _edge(im)
    inner = boundary & ~outer

    def df(m):
        return cv.distanceTransform(m.astype(np.uint8), cv.DIST_L2, 5)

    # A signed silhouette channel with dark valleys on internal seams.
    light = (
        100
        + 87 * np.tanh((df(inside) - df(~inside)) / (0.11 * s + 2))
        + 62 * np.tanh(df(~boundary) / (0.05 * s + 1.5)) * inside
    )
    return (
        [_guide(outer, s), _guide(inner, s)],
        _sample(inside, 1100),
        inside,
        np.uint8(light.clip(0, 255)),
    )


def _regions(im):
    # Rows: area, anisotropy, occupancy, thickness, compactness, shape
    # harmonics. The moment magnitudes are invariant to a common rotation.
    centres = []
    axes = []
    rows = []
    for yx in find_objects(im):
        y, x = yx
        idx = len(centres) + 1
        reg = np.uint8(im[yx] == idx)
        yy, xx = np.nonzero(reg)
        c = xx.mean() + 1j * yy.mean()
        centres.append(c + x.start + 1j * y.start)
        z = xx + 1j * yy - c
        area = z.size
        cov = (z * z).mean()
        energy = (z.real * z.real + z.imag * z.imag).mean() + 1 / 6
        ecc = abs(cov) / energy
        axes.append(cov / energy)
        contours, _ = cv.findContours(reg, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv.arcLength(t, True) for t in contours) + np.pi
        points = np.concatenate(contours)
        hull = cv.convexHull(points)
        convex = cv.contourArea(hull) + cv.arcLength(hull, True) / 2 + 1.0
        # Central harmonic magnitudes, evaluated on normalized complex radii.
        z = z / np.sqrt(energy)
        z2 = z * z
        rows.append(
            [
                area,
                np.arctanh(ecc),
                min(area / convex, 1.0),
                2 * area / perimeter,
                np.log(perimeter / np.sqrt(area)),
                abs((z2 * z).mean()),
                np.log1p(abs((z2 * z2).mean())),
                abs((z2 * np.conj(z)).mean()),
            ]
        )
    return np.array(centres), np.array(axes), np.array(rows)


def _initial(regionA, regionB, ca, cb, scale, sa):
    # Stable fragment anchors can supply a pose even when an unrelated
    # object enters the field or hides a large fraction of the silhouette.
    a, aa, fa = regionA
    b, bb, fb = regionB
    ia = np.argsort(-fa[:, 0])[:24]
    ib = np.argsort(-fb[:, 0])[:24]
    ta = fa[ia]
    tb = fb[ib]
    residual = abs(tb[:, None, 1:] - ta[None, :, 1:])
    e = (residual * np.array([1.5, 3.0, 0.0, 2.0, 0.8, 0.8, 1.0])).sum(axis=2)
    rat = np.sqrt(ta[None, :, 0] / tb[:, None, 0])
    e += 1.6 * abs(np.log(rat / scale))
    e += 0.35 * abs((b[ib, None] - cb) * scale - (a[None, ia] - ca)) / (sa + 1)
    e += 0.10 * (np.arange(len(ib))[:, None] + np.arange(len(ia)))
    ii, jj = np.unravel_index(np.argsort(e.ravel())[:14], e.shape)
    candidates = []
    for i, j in zip(ii, jj):
        x, y = ib[i], ia[j]
        if abs(aa[y] * bb[x]) > 0.045 and 0.47 < rat[i, j] / scale < 2.1:
            z = rat[i, j] * np.exp(0.5j * np.angle(aa[y] * np.conj(bb[x])))
            for f in (z, -z):
                candidates.append((f, a[y] - f * b[x]))
        for k, l in zip(ii, jj):
            if i >= k or j == l:
                continue
            d = b[x] - b[ib[k]]
            if abs(d) * scale < sa * 0.4:
                continue
            f = (a[y] - a[ia[l]]) / d
            if 0.64 < abs(f) / scale < 1.56:
                candidates.append((f, a[y] - f * b[x]))
    return candidates


def _register(A, B, regA, regB, ca, cb, sa, sb):
    scale = sa / sb
    probes = [(a, b, w) for a, b, w in zip(A[0], B[0], (0.46, 0.22)) if a and b]
    norm = sum(w for _, _, w in probes)

    def score(f, t):
        val = 0.0
        for a, b, w in probes:
            val += w * (_lookup(f * b[2] + t, a[0]).mean() + _lookup((a[2] - t) / f, b[0]).mean()) * 0.5
        val += 0.16 * (_lookup(f * B[1] + t, A[2]).mean() + _lookup((A[1] - t) / f, B[2]).mean())
        angle = abs(np.angle(f))
        return val / (norm + 0.32) - 0.085 * min(angle, 1.8) - 0.036 * abs(np.log(abs(f)))

    # Sweep a full turn, independently of PCA sign. Refine only distinct peaks.
    options = [(1 + 0j, 0j)]
    for i in range(-36, 36):
        f = scale * np.exp(1j * i * np.pi / 36)
        options.append((f, ca - f * cb))
    for i in range(-5, 6):
        for r in (0.81, 1.24):
            f = scale * r * np.exp(1j * i * 0.11)
            options.append((f, ca - f * cb))
    options.extend(_initial(regA, regB, ca, cb, scale, sa))
    ranked = sorted(((score(f, t), f, t) for f, t in options), key=lambda x: -x[0])
    selected = []
    for _, f, t in ranked:
        if all(abs(f - g) * sb + abs((f - g) * cb + t - u) > 0.19 * sa for g, u in selected):
            selected.append((f, t))
        if len(selected) >= 6:
            break
    best = ranked[0]
    for f, t in selected:
        for step in range(22):
            xs = []
            ys = []
            ws = []
            band = (0.145 if step < 6 else 0.062 if step < 13 else 0.022) * sa + 1.4
            for a, b, w in probes:
                for x, y in [(b[2], _lookup(f * b[2] + t, a[1])), (_lookup((a[2] - t) / f, b[1]), a[2])]:
                    weights = w / len(x) / (1 + (abs(f * x + t - y) / band) ** 2)
                    xs.append(x)
                    ys.append(y)
                    ws.append(weights * ((x != 0) & (y != 0)))
            if not xs:
                break
            x, y, w = map(np.concatenate, (xs, ys, ws))
            if w.sum() < 0.0001:
                break
            w /= w.sum()
            cx = w @ x
            cy = w @ y
            z = np.sum(w * np.conj(x - cx) * (y - cy)) / max(1e-9, np.sum(w * abs(x - cx) ** 2))
            if not 0.4 * scale < abs(z) < 2.5 * scale:
                break
            move = z - f
            f = f + move * 1.6
            t = t + 1.6 * (cy - z * cx - t)
            if step in (5, 12, 21):
                rank = score(f, t)
                if rank > best[0]:
                    best = rank, f, t
    return best[1:]


def _joint(x, y, n, m):
    mask = (x > 0) & (y > 0)
    return (
        np.bincount((x[mask].astype(np.int64) - 1) * m + y[mask] - 1, minlength=n * m)
        .reshape(n, m)
        .astype(float)
    )


def _adj(im, n):
    # Direct boundary contacts, backed by weak contacts across a narrow break.
    co = np.zeros((n, n), float)
    for gap, w in ((1, 1.0), (5, 0.07)):
        for x, y in [(im[gap:], im[:-gap]), (im[:, gap:], im[:, :-gap])]:
            keep = (x != y) & (x != 0) & (y != 0)
            co += w * _joint(x[keep], y[keep], n, n)
    co += co.T.copy()
    return co


def _flows(light_b, light_a):
    flow = cv.DISOpticalFlow.create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(1)
    flow.setVariationalRefinementIterations(3)
    return flow.calc(light_b, light_a, None)


def _maps(a, b, A, B, f, t):
    # Use both directions of the local deformation, keeping a separate
    # global rigid vote to protect thin parts swept away by optical flow.
    y, x = np.indices(b.shape, dtype=np.float32)
    z = x + 1j * y
    coords = f * z + t
    motion = cv.remap(
        A[-1],
        coords.real.astype("f"),
        coords.imag.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=13,
    )
    first = _lookup(coords, a)
    fb = _flows(B[-1], motion)
    fa = _flows(motion, B[-1])
    moving = _lookup(coords + f * (fb[:, :, 0] + 1j * fb[:, :, 1]), a)
    back = _lookup(z + (fa[:, :, 0] + 1j * fa[:, :, 1]), b)
    return first, moving, back, fb


def _bridges(im, adj, scene_scale):
    """Estimate whether a strip resumes behind a gap or shared occluder.

    Each component contributes two terminal sections. The centroid of an
    end cap and the next longitudinal slice give a local tangent, including
    on moderately curved parts. Only exits with an observable direction
    can endorse a continuation, but a partner may be a very small fleck.
    """
    terminals = []
    for i, (yy, xx) in enumerate(find_objects(im)):
        y, x = np.nonzero(im[yy, xx] == i + 1)
        p = x + xx.start + 1j * (y + yy.start)
        c = p.mean()
        if len(p) < 4:
            terminals.extend([(c, 0j, 1.0, 0.0)] * 2)
            continue
        h = p - c
        ax = (h * h).mean()
        ratio = abs(ax) / (np.mean(abs(h) ** 2) + 0.16)
        axis = np.exp(0.5j * np.angle(ax))
        r = (h * np.conj(axis)).real
        span = np.ptp(r) + 1.0
        width = len(p) / span
        reliability = np.clip((ratio - 0.25) / 0.56, 0, 1)
        for sign in (-1, 1):
            z = r * sign
            z = z.max() - z
            reach = min(0.42 * span, max(6.0, 1.15 * width))
            q = p[z < 0.38 * reach].mean()
            nextrow = p[(z >= 0.38 * reach) & (z <= 1.22 * reach)]
            v = q - nextrow.mean() if len(nextrow) else axis * sign
            v = v / max(abs(v), 1.0e-8)
            sub = p[z <= reach]
            w = min(width * 1.35, len(sub) / (reach + 0.5))
            terminals.append((q, v, max(1.0, w), reliability))
    a, d, th, re = map(np.asarray, zip(*terminals))
    diff = a[None, :] - a[:, None]
    length = np.maximum(0.01, abs(diff))
    ray = diff / length
    cos = (np.conj(d[:, None]) * ray).real
    angle = (1 - cos) * re[:, None]
    sin = (np.conj(d[:, None]) * ray).imag
    # Near a smooth curved connection, endpoint directions straddle the
    # chord with approximately opposite errors in their local coordinates.
    curv = (sin + sin.T) ** 2 * re[:, None] * re[None, :]
    mismatch = abs(np.log(th[:, None] / th[None, :]))
    width = 0.5 * (th[:, None] + th[None, :])
    link = np.exp(
        -4.5 * (angle + angle.T)
        - 1.2 * curv
        - mismatch * (0.36 + 0.65 * re[:, None] * re[None, :])
        - 0.55 * (length / (0.10 * scene_scale + 1.9 * width + 1.0)) ** 2
    )
    link *= np.maximum(re[:, None], re[None, :])
    n = len(adj)
    co = (adj > 0).astype(float)
    shared = (co @ co.T) > 0
    q = link.reshape(n, 2, n, 2).max(axis=(1, 3))
    q *= (0.78 + 0.22 * shared) * (adj < 0.5)
    np.fill_diagonal(q, 0.0)
    # Limit the evidence carried by a junction with several plausible exits.
    return q / np.maximum(1.0, q.sum(axis=1, keepdims=True))


def _enclosed(im, n):
    """Fraction of a region's 4-boundary facing a single foreground neighbour."""
    padded = np.pad(im, 1)
    contacts = np.zeros((n, n + 1))
    for v, w in [(padded[1:], padded[:-1]), (padded[:, 1:], padded[:, :-1])]:
        mask = v != w
        labels = (n + 1) * v[mask].astype(np.int64) + w[mask]
        tab = np.bincount(labels, minlength=(n + 1) ** 2).reshape(n + 1, n + 1)
        contacts += (tab + tab.T)[1:]
    return contacts[:, 1:] / np.maximum(1.0, contacts.sum(axis=1, keepdims=True))


def _near(a, b, flow, f, t, ra, rb, s):
    # Symmetric soft intersection. Sample within each label, retaining
    # subpixel components. Distances are measured to actual occupied pixels.
    def one(dst, src, z, w, f0, t0, scale):
        n, m = int(src.max()), int(dst.max())
        locations = find_objects(src)
        pts = []
        tags = []
        for i, (y, x) in enumerate(locations):
            u = _sample(src[y, x] == i + 1, 105) + x.start + 1j * y.start
            pts.append(u)
            tags.extend([i] * len(u))
        pts = np.concatenate(pts)
        if z is not None:
            delta = z[pts.imag.astype(int), pts.real.astype(int)]
            pts += 0.68 * (delta[:, 0] + 1j * delta[:, 1])
        pos = pts * f0 + t0
        tags = np.array(tags)
        norm = np.bincount(tags)
        out = np.zeros((n, m))
        for j, (y, x) in enumerate(find_objects(dst)):
            band = 0.075 * scale + 2.0 + 0.17 * w[j]
            pad = int(2.8 * band) + 1
            ok = (
                (pos.real > x.start - pad)
                & (pos.real < x.stop + pad)
                & (pos.imag > y.start - pad)
                & (pos.imag < y.stop + pad)
            )
            if not ok.any():
                continue
            local = np.pad(np.uint8(dst[y, x] != j + 1), pad + 2, constant_values=1)
            field = cv.distanceTransform(local, cv.DIST_L2, 3)
            q = pos[ok] + (pad + 2 - x.start) + 1j * (pad + 2 - y.start)
            d = field[np.rint(q.imag).astype(int), np.rint(q.real).astype(int)]
            out[:, j] = np.bincount(tags[ok], weights=np.exp(-0.5 * (d / band) ** 2), minlength=n) / norm
        return out

    left = one(a, b, flow, ra[2][:, 3], f, t, s)
    right = one(b, a, None, rb[2][:, 3], 1 / f, -t / f, s / abs(f)).T
    return left, right


def _reason(a, b, regA, regB, f, t, s, maps):
    g, fw, bw, flow = maps
    x1, u1, v1 = regA
    x2, u2, v2 = regB
    m, n = len(x1), len(x2)
    scale = abs(f)
    area1 = v1[None, :, 0] / scale**2
    area2 = v2[:, None, 0]
    radius1 = np.sqrt(area1)
    radius2 = np.sqrt(area2)
    large = np.maximum(area1, area2)
    small = np.minimum(area1, area2)
    ratio = small / large
    da = abs(np.log(ratio))
    dw = abs(np.log(v1[None, :, 3] / (v2[:, None, 3] * scale)))
    # Complex anisotropy includes principal axis modulo pi.
    ori = abs(u1[None, :] - u2[:, None] * (f / scale) ** 2)
    d = abs(v2[:, None, :] - v1[None, :, :])
    gap = abs(x1[None, :] - (f * x2[:, None] + t)) / scale
    norm = s / scale
    loc = gap / (0.085 * norm + 3 + 0.35 * (radius1 + radius2))
    locality = np.exp(-0.72 * loc)
    coarse = np.exp(-0.5 * (gap / (0.37 * norm + 3 + 0.38 * (radius1 + radius2))) ** 2)
    # Small components have large quantization errors in normalized shape.
    certainty = np.sqrt(small / (small + 28))
    delta = (
        0.42 * d[:, :, 1]
        + 0.9 * d[:, :, 2]
        + 0.85 * d[:, :, 4]
        + 0.42 * d[:, :, 5]
        + 0.46 * d[:, :, 6]
        + 0.5 * d[:, :, 7]
        + 0.52 * ori
    )
    shape = np.exp(-(0.67 * da + 0.61 * dw + certainty * delta))
    compatible = np.exp(-0.72 * dw - 0.45 * ori - 0.09 * da)
    soft1, soft2 = _near(a, b, flow, f, t, regA, regB, s)
    soft = np.maximum(soft1, soft2)
    near = (soft1 + soft2) * 0.5
    # Coverage of smaller part accommodates one-sided visibility. Cap
    # expansion under a local warp so it cannot manufacture a full match.
    common = 0.22 * g + 0.30 * fw + 0.24 * bw + 0.24 * np.maximum(g, np.minimum(fw, bw))
    common = np.minimum(common, small)
    coverage = common / small
    dice = 2 * common / (area1 + area2)
    whole = (
        0.38 * dice
        + 0.22 * near
        + 0.28 * shape * (0.26 + 0.74 * coarse)
        + 0.12 * locality * (0.5 + 0.5 * compatible)
    )
    part = 0.37 * coverage + 0.28 * soft + 0.12 * near + 0.14 * compatible + 0.09 * locality
    fragment_weight = 0.91 - 0.065 * np.minimum(da, 4)
    # Penalize extremely dissimilar thickness if the only support comes
    # from a tiny mark contained in a much larger surrounding field.
    part *= fragment_weight * (0.76 + 0.24 * compatible)
    base = 0.63 * np.maximum(whole, part) + 0.37 * (whole * 0.66 + part * 0.34)
    # Neighbourhood reinforcement. A component is not its own neighbour,
    # so a lost inset is discouraged from inheriting the surrounding face.
    adj1 = _adj(a, m)
    adj2 = _adj(b, n)

    def normrows(ad):
        return ad / np.maximum(1.0e-8, ad.sum(axis=1, keepdims=True))

    n1, n2 = normrows(adj1), normrows(adj2)
    c1, c2 = np.minimum(1.0, adj1 / 2), np.minimum(1.0, adj2 / 2)
    continuation_a = _bridges(a, adj1, s)
    continuation_b = _bridges(b, adj2, norm)
    surrounding = _enclosed(b, n)
    inset = np.clip((surrounding - 0.78) / 0.2, 0, 1)
    score = base.copy()
    for _ in range(4):
        # A soft mutual preference, with a null hypothesis for poor matches.
        vote = np.exp((score - np.maximum(0.29, score.max(axis=1, keepdims=True))) / 0.054)
        p = vote / np.maximum(1.0, vote.sum(axis=1, keepdims=True))
        vote = np.exp((score - np.maximum(0.29, score.max(axis=0, keepdims=True))) / 0.054)
        rev = vote / np.maximum(1.0, vote.sum(axis=0, keepdims=True))
        adj_f = n2 @ p @ c1.T
        adj_r = c2 @ rev @ n1.T
        con_f = n2 @ p
        con_r = rev @ n1.T
        # Suppress assigning another intact region to an already explained
        # source, unless one side covers only a fragment of the other.
        best = np.max(score, axis=0, keepdims=True)
        busy = np.clip((best - score) / 0.27, 0, 1) * np.clip((best - 0.38) / 0.32, 0, 1)
        prior = (
            0.075 * adj_f
            + 0.049 * adj_r
            - 0.098 * con_f
            - 0.072 * con_r
            - 0.11 * busy * (0.4 + 0.6 * ratio)
        )
        # One-sided bridges support fragments that have little direct
        # overlap. A strongly enclosed face inside a matched host must not
        # inherit the host's own identity.
        chain = continuation_b @ p
        chain += 0.53 * (chain @ continuation_a.T)
        chain += 0.44 * p @ continuation_a.T
        parent = inset @ p
        relation = parent @ c1.T
        prior += 0.27 * np.minimum(1.0, chain) - 0.23 * parent + 0.055 * relation
        prior += 0.035 * adj_f * compatible - 0.035 * con_f
        score = base + prior
    best = score.argmax(axis=1)
    i = np.arange(n)
    answer = best + 1
    confidence = score[i, best]
    # Require support from overlap, nearby geometry or a convincing
    # specific shape match. No cross-frame material metadata is assumed.
    support = np.clip(adj_f[i, best] + 0.45 * adj_r[i, best] + chain[i, best], 0.0, 1.0)
    uncertain = (confidence < 0.235 - 0.11 * support) | (
        (confidence < 0.32 - 0.14 * support)
        & (coverage[i, best] < 0.07)
        & (near[i, best] < 0.25)
        & (shape[i, best] < 0.52)
    )
    unknown_inset = (parent.sum(axis=1) > 0.75) & (relation[i, best] < 0.05) & (confidence < 0.36)
    uncertain |= unknown_inset
    answer[uncertain] = 0
    return np.r_[0, answer].astype(np.int32)


def _major(im, budget):
    # Canonical spatial ordering breaks ties independently of the IDs.
    # Cap the dense graphs only; every label enters the sparse vote.
    area = np.bincount(im.ravel())
    first = np.full(len(area), im.size, np.int32)
    np.minimum.at(first, im.ravel(), np.arange(im.size, dtype=np.int32))
    keep = 1 + np.lexsort((first[1:], -area[1:]))[:budget]
    remap = np.zeros(len(area), np.int32)
    remap[keep] = np.arange(1, len(keep) + 1)
    return np.r_[0, keep], remap


def _sparse(a, b, first, moving, back, scale):
    m = int(a.max()) + 1
    keys = []
    weights = []
    for left, right, w in [(first, b, 0.36), (moving, b, 0.39), (first, back, 0.25)]:
        valid = (left > 0) & (right > 0)
        keys.append(right[valid].astype(np.int64) * m + left[valid])
        weights.append(np.full(len(keys[-1]), w))
    edge, idx = np.unique(np.concatenate(keys), return_inverse=True)
    u, v = divmod(edge, m)
    overlap = np.bincount(idx, weights=np.concatenate(weights))
    area_b = np.bincount(b.ravel())
    area_a = np.bincount(a.ravel()) / scale**2
    score = overlap / np.sqrt(area_b[u] * area_a[v])
    score += 0.5 * np.minimum(1.0, overlap / area_b[u])
    # Resolve equal votes by first source occurrence.
    firstpos = np.full(m, a.size, np.int32)
    np.minimum.at(firstpos, a.ravel(), np.arange(a.size, dtype=np.int32))
    order = np.lexsort((-firstpos[v], score))
    ret = np.zeros(len(area_b), np.int32)
    keep = order[score[order] > 0.22]
    ret[u[keep]] = v[keep]
    return ret


def _predict(a, b):
    """For each positive b-label give a parent in a, or 0 for unseen."""
    if not np.any(a) or not np.any(b):
        return np.zeros(int(b.max()) + 1, np.int32)
    ca, sa = _center(a)
    cb, sb = _center(b)
    A, B = _visual(a, sa), _visual(b, sb)
    ia, la = _major(a, 320)
    ib, lb = _major(b, 320)
    core_a, core_b = la[a], lb[b]
    regA, regB = _regions(core_a), _regions(core_b)
    f, t = _register(A, B, regA, regB, ca, cb, sa, sb)
    first, moving, back, fb = _maps(a, b, A, B, f, t)
    n, m = len(ib) - 1, len(ia) - 1
    rigid = la[first]
    maps = (
        _joint(core_b, rigid, n, m),
        _joint(core_b, la[moving], n, m),
        _joint(lb[back], rigid, n, m),
        fb,
    )
    major = ia[_reason(core_a, core_b, regA, regB, f, t, sa, maps)]
    if len(la) > len(ia) or len(lb) > len(ib):
        result = _sparse(a, b, first, moving, back, abs(f))
        chosen = (major > 0) | (la[result[ib]] > 0)
        result[ib[chosen]] = major[chosen]
    else:
        result = np.zeros(len(lb), np.int32)
        result[ib] = major
    return result


def partition(paper):
    """Four-connected free regions, including exterior paper. Ink is zero.

    Supply a boolean mask of the paper left open between lines. No closing,
    parentage or paint is inferred. A one-pixel gap can join two regions.
    """
    mask = np.asarray(paper)
    if mask.ndim != 2 or not mask.size or mask.dtype != np.bool_:
        raise ValueError("expected a nonempty boolean paper mask")
    return cv.connectedComponents(mask.astype(np.uint8), connectivity=4)[1]


def suggest(previous, current):
    """A review list of (target, candidate parent) pairs. Zero means unknown.

    Input labels are local to each visible map. A candidate is never authority
    to overwrite known IDs or to colour a newly revealed surface.
    """
    a, b = map(np.asarray, (previous, current))
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 16:
        raise ValueError("give two equal-sized label maps of at least 16 x 16")
    maps = []
    for image in (a, b):
        if image.dtype.kind not in "iu" or image.min() < 0 or not (image == 0).any():
            raise ValueError("non-negative integer labels, zero for background")
        labels, ids = np.unique(image, return_inverse=True)
        maps.append((labels, ids.reshape(image.shape).astype(np.int32)))
    (old, x), (new, y) = maps
    parents = _predict(x, y)
    return [(int(i), int(j)) for i, j in zip(new[1:], old[parents[1:]], strict=True)]
