"""Interpolation of labelled 2D material points with a drifting base.
Only the supplied key poses are used. Complex values represent planar vectors.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

TAU = 2 * np.pi


def _wrap(x):
    return x - TAU * np.rint(x / TAU)


def _phase(x):
    return np.angle(x[1:] * x[:-1].conj())


def _rigid(z):
    # Detect constant inter-point distances first. A single link at a
    # hinge must not merge its two bodies: certify the entire SE(2) orbit.
    k, n = z.shape
    d = pdist(np.column_stack((z[0].real, z[0].imag)))
    keep = (d > 0.00001) & (abs(pdist(np.column_stack((z[1].real, z[1].imag))) - d) < 1.0e-7)
    a, b = np.nonzero(np.triu(squareform(keep)))
    for f in z[2:]:
        keep = abs(abs(f[b] - f[a]) - abs(z[0, b] - z[0, a])) < 1.0e-7
        a, b = a[keep], b[keep]
    which = np.full(n, -1, int)
    parts = []
    while len(a):
        degree = np.bincount(np.r_[a, b], minlength=n)
        anchor = np.argmax(degree)
        cand = np.r_[a[b == anchor], b[a == anchor]]
        other = cand[np.argmax(np.sqrt(degree[cand]) * abs(z[0, anchor] - z[0, cand]))]
        v = z[:, other] - z[:, anchor]
        r = v / v[0]
        r /= abs(r)
        valid = np.max(abs(z - z[:, anchor, None] - r[:, None] * (z[0] - z[0, anchor])), axis=0) < 3.0e-7
        ids = np.flatnonzero(valid & (which < 0))
        if len(ids) >= 2:
            which[ids] = len(parts)
            parts.append(ids)
        else:
            which[anchor] = -2
        keep = (which[a] == -1) & (which[b] == -1)
        a, b = a[keep], b[keep]
    cs = []
    rs = []
    for p in parts:
        v = z[:, p]
        center = v.mean(1)
        r = (v - center[:, None]) @ (v[0] - center[0]).conj()
        cs.append(center)
        rs.append(r / abs(r))
    return parts, np.array(cs).reshape(-1, k), np.array(rs).reshape(-1, k)


def _mechanism(z, t, i, u, h):
    parts, c, r = _rigid(z)
    count = len(parts)
    size = np.array([len(p) for p in parts], int)
    T = np.column_stack([np.ones(len(t)), t])
    lin = T @ np.linalg.pinv(T)

    def mix(x):
        return (1 - h[:, None]) * x[i] + h[:, None] * x[i + 1]

    def lift(x):
        return (1 - u) * x[i] + u * x[i + 1]

    # Centre C of a first link moves as A+B*t+R*lever. Remove the
    # translating subspace and solve for its unmarked lever.
    rc = r - r @ lin
    lever = np.sum(rc.conj() * c, 1) / np.maximum(np.sum(abs(rc) ** 2, 1), 1.0e-17)
    lever[np.ptp(r.real, axis=1) + np.ptp(r.imag, axis=1) < 1.0e-8] = 0
    path = (c - r * lever[:, None]) @ lin
    err = abs(c - path - r * lever[:, None]).max(1)
    spin = _phase(r.T).T
    roots = np.flatnonzero((err < 2.0e-7) & (abs(lever) < 500))
    direct = np.zeros(z.shape[1], bool)
    pred = np.zeros((len(i), z.shape[1]), complex)
    ori = np.zeros((len(t) - 1, z.shape[1]))
    cert = np.zeros_like(direct)
    absrot = np.zeros_like(spin)
    live = np.zeros(count, bool)
    C = np.zeros((count, len(i)), complex)
    R = C.copy()
    # A common stationary or linearly translating origin may support many
    # ribs. Orient the first frame at each such hub by the local angle cap.
    p = None
    seed = None
    if len(roots):
        root = roots[np.argmax(size[roots] * (1 + np.std(r[roots], axis=1)))]
        p = path[root]
        for j in roots:
            if live[j]:
                continue
            sib = roots[np.max(abs(path[roots] - path[j]), 1) < 2.0e-6]
            g = spin[sib]
            spread = abs(_wrap(g[:, None] - g[None, :]))
            lim = np.deg2rad(150.0001)
            violation = np.sum(np.maximum(spread - lim, 0) ** 2, axis=(1, 2))
            violation += len(sib) * np.sum(np.maximum(abs(g) - lim, 0) ** 2, 1)
            vote = np.mean(spread**2, axis=(1, 2)) + 0.04 * np.mean(g * g, 1) - 0.018 * np.log(size[sib])
            ref = g[np.argmin(violation * 500 + vote)]
            if root in sib:
                seed = sib[np.argmin(violation * 500 + vote)]
            ang = ref + _wrap(g - ref)
            absrot[sib] = ang
            R[sib] = r[sib][:, i] * np.exp(1j * h * ang[:, i])
            C[sib] = (1 - u) * path[sib][:, i] + u * path[sib][:, i + 1] + lever[sib, None] * R[sib]
            live[sib] = True
        # At a hinge the difference of body centres is exactly a sum of
        # two rotated levers. Grow through the certified connections only.
        frontier = roots
        while len(frontier) and not live.all():
            new = []
            for j in frontier[np.argsort(-size[frontier])]:
                pool = np.flatnonzero(~live)
                rel = (c[pool] - c[j]) * r[j].conj()
                unit = r[pool] * r[j].conj()
                du = unit - unit.mean(1, keepdims=True)
                l = np.sum(du.conj() * rel, 1) / np.maximum(np.sum(abs(du) ** 2, 1), 1.0e-18)
                a = (rel - unit * l[:, None]).mean(1)
                fit = np.max(abs(rel - a[:, None] - unit * l[:, None]), 1)
                ok = (fit < 4.0e-7) & (abs(a) + abs(l) < 700)
                if not ok.any():
                    continue
                ch = pool[ok]
                # A decoration fixed in world orientation does not inherit
                # the winding number of the part carrying it.
                turn = absrot[j] + _wrap(spin[ch] - absrot[j])
                turn[np.max(abs(spin[ch]), 1) < 1.0e-8] = 0
                absrot[ch] = turn
                R[ch] = r[ch][:, i] * np.exp(1j * h * turn[:, i])
                C[ch] = C[j] + R[j] * a[ok, None] + R[ch] * l[ok, None]
                live[ch] = True
                new.extend(ch)
            frontier = np.asarray(new, int)
        for j in np.flatnonzero(live):
            b = parts[j]
            pred[:, b] = C[j, :, None] + R[j, :, None] * (z[0, b] - c[j, 0])
            direct[b] = True
            ori[:, b] = absrot[j, :, None]
            cert[b] = True
    # A tiny number of independent rotation modes can describe a closed
    # linkage. Validate the entire factorisation, including common drift.
    if not live.any() and count:
        _, ix = np.unique(np.round(spin, 7), axis=0, return_index=True)
        ix = ix[np.max(abs(spin[ix]), 1) > 1.0e-7]
        if 0 < len(ix) <= len(t) - 3:
            basis = np.column_stack([T, r[ix].T])
            fac = np.linalg.lstsq(basis, z, rcond=1.0e-9)[0]
            if np.max(abs(basis @ fac - z)) < 1.0e-6 and np.std(fac[1]) < 1.0e-5:
                angles = spin[ix]
                ref = angles[
                    np.argmin(np.mean(_wrap(angles[:, None] - angles[None, :]) ** 2, axis=(1, 2)))
                ]
                turns = ref + _wrap(angles - ref)
                sample = r[ix][:, i] * np.exp(1j * h * turns[:, i])
                pred[:] = np.column_stack([lift(T[:, 0]), lift(t), sample.T]) @ fac
                direct[:] = True
    # Individual flexible ink samples may translate along a local straight
    # axis, or trace a circle about a hidden pin in a solved body's frame.
    if p is None:
        affine = np.max(abs(z - lin @ z), axis=0) < 1.0e-7
        if affine.any():
            p = (z[:, affine] @ np.ones(sum(affine))) / sum(affine)
    if p is not None and not direct.all():
        frames = []
        if seed is not None:
            frames.append((p, r[seed], lift(p), R[seed], absrot[seed]))
        frames.append((p, np.ones(len(t)), lift(p), np.ones(len(i)), np.zeros(len(t) - 1)))
        frames.extend(
            (c[j], r[j], C[j], R[j], absrot[j]) for j in np.flatnonzero(live)[np.argsort(-size[live])]
        )
        seen = set()
        for ctr, rot, ct, rt, phi in frames:
            ids = np.flatnonzero(~direct)
            if not len(ids):
                break
            local = (z[:, ids] - ctr[:, None]) * rot[:, None].conj()
            v = local - local.mean(0)
            xx = (v.real**2).sum(0)
            xy = (v.real * v.imag).sum(0)
            yy = (v.imag**2).sum(0)
            det = xx * yy - xy * xy
            # Test collinearity without subtracting nearly equal variances.
            axis = v[np.argmax(abs(v), 0), np.arange(len(ids))]
            line = np.max(abs((v * axis.conj()).imag), 0) < 1.0e-7 * np.maximum(abs(axis), 1.0e-7)
            if line.any():
                b = ids[line]
                pred[:, b] = ct[:, None] + rt[:, None] * mix(local[:, line])
                direct[b] = True
                ori[:, b] = phi[:, None]
                cert[b] = True
            take = (det > 1.0e-9 * (xx + yy) ** 2) & ~line
            if not take.any():
                continue
            sq = abs(v) ** 2 * 0.5
            xh = np.sum(v.real * sq, 0)
            yh = np.sum(v.imag * sq, 0)
            shift = ((xh * yy - yh * xy) + 1j * (yh * xx - xh * xy)) / np.where(take, det, 1.0)
            arc = v - shift
            rad = abs(arc)
            good = take & (np.ptp(rad, 0) < 2.0e-7) & (rad[0] < 350)
            if not good.any():
                continue
            b = ids[good]
            a = arc[:, good]
            move = _phase(a)
            exact = ct[:, None] + rt[:, None] * (
                local[0, good] - a[0] + a[i] * np.exp(1j * h[:, None] * move[i])
            )
            pred[:, b] = exact
            direct[b] = True
            ori[:, b] = phi[:, None] + move
            cert[b] = True
            # A sparse tip on a circular orbit also reveals its local frame.
            # Reconsider other samples in this new frame, recursively.
            if not direct.all():
                centers = local[0, good] - a[0]
                for l in range(len(b)):
                    hinge = centers[l]
                    frame = tuple(np.round(np.r_[hinge.real, hinge.imag, phi + move[:, l]], 6))
                    if frame in seen:
                        continue
                    seen.add(frame)
                    frames.append(
                        (
                            ctr + rot * hinge,
                            rot * a[:, l] / a[0, l],
                            ct + rt * hinge,
                            rt * a[i, l] / a[0, l] * np.exp(1j * h * move[i, l]),
                            phi + move[:, l],
                        )
                    )
    return pred, direct, ori, cert, p, parts, r


def _pivot(z, t):
    # A hinge at p+tv has no temporal acceleration. Seed with quiet tracks,
    # then jointly minimise deviation of nearby radii from constant length.
    T = np.column_stack((np.ones(len(t)), t))
    fit = np.linalg.lstsq(T, z, rcond=None)[0]
    quiet = np.std(z - T @ fit, axis=0)
    size = np.sqrt(np.mean(abs(z - z.mean(1, keepdims=True)) ** 2)) + 1.0e-9
    ind = np.argsort(quiet)[: max(4, len(quiet) // 60)]
    start = fit[:, ind].mean(1)
    est = start.copy()
    for j in range(18):
        v = (T @ est)[:, None] - z
        r = abs(v)
        u = v / np.maximum(r, 1.0e-10)
        d = r - r.mean(0)
        J = np.stack([u.real, u.imag, t[:, None] * u.real, t[:, None] * u.imag], axis=2)
        J -= J.mean(0)
        eps = size * max(0.00012, 0.04 * 0.58**j)
        w = 1 / (np.mean(d * d, 0) + eps**2)
        w /= np.maximum(0.18 * size, r.mean(0))
        g = np.einsum("kna,kn,n->a", J, d, w)
        h = np.einsum("kna,knb,n->ab", J, J, w)
        damp = np.trace(h) * 1.0e-6 + 1.0e-8
        delta = np.linalg.solve(h + np.eye(4) * damp, g)
        est -= delta[::2] + 1j * delta[1::2]
    pivot = T @ est
    # With common extension, distances are not stationary but their ratios
    # can still determine the translating centre. Eliminate one scale per
    # pose by normalising the whole vector of radii.
    radius = abs(pivot[:, None] - z)
    spread = np.linalg.norm(radius - radius.mean(0))
    if spread > 0.009 * np.linalg.norm(radius):
        sub = est.copy()
        for _ in range(10):
            v = (T @ sub)[:, None] - z
            r = abs(v)
            mag = np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1.0e-10)
            u = v / np.maximum(r, 1.0e-10)
            J = np.stack([u.real, u.imag, t[:, None] * u.real, t[:, None] * u.imag], axis=2)
            nr = r / mag
            J = (J - nr[:, :, None] * np.sum(nr[:, :, None] * J, axis=1, keepdims=True)) / mag[
                :, :, None
            ]
            J -= J.mean(0)
            step = np.linalg.lstsq(J.reshape(-1, 4), (nr - nr.mean(0)).ravel(), rcond=1.0e-6)[0]
            sub -= step[::2] + 1j * step[1::2]
            if np.linalg.norm(sub - est) > size:
                break
        if np.linalg.norm(sub - est) <= size:
            radii = abs((T @ sub)[:, None] - z)
            singular = np.linalg.svd(radii, compute_uv=False)
            loss = np.linalg.norm(singular[1:]) / (spread + 1.0e-12)
            if loss < 0.16:
                pivot += (T @ sub - pivot) * (1 - (loss / 0.16) ** 2) ** 2
    return pivot


def _graph(z, offsets):
    N = z.shape[1]
    coords = np.ascontiguousarray(np.hstack((z.real.T, z.imag.T)))
    close = cKDTree(coords).query(coords, k=min(N, 15))[1]
    links = np.column_stack((np.arange(N).repeat(close.shape[1]), close.ravel()))
    own = np.ones(N - 1, bool)
    own[offsets[1:-1] - 1] = False
    j = np.flatnonzero(own)
    pairs = np.vstack((links, np.stack((j, j + 1), axis=1)))
    # Disconnected chart islands still need a translational reference.
    # Add short, persistent ties in the product space of all poses.
    from scipy.sparse.csgraph import connected_components

    while True:
        g = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(N, N))
        nc, label = connected_components(g, directed=False)
        if nc == 1:
            break
        add = []
        for j in range(nc):
            left = np.flatnonzero(label == j)
            right = np.flatnonzero(label != j)
            ds, ind = cKDTree(coords[right]).query(coords[left])
            pick = np.argsort(ds)[:4]
            add.append(np.column_stack([left[pick], right[ind[pick]]]))
        pairs = np.vstack([pairs] + add)
    a, b = np.unique(np.sort(pairs, 1), axis=0).T
    a, b = a[a != b], b[a != b]
    pen = (b == a + 1) & own[a]
    delta = z[:, b] - z[:, a]
    dist = abs(delta)
    mean = dist.mean(0)
    spacing = np.median(mean[mean > 1.0e-9])
    strain = dist.std(0) / (mean + 1.0e-8)
    locality = np.maximum(0.23, mean / spacing)
    w = (1 + 3 * pen) / (locality**2.25 * (1 + (strain / 0.15) ** 2) ** 1.5)
    A = coo_matrix(
        (np.r_[-np.ones(len(a)), np.ones(len(a))], (np.tile(np.arange(len(a)), 2), np.r_[a, b])),
        shape=(len(a), N),
    ).tocsr()
    return a, b, A, w, delta, dist, spacing


def _soft_parts(z, off):
    from scipy.cluster.hierarchy import fcluster, linkage

    # Distances between independent strokes have a noise floor. Estimate
    # it from the lower quantile of moderately separated point pairs.
    mat = np.vstack([pdist(np.column_stack((a.real, a.imag))) for a in z])
    mean = mat.mean(0)
    std = mat.std(0)
    ids = np.repeat(np.arange(len(off) - 1), np.diff(off))
    valid = (mean > 5) & (mean < 35) & (pdist(ids[:, None]) > 0)
    noise = np.clip(np.quantile(std[valid], 0.12) if valid.any() else 0.1, 0.016, 0.31)
    groups = fcluster(linkage(std, method="complete"), 2.1 * noise, criterion="distance")
    parts = []
    cc = []
    rr = []
    sigma = []
    sc = []
    for g in np.flatnonzero(np.bincount(groups) >= 6):
        ids = np.flatnonzero(groups == g)
        s = z[:, ids]
        c = s.mean(1)
        s = s - c[:, None]
        scale = np.linalg.norm(s) / np.sqrt(s.size)
        if scale < 2:
            continue
        ref = s[0]
        for it in range(2):
            r = s @ ref.conj()
            r = r / np.maximum(abs(r), 1.0e-15)
            ref = r.conj() @ s / len(z)
        e = np.linalg.norm(s - r[:, None] * ref) / np.sqrt(s.size)
        if e < 1.62 * noise:
            parts.append(ids)
            cc.append(c)
            rr.append(r)
            sigma.append(e)
            sc.append(scale)
    k = len(z)
    return (
        parts,
        np.array(cc).reshape(-1, k),
        np.array(rr).reshape(-1, k),
        np.array(sigma),
        np.array(sc),
        noise,
    )


def _noisy(z, t, off, i, u, h, sol):
    pred, direct, ori, cert, p, _, _ = sol
    parts, c, r, sigma, rad, noise = _soft_parts(z, off)
    n = len(parts)
    if not n:
        return sol
    k = len(t)
    T = np.column_stack([np.ones(k), t])
    lin = T @ np.linalg.pinv(T)
    rc = r - r @ lin
    lever = np.sum(rc.conj() * c, 1) / np.maximum(np.sum(abs(rc) ** 2, 1), 1.0e-14)
    path = (c - r * lever[:, None]) @ lin
    delta = c - path - r * lever[:, None]
    err = np.sqrt(np.mean(abs(delta) ** 2, 1))
    # Estimate centroid errors using independent stroke counts. Uncertainty
    # of a predicted pin grows with its lever arm and angular uncertainty.
    strokes = np.repeat(np.arange(len(off) - 1), np.diff(off))
    reps = np.array([np.unique(strokes[b]).size for b in parts], float)
    size = np.array(list(map(len, parts)))
    unc = np.maximum(sigma, noise * 0.5) * np.sqrt(0.10 + 0.90 / reps)
    unit = r[None, :, :] * r[:, None, :].conj()
    rel = (c[None, :, :] - c[:, None, :]) * r[:, None, :].conj()
    du = unit - unit.mean(2, keepdims=True)
    l = np.sum(du.conj() * rel, 2) / (np.sum(abs(du) ** 2, 2) + 1.0e-12)
    a = (rel - unit * l[:, :, None]).mean(2)
    fit = rel - a[:, :, None] - unit * l[:, :, None]
    residual = np.sqrt(np.mean(abs(fit) ** 2, 2))
    spin = _phase(r.T).T
    limit = np.deg2rad(153.0)
    diff = np.max(abs(_wrap(spin[None, :, :] - spin[:, None, :])), 2)
    w = abs(l) / rad[None, :]
    v = abs(a) / rad[:, None]
    pair_noise = np.hypot(unc[:, None] * (1 + v), unc[None, :] * (1 + w))
    cost = residual + 0.0015 * (abs(a) + abs(l)) + 0.12 * pair_noise + np.maximum(diff - limit, 0) * 2.0
    fail = (residual > np.minimum(1.65, 1.45 * pair_noise + 0.04)) | (abs(a) + abs(l) > 290)
    cost[fail] = np.inf
    np.fill_diagonal(cost, np.inf)
    lev = abs(lever)
    root_noise = unc * (1 + lev / rad)
    price = err + 0.0017 * lev + 0.15 * root_noise + 0.065 * noise
    price += np.maximum(np.max(abs(spin), 1) - limit, 0) * 1.4
    price[(err > np.minimum(0.96, 1.40 * root_noise + 0.02)) | (lev > 180)] = np.inf
    if not np.isfinite(price).any():
        return sol
    # Prim expansion with the translating root as a virtual vertex.
    # A new link can choose any solved rotating body, or the base itself.
    parent = np.full(n, -1)
    active = np.zeros(n, bool)
    C = np.zeros((n, len(i)), complex)
    R = np.zeros_like(C)
    turns = np.zeros_like(spin)
    model = price.copy()
    basal = spin.copy()
    near = np.max(abs(path[:, None] - path[None, :]), axis=2)
    shared = near < 0.12 + 2.5 * np.minimum(root_noise[:, None] + root_noise[None, :], 0.65)
    shared &= np.isfinite(price[:, None]) & np.isfinite(price[None, :])
    for j in np.flatnonzero(np.any(shared, axis=1)):
        sib = np.flatnonzero(shared[j])
        g = spin[sib]
        spread = abs(_wrap(g[:, None] - g[None, :]))
        violation = np.sum(np.maximum(spread - limit, 0) ** 2, axis=(1, 2))
        violation += len(sib) * np.sum(np.maximum(abs(g) - limit, 0) ** 2, 1)
        vote = np.mean(spread**2, axis=(1, 2)) + 0.04 * np.mean(g * g, 1) - 0.018 * np.log(size[sib])
        ref = g[np.argmin(violation * 200 + vote)]
        basal[j] = ref + _wrap(spin[j] - ref)
    cost[shared] = np.inf
    p0 = None

    def mix(x):
        return x[i] + h * (x[i + 1] - x[i])

    def lift(x):
        return x[i] + u * (x[i + 1] - x[i])

    while np.isfinite(model).any():
        j = np.argmin(model)
        father = parent[j]
        active[j] = True
        if father == -1:
            if p0 is None:
                p0 = path[j]
                # The base has one velocity even if several pins move
                # without rotation. Reject incompatible drift estimates.
                speed = abs(path[:, -1] - path[:, 0] - (p0[-1] - p0[0]))
                model += 0.23 * speed
                model[speed > np.minimum(4.0, 4 * root_noise + 0.4)] = np.inf
            turns[j] = basal[j]
            R[j] = r[j, i] * np.exp(1j * h * turns[j, i])
            C[j] = lift(path[j]) + R[j] * lever[j] + mix(delta[j])
        else:
            turns[j] = turns[father] + _wrap(spin[j] - turns[father])
            if np.max(abs(spin[j])) < 0.075:
                turns[j] = spin[j]
            R[j] = r[j, i] * np.exp(1j * h * turns[j, i])
            C[j] = C[father] + R[father] * (a[father, j] + mix(fit[father, j])) + R[j] * l[father, j]
        valid = (cost[j] < model) & ~active
        if father >= 0:
            # Apparent links via the same pin are siblings, not children.
            sibling = abs(a[j] + l[father, j]) < 0.3 + 3 * unc[j]
            valid &= ~(sibling & (parent == father))
        model[valid] = cost[j, valid]
        parent[valid] = j
        model[j] = np.inf
        b = parts[j]
        shape = (z[:, b] - c[j, :, None]) * r[j, :, None].conj()
        rest = shape.mean(0)
        diffshape = shape - rest
        pred[:, b] = C[j, :, None] + R[j, :, None] * (
            rest + 0.32 * ((1 - h[:, None]) * diffshape[i] + h[:, None] * diffshape[i + 1])
        )
        direct[b] = True
        cert[b] = True
        ori[:, b] = turns[j, :, None]
    return pred, direct, ori, cert, p0, parts, r


def _fill(z, t, off, i, u, h, pred, direct, ori, cert, p, parts, r):
    # Fill the deforming material via compatible local chords, using the
    # inferred rigid trajectories as Dirichlet boundary conditions.
    if p is None:
        p = _pivot(z, t)
    a, b, A, w, d, dist, scale = _graph(z, off)
    B = abs(A)
    rad = abs(z - p[:, None])
    radius = rad.mean(0)
    close = radius <= np.percentile(radius, 12)
    phi = _phase(d)
    ok = np.clip(np.minimum(dist[:-1], dist[1:]) / (0.18 * scale), 0, 1)
    vote = (B.T @ (w * ok * np.exp(1j * phi)).T).T
    spin = np.angle(vote)
    for ids, rot in zip(parts, r):
        if len(ids) >= 5 and np.ptp(rot.real) + np.ptp(rot.imag) > 1.0e-6:
            spin[:, ids] = _phase(rot)[:, None]
    orient = cert & (abs(z - p[:, None]).mean(0) > 0.0001)
    spin[:, orient] = ori[:, orient]
    # Spatial phase unwrapping. Changes of turns across adjacent material
    # neighbourhoods are safer to unwrap than absolute rotations.
    delta = _wrap(spin[:, b] - spin[:, a])
    res = np.max(abs(delta), axis=0)
    weight = w / (1 + (res / 0.92) ** 4)
    H = A.T @ diags(weight)
    control = 20.0 * orient + 1.0e-7
    lu = splu((H @ A + diags(control)).tocsc())
    s = lu.solve(H @ delta.T + 20.0 * orient[:, None] * ori.T).T
    if not orient.any():
        s += np.angle(np.mean(np.exp(1j * (spin - s)), axis=1))[:, None]
    angle = s + _wrap(spin - s)
    if not orient.any():
        sided = abs((z - p[:, None]).mean(1)).mean() / (radius.mean() + 1.0e-12)
        weight = 0.90 * np.clip((sided - 0.54) / 0.27, 0.0, 1.0)
        base = np.median(angle[:, close], axis=1)
        if np.min(radius) > 1.5 * scale:
            spoke = _phase(z - p[:, None])
            correction = _wrap(spoke[:, close] - angle[:, close])
            base += 2.0 * np.clip(np.median(correction, 1), -1.24, 1.24)
            weight = 0.97
        mid = np.percentile(angle, [3, 97], axis=1).mean(0)
        coarse = weight * base + (1 - weight) * mid
        angle -= TAU * np.rint(coarse / TAU)[:, None]
    avg = 0.5 * (angle[:, a] + angle[:, b])
    turns = avg + _wrap(phi - avg)
    # The chord of a bending segment shortens by sinc(half the turn).
    # Interpolating only the end lengths would miss its straightening.
    chord = 1 + np.minimum(abs(angle[:, a] - angle[:, b]), 1.8) ** 2 / 24
    gap = np.maximum(np.max(abs(turns - avg), axis=0), 0.5)
    w = w / (1 + (gap / 1.7) ** 4)
    h = h[:, None]
    u = u[:, None]

    def mix(x):
        return (1 - h) * x[i] + h * x[i + 1]

    d0 = np.angle(d)
    goal = mix(dist) * np.exp(1j * (d0[i] + h * turns[i]))
    goal *= 1 + h * (1 - h) * (chord[i] - 1)
    raw = _phase(z - p[:, None])
    polar = angle + _wrap(raw - angle)
    guide = mix(rad) * np.exp(1j * (np.angle(z - p[:, None])[i] + h * polar[i]))
    guide += p[i, None] + u * (p[i + 1] - p[i])[:, None]
    hold = 1.0e-6 / (1 + (radius / (3 * scale)) ** 2) + 1.0e-9
    if not direct.any():
        hold += 10 * np.exp(-(((radius - radius.min()) / (1.2 * scale)) ** 2))
    free = ~direct
    H = (A.T @ diags(w)).tocsr()[free]
    L = H @ A
    rhs = H @ goal.T + hold[free, None] * guide[:, free].T
    if direct.any():
        rhs -= L[:, direct] @ pred[:, direct].T
    lu = splu((L[:, free] + diags(hold[free])).tocsc())
    pred[:, free] = (lu.solve(rhs.real) + 1j * lu.solve(rhs.imag)).T
    return pred
