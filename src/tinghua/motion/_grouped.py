"""Articulated planar ink interpolation using hidden joints and a deformable graph.

Only the supplied keys and point correspondences are used. Complex numbers
represent 2D vectors, and multiplication by a unit complex number rotates one.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def _edges(z, offsets):
    k, n = z.shape
    feat = np.column_stack((z.real.T, z.imag.T)) / np.sqrt(k)
    nbr = cKDTree(feat).query(feat, k=min(n, 18))[1]
    idx = np.arange(n)
    chain = np.ones(n - 1, bool)
    chain[offsets[1:-1] - 1] = False
    m = np.flatnonzero(chain)
    pair = np.r_[
        np.column_stack((np.repeat(idx, nbr.shape[1]), nbr.ravel())), np.column_stack((m, m + 1))
    ]
    # Connect any separated islands by true nearest component bridges.
    from scipy.sparse.csgraph import connected_components

    sparse = coo_matrix((np.ones(len(pair)), pair.T), shape=(n, n))
    count, labels = connected_components(sparse, directed=False)
    while count > 1:
        additions = []
        for a in range(count):
            u = np.flatnonzero(labels == a)
            v = np.flatnonzero(labels != a)
            dist, j = cKDTree(feat[v]).query(feat[u])
            i = np.argmin(dist)
            additions.append((u[i], v[j[i]]))
        pair = np.vstack([pair, additions])
        sparse = coo_matrix((np.ones(len(pair)), pair.T), shape=(n, n))
        count, labels = connected_components(sparse, directed=False)
    pair = np.unique(np.sort(pair, axis=1), axis=0)
    i, j = pair[pair[:, 0] != pair[:, 1]].T
    stroke = (j == i + 1) & chain[i]
    return i, j, stroke


def _anchor(z, t):
    design = np.column_stack((np.ones(len(t)), t))
    fit = np.linalg.pinv(design)
    proj = np.eye(len(t)) - design @ fit
    error = np.sqrt(np.mean(abs(proj @ z) ** 2, axis=0))
    radii = np.maximum(np.quantile(error, 0.045), 1.0e-5)
    weight = 1 / (1 + (error / radii) ** 4)
    weight /= weight.sum()
    c = z @ weight
    local = z - c[:, None]
    angles = np.r_[0, np.cumsum(np.angle((local[1:] * local[:-1].conj()) @ weight))]
    r = np.exp(1j * angles)
    b = proj @ r
    lever = np.vdot(b, proj @ c) / (np.vdot(b, b).real + 1.0e-10)
    # Translation and very small rotations barely constrain a pivot.
    # Use a bounded local lever and a weak least-motion prior.
    extent = np.linalg.norm(local) / np.sqrt(z.size) + 1.0e-10
    lever /= max(1.0, abs(lever) / (2 * extent))
    path = design @ np.linalg.lstsq(design, c - lever * r, rcond=None)[0]
    initial = path.copy()
    # Fit an unmarked translating joint by robust radial invariance.
    # Eliminate the unknown rest radius of each point analytically.
    for _ in range(9):
        diff = z - path[:, None]
        distance = np.maximum(abs(diff), 1.0e-9)
        res = distance - distance.mean(0)
        norm = np.std(distance, axis=0)
        jac = np.stack([diff.real, diff.imag], axis=-1) / distance[:, :, None]
        jac = np.concatenate([jac, jac * t[:, None, None]], axis=2)
        jac -= jac.mean(axis=0)
        gain = np.sqrt(weight / (1 + (norm / (np.median(norm) + 0.001)) ** 2))
        prior = initial - path
        center_penalty = fit @ prior
        penalty = np.ravel(np.column_stack((center_penalty.real, center_penalty.imag)))
        A = (gain[None, :, None] * jac).reshape(-1, 4)
        b = (gain * res).ravel()
        ridge = 0.0002 * len(t)
        step = np.linalg.solve(A.T @ A + ridge * np.eye(4), A.T @ b + ridge * penalty)
        path += step[0] + 1j * step[1] + t * (step[2] + 1j * step[3])
    rr = np.mean(abs(z - path[:, None]), axis=0)
    radius = max(np.quantile(rr, 0.021), 1e-5)
    weight = 1 / (1 + (rr / radius) ** 5)
    return path, weight / weight.sum()


def _sum(i, v, n):
    return np.bincount(i, weights=v.real, minlength=n) + 1j * np.bincount(i, weights=v.imag, minlength=n)


def _angles(d, i, j, n, w, root, known, turn):
    # Lift local SO(2) rotations consistently along reliable neighbours.
    # Choose the whole bundle branch only after the local turns are lifted.
    a, b = d[:-1], d[1:]
    r = b * a.conj()
    r /= np.maximum(abs(r), 1.0e-10)
    out = []
    for it, u in enumerate(r):
        phi = np.angle(_sum(i, u * w, n) + _sum(j, u * w, n))
        err = abs(np.exp(1j * phi[i]) - np.exp(1j * phi[j]))
        cost = (1 + 0.8 * err**2) / np.maximum(w, 1.0e-8)
        if known.any():
            fixed = np.flatnonzero(known)
            phi[fixed] = turn[it, fixed]
            I = np.r_[i, np.full(len(fixed), root)]
            J = np.r_[j, fixed]
            cost = np.r_[cost, np.full(len(fixed), 1.0e-12)]
        else:
            I, J = i, j
        tree = minimum_spanning_tree(coo_matrix((cost, (I, J)), shape=(n, n)))
        order, parent = breadth_first_order(tree, root, directed=False)
        ang = phi.copy()
        for node in order[1:]:
            if known[node]:
                continue
            ang[node] += 2 * np.pi * np.rint((ang[parent[node]] - ang[node]) / (2 * np.pi))
        sy = ang.mean()
        if not known.any():
            ang -= 2 * np.pi * np.rint(sy / (2 * np.pi))
        out.append(ang)
    return np.array(out)


def _clouds(z, tol):
    from scipy.spatial.distance import pdist, squareform

    # Build a compatibility graph from variation in separation, then
    # refine each seed in co-rotating coordinates by generalized Procrustes.
    k, n = z.shape
    m = np.zeros(n * (n - 1) // 2)
    q = np.zeros_like(m)
    for it, a in enumerate(z):
        d = pdist(np.column_stack((a.real, a.imag)))
        change = d - m
        m += change / (it + 1)
        q += change * (d - m)
    mask = squareform(q < k * (tol * 1.6) ** 2)
    degree = mask.sum(0)
    alive = np.ones(n, bool)
    parts = []
    U = []
    C = []
    while degree.max() >= 6:
        i = degree.argmax()
        j = np.argmax(degree**0.7 * abs(z[0] - z[0, i]) * mask[i])
        ids = np.flatnonzero(mask[i] & mask[j])
        ids = np.r_[i, j, ids]
        r = z[:, i] - z[:, j]
        r = r / np.maximum(abs(r), 1.0e-10)
        for _ in range(5):
            c = z[:, ids].mean(1)
            shape = ((z[:, ids] - c[:, None]) * r.conj()[:, None]).mean(0)
            r = (z[:, ids] - c[:, None]) @ shape.conj()
            r = r / np.maximum(abs(r), 1.0e-10)
            local = (z - c[:, None]) * r.conj()[:, None]
            err = local.std(0)
            ids = np.flatnonzero(alive & (err < tol * 1.20))
            if len(ids) < 5:
                break
        if len(ids) >= 6:
            c = z[:, ids].mean(1)
            if np.std(z[:, ids], axis=1).mean() > tol * 6:
                parts.append(ids)
                U.append(r * r[0].conj())
                C.append(c)
        else:
            ids = np.array([i])
        degree -= mask[ids].sum(0)
        degree[ids] = 0
        mask[ids] = False
        mask[:, ids] = False
        alive[ids] = False
    return parts, np.array(C).T, np.array(U).T


def _pieces(z):
    # Congruence over the entire sequence. Grow a body from a long
    # invariant baseline, then check oriented motion, not just distances.
    from scipy.spatial.distance import pdist, squareform

    D = pdist(np.column_stack((z[0].real, z[0].imag)))
    ok = D > 1.0e-6
    for a in z[1:]:
        ok &= abs(pdist(np.column_stack((a.real, a.imag))) - D) < 2.0e-7
    m = squareform(ok)
    parts = []
    centers = []
    spins = []
    degree = m.sum(axis=0)
    while True:
        i = degree.argmax()
        if degree[i] == 0:
            break
        j = np.argmax(abs(z[0] - z[0, i]) * m[i])
        v = z[:, j] - z[:, i]
        u = v / v[0]
        good = np.max(abs(z - z[:, i, None] - u[:, None] * (z[0] - z[0, i])), axis=0) < 4.0e-7
        C = z[:, good].mean(axis=1)
        U = (z[:, good] - C[:, None]) @ (z[0, good] - C[0]).conj()
        parts.append(np.flatnonzero(good))
        centers.append(C)
        spins.append(U / abs(U))
        degree -= m[good].sum(0)
        degree[good] = 0
        m[good] = False
        m[:, good] = False
    return parts, np.array(centers).T, np.array(spins).T


def _joints(z, t, parts, C, U, tol):
    k, n = z.shape
    m = len(parts)
    if m == 0:
        return {}, []
    radius = np.array([np.std(z[:, pts], axis=1).mean() for pts in parts])
    sigma = tol / np.sqrt(
        np.maximum(1, np.array(list(len(p) for p in parts)) / (5 if tol > 0.15 else 1))
    )
    # A root's centroid is a linear translation plus a rotating vector.
    origin = []
    nodes = {}
    H = np.column_stack((np.ones(k), t))
    for a in range(m):
        x = np.column_stack((H, U[:, a]))
        if np.std(U[:, a]) < max(1.0e-8, 2 * sigma[a] / radius[a]):
            x = H
        p = np.linalg.lstsq(x, C[:, a], rcond=1.0e-9)[0]
        e = np.std(x @ p - C[:, a])
        shift = H @ p[:2]
        limit = 1.0e-6 + 2 * sigma[a] * (1 + abs(shift[0] - C[0, a]) / radius[a])
        if e < min(limit, 1.0e-6 + 1.35 * tol) and max(abs(shift - C[:, a])) < 400:
            da = np.angle(U[1:, a] * U[:-1, a].conj())
            origin.append((a, shift))
            nodes[a] = (None, None, None, da)
    if not nodes:
        return nodes, origin
    if tol:
        best = max(origin, key=lambda p: len(parts[p[0]]))
        origin = [(a, shift) for a, shift in origin if np.max(abs(shift - best[1])) < 3 * tol]
        nodes = {a: nodes[a] for a, _ in origin}
    # A fan can have many pieces that rotate about the same translating
    # joint. Select a plausible central turn before lifting each relative
    # change. Taking each principal angle separately would flip outer ribs.
    grouped = set()
    for a, c in sorted(origin, key=lambda p: -len(parts[p[0]])):
        if a in grouped:
            continue
        fan = [b for b, p in origin if b not in grouped and max(abs(p - c)) < max(1.0e-5, 6 * tol)]
        grouped.update(fan)
        if len(fan) < 2:
            continue
        delta = np.array([nodes[b][3] for b in fan])
        if np.max(np.ptp(delta, axis=0)) <= np.pi:
            continue
        rel = np.angle(np.exp(1j * (delta[:, None] - delta[None, :])))
        cap = np.deg2rad(151.0)
        cost = abs(rel).max((1, 2))
        cost += np.sqrt(np.mean(rel**2, axis=(1, 2)))
        cost += 25 * np.maximum(0, abs(delta).max(1) - cap)
        cost += 5 * np.maximum(0, abs(rel).max((1, 2)) - cap)
        best = cost.argmin()
        for ix, b in enumerate(fan):
            nodes[b] = (None, None, None, delta[best] + rel[ix, best])
    while len(nodes) < m:
        # Pair-wise hinge test. The center difference must be a sum
        # of exactly two fixed, body-local offset vectors.
        rest = np.array(sorted(set(range(m)) - set(nodes)))
        active = np.array(sorted(nodes))
        B = U[:, rest].T[:, None, :]
        A = U[:, active].T[None, :, :]
        D = C[:, rest].T[:, None, :] - C[:, active].T[None, :, :]
        gram = (A.conj() * B).mean(2)
        ca = (A.conj() * D).mean(2)
        cb = (B.conj() * D).mean(2)
        det = 1 - abs(gram) ** 2
        v = (cb - gram.conj() * ca) / np.maximum(det, 1.0e-12)
        h = ca - gram * v
        err = np.sqrt(np.mean(abs(D - A * h[:, :, None] - B * v[:, :, None]) ** 2, axis=2))
        bound = 1.0e-6 + 2.1 * (
            sigma[active] * (1 + abs(h) / radius[active])
            + sigma[rest, None] * (1 + abs(v) / radius[rest, None])
        )
        score = np.where(
            (det > 1.0e-9) & (err < np.minimum(bound, 2 * tol + 1.0e-6)),
            (abs(h) + abs(v)) * (1 + 3 * err / bound),
            np.inf,
        )
        if not (score < 400).any():
            break
        for l, b in enumerate(rest):
            r = score[l].argmin()
            if score[l, r] >= 400:
                continue
            a = active[r]
            rel = U[:, b] * U[:, a].conj()
            db = nodes[a][3] + np.angle(rel[1:] * rel[:-1].conj())
            nodes[b] = (a, h[l, r], v[l, r], db)
    return nodes, origin


def _diameter(z, t, q, times, result, known, angle, tol):
    # Subtract uniform motion. Two samples opposite about a translating
    # joint have opposite residual trajectories, even if their reach varies.
    H = np.column_stack((np.ones(len(t)), t))
    P = H @ np.linalg.pinv(H)
    residual = z - P @ z
    v = np.column_stack((residual.real.T, residual.imag.T)) / np.sqrt(len(t))
    d, j = cKDTree(v).query(-v)
    length = abs(z - z[:, j]).mean(0)
    score = d / np.maximum(length, 0.05)
    i = score.argmin()
    if d[i] > max(1.0e-7, 1.40 * tol) or score[i] > 0.004:
        return None
    a, b = i, j[i]
    path = P @ ((z[:, a] + z[:, b]) * 0.5)
    if length[i] < 1.0e-4:
        return None
    l = np.searchsorted(times[1:-1], q)
    u = ((q - times[l]) / (times[l + 1] - times[l]))[:, None]
    s = u * u * (3 - 2 * u)
    pts = np.array([a, b])
    local = z[:, pts] - path[:, None]
    r = abs(local)
    delta = np.angle(local[1:] * local[:-1].conj())
    R = np.exp(1j * (np.angle(local[l]) + s * delta[l]))
    result[:, pts] = (
        path[l, None] + u * (path[l + 1, None] - path[l, None]) + R * (r[l] + s * (r[l + 1] - r[l]))
    )
    angle[:, pts] = delta
    known[pts] = True
    return path


def _scaffold(z, t, q, times, offsets):
    # Absolute centroid motion from root to leaves, unwrapping rotations
    # relative to the parent (the child's absolute turn can exceed pi).
    adj = np.ones(z.shape[1] - 1, bool)
    adj[offsets[1:-1] - 1] = False
    rough = np.quantile(abs(np.diff(z, axis=1)[:, adj]).std(0), 0.08)
    tol = 0.0
    rounded = np.max(abs(10 * z - np.round(10 * z))) < 1.0e-8
    if rounded and rough > 0.008:
        # Grid rounding can accidentally preserve a few short distances.
        tol = 0.052
        ps, C, U = _clouds(z, tol)
    else:
        ps, C, U = _pieces(z)
        if rough > 0.012 and not ps:
            tol = 0.35
            ps, C, U = _clouds(z, tol)
    tree, origins = _joints(z, t, ps, C, U, tol)
    result = np.zeros((len(q), z.shape[1]), complex)
    known = np.zeros(z.shape[1], bool)
    angle = np.zeros((len(t) - 1, z.shape[1]))
    if not tree:
        path = _diameter(z, t, q, times, result, known, angle, tol)
        return result, known, angle, path
    root = dict(origins)
    l = np.searchsorted(times[1:-1], q)
    x = (q - times[l]) / (times[l + 1] - times[l])
    s = x * x * (3 - 2 * x)
    Cp = {}
    Up = {}
    for a, (parent, h, v, da) in tree.items():
        R = U[l, a] * np.exp(1j * s * da[l])
        Up[a] = R
        if parent is None:
            pivot = root[a]
            M = pivot[l] + x * (pivot[l + 1] - pivot[l])
            Cp[a] = M + (C[0, a] - pivot[0]) * R
        else:
            Cp[a] = Cp[parent] + h * Up[parent] + v * R
        pts = ps[a]
        local = ((z[:, pts] - C[:, a, None]) * U[:, a, None].conj()).mean(0)
        if tol:
            residual = C[:, a] - Cp[a][np.searchsorted(q, times)]
            Cp[a] += (1 - s) * residual[l] + s * residual[l + 1]
        result[:, pts] = Cp[a][:, None] + R[:, None] * local
        angle[:, pts] = da[:, None]
        known[pts] = True
    origins.sort(key=lambda pair: -len(ps[pair[0]]))
    P = origins[0][1]
    # Some points are rigid decorations blended from more than one arm.
    # Reuse only exact and well-determined fits in a small angle basis.
    atoms = []
    for a in tree:
        if len(atoms) >= len(t):
            break
        if all(abs(U[:, a] - U[:, b]).max() > 1.0e-6 for b in atoms):
            atoms.append(a)
    if len(atoms) < len(t) and not known.all():
        A = U[:, atoms]
        B = np.column_stack([Up[a] for a in atoms])
        rest = np.flatnonzero(~known)
        V = z[:, rest] - P[:, None]
        coeff = np.linalg.lstsq(A, V, rcond=1.0e-6)[0]
        ok = (abs(A @ coeff - V).max(0) < 2.0e-7) & (abs(coeff).sum(0) < 400)
        ids = rest[ok]
        result[:, ids] = (P[l] + x * (P[l + 1] - P[l]))[:, None] + B @ coeff[:, ok]
        known[ids] = True
        angle[:, ids] = np.column_stack([tree[a][-1] for a in atoms])[:, abs(coeff[:, ok]).argmax(0)]
    return result, known, angle, P


def _extend(z, t, q, times, offsets, result, known, turn, path):
    n = z.shape[1]
    i, j, pen = _edges(z, offsets)
    if path is None:
        path, weight = _anchor(z, t)
    else:
        weight = known.astype(float) / known.sum()
    d = z[:, j] - z[:, i]
    mag = abs(d)
    avg = mag.mean(axis=0)
    scale = max(np.median(avg), 1.0e-9)
    ratio = mag.std(axis=0) / (avg + 1.0e-9)
    reliability = 1 / (1 + (ratio / 0.18) ** 2)
    proximity = 1 / np.maximum(avg / scale, 0.22) ** 2
    strength = (0.03 + 0.97 * reliability**1.55) * proximity**1.36 * np.where(pen, 4.0, 1.0)
    strength /= 1 + (np.minimum(0.5, ratio) / 0.022) ** 2
    # Use lifted rotations to interpolate nearly rigid edges in polar form.
    theta = _angles(d, i, j, n, strength, np.argmax(weight), known, turn)
    incidence = coo_matrix(
        (
            np.tile([-1.0, 1.0], len(i)),
            (np.repeat(np.arange(len(i)), 2), np.column_stack((i, j)).ravel()),
        ),
        shape=(len(i), n),
    ).tocsr()
    trans = incidence.T.multiply(strength).tocsr()
    anchor = known * 1.0e6 if known.any() else weight * strength.mean() * 12
    fac = splu((trans @ incidence + diags(anchor)).tocsc())
    radius = abs(z - path[:, None])
    trust = 1 / (1 + (radius.std(0) / (0.02 * radius.mean(0) + 0.05)) ** 2)

    for r, (l, h) in enumerate(zip(times, times[1:])):
        idx = np.flatnonzero((q > l) & (q < h))
        if not len(idx):
            continue
        a = ((q[idx] - l) / (h - l))[:, None]
        s = a * a * (3 - 2 * a)

        def lerp(y):
            return y[r] * (1 - s) + y[r + 1] * s

        rotation = theta[r]
        mid = (rotation[i] + rotation[j]) * 0.5
        delta = np.angle(d[r + 1] * d[r].conj())
        delta += 2 * np.pi * np.rint((mid - delta) / (2 * np.pi))
        tangent = np.exp(1j * (np.angle(d[r]) + s * delta))
        desired = tangent * lerp(mag)
        # Approximate how much a bent chord straightens, using the change
        # in the local tangent difference at its two ends.
        spread = np.minimum(abs(rotation[i] - rotation[j]), 1.6)
        desired *= 1 + s * (1 - s) * spread**2 / 24
        # With varying separation, interpolate in co-rotating coordinates
        # instead. This also allows shear across a stroke.
        linear = np.exp(1j * s * mid) * ((1 - s) * d[r] + s * d[r + 1] * np.exp(-1j * mid))
        ratio2 = np.minimum(1, ratio / 0.075)
        desired += ratio2 * (linear - desired)
        center = path[r] + a * (path[r + 1] - path[r])
        p = z[r] - path[r]
        v = z[r + 1] - path[r + 1]
        phase = np.exp(1j * s * rotation)
        target = center + phase * ((1 - s) * p + s * v * np.exp(-1j * rotation))
        swing = np.angle(v * p.conj())
        swing += 2 * np.pi * np.rint((rotation - swing) / (2 * np.pi))
        radial = center + lerp(radius) * np.exp(1j * (np.angle(p) + s * swing))
        target += trust * (radial - target)
        target[:, known] = result[idx][:, known]
        rhs = (trans @ desired.T).T + target * anchor
        cur = np.array([fac.solve(b.real) + 1j * fac.solve(b.imag) for b in rhs])
        # A weak connector between independently moving regions may produce
        # a collapsed ink segment. Limit only the excessive contraction,
        # preserving the mean of each entire stroke.
        grad = cur[:, j[pen]] - cur[:, i[pen]]
        target_d = desired[:, pen]
        bound = 0.68 * np.minimum(mag[r, pen], mag[r + 1, pen])
        if np.any(abs(grad) < bound):
            unit = np.exp(1j * np.angle(np.where(abs(grad) > 1.0e-9, grad, target_d)))
            corrected = grad + unit * np.maximum(bound - abs(grad), 0)
            shift = np.zeros_like(cur)
            shift[:, j[pen]] = corrected - grad
            shift = np.cumsum(shift, axis=1)
            sizes = np.diff(offsets)
            group = np.repeat(np.arange(len(sizes)), sizes)
            cur += shift - (np.add.reduceat(shift, offsets[:-1], axis=1) / sizes)[:, group]
        result[idx] = cur
