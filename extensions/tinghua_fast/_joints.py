"""Articulated planar ink interpolation using hidden joints and a deformable graph.

Only the supplied keys and point correspondences are used. Complex numbers
represent 2D vectors, and multiplication by a unit complex number rotates one.
"""

# Based on the frozen O reference. Only immutable backend code is retained.
import ctypes as ct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

_native = ct.CDLL(str(Path(__file__).with_name("loops.dll").resolve()))


def _bind(name, signature):
    f = getattr(_native, name)
    f.restype = ct.c_int
    f.argtypes = [dict(i=ct.c_int, p=ct.c_void_p, d=ct.c_double)[x] for x in signature]

    def call(*args):
        status = f(*(arg.ctypes.data if isinstance(arg, np.ndarray) else arg for arg in args))
        if status < 0:
            raise RuntimeError("native calculation failed: " + name)
        return status

    return call


_compat = _bind("compat", "iipppd")
_remove = _bind("remove_points", "ippip")
_cloud_native = _bind("clouds", "iipd" + "p" * 8)
_many = _bind("solve_many", "ii" + "p" * 11)
_transport = _bind("transport", "iii" + "p" * 12)
_congruent = _bind("select_rigid", "iiippp")
_guides = _bind("guides", "ii" + "p" * 11)
_laplace = _bind("laplace", "ii" + "p" * 8)
_trees = _bind("tree_angles", "iiiipppppp")


def _mask(z, tol):
    k, n = z.shape
    mask = np.zeros((n, n), bool)
    _compat(k, n, np.ascontiguousarray(z.real), np.ascontiguousarray(z.imag), mask, tol)
    return mask


def _edges(z, offsets):
    k, n = z.shape
    feat = np.column_stack((z.real.T, z.imag.T)) / np.sqrt(k)
    nbr = cKDTree(feat).query(feat, k=min(n, 18), workers=4)[1]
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
    enc = np.unique(
        (np.minimum(pair[:, 0], pair[:, 1]) * n + np.maximum(pair[:, 0], pair[:, 1])).astype(np.int32)
    )
    ii, jj = np.divmod(enc, n)
    i, j = ii[ii != jj], jj[ii != jj]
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
    phi = np.empty((len(r), n))
    cost = np.empty((len(r), len(i)))
    denom = np.maximum(w, 1.0e-8)
    for it, u in enumerate(r):
        v = u * w
        phi[it] = np.angle(_sum(i, v, n) + _sum(j, v, n))
        unit = np.exp(1j * phi[it])
        err = abs(unit[i] - unit[j])
        cost[it] = (1 + 0.8 * err**2) / denom
    phi[:, known] = turn[:, known]
    _trees(
        n, len(i), len(r), root, i, j, known, cost, phi, np.empty((len(r), len(i) + 10 * n), np.int32)
    )
    if not known.any():
        phi -= 2 * np.pi * np.rint(phi.mean(axis=1, keepdims=True) / (2 * np.pi))
    return phi


def _clouds(z, tol):
    k, n = z.shape
    mask = _mask(z, tol)
    group = np.empty(n, np.int64)
    cuts = np.empty(n + 1, np.int64)
    rotations = np.empty((n // 6 + 1, k), complex)
    ng = _cloud_native(
        k,
        n,
        z,
        tol,
        mask,
        np.ones(n, bool),
        mask.sum(0, dtype=np.int64),
        np.empty(n + 2, np.int64),
        group,
        cuts,
        rotations,
        np.arange(n + 1) ** 0.7,
    )
    parts = []
    U = []
    C = []
    if ng:
        inds = group[: cuts[ng]]
        boundaries = cuts[:ng]
        sizes = np.diff(cuts[: ng + 1])
        member = np.repeat(np.arange(ng), sizes)
        selected = z[:, inds]
        centers = np.add.reduceat(selected, boundaries, axis=1) / sizes
        diff = selected - centers[:, member]
        spread = np.sqrt(np.add.reduceat(abs(diff) ** 2, boundaries, axis=1) / sizes).mean(0)
        for g in np.flatnonzero(spread > tol * 6):
            ids = group[cuts[g] : cuts[g + 1]]
            parts.append(ids)
            U.append(rotations[g])
            C.append(z[:, ids].mean(1))
    return parts, np.array(C).T, np.array(U).T


def _tri(fac, rhs):
    L, U = fac.L, fac.U
    n = rhs.shape[1]
    cols = len(rhs) * 2
    L.sort_indices()
    U.sort_indices()
    if (L.indices[L.indptr[:-1]] != np.arange(n)).any() or (
        U.indices[U.indptr[1:] - 1] != np.arange(n)
    ).any():
        raise ArithmeticError("Unexpected sparse factor diagonal")
    data = np.ascontiguousarray(rhs.T)
    out = np.empty_like(data)
    mem = np.empty(((cols + 15) // 16, n, 16))
    _many(
        n,
        cols,
        fac.perm_r,
        fac.perm_c,
        L.indptr,
        L.indices,
        L.data,
        U.indptr,
        U.indices,
        U.data,
        data,
        out,
        mem,
    )
    return out.T


def _pieces(z):
    # Congruence over the entire sequence. Grow a body from a long
    # invariant baseline, then check oriented motion, not just distances.
    ids = np.empty(z.shape[1], np.int64)
    m = _mask(z, 0.0)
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
        count = _congruent(z.shape[1], z.shape[0], i, z, u, ids)
        good = ids[:count].copy()
        C = z[:, good].mean(axis=1)
        U = (z[:, good] - C[:, None]) @ (z[0, good] - C[0]).conj()
        parts.append(good)
        centers.append(C)
        spins.append(U / abs(U))
        _remove(z.shape[1], m, degree, len(parts[-1]), parts[-1])
    return parts, np.array(centers).T, np.array(spins).T


def _joints(z, t, parts, C, U, tol):
    k, n = z.shape
    m = len(parts)
    if m == 0:
        return {}, []
    sizes = np.array([len(g) for g in parts])
    subs = np.concatenate(parts)
    starts = sizes.cumsum() - sizes
    dr = z[:, subs] - np.repeat(C, sizes, axis=1)
    radius = np.sqrt(np.add.reduceat(abs(dr) ** 2, starts, axis=1) / sizes).mean(0)
    sigma = tol / np.sqrt(np.maximum(1, sizes / (5 if tol > 0.15 else 1)))
    # A root's centroid is a linear translation plus a rotating vector.
    origin = []
    nodes = {}
    H = np.column_stack((np.ones(k), t))
    # Orthogonal projection lower bound on the least squares residual.
    # Including the rotation column can only decrease the minimum. Refit
    # every candidate in the enlarged tolerance band with the original SVD.
    proj = np.eye(k) - H @ np.linalg.pinv(H)
    pu = proj @ U
    pc = proj @ C
    coeff = np.sum(pu.conj() * pc, axis=0) / np.maximum(1.0e-28, np.sum(abs(pu) ** 2, axis=0))
    low = np.sqrt(np.mean(abs(pc - pu * coeff) ** 2, axis=0))
    variation = np.std(U, axis=0)
    for a in np.flatnonzero(low < 0.001 + 1.6 * tol):
        x = np.column_stack((H, U[:, a]))
        if variation[a] < max(1.0e-8, 2 * sigma[a] / radius[a]):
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
    anchor = known * 1.0e6 if known.any() else weight * strength.mean() * 12
    ptr = np.empty(n + 1, np.int32)
    col = np.empty(n + 2 * len(i), np.int32)
    data = np.empty(len(col))
    _laplace(n, len(i), i, j, strength, anchor, ptr, col, data, np.empty(n, np.int32))
    matrix = csc_matrix((data, col, ptr), shape=(n, n))
    fac = splu(
        matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
    )
    # Reconstruct all non-key exposures in a single call. The native
    # loop accumulates incidence contributions in original edge order.
    left = np.searchsorted(times[1:-1], q)
    idx = np.flatnonzero(~np.isin(q, times))
    if not len(idx):
        return
    l = left[idx]
    a = (q[idx] - times[l]) / (times[l + 1] - times[l])
    s = a * a * (3 - 2 * a)
    cut = np.searchsorted(l, np.arange(len(times))).astype(np.int32)
    rhs = np.zeros((len(l), n), complex)
    grad = np.empty_like(rhs)
    _transport(
        n,
        len(i),
        len(times) - 1,
        i,
        j,
        pen,
        np.ascontiguousarray(d),
        np.ascontiguousarray(mag),
        strength,
        theta,
        ratio,
        cut,
        s,
        rhs,
        grad,
    )
    if known.any():
        rhs[:, known] += result[np.ix_(idx, known)] * 1.0e6
    else:
        radius = abs(z - path[:, None])
        trust = 1 / (1 + (radius.std(0) / (0.02 * radius.mean(0) + 0.05)) ** 2)
        center = path[l] + a * (path[l + 1] - path[l])
        v = z - path[:, None]
        swing = np.angle(v[1:] * v[:-1].conj())
        swing += 2 * np.pi * np.rint((theta - swing) / (2 * np.pi))
        _guides(
            n, len(times) - 1, v, center, np.angle(v), swing, radius, theta, trust, anchor, cut, s, rhs
        )
    cur = _tri(fac, rhs)
    edge = j[pen]
    g = cur[:, edge] - cur[:, edge - 1]
    bound = 0.68 * np.minimum(mag[:-1, pen], mag[1:, pen])[l]
    if np.any(abs(g) < bound):
        ref = grad[:, edge]
        unit = np.exp(1j * np.angle(np.where(abs(g) > 1.0e-9, g, ref)))
        corrected = g + unit * np.maximum(bound - abs(g), 0)
        shift = np.zeros_like(cur)
        shift[:, edge] = corrected - g
        shift = np.cumsum(shift, axis=1)
        sizes = np.diff(offsets)
        group = np.repeat(np.arange(len(sizes)), sizes)
        cur += shift - (np.add.reduceat(shift, offsets[:-1], axis=1) / sizes)[:, group]
    result[idx] = cur
