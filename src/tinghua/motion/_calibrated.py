"""Estimate distortion and observation precision from a single set of boundary traces.

The cyclic observation and final time propagation are N's. Here we marginalise out
linearised shape modes, then test held-out 2D residuals in observation space.
"""

import numpy as np
from scipy.linalg import eigh, qr

from ._outline import _Basis, _initial, _Measure, _samples


def _decompose(d, m):
    size = 2 * d + m
    A = np.zeros((size, 4 + m))
    A[0, 0] = 1.0
    A[d, 1] = 1.0
    A[1, 2] = A[d + 2, 2] = 1.0
    A[2, 3] = -1.0
    A[d + 1, 3] = 1.0
    A[2 * d :, 4:] = np.eye(m)
    B = np.zeros((size, 2))
    B[1, 0] = 1.0
    B[d + 2, 0] = -1.0
    B[2, 1] = B[d + 1, 1] = 1.0
    C = np.eye(size)[:, np.r_[3:d, d + 3 : 2 * d]]
    return A, B, C


def _evidence(y, J, weights, modes, spin):
    # Eliminate translation, common turn, scale and phase. In the orthogonal
    # complement, compare a similarity, affine strain and several elastic priors.
    A, B, C = modes
    T = J @ A
    w = np.repeat(np.sqrt(weights), 2)
    U = qr(w[:, None] * T, mode="full", check_finite=False)[0][:, T.shape[1] :]
    H = U.T * w
    Y = H @ y
    g = H @ J
    shear = g @ B
    bend = g @ C
    L = shear @ shear.T
    D = bend @ bend.T
    strength = np.r_[0.0, np.geomspace(0.0002, 1100, 19)]
    best = np.inf
    # Zero elastic variance also covers the rigid and affine hypotheses.
    for affine, elastic in [(1.0, 0.0), (5.0, 1.0), (0.5, 1.0), (0.04, 1.0)]:
        eig, Q = eigh(affine * L + elastic * D, check_finite=False, driver="evd")
        denom = 1.0 + strength[:, None] * np.maximum(eig, 0.0)
        energy = (1.0 / denom) @ ((Q.T @ Y) ** 2)
        var = np.maximum(energy / len(Y), 0.00028**2)
        loss = np.sum(np.log(denom), axis=1) + len(Y) * np.log(var) + energy / var
        idx = int(np.argmin(loss))
        if loss[idx] < best:
            best = loss[idx]
            gain = affine * strength[idx], elastic * strength[idx]
            sigma = np.sqrt(var[idx])
            R = Q.T @ H
            precision = R.T @ (R / denom[idx, :, None])
    # Conditional error for holding back both coordinates of each point at once.
    r = precision @ y
    a = np.diag(precision)[::2]
    b = np.diag(precision, 1)[::2]
    c = np.diag(precision)[1::2]
    rx, ry = r[::2], r[1::2]
    det = np.maximum(a * c - b * b, 1.0e-20)
    dx = (c * rx - b * ry) / det
    dy = (a * ry - b * rx) / det
    z = np.sqrt(np.maximum(0.0, rx * dx + ry * dy)) / sigma
    # A small, smooth residual field is preferred unless the guide actually
    # supports extra degrees of freedom. Free coordinates are refit at the end.
    g = J.T @ r
    value = gain[0] * (B @ (B.T @ g)) + gain[1] * (C @ (C.T @ g))
    # For a circular boundary a cyclic relabelling and a turn have the
    # same first derivative. An unobserved pose should not spin the texture.
    prior = np.zeros(T.shape[1])
    prior[3] = max(sigma, 0.00065) / spin
    free = np.linalg.lstsq(
        np.vstack((w[:, None] * T, prior)), np.r_[w * (y - J @ value), 0.0], rcond=1.0e-6
    )[0]
    return value + A @ free, z, np.hypot(dx, dy), float(sigma), gain


def _calibrate(polys, guides, ctrl, *, radius):
    ph, r = _initial(polys[0], guides[0])
    basis = _Basis(ctrl)
    obs = [_Measure(a, len(b), basis) for a, b in zip(polys, guides)]
    target = np.concatenate(guides)
    dim = obs[0].B.shape[1]
    phases = [ph] + [_initial(z, g, np.angle(r))[0] for z, g in zip(polys[1:], guides[1:])]
    modes = _decompose(dim, len(phases))
    radii = [abs(_samples(z, 128)) for z in polys]
    spin = 0.025 + min(0.34, 3.0 * max(v.std() for v in radii))
    if spin < 0.10:
        # Close to radial symmetry, choose the phase of minimum observed
        # world-space turn as the first iterate, even with a perturbed guide.
        a = _samples(polys[0], len(guides[0]) * 32)
        y = guides[0] - guides[0].mean()
        index = (np.arange(len(a))[:, None] + np.arange(len(y)) * 32) % len(a)
        errors = np.mean(abs(a[index] - y) ** 2, axis=1)
        ph = phases[0] = np.argmin(errors) / len(a)
        r = 1.0 + 0j
        for j in range(1, len(polys)):
            phases[j] = _initial(polys[j], guides[j], 0.0)[0]
    val = np.zeros(2 * dim + len(phases))
    from ._outline import _at

    c = np.mean(guides[0]) - r * _at(polys[0], ph + obs[0].t).mean()
    val[:3] = c.real, r.real, -r.imag
    val[dim : dim + 3] = c.imag, r.imag, r.real
    val[2 * dim :] = phases
    weight = np.ones(len(target))
    keep = np.ones_like(weight)

    def sample(x):
        A = np.zeros((len(target), len(val)), complex)
        w = x[:dim] + 1j * x[dim : 2 * dim]
        pts = []
        k = 0
        for i, o in enumerate(obs):
            p, a, b, t = o.eval(w, x[2 * dim + i], True)
            A[k : k + len(p), :dim] = a
            A[k : k + len(p), dim : 2 * dim] = b
            A[k : k + len(p), 2 * dim + i] = t
            pts.append(p)
            k += len(p)
        return np.stack((A.real, A.imag), axis=1).reshape(-1, len(val)), np.concatenate(pts)

    for step in range(10):
        J, g = sample(val)
        # Estimate absolute linearised shape parameters, preserving the phase branch.
        y = (target - g).view(float) + J @ val
        change, z, err, scale, gain = _evidence(y, J, weight, modes, spin)
        dv = change - val
        turn = max(
            np.max(abs(dv[2 * dim :])) / 0.025, np.linalg.norm(dv[[1, 2, dim + 1, dim + 2]]) / 0.38, 1.0
        )
        val += dv / turn
        if step in (1, 3, 5):
            # Use a low exclusion probability, and never erase the observation itself.
            # Differential arclength at a sharp bend is also sensitive to knot sampling.
            odd = (z > 3.6) & (radius * err > 1.7)
            keep[odd] = np.minimum(keep[odd], np.clip((1.3 / z[odd]) ** 4, 0.002, 0.1))
            weight = keep.copy()
        if step >= 5 and np.linalg.norm(dv) < 1.0e-6:
            break
    w = val[:dim] + 1j * val[dim : 2 * dim]
    return basis.at(ctrl) @ w
