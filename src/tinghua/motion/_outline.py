"""Fit equidistant contour observations to an editable material."""

import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

_TAU = 2 * np.pi


def _z(a):
    return a[:, 0] + 1j * a[:, 1]


def _coords(z):
    return np.column_stack((z.real, z.imag))


def _area(z):
    return np.vdot(z - z[0], np.roll(z, -1) - z[0]).imag


def _loop(a):
    z = _z(a)
    z = z[abs(z - np.roll(z, 1)) > 1.0e-11]
    if _area(z) < 0:
        z = z[::-1]
    return np.roll(z, -np.argmin(z))


def _knots(z):
    d = np.r_[0.0, np.cumsum(abs(np.roll(z, -1) - z))]
    return d / d[-1]


def _at(z, u):
    return np.interp(u % 1.0, _knots(z), np.r_[z, z[0]])


def _samples(z, n):
    return _at(z, np.arange(n) / n)


def _unit(z):
    return z / np.maximum(1.0e-14, abs(z))


def _tangent(z):
    return _unit(np.roll(z, -1, axis=-1) - np.roll(z, 1, axis=-1))


def _initial(z, y, theta=None):
    """Choose the starting phase in the continuous polygon, not a vertex.
    The guide is timed by equal arclength, not by its shorter chord lengths.
    """
    n = len(y)
    q = y - y.mean()
    q = q / q.std()
    u = np.arange(n) / n
    tangent = _tangent(q)

    def loss(h):
        a = _at(z, np.asarray(h)[..., None] + u)
        a = a - a.mean(axis=-1, keepdims=True)
        a /= a.std(axis=-1, keepdims=True)
        cross = np.mean(a.conj() * q, axis=-1)
        angle = np.angle(cross) if theta is None else theta
        r = np.exp(-1j * angle)
        edge = np.mean(_tangent(a).conj() * tangent, axis=-1)
        return 1.0 - (cross * r).real + 0.037 * (1.0 - (edge * r).real) + 0.008 * (1.0 - np.cos(angle))

    step = 1.0 / (n * 12)
    centre = np.argmin(loss(np.arange(n * 12) * step)) * step
    phase = minimize_scalar(
        loss, method="bounded", bounds=(centre - step, centre + step), options={"xatol": 1.0e-10}
    ).x
    x = _at(z, phase + u)
    r = np.vdot(x - x.mean(), y - y.mean()) / np.sum(abs(x - x.mean()) ** 2)
    return phase, r


def _K(a, b):
    d = cdist(_coords(a), _coords(b), "sqeuclidean")
    return 0.5 * d * np.log(np.maximum(d, 1.0e-28))


def _P(z):
    return np.column_stack((np.ones(len(z)), z.real, z.imag))


class _Basis:
    """2-D thin-plate spline, separating the affine nullspace from bending."""

    def __init__(self, controls):
        self.c = controls
        P = _P(controls)
        Q = np.linalg.qr(P, mode="complete")[0][:, 3:]
        K = _K(controls, controls)
        val, V = eigh(Q.T @ K @ Q, check_finite=False)
        good = val > 1.0e-10
        self.L = Q @ (V[:, good] / np.sqrt(val[good]))
        self.remove = np.linalg.lstsq(P, K @ self.L, rcond=None)[0]

    def at(self, z):
        P = _P(z)
        return np.column_stack((P, _K(z, self.c) @ self.L - P @ self.remove))


class _Measure:
    """Differentiate the equiarclength observation of a warped polygon.

    Moving a control changes the curve *and* the cumulative distances used to
    sample it. The latter contributes a tangential term at each observation.
    """

    def __init__(self, poly, n, basis):
        self.B = basis.at(np.r_[poly, poly[0]])
        self.dB = np.diff(self.B, axis=0)
        self.t = np.arange(n) / n

    def eval(self, w, phase, derivative):
        z = self.B @ w
        edges = np.diff(z)
        lengths = abs(edges)
        d = np.r_[0.0, np.cumsum(lengths)]
        u = (phase + self.t) % 1.0
        s = u * d[-1]
        i = np.searchsorted(d, s, side="right").clip(1, len(z) - 1) - 1
        h = (s - d[i]) / np.maximum(lengths[i], 1.0e-14)
        y = z[i] + h * edges[i]
        if not derivative:
            return y
        dirn = _unit(edges)
        v = dirn[i, None]
        f = h[:, None]

        def tangential(vec):
            slopes = vec[:, None] * self.dB
            cum = np.zeros_like(self.B)
            np.cumsum(slopes, axis=0, out=cum[1:])
            return v * (u[:, None] * cum[-1] - cum[i] - f * slopes[i])

        b = self.B[i] + self.dB[i] * f
        return y, b + tangential(dirn.real), 1j * b + tangential(dirn.imag), v[:, 0] * d[-1]


def _fit(polys, guides, ctrl):
    phase, r = _initial(polys[0], guides[0])
    # If a common similarity actually explains both perimeters down to the
    # accuracy of chord discretisation, do not invent local shear.
    u = np.arange(len(guides[0])) / len(guides[0])
    target = guides[0] - guides[0].mean()

    def similarity(h):
        x = _at(polys[0], u + h)
        x = x - x.mean()
        rot = np.vdot(x, target) / np.vdot(x, x)
        return np.mean(abs(rot * x - target) ** 2), rot

    span = 1.0 / len(u)
    h = minimize_scalar(
        lambda h: similarity(h)[0],
        bounds=(phase - span, phase + span),
        method="bounded",
        options={"xatol": 1.0e-12},
    ).x
    mse, rigid = similarity(h)
    if mse < 8.0e-7:
        offset = guides[0].mean() - rigid * _at(polys[0], u + h).mean()
        if len(polys) == 1:
            return offset + rigid * ctrl
        v = np.arange(len(guides[1])) / len(guides[1])
        start = _initial(polys[1], guides[1], np.angle(rigid))[0]

        def inner(h):
            return np.mean(abs(offset + rigid * _at(polys[1], v + h) - guides[1]) ** 2)

        if minimize_scalar(inner, bounds=(start - span, start + span), method="bounded").fun < 8.0e-7:
            return offset + rigid * ctrl
    phases = [phase]
    for z, y in zip(polys[1:], guides[1:]):
        phases.append(_initial(z, y, np.angle(r))[0])
    basis = _Basis(ctrl)
    measures = [_Measure(z, len(y), basis) for z, y in zip(polys, guides)]
    d = measures[0].B.shape[1]
    n = 2 * d + len(phases)
    x = np.zeros(n)
    a = np.mean(guides[0]) - r * _at(polys[0], phase + measures[0].t).mean()
    x[:3] = [a.real, r.real, -r.imag]
    x[d : d + 3] = [a.imag, r.imag, r.real]
    x[2 * d :] = phases
    ident = np.zeros_like(x)
    refturn = _unit(r)
    ident[1] = ident[d + 2] = refturn.real
    ident[2] = -refturn.imag
    ident[d + 1] = refturn.imag
    # Penalize bending energy and weakly prefer a low-strain update. There
    # is no cost for translation and no preference for a particular phase.
    R = np.eye(n) * 0.0016
    R[[0, d], [0, d]] = 0.0
    R[2 * d :, 2 * d :] = 0.0
    # A nearly round boundary leaves its tangential phase underconstrained.
    # Stabilise the free spin around the initial whole-shape fit.
    z = _samples(polys[0], 128)
    z -= z.mean()
    circularity = abs(np.mean(z * z)) / np.mean(abs(z) ** 2)
    angle_weight = 0.002 + 0.033 * np.exp(-((circularity / 0.18) ** 2))
    for i, j, sl, sk in [(1, d + 2, 0.002, 0.008), (d + 1, 2, 0.008, angle_weight)]:
        R[i, i] = R[j, j] = (sl + sk) * 0.5
        R[i, j] = R[j, i] = (sl - sk) * 0.5
    # Penalise nonuniform arclength strain. Without this term the perimeter
    # can be correct while marks slide arbitrarily far along a bending edge.
    edges = []
    for measure, z in zip(measures, polys):
        lengths = abs(np.roll(z, -1) - z)
        p = _samples(z, 128)
        p -= p.mean()
        elongation = abs(np.mean(p * p)) / np.mean(abs(p) ** 2)
        scale = (0.059 + 0.255 * elongation**2) * np.sqrt(lengths / lengths.sum())
        edges.append((measure.dB / lengths[:, None], scale))

    def strain(w, jac):
        total = 0.0
        normal = np.zeros((n, n))
        gradient = np.zeros(n)
        for base, s in edges:
            edge = base @ w
            amp = abs(edge)
            target = np.average(amp, weights=s * s)
            e = s * (amp - target)
            total += e @ e
            if jac:
                v = _unit(edge)
                m = np.column_stack((base * v.real[:, None], base * v.imag[:, None]))
                m -= np.average(m, axis=0, weights=s * s)
                m *= s[:, None]
                normal[: 2 * d, : 2 * d] += m.T @ m
                gradient[: 2 * d] += m.T @ e
        return total, normal, gradient

    def objective(x, jac):
        w = x[:d] + 1j * x[d : 2 * d]
        allr = []
        J = np.zeros((sum(map(len, guides)), n), complex) if jac else None
        k = 0
        for i, (obs, y) in enumerate(zip(measures, guides)):
            v = obs.eval(w, x[2 * d + i], jac)
            if jac:
                v, b, c, t = v
                J[k : k + len(y), :d] = b
                J[k : k + len(y), d : 2 * d] = c
                J[k : k + len(y), 2 * d + i] = t
                k += len(y)
            allr.append(v - y)
        e = np.concatenate(allr)
        p = x - ident
        extra, H, dg = strain(w, jac)
        return np.vdot(e, e).real + p @ R @ p + extra, e, J, H, dg

    # Gauss-Newton with a monotone line search at corners.
    damping = 2.0e-5
    for _ in range(16):
        loss, e, J, H, dg = objective(x, True)
        A = J.real.T @ J.real + J.imag.T @ J.imag + R + H
        b = J.real.T @ e.real + J.imag.T @ e.imag + R @ (x - ident) + dg
        A.flat[:: n + 1] += damping
        step = solve(A, b, assume_a="pos", check_finite=False)
        if b @ step < 1.0e-12:
            break
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = x - step * scale
            value = objective(candidate, False)[0]
            if value < loss:
                x = candidate
                damping = max(1.0e-7, damping * 0.35)
                break
        else:
            damping *= 20
        if value <= loss and loss - value < max(2.0e-12, loss * 3.0e-7):
            break
    w = x[:d] + 1j * x[d : 2 * d]
    return basis.at(ctrl) @ w


def _window(t):
    # A smooth path deviation with fixed end drawings. Include both
    # world time and eased phase since exposure timing is not observed.
    p = t * t * (3.0 - 2 * t)
    return 0.56 * np.sin(np.pi * t) + 0.25 * 4 * t * (1.0 - t) + 0.19 * np.sin(np.pi * p)


def _timing(times, paths, ctrl, adjusted, t0, radius):
    """Look for a small common phase mismatch. A symmetric easing change
    has almost zero leverage at halfway. Use it only when essentially the
    entire observation agrees with one small along-track time shift.
    """
    q = times - 0.5
    design = np.column_stack((np.ones_like(q), q, q * q, q**3))
    coef = np.linalg.lstsq(design, np.array(paths) / radius, rcond=None)[0]
    v = coef[1]
    norm2 = np.vdot(v, v).real
    if norm2 < 1.0e-10:
        return np.zeros_like(paths)
    obs = adjusted - ctrl
    along = np.vdot(v, obs).real / norm2
    b0 = t0 * (1 - t0) * (2 * t0 - 1)
    if b0 == 0.0:
        # Exactly at halfway the symmetric timing mode is unobservable.
        return np.zeros_like(paths)
    relative = abs(along / b0)
    rms = np.sqrt(np.mean(abs(obs - along * v) ** 2))
    signal = np.sqrt(np.mean(abs(along * v) ** 2))
    # Unobservable at low signal, or when shape change dominates timing.
    trust = (signal**2 / (signal**2 + 0.00018**2)) / (1 + (relative / 0.76) ** 8)
    trust /= 1 + (rms / max(0.00028, 0.58 * signal)) ** 4
    b = times * (1 - times) * (2 * times - 1)
    w = (b / b0 - _window(times) / _window(t0)) * along * trust
    velocity = v + 2 * q[:, None] * coef[2] + 3 * q[:, None] ** 2 * coef[3]
    return w[:, None] * (0.52 * velocity + 0.48 * v)
