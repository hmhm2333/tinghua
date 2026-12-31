"""Robust contour fit with noise and phase uncertainty."""

import numpy as np
from scipy.linalg import solve as positive_solve
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar

from ._outline import _area, _at, _knots, _unit, _window


def _xy(z):
    return np.stack((z.real, z.imag), -1)


def _z(x):
    return x[..., 0] + 1j * x[..., 1]


def _length(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))


def _rot(h):
    s, c = np.sin(h), np.cos(h)
    return np.array([[c, s], [-s, c]])


def _theta(A):
    return np.arctan2(A[0, 1] - A[1, 0], A[0, 0] + A[1, 1])


def _poly(x):
    return np.column_stack((np.ones(len(x)), x))


class Loop:
    def __init__(self, x):
        keep = _length(x - np.roll(x, 1, axis=0)) > 1.0e-12
        self.x = x[keep]
        p = _z(self.x)
        q = np.roll(p, -1)
        self.z = np.r_[p, p[0]]
        lengths = abs(q - p)
        self.s = np.r_[0.0, lengths.cumsum()]
        self.L = self.s[-1]
        self.s /= self.L
        self.area = np.vdot(p, q).imag * 0.5
        self.c = np.sum(lengths * (p + q)) / (2 * self.L)
        a = p - self.c
        b = q - self.c
        self.R = np.sqrt(np.dot(lengths, abs(a) ** 2 + abs(b) ** 2 + (a * b.conj()).real) / (3 * self.L))

    def sample(self, u):
        return np.interp(u % 1.0, self.s, self.z)

    def uniform(self, n):
        return _xy(self.sample(np.arange(n) / n))


class Basis:
    """Whiten thin-plate bending energy, projecting out affine functions."""

    def __init__(self, loops):
        x = np.vstack([r.uniform(36 if i == 0 else 22) for i, r in enumerate(loops)])
        self.ctrl = x
        P = _poly(x)
        Q = np.linalg.qr(P, mode="complete")[0][:, 3:]
        K = self.kernel(x)
        w, V = np.linalg.eigh(Q.T @ K @ Q)
        keep = w > 1.0e-8
        self.coef = (Q @ V[:, keep]) / np.sqrt(w[keep])
        self.proj = np.linalg.lstsq(P, K @ self.coef, rcond=None)[0]

    def kernel(self, x):
        d = (x[:, None, 0] - self.ctrl[:, 0]) ** 2 + (x[:, None, 1] - self.ctrl[:, 1]) ** 2
        return 0.5 * d * np.log(np.maximum(d, 1.0e-300))

    def matrix(self, x):
        p = _poly(x)
        g = self.kernel(x) @ self.coef - p @ self.proj
        return np.column_stack((p, g))

    def field(self, c):
        # Compress to two output coordinates before evaluating dense ink.
        lin = c[:3] - self.proj @ c[3:]
        w = self.coef @ c[3:]

        def warp(x):
            return _poly(x) @ lin + self.kernel(x) @ w

        return warp


def _phase(rings, target, full, prior=0.0, bias=0.00054):
    # Use the outer contour's phase to hypothesize similarity motions.
    # A hole helps disambiguate symmetric outlines and near-circular turns.
    a = rings[0]
    z = _z(target[0])
    n = len(z)
    center = z.mean()
    y = z - center
    area = np.vdot(z, np.roll(z, -1)).imag
    sign = 1 if a.area * area >= 0 else -1
    t = np.arange(n) / n
    h = np.arange(768 if full else 256) / (768 if full else 256)

    def trial(shift):
        p = a.sample(np.asarray(shift)[..., None] + sign * t)
        c = p.mean(-1)
        x = p - c[..., None]
        f = (x.conj() * y).sum(-1) / np.maximum((abs(x) ** 2).sum(-1), 1.0e-16)
        b = center - f * c
        err = np.mean(abs(x * f[..., None] - y) ** 2, -1)
        return err, b, f

    e, c, f = trial(h)
    radius2 = np.mean(abs(y) ** 2)
    cost = e + radius2 * (bias if full else 0.004) * np.angle(f * np.exp(-1j * prior)) ** 2
    if len(rings) > 1:
        inn = rings[1]
        v = _z(target[1])
        cost += 0.66 * abs(c + inn.c * f - v.mean()) ** 2
        src = inn.sample(np.arange(64) / 64)
        pred = c[:, None] + f[:, None] * src
        # Compare the centered second moment of the hole, independently
        # of its start and of its traversal direction.
        moment = np.mean((pred - pred.mean(1)[:, None]) ** 2, axis=1)
        cost += 0.25 * abs(moment - np.mean((v - v.mean()) ** 2)) ** 2 / (inn.R**2 + 0.02)
    j = int(np.argmin(cost))
    best = h[j]
    if full:
        best = minimize_scalar(
            lambda k: trial(k)[0],
            bounds=(best - 0.015, best + 0.015),
            method="bounded",
            options={"xatol": 1.0e-11},
        ).x
    _, b, m = trial(best)
    params = np.array([[b.real, b.imag], [m.real, m.imag], [-m.imag, m.real]])
    phases = [best]
    sides = [sign]
    for r, pts in zip(rings[1:], target[1:]):
        v = _z(pts)
        side = 1 if r.area * np.vdot(v, np.roll(v, -1)).imag >= 0 else -1
        d = side * np.arange(len(v)) / len(v)
        score = np.mean(abs(b + m * r.sample(h[:, None] + d) - v) ** 2, axis=1)
        phases.append(h[np.argmin(score)])
        sides.append(side)
    return params, np.array(phases), sides


def _measure(B, T, phase, axis, need_jac):
    # The geometric observations are samples at known fractions of the
    # *deformed* perimeter, not a polygon to match by nearest vertices.
    y = B @ T
    edge = np.roll(y, -1, axis=0) - y
    length = np.maximum(_length(edge), 1.0e-15)
    total = np.r_[0.0, length.cumsum()]
    s = (axis + phase) % 1.0
    d = s * total[-1]
    i = np.searchsorted(total, d, side="right") - 1
    i = np.minimum(i, len(y) - 1)
    u = (d - total[i]) / length[i]
    out = y[i] + u[:, None] * edge[i]
    if not need_jac:
        return out
    tangent = edge / length[:, None]
    V = np.roll(B, -1, axis=0) - B
    # d |e| = unit(e) . de. Differentiate the prefix of edge lengths
    # and the total perimeter before differentiating the sample position.
    grad = (V[:, :, None] * tangent[:, None, :]).reshape(len(B), -1)
    prefix = np.empty((len(B) + 1, grad.shape[1]))
    prefix[0] = 0
    np.cumsum(grad, axis=0, out=prefix[1:])
    slip = s[:, None] * prefix[-1] - prefix[i] - u[:, None] * grad[i]
    base = B[i] + u[:, None] * V[i]
    J = tangent[i, :, None] * slip[:, None, :]
    J[:, 0, 0::2] += base
    J[:, 1, 1::2] += base
    return out, J.reshape(2 * len(i), -1), (tangent[i] * total[-1]).ravel()


def _noise(guide):
    # Consecutive chord lengths are nearly constant on a smooth arc.
    # Their first difference has variance approximately 6*sigma**2.
    hi = []
    diff = []
    for p in guide:
        d = _length(np.roll(p, -1, axis=0) - p)
        hi.extend(abs(d - np.median(d)))
        diff.extend(abs(d - np.roll(d, 1)))
    return min(np.median(hi) / 0.954, np.median(diff) / 1.652)


def _positive(H, g):
    return positive_solve(H, g, assume_a="pos", check_finite=False)


class Fit:
    def __init__(self, rings, target, sides, basis):
        self.rings = rings
        self.B = [_poly(r.x) if basis is None else basis.matrix(r.x) for r in rings]
        self.target = target
        self.axis = [s * np.arange(len(v)) / len(v) for s, v in zip(sides, target)]
        self.m = 2 * self.B[0].shape[1]
        self.n = self.m + len(target)
        self.angles = []
        # Penalize stretch differences among intervals, with a stronger
        # prior for long slender objects. Do not penalize uniform scale.
        if basis is not None:
            for r in rings:
                z = r.sample(np.arange(96) / 96)
                v = z - z.mean()
                elongated = abs(np.mean(v**2)) / np.mean(abs(v) ** 2)
                p = basis.matrix(_xy(z))
                gradient = (np.roll(p, -1, axis=0) - p) / abs(np.roll(z, -1) - z)[:, None]
                self.angles.append((gradient, (0.059 + 0.255 * elongated**2) ** 2 / len(p)))

    def eval(self, x, grad=True):
        J = np.zeros((sum(v.size for v in self.target), self.n)) if grad else None
        w = x[: self.m].reshape(-1, 2)
        residual = []
        i = 0
        for k, (B, y, axis) in enumerate(zip(self.B, self.target, self.axis)):
            z = _measure(B, w, x[self.m + k], axis, grad)
            if grad:
                z, G, h = z
                J[i : i + y.size, : self.m] = G
                J[i : i + y.size, self.m + k] = h
                i += y.size
            residual.append((z - y).ravel())
        return np.concatenate(residual), J

    def solve(self, x, ref, params, weights, it):
        # Affine priors in independent shear, dilation and rotation modes.
        bend, shear, scale, spin = params
        m, n = self.m, self.n
        H = np.zeros((n, n))
        H[6:m, 6:m] = np.eye(m - 6) * bend
        for j, k, u, v in [(2, 5, scale, shear), (3, 4, shear, spin)]:
            H[j, j] = H[k, k] = 0.5 * (u + v)
            H[j, k] = H[k, j] = 0.5 * (u - v)
        stiffness = min(20.0, (bend / 0.0016) ** 0.46)

        def score(x, grad):
            w = x[:m].reshape(-1, 2)
            e, J = self.eval(x, grad)
            p = x - ref
            val = p @ H @ p + np.dot(weights * e, e)
            if grad:
                lhs = H + J.T @ (weights[:, None] * J)
                rhs = H @ p + J.T @ (weights * e)
            for V, b in self.angles:
                z = V @ w
                h = np.maximum(_length(z), 1.0e-12)
                diff = h - h.mean()
                f = stiffness * b
                val += f * np.dot(diff, diff)
                if grad:
                    G = (V[:, :, None] * (z / h[:, None])[:, None, :]).reshape(len(V), -1)
                    G -= G.mean(axis=0)
                    lhs[:m, :m] += f * (G.T @ G)
                    rhs[:m] += f * (G.T @ diff)
            return (val, lhs, rhs) if grad else val

        damp = 1.0e-6
        for _ in range(it):
            val, lhs, g = score(x, True)
            lhs.flat[:: n + 1] += damp * (1.0 + lhs.diagonal())
            delta = _positive(lhs, g)
            if delta @ g < 1.0e-14:
                break
            for step in (1.0, 0.5, 0.25, 0.125):
                trial = x - step * delta
                cost = score(trial, False)
                if cost < val:
                    x = trial
                    damp = max(1.0e-9, 0.35 * damp)
                    break
            else:
                damp *= 24.0
                if damp > 0.05:
                    break
                continue
            if val - cost < 1.0e-14 + val * 1.0e-8:
                break
        return x


def _uncertainty(e, J, m, guess, radius, guide):
    # Estimate sigma from residuals of a weak pilot fit. The diagonal
    # of (I-S)^2, not I-S, corrects for the pilot's own fitted parameters.
    Z = J.T @ J
    Z.flat[:: len(Z) + 1] += 1.0e-8
    Z[6:m, 6:m] += 0.023 * np.eye(m - 6)
    S = J @ _positive(Z, J.T)
    proj = np.eye(len(e)) - S
    gain = np.sqrt(np.maximum(0.035, np.sum(proj * proj, axis=1)))
    dev = (e / gain).reshape(-1, 2)
    estimated = np.median(_length(dev)) / np.sqrt(2.0 * np.log(2.0))
    # A real sharp corner can depress a chord. Compare the smoother
    # residuals to the robust irregularity of a run of chords.
    sigma = min(1.12 * estimated, 1.27 * guess, 0.42 * guess + 0.58 * estimated) * radius
    weights = np.ones_like(e)
    if sigma < 0.17:
        return 0.0, weights
    sigma = np.clip(sigma, 0.28, 1.375)
    # At most one gross miss per loop. Cross-check the strongest residual
    # in each against the Gaussian scale before dropping its two coordinates.
    score = _length(dev) * radius
    start = 0
    peaks = []
    for ring in guide:
        sub = score[start : start + len(ring)]
        idx = int(np.argmax(sub))
        peaks.append((start + idx, sub[idx], np.partition(sub, -2)[-2]))
        start += len(ring)
    bad = False
    corroborate = min(p[1] for p in peaks) > max(1.7, 3.1 * sigma)
    for j, peak, second in peaks:
        if corroborate and peak > max(1.9, 3.7 * sigma) and peak > 1.32 * second and sigma < 0.86:
            weights[2 * j : 2 * j + 2] = 0.0001
            bad = True
    if bad:
        sigma = 0.40
    return sigma / radius, weights


def _strength(y, free, mode, sigma, minimum, maximum):
    # Restricted likelihood of a random-effect block after projecting out
    # unpenalized motion and phase. Integrate over a logarithmic variance
    # grid rather than switching abruptly to one deformation family.
    Q = np.linalg.qr(free, mode="complete")[0][:, free.shape[1] :]
    z = (Q.T @ y) / sigma
    V = Q.T @ mode
    eig, U = np.linalg.eigh(V @ V.T)
    keep = eig > 1.0e-9
    a = eig[keep]
    if not len(a):
        return maximum
    obs = (U[:, keep].T @ z) ** 2
    vals = np.geomspace(minimum, maximum, 27)
    d = a[None, :] / vals[:, None]
    odds = -0.5 * np.sum(np.log1p(d) - obs * d / (1.0 + d), axis=1)
    mass = np.exp(odds - odds.max())
    return np.exp(np.average(np.log(vals), weights=mass))


def _priors(fit, x, ref, weights, sigma):
    if sigma == 0:
        return (0.00145, 0.005, 0.0015, 0.003)
    e, J = fit.eval(x)
    sw = np.sqrt(weights)
    J *= sw[:, None]
    # Linearized observation relative to a low-strain reference motion.
    y = J @ (x - ref) - sw * e
    m = fit.m
    free = np.column_stack((J[:, :6], J[:, m:]))
    D = J[:, 6:m]
    bend = _strength(y, free, D, sigma, 0.0017, 180.0)
    # Integrate out bending before estimating affine strain variance.
    L = np.linalg.cholesky(np.eye(len(y)) + D @ D.T / bend)
    U = solve_triangular(L, J, lower=True, check_finite=False)
    z = solve_triangular(L, y, lower=True, check_finite=False)
    iso = (U[:, 2] + U[:, 5]) * 0.7071067811865476
    shear = np.column_stack((U[:, 2] - U[:, 5], U[:, 3] + U[:, 4])) * 0.7071067811865476
    rot = (U[:, 3] - U[:, 4]) * 0.7071067811865476
    free = np.column_stack((U[:, :2], U[:, m:], rot))
    shape = _strength(z, np.column_stack((free, iso)), shear, sigma, 0.006, 240.0)
    scale = _strength(z, np.column_stack((free, shear)), iso[:, None], sigma, 0.002, 120.0)
    return bend, shape, scale, 0.003 + (sigma / 0.14) ** 2


def _fit(ref, obs, ctrl, radius):
    rings = [Loop(_xy(z)) for z in ref]
    target = [_xy(z) for z in obs]
    guess = _noise(target)
    seeds = []
    best = None
    # The alternative phase handles apparent major/minor axis exchanges.
    for bias in (0.0006, 0.055):
        T, h, sign = _phase(rings, target, True, bias=bias)
        if seeds and abs((h[0] - seeds[0] + 0.5) % 1.0 - 0.5) < 0.01:
            continue
        seeds.append(h[0])
        model = Fit(rings, target, sign, None)
        x = np.r_[T.ravel(), h]
        weights = np.ones(sum(g.size for g in target))
        x = model.solve(x, x, (0.0016, 0.04, 0.0, 0.0), weights, 8)
        z = model.solve(x, x, (0.0016, 1.0e-9, 0.0, 0.0), weights, 7)
        e, _ = model.eval(z, False)
        affine = z[:6].reshape(3, 2)
        if np.mean(e**2) < 1.0e-15 and np.linalg.det(affine[1:]) > 0:
            return _z(_poly(_xy(ctrl)) @ affine), 0.0
        a = _theta(x[2:6].reshape(2, 2))
        energy = np.mean(e**2) + 0.0004 * a * a + 0.01 * max(-np.linalg.det(affine[1:]), 0.0)
        if best is None or energy < best[0]:
            best = energy, x, sign, a
    _, x, sign, a = best
    # Work in a nearly unrotated frame for the scale/shear decomposition.
    R = _rot(a)
    basis = Basis(rings)
    fit = Fit(rings, [y @ R.T for y in target], sign, basis)
    m = fit.m
    x = np.r_[(x[:6].reshape(3, 2) @ R.T).ravel(), np.zeros(m - 6), x[6:]]
    prior = np.zeros(fit.n)
    prior[2] = prior[5] = 1.0
    pilot = fit.solve(x, prior, (0.023, 0.038, 0.013, 0.021), weights, 8)
    e, J = fit.eval(pilot)
    sigma, weights = _uncertainty(e, J, m, guess, radius, target)
    if weights.min() < 1.0:
        pilot = fit.solve(pilot, prior, (0.04, 0.05, 0.02, 0.025), weights, 6)
    params = _priors(fit, pilot, prior, weights, sigma)
    x = fit.solve(pilot, prior, params, weights, 11)
    # Re-linearize once at the denoised solution. This matters for a
    # small object whose few observed samples have appreciable leverage.
    if sigma:
        params = _priors(fit, x, prior, weights, sigma)
        x = fit.solve(x, prior, params, weights, 7)
    adjusted = _z(basis.field(x[:m].reshape(-1, 2))(_xy(ctrl)) @ R)
    if sigma:
        # Do not force a full edit when the original perimeter already
        # explains the marks. Account for the free phase in both models
        # by comparing their optimized residuals, retaining only evidence
        # in excess of a handful of fitted global parameters.
        base_loss = 0.0
        start = 0
        for r, y, axis in zip(rings, obs, fit.axis):
            use = weights[start : start + 2 * len(y) : 2]
            start += 2 * len(y)

            def cost(h):
                return np.sum(use * abs(r.sample(np.asarray(h)[..., None] + axis) - y) ** 2, axis=-1)

            grid = np.arange(256) / 256
            k = grid[cost(grid).argmin()]
            base_loss += minimize_scalar(cost, bounds=(k - 0.006, k + 0.006), method="bounded").fun
        residual, _ = fit.eval(x, False)
        evidence = (base_loss - weights @ (residual**2)) / (sigma * sigma)
        keep = 1.0 / (1.0 + np.exp(min(15.0, (8.0 - evidence) / 2.5)))
        adjusted = ctrl + keep * (adjusted - ctrl)
    return adjusted, sigma


def _phase_evidence(ref, obs, knots, velocity, sigma):
    # Estimate the only component the common timing model can explain,
    # while eliminating an independent perimeter phase on every ring.
    j = 0
    errors = []
    slopes = []
    for z, y, u in zip(ref, obs, knots):
        if _area(z) * _area(y) < 0:
            y = y[::-1]
        v = velocity[j : j + len(u)]
        j += len(u)
        p = np.arange(len(y)) / len(y)
        # Under the phase-only hypothesis the closest *absolute* position
        # determines the origin, otherwise this model should receive no trust.
        i = np.argmin(abs(z - y[0]))
        k = _knots(z)[i]
        g = k + np.linspace(-0.22, 0.22, 163)

        def sq(h):
            return abs(_at(z, np.asarray(h)[..., None] + p) - y) ** 2

        def cost(h):
            return np.sum(np.minimum(sq(h), max((4 * sigma) ** 2, 0.0009)), axis=-1)

        best = g[np.argmin(cost(g))]
        h = minimize_scalar(
            cost, bounds=(best - 0.004, best + 0.004), method="bounded", options={"xatol": 1.0e-10}
        ).x
        d = p + h
        err = y - _at(z, d)
        if np.max(abs(err)) > 3.9 * sigma:
            keep = np.arange(len(err)) != abs(err).argmax()
            d = d[keep]
            err = err[keep]
        du = 0.0001
        field = np.interp(_knots(z)[:-1], u, v, period=1.0)
        vel = (_at(z + du * field, d) - _at(z - du * field, d)) / (2 * du)
        tangent = _unit(_at(z, d + du) - _at(z, d - du))
        vel -= tangent * np.vdot(tangent, vel).real / len(tangent)
        errors.extend(err)
        slopes.extend(vel)
    e = np.array(errors)
    v = np.array(slopes)
    energy = max(np.vdot(v, v).real, 1.0e-16)
    along = np.vdot(v, e).real / energy
    scatter = np.mean(abs(e - along * v) ** 2) / (2 * sigma * sigma)
    return along, sigma / np.sqrt(energy), scatter


def _timing(times, paths, ctrl, adjusted, t0, radius, sigma, ref, guide, knots):
    b = times * (1.0 - times)
    h = b * (2 * times - 1.0)
    h0 = t0 * (1 - t0) * (2 * t0 - 1)
    mask = _window(times) / _window(t0)
    # Estimate how much symmetric easing is already in the draft from
    # the centroid and polar rotation, without using absolute paper scale.
    z = np.array(paths) / radius
    if h0 == 0.0:
        return np.zeros_like(z)  # exact halfway cannot identify timing asymmetry
    x = ctrl[: len(knots[0])]
    a = z[:, : len(x)]
    c = a.mean(1)
    angle = np.unwrap(np.angle((a - c[:, None]) @ (x - x.mean()).conj()))
    pose = np.column_stack((_xy(c), angle))
    G = np.column_stack((np.ones_like(times), times, b, h))
    beta = np.linalg.lstsq(G, pose, rcond=None)[0]
    mag = beta[1] @ beta[1]
    alpha = np.clip((beta[1] @ beta[3]) / max(mag, 1.0e-8), -0.1, 1.15)
    phase = times + alpha * h
    q = phase - (t0 + alpha * h0)
    H = np.column_stack((np.ones_like(q), q, q * q, q**3))
    coef = np.linalg.lstsq(H, z, rcond=None)[0]
    v = coef[1]
    norm2 = np.vdot(v, v).real
    if norm2 < 1.0e-10:
        return np.zeros_like(z)
    obs = adjusted - ctrl
    along = np.vdot(v, obs).real / norm2
    rms = np.sqrt(np.mean(abs(obs - along * v) ** 2))
    signal = np.sqrt(np.mean(abs(along * v) ** 2))
    if sigma:
        if np.sqrt(np.mean(abs(obs) ** 2)) > 2.2 * sigma + 0.006 * np.sqrt(norm2 / len(ctrl)):
            return np.zeros_like(z)
        value, se, scatter = _phase_evidence(ref, guide, knots, v, sigma)
        # Posterior over linear, rest-to-rest, partial easing and no change.
        # Do not magnify raw subpixel jitter into an unconstrained timing edit.
        hypotheses = np.array([0.0, 1.0, 0.5, alpha]) - alpha
        prior = np.array([0.24, 0.25, 0.11, 0.40])
        err = abs(hypotheses * h0 - value) / (1.12 * se)
        odds = prior * np.exp(-0.5 * err**2)
        rate = odds @ hypotheses / (odds.sum() + 0.018)
        trust = 1.0 / (1.0 + (2.08 * se / max(abs(value), 1.0e-12)) ** 4)
        trust /= 1.0 + (scatter / 1.86) ** 6
        trust /= 1.0 + (rms / max(2.45 * sigma / np.sqrt(0.55 * len(ctrl)), 0.55 * signal)) ** 4
        # Near the detection limit, require agreement with the
        # independent, denoised spatial fit before changing timing.
        marginal = 1.0 / (1.0 + (abs(value) / (3.0 * se)) ** 6)
        trust /= 1.0 + marginal * ((value - along) / (1.05 * se)) ** 4
        delta = rate * trust
    else:
        delta = along / h0
        trust = (signal**2 / (signal**2 + 0.00010**2)) / (1.0 + (abs(delta) / 1.44) ** 14)
        trust /= 1.0 + (rms / max(0.00027, 0.55 * signal)) ** 4
        delta *= trust

    # Evaluate the same fitted trajectory at both phases, subtracting
    # the part of the anchor correction already in the spatial warp.
    def path(u):
        return u[:, None] * (v + u[:, None] * (coef[2] + u[:, None] * coef[3]))

    anchor = path(np.array([delta * h0]))[0]
    return path(q + delta * h) - path(q) - mask[:, None] * anchor
