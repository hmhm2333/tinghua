"""Time operators shared by a brush group. Small k by k operations only."""

import numpy as np
from scipy.interpolate import CubicSpline

from .events import damped, impulse
from .modes import two_modes


def _flat(x):
    return x.reshape(len(x), -1)


def _norm(x):
    return float(np.linalg.norm(x))


def _signals(t, f, drift, gamma=0.0):
    f = np.atleast_1d(f)
    t = t[None, :]
    u = f[:, None] * t
    c = np.exp(np.asarray(gamma).reshape(-1, 1) * t)
    return np.stack(
        ([np.ones_like(u), np.broadcast_to(t, u.shape)] if drift else [np.ones_like(u)])
        + [np.cos(u) * c, np.sin(u) * c],
        axis=-1,
    )


def _projection(b):
    a = np.linalg.qr(b)[0]
    return np.eye(b.shape[1]) - a @ a.swapaxes(-1, -2)


def _loss(g, residual):
    return ((residual @ g) * residual).sum(axis=(1, 2))


class Rhythm:
    def __init__(self, t, q):
        self.t = t
        self.q = q
        self.k = k = len(t)
        self.eye = eye = np.eye(k)
        self.natural = CubicSpline(t, eye, bc_type="natural")(q)
        self.cubic = CubicSpline(t, eye)(q)
        ratio = np.ptp(np.diff(t)) / np.mean(np.diff(t))
        mix = 0.61 / (1 + 0.42 * ratio)
        self.standard = self.natural + (self.cubic - self.natural) * mix
        self.poly = {}
        for d in range(2, min(5, k)):
            X = np.vander(t, d)
            A = np.linalg.pinv(X)
            self.poly[d] = (eye - X @ A, np.vander(q, d) @ A)
        self.limit = min(np.pi * 0.94 / np.median(np.diff(t)), np.pi * (k - 0.5))
        self.w = np.linspace(0.62, self.limit, 48)
        self.r = {}
        for drift in (False, True):
            if k >= 5 + int(drift):
                self.r[drift] = _projection(_signals(t, self.w, drift))
        self.obs = []

    def fit(self, V, label=""):
        """Project a family of coordinates onto time modes with residual correction."""
        H, mode = self.operator(V)
        self.obs.append((label, mode))
        return H @ V

    def operator(self, V):
        Y = _flat(V)
        y = Y - Y.mean(0)
        g = (y @ y.conj().T).real
        energy = g.trace()
        standard = self.standard
        if self.k < 3 or energy < 1.0e-16:
            return standard, "flat"
        g /= energy
        rem = 1.0
        for d, (R, plain) in self.poly.items():
            e = float(np.sum((R @ g) * R))
            if d <= 3:
                rem = e
            if e < 2.0e-11:
                return plain + standard @ R, "poly%d" % (d - 1)
        if self.k < 5:
            return standard, "spline"
        event = impulse(self.t, self.q, g, standard, rem)
        if event is not None:
            return event
        # Use a periodic boundary condition only when the end derivatives
        # agree in sign and the observed endpoint values coincide.
        closure = g[0, 0] + g[-1, -1] - 2 * g[0, -1]
        if self.k >= 6 and closure < 1.0e-9 and g[1, -1] - g[1, -2] - g[0, -1] + g[0, -2] > 0:
            pad = self.eye.copy()
            pad[-1] = pad[0]
            standard = CubicSpline(self.t, pad, bc_type="periodic")(self.q)
        best, op, desc = 0.0, standard, "spline"
        for drift, P in self.r.items():
            p = 3 + int(drift)
            loss = _loss(g, P)
            j = loss.argmin()
            if loss[j] > 0.22 * rem:
                continue
            w = self.w[j]
            # Newton steps on the one-dimensional variable projection cost.
            h = self.w[1] - self.w[0]
            for _ in range(3):
                errs = _loss(g, _projection(_signals(self.t, w + h * np.array([-1, 0, 1]), drift)))
                denom = errs[0] + errs[2] - 2 * errs[1]
                if denom < 1.0e-17:
                    break
                w = np.clip(
                    w + np.clip((errs[0] - errs[2]) / (2 * denom), -1.0, 1.0) * h, 0.5, self.limit
                )
                h *= 0.09
            F = _signals(self.t, w, drift)[0]
            inv = np.linalg.pinv(F)
            R = self.eye - F @ inv
            delta = ((R @ g) * R).sum() / max(rem, 1.0e-12)
            weight = 1 / (1 + delta / (0.009 * (min((self.k - p) / 4, 1.5) ** 2)))
            if 1.0e-7 < delta < 0.16 and self.k >= 6 + drift and w > 1.0:
                test = damped(self.t, self.q, g, w, self.limit, standard, rem, drift)
                if test is not None:
                    return test
            if weight < 0.05 or weight <= best:
                continue
            D = _signals(self.q, w, drift)[0] @ inv
            if abs(_signals(np.linspace(0, 1, 25), w, drift)[0] @ inv).sum(1).max() > 5:
                continue
            best = weight
            op = (1 - weight) * standard + weight * (D + self.natural @ R)
            desc = "oscillate %.3f / %.3f" % (w, weight)
        if best < 0.85 and self.k >= 7:
            for drift in (False, True):
                modes = two_modes(self.t, self.q, g, self.limit, standard, drift)
                if modes is not None:
                    return modes
        return op, desc
