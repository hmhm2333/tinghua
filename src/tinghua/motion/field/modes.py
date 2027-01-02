"""Identify two shared travelling waves from multi-coordinate observations."""

from functools import lru_cache

import numpy as np


def _wave(t, x, drift):
    wt = x[:, :, None] * t
    harm = np.concatenate((np.sin(wt), np.cos(wt)), 1).transpose(0, 2, 1)
    trend = np.broadcast_to(np.vander(t, drift + 1), (len(x), len(t), drift + 1))
    return np.concatenate((trend, harm), axis=2)


def _residual(A):
    Q = np.linalg.qr(A)[0]
    return np.eye(A.shape[1]) - Q @ Q.swapaxes(-1, -2)


@lru_cache(32)
def _grid(t, ceiling, drift):
    w = np.linspace(1.0, ceiling, 33)
    test = np.column_stack(np.triu_indices(len(w), 2))
    f = w[test]
    return f, _residual(_wave(np.array(t), f, drift))


def two_modes(t, q, g, ceiling, ordinary, drift=False):
    if len(t) < 7 + drift:
        return
    # Two phases should be supported by several independent spatial
    # readings, not a single trajectory fitted with six free parameters.
    trend = np.vander(t, 1 + drift)
    D = np.eye(len(t)) - trend @ np.linalg.pinv(trend)
    spec = np.linalg.eigvalsh(D @ g @ D)
    if spec[-3] < 1.0e-4 * spec[-1]:
        return

    def score(R):
        return ((R @ g) * R).sum(axis=(1, 2))

    f, projections = _grid(tuple(t), ceiling, int(drift))
    loss = score(projections)
    i = loss.argmin()
    if loss[i] > 0.16 * spec[-3]:
        return
    x = f[i].copy()
    # Work in variable-projection coordinates. Estimate the local Hessian
    # by finite differences of the residual projector, never of the film.
    dirs = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]])
    step = (ceiling - 1.0) / 32.0
    for s in range(6):
        h = step * (0.12 ** (s + 1))
        F = _wave(t, x + dirs * h, drift)
        l, a, b, c, d, e, f1, g1, k = score(_residual(F))
        xy = (e + f1 - g1 - k) / 4
        H = np.array([[a + b - 2 * l, xy], [xy, c + d - 2 * l]])
        if np.linalg.eigvalsh(H)[0] <= 0:
            return
        dx = np.linalg.solve(H, np.array([a - b, c - d]) * 0.5) * h
        x -= np.clip(dx, -step, step)
        if x[0] < 0.35 or x[1] > ceiling or x[1] - x[0] < 0.45:
            return
        if np.linalg.norm(dx) < 1.0e-7:
            break
    M = _wave(t, x[None, :], drift)[0]
    inv = np.linalg.pinv(M)
    left = np.eye(len(t)) - M @ inv
    ratio = ((left @ g) * left).sum() / spec[-3]
    if ratio > 0.002:
        return
    test = _wave(np.linspace(0, 1, 32), x[None, :], drift)[0] @ inv
    if np.max(abs(test).sum(1)) > 4.5:
        return
    core = _wave(q, x[None, :], drift)[0] @ inv
    weight = 1 / (1 + ratio / 0.0004)
    return weight * (core + ordinary @ left) + (1 - weight) * ordinary, "dual %.3f %.3f %g" % (
        x[0],
        x[1],
        weight,
    )
