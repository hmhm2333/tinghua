"""Identifiable events only. A sampled trajectory cannot certify a unique cause."""

from functools import lru_cache

import numpy as np


@lru_cache(32)
def _switches(times):
    h = np.asarray(times)
    rows = []
    for k in range(2, len(h) - 1):
        after = (np.arange(len(h)) >= k).astype(float)
        M = np.column_stack([np.vander(h, 3), after, h * after])
        A = np.linalg.pinv(M)
        rows.append((k, A[-2], A[-1], np.eye(len(h)) - M @ A))
    return rows


def impulse(t, q, g, standard, rem):
    """Continuous piecewise flight with one velocity jump at unknown time."""
    if len(t) < 6:
        return
    for k, step, ramp, R in _switches(tuple(t)):
        if ((R @ g) * R).sum() > 1.0e-9 * rem:
            continue
        energy = ramp @ g @ ramp
        if energy <= 1.0e-9:
            continue
        when = -(step @ g @ ramp) / energy
        if not t[k - 1] - 1.0e-8 <= when <= t[k] + 1.0e-8:
            continue

        def basis(z):
            return np.column_stack((np.vander(z, 3), np.maximum(0, z - when)))

        M = basis(t)
        A = np.linalg.pinv(M)
        left = np.eye(len(t)) - M @ A
        if ((left @ g) * left).sum() <= 1.0e-9 * rem:
            return basis(q) @ A + standard @ left, "impulse %.6f" % when


def damped(t, q, g, w, limit, standard, rem, drift):
    """Constrained variable projection for a single damped oscillator."""
    if len(t) < 6 + drift:
        return
    eig, V = np.linalg.eigh(g)
    B = V * np.sqrt(np.maximum(eig, 0.0))
    # A single drifting mode spans at most three dimensions after
    # translation is removed. More independent components rule it out.
    if eig[-3 - int(drift)] > 1.0e-7 * rem:
        return
    x = np.array([w, 0.0])

    def basis(z):
        return np.column_stack(
            (
                np.vander(z, 1 + drift),
                np.exp(x[1] * z)[:, None] * np.stack([np.cos(x[0] * z), np.sin(x[0] * z)], axis=1),
            )
        )

    for _ in range(7):
        A = basis(t)
        L = np.linalg.pinv(A)
        coeff = L @ B
        R = np.eye(len(t)) - A @ L
        err = R @ B
        if np.linalg.norm(err) < 1.0e-8:
            break
        dy = t[:, None] * A[:, -2:]
        dx = dy[:, ::-1] * np.array([-1.0, 1.0])
        deriv = []
        for d in (dx, dy):
            J = -(R @ d) @ coeff[-2:] - L[-2:].T @ (d.T @ err)
            deriv.append(J.ravel())
        step = np.linalg.lstsq(np.column_stack(deriv), err.ravel(), rcond=None)[0]
        if np.linalg.norm(step) > 6:
            return
        x -= step
        if x[0] < 0.8 or x[0] > limit or abs(x[1]) > 4:
            return
        if np.linalg.norm(step) < 1.0e-7:
            break
    A = basis(t)
    H = np.linalg.pinv(A)
    R = np.eye(len(t)) - A @ H
    if ((R @ g) * R).sum() > 1.0e-7 * rem:
        return
    if np.max(abs(basis(np.linspace(0, 1, 25)) @ H).sum(1)) > 6:
        return
    return basis(q) @ H + standard @ R, "damped %.4f %.4f" % tuple(x)
