"""Separate overall pose, material stroke vectors, and stroke origins."""

import numpy as np


def _angle(z):
    x = np.sum(z[1:] * np.conj(z[:-1]), axis=1)
    return np.r_[0.0, np.cumsum(np.angle(x))]


def _origin(r, c, angle, theta):
    free = r.fit(c.real, "origin x") + 1j * r.fit(c.imag, "origin y")
    if np.ptp(angle) < 0.06:
        return free
    e = np.exp(1j * angle)
    u = np.exp(1j * theta)
    energy = np.linalg.norm(c - c.mean())
    if energy < 1.0e-9:
        return free
    for count in (1, 2, 3):
        if len(c) < count + 2:
            break
        M = np.column_stack((np.vander(r.t, count), e))
        if np.linalg.cond(M) > 200:
            continue
        beta = np.linalg.lstsq(M, c, rcond=None)[0]
        left = c - M @ beta
        fraction = np.linalg.norm(left) / energy
        if fraction < 0.1:
            fit = np.column_stack((np.vander(r.q, count), u)) @ beta + r.standard @ left
            weight = 1 / (1 + (fraction / (0.06 / count**1.6)) ** 2)
            free = weight * fit + (1 - weight) * free
            if weight > 0.99:
                break
    return free
