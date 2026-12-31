"""Numerical interpolation of groups of ordered open polylines."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar


def _signal(t, values, q, harmonic=True):
    # Natural boundary conditions are safe for noisy ends, but suppress
    # acceleration. Use polynomial end conditions as a second estimator.
    x = np.asarray(values)
    shape = (len(q),) + x.shape[1:]
    y = x.reshape(len(t), -1)
    end = CubicSpline(t, y, bc_type="natural")(q)
    poly = CubicSpline(t, y)(q)
    ratio = np.max(np.diff(t)) / np.min(np.diff(t))
    mix = 0.57 / max(1.0, ratio**0.45)
    pred = end + mix * (poly - end)
    energy = np.sum(np.abs(y - y.mean(0)) ** 2)
    if energy < 1.0e-21 or np.linalg.norm(y - y[0] - t[:, None] * (y[-1] - y[0])) < 1e-9 * np.sqrt(
        energy
    ):
        return pred.reshape(shape)
    if harmonic and len(t) >= 5:
        # Estimate a shared period of a component only if a rank-three
        # trigonometric model explains almost all its variation.
        def basis(z, w):
            return np.column_stack((np.ones(len(z)), np.sin(z * w), np.cos(z * w)))

        def solve(w):
            m = basis(t, w)
            c = np.linalg.lstsq(m, y, rcond=None)[0]
            return c, np.sum(np.abs(y - m @ c) ** 2) / energy

        hi = min(np.pi * 0.92 / np.median(np.diff(t)), 5 * np.pi)
        grid = np.linspace(1.0, hi, 40)
        costs = [solve(w)[1] for w in grid]
        best = np.argmin(costs)
        w = minimize_scalar(
            lambda u: solve(u)[1],
            bounds=(grid[max(0, best - 1)], grid[min(best + 1, len(grid) - 1)]),
            method="bounded",
        ).x
        c, error = solve(w)
        weight = 1.0 / (1.0 + error / (0.0004 if len(t) > 5 else 0.00008))
        if weight > 0.025:
            # Smooth interpolant for departures from the oscillatory model.
            residual = y - basis(t, w) @ c
            model = basis(q, w) @ c + CubicSpline(t, residual, bc_type="natural")(q)
            pred += weight * (model - pred)
    return pred.reshape(shape)


def _orientation(z):
    s = np.sum(z[1:] * np.conj(z[:-1]), axis=1)
    return np.r_[0.0, np.cumsum(np.angle(s))]


def _origin(t, q, mid, a, aq):
    # A fixed pivot (possibly drifting at constant speed) induces a predictable
    # path for the centroid. Do not infer a pivot from near-translation.
    free = _signal(t, mid.real, q) + 1j * _signal(t, mid.imag, q)
    if np.ptp(a) < 0.20:
        return free
    r = np.exp(1j * a)
    u = np.exp(1j * aq)
    energy = np.linalg.norm(mid - mid.mean())
    if energy < 1e-9:
        return free
    for drift in (False, True):
        m = [np.ones(len(t)), r]
        mq = [np.ones(len(q)), u]
        if drift:
            m.append(t)
            mq.append(q)
        m = np.column_stack(m)
        if np.linalg.cond(m) > 65:
            continue
        c = np.linalg.lstsq(m, mid, rcond=None)[0]
        residue = mid - m @ c
        rel = np.linalg.norm(residue) / energy
        if rel < (0.12 if not drift else 0.055):
            rigid = np.column_stack(mq) @ c + _signal(t, residue, q, False)
            fraction = 1 / (1 + (rel / (0.045 if not drift else 0.015)) ** 2)
            return fraction * rigid + (1 - fraction) * free
    return free


def predict(keys, xy, width, offsets, query):
    from ._arrays import validate

    keys, xy, width, offsets, query = validate(keys, xy, width, offsets, query)
    t = (keys - keys[0]) / (keys[-1] - keys[0])
    q = (query - keys[0]) / (keys[-1] - keys[0])
    z = xy[..., 0] + 1j * xy[..., 1]
    mid = z.mean(1)
    rel = z - mid[:, None]
    a = _orientation(rel)
    aq = _signal(t, a, q)
    origin = _origin(t, q, mid, a, aq)
    base = rel * np.exp(-1j * a[:, None])
    # Separate shape from pose at stroke scale. For bending contours,
    # interpolate a local rotation and let residual shape vary in that frame.
    count = np.diff(offsets)
    owner = np.repeat(np.arange(len(count)), count)
    centre = np.add.reduceat(base, offsets[:-1], axis=1) / count
    local = base - centre[:, owner]
    cross = np.add.reduceat(local[1:] * np.conj(local[:-1]), offsets[:-1], axis=1)
    angles = np.vstack((np.zeros(len(count)), np.cumsum(np.angle(cross), axis=0)))
    angleq = _signal(t, angles, q, False)
    local0 = local * np.exp(-1j * angles[:, owner])
    shapeq = _signal(t, local0, q, False) * np.exp(1j * angleq[:, owner])
    # A changing stroke direction can also be the result of simple shear.
    # Weight the rotating estimate by the consistency of the registered shape.
    rms = np.sqrt((abs(local0 - local0.mean(0)) ** 2).mean(0))
    size = np.sqrt((abs(local0) ** 2).mean(0))
    confidence = 1 / (1 + (rms / (size * 0.20 + 1.0e-10)) ** 2)
    shapeq = confidence * shapeq + (1 - confidence) * _signal(t, local, q, False)
    body = _signal(t, centre, q, False)[:, owner] + shapeq
    pos = origin[:, None] + body * np.exp(1j * aq[:, None])
    # Prefer Cartesian interpolation when relative deformation dominates a
    # weak global rotation; preserve high-confidence rotations exactly.
    spread = np.linalg.norm(base - base.mean(0)) / (np.linalg.norm(base) + 1e-12)
    if spread > 0.005:
        factor = spread / (spread + 0.20 + 0.45 * np.ptp(a))
        free = _signal(t, z, q, False)
        pos = pos + factor * (free - pos)
    result = np.stack((pos.real, pos.imag), axis=-1)
    widths = _signal(t, width, q, False)
    widths = np.clip(widths, width.min(0) * 0.7, width.max(0) * 1.3)
    for i, key in enumerate(keys):
        result[query == key] = xy[i]
        widths[query == key] = width[i]
    return result, widths
