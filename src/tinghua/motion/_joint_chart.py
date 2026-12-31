"""Infer verifiable planar rigid pieces from corresponding pen controls.

Each measured link is conditional on exact 2D rigidity. No skeleton is supplied.
Angles and contacts apply only within the current observed run.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Patch:
    ids: np.ndarray
    center: np.ndarray
    basis: np.ndarray
    spread: float


def nearby(z, offsets, size):
    n = z.shape[1]
    feature = np.column_stack([z.real.T, z.imag.T])
    k = min(size + 1, n)
    near = cKDTree(feature).query(feature, k=k)[1]
    own = np.ones(n - 1, dtype=bool)
    own[offsets[1:-1] - 1] = False
    m = np.flatnonzero(own)
    links = np.vstack(
        [np.column_stack([np.arange(n).repeat(k), near.ravel()]), np.column_stack([m, m + 1])]
    )
    a, b = np.unique(np.sort(links, axis=1), axis=0).T
    good = a != b
    a, b = a[good], b[good]
    return a, b, (b == a + 1) & own[a]


def pieces(z, a, b, tol):
    # A pair defines a rotation/translation hypothesis; a single pair is not
    # evidence of an entire rigid patch. Group equal poses before joining edges.
    edge = z[:, b] - z[:, a]
    length = abs(edge)
    same = (np.ptp(length, axis=0) < tol) & (length[0] > 5 * tol)
    if not same.any():
        return []
    d = edge[:, same]
    turn = d / d[:1]
    shift = z[:, a[same]] - turn * z[:1, a[same]]
    stamp = np.vstack((turn.real, turn.imag, shift.real, shift.imag)).T
    # Query in transform space. A joint placed on both pieces must not weld them.
    quant = np.round(stamp, 5)
    _, idx, label, amount = np.unique(
        quant, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    trials = np.flatnonzero(amount >= 2)
    ids = a[same]
    covered = np.zeros(z.shape[1], bool)
    result = []
    for g in trials[np.argsort(-amount[trials])]:
        j = idx[g]
        if covered[ids[j]] and np.all(covered[ids[label == g]]):
            continue
        keep = np.max(abs(z - (turn[:, j : j + 1] * z[:1] + shift[:, j : j + 1])), axis=0) < 8 * tol
        if np.count_nonzero(keep & ~covered) < 2 or keep.sum() < 3:
            continue
        ii = np.flatnonzero(keep)
        c = np.mean(z[:, ii], axis=1)
        body = z[:, ii] - c[:, None]
        u = body @ body[0].conj()
        r = u / np.maximum(abs(u), 1.0e-25)
        if np.max(abs(body - r[:, None] * body[:1])) > 10 * tol:
            continue
        covered[ii] = True
        result.append(Patch(ii, c, r, float(np.sqrt(np.mean(abs(body[0]) ** 2)))))
    return result


def _fit(z, p):
    coeff = np.linalg.lstsq(p, z, rcond=1.0e-10)[0]
    error = z - p @ coeff
    return coeff, float(np.max(abs(error))), error


def trace(patches, t, q, H, tolerance):
    """Two local offsets must select the same joint at *every* given pose."""
    count = len(patches)
    live = {}
    roots = {}
    X = np.column_stack([np.ones_like(t), t])
    Y = np.column_stack([np.ones_like(q), q])
    for j, obj in enumerate(patches):
        R = obj.basis
        theta = np.unwrap(np.angle(R))
        if np.max(np.abs(np.diff(theta))) > np.deg2rad(150.0001):
            continue
        c, err, diff = _fit(obj.center, np.column_stack([X, R]))
        if err > tolerance:
            continue
        rotation = np.exp(1j * (H @ theta))
        curve = Y @ c[:2] + rotation * c[2] + H @ diff
        live[j] = (curve, rotation, theta, -1)
        roots[j] = Y @ c[:2]
    front = list(live)
    while front and len(live) < count:
        options = {}
        for i in front:
            parent = patches[i]
            c0, r0, theta0, _ = live[i]
            for j, part in enumerate(patches):
                if j in live:
                    continue
                delta = np.unwrap(np.angle(part.basis * parent.basis.conj()))
                if np.max(abs(np.diff(delta))) > np.deg2rad(150.0001):
                    continue
                G = np.column_stack([parent.basis, part.basis])
                offset, err, extra = _fit(part.center - parent.center, G)
                if err > tolerance:
                    continue
                cost = np.sum(abs(offset)) / (parent.spread + part.spread + 0.01)
                if j not in options or cost < options[j][0]:
                    theta = theta0 + delta
                    turn = np.exp(1j * (H @ theta))
                    curve = c0 + r0 * offset[0] + turn * offset[1] + H @ extra
                    options[j] = (cost, (curve, turn, theta, i))
        front = list(options)
        live.update({j: record for j, (_, record) in options.items()})
    return live, roots
