"""Approximate co-motion under small redraw differences.

Distances are measured across time. Grouping never sees a pose label or an
assigned part. Only well-supported candidate joints constrain the free field.
"""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from ._joint_chart import Patch, _fit


def approximation(z, o, a, b, own):
    pen = np.repeat(np.arange(len(o) - 1), np.diff(o))
    scatter = np.std(abs(z[:, b] - z[:, a]), axis=0)
    other = scatter[pen[a] != pen[b]]
    if len(other) == 0 or len(z) < 4:
        return [], 0.0
    # Estimate inter-stroke drift separately from local drawing accuracy.
    gap = np.quantile(other, 0.10)
    local = np.quantile(scatter[own], 0.25)
    size = np.std(z - z.mean(axis=1, keepdims=True))
    noise = min(max(1.6 * gap, local), 0.007 * size)
    if noise < size * 1.0e-6:
        return [], 0.0
    dist = np.stack([pdist(np.column_stack((row.real, row.imag))) for row in z])
    groups = fcluster(linkage(dist.std(axis=0), method="average"), 1.62 * noise, criterion="distance")
    groups = groups - 1
    result = []
    for g in np.flatnonzero(np.bincount(groups) >= 6):
        ids = np.flatnonzero(groups == g)
        center = z[:, ids].mean(axis=1)
        body = z[:, ids] - center[:, None]
        rest = body[0]
        for _ in range(3):
            rotation = body @ rest.conj()
            rotation = rotation / np.maximum(abs(rotation), 1.0e-14)
            rest = (body * rotation.conj()[:, None]).mean(axis=0)
        spread = float(np.sqrt(np.mean(abs(rest) ** 2)))
        shape = np.sqrt(np.mean(abs(body - rotation[:, None] * rest) ** 2))
        if spread < 5.0 * noise or shape > 1.8 * noise:
            continue
        result.append(Patch(ids, center, rotation * rotation[0].conj(), spread))
    return result, noise


def network(patches, t, q, H, noise):
    # Infer a forest anchored to translating local origins. The penalty for a
    # long inferred lever is higher when it lives on a tiny patch.
    X = np.column_stack([np.ones_like(t), t])
    Y = np.column_stack([np.ones_like(q), q])
    roots = {}
    solved = {}
    support = {}
    for i, part in enumerate(patches):
        angle = np.unwrap(np.angle(part.basis))
        if np.max(abs(np.diff(angle))) > np.deg2rad(155):
            continue
        c, _, diff = _fit(part.center, np.column_stack([X, part.basis]))
        radius = abs(c[2]) / part.spread
        err = np.sqrt(np.mean(abs(diff) ** 2))
        cost = err / (noise * np.sqrt(1.0 + radius**2)) + 0.025 * radius
        if cost > 1.0 or radius > 12.0:
            continue
        rotation = np.exp(1j * (H @ angle))
        curve = Y @ c[:2] + rotation * c[2] + H @ diff
        support[i] = (cost, (curve, rotation, angle, -1))
    while support:
        i = min(support, key=lambda j: support[j][0])
        cost, (c0, r0, theta0, parent) = support.pop(i)
        if cost > 1.0:
            break
        solved[i] = (c0, r0, theta0, parent)
        if parent == -1:
            roots[i] = c0
        source = patches[i]
        for j, child in enumerate(patches):
            if j in solved:
                continue
            delta = np.unwrap(np.angle(child.basis * source.basis.conj()))
            if np.max(abs(np.diff(delta))) > np.deg2rad(155):
                continue
            G = np.column_stack([source.basis, child.basis])
            c, _, diff = _fit(child.center - source.center, G)
            levers = np.abs(c) / np.array([source.spread, child.spread])
            if levers.max() > 10.0:
                continue
            err = np.sqrt(np.mean(abs(diff) ** 2))
            edge = err / (noise * np.sqrt(2.0 + levers @ levers)) + 0.025 * levers.sum()
            trial = edge + 0.08 * cost
            if trial > 1.0 or (j in support and support[j][0] <= trial):
                continue
            theta = theta0 + delta
            turn = np.exp(1j * (H @ theta))
            curve = c0 + r0 * c[0] + turn * c[1] + H @ diff
            support[j] = (trial, (curve, turn, theta, i))
    return solved, roots
