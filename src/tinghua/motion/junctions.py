"""Recover confirmed material junctions while allowing flexible marks to breathe.

A shared screen coordinate in one frame is not a connection. suggest() only
returns candidates for a drawing decision. project() requires explicit pairs.
"""

from collections import defaultdict

import numpy as np

from tinghua.topology import NeedsDrawing

from .skin import _components


def suggest(observed, tolerance=1.0e-6):
    z = np.asarray(observed, float)
    if z.ndim != 3 or z.shape[2] != 2 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError("give at least two complete, finite observations")
    try:
        from scipy.spatial import cKDTree
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
        raise RuntimeError("suggesting junctions needs the atelier extra") from exc
    pairs = cKDTree(z[0]).query_pairs(tolerance, output_type="ndarray")
    i, j = pairs.T
    stable = np.all(np.linalg.norm(z[:, i] - z[:, j], axis=2) <= tolerance, axis=0)
    return pairs[stable]


def _schedule(a, b):
    # No two edges in a colour share a point. Update both endpoints together.
    used = {}
    groups = []
    for idx, (u, v) in enumerate(zip(a, b)):
        c = 0
        while c in used.get(u, ()) or c in used.get(v, ()):
            c += 1
        if c == len(groups):
            groups.append([])
        groups[c].append(idx)
        used.setdefault(u, set()).add(c)
        used.setdefault(v, set()).add(c)
    return [np.asarray(g) for g in groups]


def project(proposal, offsets, observed, pairs, *, minimum=0.50001, band=(0.78, 1.30), tol=1.0e-6):
    """Project in one drawing space. Mask the measured rows, then restore them exactly.

    observed contains row numbers, not external frame labels. The sampled segment
    length band is a separate material assumption and must be chosen explicitly
    for very extensible media. Infeasible inputs are returned to the artist.
    """
    p = np.asarray(proposal, float)
    o = np.asarray(offsets)
    k = np.asarray(observed)
    links = np.asarray(pairs)
    if (
        p.ndim != 3
        or p.shape[-1] != 2
        or not np.isfinite(p).all()
        or o.ndim != 1
        or not np.issubdtype(o.dtype, np.integer)
        or len(o) < 2
        or o[0] != 0
        or o[-1] != p.shape[1]
        or (np.diff(o) < 2).any()
    ):
        raise ValueError("invalid pen positions or boundaries")
    if (
        k.ndim != 1
        or len(k) < 2
        or not np.issubdtype(k.dtype, np.integer)
        or k[0] != 0
        or k[-1] != len(p) - 1
        or (np.diff(k) <= 0).any()
    ):
        raise ValueError("ordered observations including both endpoints are required")
    if not links.size:
        links = np.empty((0, 2), dtype=int)
    if (
        links.ndim != 2
        or links.shape[1] != 2
        or not np.issubdtype(links.dtype, np.integer)
        or (links < 0).any()
        or (links >= p.shape[1]).any()
    ):
        raise ValueError("junctions are explicit in-range pairs of sample indices")
    if not (0.0 < band[0] <= 1.0 <= band[1] and minimum > 0.0):
        raise ValueError("invalid stretch range")
    i, j = links.T
    if np.any(np.linalg.norm(p[k][:, i] - p[k][:, j], axis=2) > tol):
        raise NeedsDrawing("a declared junction does not persist in the drawings")
    n = p.shape[1]
    # Reuse the seam graph for declared pairs. Number components by first
    # point, including all untouched samples as independent singletons.
    graph = defaultdict(set)
    for u, v in links.tolist():
        graph[u].add(v)
        graph[v].add(u)
    root = np.arange(n)
    for group in _components(graph):
        root[list(group)] = min(group)
    labels, ids = np.unique(root, return_inverse=True)
    count = len(labels)
    mass = np.bincount(ids)
    z = p[..., 0] + 1j * p[..., 1]
    q = np.zeros((count, len(z)), complex)
    np.add.at(q, ids, z.T)
    q /= mass[:, None]
    if np.max(abs(q[:, k][ids] - z[k].T)) > tol:
        raise NeedsDrawing("chained junctions disagree at an observation")
    e = np.delete(np.arange(n - 1), o[1:-1] - 1)
    a, b = ids[e], ids[e + 1]
    if np.any(a == b):
        raise NeedsDrawing("a junction would close an individual brush edge")
    d = q[b][:, k] - q[a][:, k]
    if np.any(abs(d) < minimum - 1.0e-5):
        raise NeedsDrawing("a given edge is shorter than the sampling limit")
    t = np.setdiff1d(np.arange(len(p)), k)
    if not len(t):
        return p.copy(), dict(nodes=count, iterations=0, initial=0)
    ix = np.searchsorted(k, t) - 1
    lo = np.maximum(minimum, band[0] * np.minimum(abs(d[:, ix]), abs(d[:, ix + 1])))
    hi = np.maximum(lo, band[1] * np.maximum(abs(d[:, ix]), abs(d[:, ix + 1])))
    v = q[:, t].copy()
    colors = _schedule(a, b)
    step = mass[b] / (mass[a] + mass[b])
    for iteration in range(121):
        mag = abs(v[b] - v[a])
        bad = (mag < lo - 1.0e-7) | (mag > hi + 1.0e-7)
        if iteration == 0:
            initial = int(bad.sum())
        if not bad.any():
            break
        if iteration == 120:
            raise NeedsDrawing("junction projection did not meet the supplied material bounds")
        for c in colors:
            edge, frame = np.nonzero(bad[c])
            if not len(edge):
                continue
            edge = c[edge]
            u = a[edge]
            w = b[edge]
            dx = v[w, frame] - v[u, frame]
            target = np.clip(abs(dx), lo[edge, frame], hi[edge, frame])
            # Move slightly inside the interval. A shared end can be pulled
            # back by its neighbours in the next colour of this sweep.
            target = np.clip(abs(dx) + 1.4 * (target - abs(dx)), lo[edge, frame], hi[edge, frame])
            direction = np.where(abs(dx) > 1.0e-10, dx, d[edge, ix[frame]])
            correction = (target - abs(dx)) * np.exp(1j * np.angle(direction))
            v[u, frame] -= step[edge] * correction
            v[w, frame] += (1.0 - step[edge]) * correction
    out = z.copy()
    out[t] = v[ids].T
    return np.stack([out.real, out.imag], axis=-1), dict(
        nodes=count, iterations=iteration, initial=initial
    )
