"""Opt-in, GPU-only reconstruction of a drawable shell. Never changes the input solve."""

from dataclasses import dataclass

import numpy as np

from .feedback import InfeasibleMaterial
from .material import MaterialTrack
from .stroke import _kernel


@dataclass(frozen=True)
class ThicknessCandidate:
    track: MaterialTrack
    fraction: np.ndarray
    clearance: np.ndarray
    cone_margin: np.ndarray
    weight: np.ndarray


def reconstruct(track, *, clearance_factor=1.5, orientation=1):
    """Keep paired midpoints, adapt direction and thickness to local available space.
    The result is a candidate. Check contacts, orientation and any external supports
    separately. Fixed layer endpoints are NOT enforced, only their midpoints.
    """
    if (
        not np.isfinite(clearance_factor)
        or clearance_factor <= 0
        or orientation not in (1, -1)
    ):
        raise ValueError("invalid clearance factor or orientation")
    p = np.ascontiguousarray(track.positions, dtype=np.float64)
    mid = p.mean(1)
    axis = p[:, 1] - p[:, 0]
    if (np.linalg.norm(axis, axis=-1) == 0).any():
        raise ValueError("zero layer separation")
    f, _, r, c, _ = p.shape
    tri = track.triangles()
    opts = np.array([clearance_factor, track.periodic, orientation], np.float64)
    data = np.empty((f, r, c, 8))
    kernel = _kernel("thickness")
    # Chunk the all-pairs point/triangle search to limit per-dispatch work.
    batch = max(1, 32_000_000 // (r * c * len(tri)))
    for i in range(0, f, batch):
        s = slice(i, i + batch)
        kernel.run(
            data[s], [mid[s], axis[s], tri, opts], (r * c, len(data[s]), c, len(tri))
        )
    invalid = (np.isnan(data).any(axis=-1) | ~np.isfinite(data[..., :4]).all(axis=-1) |
               (data[..., 5] <= 0) | (data[..., 3] <= 0))
    if invalid.any():
        raise InfeasibleMaterial(np.unique(np.nonzero(invalid)[0]))
    half = data[..., :3] * 0.5
    q = np.stack((mid - half, mid + half), axis=1)
    untouched = (data[..., 7] == 0) & (data[..., 3] == 1)
    np.copyto(q, p, where=untouched[:, None, :, :, None])
    result = MaterialTrack(q, track.periodic, track.fps, kernel.name)
    return ThicknessCandidate(
        result, data[..., 3], data[..., 4], data[..., 5], data[..., 7]
    )
