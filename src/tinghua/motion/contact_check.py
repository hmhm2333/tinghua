"""Independent mesh validation. Load the optional IPC Toolkit only for this call."""

import itertools
from dataclasses import dataclass

import numpy as np

from .checks import boundary


@dataclass(frozen=True)
class ContactReport:
    intersections: tuple[int, ...]
    flagged: tuple[int, ...]
    unresolved: tuple[int, ...]
    between: tuple[int, ...]
    skipped: tuple[int, ...]
    continuous: bool

    @property
    def clear(self):
        return not (
            self.intersections or self.unresolved or self.between or self.skipped
        )


def _surface(track, surface):
    p = track.positions
    f, _, r, c, _ = p.shape
    ids = track.triangles()
    if surface == "mid":
        v = p.mean(1)
    elif surface == "inner":
        v = p[:, 0]
    elif surface == "outer":
        v = p[:, 1]
    elif surface in ("layers", "shell"):
        v = p
        m = r * c
        ids = np.vstack((ids, ids[:, ::-1] + m))
        if surface == "shell":
            a, b = boundary(track).T
            ids = np.vstack(
                (ids, np.stack((a, b, a + m, a + m, b, b + m), -1).reshape(-1, 3))
            )
    else:
        raise ValueError("unknown surface")
    edges = np.unique(
        np.sort(np.vstack((ids[:, :2], ids[:, 1:], ids[:, [2, 0]])), axis=1), axis=0
    )
    return v.reshape(f, -1, 3), edges, ids


def contact_check(
    track,
    *,
    surface="shell",
    method="tight",
    depth=10,
    other=None,
    other_surface="shell",
):
    """CPU verification. Use method=None for static checks only.
    With other, test only cross-surface pairs on synchronized tracks.
    Intervals are indexed by their start. Subdivision never changes the path.
    """
    if (
        method not in ("tight", "additive", None)
        or type(depth) != int
        or not 0 <= depth <= 10
    ):
        raise ValueError("invalid CCD method or subdivision depth")
    import ipctk as ipc

    v, edges, ids = _surface(track, surface)
    if other is not None:
        if other.fps != track.fps or len(other.positions) != len(v):
            raise ValueError("contact tracks must be synchronized")
        v2, e2, t2 = _surface(other, other_surface)
        split = v.shape[1]
        v = np.concatenate([v, v2], axis=1)
        edges = np.vstack([edges, e2 + split])
        ids = np.vstack([ids, t2 + split])
    points = [np.asfortranarray(row, dtype=np.float64) for row in v]
    mesh = ipc.CollisionMesh(
        points[0], np.asfortranarray(edges, np.int32), np.asfortranarray(ids, np.int32)
    )
    if other is not None:
        mesh.can_collide = ipc.make_vertex_patches_filter(
            (np.arange(v.shape[1]) >= split).astype(np.int32)
        )
    bad = tuple(i for i, x in enumerate(points) if ipc.has_intersections(mesh, x))
    flagged = []
    unresolved = []
    between = []
    skipped = []
    if method is not None:
        ccd = ipc.TightInclusionCCD() if method == "tight" else ipc.AdditiveCCD()

        def check(i, a, b, level):
            if ipc.is_step_collision_free(mesh, a, b, narrow_phase_ccd=ccd):
                return True
            if level == 0:
                flagged.append(i)
            mid = 0.5 * (a + b)
            if ipc.has_intersections(mesh, mid):
                between.append(i)
                return False
            if level == depth:
                unresolved.append(i)
                return False
            return check(i, a, mid, level + 1) and check(i, mid, b, level + 1)

        hits = set(bad)
        for i, (a, b) in enumerate(itertools.pairwise(points)):
            if i in hits or i + 1 in hits:
                skipped.append(i)
                continue
            check(i, a, b, 0)
    return ContactReport(
        bad,
        tuple(flagged),
        tuple(unresolved),
        tuple(between),
        tuple(skipped),
        method is not None,
    )


def piercing_edges(track, *, surface="shell"):
    """GPU preview of transverse crossings, not an all-clear test.
    Rows: frame, two edge nodes and three triangle nodes. Up to one witness per edge.
    """
    from .stroke import _kernel

    v, edges, ids = _surface(track, surface)
    v = np.ascontiguousarray(v, np.float64)
    edges = np.ascontiguousarray(edges, np.int32)
    ids = np.ascontiguousarray(ids, np.int32)
    out = np.empty((len(v), len(edges)), np.int32)
    batch = max(1, 64000000 // (len(edges) * len(ids)))
    for start in range(0, len(v), batch):
        s = slice(start, start + batch)
        _kernel("pierce").run(
            out[s], [v[s], edges, ids], (len(edges), len(v[s]), v.shape[1], len(ids))
        )
    f, e = np.nonzero(out >= 0)
    return np.column_stack((f, edges[e], ids[out[f, e]]))
