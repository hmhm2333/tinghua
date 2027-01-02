"""One-way contact with prescribed motion. All distances are in model units."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .material import MaterialTrack


@dataclass(frozen=True)
class SphereContact:
    """centers[time, sphere, xyz] includes the initial pose and every substep."""

    centers: np.ndarray
    radii: np.ndarray
    clearance: float = 0.0
    friction: float = 0.0

    def data(self, count):
        c = np.asarray(self.centers, dtype=np.float64)
        r = np.asarray(self.radii, dtype=np.float64)
        if (
            r.ndim != 1
            or not len(r)
            or c.shape != (count, len(r), 3)
            or not np.isfinite(c).all()
            or not np.isfinite(r).all()
            or (r <= 0).any()
            or not np.isfinite([self.clearance, self.friction]).all()
            or self.clearance < 0
            or self.friction < 0
        ):
            raise ValueError(
                "expected positive radii and one center per sphere per substep, including time zero"
            )
        return np.ascontiguousarray(
            np.concatenate(
                [c, np.broadcast_to(r[None, :, None], c.shape[:-1] + (1,))], axis=-1
            )
        )


@dataclass(frozen=True)
class SurfaceContact:
    """Prescribed triangle surface, with a positive contact band. No reaction on the driver."""

    track: MaterialTrack
    clearance: float
    friction: float = 0.0
    surface: str = "shell"

    def data(self, count):
        from .contact_check import _surface

        if (
            not np.isfinite([self.clearance, self.friction]).all()
            or self.clearance <= 0
            or self.friction < 0
            or len(self.track.positions) != count
        ):
            raise ValueError(
                "expected a positive separation and synchronized driver poses"
            )
        v, _, ids = _surface(self.track, self.surface)
        tris = np.zeros((count, len(ids), 3, 4), dtype=np.float64)
        tris[..., :3] = v[:, ids]
        return tris


def batches(track):
    """Color shell faces so a work group can project without write collisions."""
    from .contact_check import _surface

    _, _, faces = _surface(track, "shell")
    busy = [set() for _ in range(np.prod(track.positions.shape[1:4]))]
    groups = []
    for face in faces:
        used = set.union(*(busy[i] for i in face))
        color = 0
        while color in used:
            color += 1
        if color == len(groups):
            groups.append([])
        groups[color].append(face)
        for i in face:
            busy[i].add(color)
    return np.vstack(groups).astype(np.int32), np.cumsum(
        [0] + list(map(len, groups)), dtype=np.int32
    )


@lru_cache(maxsize=2)
def contact_kernel(mesh):
    from tinghua._opencl import _Engine

    return _Engine(
        "motion/material.cl",
        defines=b"-DMOVING -DMESH_CONTACT" if mesh else b"-DMOVING",
    )


@dataclass(frozen=True)
class GapReport:
    """Nearest physical gap per pose. Intervals are indexed by their start."""

    gap: np.ndarray
    sphere: np.ndarray
    vertices: np.ndarray
    lower: np.ndarray
    between: tuple[int, ...]
    unresolved: tuple[int, ...]

    @property
    def clear(self):
        return bool((self.gap > 0).all() and not self.between and not self.unresolved)


@lru_cache(maxsize=1)
def _audit_kernel():
    from tinghua._opencl import _Engine

    return _Engine("motion/material.cl", defines=b"-DMOVING -DGAP_AUDIT")


def _bounds(track, contact):
    from .contact_check import _surface

    if not isinstance(contact, SphereContact):
        raise TypeError("expected SphereContact")
    v, _, faces = _surface(track, "shell")
    bodies = contact.data(len(v))
    out = np.empty((len(v), len(faces), 3))
    _audit_kernel().run(
        out,
        [
            np.ascontiguousarray(v, np.float64),
            np.ascontiguousarray(faces, np.int32),
            bodies,
        ],
        (len(faces), len(v), v.shape[1], bodies.shape[1]),
    )
    return faces, out


def sphere_check(track, contact, *, refine=False, depth=10):
    """GPU separation test for the actual spheres, excluding the solver buffer.

    A nonpositive bound needs review. With refine=True run IPC Additive CCD
    for the remaining pairs. Neither pass changes the trajectory.
    """
    if type(depth) != int or not 0 <= depth <= 10:
        raise ValueError("invalid subdivision depth")
    faces, values = _bounds(track, contact)
    i = values[:, :, 0].argmin(1)
    rows = values[np.arange(len(i)), i]
    lower = values[:-1, :, 2].min(1)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite contact audit")
    uncertain = set(np.flatnonzero(lower <= 0).tolist())
    between = set()
    if refine and uncertain:
        import ipctk as ipc

        ccd = ipc.AdditiveCCD()
        objects = contact.data(len(rows))
        points = track.positions.reshape(len(rows), -1, 3).astype(
            np.float64, copy=False
        )

        def check(a, b, radius, remaining):
            hit, _ = ccd.point_triangle_ccd(*a, *b, min_distance=radius)
            if not hit:
                return "clear"
            mid = 0.5 * (a + b)
            if ipc.point_triangle_distance(*mid) <= radius * radius:
                return "hit"
            if not remaining:
                return "uncertain"
            left = check(a, mid, radius, remaining - 1)
            return check(mid, b, radius, remaining - 1) if left == "clear" else left

        for t in sorted(uncertain):
            if min(rows[t, 0], rows[t + 1, 0]) <= 0:
                continue
            centers = objects[t : t + 2, :, :3]
            radii = objects[t, :, 3]
            state = "clear"
            for index in np.flatnonzero(values[t, :, 2] <= 0):
                tri = points[t : t + 2, faces[index]]
                rel = tri[:, None] - centers[:, :, None, :]
                box = np.maximum(0, np.maximum(rel.min((0, 2)), -rel.max((0, 2))))
                for j in np.flatnonzero(np.linalg.norm(box, axis=1) <= radii):
                    pair = np.concatenate((centers[:, j : j + 1], tri), axis=1)
                    state = check(*pair, radii[j], depth)
                    if state != "clear":
                        break
                if state != "clear":
                    break
            if state != "uncertain":
                uncertain.remove(t)
            if state == "hit":
                between.add(t)
    return GapReport(
        rows[:, 0],
        rows[:, 1].astype(int),
        faces[i],
        lower,
        tuple(sorted(between)),
        tuple(sorted(uncertain)),
    )
