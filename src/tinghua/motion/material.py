"""Two coupled material grids. Substep pin/strain signals are in material order.
No camera, brush, subject or visibility assumptions enter the solve.
"""

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .skin import Band, Seam, Skin
from .stroke import _kernel


def _numbers(x, shape):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite {shape}")
    return a


def _signal(curve, t):
    k = _numbers(curve, (len(curve), 2))
    if not len(k) or (np.diff(k[:, 0]) <= 0).any():
        raise ValueError("signal times must increase")
    u = np.interp(t, k[:, 0], np.arange(len(k)))
    i = u.astype(int)
    f = u - i
    return k[i, 1] + (k[np.minimum(i + 1, len(k) - 1), 1] - k[i, 1]) * f * f * (
        3 - 2 * f
    )


@dataclass(frozen=True)
class MaterialTrack:
    """positions[frame, layer, row, column, xyz]. Frame zero is the rest metric."""

    positions: np.ndarray
    periodic: bool
    fps: float
    device: str

    def __post_init__(self):
        p = self.positions
        if (
            not isinstance(p, np.ndarray)
            or p.ndim != 5
            or p.shape[1] != 2
            or p.shape[-1] != 3
            or type(self.periodic) != bool
            or p.shape[0] < 1
            or p.shape[2] < 2
            or p.shape[3] < 2 + self.periodic
            or not np.isfinite(p).all()
            or not np.isfinite(self.fps)
            or self.fps <= 0
        ):
            raise ValueError("invalid two-layer material track")

    def triangles(self):
        """One layer, C-order node ids. Periodic grids have no seam duplicates."""
        _, _, r, c, _ = self.positions.shape
        i, j = np.indices((r - 1, c - 1 + int(self.periodic)), dtype=np.int32)
        a = i * c + j
        b = i * c + (j + 1) % c
        return np.stack([a, a + c, b, b, a + c, b + c], -1).reshape(-1, 3)

    def faces(self, layer):
        """Visible geometry candidates [frame, triangle, corner, xyz] on one layer."""
        if layer not in (0, 1):
            raise ValueError("expected layer 0 or 1")
        f, _, r, c, _ = self.positions.shape
        return self.positions[:, layer].reshape(f, r * c, 3)[:, self.triangles()]

    def skin(self, frame, layer):
        """Reversed columns preserve the solver diagonal. s=1-v, t=u."""
        if layer not in (0, 1):
            raise ValueError("expected layer 0 or 1")
        _, _, r, c, _ = self.positions.shape
        n = c + int(self.periodic)

        def grid(p):
            if self.periodic:
                p = np.concatenate((p, p[:, :1]), axis=1)
            return tuple(map(tuple, p[:, ::-1].reshape(-1, 3).tolist()))

        band = Band(
            "sheet",
            n,
            r,
            grid(self.positions[0, layer]),
            grid(self.positions[frame, layer]),
        )
        joins = (
            tuple(
                Seam(
                    ("sheet", i * n, (i + 1) * n),
                    ("sheet", (i + 1) * n - 1, (i + 2) * n - 1),
                )
                for i in range(r - 1)
            )
            if self.periodic
            else ()
        )
        return Skin((band,), joins)

    def sample(self, uv, layer, *, device="cpu"):
        """Evaluate a batch of source pen coordinates across the track, before projection."""
        if layer not in (0, 1):
            raise ValueError("expected layer 0 or 1")
        f, _, r, c, _ = self.positions.shape
        a = _numbers(uv, (len(uv), 2))
        if not len(a) or np.any((a < 0) | (a > 1)):
            raise ValueError("expected UV in unit square")
        scale = np.array([r - 1, c - 1 + int(self.periodic)])
        ij = np.minimum((a * scale).astype(int), scale - 1)
        u, v = (a * scale - ij).T
        i, j = ij.T
        lo = i * c + j
        right = i * c + (j + 1) % c
        hi = u + v > 1
        indices = np.stack((np.where(hi, right + c, lo), lo + c, right), 1)
        weights = np.stack(
            (np.abs(1 - u - v), np.where(hi, 1 - v, u), np.where(hi, 1 - u, v)), 1
        )
        p = np.ascontiguousarray(
            self.positions[:, layer].reshape(f, r * c, 3), dtype=np.float64
        )
        if device == "gpu":
            out = np.zeros((f, len(a), 3))
            _kernel("material_sample").run(
                out, [p, indices.astype(np.int32), weights], (len(a), f, r * c, 0)
            )
            return out
        if device != "cpu":
            raise ValueError("expected cpu or gpu")
        return np.einsum("fnkc,nk->fnc", p[:, indices], weights)

    def inverted(self, *, device="cpu", orientation=1):
        """Flag nonpositive oriented corners, including those at the initial time."""
        from .checks import corner_check

        return corner_check(self, device=device, orientation=orientation).values <= 0


def _prepare(w):
    if w.get("inclusion") is not None:
        raise NotImplementedError("rigid inclusion contact needs a separate solver")
    r, c = w["rows"], w["cols"]
    periodic = w["periodic"]
    steps, cycles = w["substeps"], w["cycles"]
    if (
        type(periodic) != bool
        or any(type(v) != int or v < 1 for v in (r, c, steps, cycles))
        or r < 2
        or c < 2 + periodic
    ):
        raise ValueError("invalid material grid or budget")
    fps, sec, damping = _numbers([w["fps"], w["seconds"], w["damping"]], (3,))
    if fps <= 0 or sec <= 0 or damping < 0 or round(sec * fps) < 1:
        raise ValueError("invalid time domain")
    h = 1 / (fps * steps)
    m = r * c
    n = 2 * m
    p = _numbers(w["points"], (n, 3))
    mass = _numbers(w["mass"], (n,))
    if (mass <= 0).any():
        raise ValueError("mass must be positive")
    times = np.arange(1, round(sec * fps) * steps + 1) * h
    control = np.zeros((len(times), n, 4))
    control[:, :, 3] = 1 / mass
    for pin in w["pins"]:
        ids = np.asarray(pin["ids"])
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= n))
        ):
            raise ValueError("bad pin")
        t = times[times <= _numbers(pin["until"], ())]
        shift = _numbers([_signal(s, t) for s in pin["shift"]], (3, len(t))).T
        control[: len(t), ids, :3] = p[ids] + shift[:, None]
        control[: len(t), ids, 3] = 0
    k = w["material"]
    edges = []
    faces = []
    used = [set() for _ in range(n)]

    def edge(a, b, kind, axis):
        busy = used[a] | used[b]
        color = 0
        while color in busy:
            color += 1
        used[a].add(color)
        used[b].add(color)
        edges.append((color, a, b, k[kind], axis))

    for i in range(r):
        for j in range(c):
            a = i * c + j
            b = i * c + (j + 1) % c
            ok = periodic or j < c - 1
            edge(a, a + m, "through", 3)
            for axis, other in enumerate((a + c, b)):
                if i == r - 1 if axis == 0 else not ok:
                    continue
                edge(a, other, "stretch", axis)
                edge(a + m, other + m, "stretch", axis)
                edge(a, other + m, "shear", axis)
                edge(a + m, other, "shear", axis)
            if i < r - 1 and ok:
                for l in (0, m):
                    edge(a + l, b + c + l, "diagonal", 2)
                    edge(b + l, a + c + l, "diagonal", 2)
                faces.extend(((a, a + c, b), (b, a + c, b + c)))
    color, a, b, comp, axis = map(np.asarray, zip(*sorted(edges, key=lambda e: e[0])))
    spans = np.r_[0, np.cumsum(np.bincount(color))].astype(np.int32)
    ends = np.stack([a, b], 1).astype(np.int32)
    alpha = _numbers(comp, (len(a),)) / h**2
    base = np.linalg.norm(p[a] - p[b], axis=1)
    if (base <= 1e-8).any() or (alpha < 0).any():
        raise ValueError("invalid edge")
    rest = base[None, :].copy()
    if w["drive"]:
        rest = np.tile(base, (len(times), 1))
        for d in w["drive"]:
            du, dv = _numbers([d["u"], d["v"]], (2, n))

            def strain(x, du=du, dv=dv):
                i, j = a % m + x, b % m + x
                u = (du[i] + du[j]) * 0.5
                v = (dv[i] + dv[j]) * 0.5
                return np.where(
                    axis == 0,
                    u,
                    np.where(axis == 1, v, np.where(axis == 2, (u + v) * 0.5, 0)),
                )

            s0, s1 = strain(0), strain(m)
            factor = np.where(
                (a < m) != (b < m), (s0 + s1) * 0.5, np.where(a < m, s0, s1)
            )
            rest += _signal(d["wave"], times)[:, None] * factor * base
        if not np.isfinite(rest).all() or (rest <= 0).any():
            raise ValueError("invalid rest metric")
    wind = w.get("wind")
    air = np.zeros((len(times), 3))
    ring = np.zeros((m, 13), np.int32)
    if wind:
        air[:] = np.stack([_signal(wind[k], times) for k in "xyz"], 1)
        for tri in faces:
            for i, a0 in enumerate(tri):
                s = 1 + ring[a0, 0] * 2
                ring[a0, s : s + 2] = tri[(i + 1) % 3], tri[(i + 2) % 3]
                ring[a0, 0] += 1
    ground = w.get("ground")
    params = _numbers(
        [
            h,
            np.exp(-h * damping),
            *w["gravity"],
            ground["y"] + k["pad"] if ground else 0,
            ground["mu"] if ground else -1,
            wind["normal"] if wind else 0,
            wind["skin"] if wind else 0,
        ],
        (9,),
    )
    if (ground and params[6] < 0) or min(params[7:]) < 0:
        raise ValueError("negative friction or drag")
    return p, control, ends, alpha, rest, spans, params, ring, air


@lru_cache(maxsize=1)
def _small_kernel():
    from tinghua._opencl import _Engine

    return _Engine("motion/material.cl", defines=b"-DSMALL_SHEET")


def solve_material(world, *, device, record_substeps=False, contact=None):
    """Run the archived double-sheet world format. Select cpu or gpu explicitly."""
    if contact is not None and device != "gpu":
        raise ValueError("moving contacts require GPU")
    p, control, ends, alpha, rest, spans, k, ring, air = _prepare(world)
    sub, cycles = world["substeps"], world["cycles"]
    rate = world["fps"]
    if record_substeps:
        rate *= sub
        sub = 1
    n = len(p)
    frames = len(control) // sub
    out = np.empty((frames + 1, n, 3))
    out[0] = p
    if device == "gpu":
        if contact is None:
            engine = (
                _small_kernel()
                if n <= 448 and len(ends) <= 2688
                else _kernel("material")
            )
        else:
            from .obstacles import (
                SphereContact,
                SurfaceContact,
                batches,
                contact_kernel,
            )

            if not isinstance(contact, (SphereContact, SurfaceContact)):
                raise TypeError("expected SphereContact or SurfaceContact")
            mesh = isinstance(contact, SurfaceContact)
            if mesh and contact.track.fps != world["fps"] * world["substeps"]:
                raise ValueError("driver must use the material substep rate")
            obstacles = contact.data(len(control) + 1)
            initial = MaterialTrack(
                p.reshape(1, 2, world["rows"], world["cols"], 3),
                world["periodic"],
                rate,
                "input",
            )
            triangles, offsets = batches(initial)
            engine = contact_kernel(mesh)
            k = np.r_[
                k,
                contact.clearance,
                contact.friction,
                len(offsets) - 1,
                obstacles.shape[1],
            ]
        first = 3 * n + len(ends)
        state = np.zeros((first + min(frames, 16) * n, 4))
        state[:n, :3] = p
        layout = np.array(
            [n, len(ends), len(spans) - 1, sub, cycles, int(len(rest) > 1)], np.int32
        )
        # Keep only the live substeps and at most sixteen snapshots on the device.
        for start in range(0, frames, 16):
            end = min(start + 16, frames)
            chunk = slice(start * sub, end * sub)
            targets = rest[chunk] if len(rest) > 1 else rest
            args = [
                layout,
                control[chunk],
                ends,
                alpha,
                targets,
                spans,
                k,
                ring,
                air[chunk],
            ]
            if contact is not None:
                args.extend(
                    [triangles, offsets, obstacles[start * sub : end * sub + 1]]
                )
            engine.run(state, args, (128, 1, 0, end - start), local=(128, 1))
            out[start + 1 : end + 1] = state[
                first : first + (end - start) * n, :3
            ].reshape(-1, n, 3)
        label = engine.name
    elif device == "cpu":
        _cpu(out, control, ends, alpha, rest, spans, k, ring, air, sub, cycles)
        label = "numpy"
    else:
        raise ValueError("expected cpu or gpu")
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite material state")
    return MaterialTrack(
        out.reshape(frames + 1, 2, world["rows"], world["cols"], 3),
        world["periodic"],
        rate,
        label,
    )


def _cpu(out, control, ends, alpha, rest, spans, k, ring, air, sub, cycles):
    p = out[0].copy()
    vel = np.zeros_like(p)
    h = k[0]
    groups = [slice(i, j) for i, j in itertools.pairwise(spans)]
    for t, row in enumerate(control):
        last = p.copy()
        inv = row[:, 3]
        free = inv > 0
        p[~free] = row[~free, :3]
        if ring[:, 0].any():
            impulse = np.zeros((len(ring), 3))
            for i in range(6):
                a = np.flatnonzero(ring[:, 0] > i)
                b, c = ring[a, 1 + 2 * i : 3 + 2 * i].T
                x = np.cross(p[b] - p[a], p[c] - p[a])
                l = np.linalg.norm(x, axis=1)[:, None] + 1e-15
                normal = x / l
                rel = air[t] - (vel[a] + vel[b] + vel[c]) / 3
                vn = (normal * rel).sum(1)[:, None]
                impulse[a] += h * l / 12 * (k[7] * abs(vn) * vn * normal + k[8] * rel)
            vel += np.tile(impulse, (2, 1)) * inv[:, None]
        p[free] += h * (vel[free] * k[1] + h * k[2:5])
        lam = np.zeros_like(alpha)
        target = rest[t % len(rest)]
        for it in range(cycles):
            for s in groups[::-1] if it % 2 else groups:
                a, b = ends[s].T
                d = p[a] - p[b]
                l = np.sqrt(np.einsum("ij,ij->i", d, d))
                w = inv[a] + inv[b]
                active = (w > 0) & (l > 1e-6)
                dl = np.divide(
                    target[s] - l - alpha[s] * lam[s],
                    w + alpha[s],
                    out=np.zeros_like(l),
                    where=active,
                )
                lam[s] += dl
                shift = (dl / np.maximum(l, 1e-6))[:, None] * d
                p[a] += inv[a, None] * shift
                p[b] -= inv[b, None] * shift
            if k[6] >= 0:
                a = free & (p[:, 1] < k[5])
                d = p[a] - last[a]
                d[:, 1] = 0
                p[a] -= (
                    d
                    * np.minimum(
                        1, k[6] * (k[5] - p[a, 1]) / (np.linalg.norm(d, axis=1) + 1e-13)
                    )[:, None]
                )
                p[a, 1] = k[5]
        vel = (p - last) / h
        if (t + 1) % sub == 0:
            out[(t + 1) // sub] = p


def visible_samples(marks, triangles):
    """GPU visibility of ordered pen samples in orthographic camera coordinates.
    Input [frame, sample, 3] and [frame, triangle, 3, 3], larger z nearer.
    """
    p = np.ascontiguousarray(marks, dtype=np.float64)
    faces = np.ascontiguousarray(triangles, dtype=np.float64)
    if (
        p.ndim != 3
        or p.shape[2] != 3
        or faces.ndim != 4
        or faces.shape[2:] != (3, 3)
        or faces.shape[0] != len(p)
        or not p.size
        or not faces.size
        or not np.isfinite(p).all()
        or not np.isfinite(faces).all()
    ):
        raise ValueError("invalid projected marks or faces")
    out = np.empty(p.shape[:2], np.int32)
    _kernel("material_visibility").run(
        out, [p, faces], (p.shape[1], len(p), faces.shape[1], 0)
    )
    return out.astype(bool)
