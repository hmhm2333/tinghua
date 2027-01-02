"""Solve a short ordered, corresponding brush group in one device pass."""

import numpy as np

from .._arrays import validate
from .project import project_cpu, project_gpu
from .rhythm import Rhythm
from .space import _angle, _origin


def _move_base(t, z, edge):
    """Estimate how far a vibrating root projects beyond its first sample.

    Only extrapolate if the resulting *observed* attachment is substantially
    quieter under a material-space offset. All strokes share a relative offset.
    """
    dt = np.diff(t)[:, None]

    def accel(p):
        return np.diff(np.diff(p, axis=0) / dt, axis=0)

    a, b = accel(z), accel(edge)
    r = np.vdot(b, b).real
    if r < 1.0e-12:
        return 0.0
    amount = np.clip(np.vdot(a, b).real / r, 0.0, 1.5)
    if np.linalg.norm(a - amount * b) < 0.65 * np.linalg.norm(a):
        return float(amount)
    return 0.0


def solve(keys, xy, width, offsets, query, *, device="cpu"):
    k, p, w, o, q = validate(keys, xy, width, offsets, query)
    t = (k - k[0]) / (k[-1] - k[0])
    s = (q - k[0]) / (k[-1] - k[0])
    r = Rhythm(t, s)
    z = p[:, :, 0] + 1j * p[:, :, 1]
    c = z.mean(axis=1)
    x = z - c[:, None]
    a = _angle(x)
    aq = r.fit(a, "turn")
    u = np.exp(1j * aq)
    base = x * np.exp(-1j * a)[:, None]
    origin = _origin(r, c, a, aq)
    count = np.diff(o)
    who = np.repeat(np.arange(len(count)), count)
    profile = np.add.reduceat(base, o[:-1], axis=1) / count
    center = r.fit(profile, "stroke center") * u[:, None] + origin[:, None]
    local = base - profile[:, who]
    first = o[:-1]
    d = np.diff(z, axis=1, prepend=z[:, :1])
    d[:, first] = 0
    interior = np.delete(np.arange(z.shape[1]), first)
    bend = np.unwrap(np.angle(d), axis=0)
    distance = np.abs(d)
    length = distance[:, interior]
    strain = float(np.median(length.std(0) / np.maximum(length.mean(0), 1.0e-12)))
    spread = np.linalg.norm(base - base.mean(0)) / (np.linalg.norm(base) + 1.0e-12)
    turn = np.ptp(a)

    def effort(points):
        v = np.diff(points, axis=0) / np.diff(t)[:, None]
        return np.linalg.norm(np.diff(v, axis=0)) / np.sqrt(v.size)

    start = effort(z[:, first])
    end = effort(z[:, o[1:] - 1])
    reverse = start > end
    flex = np.sqrt(np.mean(np.var(bend[:, interior] - a[:, None], axis=0)))
    bias = 1 / (1 + (min(start, end) / max(start, end, 1.0e-8) / 0.50) ** 6)
    bias *= 1.0 / (1.0 + (0.05 / (flex + 1.0e-12)) ** 3)
    bias *= 1.0 / (1.0 + (turn / 2.45) ** 6)
    share = 1 / (1 + (strain / 0.016) ** 2)
    screen = spread / (spread + 0.012 + 0.32 * turn**3)
    if spread < 1.0e-8:
        screen, bias, share = 0.0, 0.0, 0.0
    ops = []

    def field(name, v):
        value, method = r.operator(v)
        ops.append(value)
        r.obs.append((name, method))

    field("horizontal", x.real)
    field("vertical", x.imag)
    field("corotating shape", local)
    field("length", length)
    field("tangent", bend[:, interior])
    field("width", w)
    pivot = o[1:] - 1 if reverse else first
    edge = pivot if reverse else pivot + 1
    sign = -1 if reverse else 1
    delta = _move_base(t, z[:, pivot], sign * d[:, edge]) if bias > 0.05 else 0.0
    z0 = z[:, pivot] - delta * sign * d[:, edge]
    anchor = r.fit(z0.real, "attachment x") + 1j * r.fit(z0.imag, "attachment y")
    if delta:
        anchor += delta * sign * (ops[3] @ distance[:, edge]) * np.exp(1j * (ops[4] @ bend[:, edge]))
    blend = (float(screen), float(share), float(bias), float(reverse))
    if device not in ("cpu", "gpu"):
        raise ValueError("choose cpu or gpu")
    scatter = project_gpu if device == "gpu" else project_cpu
    P, W = scatter(o, x, local, distance, bend, w, ops, origin, u, center, anchor, blend)
    # Warn on motion ambiguity and width extrapolation, without rewriting keys.
    risk = W < 0.4 * w.min(axis=0)
    if risk.any():
        W[risk] = np.exp(ops[5] @ np.log(w))[risk]
    dst, src = np.where(s[:, None] == t[None, :])
    P[dst] = p[src]
    W[dst] = w[src]
    return (
        P,
        W,
        dict(
            blend=blend,
            clamped_tip=bool(reverse),
            root_offset=delta,
            strain=strain,
            spread=float(spread),
            angles=np.diff(a).tolist(),
            small_widths=int(risk.sum()),
            fields=r.obs,
        ),
    )


def predict(keys, xy, width, offsets, query, *, device="cpu"):
    return solve(keys, xy, width, offsets, query, device=device)[0:2]
