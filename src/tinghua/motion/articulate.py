"""Partially constrained 2D material transport. Known time law, unknown pivots.

Only correspondences and timing enter. Exact co-rigid charts give Dirichlet
boundary values. Unassigned points are bound to a local vector field instead.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ._arrays import validate
from ._joint_chart import nearby, pieces, trace
from ._joint_noisy import approximation, network


@lru_cache(maxsize=1)
def _device():
    from tinghua._opencl import _Engine

    return _Engine(str(Path(__file__).with_name("turn.cl").resolve()))


def transported(r, a, wr, wa, device):
    if device == "cpu":
        return (wr @ r) * np.exp(1j * (wa @ a))
    if device != "gpu":
        raise ValueError("choose gpu or cpu explicitly")
    out = np.empty((len(wr), r.shape[1]), np.complex128)
    _device().run(
        out,
        [np.ascontiguousarray(v, np.float64) for v in (r, a, wr, wa)],
        (out.shape[1], len(wr), len(r), 0),
    )
    return out


def _blend(t, q, values, mode):
    z = np.searchsorted(t, q, side="right") - 1
    z = np.clip(z, 0, len(t) - 2)
    u = ((q - t[z]) / (t[z + 1] - t[z]))[:, None]
    if mode == "ease":
        u = u * u * (3 - 2 * u)
    elif mode != "line":
        raise ValueError(mode)
    return values[z] + u * (values[z + 1] - values[z])


TAU = 2.0 * np.pi


def difference(a, b, n):
    e = len(a)
    return coo_matrix(
        (np.r_[-np.ones(e), np.ones(e)], (np.tile(np.arange(e), 2), np.r_[a, b])), shape=(e, n)
    ).tocsr()


def rotations(d, a, b, D, w, known, steps):
    local = np.angle(d[1:] * d[:-1].conj())
    spin = abs(D.T) @ (w * np.exp(1j * local)).T
    phase = np.angle(spin.T)
    phase[:, known] = steps[:, known]
    gradient = np.angle(np.exp(1j * (phase[:, b] - phase[:, a])))
    # A hinge is allowed to have a discontinuous angular velocity.
    bend = np.max(abs(gradient), axis=0)
    reliability = w / (1.0 + (bend / 1.5) ** 4)
    P = D.T.multiply(reliability).tocsr()
    penalty = known * (2.0 + w.mean()) + 0.0000002
    system = splu((P @ D + diags(penalty)).tocsc())
    guide = system.solve(P @ gradient.T + penalty[:, None] * (known * phase).T).T
    # The gauge of a component with no resolved joint remains arbitrary.
    count, groups = connected_components(D.T @ D, directed=False)
    for g in range(count):
        who = groups == g
        if not known[who].any():
            corr = np.sum(np.exp(1j * (phase[:, who] - guide[:, who])), axis=1)
            guide[:, who] += np.angle(corr)[:, None]
    lifted = phase + TAU * np.rint((guide - phase) / TAU)
    lifted[:, known] = steps[:, known]
    edge = local + TAU * np.rint((0.5 * (lifted[:, a] + lifted[:, b]) - local) / TAU)
    phi = np.vstack([np.zeros(len(known)), np.cumsum(lifted, axis=0)])
    angle = np.angle(d[:1]) + np.vstack([np.zeros(len(a)), np.cumsum(edge, axis=0)])
    return phi, angle, groups


def base(z, t, q, H, phase):
    # Variable projection of z(t)=a+vt+r(t)h near the translating root.
    X = np.column_stack([np.ones_like(t), t])
    Y = np.column_stack([np.ones_like(q), q])
    inv = np.linalg.pinv(X)
    R = np.exp(1j * phase)
    dep = z - X @ (inv @ z)
    dr = R - X @ (inv @ R)
    lever = np.sum(dr.conj() * dep, axis=0) / (np.sum(abs(dr) ** 2, axis=0) + 1.0e-7)
    root = z - R * lever
    fit = inv @ root
    err = np.mean(abs(root - X @ fit) ** 2, axis=0) + (0.018 * abs(lever)) ** 2
    # Select in a narrow neighbourhood of the best fit. An irreducible
    # error floor common to every control must not turn the entire object
    # into a translation constraint.
    delta = err - err.min()
    band = max(1.0e-8, min(err.min() + 0.0001, np.quantile(delta, 0.025) * 0.13))
    confidence = 1.0 / (1.0 + delta / band) ** 3
    confidence /= confidence.sum()
    # The unsupported displacement of the base is a translation residual.
    # Do not apply the local joint's easing clock to the object's travel.
    new = Y @ fit + np.exp(1j * (H @ phase)) * lever + _blend(t, q, root - X @ fit, "line")
    return confidence, new


def estimate(
    keys,
    xy,
    width,
    offsets,
    query,
    *,
    device="cpu",
    neighbours=16,
    decay=2.55,
    stretch=0.055,
    smooth=1.7,
    pen=4.5,
    use_joints=True,
    soft=True,
    relax=1.0,
):
    t, p, w, o, q = validate(keys, xy, width, offsets, query)
    if len(t) < 4:
        raise ValueError("need at least four observations to test an unknown translating pivot")
    if device not in ("cpu", "gpu"):
        raise ValueError("choose cpu or gpu")
    tn = (t - t[0]) / (t[-1] - t[0])
    qn = (q - t[0]) / (t[-1] - t[0])
    z = p[..., 0] + 1j * p[..., 1]
    n = z.shape[1]
    H = _blend(t, q, np.eye(len(t)), "ease")
    a, b, own = nearby(z, o, neighbours)
    eps = 2.0e-9 * max(float(np.std(z)), 1.0)
    patches = pieces(z, a, b, eps) if use_joints else []
    live, roots = trace(patches, tn, qn, H, 10 * eps)
    noise = 0.0
    if use_joints and soft and not live:
        patches, noise = approximation(z, o, a, b, own)
        live, roots = network(patches, tn, qn, H, noise)
    known = np.zeros(n, bool)
    spins = np.zeros((len(t) - 1, n))
    y = np.zeros((len(q), n), complex)
    J = _blend(t, q, np.eye(len(t)), "line")
    taper = (2.0 * (1.0 - np.sum(J**2, axis=1)))[:, None]
    for j, (center, turn, theta, parent) in live.items():
        piece = patches[j]
        ii = piece.ids
        known[ii] = True
        spins[:, ii] = np.diff(theta)[:, None]
        body = (z[:, ii] - piece.center[:, None]) * piece.basis[:, None].conj()
        current = H @ body
        if noise > 0.0:
            # The template is inferred from all poses. Restore every authored
            # point at its key; shrink only the inconsistent shape residual.
            rest = body.mean(axis=0, keepdims=True)
            var = np.mean(abs(body - rest) ** 2, axis=0, keepdims=True)
            fidelity = np.minimum(1.0, noise**2 / np.maximum(var, 1.0e-20))
            current += relax * taper * fidelity * (rest - current)
        y[:, ii] = center[:, None] + turn[:, None] * current
    report = dict(
        patches=len(patches),
        roots=len(roots),
        noise=float(noise),
        joined=len(live),
        fixed=int(known.sum()),
    )
    if not known.all():
        d = z[:, b] - z[:, a]
        length = abs(d)
        avg = np.mean(length, axis=0)
        spacing = np.median(avg)
        strain = np.std(length, axis=0) / np.maximum(avg, 1.0e-12)
        dist = np.maximum(avg / (spacing + 1.0e-9), 0.23)
        weight = np.where(own, pen, 1.0) / (dist**decay * (1.0 + (strain / stretch) ** 2) ** smooth)
        # Repeated points can coincide, but they do not define a direction.
        weight = np.where(avg < eps, 3.0, weight)
        D = difference(a, b, n)
        phi, theta, g = rotations(d, a, b, D, weight, known, spins)
        desired = transported(length, theta, H, H, device)
        prior = np.zeros_like(y)
        strength = np.zeros(n)
        for j in range(g.max() + 1):
            m = g == j
            if not known[m].any():
                strength[m], prior[:, m] = base(z[:, m], tn, qn, H, phi[:, m])
        P = D.T.multiply(weight).tocsr()
        K = P @ D
        free = ~known
        F = splu((K[free][:, free] + diags(strength[free])).tocsc())
        rhs = P[free] @ desired.T - K[free][:, known] @ y[:, known].T
        rhs += (prior[:, free] * strength[free]).T
        y[:, free] = (F.solve(rhs.real) + 1j * F.solve(rhs.imag)).T
    value = np.stack([y.real, y.imag], axis=-1)
    sizes = H @ w
    m, i = np.where(q[:, None] == t[None, :])
    value[m] = p[i]
    sizes[m] = w[i]
    return value, sizes, report


def predict(keys, xy, width, offsets, query, *, device="cpu"):
    return estimate(keys, xy, width, offsets, query, device=device)[:2]
