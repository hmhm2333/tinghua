"""Sub-frame contact suggestions for ballistic motion under one-way impulses.

Only for an artist-identified body and a fixed directed normal. Positive
displacement is toward the obstacle. Units are paper units and exposure ticks.
The short-contact approximation does not draw a compressed shape.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Contact:
    time: float
    interval: tuple
    jump: float
    incoming: float
    outgoing: float
    frame: int
    already_key: bool
    uncertainty: tuple


def observe(keys, xy, axis, *, acceleration=None, tolerance):
    k = np.asarray(keys, dtype="d")
    p = np.asarray(xy, dtype="d")
    n = np.asarray(axis, dtype="d")
    if (
        k.ndim != 1
        or len(k) < 5
        or (np.diff(k) <= 0).any()
        or not np.equal(k, np.round(k)).all()
        or p.ndim != 3
        or len(p) != len(k)
        or p.shape[1] == 0
        or p.shape[2] != 2
        or n.shape != (2,)
        or np.linalg.norm(n) == 0
        or tolerance < 0
        or not all(np.isfinite(z).all() for z in [k, p, n, tolerance])
    ):
        raise ValueError(
            "supply ordered integer keys, finite source groups, a normal and positional tolerance"
        )
    normal = n / np.linalg.norm(n)
    c = p.mean(axis=1) @ normal
    h = np.diff(k)
    mid = (k[:-1] + k[1:]) * 0.5
    speed = np.diff(c) / h
    delta = np.diff(speed)
    span = np.diff(mid)
    bound = 2 * tolerance * (1 / h[:-1] + 1 / h[1:])
    if acceleration is None:
        # Contact may only *reduce* velocity towards this side. A clean
        # triple of free readings is needed to identify gravity.
        acceleration = np.max(delta / span)
        if acceleration <= 0:
            raise ValueError("no positive free flight acceleration observed")
        estimated = True
    else:
        estimated = False
        if acceleration <= 0 or not np.isfinite(acceleration):
            raise ValueError("expected positive acceleration")
    a = float(acceleration)
    excess = a * span - delta
    noise = bound + 1.0e-10
    if estimated:
        noise = noise + span * max(bound / span)
    active = np.flatnonzero(excess > noise)
    blocks = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    found = []
    unresolved = []
    if np.any(excess < -noise):
        unresolved.append("motion inconsistent with acceleration or normal")
    for ids in blocks:
        if not len(ids):
            continue
        i, j = int(ids[0]) + 1, int(ids[-1]) + 1
        if len(ids) > 2:
            unresolved.append([int(k[i - 1]), int(k[j + 1]), "multiple or extended impulse"])
            continue
        J = float(excess[ids].sum())
        if len(ids) == 2:
            # The two acceleration deficits share one velocity jump.
            # Ratio of the later deficit to the sum yields its sub-gap phase.
            t = k[i] + (k[j] - k[i]) * excess[j - 1] / J
            left, right = excess[ids]
            nl, nr = noise[ids]
            lo = k[i] + h[i] * (right - nr) / (left + nl + right - nr)
            hi = k[i] + h[i] * (right + nr) / (left - nl + right + nr)
        else:
            if i == 1 or i == len(k) - 2:
                unresolved.append([int(k[i - 1]), int(k[i + 1]), "not bracketed"])
                continue
            t = k[i]
            lo = k[i] - h[i - 1] * min(1.0, noise[i - 2] / J)
            hi = k[i] + h[i] * min(1.0, noise[i] / J)
        incoming = speed[i - 1] + a * (t - mid[i - 1])
        outgoing = speed[j] + a * (t - mid[j])
        if incoming <= 0 or outgoing >= 0:
            unresolved.append([int(k[i - 1]), int(k[j + 1]), "no reversal"])
            continue
        f = int(round(t))
        found.append(
            asdict(
                Contact(
                    float(t),
                    (int(k[i]), int(k[j])),
                    J,
                    float(incoming),
                    float(outgoing),
                    f,
                    bool(f in k),
                    (float(lo), float(hi)),
                )
            )
        )
    return dict(
        axis=normal.tolist(), acceleration=a, estimated=estimated, contacts=found, unresolved=unresolved
    )


def flight(keys, xy, query, readings):
    """Candidate normal translation. Keeps every given position unchanged."""
    k = np.asarray(keys, dtype="d")
    q = np.asarray(query, dtype="d")
    if not np.isfinite(q).all() or np.any(q < k[0]) or np.any(q > k[-1]):
        raise ValueError("times outside observed interval")
    if readings["unresolved"]:
        raise ValueError("more observation needed")
    n = np.asarray(readings["axis"])
    z = np.asarray(xy).mean(1) @ n
    i = (np.searchsorted(k, q, side="right") - 1).clip(0, len(k) - 2)
    u = (q - k[i]) / (k[i + 1] - k[i])
    result = (1 - u) * z[i] + u * z[i + 1] + 0.5 * readings["acceleration"] * (q - k[i]) * (q - k[i + 1])
    for contact in readings["contacts"]:
        t = contact["time"]
        r = np.maximum(k - t, 0)
        result -= contact["jump"] * (np.maximum(q - t, 0) - np.interp(q, k, r))
    return result


def rebound(keys, xy, width, offsets, query, *, axis, tolerance, shape, acceleration=None, device="cpu"):
    """Caller explicitly chooses regular or one-exposure changes at contact.

    This uses the body center projected on the supplied normal. No floor
    height or shape reconstruction is inferred. Free trajectories remain
    continuous. An observed squash can be restricted to its own exposure.
    """
    from .field import solve

    k, p, w, q = map(np.asarray, (keys, xy, width, query))
    obs = observe(k, p, axis, acceleration=acceleration, tolerance=tolerance)
    if shape == "contact_key_only":
        special = [v["frame"] for v in obs["contacts"] if v["already_key"]]
        keep = ~np.isin(k, special)
        if not keep[0] or not keep[-1]:
            raise ValueError("contact at an endpoint needs a drawing")
    elif shape == "continuous":
        keep = np.ones(len(k), bool)
    else:
        raise ValueError("specify continuous or contact_key_only")
    height = flight(k, p, q, obs)
    # Remove the constrained normal motion from the interpolation problem.
    normal = np.asarray(obs["axis"])
    shift = p.mean(1) @ normal
    local = p - shift[:, None, None] * normal
    out, widths, info = solve(k[keep], local[keep], w[keep], offsets, q, device=device)
    out += (height - out.mean(1) @ normal)[:, None, None] * normal
    m, n = np.where(q[:, None] == k[None, :])
    out[m] = p[n]
    widths[m] = w[n]
    return out, widths, obs
