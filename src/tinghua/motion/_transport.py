"""Share arc samples, Fourier spectra and TPS evaluation across exposures."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from ._outline import (
    _K,
    _P,
    _at,
    _coords,
    _fit,
    _loop,
    _samples,
    _tangent,
    _timing,
    _unit,
    _window,
)


@lru_cache(maxsize=1)
def _kernel():
    from tinghua._opencl import _Engine

    return _Engine(str(Path(__file__).with_name("spline.cl").resolve()))


def _weights(ctrl, disp):
    n = len(ctrl)
    P = _P(ctrl)
    K = _K(ctrl, ctrl)
    K.flat[:: n + 1] += 1.0e-8
    A = np.block([[K, P], [P.T, np.zeros((3, 3))]])
    w = solve(A, _coords(np.r_[disp, [0j, 0j, 0j]]), assume_a="sym", check_finite=False)
    return np.column_stack((_coords(np.r_[ctrl, [0j, 0j, 0j]]), w))


def closed(z):
    return np.concatenate((z, z[:1]))


def arc(z):
    p = closed(z)
    w = abs(np.diff(p))
    u = np.empty(len(p), float)
    u[0] = 0.0
    np.cumsum(w, out=u[1:])
    u /= u[-1]
    return u, p


def normalize(rows):
    return (rows - rows.mean(axis=1, keepdims=True)) / rows.std(axis=1, keepdims=True)


def corr(rows, src, dst):
    f = np.fft.fft(rows, axis=1)
    return np.fft.ifft(f[src].conj() * f[dst], axis=1) / rows.shape[1]


def paths(rings, mid, u):
    """Evaluate adjacent correlations together. Walk the selected maps in order."""
    n = 192
    ar = [arc(q) for q in rings]
    if len(ar) == 1:
        return np.interp(u % 1.0, *ar[0])[None]
    idx = np.arange(len(ar))
    dst = idx[idx != mid]
    src = dst + np.where(dst < mid, 1, -1)
    col = np.arange(len(dst))
    samples = np.arange(n) / n
    flat = normalize(np.stack([np.interp(samples, *i) for i in ar]))
    cross = corr(flat, src, dst)
    tan = corr(_tangent(flat), src, dst)
    score = (
        1.0 - 0.999 * abs(cross) - 0.001 * cross.real + 0.030 * (1 - (tan * _unit(cross).conj()).real)
    )
    key = score.argmin(axis=1)
    lo, center, hi = score[col, key - 1], score[col, key], score[col, (key + 1) % n]
    sub = np.clip(0.5 * (lo - hi) / np.maximum(1.0e-16, lo + hi - 2 * center), -0.5, 0.5)
    phase = np.zeros(len(ar))
    phase[dst] = (key + sub) / n
    fixed = {}
    by_size = defaultdict(list)
    for j, (a, b) in enumerate(zip(src, dst)):
        if len(rings[a]) == len(rings[b]):
            by_size[len(rings[a])].append(j)
    for ids in by_size.values():
        # A loop participates in up to two comparisons. Compute its spectrum once.
        active, local = np.unique(np.array([src[ids], dst[ids]]), return_inverse=True)
        s, t = local.reshape(2, -1)
        raw = np.stack([rings[i] for i in active])
        xy = corr(normalize(raw), s, t)
        dist = 1.0 - 0.999 * abs(xy) - 0.001 * xy.real
        w = np.log(np.maximum(abs(raw - np.roll(raw, 1, axis=1)), 1.0e-10))
        density = np.clip(w - np.median(w, axis=1, keepdims=True), -2, 2)
        sig = corr(density - density.mean(axis=1, keepdims=True), s, t).real
        dev = density.std(axis=1)
        k = (dist - 0.05 * sig).argmin(axis=1)
        rr = np.arange(len(k))
        sim = sig[rr, k] / np.maximum(0.00001, dev[s] * dev[t])
        gap = dist[rr, k]
        use = (gap <= center[ids] + 0.0005) | ((sim > 0.84) & (gap < center[ids] + 0.016))
        for r in np.flatnonzero(use):
            i = dst[ids[r]]
            a = rings[i]
            j = k[r]
            shifted = ar[i][0] if j == 0 else arc(np.concatenate((a[j:], a[:j])))[0]
            fixed[i] = (ar[i][0][j], ar[src[ids[r]]][0], shifted)
    us = [None] * len(ar)
    us[mid] = u
    # Changes of parametrization compose in exposure order, not in FFT order.
    for i in [*range(mid + 1, len(ar)), *range(mid - 1, -1, -1)]:
        prev = us[i - 1] if i > mid else us[i + 1]
        if i in fixed:
            origin, a, b = fixed[i]
            us[i] = (origin + np.interp(prev, a, b)) % 1.0
        else:
            us[i] = (prev + phase[i]) % 1.0
    return np.stack([np.interp(q % 1.0, *p) for q, p in zip(us, ar)])


def opencl(xy, slot, nodes, params, count):
    out = np.empty_like(xy)
    _kernel().run(out, [xy, slot, nodes, params], (len(xy), 1, count, 0))
    return out


def prepare(track, guide, *, at, method):
    mid = next(i for i, (t, _, _) in enumerate(track) if t == at)
    time = track[mid][0]
    loops = [[_loop(z) for z in rings] for t, rings, x in track]
    base = loops[mid]
    if len(base) not in (1, 2) or not all(len(f) == len(base) for f in loops) or len(guide) != len(base):
        raise ValueError("one outer boundary and at most one consistent hole required")
    outer = _samples(base[0], 192)
    center = outer.mean()
    radius = outer.std()
    if method == "rough":
        from . import _rough

        guide = [(_rough._z(g) - center) / radius for g in guide]
    else:
        guide = [(_loop(g) - center) / radius for g in guide]
    knots = [np.arange(n) / n for n in (44, 28)[: len(base)]]
    ctrl = (np.concatenate([_at(z, v) for z, v in zip(base, knots)]) - center) / radius
    ref = [(z - center) / radius for z in base]
    if method == "rough":
        adjusted, sigma = _rough._fit(ref, guide, ctrl, radius)
    elif method == "calibrated":
        from ._calibrated import _calibrate

        adjusted = _calibrate(ref, guide, ctrl, radius=radius)
    else:
        adjusted = _fit(ref, guide, ctrl)
    count = len(knots[0])
    x = ctrl[:count]
    y = adjusted[:count]
    mu = x.mean()
    gain = np.vdot(x - mu, y - y.mean()) / np.vdot(x - mu, x - mu)
    delta = y.mean() - mu
    residual = adjusted - (mu + delta + gain * (ctrl - mu))
    curves = np.concatenate([paths(column, mid, u) for column, u in zip(zip(*loops), knots)], axis=1)
    timeline = np.array([t for t, _, _ in track])
    args = (timeline, curves, ctrl, adjusted, time, radius)
    timing = _rough._timing(*args, sigma, ref, guide, knots) if method == "rough" else _timing(*args)
    support = []
    params = []
    locations = []
    for (time_i, _, xy), controls, delay in zip(track, curves, timing):
        amp = _window(time_i) / _window(time)
        c = controls[:count].mean()
        local = (controls - c) / radius
        body = _unit(np.vdot(x - mu, local[:count]))
        spin = (1 + amp * (abs(gain) - 1)) * np.exp(1j * amp * np.angle(gain))
        texture = (0.12 + 0.88 * body) * np.exp(0.5j * (amp - 1.0) * np.angle(gain))
        disp = amp * texture * residual + delay
        params.append([c, amp * delta, spin, radius])
        support.append(_weights(local, disp))
        locations.append(xy)
    src = np.ascontiguousarray(np.concatenate(locations), dtype=np.float64)
    lengths = [len(a) for a in locations]
    slots = np.repeat(np.arange(len(locations), dtype=np.int32), lengths)
    data = np.ascontiguousarray(np.concatenate(support))
    constants = np.ascontiguousarray(params, dtype=np.complex128)
    return (src, slots, data, constants, len(ctrl)), np.cumsum(lengths[:-1])


def cpu(xy, slot, nodes, params, count):
    # Slots are sorted. Cap temporary distance matrices even for dense layers.
    cuts = np.searchsorted(slot, np.arange(len(params) + 1))
    out = np.empty_like(xy)
    for i, (c, d, rotation, r) in enumerate(params):
        block = nodes[i * (count + 3) : (i + 1) * (count + 3)]
        ctr = block[:count, 0] + 1j * block[:count, 1]
        for j in range(cuts[i], cuts[i + 1], 4096):
            sl = slice(j, min(cuts[i + 1], j + 4096))
            z = (xy[sl, 0] + 1j * xy[sl, 1] - c) / r.real
            disp = _K(z, ctr) @ block[:count, 2:] + _P(z) @ block[count:, 2:]
            out[sl] = _coords(c + r.real * (d + rotation * z)) + r.real * disp
    return out


def correct(track, guide, *, at, method="outline", apply=cpu):
    args, cuts = prepare(track, guide, at=at, method=method)
    return list(np.split(apply(*args), cuts))
