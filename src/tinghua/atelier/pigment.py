"""Synthetic three-band paint. Work in linear RGB, encode only for display."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _values(data, label, upper=None):
    a = np.asarray(data)
    if a.dtype.kind not in "fiu" or a.dtype.itemsize > 8:
        raise ValueError(f"{label} must be real numbers")
    if not np.isfinite(a).all() or (a < 0).any() or (upper is not None and (a > upper).any()):
        limit = "nonnegative" if upper is None else f"in [0, {upper}]"
        raise ValueError(f"{label} must be finite and {limit}")
    return a


def _reflectance(data):
    a = _values(data, "linear RGB", 1)
    if a.shape[-1:] != (3,) or a.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 linear RGB (..., 3)")
    return a


def decode_rgb(rgb8) -> np.ndarray:
    """Decode uint8 sRGB (..., 3) to float64 linear RGB."""
    rgb = np.asarray(rgb8)
    if rgb.shape[-1:] != (3,) or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 sRGB (..., 3)")
    x = rgb / 255.0
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def encode_rgb(rgb) -> np.ndarray:
    """Encode linear RGB (..., 3) to uint8 sRGB with nearest rounding."""
    x = _reflectance(rgb).astype(np.float64, copy=False)
    y = np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
    return np.rint(255 * y).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class Pigment:
    """Absorption k and scattering s per unit depth, in RGB channel order."""

    k: tuple[float, float, float]
    s: tuple[float, float, float]

    def __post_init__(self):
        for name in ("k", "s"):
            a = _values(getattr(self, name), name)
            if a.shape != (3,):
                raise ValueError(f"{name} needs three coefficients")
            object.__setattr__(self, name, tuple(map(float, a)))


def presets() -> dict[str, Pigment]:
    """Fresh palette of synthetic samples from the public study 15."""
    return {
        "yellow": Pigment((.028, .095, 2.60), (1.25, 1.21, .58)),
        "cyan": Pigment((2.30, .16, .075), (.38, .83, 1.03)),
        "ochre_low": Pigment((.21796009146989748, .620648362432902, 1.2790180078402604),
                             (.08,) * 3),
        "ochre_high": Pigment((.3950198623506649, 2.317382155205096, 11.501388889037464),
                              (2.5,) * 3),
    }


def _coefficients(paints):
    if (not isinstance(paints, Sequence) or not paints
            or not all(isinstance(p, Pigment) for p in paints)):
        raise ValueError("expected a nonempty sequence of Pigment values")
    return np.array([p.k for p in paints]), np.array([p.s for p in paints])


def mix(pigments: Sequence[Pigment], weights) -> Pigment:
    """Make a uniform palette recipe from relative volumes, independent of depth."""
    k, s = _coefficients(pigments)
    w = _values(weights, "volumes").astype(np.float64, copy=False)
    if w.shape != (len(k),) or not w.any():
        raise ValueError("need one volume per pigment and a positive total")
    w = w / w.max()
    w /= w.sum()
    return Pigment(w @ k, w @ s)


def _layer(g, k, s, d):
    """Finite Kubelka–Munk film on g, with no K/S or subtractive q-k."""
    q = np.sqrt(k) * np.sqrt(k + 2 * s)
    plus = q + k
    minus = 2 * s * np.divide(k, plus, out=np.zeros_like(q), where=plus > 0)
    # u = (1-exp(-2qd))/(2q), including its limit d at q=0.
    # At infinite optical depth exp(-z) is exactly zero in binary64.
    with np.errstate(over="ignore"):
        z = 2 * q * d
    e = np.exp(-z)
    u = -np.expm1(-z)
    np.divide(u, 2 * q, out=u, where=q > 0)
    np.copyto(u, d, where=q == 0)
    # Both other terms are bounded by one. An overflowing pure-scattering
    # term gives unit reflectance, including at the largest finite depth.
    with np.errstate(over="ignore"):
        scatter = s * (1 - g) * u
    np.minimum(scatter, np.finfo(np.float64).max, out=scatter)
    return (scatter + g * (e + minus * u)) / (scatter + e + plus * u)


def _flat(k, s, mode):
    if mode == "linear":
        # The digital reference colour is one unit on the study's light paper.
        return _layer(.92, k, s, 1.0)
    if ((k == 0) & (s == 0)).any():
        raise ValueError("an inert channel has no opaque colour")
    return s / (k + s + np.sqrt(k) * np.sqrt(k + 2 * s))


def apply(base, pigment: Pigment | Sequence[Pigment], amount, mode="glaze") -> np.ndarray:
    """Return a new linear RGB array of the same shape and dtype as base.

    glaze: deposit a film of the given depth on the current dry base.
    mix: deposit a single mixed film from a sequence of N paints and N depths.
    opaque: area coverage of the infinite-depth colour.
    linear: area coverage of a fixed unit swatch on 0.92 paper.

    Amount is scalar or one value per pixel, with an extra final N axis for
    mix. Depths are nonnegative. Area fractions are in [0, 1].
    """
    g = _reflectance(base)
    dtype = g.dtype
    if mode == "mix":
        k, s = _coefficients(pigment)
        tail = (len(k),)
    elif mode in ("glaze", "opaque", "linear") and isinstance(pigment, Pigment):
        k, s = np.asarray(pigment.k), np.asarray(pigment.s)
        tail = ()
    else:
        raise ValueError("expected a Pigment for glaze, opaque or linear, or a sequence for mix")

    flat = mode in ("opaque", "linear")
    a = _values(amount, "amount", 1 if flat else None)
    if a.shape not in (tail, g.shape[:-1] + tail):
        raise ValueError(f"expected amount shape {tail} or {g.shape[:-1] + tail}")

    with np.errstate(over="raise", under="ignore", invalid="raise", divide="raise"):
        if flat:
            colour = _flat(k, s, mode)
        active = np.any(a > 0, axis=-1) if tail else a > 0
        if not np.any(active):
            return g.copy()
        local = not np.all(active)
        if local:
            out = g.copy()
            indices = np.nonzero(active)
            g, a = g[indices], a[indices]
        g = g.astype(np.float64, copy=False)
        a = a.astype(np.float64, copy=False)
        if mode == "mix":
            # Factor out the largest depth before forming sum(d_i * K_i)
            # and sum(d_i * S_i). Even the total depth could overflow.
            depth = a.max(axis=-1, keepdims=True)
            relative = a / depth
            result = _layer(g, relative @ k, relative @ s, depth)
        elif mode == "glaze":
            result = _layer(g, k, s, a[..., None])
        else:
            alpha = a[..., None]
            result = (1 - alpha) * g + alpha * colour

        # Only roundoff at the boundary can leave the unit interval.
        np.clip(result, 0.0, 1.0, out=result)
        if local:
            out[indices] = result
            return out
        return result.astype(dtype, copy=False)
