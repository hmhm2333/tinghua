"""Native brush coordinate transport with an independent vectorized CPU path."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def engine():
    from tinghua._opencl import _Engine

    return _Engine(str(Path(__file__).with_name("transport.cl").resolve()))


def project_gpu(o, x, local, distance, angle, w, H, c, u, center, anchor, blend):
    k, n = x.shape
    out = np.empty((len(c), n, 4), dtype="d")
    readings = np.stack((x.real, x.imag, local.real, local.imag), axis=-1)
    properties = np.stack((distance, angle, w, np.zeros_like(w)), axis=-1)
    pose = np.column_stack((c.real, c.imag, u.real, u.imag))
    centers = np.stack((center.real, center.imag, anchor.real, anchor.imag), axis=-1)
    inputs = [np.ascontiguousarray(o, np.int32)]
    inputs.extend(
        np.ascontiguousarray(v, "d")
        for v in (readings, properties, np.stack(H, axis=-1), pose, centers, blend)
    )
    engine().run(out, inputs, (len(o) - 1, len(c), k, n))
    return out[:, :, :2].copy(), out[:, :, 2].copy()


def project_cpu(o, x, local, distance, angle, w, H, c, u, center, anchor, blend):
    screen, intrinsic, bias, reverse = blend
    counts = np.diff(o)
    group = np.repeat(np.arange(len(counts)), counts)
    on_screen = H[0] @ x.real + 1j * (H[1] @ x.imag) + c[:, None]
    body = center[:, group] + (H[2] @ local) * u[:, None]
    d = (H[3] @ distance) * np.exp(1j * (H[4] @ angle))
    rel = d.cumsum(axis=1)
    rel -= rel[:, o[:-1]][:, group]
    centroid = np.add.reduceat(rel, o[:-1], axis=1) / counts
    moving = center - centroid
    fixed = anchor - rel[:, o[1:] - 1] if reverse else anchor
    swung = rel + ((1 - bias) * moving + bias * fixed)[:, group]
    y = (1 - intrinsic) * ((1 - screen) * body + screen * on_screen) + intrinsic * swung
    return np.stack((y.real, y.imag), axis=2), H[5] @ w
