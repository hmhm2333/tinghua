"""Ink contact bounds in output pixels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..opencl import OpenCL


class Xuan(OpenCL):
    """Only xuan receives the moving brush program."""
    insert = Path(__file__).with_name('xieyi.cl')


_TOOLS = frozenset(("hb", "side", "ink", "coal", "nib", "dry"))


def _bounds(xy, sides, pixels):
    # Conservative rectangle for the old kernel's longitudinal and lateral falloff.
    span = np.hypot(xy[:, 0] - xy[:, 2], xy[:, 1] - xy[:, 3])
    pad = (3.36 * np.maximum(sides.max(axis=1), span) + 6.)[:, None]
    low = np.minimum(xy[:, :2], xy[:, 2:]) - pad
    high = np.maximum(xy[:, :2], xy[:, 2:]) + pad
    x, y = np.maximum(np.floor(low.min(axis=0)), 0).astype(int)
    u, v = np.minimum(np.ceil(high.max(axis=0)), pixels).astype(int)
    return np.s_[y:v, x:u]
