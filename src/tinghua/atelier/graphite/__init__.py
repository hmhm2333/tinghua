"""Ordered graphite replay. Optional rotation preserves earlier landscape inputs."""
from __future__ import annotations

import hashlib
import math
import re
from typing import NamedTuple

from ...platform_backend import use_metal

WIDTH, HEIGHT = 960, 720
_REQUIRED = {"id", "owner", "xy", "w", "p", "pen"}
_PENS = frozenset(("hb", "side", "ink", "lift", "coal", "nib", "dry"))


class Mark(NamedTuple):
    seed: str
    xy: tuple
    w: tuple
    p: tuple
    pen: str
    until: float | None = None


def _values(values, minimum, maximum, lo, hi, field):
    if type(values) not in (tuple, list) or not minimum <= len(values) <= maximum:
        raise ValueError(f"{field} requires {minimum} to {maximum} values")
    if any(type(x) not in (float, int) or not lo <= x <= hi for x in values):
        raise ValueError(f"{field} must contain numbers in [{lo}, {hi}]")
    return tuple(map(float, values))


def _curve(values, lo, hi, field):
    if type(values) in (int, float):
        values = (values,)
    return _values(values, 1, 32, lo, hi, field)


def _prepare(rows, width, height):
    if type(rows) is not list:
        raise ValueError("expected an ordered list of graphite rows")
    from ..base import cutoff
    seen = set()
    marks = []
    for i, row in enumerate(rows):
        if type(row) is not dict or row.keys() - {"seed", "params"} != _REQUIRED:
            raise ValueError(f"row {i} requires id, owner, xy, w, p, pen and optional seed")
        for key in ("id", "owner"):
            v = row[key]
            if type(v) is not str or not re.fullmatch(r"[\w.-]{1,64}", v) or v in (".", ".."):
                raise ValueError(f"invalid {key} in row {i}")
        if row["id"] in seen:
            raise ValueError(f"duplicate graphite id in row {i}")
        seen.add(row["id"])
        seed = row.get("seed", row["id"])
        if type(seed) is not str or not seed:
            raise ValueError(f"expected a nonempty seed string in row {i}")
        seed.encode("utf8")
        pen = row["pen"]
        if type(pen) is not str or pen not in _PENS:
            raise ValueError(f"unknown graphite pen in row {i}")
        xy = _values(row["xy"], 4, 64, 0, max(width, height), "xy")
        if len(xy) % 2 or max(xy[::2]) > width or max(xy[1::2]) > height:
            raise ValueError(f"expected complete {width} × {height} coordinate pairs")
        if any(math.hypot(xy[j]-xy[j-2], xy[j+1]-xy[j-1]) < .5 for j in range(2, len(xy), 2)):
            raise ValueError("successive points must be at least .5 apart")
        params = row.get("params", {})
        if type(params) is not dict or params.keys() - {"until"}:
            raise ValueError("invalid graphite parameters")
        until = cutoff(params.copy())
        marks.append(Mark(seed, xy, _curve(row["w"], .1, 14, "w"),
                          _curve(row["p"], .015, 1, "p"), pen, until))
    return marks


def render(rows, *, width=WIDTH, height=HEIGHT, rotate=True):
    """Replay from bare paper. No persistent state or input image is used."""
    marks = _prepare(rows, width, height)
    import numpy as np
    from .sheet import Graphite, _PALETTE

    sheet = Graphite(width, height)
    try:
        q = sheet.blank()
        for mark in marks:
            sheet.apply(q, mark)
        image = _PALETTE[sheet.photo(q)]
        if rotate:
            image = np.rot90(image)
        rgb = image.tobytes()
        digest = hashlib.sha256(q).hexdigest()
        return rgb, {"backend": "gpu", "api": "Metal" if use_metal() else "OpenCL", "device": sheet.device,
                     "pixels": [image.shape[1], image.shape[0]], "count": len(marks),
                     "material": digest, "state_sha256": digest,
                     "rgb_sha256": hashlib.sha256(rgb).hexdigest()}
    finally:
        sheet.close()
