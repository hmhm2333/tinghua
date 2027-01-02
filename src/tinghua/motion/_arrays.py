import numpy as np


def validate(keys, xy, width, offsets, query):
    k = np.asarray(keys, dtype="d")
    p = np.asarray(xy, dtype="d")
    w = np.asarray(width, dtype="d")
    o = np.asarray(offsets)
    q = np.asarray(query, dtype="d")
    if (
        k.ndim != 1
        or len(k) < 2
        or (np.diff(k) <= 0).any()
        or q.ndim != 1
        or not len(q)
        or (q < k[0]).any()
        or (q > k[-1]).any()
    ):
        raise ValueError("ordered keys and query times inside the take required")
    if (
        p.ndim != 3
        or p.shape[-1] != 2
        or p.shape[0] != len(k)
        or w.shape != p.shape[:2]
        or (w <= 0).any()
        or not all(np.isfinite(b).all() for b in (k, p, q, w))
    ):
        raise ValueError("finite key drawings with positive half widths required")
    if (
        o.ndim != 1
        or not np.issubdtype(o.dtype, np.integer)
        or len(o) < 2
        or o[0] != 0
        or o[-1] != p.shape[1]
        or (np.diff(o.astype("int64")) < 2).any()
    ):
        raise ValueError("invalid stroke boundaries")
    return k, p, w, o.astype("int64"), q
