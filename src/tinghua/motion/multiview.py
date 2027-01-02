"""Optional linear view proposals. Coordinates and robust scale use paper units."""
import numpy as np

from .stroke import _kernel


def _factor(camera, observations, scale, smooth):
    n, p, views, _ = observations.shape
    cam = np.zeros((views*2, 4))
    cam[:, :3] = camera.reshape(-1, 3)
    y = np.ascontiguousarray(observations.swapaxes(0, 1))
    x = np.zeros((p, n, 4))
    for i in range(12):
        args = np.array([1/scale**2 if i else 0., smooth if i else 0.])
        temp = np.empty_like(x)
        _kernel("view_fit").run(temp, [cam, y, x, args], (n, p, views, 0))
        x = temp
    return x[..., :3].swapaxes(0, 1)


def _reference(camera, observations, scale, smooth):
    x = np.zeros(observations.shape[:2]+(3,))
    for i in range(12):
        err = (x @ camera.reshape(-1, 3).T).reshape(observations.shape) - observations
        w = (1+(err**2).sum(-1)*(1/scale**2 if i else 0.))**-.5
        matrix = np.einsum("tpv,vri,vrk->tpik", w, camera, camera)+np.eye(3)*1e-7
        rhs = np.einsum("tpv,vri,tpvr->tpi", w, camera, observations)
        if i:
            for s, r in [(slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))]:
                rhs[s] += smooth*x[r]
                matrix[s] += np.eye(3)*smooth
        x = np.linalg.solve(matrix, rhs[..., None])[..., 0]
    return x


def projections(target, paired, other, *, device, scale=10., smooth=.045):
    """Propose single, joint affine and robust rank-three tracks, in cost order.

    Skip underdetermined fits. The shared affine chart does not recover metric
    depth. A rank-three fit requires independent support in the remaining views.
    """
    if device not in ("cpu", "gpu") or not np.isfinite([scale, smooth]).all() or scale <= 0 or smooth < 0:
        raise ValueError("invalid projection options")
    n, p, views, _ = other.shape
    y = target.reshape(-1, 2)
    x = paired.reshape(len(y), -1)
    out = {}

    def affine(label, columns):
        a = np.column_stack((x[:, columns], np.ones(len(y))))
        if len(a) <= a.shape[1]:
            return
        coef, _, rank, _ = np.linalg.lstsq(a, y, rcond=1e-7)
        if rank == a.shape[1]:
            out[label] = other.reshape(n, p, -1)[..., columns] @ coef[:-1]+coef[-1]

    for i in range(views):
        affine(f"single.{i}", slice(2*i, 2*i+2))
    if views < 2:
        return out
    affine("affine", slice(None))
    data = np.column_stack((x, y))
    bias = data.mean(0)
    _, s, v = np.linalg.svd(data-bias, full_matrices=False)
    if len(s) < 4 or s[2] <= 1e-7*s[0]:
        return out
    camera = v[:3].T.reshape(-1, 2, 3)
    if np.linalg.matrix_rank(camera[:-1].reshape(-1, 3), tol=1e-6) == 3:
        solve = _factor if device == "gpu" else _reference
        space = solve(camera[:-1], other-bias[:-2].reshape(-1, 2), scale, smooth)
        out["rank3"] = space @ camera[-1].T + bias[-2:]
    return out
