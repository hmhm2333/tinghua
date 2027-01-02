"""Optional bounded displacement along a direction supplied by the artist."""
import numpy as np

from tinghua.topology import NeedsDrawing

from .passage import _points, paper_distance


def bypass(points, faces, window, direction, *, budget, clearance, bridge=None,
           bridge_frames=0, bridge_clearance=0., ramp=9, device="cpu"):
    """Find four clear exposures around a switch, with an optional visible joint.

    Returns the local switch time and translation per exposure. Apply to the
    selected patch, then re-evaluate its support, attachment and passage tests.
    """
    p = _points(points, 3)
    v = np.asarray(direction, float)
    lo, hi = window
    if (len(faces) != len(p) or not p.shape[1] or not 2 <= lo <= hi < len(p)-1
            or v.shape != (2,) or not np.isfinite(v).all() or not np.linalg.norm(v)
            or not np.isfinite([budget, clearance, bridge_clearance, ramp]).all()
            or min(budget, clearance, bridge_clearance) < 0 or ramp <= 0):
        raise ValueError("invalid support, switch window or translation limits")
    if (bridge is None) != (bridge_frames == 0) or bridge_frames < 0:
        raise ValueError("declare the visible joint and its duration together")
    if bridge is not None:
        bridge = _points(bridge, 2)
        if bridge.shape != (len(p), 2) or hi+bridge_frames > len(p):
            raise ValueError("joint must cover the requested exposures")
    v = v/np.linalg.norm(v)
    steps = np.unique(np.r_[np.arange(0., budget), float(budget)])
    times = np.arange(lo-2, hi+2)
    samples = p[times, None] + steps[None, :, None, None]*v
    d = np.array(paper_distance(samples.reshape(len(times), -1, 2),
                                [faces[i] for i in times], device=device))
    d = d.reshape(samples.shape[:-1]).max(-1)
    if bridge is not None:
        joints = bridge[lo:hi+bridge_frames, None]+steps[None, :, None]*v
        e = np.array(paper_distance(joints, faces[lo:hi+bridge_frames], device=device))
    choices = []
    for i in range(hi-lo+1):
        ok = np.max(d[i:i+4], axis=0) <= -clearance
        if ok.any():
            push = steps[ok.argmax()]
            choices.append((push+.18*abs(lo+i-(lo+hi)*.5), i, push))
    for _, i, push in sorted(choices):
        t = lo+i
        guide = np.zeros(len(p))
        guide[t-2:t+2] = push
        if bridge is not None:
            ok = e[i:i+bridge_frames] <= -bridge_clearance
            if not ok.any(1).all():
                continue
            part = guide[t:t+bridge_frames]
            np.maximum(part, steps[ok.argmax(1)], out=part)
        base = guide.copy()
        for j in np.flatnonzero(base):
            u = np.clip(abs(np.arange(len(p))-j)/ramp, 0, 1)
            guide = np.maximum(guide, base[j]*(1-3*u**2+2*u**3))
        # Smoothing may move a sample into a second ring. Check the actual result.
        offset = guide[:, None]*v
        a = slice(t-2, t+2)
        if np.max(paper_distance(p[a]+offset[a, None], faces[a], device=device)) > -clearance:
            continue
        if bridge is not None:
            b = slice(t, t+bridge_frames)
            if np.max(paper_distance((bridge[b]+offset[b])[:, None], faces[b],
                                     device=device)) > -bridge_clearance:
                continue
        return t, offset
    raise NeedsDrawing(f"no clear passage within budget at {lo}..{hi}")
