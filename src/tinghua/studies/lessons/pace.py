"""可选的书写节奏。时间留在作者手中，试笔只画一次接触。

在支持湿油的环境中，可另行试推这一笔。每次得到一块替换区域，
由调用者放到已有底图上。停留时沿用上一幅，走到 1 提交整笔。

    from contextlib import closing
    from tinghua.atelier.oil.player import Player
    from gestures import build, trial_samples, brush_pace, distance_at

    p = build()
    samples = trial_samples()
    phase, weight = brush_pace(samples)
    with closing(Player(p.actions, p.canvas)) as player:
        last = 0.
        for i in range(1, 13):
            q = distance_at(samples, phase, i / 12)
            if q > last:
                x, y, w, h, rgb = player.advance(q)
                last = q
"""
import numpy as np

from tinghua.painting import Painting


def _travel(samples):
    points = np.asarray(samples, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("expected at least two (x, y, radius) samples")
    path, radius = points[:, :2], points[:, 2]
    if not np.isfinite(points).all() or np.any(radius < 0):
        raise ValueError("invalid brush sample")
    travel = np.linalg.norm(np.diff(path, axis=0, prepend=path[:1]), axis=1)
    distance = np.cumsum(travel)
    if distance[-1] == 0:
        raise ValueError("expected a moving brush")
    return path, radius, travel, distance


def brush_pace(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """一段连续接触的累计时间比例和相对用时权重，不含抬离或秒数。

    按行笔先后给近似等距的 (x, y, 接触半径)，均用设计单位。
    原标定约为字高 150、间距 1.34。起笔增压时首点已有用时。
    """
    path, radius, travel, distance = _travel(samples)
    x, y = path.T
    angle = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    bend = np.clip(np.abs(np.gradient(angle)), 0, 1)
    bend = np.convolve(bend, [.42, .79, 1., .79, .42], 'full')[2:2 + len(radius)]
    plant = np.exp(-distance / 7)
    press = np.maximum(0, np.gradient(radius))
    settle = np.exp(-(distance[-1] - distance) / 9) * np.clip((radius - 2) / 6, 0, 1)
    cost = travel * (.67 + .051 * radius + .82 * plant + 1.7 * settle + 1.55 * bend)
    pace = np.cumsum(cost + .93 * press)
    return pace / pace[-1], float(.21 + .0096 * pace[-1])


def distance_at(samples: np.ndarray, phase: np.ndarray, t: float) -> float:
    """按相对时间 t 反查已走路程占比。phase 也可用逐点手排的累计时间比例。"""
    _, _, travel, distance = _travel(samples)
    phase = np.asarray(phase, dtype=float)
    if not 0 <= t <= 1:
        raise ValueError("expected relative time in [0, 1]")
    if (phase.shape != distance.shape or not np.isfinite(phase).all()
            or phase[0] < 0 or phase[-1] != 1 or np.any(np.diff(phase) < 0)):
        raise ValueError("expected cumulative time fractions ending at 1, one per sample")
    # 同时同地的重复点只需一个。原地用去时间则保留两端，折返也照计路程。
    keep = np.r_[True, np.diff(phase) > 0]
    if np.any(travel[~keep] > 0):
        raise ValueError("moving samples need distinct times")
    return float(np.interp(t, phase[keep], distance[keep] / distance[-1], left=0.))


# 同一笔的设计起止点与等距半宽。这里只用设计半宽估计接触半径。
_START = (14, 59)
_END = (146, 36)
_RADII = (.45, 5.6, 4.2, 3.8, 2.1, .2)


def trial_samples() -> np.ndarray:
    """直笔等距取样。改为曲笔时，沿新笔路按弧长重采样，保留折返。"""
    length = np.linalg.norm(np.subtract(_END, _START))
    n = round(length / 1.34) + 1
    xy = np.linspace(_START, _END, n)
    radius = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(_RADII)), _RADII)
    return np.column_stack((xy, radius))


def build() -> Painting:
    """独立试一笔湿油。只返回源笔，另用 brush_pace(trial_samples()) 取节奏。"""
    p = Painting('wet-oil', 160, 96)
    p.stroke('折', '#efbd78', _START + _END, _RADII, (.12, .86, .68, .53, .32, .06),
             smooth=True)
    return p
