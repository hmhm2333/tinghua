"""把选中一笔的偏移和宽窄带到新形上。所有距离均用设计单位。"""
from random import Random

from tinghua.curves import Curve
from tinghua.handling import variation
from tinghua.model import name
from tinghua.painting import Painting


def carry(key, xy, *, offset=(-1.5, 1.5), half_width=(.7, 2.4), n=17):
    """按新轴线的相对弧长取样，返回可传给 Painting.stroke 的 xy、w、seed。

    key 给局部笔段命名，与画号、落笔次序和动作 id 无关。offset 是沿法线
    的偏移范围，half_width 是半宽范围。n 只调整路径取样密度。
    """
    key = name(key)
    if type(n) is not int or not 2 <= n <= 32:
        raise ValueError("expected 2..32 samples")
    low, high = offset
    thin, thick = half_width
    lean = variation(Random("lean." + key), 6, low, high)
    width = variation(Random("width." + key), 4, thin, thick)
    shifts = [lean(i / (n - 1)) for i in range(n)]
    # 半宽曲线单独交给笔刷，路径加密时不必改动它。
    return dict(xy=Curve(xy).track(shifts, n=n),
                w=[width(i / 16) for i in range(17)], seed=key)


def build() -> Painting:
    """把相邻两张里形状不同的同一笔并排放在一张试纸上。"""
    paper = Painting("graphite", 160, 96)
    for axis in ([12, 73, 30, 48, 44, 26, 68, 18],
                 [92, 73, 104, 38, 126, 24, 148, 29]):
        paper.stroke("hb", None, p=(.24, .78, .62, .12), **carry("弧", axis))
    return paper
