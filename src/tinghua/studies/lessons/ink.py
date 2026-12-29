"""宣纸。先看扫笔的腰，再看穿过残湿的细笔和侧面渴痕。
坐标与倍率前半宽 w 用设计单位。pressure 是相对压力，depth 是相对载量。
"""
from tinghua.painting import Painting
from tinghua.studies.palettes.ink import scuff, sweep


def sweep_only(depth=.48, pressure=(.23, .82, .93, .56, .08)) -> Painting:
    # 同路试笔。单改 depth 到 1.6，或只减轻中段压力。
    p = Painting("ink", 180, 108)
    sweep(p, "#183533", [18, 76, 56, 54, 109, 43, 162, 56],
          depth=depth, pressure=pressure)
    return p


def build() -> Painting:
    p = sweep_only()
    # 扫留水，写从干处进入，越过笔腰后离开。
    p.stroke("写", "#552218", [103, 12, 85, 56, 108, 95],
             [1, 4, .4], [.32, .95, .12])
    scuff(p, "#162724", [15, 84, 36, 70, 56, 64, 72, 63])
    return p
