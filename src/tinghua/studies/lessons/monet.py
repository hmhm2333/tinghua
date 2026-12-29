"""湿油彩。先看同一束暖光落在两种底色上，柔擦可省，留意它是否抹平了交界。
坐标和施压前近似半宽 w 用设计单位，depth 为相对载量，thickness 为相对膏层高度。
"""
from tinghua.painting import Painting
from tinghua.studies.palettes.oil import sweep, turn


def veil(p, depth=.71):
    # 厚刷减膏、轻按，从一块底色擦到另一块。可只改载量。
    return turn(p, "#f6dbb5", [158, 22, 130, 37, 116, 56, 92, 77], 16,
                pressure=(.27, .57, .44, .16), depth=depth, thickness=.28, wipe=.24)


def build() -> Painting:
    p = Painting("wet-oil", 240, 128)
    sweep(p, "#747ea8", [5, 44, 75, 40, 151, 42, 234, 32], 42)
    sweep(p, "#4a8589", [233, 83, 180, 92, 106, 89, 14, 93], 40)
    turn(p, "#eec7ac", [106, 81, 127, 76, 157, 78], 5, thickness=.65)
    turn(p, "#f6dbb5", [98, 44, 134, 42, 165, 31], 11, thickness=.4, depth=.84)
    veil(p)  # 可删去这一笔，前面几笔仍可独立成立。
    return p
