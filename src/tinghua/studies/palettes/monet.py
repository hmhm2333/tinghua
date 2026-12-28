"""两片色在同一束光下各自变色。"""
from tinghua.painting import Painting
from .oil import ridge, sweep, turn


def swatch() -> Painting:
    p = Painting("wet-oil", 240, 128)
    sweep(p, "#747ea8", [5, 44, 75, 40, 151, 42, 234, 32], 42)
    sweep(p, "#4a8589", [233, 83, 180, 92, 106, 89, 14, 93], 40)
    sweep(p, "#9ca8c6", [15, 48, 67, 42, 145, 39, 224, 36], 32)
    sweep(p, "#7eafa2", [218, 77, 163, 78, 85, 93, 6, 103], 25)
    sweep(p, "#e5beb2", [158, 9, 130, 30, 116, 56, 92, 62], 38, depth=.85)
    sweep(p, "#c1c39c", [136, 55, 126, 70, 82, 93, 57, 102], 26, depth=.88)
    turn(p, "#697599", [23, 72, 56, 70, 81, 64, 96, 65], 6, thickness=.65)
    turn(p, "#94b7c3", [212, 57, 166, 63, 143, 62, 117, 70], 10, depth=1.15, thickness=.5)
    turn(p, "#eec7ac", [106, 81, 127, 76, 157, 78], 5, thickness=.65)
    turn(p, "#f6dbb5", [98, 44, 134, 42, 165, 31], 11, thickness=.4, depth=.84)
    turn(p, "#acadc8", [33, 96, 68, 99, 106, 95], 5, thickness=.52)
    ridge(p, "#ffedc8", [101, 59, 114, 55, 134, 56], 3.4, thickness=1.5)
    ridge(p, "#ffdfaf", [93, 67, 101, 65, 107, 65], 2.1, thickness=1.2)
    ridge(p, "#f5cfad", [133, 74, 148, 72], 1.7, thickness=1.2)
    return p
