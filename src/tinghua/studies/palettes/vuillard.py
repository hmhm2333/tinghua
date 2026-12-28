"""维亚尔室内研究。plane 上的铺面、侧抹和碎色，w 是近似半宽。"""
from math import atan2, pi

from tinghua.painting import Painting


def field(p, c, xy, w, *, tilt=.04, pressure=(.82, .64, .69, .86), depth=1.35, taper=.94):
    """两点间走排笔，横锋在起收两端各偏转相反的角度。"""
    x, y, u, v = xy
    theta = atan2(v - y, u - x) + pi / 2
    return p.stroke("排", c, list(xy), [w / 48, w * taper / 48], list(pressure),
                    angle=[theta - tilt, theta + tilt], depth=depth, owner="kit.field")


def drag(p, c, xy, w, *, pressure=(.26, .62, .61, .25), depth=.94):
    """沿可转折的路径侧抹。"""
    return p.stroke("抹", c, list(xy), [w * .65 / 6, w / 6, w * .74 / 6],
                    list(pressure), depth=depth, owner="kit.drag")


def fragment(p, c, xy, w, *, pressure=(.56, .91, .69), depth=1.22):
    """圆笔短搭一块碎色。"""
    return p.stroke("圆", c, list(xy), [w * .43, w * .66, w * .31],
                    list(pressure), depth=depth, owner="kit.fragment")


def swatch() -> Painting:
    p = Painting("plane", 224, 112)
    field(p, "#6a4942", [15, 49, 133, 56], 35)
    field(p, "#85774b", [113, 47, 210, 35], 31, tilt=-.15)
    field(p, "#795644", [14, 48, 127, 48], 30, tilt=-.05, depth=1.05)
    drag(p, "#403943", [36, 23, 74, 58, 97, 89], 9)
    drag(p, "#8a7951", [118, 31, 101, 50, 103, 76], 7)
    for x, y in [(88, 29), (105, 42), (121, 49), (135, 66), (143, 73)]:
        fragment(p, "#d29c66", [x, y, x + 4, y + 1, x + 6, y + 5], 2.65)
    return p
