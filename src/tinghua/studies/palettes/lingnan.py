"""岭南二居没骨研究。fine-silk 上分笔近似积色与浮粉，不模拟颜料搬运。"""
from tinghua.painting import Painting


def bloom(p, c, xy, w, *, depth=1.25, spread=.29, pressure=(.21, .86, .92, .66, .16)):
    """用柔色直接写形。"""
    return p.stroke("晕", c, list(xy), [w * .18, w * .85, w, w * .62, w * .11],
                    list(pressure), depth=depth, spread=spread, owner="kit.bloom")


def pool(p, c, xy, w, *, depth=.26, spread=.73, pressure=(.18, .7, .85, .24)):
    """在另选的偏侧路径上积一段沉色。"""
    return p.stroke("晕", c, list(xy), [w * .17, w, w * .74, w * .12],
                    list(pressure), mode="opaque", depth=depth, spread=spread, owner="kit.pool")


def powder(p, c, xy, w, *, depth=.50, spread=.71, pressure=(.18, .57, .33, .1)):
    """以轻压浅色近似一处浮粉。"""
    return p.stroke("晕", c, list(xy), [w * .3, w, w * .69, w * .16],
                    list(pressure), depth=depth, spread=spread, owner="kit.powder")


def thread(p, c, xy, w, *, depth=1.55, pressure=(.42, .91, .48, .15)):
    """游笔由实转轻，收出细线。"""
    return p.stroke("游", c, list(xy), [w * .44, w, w * .63, w * .14],
                    list(pressure), depth=depth, owner="kit.thread")


def swatch() -> Painting:
    p = Painting("fine-silk", 224, 112)
    for x in (0, 74, 148):
        bloom(p, "#bf4754", [11 + x, 77, 30 + x, 53, 53 + x, 38, 63 + x, 19], 13)
        if x:
            pool(p, "#73264b", [19 + x, 74, 38 + x, 56, 58 + x, 36], 5.5)
        if x == 148:
            powder(p, "#fff0d7", [27 + x, 47, 35 + x, 42, 49 + x, 35], 6)
            thread(p, "#783446", [15 + x, 80, 27 + x, 65, 39 + x, 55], 1.38)
    return p
