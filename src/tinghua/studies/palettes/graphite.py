"""石墨人物研究。graphite 上的轻边、灰面和重音。"""
from tinghua.painting import Painting


def edge(p, xy, w=.62, pressure=(.14, .54, .32, .07)):
    """用 HB 随提按收放边缘。"""
    return p.stroke("hb", None, xy, w, list(pressure), owner="kit.edge")


def tone(p, xy, w=4, pressure=(.07, .24, .14, .05)):
    """侧锋铺一笔灰。"""
    return p.stroke("side", None, xy, w, list(pressure), owner="kit.tone")


def accent(p, xy, w=.65, pressure=(.22, .76, .34)):
    """炭笔压深一小段。"""
    return p.stroke("coal", None, xy, w, list(pressure), owner="kit.accent")


def swatch() -> Painting:
    p = Painting("graphite", 224, 112)
    pressure = (.18, .64, .39, .1)
    for x in (0, 74, 148):
        tone(p, [x + 11, 79, x + 19, 52, x + 37, 32, x + 58, 24], pressure=pressure)
        tone(p, [x + 15, 86, x + 25, 54, x + 39, 37, x + 64, 27], pressure=pressure)
        tone(p, [x + 22, 88, x + 30, 58, x + 43, 42, x + 61, 32], pressure=pressure)
        if x:
            edge(p, [x + 10, 79, x + 17, 51, x + 36, 30, x + 59, 22])
        if x == 148:
            accent(p, [x + 16, 54, x + 24, 41, x + 36, 30])
    return p


def hatch(p, xy, w=(.38, .72, .46, .18), pressure=(.32, .72, .48, .08)):
    """从暗处向亮处排一根渐收的 HB 线。下一根另选方向和终点。"""
    return p.stroke("hb", None, xy, w, pressure, owner="kit.hatch")


def lift(p, xy, w=(.8, 2.4, 1.2), pressure=(.12, .62, .18)):
    """沿一段亮脊提走已有的灰，保留纸底。"""
    return p.stroke("lift", None, xy, w, pressure, owner="kit.lift")
