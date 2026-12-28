"""宣纸试笔。让扫笔的宽窄与载色分开，再试一段偏锋干痕。"""
from tinghua.painting import Painting


def sweep(p, c, xy, w=(.28, 2.45, 3.1, 1.85, .12), *,
          pressure=(.23, .82, .93, .56, .08), depth=.48):
    """按开笔腹再提锋。减 depth 可以保留原来的宽度和提按曲线。"""
    return p.stroke("扫", c, xy, w, pressure, depth=depth, owner="kit.sweep")


def scuff(p, c, xy, w=(.42, .74, .32, .1), *,
          pressure=(.35, .67, .42, .12), depth=1.4):
    """用渴笔在自选的一侧擦出断续的深痕。"""
    return p.stroke("渴", c, xy, w, pressure, depth=depth, owner="kit.scuff")


def swatch() -> Painting:
    """宽叶。先减载色，再让一处干痕托住叶根。"""
    p = Painting("ink", 336, 128)
    for x, depth in ((0, 1.6), (112, .48), (224, .48)):
        sweep(p, "#183533", [x+21, 104, x+38, 65, x+60, 40, x+97, 17], depth=depth)
    scuff(p, "#162724", [240, 115, 256, 81, 278, 53, 299, 34])
    return p
