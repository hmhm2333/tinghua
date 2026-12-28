"""湿油彩单笔。w 是计入笔头倍率、尚未施压的近似半宽，按设计单位计。"""


def sweep(p, c, xy, w, *, pressure=(.58, .82, .68), depth=1.6, thickness=.48, wipe=.16):
    """横刷薄铺，保留一段宽笔腹，让底色从刷缝透出。"""
    return p.stroke("横", c, xy, [w / 7, w / 7, .8 * w / 7], pressure,
                    depth=depth, thickness=thickness, wipe=wipe, owner="kit.sweep")


def turn(p, c, xy, w, *, pressure=(.32, .83, .48), depth=1.75, thickness=1.1, wipe=.14):
    """厚刷按入再提，弯处的方向交给路径。"""
    return p.stroke("厚", c, xy, [.32 * w, w / 2, .21 * w], pressure,
                    depth=depth, thickness=thickness, wipe=wipe, owner="kit.turn")


def ridge(p, c, xy, w, *, pressure=(.61, .78, .26), depth=1.6, thickness=2.6, wipe=.3):
    """挑刀从宽到窄，沿色块的一侧留脊。"""
    return p.stroke("挑", c, xy, [w, .87 * w, .26 * w], pressure,
                    depth=depth, thickness=thickness, wipe=wipe, owner="kit.ridge")
