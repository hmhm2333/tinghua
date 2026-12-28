"""绢上试笔。勾线、偏侧晕色和复勾可以各自取舍。"""
from tinghua.painting import Painting


def outline(p, c, xy, w=(.23, .46, .34, .12), *,
            pressure=(.52, .86, .66, .21), depth=1.65):
    """一段由实收虚的勾线。停在哪里由路径末点决定。"""
    return p.stroke("勾", c, xy, w, pressure, depth=depth, owner="kit.outline")


def wash(p, c, xy, w=(.42, 2.2, 1.7, .24), *,
         pressure=(.32, .87, .76, .16), depth=1.45, spread=.26):
    """沿自选路径晕染。spread 调整软边，勾线不会封住颜色。"""
    return p.stroke("晕", c, xy, w, pressure, depth=depth, spread=spread,
                    owner="kit.wash")


def swatch() -> Painting:
    """羽片。留出轴旁的绢色，最后只在近根几处分丝。"""
    p = Painting("silk", 336, 128)
    for x in (0, 112, 224):
        umber = "#67432c"
        outline(p, "#493928", [x+17, 115, x+39, 77, x+65, 44, x+90, 16],
                w=(.65, .72, .35, .1))
        outline(p, umber, [x+28, 93, x+24, 86, x+25, 73])
        outline(p, umber, [x+30, 83, x+26, 69, x+30, 55])
        outline(p, umber, [x+31, 68, x+35, 46, x+56, 26, x+89, 15])
        outline(p, umber, [x+34, 94, x+47, 93, x+55, 87])
        outline(p, umber, [x+42, 89, x+62, 79, x+69, 68])
        outline(p, umber, [x+55, 76, x+72, 61, x+79, 48])
        outline(p, umber, [x+69, 57, x+81, 43, x+91, 17])
        if x:
            wash(p, "#286261", [x+30, 80, x+40, 55, x+59, 35, x+84, 18])
            wash(p, "#417978", [x+39, 88, x+59, 69, x+76, 45, x+88, 23])
        if x == 224:
            for xy in ([x+32, 90, x+45, 86, x+55, 80],
                       [x+35, 85, x+53, 78, x+65, 65],
                       [x+39, 79, x+50, 75, x+58, 68],
                       [x+42, 75, x+52, 69, x+57, 64],
                       [x+35, 81, x+33, 66, x+37, 55],
                       [x+37, 78, x+38, 61, x+43, 50]):
                outline(p, "#214243", xy, w=(.28, .31, .1), depth=1.1)
    return p
