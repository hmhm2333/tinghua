"""石墨。排线从暗处渐收，提灰只取走已有的粉。下方同一条弧只向下送灰。
坐标和半宽 w 用设计单位，pressure 为相对压力。向下为 y 正向。
"""
from tinghua.painting import Painting
from tinghua.studies.palettes import graphite as g


def build() -> Painting:
    p = Painting("graphite", 144, 128)
    # 只取折脊附近的灰和排线，末端各自换向、收短。
    ridge = [64, 13, 59, 29, 53, 48]
    g.tone(p, ridge, w=8, pressure=(.62, .84, .67))
    for i in range(9):
        g.tone(p, [64-i*1.3, 16+3.8*i, 129-4*i, 65+3.6*i],
               w=4.4, pressure=(.48, .58, .24))
    for i, cut in enumerate([0, 3, 8, 2, 5, 13, 10, 6, 4, 9, 12, 15]):
        g.hatch(p, [64-i, 13+3*i, 132-3*i-cut, 64+2.9*i-.8*cut])
    g.lift(p, ridge, w=6, pressure=(.82, 1, .72))

    # 承影沿同一条边偏移。贴边处紧，往下松开，两端收掉。
    arc = [(12, 78), (30, 83), (48, 94), (72, 101), (99, 102)]
    g.edge(p, [v for point in arc for v in point])
    for dy, w, peak in [(8, 4.6, .41), (4.5, 2.6, .66), (2.25, 1, .85)]:
        xy = [v for x, y in arc for v in (x, y + dy)]
        g.tone(p, xy, w=w, pressure=(.06, peak, peak * .65, .05))
    return p
