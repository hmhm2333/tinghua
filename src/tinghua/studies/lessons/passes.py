"""宣纸同路分笔。骨架只供取路，扫与擦各自落纸。"""
from tinghua.curves import Curve
from tinghua.motif import Motifs
from tinghua.painting import Painting
from tinghua.studies.palettes.ink import scuff, sweep


def along(p, curve, brush, color, *, offset=0., start=0., end=1., n=12, **ink):
    """从 Curve 取一段给 sweep 或 scuff，返回笔号。w、pressure、depth 交给这支笔。"""
    xy = curve.track(offset=offset, start=start, end=end, n=n)
    return brush(p, color, xy, **ink)


def paired(p, spine, *, broad, dry):
    """一组可随骨架重算的扫、擦。想换顺序或增减笔数，可自行组合 along。"""
    curve = Curve(spine)
    along(p, curve, sweep, **broad)
    along(p, curve, scuff, **dry)


def build() -> Painting:
    p = Painting("ink", 180, 108)
    book = Motifs(p, seed=11)
    book.define("paired", paired)
    book.call("arc", "paired", spine=[18, 76, 61, 40, 110, 34, 162, 51],
              broad=dict(color="#375b62", depth=.48),
              dry=dict(color="#212631", start=.12, end=.68, offset=[2, 12, 7]))
    return p
