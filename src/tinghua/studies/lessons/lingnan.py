"""细绢。沉色偏在下沿，另一笔过来时中间留一线绢。浅色分笔叠出浮粉感。
这里只作视觉近似，未模拟撞粉或湿色推移。坐标与倍率前半宽 w 用设计单位，depth 为相对载量。
"""
from tinghua.painting import Painting
from tinghua.studies.palettes.lingnan import bloom, pool, powder, thread


def build() -> Painting:
    p = Painting("fine-silk", 180, 108)
    bloom(p, "#bf4754", [13, 54, 53, 35, 104, 29, 155, 41], 13)
    pool(p, "#73264b", [35, 49, 71, 41, 108, 37], 5.5)
    powder(p, "#fff0d7", [50, 30, 68, 26, 93, 25], 6)
    bloom(p, "#b36955", [161, 52, 120, 61, 73, 69, 46, 89], 10)
    thread(p, "#783446", [143, 59, 118, 66, 104, 67], 1.38)
    return p
