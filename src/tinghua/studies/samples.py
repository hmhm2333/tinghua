"""Editable contact samples. Composing a sheet never invokes a renderer."""
from ..painting import Painting


def sample(material):
    """Return a new Painting with a few overlapping marks on bare stock."""
    if material == "transfer":
        p = Painting(material)
        a = p.stroke("ink", "#155267", [57, 215, 180, 135, 302, 143, 415, 184],
                     [5, 14, 9], [.35, .94, .65], face="left", depth=2)
        b = p.stroke("ink", "#be5225", [203, 69, 233, 172, 318, 286],
                     [10, 14, 2], [.8, .95, .18], face="left", depth=2)
        p.press("left", [a, b], .35)
        return p

    p = Painting(material, 180, 108)
    if material == "ink":
        p.stroke("破", "#476266", [21, 61, 88, 45, 155, 64],
                 [.55, 1.85, .3], [.24, .8, .13], depth=.74)
        p.stroke("写", "#552218", [103, 12, 85, 56, 108, 95],
                 [1, 4, .4], [.32, .95, .12])
    elif material == "wash-ink":
        p.stroke("破", "#305456", [21, 70, 86, 40, 155, 57],
                 [.45, 2.4, .3], [.3, .87, .16], depth=1.7, water=.9)
        p.stroke("写", "#ae321d", [110, 15, 87, 55, 112, 91],
                 [1, 5, .3], [.26, .98, .16], depth=3, water=.4)
    elif material == "graphite":
        p.stroke("side", None, [19, 70, 88, 55, 155, 33], [7, 14, 8], [.28, .93, .55])
        p.stroke("coal", None, [28, 46, 89, 51, 144, 71], [3, 9, 4], .73)
        p.stroke("lift", None, [76, 23, 89, 56, 113, 86], [2, 5, 1], .93)
    elif material == "wax":
        p.stroke("大", "#e49a2a", [24, 69, 81, 42, 148, 34],
                 [1, 4, 2], [.2, .76, .38])
        p.stroke("沿", "#195871", [152, 80, 93, 51, 43, 24], [2, 7, 1], .75)
    elif material == "pastel":
        p.stroke("蹭", "#dc776c", [24, 64, 87, 48, 153, 53], [1, 2.5, 1], .57)
        p.stroke("粉角", "#ffe193", [45, 25, 84, 54, 135, 83],
                 [1, 4, 2], [.35, .97, .3])
    elif material == "ornament":
        p.stroke("矾", "#ffffff", [26, 63, 54, 29, 132, 25, 152, 49,
                                 122, 79, 52, 83, 26, 63], 1.6, 1)
        p.stroke("拓", "#26888a", [12, 60, 169, 44], 8, .9)
        p.stroke("拓", "#ffba53", [56, 9, 92, 59, 137, 98], [1, 3, 2], .87)
    elif material == "plane":
        p.stroke("排", "#165562", [25, 63, 150, 42], [.35, .55],
                 [.95, .22, .32, .9], angle=[1.2, 1.95])
        p.stroke("排", "#cb5827", [63, 15, 115, 91], [.3, .19],
                 [.25, .92, .84, .3], angle=[-.23, -.74])
    elif material == "dots":
        p.stroke("厚", "#55c1b6", [36, 65, 79, 46], [4, 8], .76)
        p.stroke("苔", "#ffc749", [75, 36, 86, 61], 10, .92)
        p.stroke("折", "#f28559", [109, 60, 144, 47], [8, 4], .88)
    elif material == "script":
        p.stroke("枯", "#ffce79", [20, 72, 75, 44, 114, 43, 160, 54],
                 [1, 3, 1.5, .4], [.25, .74, .46, .14])
        p.stroke("勾", "#f6eee0", [79, 14, 99, 50, 92, 84, 68, 92],
                 [.4, 3, 1.5, .2], [.23, .85, .73, .12])
    elif material == "fine-silk":
        p.stroke("晕", "#ac4633", [27, 69, 85, 51, 154, 45],
                 [4, 14, 5], .79, spread=.85)
        p.stroke("勾", "#473331", [50, 28, 89, 53, 140, 79],
                 [.4, 2, .2], [.32, .84, .2])
    elif material == "silk":
        p.stroke("劈", "#22726c", [27, 76, 92, 39, 150, 32],
                 [1, 3, .6], [.3, .8, .28])
        p.stroke("背劈", "#ab5325", [41, 24, 85, 48, 146, 82],
                 [.6, 2, 1], [.28, .78, .2])
    elif material == "impasto":
        p.stroke("横", "#6eb4ad", [26, 67, 86, 49, 154, 40], [1, 3, 2], .83)
        p.stroke("厚", "#ffd07b", [58, 22, 85, 52, 133, 81], [3, 7, 2], .88)
    elif material == "wet-oil":
        p.stroke("铺", "#32a5a0", [26, 65, 89, 54, 155, 40],
                 [1.3, 2.6, 1.5], .87, thickness=4)
        p.stroke("铲", "#f4ad53", [57, 20, 90, 56, 132, 84],
                 [4, 7, 2], .84, smooth=True, wipe=.75, thickness=2)
    elif material == "relief-oil":
        p.stroke("膏", "#ec934b", [27, 69, 90, 52, 153, 38], [2, 4, 1], .92)
        p.stroke("挑", "#ffe199", [59, 18, 93, 56, 130, 86],
                 [3, 9, 1], [.32, .94, .17], wipe=.65)
    else:
        raise ValueError("no contact sample for this material")
    return p
