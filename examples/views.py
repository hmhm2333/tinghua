"""Two views of the same crossing, as editable strokes on ordinary paper.

Run in an empty directory. Change an angle or a path, then draw again under
a different name. Only the 2D result is needed to reopen a saved sheet.
"""
from tinghua.model import Canvas
from tinghua.review import review
from tinghua.sheet import Sheet
from tinghua.studies.techniques.projection import project


def crossing():
    pen = dict(yaw=[0], tilt=[0], w=[.5, 2, .8], p=[.3, .8, .35],
               pen="hb", face=False, edge=False)
    return [
        dict(pen, id=1, group="rear", radius=0,
             xyz=[[-84, 14, -28], [0, -5, -14], [76, -18, -10]]),
        dict(pen, id=2, group="front", radius=6,
             xyz=[[-24, -54, 10], [7, 0, 12], [30, 47, 20]]),
    ]


if __name__ == "__main__":
    canvas = Canvas(200, 136)
    rows = crossing()
    for stem, angle in [("front", 0), ("side", 34)]:
        strokes = list(project(canvas, rows, angle, pitch=-8))
        Sheet.create(stem + ".th", strokes, canvas=canvas)
    review("front.th", "views.png", compare="side.th")
