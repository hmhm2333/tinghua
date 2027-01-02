"""A paper window moving over two ribbons. Run each command from a new work folder.

    python paper_window.py keys
    tinghua between keys.json --output pages.json
    python paper_window.py proof
    # Inspect proof/full.png and proof/detail.png before choosing a version.
    python paper_window.py choose <printed-token> "what I checked"
    python paper_window.py verify

No matching extension or external reference is required for drawing or review.
"""

import json
import sys
from pathlib import Path

import numpy as np

from tinghua import sequence
from tinghua.brush import Stroke
from tinghua.frames import redraw
from tinghua.inbetween import freeze, thaw
from tinghua.model import Canvas
from tinghua.topology import Face, Line, visible


def key(x):
    def ribbon(name, y, rise):
        return Face(
            name, [(Line([(9, y), (111, y + rise), (111, y + rise + 9), (9, y + 9), (9, y)]),)]
        )

    def circle(radius):
        a = np.linspace(0, 2 * np.pi, 31)
        return (Line(np.column_stack([x + radius * np.cos(a), 42 + radius * np.sin(a)])),)

    return freeze(
        [ribbon("red", 20, 21), ribbon("blue", 54, -19), Face("window", [circle(30), circle(18)])]
    )


def paint(page):
    paper = Canvas(120, 84, (360, 252))
    colours = {"red": (237, 104, 73), "blue": (32, 133, 153), "window": (247, 197, 80)}
    strokes = []
    faces = thaw(page)

    def pen(name, points, width, colour):
        mark = paper.mark("p" + str(len(strokes)), name, points, width, 1, "ink")
        strokes.append(Stroke(mark, colour))

    for face in faces:
        for left, right, y, dy in face.spans(0.46):
            if right - left >= 0.5:
                pen(face.name, [left, y, right, y], dy, colours[face.name])
    for name, run in visible(faces):
        for xy in run.pen_paths():
            pen(name, xy, 0.66, (42, 52, 70))
    return paper, strokes


def focus(page):
    ring = thaw(page)[-1].rings[0]
    return ring[:, 0].min() + 9, 21, 42, 42


def main(command, *args):
    if command == "keys":
        data = {
            "count": 5,
            "keys": [{"frame": 0, "faces": key(36)}, {"frame": 4, "faces": key(84)}],
        }
        with Path("keys.json").open("x", encoding="utf8") as stream:
            json.dump(data, stream)
    elif command == "proof":
        pages = json.loads(Path("pages.json").read_text("utf8"))
        print(sequence.propose("proof", paint, pages, focus=focus, reduce=2))
    elif command in ("choose", "verify"):
        if command == "choose":
            token, note = args
            sequence.accept("proof", token, note)
        pages = sequence.read("proof")
        redraw("frames", len(pages), lambda i: paint(pages[i]), verify=command == "verify")
        print(sequence.verify_history(["proof"], "frames/frames.tsv"))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
