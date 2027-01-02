import unittest

import numpy as np

from tinghua.brush import Stroke
from tinghua.frames import _frame
from tinghua.model import Canvas
from tinghua.motion import SourceTake, transfer
from tinghua.painting import Painting
from tinghua.store import encode
from tinghua.topology import NeedsDrawing


def graphite(x=0):
    sheet = Painting("graphite", 128, 96)
    sheet.stroke("coal", None, [10, 73, 50, 74], 2, 0.68, owner="ground", id="a")
    sheet.stroke(
        "hb",
        None,
        [15 + x, 21, 21 + x, 21, 39 + x, 21],
        [1, 3 + x / 10],
        [0.50, 0.65, 0.27],
        owner="drift",
        id="b",
        seed="ink",
    )
    return sheet


def white(x=0):
    c = Canvas(128, 96)
    strokes = [
        Stroke(
            c.mark(
                "b",
                "drift",
                [15 + x, 21, 21 + x, 21, 39 + x, 21],
                [1, 3 + x / 10],
                [0.50, 0.65, 0.27],
                "dry",
            ),
            (116, 52, 25),
            0.88,
        )
    ]
    return c, tuple(strokes)


class DrawingTests(unittest.TestCase):
    def test_translation_and_brush(self):
        a, b = graphite(), graphite(10)
        before = encode(a.actions), encode(b.actions)
        take = SourceTake({7: a, 11: b}, owners={"drift"})
        self.assertEqual(list(take.offsets), [0, 3])
        self.assertEqual(list(take.sizes), [0, 2])
        np.testing.assert_allclose(take.input["width"], [[1, 1.5, 3], [1, 1.75, 4]])
        mid = take.draw(9)
        self.assertEqual(mid.actions[0], a.actions[0])
        np.testing.assert_allclose(mid.actions[1]["xy"], graphite(5).actions[1]["xy"], atol=1.0e-8)
        self.assertEqual(list(mid.actions[1]["w"]), [1.0, 3.5])
        self.assertEqual(encode(mid.actions), encode(graphite(5).actions))
        self.assertEqual(encode(take.draw(11).actions), encode(b.actions))
        mid.actions[1]["seed"] = "other"
        take.draw(7).actions.clear()
        self.assertEqual(before, (encode(a.actions), encode(b.actions)))
        self.assertEqual(before[0], encode(take.draw(7).actions))
        self.assertEqual(take.draw(9).actions[1]["seed"], "ink")
        with self.assertRaises(IndexError):
            take.draw(12)

    def test_large_material_width(self):
        a, b = graphite(), graphite(10)
        a.actions[1]["w"] = (20.0, 24.0)
        b.actions[1]["w"] = (26.0, 28.0)
        mid = SourceTake({0: a, 2: b}).draw(1)
        self.assertEqual(tuple(mid.actions[1]["w"]), (23.0, 26.0))

    def test_plain(self):
        a, b = white(), white(10)
        mix = SourceTake({0: a, 2: b})
        out = mix.draw(1)
        self.assertEqual(out[1][0].load(), a[1][0].load())
        self.assertEqual(_frame(out)[-1], _frame(white(5))[-1])
        matte = transfer(graphite(), mix.ids, mix.offsets, mix.points[1], mix.sizes, mix.halfwidth[1])
        self.assertEqual(encode(matte.actions), encode(graphite(5).actions))

    def test_refuse(self):
        for what in ("pressure", "id", "owner", "point", "profile", "order", "stationary", "sharing"):
            with self.subTest(what=what):
                a, b = graphite(), graphite(10)
                row = b.actions[1]
                if what == "pressure":
                    row["p"] = (0.4,)
                if what == "id":
                    row["id"] = "new"
                if what == "owner":
                    row["owner"] = "else"
                if what == "order":
                    b.actions.reverse()
                if what == "point":
                    row["xy"] = row["xy"][:4]
                if what == "profile":
                    row["w"] = (1.0,)
                if what == "stationary":
                    b.actions[0]["w"] = (2.1,)
                if what == "sharing":
                    row["kind"] = "share"
                with self.assertRaises(NeedsDrawing):
                    SourceTake({0: a, 2: b}, owners={"drift"})
        with self.assertRaises(ValueError):
            SourceTake({0: a, 2: a}, owners={"other"})

    def test_solver_boundary(self):
        for fail in ("moving-key", "nan", "short"):

            def bad(keys, xy, width, offsets, query):
                p = np.stack([xy[0], xy[0], xy[1]])
                if fail == "moving-key":
                    p[0, 0, 0] += 1
                if fail == "nan":
                    p[1, 0, 0] = float("nan")
                if fail == "short":
                    p[1, 1] = p[1, 0]
                return p, np.ones(p.shape[:2])

            with self.assertRaises(NeedsDrawing):
                SourceTake({0: graphite(), 2: graphite(10)}, owners={"drift"}, solver=bad).draw(1)


if __name__ == "__main__":
    unittest.main()
