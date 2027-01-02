from copy import deepcopy
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from tinghua.inbetween import thaw
from tinghua.motion import bounce, observe, revise
from tinghua.topology import NeedsDrawing


def face(x=0):
    p = np.array([[10, 8], [36, 10], [40, 23], [26, 32], [10, 29], [10, 8]], float) + [x, 0]
    ink = [[[16 + x, 17], [23 + x, 16], [29 + x, 22]], "grain", 0.35, False]
    return dict(name="leaf", contours=[[[p.tolist(), "edge", 1.0, False]]], details=[ink])


class Revision(TestCase):
    def setUp(self):
        self.pages = [(j / 4, [face(j)]) for j in range(5)]
        self.guide = observe([face(6)])

    def test_custom_and_endpoints(self):
        def shift(track, guides, *, at):
            self.assertEqual(at, 0.5)
            return [p + [4 if t == at else 0, 0] for t, loops, p in track]

        p = revise(self.pages, self.guide, at=0.5, solver=shift)
        self.assertEqual(p[2][1], [face(6)])
        self.assertEqual(self.pages[2][1], [face(2)])

    def test_refuse(self):
        with self.assertRaises(ValueError):
            revise(self.pages[::-1], self.guide, at=0.5, solver=None)
        with self.assertRaises(NeedsDrawing):
            revise(
                self.pages, self.guide, at=0.5, solver=lambda track, g, at: [p + 1 for t, l, p in track]
            )

        def crack(track, g, at):
            pts = [p.copy() for t, l, p in track]
            pts[2][0] += 1
            return pts

        with self.assertRaises(NeedsDrawing):
            revise(self.pages, self.guide, at=0.5, solver=crack)
        changed = deepcopy(self.pages)
        changed[2][1][0]["name"] = "new"
        with self.assertRaises(NeedsDrawing):
            revise(changed, self.guide, at=0.5, solver=crack)

    @skipUnless(find_spec("scipy"), "requires atelier")
    def test_fit(self):
        for solver in ("outline", "rough", "calibrated"):
            with self.subTest(solver=solver):
                p = revise(self.pages, self.guide, at=0.5, solver=solver)
                self.assertEqual(p[0], self.pages[0])
                self.assertEqual(p[-1], self.pages[-1])
                for _, page in p:
                    thaw(page)
                self.assertEqual(p[2][1][0]["details"][0][1:], ["grain", 0.35, False])
                np.testing.assert_allclose(
                    p[2][1][0]["details"][0][0], face(6)["details"][0][0], atol=0.15
                )

    def test_contact(self):
        t = np.arange(0.0, 16.0, 2.0)
        y = t * t - 21 * np.maximum(0, t - 5.5)
        rows = bounce.fit(t, y[None], device="cpu")
        self.assertAlmostEqual(rows[0, 0], 5.5)
        np.testing.assert_allclose(bounce.height(rows, t)[0], y, atol=1e-8)

    @skipUnless(find_spec("cv2") and find_spec("scipy"), "requires atelier")
    def test_suggestions_preserve_labels(self):
        from tinghua.motion.regions import partition, suggest

        tiles = partition(np.eye(3, dtype=bool))
        self.assertEqual(tiles.max(), 3)
        self.assertEqual(np.count_nonzero(tiles), 3)

        mask = np.zeros((96, 96), np.int32)
        mask[20:55, 10:60] = 8
        mask[55:80, 12:50] = 2
        self.assertEqual(suggest(mask * 10, mask), [(2, 20), (8, 80)])
        self.assertEqual(suggest(mask * 0, mask), [(2, 0), (8, 0)])
        self.assertEqual(mask.max(), 8)

    @skipUnless(find_spec("cv2") and find_spec("scipy"), "requires atelier")
    def test_weave(self):
        from tinghua.motion.weave import weave

        def edge(p, seam=False):
            return [p, "edge", 0.25, seam]

        top = [[0, 10], [2, 0], [28, 0], [30, 10]]
        bottom = [[30, 10], [25, 20], [5, 20], [0, 10]]
        inner_top = [[22, 10], [20, 6], [9, 6], [7, 10]]
        inner_bottom = [[7, 10], [10, 14], [20, 14], [22, 10]]

        def half(name, a, b):
            return dict(
                name=name,
                details=[],
                contours=[[edge(a), edge([a[-1], b[0]], True), edge(b), edge([b[-1], a[0]], True)]],
            )

        split = [half("front", top, inner_top), half("back", bottom, inner_bottom)]
        whole = [
            dict(
                name="front",
                details=[],
                contours=[[edge(top + bottom[1:])], [edge(inner_top + inner_bottom[1:])]],
            )
        ]
        aliases = {"back": "front"}
        self.assertEqual(len(observe(split, aliases=aliases)["front"]), 2)
        with self.assertRaises(NeedsDrawing):
            observe(split)
        with self.assertRaises(NeedsDrawing):
            weave(split, whole, [0.3], material="front", part="other")
        pages = weave(split, whole, [0, 0.3, 0.7, 1], material="front", part="back")
        self.assertEqual(pages[0], split)
        self.assertEqual(pages[-1], whole)
        self.assertEqual([len(thaw(a)) for a in pages], [2, 2, 1, 1])
        self.assertEqual(pages[1][0]["contours"][0][0][2], 0.25)
