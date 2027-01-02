import unittest

import numpy as np

from tinghua.motion import GuideTake, SourceTake, StrokeSurface, linear
from tinghua.painting import Painting
from tinghua.topology import NeedsDrawing


def sketch(t, width=1, subset=None):
    page = Painting("graphite", 128, 96)
    for i in range(4):
        for side in ("l", "r"):
            name = side + str(i)
            if subset is not None and name not in subset:
                continue
            x = 10 + t if side == "l" else 50 - t
            y = 10 + i * 9
            page.stroke("hb", None, [x, y, x + 12, y], width, 0.6, owner=side, id=name)
    return page


class Surfaces(unittest.TestCase):
    def test_sections_are_distinct_from_width(self):
        calls = []

        def capture(**kw):
            calls.append(kw["width"])
            return linear(**kw)

        take = SourceTake(
            {4: sketch(0, 2), 6: sketch(6, 6)},
            solver=capture, sections={"l0": [[2, 4], [4, 6]]},
        )
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[1], np.ones((2, 8)))
        np.testing.assert_array_equal(calls[0][:, :2], [[2, 4], [4, 6]])
        self.assertEqual(take.draw(5).actions[0]["w"][0], 4)
        surface = take.surface("l0")
        np.testing.assert_array_equal(surface.span[1], [3, 5])
        np.testing.assert_array_equal(surface.edges()[1][1], [[13, 13], [25, 15]])
        with self.assertRaises(ValueError):
            SourceTake({0: sketch(0), 2: sketch(2)}, sections={"l0": 0})

    def test_anchor_coordinates_survive_stretch_and_rotation(self):
        center = np.array([[[0, 0], [1, 0], [4, 0]], [[9, 1], [9, 8], [9, 10]]], float)
        strip = StrokeSurface("a", center, np.ones((2, 3)), 0)
        np.testing.assert_array_equal(strip.trace([[0.25, 1], [1, -1]])[1], [[8, 8], [10, 10]])
        with self.assertRaises(ValueError):
            strip.trace([[0, 2], [1, 0]])
        center[1, 2] = [9, 1]
        with self.assertRaises(NeedsDrawing):
            strip.edges()

    def test_split_reorder_and_missing_source(self):
        keys = {k: sketch(k, subset=["l0", "l1", "l2", "l3"]) for k in (0, 4)}
        take = SourceTake(keys, owners=["l"])
        oil = Painting("wet-oil", 128, 96)
        links = {}
        for i in reversed(range(4)):
            name = "l" + str(i)
            for suffix, v in [("a", -0.5), ("b", 0.5)]:
                uv = [[0, v], [0.3, v], [1, v]]
                links[name + suffix] = (name, uv)
                xy = take.surface(name).trace(uv)[0].ravel().tolist()
                oil.stroke("折", "#ab4411", xy, 2, 0.6, owner="ink", id=name + suffix)
        bound = take.bind(oil, paths=links)
        row = bound.draw(2).actions[0]
        self.assertEqual(row["id"], "l3a")
        self.assertEqual(row["xy"][0], 12)
        self.assertEqual(row["xy"][1], 36.5)
        with self.assertRaises(NeedsDrawing):
            take.bind(sketch(1))
        with self.assertRaises(NeedsDrawing):
            take.bind(sketch(0, subset=["l0", "l1"]))

    def test_guide_partition(self):
        full = sketch(0)
        ids = [r["id"] for r in full.actions]
        guides = {k: sketch(k, subset=ids[:6]) for k in [0, 4]}
        calls = []

        def transport(xy, width, offsets, guides, tracks):
            calls.append(width)
            np.testing.assert_array_equal(guides, [0, 1, 2])
            return xy + (tracks[:, :1] - tracks[:1, :1])

        take = GuideTake(full, 0, ids, guides, solver=transport, sections={"l0": 2})
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], 2)
        self.assertEqual(take.guide.spans[1, 0], 2)
        self.assertEqual(take.draw(1).actions[-1]["xy"][0], 49)
        with self.assertRaises(NeedsDrawing):
            GuideTake(full, 0, ids, {k: sketch(k, subset=ids[::2]) for k in [0, 4]})
        with self.assertRaises(ValueError):
            SourceTake(guides, groups={"l0": "one"})
        all_one = SourceTake(guides, groups={i: "one" for i in ids[:6]})
        self.assertEqual(len(all_one.groups), 1)

    def test_all_guides_need_no_spatial_extension(self):
        full = sketch(0)
        ids = [r["id"] for r in full.actions]
        take = GuideTake(full, 0, ids, {0: full, 4: sketch(4)})
        np.testing.assert_array_equal(take.points, take.guide.points)

    def test_junction_components_and_isolates(self):
        from tinghua.motion.junctions import project

        x = np.array([[0, 0], [5, 0], [5, 0], [10, 0], [5, 0], [5, 5]], float)
        points = np.stack([x, x+1, x+2])
        points[1, 1, 1] += .3
        result, report = project(points, [0, 2, 4, 6], [0, 2], [(4, 2), (1, 2)])
        self.assertEqual(report["nodes"], 4)
        np.testing.assert_allclose(result[1, [1, 2, 4]], [[6, 1.1]]*3)
        np.testing.assert_array_equal(result[:, [0, 3, 5]], points[:, [0, 3, 5]])

    def test_named_junctions(self):
        keys = {}
        for k in (0, 2):
            p = Painting("graphite", 128, 96)
            for i, name in enumerate(("tip", "stem")):
                x = 10 + 12 * i + k
                p.stroke("hb", None, [x, 11, x + 12, 11], 1, 0.6, owner=name, id=name)
            keys[k] = p

        def disturbed(**data):
            pos, span = linear(**data)
            pos[1, -1, 1] += 1
            return pos, span

        named = SourceTake(keys, solver=disturbed, junctions=[(("tip", 1), ("stem", 0))])
        flat = SourceTake(keys, solver=disturbed, junctions=[(1, 2)])
        np.testing.assert_array_equal(named.points, flat.points)
        np.testing.assert_allclose(named.points[:, 1], named.points[:, 2], atol=1e-6)
        with self.assertRaises(ValueError):
            SourceTake(keys, junctions=[(("tip", 2), ("stem", 0))])
