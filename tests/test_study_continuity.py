"""Continuity lives in the source strokes, independent of rendering."""
from inspect import getsource
from random import getstate
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua.curves import Curve
from tinghua.model import Canvas
from tinghua.painting import Painting
from tinghua.studies.lessons import continuity
from tinghua.studies.lessons.continuity import carry


class ContinuityStudy(TestCase):
    def test_new_shape_keeps_signed_offsets_at_matching_arc_fractions(self):
        straight = carry("弧", [10, 20, 13, 20, 90, 20])
        shifts = np.array(straight["xy"][1::2]) - 20
        self.assertLess(min(shifts), 0)
        self.assertGreater(max(shifts), 0)
        self.assertGreater(np.ptp(straight["w"]), 0)
        xy = [20, 16, 52, 34, 58, 82, 102, 93]
        bent = carry("弧", xy)
        self.assertEqual(straight["w"], bent["w"])
        axis = Curve(xy)
        expected = [axis.point(i / 16, shift) for i, shift in enumerate(shifts)]
        np.testing.assert_allclose(np.reshape(bent["xy"], (-1, 2)), expected)

    def test_raster_and_path_density_preserve_common_samples(self):
        def sample(pixels, n):
            canvas = Canvas(120, 100, pixels=pixels)
            a = carry("edge", [12, 15, 40, 66, 109, 83], n=n)
            return canvas.mark("a", "hand", a["xy"], a["w"])

        coarse = sample((120, 100), 9)
        self.assertEqual(coarse, sample((360, 300), 9))
        fine = sample((360, 300), 25)
        self.assertEqual(coarse.w, fine.w)
        np.testing.assert_allclose(np.reshape(coarse.xy, (-1, 2)),
                                   np.reshape(fine.xy, (-1, 2))[::3])

    def test_doubling_design_units_scales_a_straight_stroke(self):
        xy = [12, 15, 87, 76]
        small = carry("弧", xy)
        large = carry("弧", [2 * v for v in xy], offset=(-3, 3), half_width=(1.4, 4.8))
        np.testing.assert_allclose(large["xy"], np.multiply(small["xy"], 2))
        np.testing.assert_allclose(large["w"], np.multiply(small["w"], 2))

    def test_editing_or_inserting_another_stroke_does_not_shift_this_one(self):
        xy = [12, 25, 76, 46]

        def draw(keys):
            paper = Painting("graphite", 96, 96)
            for key in keys:
                paper.stroke("hb", None, p=.5, **carry(key, xy, n=23))
            paper.stroke("hb", None, id="keep", p=.6, **carry("keep", xy))
            return paper.actions

        original = draw(["a"])
        revised = draw(["b", "c"])
        self.assertNotEqual(original[0]["xy"], revised[0]["xy"])
        self.assertNotEqual(original[0]["w"], revised[0]["w"])
        self.assertEqual(original[-1], revised[-1])
        self.assertEqual(revised[-1]["seed"], "keep")

    def test_can_release_either_profile(self):
        xy = [10, 10, 70, 10]
        both = carry("edge", xy)
        plain = carry("edge", xy, offset=(0, 0))
        even = carry("edge", xy, half_width=(1, 1))
        self.assertEqual(plain["xy"][1::2], [10.] * 17)
        self.assertEqual(plain["w"], both["w"])
        self.assertEqual(even["xy"], both["xy"])
        self.assertEqual(even["w"], [1.] * 17)

    def test_invalid_samples_and_reversal(self):
        for n in (1, 33, 2.5):
            with self.assertRaises(ValueError):
                carry("edge", [0, 10, 50, 10], n=n)
        with self.assertRaisesRegex(ValueError, "reversal"):
            carry("edge", [0, 10, 50, 10, 0, 10], offset=(1, 1))

    def test_standalone_source_builds_fresh_actions_without_rendering(self):
        namespace = {}
        state = getstate()
        with patch("tinghua.atelier.works._runtime", side_effect=AssertionError):
            exec(getsource(continuity), namespace)
            paper = namespace["build"]()
            again = namespace["build"]()
        self.assertEqual(state, getstate())
        self.assertIsInstance(paper, Painting)
        self.assertIsNot(paper.actions, again.actions)
        self.assertEqual(paper.actions, again.actions)
        a, b = paper.actions
        self.assertNotEqual(a["xy"], b["xy"])
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(a["w"], b["w"])
        self.assertEqual(a["seed"], b["seed"])
