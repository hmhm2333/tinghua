"""Oil material and illumination are independently observable."""
from dataclasses import replace
from math import pi
import unittest

import numpy as np

from tinghua._oil import illuminate, material
from tinghua.brush import Stroke, render
from tinghua.model import Canvas


PAGE = Canvas(128, 64, (256, 128), paper="oil")
RED = (186, 32, 22)
BLUE = (12, 52, 156)


def line(name, pen="blade", *, xy=(10, 32, 118, 32), w=8, p=1, rgb=RED,
         charge=None, angle=pi/2):
    mark = PAGE.mark(name, "page", xy, w, p, pen)
    return Stroke(mark, rgb, charge=charge, angle=(angle,))


class OilTests(unittest.TestCase):
    def test_charge_build_and_press(self):
        full = line("full", charge=1)
        low, _ = material([replace(full, charge=.2)], PAGE)
        one, _ = material([full], PAGE)
        two, _ = material([full, line("more", charge=1)], PAGE)
        empty = line("scrape", charge=0)
        hard, _ = material([full, empty], PAGE)
        soft, _ = material([full, line("soft", charge=0, p=.2)], PAGE)
        center = (64, 128)
        self.assertGreater(one[center], 4 * low[center])
        self.assertGreater(two[center], one[center])
        self.assertLess(hard[center], .8 * one[center])
        self.assertLess(hard[center], soft[center])
        self.assertLess(soft[center], one[center])
        self.assertGreater(one[64, 50], one[64, 200])

    def test_downstream_pickup_and_order(self):
        source = line("red", xy=(48, 8, 48, 56), angle=0)
        drag = line("drag", charge=0, rgb=BLUE)
        h, color = material([source, drag], PAGE)
        before = (64, 66)
        after = (64, 126)
        self.assertEqual(h[before], 0)
        self.assertGreater(h[after], 0)
        self.assertGreater(h[after], h[64, 170])
        self.assertGreater(int(color[after][0]), int(color[after][2]) + 5000)
        reverse = line("back", charge=0, xy=(118, 32, 10, 32))
        back, _ = material([source, reverse], PAGE)
        self.assertGreater(back[before], 0)
        self.assertEqual(back[after], 0)
        self.assertEqual(render([drag, source], PAGE), render([source], PAGE))
        self.assertNotEqual(render([source, drag], PAGE), render([drag, source], PAGE))
        # Even a loaded blue tool picks up some red from the crossing.
        blue = replace(drag, charge=1)
        _, mixed = material([source, blue], PAGE)
        _, clean = material([blue], PAGE)
        self.assertGreater(mixed[after][0], clean[after][0])
        np.testing.assert_array_equal(mixed[before], clean[before])

    def test_rotation_and_bristles(self):
        wide, _ = material([line("wide")], PAGE)
        thin, _ = material([line("thin", angle=0)], PAGE)
        self.assertGreater(np.count_nonzero(wide[:, 128]), 3 * np.count_nonzero(thin[:, 128]))
        hog, _ = material([line("brush", "hog")], PAGE)
        self.assertGreater(hog[54:74, 128].std(), wide[54:74, 128].std() + .03)

    def test_lift_and_invisible_stroke(self):
        strokes = [line(pen, pen) for pen in ("ink", "side", "dry", "hog", "blade")]
        hidden = replace(line("hidden", rgb=BLUE), opacity=0)
        self.assertEqual(render(iter(strokes), PAGE), render([*strokes[:2], hidden, *strokes[2:]], PAGE))
        lifted = line("remove", "lift", w=14, rgb=BLUE)
        self.assertEqual(render([*strokes, lifted], PAGE), render([], PAGE))

    def test_view_does_not_change_material(self):
        stroke = line("ridge")
        h, rgb = material([stroke], PAGE)
        original = h.copy(), rgb.copy()
        flat = illuminate(h, rgb, PAGE, light=False)
        lit = illuminate(h, rgb, PAGE)
        self.assertNotEqual(flat, lit)
        self.assertEqual(lit, render([stroke], PAGE))
        self.assertEqual(flat, illuminate(h, rgb, PAGE, light=False))
        np.testing.assert_array_equal(h, original[0])
        np.testing.assert_array_equal(rgb, original[1])

    def test_oblique_light_and_short_cast_shadow(self):
        # A step of neutral paint removes brush shape and pigment as confounds.
        h, rgb = material([], PAGE)
        h[40:60, 40:60] = 2
        rgb.fill(20000)
        lit = np.frombuffer(illuminate(h, rgb, PAGE), np.uint8).reshape(rgb.shape)
        self.assertGreater(lit[40, 50, 0], lit[59, 50, 0])
        self.assertGreater(lit[50, 40, 0], lit[50, 59, 0])
        # Two pixels beyond the diagonal corner, the local gradient is zero.
        self.assertLess(lit[61, 61, 0], lit[38, 38, 0])
        self.assertEqual(lit[68, 68, 0], lit[38, 38, 0])
