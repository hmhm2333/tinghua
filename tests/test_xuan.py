"""Xuan material behaviour through the public stroke renderer."""
from dataclasses import replace
from math import pi
import unittest

import numpy as np

from tinghua.brush import Stroke, render
from tinghua.model import Canvas


PAGE = Canvas(180, 120, paper="xuan")


def line(key, y, pen="ink", *, w=8, end=166, **options):
    mark = PAGE.mark(key, "test", (14, y, end, y), w, 1, pen)
    return Stroke(mark, (12, 17, 22), **options)


def page(*strokes):
    rgb = render(iter(strokes), PAGE)
    return np.frombuffer(rgb, np.uint8).reshape(240, 360, 3)


class XuanTests(unittest.TestCase):
    def test_charge_follows_travel_and_affects_later_strokes(self):
        first = line("a", 20, w=13)
        second = line("b", 60)
        third = line("c", 100, "wash")
        used = page(first, second, third)
        dipped = page(first, replace(second, charge=1), third)
        short = page(line("a", 20, w=13, end=30), second, third)
        # Same downstream geometry, no overlap or shared wet areas.
        for y in (120, 200):
            sl = np.s_[y-8:y+8, 50:300]
            self.assertLess(dipped[sl].mean(), short[sl].mean())
            self.assertLess(short[sl].mean(), used[sl].mean())
        np.testing.assert_array_equal(used[:80], dipped[:80])
        np.testing.assert_array_equal(dipped[80:], page(second, third)[80:])
        self.assertLess(used[32:48, 40:76].mean(), used[32:48, 280:316].mean())

    def test_empty_tip_and_transparent_strokes(self):
        first = line("a", 20, charge=0)
        second = line("b", 60)
        self.assertTrue(np.array_equal(page(first, second), page()))
        self.assertTrue(np.array_equal(page(first, replace(second, charge=1)), page(second)))
        hidden = replace(first, opacity=0)
        self.assertTrue(np.array_equal(page(hidden, second), page(second)))

    def test_long_uninterrupted_ink_score_still_draws(self):
        strokes = [line(str(i), 20) for i in range(100)]
        image = page(*strokes, line("last", 80))
        self.assertLess(image[150:170, 50:300].mean(), page()[150:170, 50:300].mean() - 60)

    def test_wash_wicks_beyond_contact_without_edge_wrap(self):
        blank = page().astype(int)
        stain = blank - page(line("w", 60, "wash"))
        # The lower edge of the pressed nib is y=136 in raster coordinates.
        self.assertGreater(stain[137:140, 45:220].mean(), 2)
        self.assertGreater(stain[112:128, 45:220].mean(), stain[137:140, 45:220].mean())
        edge = page(line("w", 0, "wash"))
        np.testing.assert_array_equal(edge[-24:], blank[-24:])

    def test_wet_join_spreads_while_a_dry_join_keeps_an_edge(self):
        base = line("base", 60, "wash", w=13)
        over = Stroke(PAGE.mark("over", "test", (90, 14, 90, 106), 3, 1),
                      (15, 26, 102), charge=1)
        away = [line(str(i), 7, w=2, end=33) for i in range(7)]
        wet = page(base, over)
        dry = page(base, *away, over)
        # Red channel just beyond the vertical stroke, inside the earlier wash.
        self.assertLess(wet[106:134, 186:189, 0].mean(), dry[106:134, 186:189, 0].mean())
        np.testing.assert_array_equal(wet[172:], dry[172:])
        transparent = [replace(s, opacity=0) for s in away]
        np.testing.assert_array_equal(wet, page(base, *transparent, over))

    def test_split_strands_and_nib_turn(self):
        stroke = line("s", 60, "split", w=12, angle=(pi / 2,))
        broad = page(stroke)
        narrow = page(replace(stroke, angle=(0,)))
        profile = broad[96:144, 75:155, 0].mean(axis=1)
        self.assertGreaterEqual(np.count_nonzero(np.diff(profile < 150)), 5)
        self.assertGreater((broad[:, :, 0] < 160).sum(), 1.4 * (narrow[:, :, 0] < 160).sum())
        turn = page(replace(stroke, angle=(0, pi / 2)))
        self.assertLess((turn[:, 52:105, 0] < 160).sum(), (turn[:, 254:307, 0] < 160).sum())

    def test_lift_recovers_the_same_fibres(self):
        blank = page()
        self.assertGreater(blank[:, :, 0].std(), 0)
        lift = line("lift", 60, "lift", w=13)
        for pen in ("ink", "dry", "side", "wash", "split"):
            with self.subTest(pen=pen):
                mark = line("m", 60, pen, w=5)
                self.assertFalse(np.array_equal(page(mark), blank))
                np.testing.assert_array_equal(page(mark, lift), blank)
