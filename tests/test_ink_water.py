"""Xuan contact, fixed paper and checkpoint phase, below the action parser."""
from importlib.util import find_spec
import os
import unittest

import numpy as np

from tinghua.atelier.ink.wicking import advance


@unittest.skipUnless(find_spec('cv2'), 'requires atelier extras')
class WaterContact(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((67, 101), np.int32)
        self.q[30:37, 19:82] = 65536
        self.box = np.s_[4:71, 8:109]
        self.dry = np.zeros((80, 120), np.float32)

    def stroke(self, brush, paper, **options):
        from tinghua.atelier.ink.paper import modulate
        xy = np.array([[19, 33, 50, 33], [50, 33, 82, 33]], np.float32)
        sides = np.full((2, 4), 18, np.float32)
        q = self.q.copy()
        modulate(q, self.box, brush, xy, sides, 1+self.dry, self.dry, paper, **options)
        return q

    def test_brush_defaults_and_explicit_water(self):
        for brush in '泼破扫点写勾擦渴枯':
            with self.subTest(brush=brush):
                old, nil = self.dry.copy(), self.dry.copy()
                default = self.stroke(brush, old)
                np.testing.assert_array_equal(default, self.stroke(brush, nil, moisture=None))
                np.testing.assert_array_equal(old, nil)
                self.assertEqual(old.any(), brush in '泼破扫')
                dry, low, high = (self.dry.copy() for _ in range(3))
                crisp = self.stroke(brush, dry, moisture=0)
                light = self.stroke(brush, low, moisture=.25)
                wet = self.stroke(brush, high, moisture=1)
                self.assertFalse(dry.any())
                self.assertLess(np.count_nonzero(crisp), np.count_nonzero(light))
                self.assertLess(np.count_nonzero(light), np.count_nonzero(wet))
                self.assertLess(np.count_nonzero(low > .0001), np.count_nonzero(high > .0001))
                self.assertTrue(0 < low.sum() < high.sum() and high.max() <= 1)

    def test_pre_wet_same_path_changes_next_contact(self):
        paper = self.dry.copy()
        paper[5, 9] = .6  # Unrelated existing moisture.
        self.stroke('扫', paper, moisture=1)  # Discard Q16: no pigment applied.
        before = paper.copy()
        for options in ({}, dict(moisture=0), dict(moisture=.6)):
            wet = self.stroke('破', paper.copy(), **options)
            fresh = self.stroke('破', self.dry.copy(), **options)
            self.assertFalse(np.array_equal(wet, fresh))
        self.stroke('破', paper, moisture=0)
        np.testing.assert_array_equal(paper, before)
        self.assertEqual(paper[5, 9], np.float32(.6))


class Wicking(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.ground = rng.uniform(.67, .97, (83, 109, 3)).astype('f')
        self.absorb = rng.uniform(.7, 1.3, (83, 109)).astype('f')
        self.ground.flags.writeable = self.absorb.flags.writeable = False
        self.water = np.zeros_like(self.absorb)
        self.water[37:42, 53:58] = .63
        self.paint = self.ground.copy()
        self.paint[38:41, 54:57] = [.12, .25, 1.]
        self.paint[25, 44] = 0  # Dry speck within the 12-step processing area.

    def run_steps(self, paint, water, start, steps):
        p, w = paint.copy(), water.copy()
        advance(p, w, self.absorb, self.ground, start=start, steps=steps)
        return p, w

    def test_zero_and_dry_sheet(self):
        for steps, water in ((0, self.water), (256, self.water*0)):
            p, w = self.run_steps(self.paint, water, 9, steps)
            np.testing.assert_array_equal(p, self.paint)
            np.testing.assert_array_equal(w, water)

    def test_invalid_phase_and_dimensions(self):
        for start, steps in ((-1, 1), (1, -1), (0, True), (0, 257), (.5, 1)):
            with self.assertRaises(ValueError):
                self.run_steps(self.paint, self.water, start, steps)
        with self.assertRaises(ValueError):
            self.run_steps(self.paint[:-1], self.water, 0, 1)

    @unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires OpenCL GPU')
    def test_pure_water_preserves_textured_ground_and_stays_at_edges(self):
        water = np.zeros_like(self.water)
        water[0, 0] = 1
        water[-1, -1] = .8
        p, w = self.run_steps(self.ground, water, 0, 12)
        np.testing.assert_array_equal(p, self.ground)
        self.assertTrue(0 < w.sum() < water.sum())
        self.assertTrue(w[0, 1] > 0 and w[-1, -2] > 0)
        self.assertEqual(w[0, -1], 0)
        self.assertEqual(w[-1, 0], 0)

    @unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires OpenCL GPU')
    def test_even_dark_glaze_on_uneven_paper(self):
        # Isolate ground reflectance. Unequal absorption would drive real flow.
        self.absorb = np.ones_like(self.absorb)
        glaze = self.ground * .04
        p, _ = self.run_steps(glaze, np.full_like(self.water, .9), 0, 12)
        np.testing.assert_allclose(p, glaze, rtol=0, atol=2e-7)

    @unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires OpenCL GPU')
    def test_local_colour_and_exact_resume(self):
        p, w = self.run_steps(self.paint, self.water, 0, 12)
        self.assertTrue(0 <= p.min() < p.max() <= 1 and 0 <= w.min() < w.max() <= 1)
        np.testing.assert_array_equal(p[25, 44], self.paint[25, 44])
        np.testing.assert_array_equal(p[:20], self.paint[:20])
        self.assertLess(p[39, 53, 0], self.ground[39, 53, 0])
        self.assertGreater(p[39, 53, 2], self.ground[39, 53, 2])
        saved = self.run_steps(self.paint, self.water, 0, 5)
        resumed = self.run_steps(*saved, 5, 7)
        reset = self.run_steps(*saved, 0, 7)
        for expected, actual, wrong in zip((p, w), resumed, reset):
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(np.array_equal(wrong, expected))


if __name__ == '__main__':
    unittest.main()
