"""Observable surface properties of unpainted stock, independent of brushes."""
import unittest

import numpy as np

from tinghua.model import Canvas
from tinghua.stock import fields


PAPERS = ("xuan", "graphite", "oil")


def correlation(a, b):
    return np.corrcoef(a.ravel(), b.ravel())[0, 1]


class StockTests(unittest.TestCase):
    def test_layout_units_and_materials(self):
        for paper in PAPERS:
            with self.subTest(paper=paper):
                rgb, relief, absorb = fields(Canvas(256, 144, paper=paper))
                for a, dtype, shape in ((rgb, np.uint8, (288, 512, 3)),
                                        (relief, np.int16, (288, 512)),
                                        (absorb, np.uint16, (288, 512))):
                    self.assertEqual(a.dtype, dtype)
                    self.assertEqual(a.shape, shape)
                    self.assertTrue(a.flags.c_contiguous)
                self.assertAlmostEqual(relief.std()/1024, .74, delta=.035)
                self.assertAlmostEqual(relief.mean()/1024, 0., delta=.05)
                if paper == "xuan":
                    np.testing.assert_allclose(rgb.mean((0, 1)), [247, 242, 228], atol=1)
                    self.assertGreater(rgb[:, :, 1].std(), 2)
                    self.assertGreaterEqual(absorb.min()/4096, .37)
                    self.assertLessEqual(absorb.max()/4096, 1.8)
                    self.assertAlmostEqual(absorb.mean()/4096, 1., delta=.03)
                    self.assertAlmostEqual(absorb.std()/4096, .07, delta=.02)
                    # Sizing varies more slowly than tooth and is not just luminance.
                    self.assertGreater(correlation(absorb[:, 1:], absorb[:, :-1]), .85)
                    self.assertLess(abs(correlation(rgb[:, :, 1], relief)), .5)
                else:
                    np.testing.assert_array_equal(absorb, 4096)
                    if paper == "graphite":
                        np.testing.assert_array_equal(rgb[:, :, 0], rgb[:, :, 1])
                        np.testing.assert_array_equal(rgb[:, :, 0], rgb[:, :, 2])
                        self.assertAlmostEqual(rgb.mean(), 233., delta=1)
                        self.assertAlmostEqual(rgb.std(), 8.5, delta=1)
                    else:
                        np.testing.assert_allclose(rgb.mean((0, 1)), [249, 247, 240], atol=.2)

    def test_replay_and_independent_arrays(self):
        a = fields(Canvas(73, 49))
        b = fields(Canvas(73, 49, paper="xuan"))
        for item, expected in zip(a, b):
            np.testing.assert_array_equal(item, expected)
        a[0].fill(255)
        np.testing.assert_array_equal(a[1], b[1])
        a[1].fill(0)
        np.testing.assert_array_equal(a[2], b[2])
        for item, expected in zip(fields(Canvas(73, 49)), b):
            np.testing.assert_array_equal(item, expected)

    def test_ground_changes_colour_only(self):
        white = fields(Canvas(113, 61, paper="oil"))
        dark = fields(Canvas(113, 61, paper="oil", ground=(16, 45, 50)))
        np.testing.assert_allclose(dark[0].mean((0, 1)), [16, 45, 50], atol=.2)
        self.assertGreater(dark[0][:, :, 0].std(), 1)
        for i in (1, 2):
            np.testing.assert_array_equal(white[i], dark[i])

    def test_center_fit_and_unrelated_band_edges(self):
        for paper in PAPERS:
            with self.subTest(paper=paper):
                full = fields(Canvas(311, 157, paper=paper))
                wider = fields(Canvas(311, 157, (664, 314), paper))
                taller = fields(Canvas(311, 157, (622, 356), paper))
                crop = fields(Canvas(173, 127, paper=paper))
                for ref, wide, tall, patch in zip(full, wider, taller, crop):
                    np.testing.assert_array_equal(ref, wide[:, 21:-21])
                    np.testing.assert_array_equal(ref, tall[21:-21])
                    np.testing.assert_array_equal(ref[:254, :346], patch)

    def test_common_pixel_centres_are_identical(self):
        for paper in PAPERS:
            with self.subTest(paper=paper):
                native = fields(Canvas(93, 57, (93, 57), paper))
                triple = fields(Canvas(93, 57, (279, 171), paper))
                for a, b in zip(native, triple):
                    np.testing.assert_array_equal(a, b[1::3, 1::3])

    def test_scale_consistency_at_one_two_and_four(self):
        for paper in PAPERS:
            previous = None
            for scale in (1, 2, 4):
                with self.subTest(paper=paper, scale=scale):
                    size = (160*scale, 90*scale)
                    rgb, relief, absorb = fields(Canvas(160, 90, size, paper))
                    planes = (rgb[:, :, 1], relief, absorb) if paper == "xuan" else (rgb[:, :, 1], relief)
                    if previous is not None:
                        for low, high in zip(previous, planes):
                            h, w = low.shape
                            reduced = high.reshape(h, 2, w, 2).mean((1, 3))
                            self.assertGreater(correlation(low, reduced), .90)
                    previous = planes

    def test_sparse_preview_does_not_require_a_full_design_grid(self):
        for size in ((1, 1), (47, 3), (3, 48)):
            rgb, relief, absorb = fields(Canvas(1_000_000, 950_000, size, "xuan"))
            self.assertEqual(rgb.shape, (*size[::-1], 3))
            self.assertEqual(relief.shape, size[::-1])
            self.assertEqual(absorb.shape, size[::-1])
