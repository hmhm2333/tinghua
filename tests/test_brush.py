"""Public drawing behavior, exercised only through the package API."""
from dataclasses import FrozenInstanceError, replace
import unittest

import numpy as np

from tinghua.brush import BRUSH_VERSION, Stroke, render
from tinghua.model import Mark


def line(pen="ink", *, xy=(20, 45, 140, 45), w=6, p=1, rgb=(0, 0, 0), opacity=1, id="a"):
    return Stroke(Mark(id, "page", xy, w, p, pen), rgb, opacity)


def image(*strokes):
    return np.frombuffer(render(strokes), np.uint8).reshape(720, 960, 3)


class BrushTests(unittest.TestCase):
    def test_immutable_normalized_input(self):
        self.assertEqual(BRUSH_VERSION, 1)
        color = [10, 40, 255]
        stroke = line(rgb=color)
        color[0] = 90
        self.assertEqual(stroke.rgb, (10, 40, 255))
        self.assertIs(type(stroke.opacity), float)
        with self.assertRaises(FrozenInstanceError):
            stroke.opacity = .5
        for bad in [None, (1, 2), (1, 2, 3, 4), (True, 1, 2), (0, 0, 256), (-1, 2, 3), (1., 2, 3)]:
            with self.assertRaises(ValueError):
                line(rgb=bad)
        for bad in [True, -1, 1.01, float("nan"), float("inf"), "1"]:
            with self.assertRaises(ValueError):
                line(opacity=bad)
        with self.assertRaises(ValueError):
            Stroke(None, (1, 2, 3))
        with self.assertRaises(ValueError):
            render([line("hb")])

    def test_limits_and_blank_paper(self):
        blank = render([])
        self.assertIsInstance(blank, bytes)
        self.assertEqual(blank, b"\xff" * (960 * 720 * 3))
        with self.assertRaises(ValueError):
            render([line(), line("side")])
        with self.assertRaises(ValueError):
            render([line().mark])
        transparent = [line(id=str(i), opacity=0) for i in range(2049)]
        self.assertEqual(render(iter(transparent)), blank)
        tail = line(id="tail")
        self.assertEqual(render(iter(transparent + [tail])), render([tail]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            render(iter(transparent + [transparent[0]]))

    def test_overlap_and_lift_in_linear_light(self):
        red = line(rgb=(255, 0, 0))
        blue = line(id="b", rgb=(0, 0, 255))
        lift = line("lift", id="c", rgb=(12, 34, 56))
        self.assertEqual(image(red, blue)[90, 128].tolist(), [0, 0, 255])
        self.assertEqual(image(blue, red)[90, 128].tolist(), [255, 0, 0])
        self.assertEqual(image(red, replace(blue, opacity=.5))[90, 128].tolist(), [187, 0, 188])
        self.assertEqual(image(red, replace(lift, opacity=.5))[90, 128].tolist(), [255, 188, 188])
        self.assertEqual(image(red, lift)[90, 128].tolist(), [255] * 3)

    def test_retrace_does_not_build_up_pigment(self):
        for pen in ("ink", "side", "dry", "lift"):
            with self.subTest(pen=pen):
                base = [line(id="base", w=12)] if pen == "lift" else []
                stroke = line(pen, opacity=.55)
                trace = replace(stroke.mark, xy=stroke.mark.xy + (20, 45))
                once = render([*base, stroke])
                twice = render([*base, stroke, replace(stroke, mark=replace(stroke.mark, id="b"))])
                self.assertTrue(once == render([*base, replace(stroke, mark=trace)]))
                self.assertTrue(once != twice)

    def test_brush_shapes_pressure_and_repeatability(self):
        ink, side, dry = (image(line(pen)) for pen in ("ink", "side", "dry"))
        self.assertGreater((ink[:, 155, 0] < 255).sum(), (side[:, 155, 0] < 255).sum())
        self.assertTrue((ink[86:94, 60:260] == 0).all())
        self.assertGreater(dry[86:94, 60:260, 0].std(), 20)
        for pen in ("ink", "side", "dry"):
            stroke = line(pen, p=(.015, 1))
            raster = image(stroke)
            self.assertGreater((255-raster[:, 235:245]).sum(), (255-raster[:, 75:85]).sum())
            self.assertTrue(render([stroke]) == render([replace(stroke, mark=replace(stroke.mark, id="z"))]))

    def test_interpolated_curve_width_and_edge_coverage(self):
        curve = line(xy=(20, 60, 80, 20, 140, 60), w=(1, 7, 1))
        pixels = image(curve)[:, :, 0]
        self.assertEqual(pixels[40, 160], 0)
        # A thin pass distinguishes the curved centerline from the chord.
        thin = image(line(xy=curve.mark.xy, w=1))[:, :, 0]
        self.assertEqual(thin[70, 100], 0)
        self.assertEqual(thin[80, 100], 255)
        self.assertGreater((pixels[:, 160] < 255).sum(), (pixels[:, 45] < 255).sum())
        self.assertTrue(((pixels > 0) & (pixels < 255)).any())

    def test_long_diagonal_hits_both_corners_and_all_strips(self):
        pixels = image(line(xy=(0, 0, 480, 360), w=2))[:, :, 0]
        self.assertEqual(pixels[0, 0], 0)
        self.assertEqual(pixels[-1, -1], 0)
        self.assertEqual(pixels[-1, 0], 255)
        self.assertEqual(pixels[0, -1], 255)
        self.assertTrue((pixels.min(axis=1) == 0).all())
