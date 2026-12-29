"""Single-sheet wash contacts and transient previews, below the gesture layer."""
from contextlib import closing
import os
import unittest
from unittest.mock import patch

import numpy as np

from tinghua.atelier.opencl import Program
from tinghua.atelier.wash.stock import Stock


def line(start, end, tool=4):
    points = np.linspace(start, end, 33, dtype=np.float32)
    xy = np.column_stack((points[:-1], points[1:]))
    sides = np.full_like(xy, [4, 6, 4, 6])
    pressure = np.full_like(xy, [.75, .84, tool, 1])
    if tool == 14:
        pressure[1:, 3] += np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)[:-1])
    return xy, sides, pressure


class StockBoundaryTests(unittest.TestCase):
    def test_requires_pixel_dimensions_and_gpu(self):
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            for size in ((0, 5), (9, -1), (1.5, 7), (True, 5)):
                with self.assertRaisesRegex(ValueError, 'dimensions'):
                    Stock(*size)
            with self.assertRaisesRegex(ValueError, 'OpenCL GPU'):
                Stock(16, 8)


@unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires atelier OpenCL GPU')
class StockTests(unittest.TestCase):
    size = (337, 187)

    def setUp(self):
        self.sheet = self.enterContext(closing(Stock(*self.size)))
        self.base = (*line((23, 40), (105, 64)), 0x21538A, .8, .219)
        self.left = (*line((48, 60), (76, 27)), 0xB95237, 1.3, .94)
        self.right = (*line((253, 148), (309, 81), 14), 0x2D7247, .91, .54)

    def render(self, *commands):
        with closing(Stock(*self.size)) as sheet:
            for command in commands:
                sheet.paint(*command)
            return sheet.rgb()

    def test_paper_and_clipped_edges(self):
        width, height = self.size
        blank = self.sheet.rgb()
        self.assertIs(type(blank), bytes)
        self.assertEqual(len(blank), width * height * 3)
        paper = np.frombuffer(blank, 'u1').reshape(height, width, 3)
        self.assertGreater(paper[..., 0].std(), 1)
        self.assertGreater(paper[..., 0].mean(), paper[..., 2].mean())
        for start, end, edge in (((-12, 40), (19, 40), (40, 0)),
                                 ((width + 12, 42), (width - 19, 42), (42, -1)),
                                 ((51, -12), (51, 19), (0, 51)),
                                 ((52, height + 12), (52, height - 19), (-1, 52))):
            with self.subTest(edge=edge):
                self.sheet.paint(*line(start, end), 0x004084, 1., .32, commit=False)
                image = np.frombuffer(self.sheet.rgb(), 'u1').reshape(paper.shape)
                self.assertLess(image[edge][0], image[edge][2])
                np.testing.assert_array_equal(image[60:120, 90:240], paper[60:120, 90:240])

    def test_replacing_and_committing_previews(self):
        self.sheet.paint(*self.base)
        base = self.sheet.rgb()
        for command in (self.left, self.left, self.right, self.left):
            self.sheet.paint(*command, commit=False)
            expected = self.render(self.base, command)
            self.assertNotEqual(expected, base)
            self.assertEqual(self.sheet.rgb(), expected)
            self.assertEqual(self.sheet.rgb(), expected)
        self.sheet.paint(*self.right)
        self.assertEqual(self.sheet.rgb(), self.render(self.base, self.right))

    def test_empty_or_off_sheet_contact_discards_preview(self):
        self.sheet.paint(*self.base)
        base = self.sheet.rgb()
        empty = np.empty((0, 4), np.float32)
        for contact, commit in (((empty, empty, empty), False),
                                (line((-600, 10), (-500, 10)), True),
                                (line((1400, 99), (1450, 80)), False),
                                (line((18, -900), (18, -850)), False),
                                (line((32, 900), (32, 950)), True)):
            self.sheet.paint(*self.left, commit=False)
            self.sheet.paint(*contact, 0, 1, 1, commit=commit)
            self.assertEqual(self.sheet.rgb(), base)

    def test_preview_does_not_wet_the_paper(self):
        water_only = (*self.left[:3], 0, 0., 1.)
        self.sheet.paint(*water_only, commit=False)
        self.sheet.paint(*self.left)
        self.assertEqual(self.sheet.rgb(), self.render(self.left))
        self.assertNotEqual(self.sheet.rgb(), self.render(water_only, self.left))

    def test_quantized_load_and_spread(self):
        args = self.left[:4]
        for depth, water, rounded_depth, rounded_water in ((.6245, .0004, .624, 0),
                                                           (.6255, .3195, .626, .32),
                                                           (.6255, .8595, .626, .86)):
            self.sheet.paint(*args, depth, water, commit=False)
            self.assertEqual(self.sheet.rgb(), self.render((*args, rounded_depth, rounded_water)))
        for low, high in ((0, .319), (.319, .32), (.859, .86)):
            self.assertNotEqual(self.render((*args, 1., low)), self.render((*args, 1., high)))

    def test_continuous_deposits_do_not_read_back_or_split_a_wash(self):
        commands = (self.base, self.left, self.right, self.left)
        expected = self.render(*commands)
        with patch('tinghua.atelier.wash.stock._CAPACITY', 7), patch.object(
                Program, 'get', side_effect=AssertionError('unexpected readback')):
            for command in commands:
                self.assertIsNone(self.sheet.paint(*command))
        self.assertEqual(self.sheet.rgb(), expected)

    def test_malformed_input_and_close(self):
        xy, sides, pressure, rgb, depth, water = self.base
        for bad in (sides[:, :3], sides[:-1], sides.astype('d'), np.full_like(sides, np.nan)):
            with self.assertRaises(ValueError):
                self.sheet.paint(xy, bad, pressure, rgb, depth, water)
        with self.assertRaises(ValueError):
            self.sheet.paint(xy, sides, pressure, 0x1000000, depth, water)
        self.sheet.close()
        self.sheet.close()
        with self.assertRaises(RuntimeError):
            self.sheet.paint(*self.left)
        with self.assertRaises(RuntimeError):
            self.sheet.rgb()


if __name__ == '__main__':
    unittest.main()
