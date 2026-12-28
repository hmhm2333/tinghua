"""Geometry is optional. Exported contacts do not require the helper."""
from math import hypot
from unittest import TestCase

from tinghua.curves import Curve
from tinghua.model import Canvas
from tinghua.studies.techniques import expand


class PathGeometry(TestCase):
    def test_straight_axis_uses_length_not_point_index(self):
        axis = Curve([10, 20, 11, 20, 110, 20])
        self.assertAlmostEqual(axis.length, 100)
        self.assertEqual(axis.point(.5, 3), (60, 23))
        self.assertEqual(axis.track([-2, 0, 4], .25, .75, 3), [35,18,60,20,85,24])
        self.assertEqual(axis.track([4, 0, -2], .75, .25, 3), [85,24,60,20,35,18])

    def test_curve_partial_and_reversal(self):
        a = Curve([7, 51, 30, 12, 67, 80, 91, 24])
        self.assertEqual(a.point(0), (7,51))
        self.assertEqual(a.point(1), (91,24))
        self.assertAlmostEqual(hypot(*(u-v for u,v in zip(a.point(.4),a.point(.4,-2.5)))),2.5)
        xy = a.track([-1,0,2], .22, .6)
        Canvas(120, 120).mark("s", "author", xy)
        start = Curve([0,0,10,0,0,0])
        with self.assertRaisesRegex(ValueError, 'reversal'):
            start.point(.5, 1)

    def test_minimum_segment_and_endpoints(self):
        axis = Curve([5, 12, 8, 12])
        xy = axis.track(n=32)
        self.assertEqual(xy[:2], [5,12])
        self.assertEqual(xy[-2:], [8,12])
        Canvas(17, 20).mark("s", "artist", xy)
        with self.assertRaisesRegex(ValueError, 'short'):
            axis.track(0,.1,.12)
        for bad in ([], [1,2], [4,5,4,5], [2,3,4], [0,1,2,float('nan')]):
            with self.assertRaises(ValueError):
                Curve(bad)
        for args in (([],), (0,0,0), (0,-.2,1), (0,0,1,33), (True,), (0,0,1,1)):
            with self.assertRaises(ValueError):
                axis.track(*args)

    def test_independent_offsets_and_handwritten_strokes(self):
        axis = Curve([15, 40, 85, 40])
        a = axis.track([-2, 3], .2, .8, n=3)
        b = axis.track(0, 0, 1, n=2)
        self.assertEqual(a, [29, 38, 50, 40.5, 71, 43])
        self.assertEqual(b, [15, 40, 85, 40])
        marks = expand('hatch','u','m',first=[15,38,85,38], last=[15,42,85,42],count=3)
        self.assertEqual(list(marks[1].xy), b)
