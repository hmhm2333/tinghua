"""Local, dry nib deposition. No pigment, page history or reference image."""
import unittest
from unittest.mock import patch

import numpy as np

from tinghua import _opencl, bristle
from tinghua.brush import Stroke
from tinghua.model import Canvas


def stroke(c, xy, width=6, pressure=.72, pen="dry", opacity=.5, name="test"):
    return Stroke(c.mark(name, "probe", xy, width, pressure, pen), (40, 21, 18), opacity)


def plane(c, mark, load=1, end=1, relief=None, engine=None):
    if relief is None:
        relief = np.zeros(c.pixels[::-1], np.int16)
    y, x, mass = bristle.deposit(mark, c, relief, load, end, engine)
    if mass.dtype != np.uint32 or not mass.flags.c_contiguous:
        raise AssertionError("expected contiguous Q16 mass")
    if mass.shape != (y.stop-y.start, x.stop-x.start):
        raise AssertionError("mass does not match global slices")
    field = np.zeros(c.pixels[::-1], np.uint32)
    field[y, x] = mass
    return field


class ContactTest(unittest.TestCase):
    def setUp(self):
        self.c = Canvas(96, 48, paper="xuan")
        self.line = [10,24,86,24]

    def test_control_density_is_not_a_second_pass(self):
        c = self.c
        a = plane(c, stroke(c, self.line))
        b = plane(c, stroke(c, [10,24,26,24,70,24,86,24], opacity=0, name="dense"))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(a.max(), 65536)
        interior = np.s_[44:52, 48:144]
        twice = plane(c, stroke(c, [10,24,86,24,10,24]))
        triple = plane(c, stroke(c, [10,24,86,24,10,24,86,24]))
        self.assertGreater(twice[interior].sum(), 1.45*a[interior].sum())
        self.assertGreater(triple[interior].sum(), 1.25*twice[interior].sum())

    def test_lean_reverses_with_the_direction(self):
        c = self.c
        a = plane(c, stroke(c, self.line))
        b = plane(c, stroke(c, [86,24,10,24]))
        # In screen coordinates a left-to-right stroke has a wider lower edge.
        self.assertGreater(a[59:64,50:140].sum(), 2*a[32:37,50:140].sum())
        self.assertGreater(b[32:37,50:140].sum(), 2*b[59:64,50:140].sum())

    def test_load_pressure_and_signed_relief(self):
        c = self.c
        s = stroke(c, self.line, pressure=.46)
        zero = plane(c, s, 0, 0)
        self.assertFalse(zero.any())
        flat = plane(c, s)
        self.assertGreater(flat.sum(), plane(c, stroke(c, self.line, pressure=.2)).sum())
        decreasing = plane(c, s, 1, 0)
        increasing = plane(c, s, 0, 1)
        self.assertGreater(decreasing[:,:64].sum(), 2*increasing[:,:64].sum())
        self.assertGreater(increasing[:,128:].sum(), 2*decreasing[:,128:].sum())
        slope = np.linspace(-1024,1024,c.pixels[0]).astype(np.int16)
        h = np.broadcast_to(slope, flat.shape).copy()
        a, b = plane(c, s, relief=h), plane(c, s, relief=-h)
        self.assertLess(a[:,:64].sum(), b[:,:64].sum())
        self.assertGreater(a[:,128:].sum(), b[:,128:].sum())

    def test_split_follows_a_turn_and_cuts_uneven_channels(self):
        c = self.c
        path = [12,32,40,16,73,26,59,40]
        a = plane(c, stroke(c, path))
        b = plane(c, stroke(c, path, pen="split"))
        self.assertGreater(np.count_nonzero(b < .65*a), 100)
        self.assertGreater(np.count_nonzero(b > 1.1*a), 100)
        self.assertTrue(b[74:84,108:125].any())

    def test_density_scale_and_hairlines(self):
        for width in (.1, 6):
            totals = []
            for scale in (1,2,4):
                c = Canvas(96,48,(96*scale,48*scale),"xuan")
                a = plane(c, stroke(c, self.line, width))
                totals.append(a.sum()/scale**2)
            self.assertGreater(min(totals), 0)
            self.assertLess(max(totals), 1.1*min(totals))

    def test_centered_fit_anchors_paper_in_design_space(self):
        c = self.c
        padded = Canvas(96, 48, (212, 96), "xuan")
        path = [16,20,48,33,81,14]
        a = plane(c, stroke(c, path))
        b = plane(padded, stroke(padded, path))
        np.testing.assert_array_equal(a, b[:,10:202])

    def test_invalid_relief_and_pen_do_not_enter_device_code(self):
        c = self.c
        s = stroke(c, self.line)
        with self.assertRaises(ValueError):
            plane(c, s, relief=np.zeros((48,96), np.int16))
        with self.assertRaises(ValueError):
            plane(c, stroke(c, self.line, pen="ink"))
        with self.assertRaises(ValueError):
            plane(c, s, end=-.01)

    def test_gpu_agrees_on_clipped_curves_thin_lines_and_returns(self):
        engine, reason = _opencl.select()
        if engine is None:
            self.skipTest(reason)
        rng = np.random.default_rng(405)
        with patch.object(bristle, "_integrate", wraps=bristle._integrate) as reference:
            for size, pen, path, width in (
                ((192,96),"dry",[0,0,50,24,95,47,50,24],[1,9,6,.1]),
                ((201,108),"split",[7,21,33,12,26,23,56,35], [4,6,2]),
                ((96,48),"dry",self.line,.1),
                ((48,24),"split",[12,32,12.5,31,13,32],1.5),
            ):
                c = Canvas(96,48,size,"xuan")
                h = rng.integers(-2600,2600,c.pixels[::-1],np.int16)
                m = stroke(c,path,width,[.31,.9,.58,.17],pen)
                expected = plane(c,m,.96,.57,h)
                reference.reset_mock()
                actual = plane(c,m,.96,.57,h,engine)
                reference.assert_not_called()
                np.testing.assert_array_equal(actual,expected)
                self.assertTrue(actual.any())


if __name__ == "__main__":
    unittest.main()
