"""Analytic xuan patches independent of the stock and contact generators."""
from contextlib import ExitStack
from math import exp, log
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua import _opencl, deposition
from tinghua.model import Canvas

PAPER = (247, 242, 228)
INK = (135, 23, 19)
ALL = slice(None)
MAX = 2**32 - 1


def reference(base, color, exposure):
    """Double precision sRGB oracle, without the engine's tables."""
    def decode(v):
        x = v / 255
        return x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4

    def encode(v):
        y = 12.92*v if v <= .0031308 else 1.055*v**(1/2.4)-.055
        return round(255*y)

    t = exp(-exposure)
    return tuple(encode(decode(a)*t + decode(b)*(1-t)) for a, b in zip(base, color))


def snapshot(page, clock=0, margins=(0, 0)):
    raw, water = page.finish(clock, margins)
    return np.frombuffer(raw, np.uint8).reshape(*water.shape, 3), water


class DepositionTests(TestCase):
    def page(self, w, h=1, paper=PAPER, absorb=4096, engine=None):
        canvas = Canvas(w, h, (w, h), 'xuan')
        rgb = np.full((h, w, 3), paper, np.uint8)
        uptake = np.full((h, w), absorb, np.uint16)
        return deposition.Page(self.enterContext(ExitStack()), canvas, rgb, uptake, engine)

    def gpu(self):
        engine, reason = _opencl.select()
        if engine is None:
            self.skipTest(reason)
        return engine

    def test_unbounded_mass_staircase_and_linear_light(self):
        masses = np.array([[0, 1, 16384, 32768, 65536, 131072, 262144,
                            670695, 2**31, MAX]], np.uint32)
        p = self.page(masses.size, 2)
        for y, pen in enumerate(('dry', 'split')):
            p.paint(slice(y, y+1), ALL, masses, INK, .49, pen, 0)
        rgb, wet = snapshot(p)
        expected = [reference(PAPER, INK, int(m)*.49/65536) for m in masses[0]]
        np.testing.assert_allclose(rgb[0], expected, atol=1)
        np.testing.assert_array_equal(rgb[0], rgb[1])
        self.assertTrue(np.all(np.diff(rgb[0, 3:8, 1].astype(int)) < 0))
        self.assertFalse(wet.any())
        self.assertEqual(p.kernels, 0)
        p = self.page(1, paper=(255, 255, 255))
        p.paint(ALL, ALL, np.array([[65536]], np.uint32), (0, 0, 0), log(2), 'dry', 0)
        self.assertEqual(p.finish(0, (0, 0))[0], bytes([188]*3))

    def test_repeated_contact_and_no_extra_dry_response(self):
        p = self.page(3, 2, absorb=[1516, 4096, 7373])
        p.water((0, 0, 1, 2), 140, 0)
        m = np.full((1, 3), 65536, np.uint32)
        for tick in (0, 24):
            p.paint(slice(0, 1), ALL, m, INK, .61, 'dry', tick)
        p.paint(slice(1, 2), ALL, m*2, INK, .61, 'split', 24)
        rgb, wet = snapshot(p, 48)
        np.testing.assert_allclose(rgb[0], rgb[1], atol=1)
        np.testing.assert_array_equal(rgb[:, 0], rgb[:, 2])
        np.testing.assert_array_equal(wet, [[92, 0, 0], [92, 0, 0]])

    def test_water_is_local_and_previous_wash_changes_next_mark(self):
        p = self.page(4)
        m = np.full((1, 1), 65536, np.uint32)
        p.paint(ALL, slice(0, 1), m, PAPER, 1., 'wash', 0)
        p.water((1, 0, 2, 1), 222, 0)
        p.water((3, 0, 4, 1), 255, 0)
        p.water((3, 0, 4, 1), 200, 1)
        rgb, wet = snapshot(p, 24)
        self.assertEqual(rgb.tobytes(), bytes(PAPER)*4)
        np.testing.assert_array_equal(wet, [[198, 198, 0, 232]])
        p.paint(ALL, ALL, np.full((1, 4), 65536, np.uint32), INK, 1., 'ink', 24)
        rgb, wet = snapshot(p, 48)
        np.testing.assert_array_equal(rgb[0, 0], rgb[0, 1])
        self.assertGreater(rgb[0, 0, 1], rgb[0, 2, 1])
        np.testing.assert_array_equal(wet, [[231, 231, 38, 231]])
        self.assertFalse(snapshot(p, 24+255)[1].any())

    def test_absorption_acts_on_wet_pens_and_dried_paper(self):
        p = self.page(3, 3, absorb=[1516, 4096, 7373])
        p.water((0, 0, 2, 3), 255, 0)
        m = np.full((1, 3), 65536, np.uint32)
        for i, pen in enumerate(('ink', 'side', 'wash')):
            p.paint(slice(i, i+1), ALL, m, INK, 1., pen, 255)
        rgb, wet = snapshot(p, 255)
        self.assertTrue(np.all(np.diff(rgb[:, :, 1].astype(int), axis=1) < 0))
        self.assertLess(rgb[2, 2, 1], rgb[0, 2, 1])
        np.testing.assert_array_equal(wet, [[62]*3, [66]*3, [222]*3])
        for row in rgb:
            np.testing.assert_allclose(row[1], reference(PAPER, INK, 1), atol=1)

    def test_lift_restores_original_pixel_and_removes_water(self):
        paper = np.array([[[11, 15, 239], [230, 110, 97], [215, 232, 251]]], np.uint8)
        p = self.page(3, paper=paper)
        p.water((0, 0, 3, 1), 200, 0)
        p.paint(ALL, ALL, np.full((1, 3), MAX, np.uint32), (0, 0, 0), 100., 'dry', 0)
        p.paint(ALL, ALL, np.array([[0, 65536, MAX]], np.uint32),
                (0, 255, 0), log(2), 'lift', 0)
        rgb, wet = snapshot(p)
        np.testing.assert_array_equal(rgb[0, 0], [0]*3)
        np.testing.assert_allclose(rgb[0, 1], reference((0, 0, 0), paper[0, 1], log(2)), atol=1)
        np.testing.assert_array_equal(rgb[0, 2], paper[0, 2])
        np.testing.assert_array_equal(wet, [[200, 100, 0]])

    def test_invalid_patches_and_noops(self):
        p = self.page(2)
        mass = np.full((1, 2), MAX, np.uint32)
        for bad in (mass.astype(np.int32), mass[:, :1], mass[:, ::-1]):
            with self.assertRaises(ValueError):
                p.paint(ALL, ALL, bad, INK, 1., 'dry', 0)
        for d in (-1., float('nan'), 101.):
            with self.assertRaises(ValueError):
                p.paint(ALL, ALL, mass, INK, d, 'dry', 0)
        with self.assertRaises(ValueError):
            p.water((0, 0, 3, 1), 25, 0)
        p.paint(ALL, ALL, mass, INK, 0., 'wash', 0)
        p.paint(ALL, ALL, mass*0, INK, 100., 'wash', 0)
        self.assertEqual(p.finish(0, (0, 0))[0], bytes(PAPER)*2)
        self.assertFalse(snapshot(p)[1].any())

    def test_gpu_random_prefixes_extremes_and_margins(self):
        engine = self.gpu()
        rng = np.random.default_rng(4902)
        h, w = 151, 89
        rgb = rng.integers(0, 256, (h, w, 3), np.uint8)
        absorb = rng.integers(1516, 7374, (h, w), np.uint16)
        pages = [self.page(w, h, rgb, absorb, e) for e in (None, engine)]
        for p in pages:
            p.water((16, 0, w-1, h), 223, 0)
        for i, pen in enumerate(('ink', 'wash', 'side', 'dry', 'split', 'lift')*3):
            area = np.s_[1:h-1, 2:w]
            mass = rng.integers(0, 800000, (h-2, w-2), np.uint32)
            mass[:, :6] = [0, 1, 65536, 65537, 2**31, MAX]
            depth = (.1493, .5, 2.64, 1./65536, 100., .7937, .000001)[i % 7]
            color = tuple(map(int, rng.integers(0, 256, 3)))
            clock = i*24
            for p in pages:
                p.paint(*area, mass, color, depth, pen, clock)
            a, b = [snapshot(p, clock+24, (1, 2)) for p in pages]
            for ref, got in zip(a, b):
                np.testing.assert_array_equal(ref, got)
            self.assertTrue((b[0][:2] == 255).all())
            self.assertFalse(b[1][:, -1].any())
            self.assertTrue(b[1].flags.c_contiguous)
            self.assertEqual(b[1].dtype, np.uint8)
        self.assertEqual(pages[1].kernels, 2+2*18)

    def test_gpu_residency_readback_and_overflow(self):
        engine = self.gpu()
        p = self.page(2, engine=engine)
        e = p.engine
        m = np.array([[MAX, MAX]], np.uint32)
        with patch.object(e, 'read', wraps=e.read) as read:
            p.water((0, 0, 2, 1), 255, 0)
            p.paint(ALL, ALL, m, INK, 1./65536, 'dry', 0)
            p.paint(ALL, slice(1, 2), m[:, 1:], (255,)*3, 100., 'wash', 0)
            read.assert_not_called()
            rgb, wet = snapshot(p)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(read.call_args.args[4], 4*2+4)
        np.testing.assert_allclose(rgb[0, 0], reference(PAPER, INK, MAX/2**32), atol=1)
        np.testing.assert_array_equal(rgb[0, 1], [255]*3)
        np.testing.assert_array_equal(wet, [[255, 255]])
        with patch.object(e, 'read', return_value=-5):
            with self.assertRaisesRegex(RuntimeError, 'OpenCL error -5'):
                snapshot(p)
        with patch.object(e, 'read', return_value=0):
            with self.assertRaisesRegex(RuntimeError, 'invalid deposition readback'):
                snapshot(p)
