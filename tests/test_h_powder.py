"""Graphite recipe 2. Compare material state as well as the photographed RGB."""
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

from tinghua import powder, _opencl
from tinghua.brush import Stroke
from tinghua.model import Canvas


def marks(c, rows):
    return [({"kind": "paint"}, Stroke(c.mark("s"+str(i), "test", xy, w, p, pen),
                                      (41, 33, 18), opacity, angle=(.3, -.1)))
            for i, (pen, xy, w, p, opacity) in enumerate(rows)]


BASE = ("side", [6, 24, 54, 24], 6, .8, 1)
RUB = ("rub", [10, 24, 52, 24], 4, 1, 1)
LINE = ("hb", [16, 18, 16, 30], 1.4, .91, 1)


def lift(length, pressure=1):
    return ("lift", [30-length/2, 24, 30+length/2, 24], 2, pressure, 1)


def sample(c):
    rows = [BASE, LINE, ("coal", [0, 0, 6, 12, 42, 25], [4, 2, 3], [.1, .9], .6),
            ("dry", [4, 25, 24, 21, 55, 20], 4, .88, 1), lift(.5), lift(4), RUB,
            ("ink", [1, 25, 44, 31], 2, .62, 1)]
    return marks(c, rows)


class PowderTests(unittest.TestCase):
    def setUp(self):
        self.c = Canvas(60, 48, paper="graphite")
        mode = patch.dict(os.environ, TINGHUA_DEVICE="cpu")
        mode.start()
        self.addCleanup(mode.stop)

    def material(self, *rows):
        return powder._material([s for _, s in marks(self.c, rows)], self.c, None)[0]

    def test_local_travel_on_two_rasters(self):
        for scale in (1, 2):
            self.c = Canvas(60, 48, (60*scale, 48*scale), paper="graphite")
            y, x = 24*scale, 30*scale
            def core(*rows):
                return self.material(BASE, *rows)[y-scale:y+scale, x-scale:x+scale, 0].sum()
            start = core()
            ratios = [1-core(lift(length))/start for length in (.5, 1, 2, 4)]
            self.assertTrue(0 < ratios[0] < .5)
            self.assertTrue(np.all(np.diff(ratios) > 0))
            self.assertGreater(ratios[-1], .75)
            self.assertGreater(core(lift(2, .45)), core(lift(2)))
            self.assertGreater(core(lift(2), BASE), core(lift(2)))

    def test_subdivision_and_return_pass(self):
        def erase(path):
            return self.material(BASE, ("lift", path, 2, 1, 1))
        once = erase([29, 24, 31, 24])
        split = erase([29, 24, 30, 24, 31, 24])
        twice = erase([29, 24, 31, 24, 29, 24])
        longer = erase([29, 24, 31, 24, 55, 24])
        np.testing.assert_array_equal(once, split)
        self.assertLess(twice[48, 60, 0], once[48, 60, 0])
        np.testing.assert_array_equal(longer[:, :56], once[:, :56])

    def test_rub_transports_all_moments_and_affects_recoat(self):
        before, after = self.material(LINE), self.material(LINE, RUB)
        np.testing.assert_allclose(before.sum((0,1), dtype=float),
                                   after.sum((0,1), dtype=float), rtol=1e-6)
        self.assertGreater(np.count_nonzero(after[..., 0]), np.count_nonzero(before[..., 0]))
        self.assertGreaterEqual(after.min(), 0)
        np.testing.assert_array_equal(before[:35], after[:35])
        self.assertFalse(np.array_equal(self.material(LINE, RUB, LINE), self.material(LINE, LINE)))
        np.testing.assert_array_equal(before, self.material(LINE, (*RUB[:-1], 0)))

    def test_grain_and_transparency(self):
        field = self.material(("hb", [10, 24, 50, 24], 4, .4, 1))
        self.assertGreater(field[48, 30:90, 0].std(), .01)
        blank, info = powder.render([], self.c)
        self.assertEqual(info["mass"], 0.)
        self.assertEqual(blank, powder.render(marks(self.c, [RUB, lift(2)]), self.c)[0])
        self.assertEqual(0., self.material((*BASE[:-1], 0)).sum())
        with self.assertRaises(ValueError):
            powder.render([({"kind": "dip"}, None)], self.c)

    def test_no_device_vs_build_failure(self):
        with patch.object(_opencl, "_probe", return_value=(None, "no GPU")):
            os.environ["TINGHUA_DEVICE"] = "gpu"
            with self.assertRaises(_opencl.Unavailable):
                powder.render(sample(self.c), self.c)
            os.environ["TINGHUA_DEVICE"] = "auto"
            self.assertEqual(powder.render(sample(self.c), self.c)[1]["backend"], "cpu")
        with patch.object(_opencl, "select", return_value=(object(), None)), \
             patch.object(powder, "_kernel", side_effect=RuntimeError("compile failed")):
            with self.assertRaisesRegex(RuntimeError, "compile failed"):
                powder.render(sample(self.c), self.c)

    def test_real_gpu_replay(self):
        pairs = sample(self.c)
        reference, cpu = powder.render(pairs, self.c)
        os.environ["TINGHUA_DEVICE"] = "gpu"
        try:
            _opencl.select()
        except _opencl.Unavailable as exc:
            self.skipTest(str(exc))
        actual, gpu = powder.render(pairs, self.c)
        self.assertEqual(gpu["backend"], "gpu")
        self.assertEqual(gpu["material_passes"], 3)
        self.assertEqual(reference, actual)
        self.assertEqual(cpu["state_sha256"], gpu["state_sha256"])
        json.dumps(gpu, allow_nan=False)
        with patch.object(powder._kernel(), "run", side_effect=RuntimeError("dispatch failed")):
            with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
                powder.render(pairs, self.c)
        self.assertEqual(powder.render(pairs, self.c), (actual, gpu))
