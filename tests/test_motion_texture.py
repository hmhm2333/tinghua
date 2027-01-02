import os
import unittest

import numpy as np

from tinghua.motion import SourceTake, StrokeMotion
from tinghua.motion.texture import transport
from tinghua.painting import Painting
from tinghua.topology import NeedsDrawing


def sheet(spine, child, width=1.):
    p = Painting("graphite", 128, 96)
    p.stroke("hb", None, spine, 2., .7, owner="plant", id="stem")
    p.stroke("hb", None, child, width, .6, owner="ink", id="glint")
    return p


class TextureTests(unittest.TestCase):
    def setUp(self):
        self.keys = {
            5: sheet([20, 30, 40, 30], [24, 32, 36, 32]),
            9: sheet([30, 20, 30, 40], [28, 24, 28, 36], 2.),
        }
        self.parents = {"glint": "stem"}

    def test_material_coordinates_rotate_with_the_carrier(self):
        take = SourceTake(self.keys, sections={"stem": 4})
        original = take.points.copy()
        bound = take.decorate(self.parents)
        uv = [[.2, .5], [.8, .5]]
        expected = take.surface("stem").trace(uv)
        np.testing.assert_allclose(bound.points[:, 2:], expected)
        np.testing.assert_allclose(bound.charts["glint"][0, :, :2], uv)
        self.assertGreater(np.linalg.norm(expected[2]-original[2, 2:]), .1)
        np.testing.assert_array_equal(bound.points[:, :2], original[:, :2])
        np.testing.assert_array_equal(take.points, original)
        self.assertEqual(bound.draw(5).actions, self.keys[5].actions)
        self.assertEqual(bound.draw(9).actions, self.keys[9].actions)
        self.assertEqual(bound.draw(7).actions[1]["w"], take.draw(7).actions[1]["w"])
        with self.assertRaises(IndexError):
            bound.draw(4)

    def test_only_keyed_decoration_observations_affect_output(self):
        take = SourceTake(self.keys, sections={"stem": 4})
        left = take.decorate(self.parents)
        take.points[1:-1, 2:] = 0.
        right = take.decorate(self.parents)
        np.testing.assert_array_equal(left.points, right.points)

    def test_section_changes_move_the_pigment_not_the_carrier(self):
        take = SourceTake(self.keys, sections={"stem": 4})
        before = take.decorate(self.parents)
        take.spans[2, :2] = 2
        after = take.decorate(self.parents)
        np.testing.assert_array_equal(before.points[:, :2], after.points[:, :2])
        amount = np.linalg.norm(before.points[2, 2:]-after.points[2, 2:], axis=-1)
        np.testing.assert_allclose(amount, 1)
        np.testing.assert_array_equal(before.points[[0,-1]], after.points[[0,-1]])

    def test_curved_strip_and_local_overhang(self):
        a = sheet([20, 20, 30, 20, 40, 30], [18, 22, 25, 22, 38, 31])
        take = SourceTake({0:a, 3:a, 8:a}, sections={"stem": 3})
        out = take.decorate(self.parents)
        np.testing.assert_allclose(out.points, take.points)
        self.assertAlmostEqual(out.charts["glint"][0, 0, 2], -2)
        self.assertAlmostEqual(out.charts["glint"][0, 1, 2], 0)

    def test_reject_missing_and_nested_pens(self):
        take = SourceTake(self.keys)
        with self.assertRaises(NeedsDrawing):
            take.decorate({"glint":"missing"})
        with self.assertRaises(ValueError):
            take.decorate({"glint":"stem", "stem":"glint"})
        with self.assertRaises(ValueError):
            transport(take.points, take.spans, take.offsets, take.ids, [0, 3], self.parents)

    @unittest.skipUnless(os.environ.get("TINGHUA_DEVICE") == "gpu", "explicit OpenCL test")
    def test_opencl_and_repaired_strip(self):
        a = sheet([25, 25, 29, 25, 29, 29], [25, 23, 30, 24, 31, 29])
        args = dict(drawings={2:a, 5:a}, sections={"stem":6})
        fixed = SourceTake(**args, motion=StrokeMotion(device="gpu"))
        raw = SourceTake(**args, motion=StrokeMotion(repair=False))
        gpu = fixed.decorate(self.parents, device="gpu")
        cpu = fixed.decorate(self.parents)
        np.testing.assert_allclose(gpu.points, cpu.points, rtol=0, atol=1.e-9)
        self.assertGreater(np.max(abs(gpu.points-raw.decorate(self.parents).points)), .1)
        self.assertEqual(gpu.draw(2).actions, a.actions)
