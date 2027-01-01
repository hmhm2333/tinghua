import os
import unittest
from dataclasses import replace

import numpy as np

from tinghua.motion import Attachment, SourceTake, StrokeMotion
from tinghua.painting import Painting
from tinghua.topology import NeedsDrawing


def page(x=0, hook=None):
    p = Painting("graphite", 128, 96)
    for name, pts in (
        ("rim", [10+x, 20, 20+x, 20, 50+x, 20]),
        ("thread", [30+x, 25, 30+x, 35, 30+x, 45]),
        ("tip", hook or [30+x, 30, 35+x, 30]),
    ):
        p.stroke("hb", None, pts, 1, .7, owner="group", id=name)
    return p


class Motion(unittest.TestCase):
    def setUp(self):
        self.keys = {4: page(), 8: page(8), 14: page(20)}

    def test_separate_clocks_and_locks(self):
        take = SourceTake(self.keys, motion=StrokeMotion(rates={"tip": {8: 0}}))
        np.testing.assert_array_equal(take.points[[0, 4, 10]], take.input["xy"])
        self.assertAlmostEqual(take.points[2, 0, 0], 14)
        self.assertAlmostEqual(take.points[2, -1, 0], 40)
        self.assertEqual(take.draw(8).actions, self.keys[8].actions)

    def test_edge_rotation(self):
        keys = {0: page(), 2: page(hook=[30, 30, 30, 35])}
        fixed = SourceTake(keys, motion=StrokeMotion(shapes={"tip": 1}))
        a, b = fixed.points[1, -2:]
        self.assertAlmostEqual(np.linalg.norm(a-b), 5)
        np.testing.assert_allclose((a+b)/2, [31.25, 31.25])

    def test_sliding_release_and_chain(self):
        pins = (
            Attachment("tip", "thread", 0., 4, end=-1, offset=(2, 3), active=(6, 10)),
            Attachment("thread", "rim", {6: .25, 10: .75}, 10, active=(6, 10)),
        )
        take = SourceTake(self.keys, motion=StrokeMotion(attachments=pins))
        np.testing.assert_allclose(take.points[2, 3], [24, 20])
        np.testing.assert_allclose(take.points[2, -1], [26, 23])
        np.testing.assert_allclose(take.points[5, 3], [45, 20])
        np.testing.assert_allclose(take.points[2, 4], [34, 35])
        self.assertEqual(take.points[4, 3, 1], 25)
        self.assertEqual(take.points[7, 3, 1], 25)
        self.assertEqual(len(take.contacts), 8)

    def test_repair_keeps_ink_and_authored_spans(self):
        p = page(hook=[40, 30, 42, 30, 42, 32])
        args = dict(drawings={2:p, 4:p}, sections={"tip": 4})
        take = SourceTake(**args, motion=StrokeMotion())
        self.assertEqual(len(take.folds), 6)
        self.assertEqual(sum(x[-1] for x in take.folds), 2)
        self.assertTrue(np.all(take.spans[[0, 2], -3:] == 4))
        self.assertTrue(np.all(take.spans[1, -3:] < 4))
        self.assertEqual(take.draw(3).actions[-1]["w"], p.actions[-1]["w"])
        other = SourceTake(**args, motion=StrokeMotion(repair=False))
        self.assertFalse(any(x[-1] for x in other.folds))
        self.assertTrue(np.all(other.spans[:, -3:] == 4))

    def test_invalid_relationships_and_clock(self):
        a = Attachment("thread", "rim", .4, 10)
        for spec in (StrokeMotion(attachments=(a, a)),
                     StrokeMotion(attachments=(a, Attachment("rim", "thread", .3, 5))),
                     StrokeMotion(attachments=(replace(a, u=2),)),
                     StrokeMotion(rates={"thread":{7:0}}),
                     StrokeMotion(shapes={"missing":1})):
            with self.assertRaises(ValueError):
                SourceTake(self.keys, motion=spec)
        with self.assertRaises(NeedsDrawing):
            SourceTake({0:page(), 2:page(hook=[35, 30, 30, 30])}, motion=StrokeMotion())

    @unittest.skipUnless(os.environ.get("TINGHUA_DEVICE") == "gpu", "explicit GPU test")
    def test_opencl_matches_cpu(self):
        pins = (Attachment("thread", "rim", .3, 25, end=-1),)
        keys = dict(self.keys)
        keys[8] = page(8, [30, 30, 32, 33])
        spec = StrokeMotion(strength=.7, rates={"tip":{8:.5}}, attachments=pins)
        args = dict(drawings=keys, sections={"thread":30})
        cpu = SourceTake(**args, motion=spec)
        gpu = SourceTake(**args, motion=replace(spec, device="gpu"))
        np.testing.assert_allclose(gpu.points, cpu.points, rtol=0, atol=1.e-9)
        np.testing.assert_allclose(gpu.spans, cpu.spans, rtol=0, atol=1.e-9)
        self.assertEqual(len(gpu.folds), len(cpu.folds))
