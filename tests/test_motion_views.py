import os
import unittest

import numpy as np

from tinghua.brush import Stroke
from tinghua.model import Canvas, Mark
from tinghua.motion import layer_plan, route_views, section_distance, split_strokes, visibility
from tinghua.motion.bypass import bypass
from tinghua.motion.multiview import projections
from tinghua.topology import NeedsDrawing


class ViewTests(unittest.TestCase):
    device = "cpu"

    def test_evidence(self):
        keys = {0: [[0, 0]], 4: [[4, 0]]}
        for witness in ({}, {2: [[2, 20]]}):
            plan = route_views(keys, witness, tolerance=1, device=self.device)
            self.assertIsNotNone(plan.decisions[0].request)
            self.assertTrue(np.isnan(plan.xy[1:4]).all())
            with self.assertRaises(NeedsDrawing):
                plan.require()
        good = route_views(keys, {2: [[2, 0]]}, tolerance=1, device=self.device)
        self.assertEqual(good.decisions[0].method, "local")
        np.testing.assert_array_equal(good.require()[:, 0, 0], np.arange(5))
        veto = route_views(keys, {2: [[2, 0]]}, tolerance=1, device=self.device,
                           review={3: [[3, 5]]})
        self.assertIn("review", veto.decisions[0].request.reason)
        with self.assertRaises(ValueError):
            route_views(keys, {2: [[2, 0]]}, tolerance=1, review={2: [[2, 0]]})

    def test_order_and_lock(self):
        keys = {0: [[1, 0]], 4: [[1, 0]], 8: [[1, 0]]}
        other = np.zeros((9, 1, 1, 2))

        def offers(target, paired, observations, *, device):
            np.testing.assert_array_equal(target, [keys[0], keys[8]])
            track = np.zeros((9, 1, 2))
            track[2, 0, 0] = 4
            return {"simple": track, "extra": track*1.01}

        options = dict(tolerance=1, others=other, provider=offers, device=self.device)
        checks = {2: [[3.3, 0]], 6: [[1, 0]]}
        plan = route_views(keys, checks, calibration=[0, 8], **options)
        self.assertEqual([x.method for x in plan.decisions], ["simple", "local"])
        np.testing.assert_array_equal(plan.require()[[0, 4, 8]], list(keys.values()))
        with self.assertRaises(ValueError):
            route_views(keys, checks, calibration=[0, 2], **options)

    def test_affine_and_rank(self):
        rng = np.random.default_rng(388)
        world = rng.normal(size=(24, 3, 3))
        cams = world @ rng.normal(size=(3, 8))
        a = cams[..., :2]
        b = cams[..., 2:].reshape(24, 3, 3, 2)
        def solve(device, b):
            return projections(a[:12], b[:12], b, device=device)
        x = solve(self.device, b)
        np.testing.assert_allclose(x["rank3"], solve("cpu", b)["rank3"], atol=1e-8)
        self.assertNotIn("affine", x)
        self.assertNotIn("rank3", solve(self.device, np.zeros_like(b)))
        b = rng.normal(size=b.shape)
        np.testing.assert_allclose(solve(self.device, b)["rank3"], solve("cpu", b)["rank3"], atol=1e-8)
        self.assertIn("affine", solve(self.device, b))

    def test_turn(self):
        d = np.ones((6, 2, 3))
        d[3:5, 0] = -1
        d[1:3, 1] = -1
        with self.assertRaises(NeedsDrawing):
            layer_plan(d, (1, 5)).require()
        plan = layer_plan(d, (1, 5), ordered=True, clearance=.5)
        np.testing.assert_array_equal(plan.require(), [4, 2])
        self.assertEqual(plan.popped, 0)
        # A one-sided overlap is unsafe even without an always-hidden sample.
        r = visibility(d, [3, 2])
        self.assertEqual(r.popped, 0)
        self.assertEqual(len(r.requests), 1)

    def test_patch(self):
        # A ribbon crosses a frame with a hole. Both ends are outside.
        outer = [[3, 2], [17, 2], [17, 8], [3, 8]]
        hole = [[7, 3], [7, 7], [13, 7], [13, 3]]
        src = Stroke(Mark("a", "border", (0, 5, 20, 5), (1, 3), (.1, .9)), (9, 8, 7), .5)
        low, high = split_strokes([src], [outer, hole], Canvas(), device=self.device)
        self.assertEqual((len(low), len(high)), (3, 2))
        self.assertEqual(high[0].mark.xy, (3, 5, 7, 5))
        np.testing.assert_allclose(high[0].mark.w, (1.3, 1.7))
        np.testing.assert_allclose(high[1].mark.p, (.62, .78))
        self.assertTrue(all(s.mark.owner == "border" and s.opacity == .5 for s in low+high))
        with self.assertRaises(NeedsDrawing):
            split_strokes([Stroke(src.mark, src.rgb, until=.9)], [outer], Canvas(), device=self.device)

    def test_bypass(self):
        faces = [[[(0, 0), (4, 0), (4, 3), (0, 3)]]]*10
        p = np.tile([[[2., 1.]]], (10, 1, 1))
        opts = dict(clearance=.5, bridge=p[:, 0], bridge_frames=3, bridge_clearance=.5,
                    device=self.device)
        with self.assertRaises(NeedsDrawing):
            bypass(p, faces, (3, 6), [0, -1], budget=1, **opts)
        t, offset = bypass(p, faces, (3, 6), [0, -1], budget=2, **opts)
        d = section_distance((p+offset[:, None])[:, None], faces, device=self.device)
        visibility(d, [t], clearance=.5).require()
        self.assertTrue(np.max(abs(offset)) <= 2)


@unittest.skipUnless(os.environ.get("TINGHUA_DEVICE") == "gpu", "requires fp64 OpenCL")
class GPUViews(ViewTests):
    device = "gpu"
