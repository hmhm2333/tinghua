"""Production excerpts. See motion_samples.md for the exposure ranges."""
import itertools
import os
import unittest
from pathlib import Path

import numpy as np

from tinghua.motion import (
    DrawingRequest, IdentityError, MaterialTrack, SourceTake, Transition,
    assess_sparse, corner_check, feedback, interpolate_keys, passage_check,
    piercing_edges, reduce_keys, replaceable, route_views, visibility,
)
from tinghua.motion.texture import transport
from tinghua.motion.thickness import reconstruct
from tinghua.painting import Painting
from tinghua.topology import NeedsDrawing


class KeyTests(unittest.TestCase):
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).with_name("motion_samples.npz")) as data:
            cls.samples = dict(data)

    def test_pruning_matches_exhaustive_walk(self):
        keys = {int(r[0]): r[1:].reshape(-1, 2) for r in self.samples["walk"]}
        ref = interpolate_keys(keys)
        opts = dict(device=self.device)
        for tol in (0, 9, 21, 100):
            def subsets():
                for size in range(6):
                    for subset in itertools.combinations([10, 19, 44, 52, 57], size):
                        yield tuple(sorted((4, *subset, 31, 64)))
            def eligible(ids):
                y = interpolate_keys({i: keys[i] for i in ids})
                return np.linalg.norm(y-ref, axis=-1).max() <= tol + 1e-10
            best = next(ids for ids in subsets() if eligible(ids))
            self.assertEqual(reduce_keys(keys, tol, locked=[31], **opts), best)
            self.assertEqual(replaceable(keys, 31, tol, **opts), eligible(set(keys)-{31}))
        self.assertFalse(replaceable(keys, 4, 100, **opts))
        self.assertTrue(assess_sparse(keys, 1, **opts).requests)

    def test_local_gate_and_negative(self):
        keys = {i: [[i, y]] for i, y in [(5, 0), (7, 6), (9, 0)]}
        opts = dict(device=self.device)
        self.assertEqual(reduce_keys(keys, 10, **opts), (5, 9))
        self.assertEqual(reduce_keys(keys, 1, project=lambda p: .1*p, **opts), (5, 9))
        gate = lambda a, p: not a <= 7 < a+len(p) or p[7-a, 0, 1] > 4
        self.assertEqual(reduce_keys(keys, 10, check=gate, **opts), (5, 7, 9))
        with self.assertRaises(NeedsDrawing):
            reduce_keys(keys, 10, check=lambda a, p: False, **opts)
        with self.assertRaises(ValueError):
            reduce_keys(keys, 10, locked=[3], **opts)
        self.assertFalse(assess_sparse({5: keys[5], 9: keys[9]}, 0, **opts).requests)

    def test_sparse_interaction(self):
        def depth(p):
            a = p[:, 3, 0]*np.pi/180
            u = np.stack((np.cos(a), np.sin(a)), axis=1)
            return ((p[:, 5:7].reshape(len(p), 4)[:, 1:3]-p[:, 2])*u).sum(1)
        cues = [Transition("edge", 342, 342, depth),
                Transition("mark", 343, 343, lambda p: depth(p)-1, "ink")]
        for stage in (0, 3):
            keys = {int(r[0]): np.r_[r[1:], r[-1]].reshape(-1, 2)
                    for r in self.samples[f"reach{stage}"]}
            plan = assess_sparse(keys, 10, transitions=cues, device=self.device,
                                 project=lambda p: p[:, :3])
            tasks = feedback(plan, "front")
            if not stage:
                self.assertEqual({q.kind for q in tasks}, {"turn", "ink", "passage"})
                self.assertIn("337", next(q.reason for q in tasks if q.kind == "passage"))
                with self.assertRaises(NeedsDrawing):
                    plan.require()
            else:
                plan.require()
                self.assertFalse(tasks)
                y = plan.candidate.reshape(len(plan.candidate), -1)
                # Recheck the actual moving opening, independently of the cue.
                p = y[:, 4:6]
                a = np.deg2rad(y[:, 6])
                n = np.stack((-np.sin(a), np.cos(a)), axis=1)*11
                paths = y[:, None, 7:13].reshape(len(y), 1, 3, 2)
                gate = {"rim": np.stack([p+n, p-n], axis=1)}
                result = passage_check(paths, gate, [[("rim", 1)]], margin=7, device=self.device)
                result.require()
                self.assertEqual(int(result.events[0].time)+312, 342)
                bad = passage_check(paths, gate, [[("rim", -1)]], device=self.device)
                self.assertEqual(feedback(bad, "front")[0].kind, "passage")

    def test_views_and_switch_clearance(self):
        from tinghua.motion import layer_plan
        from tinghua.motion.multiview import projections

        # Retrospective replay only. The withheld rows are not sparse inputs.
        views = self.samples["views"]
        target = views[0]
        fixed = [0, 7, 15, 30, 32, 38, 42, 48]
        keys = {i: target[i] for i in fixed}
        checks = {i: p for i, p in enumerate(target) if i not in keys}
        plan = route_views(keys, checks, tolerance=10, calibration=fixed,
                           provider=projections, others=views[1:].transpose(1, 2, 0, 3),
                           device=self.device)
        request, = feedback(plan, "front", offset=312)
        self.assertEqual((request.first, request.last, request.kind), (327, 342, "view"))
        self.assertTrue(np.isnan(plan.xy[16:30]).all())
        self.assertIn("rank3", plan.decisions[2].scores)
        bad = layer_plan(self.samples["distance2"], (1, 4), clearance=.5)
        self.assertEqual(feedback(bad, "front", offset=318)[0].first, 319)
        good = layer_plan(self.samples["distance3"], (1, 4), clearance=.5)
        self.assertTrue((good.require() == 2).all())

    def test_handoffs(self):
        p = Painting("graphite", 128, 96)
        p.stroke("hb", None, [0, 0, 3, 3], 2., .7, owner="stem", id="s")
        q = Painting("graphite", 128, 96)
        q.stroke("hb", None, [0, 0, 3, 3], 2., .7, owner="stem", id="other")
        with self.assertRaises(IdentityError) as exc:
            SourceTake({5: p, 9: q})
        h, = feedback(exc.exception, "stem")
        self.assertEqual((h.first, h.kind), (9, "identity"))
        v = route_views({0: [[0, 0]], 4: [[4, 0]]}, {}, tolerance=1, device=self.device)
        h, = feedback(v, "side", offset=20)
        self.assertEqual((h.first, h.last, h.kind), (20, 24, "view"))
        h, = feedback(visibility(np.ones((2, 1, 1)), [1]), "top")
        self.assertEqual(h.kind, "ink")
        with self.assertRaises(ValueError):
            feedback(DrawingRequest(-1, 1, 2, "opaque"), "group")

    def test_jellyfish_rim(self):
        for name, radius in [("oil", 5.), ("print", 6.5), ("pencil", 5.2)]:
            p = self.samples[name]
            cuts = self.samples[name+"_idx"]
            ids = list(map(str, range(len(cuts)-1)))
            parents = {s: ids[0] for s in ids[1:]}
            widths = np.full(p.shape[:2], radius)
            args = p, widths, cuts, ids, [0, 2]
            y, _ = transport(*args, parents, device=self.device)
            np.testing.assert_array_equal(y[[0, 2]], p[[0, 2]])
            np.testing.assert_allclose(y[1, cuts[1]], self.samples[name+"_point"], atol=1e-7)
            self.assertGreater(abs(y-p).max(), .5)
            with self.assertRaises(NeedsDrawing):
                transport(*args, {ids[1]: "lost"}, device=self.device)

    def test_materials(self):
        for name in ("leaf", "bird", "dress", "rain-tight"):
            track = MaterialTrack(self.samples[name], name in ("dress", "rain-tight"), 30, self.device)
            tasks = feedback(corner_check(track, device=self.device), name)
            if name == "rain-tight":
                self.assertEqual(tasks[0].kind, "material")
                if self.device == "gpu":
                    self.assertTrue(len(piercing_edges(track)))
                    rebuilt = reconstruct(track).track
                    self.assertFalse(len(piercing_edges(rebuilt)))
                    self.assertFalse(feedback(corner_check(rebuilt, device="gpu"), name))
                    np.testing.assert_allclose(track.positions.mean(1), rebuilt.positions.mean(1))
            else:
                self.assertFalse(tasks)
                folded = track.positions.copy()
                folded[1, :, 2, 2] = folded[1, ::-1, 2, 2].copy()
                bad = MaterialTrack(folded, track.periodic, 30, self.device)
                self.assertTrue(feedback(corner_check(bad, device=self.device), name))


@unittest.skipUnless(os.environ.get("TINGHUA_DEVICE") == "gpu", "requires OpenCL fp64")
class GPUKeys(KeyTests):
    device = "gpu"

    def test_mixed_passes_reuse_compiled_kernels(self):
        from tinghua.motion.stroke import _kernel

        keys = {0: [[0, 0]], 2: [[2, 0]], 4: [[4, 0]]}
        track = MaterialTrack(self.samples["rain-tight"], True, 30, "gpu")
        paths = [[[[-1, 1]]], [[[5, 1]]]]
        faces = [[[[0, 0], [3, 0], [3, 2], [0, 2]]]] * 2
        gates = {"edge": [[[0, 0], [0, 2]]] * 2}

        def run():
            assess_sparse(keys, 1., device="gpu").require()
            self.assertEqual(reduce_keys(keys, 1., device="gpu"), (0, 4))
            passage_check(paths, gates, [[("edge", -1)]], faces=faces, device="gpu").require()
            self.assertTrue(feedback(corner_check(track, device="gpu"), "fold"))

        run()
        before = _kernel.cache_info()
        run()
        after = _kernel.cache_info()
        self.assertEqual(after.misses, before.misses)
        self.assertGreaterEqual(after.hits - before.hits, 5)
