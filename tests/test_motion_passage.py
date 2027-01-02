import os
import unittest

import numpy as np

from tinghua.motion import moving_crossings, paper_distance, passage_check
from tinghua.topology import NeedsDrawing


def slot(x, t=2):
    return np.array([[(x, 0), (x, 2)]]*t)


def cable(xs):
    return np.array([[[[x, 1]]] for x in xs], dtype=float)


class PassageTests(unittest.TestCase):
    device = "cpu"

    def test_order_and_clearance(self):
        gates = {"out": slot(4), "in": slot(0)}
        path = cable([-1, 5])
        route = [[("in", -1), ("out", -1)]]
        r = passage_check(path, gates, route, margin=.99, device=self.device).require()
        np.testing.assert_allclose([e.time for e in r.events], [1/6, 5/6])
        self.assertEqual(r.progress.tolist(), [[0], [2]])
        for kwargs, reason in [
            ({"margin": 1}, "rim"),
            ({"routes": [[]], "solid": ["in"]}, "wall"),
            ({"routes": [[("in", 1)]]}, "unexpected crossing"),
        ]:
            args = dict(routes=route, device=self.device)
            args.update(kwargs)
            r = passage_check(path, gates, **args)
            self.assertIn(reason, [q.reason for q in r.requests])
            with self.assertRaises(NeedsDrawing):
                r.require()

    def test_double_and_ambiguous(self):
        def moving(y):
            edge = [[[1, 0], [0, y]], [[1, 1], [-1, y-1]]]
            return moving_crossings(np.zeros((2, 1, 2)), {"port": edge}, device=self.device)
        pair = moving(.16)
        np.testing.assert_allclose([e.time for e in pair], [.2, .8])
        self.assertEqual([e.direction for e in pair], [-1, 1])
        self.assertEqual(moving(.25)[0].status, "ambiguous")
        for line, reason in [(slot(0), "ambiguous"), (slot(1)*0, "collapsed")]:
            r = passage_check(cable([-1, 0]), {"a": line}, [[]], device=self.device)
            self.assertEqual(r.requests[0].reason, reason)

    def test_deliberate_return(self):
        path = cable([-1, 2, -1])
        route = [[("port", -1), ("port", 1)]]
        r = passage_check(path, {"port": slot(0, 3)}, route, device=self.device)
        self.assertTrue(r.clear)
        r = passage_check(path, {"port": slot(0, 3)}, [route[0][:1]], device=self.device)
        self.assertEqual(r.requests[0].first, 1)

    def test_rings_and_empty_exposure(self):
        outer = np.array([[0, 0], [6, 0], [6, 6], [0, 6]])
        inner = [[2, 2], [2, 4], [4, 4], [4, 2]]
        d, empty = paper_distance([[[1, 1], [3, 3], [0, 3], [9, 5]], np.empty((0, 2))],
                                  [[outer, inner], [outer]], device=self.device)
        np.testing.assert_allclose(d, [1, -1, 0, -3])
        self.assertEqual(len(empty), 0)

    def test_ink_and_envelope(self):
        paths = np.repeat(cable([1, 1, 3]), 2, axis=2)
        paths[:, 0, 0, 1] = .1
        faces = [[[[0, 0], [4, 0], [4, 2], [0, 2]]]]*3
        ink = [[[[1, 1]]]]*3
        r = passage_check(paths, {"b": slot(2, 3)}, [[("b", -1)]], faces=faces,
                          foreground=ink, radii=.2, enclosed=[[False], [True], [False]],
                          device=self.device)
        self.assertEqual([(q.reason, q.first, q.last) for q in r.requests],
                         [("foreground before passage", 0, 1), ("insufficient clearance", 1, 1)])
        np.testing.assert_allclose(r.clearance, -.1)

    def test_bad_contract(self):
        for kw in (dict(margin=-1), dict(solid=["missing"]), dict(radii=1),
                   dict(foreground=[]), dict(device="auto")):
            with self.assertRaises(ValueError):
                passage_check(cable([-1, 1]), {"b": slot(0)}, [[]], **kw)


@unittest.skipUnless(os.environ.get("TINGHUA_DEVICE") == "gpu", "requires fp64 OpenCL")
class OpenCLTests(PassageTests):
    device = "gpu"

    def test_multiple_probes(self):
        rng = np.random.default_rng(71)
        p = rng.normal(size=(11, 4, 2))
        g = {"rib": rng.normal(size=(11, 7, 2)), "port": slot(0, 11)}
        a = moving_crossings(p, g)
        b = moving_crossings(p, g, device="gpu")
        self.assertGreater(len(a), 20)
        self.assertEqual([(e.probe, e.gate, e.edge, e.direction) for e in a],
                         [(e.probe, e.gate, e.edge, e.direction) for e in b])
        np.testing.assert_allclose([(e.time, e.room) for e in a], [(e.time, e.room) for e in b],
                                   atol=1e-10)
