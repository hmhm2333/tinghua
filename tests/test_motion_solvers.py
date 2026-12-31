import importlib.util
import unittest

if not importlib.util.find_spec("scipy"):
    raise unittest.SkipTest("requires atelier")
import numpy as np

from tinghua.motion import GuideTake
from tinghua.motion.articulate import estimate
from tinghua.motion.field import solve
from tinghua.motion.field.rhythm import Rhythm
from tinghua.motion.guided import predict
from tinghua.motion.junctions import project, suggest
from tinghua.motion.poses import flexible, grouped
from tinghua.painting import Painting
from tinghua.store import encode
from tinghua.topology import NeedsDrawing


class ChartTests(unittest.TestCase):
    def curves(self):
        t = np.array([0, 10, 17, 29, 43, 57, 71])
        q = np.arange(72)
        i = np.clip(np.searchsorted(t, q, side="right") - 1, 0, len(t) - 2)
        u = (q - t[i]) / (t[i + 1] - t[i])
        s = u * u * (3 - 2 * u)

        def basis(degrees):
            ang = np.deg2rad(degrees)
            return np.exp(1j * ((1 - s) * ang[i] + s * ang[i + 1]))[:, None]

        # Both hinges stay within 150 degrees, combined turn reaches 217.
        r = basis([4, 103, 14, 108, 10, -61, 34])
        v = r * basis([14, 132, 11, 119, 38, -92, 15])
        base = (133 + 110j + q * (0.25 + 0.3j))[:, None]
        pts = np.array([4 - 3j, 12 - 2j, 29 - 4j, 5 + 2j, 17 + 4j, 30 + 5j])
        z = np.column_stack([base + r * pts, base + r * (35 + 4j) + v * pts])
        xyz = np.stack((z.real, z.imag), axis=2)
        return xyz, dict(
            keys=t, xy=xyz[t], width=np.ones((len(t), 12)), offsets=np.arange(0, 13, 3), query=q
        )

    def test_unknown_hinge(self):
        full, opts = self.curves()
        p, w, info = estimate(**opts)
        self.assertEqual(info["fixed"], 12)
        self.assertEqual(info["joined"], 2)
        for solver in [flexible, grouped]:
            proposal, _ = solver(**opts)
            np.testing.assert_array_equal(proposal[opts["keys"]], opts["xy"])
            self.assertTrue(np.isfinite(proposal).all())
        np.testing.assert_allclose(p, full, rtol=0, atol=1.0e-9)
        np.testing.assert_array_equal(p[opts["keys"]], opts["xy"])
        np.testing.assert_allclose(w, 1.0)

    def test_pen_order(self):
        full, opts = self.curves()
        order = np.array([11, 10, 9, 3, 4, 5, 2, 1, 0, 6, 7, 8])
        opts["xy"] = opts["xy"][:, order]
        p, w, stats = estimate(**opts, device="cpu")
        np.testing.assert_allclose(p, full[:, order], atol=1.0e-9, rtol=0)

    def test_insufficient_observations(self):
        _, opts = self.curves()
        for key in ["xy", "keys", "width"]:
            opts[key] = opts[key][[0, -1]]
        with self.assertRaises(ValueError):
            estimate(**opts)

    def test_deformable(self):
        _, opts = self.curves()
        opts["xy"][:, 6:, 0] += np.linspace(0, 1, len(opts["keys"]))[:, None] * np.linspace(1.0, 2.0, 6)
        a, w, info = estimate(**opts)
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(info["fixed"], 6)
        np.testing.assert_array_equal(a[opts["keys"]], opts["xy"])


def poses():
    q = np.arange(11)
    x = np.array([[10 + i * 24, 15 + j * 26] for i in range(3) for j in range(3)], float)
    xyz = np.array([x, x + [4.0, 2.0], x + [8.0, 0.5]]).transpose(1, 0, 2).reshape(-1, 2)
    p = xyz + [5.0, 1.0] + q[:, None, None] * [0.7, 0.3]
    g = np.array([0, 1, 2, 3, 5, 6, 7, 8])
    ids = (g[:, None] * 3 + np.arange(3)).ravel()
    return p, dict(
        xy=p[0], width=np.ones(len(xyz)), offsets=np.arange(0, 28, 3), guides=g, tracks=p[:, ids]
    )


def painted(x, subset):
    p = Painting("graphite", 128, 96)
    for j in subset:
        p.stroke(
            "hb", None, x[3 * j : 3 * j + 3].ravel().tolist(), 1.0, 0.6, owner="ink", id="r" + str(j)
        )
    return p


class GuidesTests(unittest.TestCase):
    def test_native_take(self):
        z, a = poses()
        subset = a["guides"]
        pages = {k: painted(z[k], subset) for k in (0, 2, 4, 6, 8, 10)}
        ids = ["r" + str(i) for i in range(9)]
        complete = painted(z[4], range(9))
        take = GuideTake(complete, 4, ids, pages, guide_solver=grouped, solver=predict)
        self.assertEqual(encode(complete.actions), encode(take.draw(4).actions))
        self.assertEqual(len(take.draw(7).actions), 9)
        self.assertTrue(np.array_equal(take.points[4], z[4]))
        with self.assertRaises(NeedsDrawing):
            GuideTake(painted(z[3], range(9)), 4, ids, pages, guide_solver=grouped, solver=predict)


class JunctionTests(unittest.TestCase):
    def fixture(self):
        x = (
            np.array(
                [[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [3.0, 0.0], [3.0, 2.0], [7.0, 1.0], [7.0, 3.0]]
            )
            + 12
        )
        p = np.array([x + j for j in range(7)])
        p[2, 3] += [1.0, 0.5]
        p[3, 1] = p[3, 0] + [0.2, 0]
        p[3, 3] = p[3, 1] + [0.3, 0.2]
        return p, np.array([0, 3, 5, 7]), np.array([0, 6])

    def test_junctions_with_material_bounds(self):
        p, o, k = self.fixture()
        links = suggest(p[k])
        np.testing.assert_array_equal(links, [[1, 3]])
        out, log = project(p, o, k, links)
        np.testing.assert_array_equal(out[k], p[k])
        np.testing.assert_array_equal(out[:, 1], out[:, 3])
        np.testing.assert_array_equal(out[:, 5:], p[:, 5:])
        np.testing.assert_allclose(out.mean(1), p.mean(1), atol=1.0e-10)
        self.assertGreater(log["initial"], 0)
        self.assertGreater(np.linalg.norm(out[3, 0] - out[3, 1]), 2.0)

    def test_crossing_is_not_a_knot(self):
        p, o, k = self.fixture()
        p[-1, 3, 0] += 3.0
        self.assertEqual(len(suggest(p[k])), 0)
        with self.assertRaises(NeedsDrawing):
            project(p, o, k, [[1, 3]])
        with self.assertRaises(ValueError):
            project(p, o, k, [[1, 12]])
        with self.assertRaises(ValueError):
            project(p, o, [1, 5], [])


class NumericalStudy(unittest.TestCase):
    def setUp(self):
        self.times = np.array([0.0, 0.12, 0.30, 0.46, 0.58, 0.83, 1.0])
        self.t = np.linspace(0, 1, 72)

    def test_flight_switch(self):
        def model(t):
            return t**2 * 240 - 38 * t - 148 * np.maximum(t - 0.521, 0)

        clock = Rhythm(self.times, self.t)
        v = clock.fit(model(self.times))
        self.assertIn("impulse", clock.obs[0][1])
        np.testing.assert_allclose(v, model(self.t), atol=1.0e-8)

    def test_damped(self):
        def model(t):
            return np.exp(-1.34 * t) * np.cos(11.27 * t + 0.7)

        clock = Rhythm(self.times, self.t)
        v = clock.fit(model(self.times))
        self.assertIn("damped", clock.obs[0][1])
        np.testing.assert_allclose(v, model(self.t), atol=1.0e-7)

    def test_two_modes(self):
        def model(t):
            x = np.linspace(0.1, 3.0, 30)
            return np.sin(6.34 * t[:, None] + x) + 0.38 * np.cos(11.14 * t[:, None] - x * 1.71)

        t = np.linspace(0.0, 1.0, 9)
        clock = Rhythm(t, self.t)
        v = clock.fit(model(t))
        self.assertIn("dual", clock.obs[0][1])
        np.testing.assert_allclose(v, model(self.t), atol=1.0e-6)

    def data(self, t):
        z = np.array([0j, 8 + 4j, 10 - 1j, 20 - 4j, 25 + 7j, 27 + 5j, 31 + 4j])
        u = np.exp(1j * (t**2 + 1.7 * t))
        p = u[:, None] * z + (110 + 86j) + (40 - 10j) * t[:, None]
        return np.stack([p.real, p.imag], axis=2), np.ones_like(p.real)

    def test_rigid(self):
        xy, w = self.data(self.times)
        expected, _ = self.data(self.t)
        for device in ("cpu",):
            p, b, _ = solve(self.times, xy, w, [0, 3, 7], self.t, device=device)
            np.testing.assert_allclose(p, expected, atol=1.0e-7, rtol=0)
            np.testing.assert_allclose(b, 1.0)

    def test_two_key(self):
        xy, w = self.data(self.times)
        p, b, _ = solve([0, 1], xy[[0, -1]], w[[0, -1]], [0, 3, 7], [0, 0.25, 1])
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(np.array_equal(p[[0, -1]], xy[[0, -1]]))

    def test_bad_data(self):
        xy, w = self.data(self.times)
        for t, x, b, o, q in [
            (self.times, xy, w, [0, 3, 7], [-1]),
            (self.times, xy, w, [0, 1, 7], [0.0]),
            (self.times, xy, -w, [0, 3, 7], [0.5]),
            (self.times[::-1], xy, w, [0, 3, 7], [0.5]),
        ]:
            with self.assertRaises(ValueError):
                solve(t, x, b, o, q)
