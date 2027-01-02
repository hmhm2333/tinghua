import os
import unittest
from importlib.util import find_spec

import numpy as np

from tinghua.motion import (
    MaterialTrack,
    SphereContact,
    SurfaceContact,
    contact_check,
    corner_check,
    solve_material,
    sphere_check,
)
from tinghua.motion.obstacles import batches

gpu = unittest.skipUnless(
    os.environ.get("TINGHUA_DEVICE") == "gpu", "requires double precision OpenCL"
)
ipc = unittest.skipUnless(find_spec("ipctk") is not None, "optional contact extra")


def grid(count, s, z):
    y, x = np.mgrid[-1 : 1 : count * 1j, -1 : 1 : count * 1j]
    a = np.stack((x * s, y * s, z + np.zeros_like(x)), axis=-1)
    return np.stack([a, a + [0, 0, 0.04]])


def lift():
    p = grid(5, 0.3, 0.08)
    w = {
        "rows": 5,
        "cols": 5,
        "periodic": False,
        "fps": 30,
        "seconds": 1,
        "cycles": 8,
        "substeps": 4,
        "gravity": [0, 0, -1.2],
        "damping": 1.0,
        "pins": [],
        "points": p.reshape(-1, 3),
        "mass": [1.0] * 50,
        "drive": [],
        "material": {"stretch": 1e-6, "diagonal": 1e-6, "through": 1e-6, "shear": 1e-6},
    }
    times = np.arange(121) / 120
    q = grid(3, 1, -0.04)
    shift = np.stack((0.26 * times**2, times * 0, 0.08 * times), 1)
    t = MaterialTrack(q + shift[:, None, None, None, :], False, 120, "kinematic")
    return w, t


class Obstacles(unittest.TestCase):
    def test_invalid_contact(self):
        w, t = lift()
        for contact in [
            SphereContact(np.zeros((120, 1, 3)), [1]),
            SphereContact(np.zeros((121, 1, 3)), [-1]),
            SphereContact(np.zeros((121, 1, 3)), [1], friction=-0.1),
            SurfaceContact(t, 0),
        ]:
            with self.assertRaises(ValueError):
                solve_material(w, device="gpu", contact=contact)
        with self.assertRaises(ValueError):
            solve_material(w, device="cpu", contact=SurfaceContact(t, 0.01))
        with self.assertRaises(ValueError):
            solve_material(
                w,
                device="gpu",
                contact=SurfaceContact(
                    MaterialTrack(t.positions, False, 30, "wrong"), 0.01
                ),
            )

    def test_coloring_disjoint(self):
        _, t = lift()
        tri, offsets = batches(t)
        self.assertEqual(tri.shape, (32, 3))
        for i in range(len(offsets) - 1):
            nodes = tri[offsets[i] : offsets[i + 1]]
            self.assertEqual(np.unique(nodes).size, nodes.size)

    @gpu
    def test_interior_hit_missed_by_vertices(self):
        p = grid(2, 1, 0)
        t = MaterialTrack(p[None], False, 30, "test")
        c = np.array([0.2, 0.1, -0.1])
        self.assertGreater(np.linalg.norm(p - c, axis=-1).min(), 0.2)
        rep = sphere_check(t, SphereContact(c[None, None], [0.2]))
        self.assertAlmostEqual(rep.gap[0], -0.1)
        self.assertFalse(rep.clear)
        self.assertEqual(rep.lower.shape, (0,))

    @gpu
    @ipc
    def test_swept_contact(self):
        t = MaterialTrack(np.stack([grid(2, 1, 0)] * 2), False, 30, "test")
        c = SphereContact(np.array([[[0.0, 0.0, -0.5]], [[0.0, 0.0, 0.5]]]), [0.1])
        r = sphere_check(t, c)
        self.assertTrue(np.all(r.gap > 0))
        self.assertEqual(r.unresolved, (0,))
        refined = sphere_check(t, c, refine=True)
        self.assertFalse(refined.clear)
        self.assertEqual(refined.between, (0,))
        with self.assertRaises(ValueError):
            sphere_check(t, c, depth=11)

    @gpu
    def test_sphere_push_and_chunk_boundary(self):
        w, _t = lift()
        w["gravity"] = [0, 0, 0]
        w["pins"] = [{"ids": [0, 25], "until": 2, "shift": [[[0, 0]]] * 3}]
        x = np.zeros((121, 1, 3))
        x[:, :, 0] = 0.055
        x[:, 0, 2] = np.linspace(-0.08, 0.024, 121)
        contact = SphereContact(x, [0.085], 0.004, 0.1)
        a = solve_material(w, device="gpu", contact=contact, record_substeps=True)
        b = solve_material(w, device="gpu", contact=contact)
        np.testing.assert_array_equal(a.positions[::4], b.positions)
        self.assertGreater(float(a.positions[-1, 0, :, :, 2].max()), 0.10)
        self.assertTrue(sphere_check(a, contact).clear)
        np.testing.assert_array_equal(
            a.positions[:, :, 0, 0],
            np.broadcast_to(a.positions[0, :, 0, 0], (121, 2, 3)),
        )
        self.assertGreater(corner_check(a, device="gpu").lower.min(), 0)

    @gpu
    def test_prescribed_mesh_carries_free_patch(self):
        w, t = lift()

        def response(mu):
            a = solve_material(
                w,
                device="gpu",
                record_substeps=True,
                contact=SurfaceContact(t, 0.01, mu),
            )
            distances = (
                a.positions[:, 0, :, :, 2] - t.positions[:, 1, 0, 0, 2, None, None]
            )
            self.assertGreater(distances.min(), 0.0099)
            self.assertGreater(corner_check(a, device="gpu").lower.min(), 0)
            return a.positions[-1, ..., 0].mean()

        self.assertLess(abs(response(0)), 0.001)
        self.assertGreater(response(0.4), 0.1)

    @ipc
    def test_cross_contact_filter(self):
        _w, t = lift()
        a = MaterialTrack(t.positions[:2], False, 120, "input")
        b = MaterialTrack(a.positions + np.array([0, 0, 2.0]), False, 120, "other")
        self.assertTrue(contact_check(a, other=b).clear)
        c = MaterialTrack(
            a.positions + np.array([[0, 0, 0.2], [0, 0, -0.2]])[:, None, None, None],
            False,
            120,
            "cross",
        )
        r = contact_check(a, other=c, method="additive")
        self.assertFalse(r.intersections)
        self.assertFalse(r.clear)
        with self.assertRaises(ValueError):
            contact_check(a, other=t)
        broken = a.positions.copy()
        broken[:, 1, 1, 1, 2] = -0.2
        s = MaterialTrack(broken, False, 120, "broken")
        self.assertFalse(contact_check(s).clear)
        self.assertTrue(contact_check(s, other=b).clear)

    @gpu
    @ipc
    def test_crossed_strips_without_vertices_over_support(self):
        w, _ = lift()
        p = grid(2, 1.0, 0.08)
        p[..., 1] *= 0.08
        w.update(
            rows=2,
            cols=2,
            mass=[1.0] * 8,
            points=p.reshape(-1, 3),
            gravity=[0, 0, -0.5],
        )
        b = grid(2, 1.0, -0.04)
        b[..., 0] *= 0.08
        t = MaterialTrack(np.repeat(b[None], 121, 0), False, 120, "support")
        through = solve_material(w, device="gpu", record_substeps=True)
        self.assertFalse(contact_check(through, other=t, method="additive").clear)
        a = solve_material(
            w, device="gpu", contact=SurfaceContact(t, 0.012), record_substeps=True
        )
        self.assertTrue(contact_check(a, other=t, method="additive").clear)
        self.assertGreater(a.positions[..., 2].min(), 0)
        self.assertGreater(corner_check(a).lower.min(), 0)
