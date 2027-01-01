import os
import unittest
from importlib.util import find_spec

import numpy as np

from tinghua.motion import (
    MaterialTrack,
    contact_check,
    corner_check,
    fixed_crossings,
    piercing_edges,
    solve_material,
)
from tinghua.motion.contact_check import _surface
from tinghua.motion.thickness import reconstruct


def patch(rows=3, cols=4, thick=0.1):
    y, x = np.indices((rows, cols))
    p = np.stack([x, y, np.zeros_like(x)], -1).astype(float)
    return np.stack([p, p + [0, 0, thick]])


def cylinder():
    # Increasing column azimuth and decreasing y give an outward normal.
    theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    x, y, z = np.broadcast_arrays(np.cos(theta), -np.arange(3)[:, None], np.sin(theta))
    p = np.stack([x, y, z], -1)
    return np.stack([p, p * [1.08, 1, 1.08]])


def take(*frames, periodic=False):
    return MaterialTrack(np.stack(frames), periodic, 30, "reference")


gpu = unittest.skipUnless(
    os.environ.get("TINGHUA_DEVICE") == "gpu", "requires double precision OpenCL"
)
ipc = unittest.skipUnless(find_spec("ipctk") is not None, "optional contact extra")


class Checks(unittest.TestCase):
    def test_invalid_first_frame_does_not_become_reference(self):
        p = patch()
        q = p.copy()
        q[1, 0, 0, 2] = -0.02
        t = take(q, p)
        self.assertTrue(t.inverted()[0].any())
        self.assertFalse(t.inverted()[1].any())
        self.assertFalse(take(p[::-1]).inverted(orientation=-1).any())
        with self.assertRaises(ValueError):
            corner_check(t, orientation=0)

    def test_endpoint_directions_do_not_certify_motion(self):
        p = patch()
        q = p.copy()
        q[..., 0:2] *= -1
        t = take(p, q)
        self.assertFalse(t.inverted().any())
        self.assertLessEqual(corner_check(t).lower[0], 0)
        self.assertEqual(corner_check(take(p)).lower.size, 0)

    def test_boundary_closes_in_both_topologies(self):
        for t in (take(patch()), take(cylinder(), periodic=True)):
            _, edges, tri = _surface(t, "shell")
            sides = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
            self.assertEqual(len(sides), 2 * len(edges))
            self.assertEqual(
                set(map(tuple, sides)),
                set(map(tuple, np.vstack([edges, edges[:, ::-1]]))),
            )
        with self.assertRaises(ValueError):
            _surface(t, "wrong")

    def test_fixed_edges_only(self):
        p = patch(2, 2)
        p[0, :, 1, :] = p[0, ::-1, 1, :].copy()
        t = take(p)
        self.assertEqual(fixed_crossings(t, [0, 1, 2, 3]).shape, (1, 2, 2))
        self.assertFalse(fixed_crossings(t, [0, 1, 2]).size)
        self.assertFalse(fixed_crossings(t, []).size)
        with self.assertRaises(ValueError):
            fixed_crossings(t, [8])

    def test_parallel_rim_and_invalid_methods(self):
        p = patch(2, 2)
        p[0, 1, :, 1] = 0.0
        self.assertTrue(fixed_crossings(take(p), range(4)).size)
        with self.assertRaises(ValueError):
            contact_check(take(p), method="unknown")
        with self.assertRaises(ValueError):
            reconstruct(take(p), clearance_factor=0)

    def test_recording_does_not_change_the_solver(self):
        p = patch(2, 2)
        w = {
            "rows": 2,
            "cols": 2,
            "periodic": False,
            "points": p.reshape(-1, 3),
            "mass": [1] * 8,
            "fps": 30,
            "seconds": 0.2,
            "damping": 0.1,
            "substeps": 4,
            "cycles": 2,
            "gravity": [0, -1, 0],
            "pins": [],
            "drive": [],
            "material": {
                "stretch": 1.0e-4,
                "through": 1.0e-4,
                "diagonal": 1.0e-4,
                "shear": 1.0e-4,
            },
        }
        devices = (
            ["cpu", "gpu"] if os.environ.get("TINGHUA_DEVICE") == "gpu" else ["cpu"]
        )
        for device in devices:
            t = solve_material(w, device=device, record_substeps=True)
            self.assertEqual(t.fps, 120)
            np.testing.assert_array_equal(
                t.positions[::4], solve_material(w, device=device).positions
            )

    @gpu
    def test_corner_parity(self):
        rng = np.random.default_rng(2)
        for p, closed in [(patch(), False), (cylinder(), True)]:
            t = take(p, p + 0.06 * rng.standard_normal(p.shape), p, periodic=closed)
            a, b = corner_check(t), corner_check(t, device="gpu")
            np.testing.assert_allclose(a.values, b.values, atol=1.0e-13)
            np.testing.assert_allclose(a.lower, b.lower, atol=1.0e-13)
            self.assertEqual(
                corner_check(take(p, periodic=closed), device="gpu").lower.size, 0
            )

    @gpu
    def test_no_tangential_thinning_or_periodic_seam(self):
        for p, loop in [
            (patch(5, 9, 3.0), False),
            (patch(2, 2, 2.0), False),
            (cylinder(), True),
        ]:
            t = take(p, periodic=loop)
            result = reconstruct(t)
            np.testing.assert_array_equal(result.track.positions, t.positions)
            self.assertTrue((result.fraction == 1).all())
        q = patch()
        q[1, 0, 0] = q[0, 0, 0]
        with self.assertRaises(ValueError):
            reconstruct(take(q))

    @gpu
    def test_wrong_director_corrected_without_mutating_input(self):
        p = patch()
        p[:, 1, 1] = p[::-1, 1, 1].copy()
        t = take(p)
        self.assertTrue(t.inverted().any())
        result = reconstruct(t)
        np.testing.assert_array_equal(t.positions[0], p)
        self.assertFalse(result.track.inverted().any())
        np.testing.assert_allclose(result.track.positions.mean(1), t.positions.mean(1))
        self.assertEqual(result.weight[0, 1, 1], 1)

    @gpu
    def test_overthick_ring_can_shrink_without_moving_midpoints(self):
        p = cylinder()
        mid = p.mean(0)
        t = take(mid + 32 * (p - mid), periodic=True)
        self.assertTrue(t.inverted().any())
        result = reconstruct(t, clearance_factor=0.5)
        self.assertTrue((result.fraction < 1).all())
        self.assertFalse(result.track.inverted().any())
        np.testing.assert_allclose(result.track.positions.mean(1)[0], mid, atol=1e-14)
        actual = np.linalg.norm(np.diff(result.track.positions[0], axis=0), axis=-1)
        initial = np.linalg.norm(np.diff(t.positions[0], axis=0), axis=-1)
        np.testing.assert_allclose(actual / initial, result.fraction)

    @gpu
    def test_edge_witness(self):
        p = patch()
        p[1, 1, 1] = [1.17, 1.21, -0.1]
        rows = piercing_edges(take(p), surface="layers")
        self.assertTrue(len(rows))
        self.assertEqual(rows.shape[1], 6)
        self.assertFalse(piercing_edges(take(patch())).size)

    @ipc
    def test_continuous_collision_distinct_from_endpoints(self):
        p = patch()
        q = p.copy()
        q[1, ..., 2] = -0.1
        t = take(p, q)
        self.assertTrue(contact_check(t, method=None, surface="layers").clear)
        for method in ("tight", "additive"):
            r = contact_check(t, method=method, surface="layers", depth=2)
            self.assertFalse(r.clear)
            self.assertEqual(r.flagged, (0,))
            self.assertTrue(r.between or r.unresolved)
        p[1, 1, 1] = [1.17, 1.21, -0.1]
        bad = contact_check(take(p, q), surface="layers")
        self.assertEqual(bad.intersections, (0,))
        self.assertEqual(bad.skipped, (0,))
        self.assertTrue(contact_check(take(p), surface="inner").clear)
