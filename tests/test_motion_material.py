import itertools
import os
import unittest

import numpy as np

from tinghua.motion import MaterialTrack, solve_material, visible_samples
from tinghua.motion.material import _prepare


def grid(r=3, c=4):
    xyz = [
        [j, i + 0.01, 0.1 * l + 0.025 * i * j]
        for l in range(2)
        for i in range(r)
        for j in range(c)
    ]
    n = len(xyz)
    return {
        "rows": r,
        "cols": c,
        "periodic": False,
        "points": xyz,
        "mass": [1.0] * n,
        "material": {
            "stretch": 0.0001,
            "through": 0.0002,
            "diagonal": 0.0003,
            "shear": 0.0004,
            "pad": 0.02,
        },
        "ground": {"y": 0, "mu": 0.2},
        "wind": {
            "x": [[0, 1]],
            "y": [[0, 0]],
            "z": [[0, 2]],
            "skin": 0.1,
            "normal": 0.4,
        },
        "pins": [
            {
                "ids": [1],
                "until": 0.05,
                "shift": [[[0, 0], [0.05, 0.1]], [[0, 0]], [[0, 0]]],
            }
        ],
        "drive": [{"wave": [[0, 0], [0.1, 1]], "u": [-0.025] * n, "v": [0.02] * n}],
        "fps": 30,
        "seconds": 0.1,
        "substeps": 2,
        "cycles": 3,
        "gravity": [0, -3, 0],
        "damping": 0.1,
    }


gpu = unittest.skipUnless(
    os.environ.get("TINGHUA_DEVICE") == "gpu", "requires OpenCL fp64"
)


class MaterialTests(unittest.TestCase):
    def test_colors_separate_incident_edges(self):
        _, _, edges, _, _, spans, *_ = _prepare(grid())
        for a, b in itertools.pairwise(spans):
            self.assertEqual(len(np.unique(edges[a:b])), 2 * (b - a))

    def test_skin_and_sample(self):
        w = grid()
        uv = [[0, 0], [0.25, 0.08], [0.4, 0.25], [0.5, 0], [0.5, 1], [1, 1]]
        for periodic in (False, True):
            w["periodic"] = periodic
            t = solve_material(w, device="cpu")
            self.assertEqual(t.faces(0).shape, (4, 4 * (3 + periodic), 3, 3))
            for l in range(2):
                for f, samples in enumerate(t.sample(uv, l)):
                    skin = t.skin(f, l)
                    self.assertEqual(skin.boundaries, 1 + periodic)
                    np.testing.assert_allclose(
                        samples,
                        [skin.point("sheet", 1 - v, u) for u, v in uv],
                        atol=1e-14,
                    )
                    if periodic:
                        np.testing.assert_array_equal(samples[3], samples[4])

    def test_motion_release_and_plane(self):
        t = solve_material(grid(), device="cpu")
        p = t.positions
        self.assertGreater(p[1, 0, 0, 1, 0], 1.0)
        self.assertNotEqual(p[-1, 0, 0, 1, 0], 1.1)
        self.assertGreaterEqual(p[1:, :, :, 2:, 1].min(), 0.02)
        self.assertFalse(t.inverted()[0].any())
        swap = np.concatenate([p[:1], p[:1, ::-1]])
        self.assertTrue(MaterialTrack(swap, False, 30, "numpy").inverted()[1].all())

    def test_bad_inputs(self):
        for key, v in [
            ("mass", [0] * 24),
            ("points", np.full((24, 3), np.nan)),
            ("cycles", 0),
            ("substeps", 0),
            ("periodic", 3),
        ]:
            with self.assertRaises(ValueError):
                solve_material(dict(grid(), **{key: v}), device="cpu")
        with self.assertRaises(NotImplementedError):
            solve_material(dict(grid(), inclusion={}), device="cpu")
        w = grid()
        w["drive"][0]["u"] = [-3] * 24
        with self.assertRaises(ValueError):
            solve_material(w, device="cpu")
        with self.assertRaises(ValueError):
            solve_material(grid(), device="cpu").sample([[-0.1, 0.5]], 1)

    @gpu
    def test_local_global_and_resume(self):
        for w in (dict(grid(), seconds=0.6), grid(15, 16)):
            ref = solve_material(w, device="cpu")
            take = solve_material(w, device="gpu")
            np.testing.assert_allclose(
                take.positions, ref.positions, rtol=1e-11, atol=1e-11
            )
            uv = np.random.default_rng(69).random((79, 2))
            np.testing.assert_allclose(
                take.sample(uv, 0, device="gpu"), ref.sample(uv, 0), atol=1e-11
            )

    @gpu
    def test_mask_occlusion_and_degenerate_faces(self):
        q = [[[0, 0, 0.3], [0, 0, 1], [0, 0, 1.1], [2, 2, 0]]]
        faces = [[[[-1, -1, 1], [1, -1, 1], [0, 1, 1]], [[0, 0, 2]] * 3]]
        np.testing.assert_array_equal(
            visible_samples(q, faces), [[False, True, True, True]]
        )
