"""Small author-specified cloth grids. No scene, camera, renderer or solver."""

import json
import unittest
from dataclasses import FrozenInstanceError, replace
from math import dist, inf, nan, sqrt

from tinghua.motion.skin import Band, Seam, Skin, _check_fans


def patch(key, x=0, y=0, columns=2, rows=2):
    xyz = tuple((x + i, y + j, 0) for j in range(rows) for i in range(columns))
    return Band(key, columns, rows, xyz, xyz)


A = patch("a", rows=5)
B = patch("b", x=1, rows=5)
JOIN = tuple(Seam(("a", i + 1, i + 3), ("b", i, i + 2)) for i in range(0, 8, 2))


class SkinTests(unittest.TestCase):
    def test_full_edge_root_only_contact_and_coincident_layers(self):
        origin, tip = ("a", 9), ("b", 8)
        whole = Skin((A, B), JOIN)
        root = Skin((A, B), JOIN[:1])
        free = Skin((A, B))
        self.assertEqual((whole.components, whole.boundaries), (1, 1))
        self.assertEqual((root.components, root.boundaries), (1, 1))
        self.assertEqual((free.components, free.boundaries), (2, 2))
        self.assertEqual(whole.distances(origin)[tip], 0)
        self.assertEqual(root.distances(origin)[tip], 6)
        self.assertNotIn(tip, free.distances(origin))
        copy = replace(A, key="copy")
        layers = Skin((A, copy, B), JOIN)
        self.assertEqual((layers.components, layers.boundaries), (2, 2))
        self.assertEqual(layers.distances(origin), whole.distances(origin))
        pulled = layers.lift(origin, 2, (0, 0, 3))
        self.assertEqual(pulled.bands[0].pose[9], pulled.bands[2].pose[8])
        self.assertEqual(pulled.bands[0].pose[7][2], 1.5)
        self.assertEqual(pulled.bands[0].pose[5], A.pose[5])
        self.assertEqual(pulled.bands[1], copy)

    def test_slit_can_open_touch_and_undo_without_implicit_welding(self):
        sewn = Skin((A, B), JOIN)
        before = sewn.to_data()
        slit = replace(sewn, seams=(JOIN[0], JOIN[-1]))
        self.assertEqual((slit.components, slit.boundaries), (1, 2))
        self.assertEqual(slit.distances(("a", 5))[("b", 4)], 2)
        lifted = slit.lift(("a", 5), 1, (0, 0, 2))
        self.assertEqual(lifted.point("a", 1, 0.5), (1, 2, 2))
        self.assertEqual(lifted.point("b", 0, 0.5), (1, 2, 0))
        with self.assertRaises(ValueError):
            replace(lifted, seams=JOIN)
        closed = lifted.lift(("a", 5), 1, (0, 0, -2))
        self.assertEqual(closed, slit)
        restored = Skin.from_data(json.loads(json.dumps(closed.to_data())))
        self.assertEqual(restored.boundaries, 2)
        self.assertEqual(replace(restored, seams=JOIN).to_data(), before)
        self.assertEqual(sewn.to_data(), before)
        # Omitting a single edge while welding both ends would recreate that edge.
        with self.assertRaises(ValueError):
            Skin((A, B), JOIN[:1] + JOIN[2:])

    def test_fold_does_not_shortcut_across_space(self):
        flat = patch("fold", columns=5)
        pose = tuple(
            (x, y, z)
            for y in (0, 1)
            for x, z in ((0, 0), (2, 0), (2, 0.1), (1, 0.1), (0, 0.1))
        )
        cloth = Skin((replace(flat, pose=pose),))
        upper, lower = ("fold", 4), ("fold", 0)
        self.assertAlmostEqual(dist(pose[0], pose[4]), 0.1)
        self.assertEqual(cloth.distances(upper, metric="rest")[lower], 4)
        self.assertAlmostEqual(cloth.distances(upper, metric="current")[lower], 4.1)
        changed = cloth.lift(upper, 1.5, (0, 0, 1), metric="current")
        self.assertEqual(changed.bands[0].pose[0], pose[0])
        self.assertEqual(changed.bands[0].pose[4], (0, 0, 1.1))
        self.assertEqual(changed.bands[0].rest, flat.rest)

    def test_diagonal_interpolation_and_graph_use_the_same_triangles(self):
        square = patch("a")
        shape = replace(square, pose=square.pose[:3] + ((1, 1, 4),))
        skin = Skin((shape,))
        self.assertEqual(skin.point("a", 0.75, 0.25), (0.75, 0.25, 1))
        self.assertEqual(skin.point("a", 0.25, 0.75), (0.25, 0.75, 1))
        self.assertEqual(skin.point("a", 0.5, 0.5), (0.5, 0.5, 2))
        self.assertEqual(skin.point("a", 1, 1), (1, 1, 4))
        self.assertEqual(skin.point("a", 1, 1, metric="rest"), (1, 1, 0))
        self.assertEqual(skin.distances(("a", 0), metric="rest")[("a", 3)], sqrt(2))
        self.assertEqual(skin.distances(("a", 1), metric="rest")[("a", 2)], 2)
        self.assertNotEqual(
            skin.lift(("a", 3), 2, (0, 0, 1)),
            skin.lift(("a", 3), 2, (0, 0, 1), metric="current"),
        )

    def test_four_sectors_close_into_one_interior_fan(self):
        bands = (patch("a"), patch("b", 1), patch("c", 0, 1), patch("d", 1, 1))
        seams = (
            JOIN[0],
            Seam(("a", 2, 3), ("c", 0, 1)),
            Seam(("b", 2, 3), ("d", 0, 1)),
            Seam(("c", 1, 3), ("d", 0, 2)),
        )
        skin = Skin(bands, seams)
        self.assertEqual((skin.components, skin.boundaries), (1, 1))
        self.assertEqual(
            {v for v, d in skin.distances(("a", 3)).items() if d == 0},
            {("a", 3), ("b", 2), ("c", 1), ("d", 0)},
        )
        swapped = tuple(
            Seam((k, j, i), (l, n, m))
            for (k, i, j), (l, m, n) in ((s.b, s.a) for s in reversed(seams))
        )
        self.assertEqual(
            Skin(bands, swapped).distances(("a", 0)), skin.distances(("a", 0))
        )

    def test_fan_check_rejects_an_isolated_corner_and_disjoint_cycles(self):
        # Edge pairings cannot express a point weld. Exercise the link check directly.
        for size, index in ((2, 0), (3, 4)):
            a = patch("a", columns=size, rows=size)
            b = replace(a, key="b")
            same = ("a", index)
            with self.assertRaises(ValueError):
                _check_fans((a, b), {same: same, ("b", index): same})

    def test_tolerance_is_for_declared_pairs_only(self):
        nearby = replace(B, pose=tuple((x, y, 5e-7) for x, y, z in B.pose))
        self.assertEqual(Skin((A, nearby)).components, 2)
        self.assertEqual(Skin((A, nearby), JOIN).components, 1)
        apart = replace(B, pose=tuple((x, y, 2e-6) for x, y, z in B.pose))
        with self.assertRaises(ValueError):
            Skin((A, apart), JOIN)

    def test_corner_must_not_identify_two_unrelated_points_in_one_band(self):
        folded = patch("b", columns=3)
        folded = replace(
            folded,
            pose=(
                (0, 0, 0),
                (0.5, 0.5, 1),
                (1, 1, 0),
                (1, 0, 0),
                (0.5, 0.5, -1),
                (1, 0, 0),
            ),
        )
        sides = (Seam(("a", 0, 1), ("b", 0, 3)), Seam(("a", 1, 3), ("b", 5, 2)))
        for seam in sides:
            Skin((patch("a"), folded), (seam,))
        with self.assertRaises(ValueError):
            Skin((patch("a"), folded), sides)

    def test_bad_winding_internal_edges_reuse_mismatch_and_invalid_ids(self):
        for seam in (
            Seam(("a", 1, 3), ("b", 2, 0)),
            Seam(("a", 2, 3), ("b", 0, 1)),
            Seam(("a", 0, 3), ("b", 0, 2)),
            Seam(("a", 1, 5), ("b", 0, 4)),
            Seam(("a", 1, 3), ("x", 0, 2)),
            Seam(("a", 1, 3), ("b", 0, 12)),
            Seam(("a", 1, 3), ("b", 2, 4)),
        ):
            with self.subTest(seam=seam), self.assertRaises(ValueError):
                Skin((A, B), (seam,))
        with self.assertRaises(ValueError):
            Skin((A, replace(A, key="other")), (Seam(("a", 1, 3), ("other", 1, 3)),))
        with self.assertRaises(ValueError):
            Skin((A, B, replace(B, key="c")), (JOIN[0], Seam(("a", 1, 3), ("c", 0, 2))))
        for side in (("a", 1, 1), ("a", 1, False), ("a", -1, 0), ("a", 0)):
            with self.assertRaises(ValueError):
                Seam(side, ("b", 0, 2))

    def test_invalid_data_and_queries(self):
        skin = Skin((A, B), JOIN)
        for change in (
            {"columns": True},
            {"rows": 1},
            {"pose": A.pose[:-1]},
            {"rest": ((0, 0, 0),) * 10},
            {"pose": ((0, nan, 0),) + A.pose[1:]},
            {"pose": ((1, 0, 0),) + A.pose[1:]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(A, **change)
        for bands in ((A, A), [A], ("bad",)):
            with self.assertRaises(ValueError):
                Skin(bands)
        with self.assertRaises(FrozenInstanceError):
            A.pose = B.pose
        for point in (("a", -1), ("a", 10), ("a", True), ("x", 0)):
            with self.assertRaises(ValueError):
                skin.distances(point)
        for bad in (True, -1, 1.01, inf):
            with self.assertRaises(ValueError):
                skin.point("a", bad, 0.25)
        for radius in (0, -1, inf, False):
            with self.assertRaises(ValueError):
                skin.lift(("a", 0), radius, (0, 0, 1))
        with self.assertRaises(ValueError):
            skin.lift(("a", 0), 1, (0, 0, nan))
        with self.assertRaises(ValueError):
            skin.distances(("a", 0), metric="screen")
        data = skin.to_data()
        self.assertEqual(json.loads(json.dumps(data)), data)
        for bad in (
            None,
            {},
            {**data, "other": 1},
            {**data, "bands": [None]},
            {**data, "seams": [{"a": ["a", 1, 3], "b": "b02"}]},
        ):
            with self.assertRaises(ValueError):
                Skin.from_data(bad)
