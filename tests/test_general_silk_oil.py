"""Set TINGHUA_DEVICE=gpu for the small-sheet OpenCL checks."""
import os
import unittest


def stroke(brush, key="a", xy=(8, 28, 31, 20, 56, 36), **params):
    return dict(id=key, owner="test", seed="fixed", brush=brush, xy=xy,
                w=1.5, p=.8, pen="ink", params=params,
                load=dict(mode="opaque", pigment=dict(k=[.03, .62, 1.3], s=[1., .5, .1])))


@unittest.skipUnless(os.name == "nt" and os.getenv("TINGHUA_DEVICE") == "gpu",
                     "requires Windows NVIDIA OpenCL")
class GeneralSilkOil(unittest.TestCase):
    def test_design_limits_and_defaults(self):
        from inspect import signature
        from tinghua.atelier import silk, oil
        for module, variant, expected in ((silk, "fine-silk", (2560, 1440)), (oil, "wet-oil", (1600, 900))):
            params = signature(module.render).parameters
            self.assertEqual((params["width"].default, params["height"].default), expected)
            self.assertFalse(hasattr(module, "prepare"))
            for w, h in ((63, 72), (72, 63), (64.5, 70)):
                with self.assertRaisesRegex(ValueError, "at least 64"):
                    module.render([], variant, width=w, height=h)

    def test_blank_and_stroke(self):
        from tinghua.atelier import silk, oil
        for material, variant, brush in ((silk, "fine-silk", "晕"), (silk, "silk", "劈"),
                                         (oil, "impasto", "横"), (oil, "wet-oil", "铺"),
                                         (oil, "relief-oil", "铲")):
            for w, h in ((97, 64), (64, 89)):
                with self.subTest(variant=variant, design=(w, h)):
                    size = dict(width=w, height=h)
                    blank, info = material.render([], variant, **size)
                    self.assertEqual(info["pixels"], [2*w, 2*h])
                    self.assertEqual(len(blank), 12*w*h)
                    mark = stroke(brush, xy=(6, 7, w/2, h/2, w-6, h-7))
                    rgb, meta = material.render([mark], variant, **size)
                    self.assertEqual(meta["pixels"], info["pixels"])
                    self.assertEqual(len(rgb), len(blank))
                    self.assertNotEqual(rgb, blank)

    def test_sizing_needs_an_explicit_point(self):
        from tinghua.atelier import silk
        loop = stroke("矾", xy=(12, 14, 32, 7, 53, 14, 56, 42, 32, 53, 10, 42, 12, 14))
        wet = stroke("拓", "b")
        dye = stroke("晕", "c", within=True, spread=.35)
        for variant in ("fine-silk", "silk"):
            def draw(params):
                return silk.render([dict(loop, params=params), wet, dye], variant,
                                   width=64, height=72)[0]
            with self.subTest(variant=variant):
                for options in ({}, {"probe_x": 32}, {"probe_x": 64, "probe_y": 27}):
                    with self.assertRaisesRegex(ValueError, "内点"):
                        draw(options)
                with self.assertRaisesRegex(ValueError, "未接"):
                    draw(dict(probe_x=2, probe_y=66))
                self.assertEqual(len(draw(dict(probe_x=32, probe_y=27))), 12*64*72)

    def test_open_boundary_cannot_pass_via_blur_or_corner(self):
        from types import SimpleNamespace
        import numpy as np
        from tinghua.atelier.silk.paint import _seal
        b = np.zeros((128, 128), dtype="uint8")
        b[32, 14:90] = 1
        for probe in ((32, 32), (33, 32), (64, 64)):
            if probe == (64, 64):
                b[0, 0] = 1
            with self.assertRaisesRegex(ValueError, "未接"):
                _seal(SimpleNamespace(boundary=b, probe=probe))

    def test_oil_controls(self):
        from tinghua.atelier import oil

        def draw(variant, **params):
            return oil.render([stroke("厚"), stroke("折", "b", **params)], variant,
                              width=80, height=64)[0]
        self.assertNotEqual(draw("wet-oil"), draw("wet-oil", smooth=True, thickness=2, wipe=.7))
        self.assertNotEqual(draw("relief-oil"), draw("relief-oil", wipe=.7))
        for variant, options in (("impasto", dict(wipe=.1)), ("relief-oil", dict(smooth=True)),
                                 ("wet-oil", dict(wipe=1.1)), ("wet-oil", dict(thickness=0))):
            with self.assertRaisesRegex(ValueError, "invalid oil parameters"):
                draw(variant, **options)
