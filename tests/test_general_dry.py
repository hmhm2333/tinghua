"""Small-paper checks. Set TINGHUA_DEVICE=gpu to include NVIDIA OpenCL renders."""
from importlib import import_module
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch


CASES = {
    "wax": ("沿", 1600, 900),
    "pastel": ("粉", 1600, 900),
    "dots": ("折", 1280, 720),
    "plane": ("排", 1920, 1080),
    "ornament": ("阔", 1920, 1080),
    "script": ("枯", 1920, 1080),
}


def stroke(brush):
    row = dict(id="stroke", owner="trial", brush=brush, xy=[8, 23, 29, 35, 56, 30],
               w=[.8, 1.6, 1], p=[.4, .9, .7], pen="ink",
               load=dict(pigment=dict(k=[.08, 1.1, 2.3], s=[1, 1, 1]), mode="opaque"))
    if brush == "排":
        row.update(xy=[8, 22, 56, 35], w=[.16, .28], p=[.3, .9, .8, .45],
                   params={"angle": [1.35, 1.9]})
    return row


@unittest.skipUnless(os.name == "nt" and find_spec("cv2") and find_spec("scipy"),
                     "requires Windows and the atelier extras")
class DryTests(unittest.TestCase):
    def test_design_sizes(self):
        for key, (_, width, height) in CASES.items():
            with self.subTest(key=key):
                module = import_module("tinghua.atelier." + key)
                with patch.object(module, "run") as run:
                    module.render([])
                    run.assert_called_once_with([], width, height, module.setup, travel=True)
                    module.render([], width=64, height=75)
                    run.assert_called_with([], 64, 75, module.setup, travel=True)
                for w, h in ((63, 64), (64, 63), (70.5, 70), (64, "70")):
                    with self.assertRaises(ValueError):
                        module.render([], width=w, height=h)

    @unittest.skipUnless(os.environ.get("TINGHUA_DEVICE") == "gpu", "requires NVIDIA OpenCL")
    def test_new_paths_on_two_papers(self):
        for key, (brush, _, _) in CASES.items():
            render = import_module("tinghua.atelier." + key).render
            for w, h in ((97, 64), (64, 87)):
                with self.subTest(key=key, size=(w, h)):
                    row = stroke(brush)
                    row["xy"][-2:] = [w-6, h-9]
                    rgb, info = render([row], width=w, height=h)
                    self.assertEqual(info["pixels"], [2*w, 2*h])
                    self.assertEqual(len(rgb), 12*w*h)
                    blank, _ = render([], width=w, height=h)
                    # The end of the mark follows the lower right of each paper.
                    tail = slice((2*h-26)*6*w, None)
                    self.assertTrue(rgb[tail] != blank[tail])

    @unittest.skipUnless(os.environ.get("TINGHUA_DEVICE") == "gpu", "requires NVIDIA OpenCL")
    def test_flat_brush_only_uses_explicit_angles(self):
        from tinghua.atelier.plane import render
        row = stroke("排")
        first = render([row], width=64, height=64)[0]
        row["id"] = "arbitrary.1.2"
        self.assertEqual(first, render([row], width=64, height=64)[0])
        row["params"] = {"angle": [.2, .5]}
        self.assertNotEqual(first, render([row], width=64, height=64)[0])
        del row["params"]
        with self.assertRaisesRegex(ValueError, "two angles"):
            render([row], width=64, height=64)


if __name__ == "__main__":
    unittest.main()
