"""Contact sample authoring needs neither a device nor the atelier extras."""
import json
import unittest
from unittest.mock import patch

from tinghua.atelier.works import STUDIOS, canvas_for
from tinghua.painting import Painting
from tinghua.studies.samples import sample


class Samples(unittest.TestCase):
    def test_all_materials_compose_without_rendering(self):
        with patch("tinghua.atelier.works._runtime", side_effect=AssertionError):
            for material, (recipe, *_) in STUDIOS.items():
                with self.subTest(material=material):
                    p = sample(material)
                    self.assertIsInstance(p, Painting)
                    self.assertEqual((p.material, p.recipe), (material, recipe))
                    size = () if material == "transfer" else (180, 108)
                    self.assertEqual(p.canvas, canvas_for(material, *size))
                    rows = json.loads(json.dumps(p.actions, allow_nan=False))
                    self.assertIn(len(rows), (2, 3))
                    self.assertEqual(len({a["id"] for a in rows}), len(rows))
                    self.assertEqual([a["kind"] for a in rows],
                                     ["contact", "contact", "share"] if material == "transfer"
                                     else ["contact"] * len(rows))

    def test_angle_edit_is_local(self):
        p = sample("plane")
        row = p.actions[0]
        self.assertEqual((len(row["xy"]), len(row["w"]), len(row["p"])), (4, 2, 4))
        row["params"]["angle"][:] = [.12, .22]
        self.assertEqual(sample("plane").actions[0]["params"]["angle"], [1.2, 1.95])

    def test_print_both_recent_strokes_once(self):
        a, b, press = sample("transfer").actions
        self.assertEqual((a["face"], b["face"]), ("left", "left"))
        self.assertEqual(press["strokes"], [a["id"], b["id"]])
        self.assertEqual((press["donor"], press["target"], press["ratio"]),
                         ("left", "right", .35))
        for mark in (a, b):
            self.assertLessEqual(max(mark["xy"][::2]), 480)

    def test_unknown_material(self):
        with self.assertRaisesRegex(ValueError, "unknown painting material"):
            sample("unknown")


if __name__ == "__main__":
    unittest.main()
