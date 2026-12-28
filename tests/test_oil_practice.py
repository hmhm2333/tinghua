"""Wet-oil studies can be composed and revised without a renderer."""
from unittest import TestCase

from tinghua.painting import Painting
from tinghua.studies.palettes import monet, oil, vangogh
from tinghua.work_api import edit


class OilPractice(TestCase):
    def test_shared_tools_and_independent_paintings(self):
        for study in (vangogh, monet):
            with self.subTest(study=study.__name__):
                p = study.swatch()
                self.assertIsInstance(p, Painting)
                self.assertEqual(p.material, "wet-oil")
                self.assertEqual({a["brush"] for a in p.actions}, {"横", "厚", "挑"})
                other = study.swatch()
                self.assertEqual(p.actions, other.actions)
                p.actions[0]["p"] = (.2,)
                self.assertNotEqual(p.actions, other.actions)

    def test_single_contacts_with_custom_pressure_and_load(self):
        p = Painting("wet-oil", 96, 64)
        xy = [8, 36, 42, 16, 82, 40]
        for tool, brush, width, peak in (
            (oil.sweep, "横", 21, 3), (oil.turn, "厚", 8, 4), (oil.ridge, "挑", 5, 5)
        ):
            key = tool(p, "#ac8342", xy, width, pressure=(.6, .25),
                       depth=.9, thickness=1.3, wipe=0)
            a = p.actions[-1]
            self.assertEqual((a["id"], a["brush"], max(a["w"])), (key, brush, peak))
            self.assertEqual((a["xy"], a["p"]), (tuple(xy), (.6, .25)))
            self.assertEqual(a["load"]["depth"], .9)
            self.assertEqual(a["params"], dict(thickness=1.3, wipe=0))
        self.assertEqual(len(p.actions), 3)

    def test_light_study_can_extend_just_the_cool_edge(self):
        rows = monet.swatch().actions
        edge = next(a for a in rows if a["id"] == "s7")
        self.assertEqual((edge["brush"], edge["xy"][-2:]), ("厚", (96, 65)))
        xy = [23, 72, 56, 70, 81, 64, 125, 63, 184, 53]
        revised = edit(rows, [dict(id="s7", xy=xy)])
        self.assertEqual(revised, [dict(a, xy=xy) if a == edge else a for a in rows])
