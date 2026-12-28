"""Construction and editing of the optional swatches require no renderer."""
from math import pi
from unittest import TestCase

from tinghua.painting import Painting
from tinghua.studies.palettes import graphite, lingnan, vuillard


class Palettes(TestCase):
    def test_swatches_are_independent_and_editable(self):
        for module, material, owners in (
            (vuillard, "plane", {"field", "drag", "fragment"}),
            (lingnan, "fine-silk", {"bloom", "pool", "powder", "thread"}),
            (graphite, "graphite", {"edge", "tone", "accent"}),
        ):
            with self.subTest(material=material):
                p = module.swatch()
                self.assertIsInstance(p, Painting)
                self.assertEqual(p.material, material)
                self.assertEqual({a["owner"] for a in p.actions}, {"kit." + n for n in owners})
                other = module.swatch()
                self.assertEqual(other.actions, p.actions)
                p.actions[0]["p"] = (.1,)
                self.assertNotEqual(other.actions, p.actions)

    def test_field_tracks_direction_and_taper(self):
        p = Painting("plane", 96, 96)
        key = vuillard.field(p, "#795644", [24, 15, 24, 77], 24, tilt=.1, taper=.5)
        row, = p.actions
        self.assertEqual((row["id"], row["brush"]), (key, "排"))
        self.assertEqual(row["params"]["angle"], [pi - .1, pi + .1])
        self.assertEqual(row["w"], (.5, .25))
        self.assertEqual(row["p"], (.82, .64, .69, .86))

    def test_silk_loads_and_custom_path(self):
        p = Painting("fine-silk", 96, 96)
        xy = [12, 64, 32, 58, 50, 35]
        for stroke, depth, spread in (
            (lingnan.bloom, 1.25, .29), (lingnan.pool, .26, .73), (lingnan.powder, .50, .71)
        ):
            key = stroke(p, "#bf4754", xy, 4)
            row = p.actions[-1]
            self.assertEqual((row["id"], row["brush"]), (key, "晕"))
            self.assertEqual(row["load"]["depth"], depth)
            self.assertEqual(row["params"]["spread"], spread)
        lingnan.thread(p, "#783446", xy, 1, depth=.4, pressure=(.55, .18))
        xy[0] = 35
        line = p.actions[-1]
        self.assertEqual((line["brush"], line["xy"][0]), ("游", 12))
        self.assertEqual((line["load"]["depth"], line["p"]), (.4, (.55, .18)))

    def test_graphite_defaults_do_not_inherit_swatch_pressure(self):
        p = Painting("graphite", 96, 96)
        for stroke, pen, width, pressure in (
            (graphite.tone, "side", 4, (.07, .24, .14, .05)),
            (graphite.edge, "hb", .62, (.14, .54, .32, .07)),
            (graphite.accent, "coal", .65, (.22, .76, .34)),
        ):
            key = stroke(p, [10, 60, 41, 23])
            row = p.actions[-1]
            self.assertEqual((row["id"], row["pen"]), (key, pen))
            self.assertEqual((row["w"], row["p"]), ((width,), pressure))
            self.assertNotIn("load", row)
