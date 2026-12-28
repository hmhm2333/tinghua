"""Source-level checks only. No renderer, device or files required."""
from unittest import TestCase

from tinghua.painting import Painting
from tinghua.studies.palettes import graphite, ink, silk
from tinghua.work_api import edit


class LinePractice(TestCase):
    def test_swatches_make_fresh_source_strokes(self):
        for module, material, brushes in (
            (ink, "ink", {"扫", "渴"}), (silk, "silk", {"勾", "晕"})
        ):
            with self.subTest(material=material):
                a, b = module.swatch(), module.swatch()
                self.assertIsInstance(a, Painting)
                self.assertEqual(a.material, material)
                self.assertEqual({r["brush"] for r in a.actions}, brushes)
                self.assertEqual(a.actions, b.actions)
                a.actions[0]["load"]["depth"] = .01
                self.assertNotEqual(a.actions, b.actions)

    def test_light_sweep_keeps_contact(self):
        p = Painting("ink", 96, 96)
        xy = [14, 79, 32, 38, 78, 15]
        for depth in (1.6, .32):
            ink.sweep(p, "#183533", xy, depth=depth)
        a, b = p.actions
        for key in ("xy", "w", "p", "brush"):
            self.assertEqual(a[key], b[key])
        self.assertEqual(b["load"], dict(a["load"], depth=.32))
        self.assertEqual(a["load"]["depth"], 1.6)

    def test_single_marks_and_local_edits(self):
        for material, mark, tool in (
            ("graphite", graphite.hatch, "hb"), ("graphite", graphite.lift, "lift"),
            ("ink", ink.scuff, "渴"), ("silk", silk.outline, "勾"), ("silk", silk.wash, "晕"),
        ):
            with self.subTest(tool=tool):
                p = Painting(material, 96, 96)
                args = () if material == "graphite" else ("#426563",)
                options = {"spread": .24} if mark is silk.wash else {}
                key = mark(p, *args, [11, 80, 68, 21], w=.8, pressure=(.7, .2), **options)
                row, = p.actions
                self.assertEqual(row.get("brush", row["pen"]), tool)
                self.assertEqual((row["id"], row["w"], row["p"]), (key, (.8,), (.7, .2)))
                self.assertEqual(row.get("params", {}), options)
                self.assertEqual("load" in row, material != "graphite")
                rows = edit(p.actions, [{"id": key, "xy": [14, 80, 68, 21]}])
                self.assertEqual(rows[0]["xy"][0], 14)
                self.assertEqual(row["xy"][0], 11)
                self.assertEqual(edit(rows, [{"id": key, "op": "delete"}]), [])
