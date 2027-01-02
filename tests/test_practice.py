from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tinghua.curves import Curve
from tinghua.draw_cli import main
from tinghua.painting import Painting
from tinghua.studies.techniques.tracks import track_edits
from tinghua.work_api import edit


class Practice(TestCase):
    def setUp(self):
        self.axis = [8,38,31,17,58,34]
        self.revised = [8,38,31,21,58,34]
        self.tracks = {"a":{}, "b":{"offset":[3,5]}, "c":{"offset":-2,"start":.6}}
        self.painting = Painting("graphite", 64, 64)
        for key, kw in self.tracks.items():
            self.painting.stroke("side", None, Curve(self.axis).track(**kw), 1, .45, id=key)

    def test_geometry_only_reversible_and_independent(self):
        rows = self.painting.actions
        rows[0]["p"] = [.8,.4]
        self.assertEqual(track_edits(rows, self.axis, self.axis, self.tracks), [])
        edits = track_edits(rows, self.axis, self.revised, self.tracks)
        self.assertEqual([e["id"] for e in edits], list(self.tracks))
        self.assertTrue(all(set(e) == {"id","xy"} for e in edits))
        revised = edit(rows, edits)
        self.assertEqual(revised[0]["p"], [.8,.4])
        back = track_edits(revised, self.revised, self.axis, self.tracks)
        self.assertEqual(json.loads(json.dumps(rows)), json.loads(json.dumps(edit(revised, back))))

    def test_detach_missing_and_hand_revised(self):
        rows = self.painting.actions
        with self.assertRaisesRegex(ValueError, "c: missing"):
            track_edits(rows[:2], self.axis, self.revised, self.tracks)
        rows[2]["xy"] = [3,4,5,6]
        with self.assertRaisesRegex(ValueError, "c: path changed"):
            track_edits(rows, self.axis, self.revised, self.tracks)
        del self.tracks["c"]
        revised = edit(rows, track_edits(rows, self.axis, self.revised, self.tracks))
        self.assertEqual(revised[2], rows[2])
        self.assertNotEqual(revised[0], rows[0])

    def cli(self, *args):
        with redirect_stdout(StringIO()) as stream:
            main(list(args))
        return stream.getvalue()

    def test_practice_discovery(self):
        data = json.loads(self.cli("studies"))
        self.assertEqual(len(data["palettes"]), 8)
        self.assertIn(dict(name="xieyi", material="ink", guide="xieyi"), data["palettes"])
        self.assertEqual(self.cli("guide", "graphite"), self.cli("guide"))
        guide = self.cli("guide", "practice")
        for row in data["palettes"]:
            self.assertIn("guide "+row["guide"], guide)
            self.assertIn("swatch "+row["name"], self.cli("guide", row["guide"]))
            with patch.object(Painting, "preview", return_value={}) as render:
                result = json.loads(self.cli("swatch", row["name"], "new.png"))
                self.assertEqual(result["material"], row["material"])
                render.assert_called_once_with(Path("new.png"))
        with self.assertRaises(SystemExit):
            self.cli("swatch", "lingnan", "new.th")

    def test_material_discovery(self):
        self.assertIn("tinghua sample", self.cli("guide", "start"))
        self.assertIn("tinghua sample", self.cli("guide", "samples"))
        for material in json.loads(self.cli("studies"))["materials"]:
            with patch.object(Painting, "preview", return_value={}) as render:
                result = json.loads(self.cli("sample", material, "paper.png"))
                self.assertEqual(result["material"], material)
                self.assertGreater(result["count"], 0)
                render.assert_called_once_with(Path("paper.png"))

    def test_review_cli(self):
        from tinghua.work import Work
        with TemporaryDirectory() as folder:
            a = Path(folder) / "a.th"
            Work.create(a)
            original = a.read_bytes()
            out = str(a.with_suffix(".png"))
            args = ["review", str(a), out, "--mirror", "--box", "2","2","33","30",
                    "--mask","7","5","9","8","--compare",str(a)]
            result = json.loads(self.cli(*args))
            self.assertEqual(result["snapshot"], result["compare_snapshot"])
            self.assertTrue(result["readonly"] and result["mirror"] and result["pixel_mask"])
            self.assertEqual(a.read_bytes(), original)
            with self.assertRaises(SystemExit):
                self.cli(*args)
