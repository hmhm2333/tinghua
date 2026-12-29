"""Exercise the examples printed by the installed creator guides."""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tinghua.draw_cli import main
from tinghua.painting import Painting
from tinghua.work import Work


def cli(*args):
    with redirect_stdout(StringIO()) as out:
        main(list(args))
    return out.getvalue()


def blocks(topic, language="python"):
    return re.findall(r"```" + language + r"\n(.*?)```", cli("guide", topic), re.S)


class GuideEntry(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(folder))

    def test_borrow_one_exported_function(self):
        # Load only the package's own freshly exported lesson.
        cli("guide", "ink-study", "--export", "ink-notes", "--code")
        gestures = ModuleType("gestures")
        exec(Path("ink-notes/gestures.py").read_text("utf8"), vars(gestures))
        with patch.dict("sys.modules", gestures=gestures), patch.object(
                Painting, "preview", autospec=True) as preview:
            exec(blocks("practice")[0], {})
        dark, pale = [c.args[0].actions for c in preview.call_args_list]
        self.assertEqual(len(dark), 1)
        self.assertGreater(dark[0]["load"]["depth"], pale[0]["load"]["depth"])
        dark[0]["load"]["depth"] = pale[0]["load"]["depth"]
        self.assertEqual(dark, pale)

    def test_removal_example_matches_schema_and_keeps_other_strokes(self):
        from tinghua.work_api import edit
        request = json.loads(blocks("start", "json")[1])
        schema = json.loads(cli("work", "--schema"))
        self.assertIn(json.dumps(request["edits"][0], separators=(",", ":")), schema["proposal"])
        keep = {"id": "keep"}
        self.assertEqual(edit([keep, {"id": "arc"}], request["edits"]), [keep])

    @skipUnless(os.getenv("TINGHUA_DEVICE") == "gpu", "requires atelier and OpenCL")
    def test_preview_and_handoff(self):
        exec(blocks("start")[0], {})
        before = Work.open("arc.th")
        request = json.loads(blocks("start", "json")[0])
        request["current"] = before.current
        args = ("work", "arc.th", "--request", "request.json", "--only", "arc")
        path = Path("request.json")
        path.write_text(json.dumps(request), "utf8")
        trial = json.loads(cli(*args, "--output", "trial.png"))
        self.assertFalse(trial["conflicts"])
        self.assertTrue(trial["image_changed"])
        self.assertEqual(Work.open("arc.th").current, before.current)
        request.update(op="accept", confirm=trial["confirm"])
        path.write_text(json.dumps(request), "utf8")
        saved = json.loads(cli(*args, "--allow-accept"))
        after = Work.open("arc.th")
        self.assertNotEqual(after.current, before.current)
        self.assertEqual(after.current, saved["current"])
        self.assertEqual(after.actions[0]["p"], request["edits"][0]["p"])
        cli("review", "arc.th", "saved.png")
        self.assertEqual(Path("saved.png").read_bytes(), Path("trial.png").read_bytes())

    @skipUnless(os.getenv("TINGHUA_DEVICE") == "gpu", "requires atelier and OpenCL")
    def test_studio_trials(self):
        ns = {}
        with redirect_stdout(StringIO()):
            for source in blocks("studio"):
                exec(source, ns)
        self.assertEqual(Work.open("arc.th").actions[0]["id"], "arc")
        self.assertGreater(ns["result"]["change"]["inside_pixels"], 0)
        self.assertEqual(len(ns["change"].actions), 8)
        self.assertEqual(Work.open("trial.th").actions, [])
