"""Exercise material papers through saved work, the CLI and both host APIs."""
from contextlib import closing, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tinghua import agent, saved
from tinghua.brush import Stroke, render
from tinghua.draw_cli import main
from tinghua.model import Canvas, Conflict
from tinghua.realtime import Live
from tinghua.sheet import Sheet, compare


def cli(*args):
    out = StringIO()
    with redirect_stdout(out):
        main(list(map(str, args)))
    return json.loads(out.getvalue())


def strokes(c, pen):
    a = c.mark("a", "patch", [4, 8, 16, 22, 27, 6], [2, 5, 1], [.25, .96, .5], pen)
    b = c.mark("b", "patch", [1, 15, 30, 15], 4, .8, pen)
    return (Stroke(a, (210, 55, 12), .91, None if c.paper == "graphite" else .8, [-.2, .7]),
            Stroke(b, (16, 80, 207), .76))


class Materials(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_formats_and_replay(self):
        for canvas, version in [(Canvas(), 7), (Canvas(10, 10), 8)]:
            path = self.root / f"{version}.th"
            Sheet.create(path, canvas=canvas)
            self.assertEqual(saved.history(path)["format"], version)
            self.assertNotIn("paper", cli("score", path)["canvas"])
        for kind, pen in [("graphite", "coal"), ("xuan", "split"), ("oil", "blade")]:
            with self.subTest(paper=kind):
                path = self.root / f"{kind}.th"
                c = Canvas(32, 24, (96, 80), kind)
                a, b = strokes(c, pen)
                sheet = Sheet.create(path, (a, b), canvas=c)
                original = sheet.current
                self.assertEqual(saved.history(path)["format"], 9)
                self.assertEqual(saved.raster(path), (0, c, original.rgb))
                self.assertEqual(original.rgb[:96*4*3], bytes([255]) * (96*4*3))
                with patch.dict(os.environ, TINGHUA_DEVICE="cpu"):
                    cold = Sheet.open(path)
                    self.assertEqual(cold.current, original)
                    revised = cold.accept(cold.preview([replace(a, opacity=.25), b]))
                self.assertNotEqual(revised.rgb, original.rgb)
                self.assertEqual(Sheet.open(path).undo(), original)
                self.assertEqual(Sheet.open(path).redo(), revised)
                pair = compare(path, pixels=(64, 48))
                self.assertEqual(pair.local.canvas.paper, kind)
                self.assertEqual(pair.local.rgb, render(revised.strokes, pair.local.canvas))
                self.assertEqual(Sheet.open(path).current, revised)

    def test_agent_preserves_load_and_binds_confirmation(self):
        path = self.root / "x.th"
        c = Canvas(32, 24, paper="xuan")
        a, b = strokes(c, "split")
        token = Sheet.create(path, (a, b), canvas=c).token
        params = dict(current=token, edits=[dict(id="a", rgb=[12, 100, 53])])
        proof = agent.handle(path, dict(op="preview", **params))["confirm"]
        with self.assertRaises(Conflict):
            agent.handle(path, dict(op="accept", current=token, confirm=proof,
                                    edits=[dict(id="a", charge=.7)]), allow_accept=True)
        agent.handle(path, dict(op="accept", **params, confirm=proof), allow_accept=True)
        data = agent.handle(path, dict(op="strokes", groups=["patch"]))
        self.assertEqual(data["strokes"][0]["charge"], .8)
        self.assertEqual(data["strokes"][0]["angle"], [-.2, .7])
        live = Live(path)
        live.call("say", frame=live.frame, text="dry out")
        self.assertEqual(live.request()["strokes"][0]["charge"], .8)
        with self.assertRaises(ValueError):
            live.call("reply", frame=live.frame, edits=[dict(id="a", charge=0),
                      dict(id="b", pen="blade")], note="")
        live.call("reply", frame=live.frame, edits=[dict(id="a", charge=0)], note="")
        live.call("next", frame=live.frame)
        live.call("accept", frame=live.frame)
        self.assertEqual(Sheet.open(path).current.rgb, render([], c))

    def test_cli_full_cycle(self):
        path, score = self.root / "o.th", self.root / "score.json"
        info = cli("new", path, "--paper", "oil", "--design", 32, 24, "--ground", 16, 45, 50)
        self.assertEqual(info["canvas"]["ground"], [16, 45, 50])
        self.assertEqual(Sheet.open(path).current.rgb, bytes((16, 45, 50))*64*48)
        self.assertIn("blade", info["canvas"]["pens"])
        a, b = strokes(Canvas(32, 24, paper="oil"), "blade")
        score.write_text(json.dumps([a.score(), b.score()]), encoding="utf8")
        args = (path, score, "--if-current", info["current"])
        preview = cli("preview", *args, "--output", self.root / "test.png")
        cli("apply", *args, "--confirm", preview["confirm"])
        self.assertEqual(cli("score", path)["score"], json.loads(score.read_bytes()))
        cli("export", path, "--output", self.root / "saved.png")
        self.assertEqual((self.root / "test.png").read_bytes(), (self.root / "saved.png").read_bytes())
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA user_version=8")
        with self.assertRaises(ValueError):
            Sheet.open(path)

    def test_nonsensical_controls_and_paper_mismatch(self):
        c = Canvas(32, 24, paper="graphite")
        a, _ = strokes(c, "coal")
        for args in [dict(angle=[True]), dict(angle=[0]*33), dict(charge=-1), dict(charge=2)]:
            with self.assertRaises(ValueError):
                replace(a, **args)
        with self.assertRaises(ValueError):
            Canvas(paper="xuan", ground=(3, 3, 3))
        with self.assertRaises(ValueError):
            render([replace(a, charge=1)], c)
        wide = Stroke(c.mark("wide", "g", [2, 7, 22, 8], 120), (0, 0, 0))
        self.assertNotEqual(render([wide], c), render([], c))
        for item in (wide, a):
            with self.assertRaises(ValueError):
                render([item])
