"""New synthetic drawings only, independent of any production shot."""

import json
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from tinghua import sequence
from tinghua.brush import Stroke
from tinghua.frames import redraw
from tinghua.inbetween import Interval, Take, freeze, review, thaw
from tinghua.model import Canvas
from tinghua.topology import Face, Line, NeedsDrawing, clip, drawing, visible


def square(x=0.0, size=10.0):
    z = x + size
    return (Line([(x, x), (z, x), (z, z), (x, z), (x, x)], "outline"),)


def pair(x):
    a, b = (x, 1), (x, 9)
    return (
        Face("left", [(Line([b, (x - 4, 5), a]), Line([a, b], seam=True))]),
        Face("right", [(Line([a, (x + 4, 5), b]), Line([b, a], seam=True))]),
    )


class Geometry(TestCase):
    def test_sparse_line_through_hole(self):
        cover = Face("mask", [square(), square(3, 4)])
        line = Line([(-2, 5), (12, 5)], "dry", 1.7)
        runs = list(clip(line, [cover]))
        self.assertEqual([p.points[:, 0].tolist() for p in runs], [[-2, 0], [3, 7], [10, 12]])
        self.assertEqual(
            [p.points[:, 0].tolist() for p in clip(line, [cover], inside=True)], [[0, 3], [7, 10]]
        )
        self.assertEqual([(p.style, p.width) for p in runs], [("dry", 1.7)] * 3)
        self.assertEqual([cover.distance((x, 5)) for x in (-2, 0, 1, 5)], [2, 0, -1, 2])
        self.assertEqual(sum((b - a) * dy for a, b, _, dy in cover.spans(1)), 84)
        self.assertFalse(cover.contains((5, 5)))
        self.assertEqual(list(clip(Line([(1, 1), (2, 2)]), [cover])), [])

    def test_dense_runs_convert_to_marks_without_gaps(self):
        path = Line([(i / 4, 1) for i in range(281)])
        runs = list(path.pen_paths())
        canvas = Canvas(80, 10)
        self.assertGreater(len(runs), 1)
        for i, xy in enumerate(runs):
            canvas.mark(str(i), "test", xy)
            if i:
                self.assertEqual(runs[i - 1][-2:], xy[:2])
        self.assertEqual(runs[-1][-2:], [70, 1])
        self.assertEqual(list(Line([(0, 0), (0.1, 0)]).pen_paths()), [])

    def test_shared_edges_do_not_draw(self):
        left, right = pair(10)
        self.assertEqual([owner for owner, _ in visible((left, right))], ["left", "right"])
        for faces in [(left,), (left, left), (left, pair(11)[1])]:
            with self.assertRaises(ValueError):
                drawing(faces)
        wrong = Face(
            "bad", [(Line([(10, 9), (14, 5), (10, 1)]), Line([(10, 1), (10, 9)], seam=True))]
        )
        with self.assertRaises(ValueError):
            drawing([left, wrong])
        middle = Interval(pair(10), pair(20)).draw(0.5)
        self.assertEqual(middle[0].contours[0][1].points[0].tolist(), [15, 1])
        self.assertEqual(freeze(middle), freeze(thaw(json.loads(json.dumps(freeze(middle))))))

    def test_bad_geometry_and_exposure(self):
        for pts in [[(0, 0)], [(0, 0), (np.nan, 2)], [(1, 2), (1, 2)]]:
            with self.assertRaises(ValueError):
                Line(pts)
        with self.assertRaises(ValueError):
            Face("broken", [(Line([(0, 0), (1, 0), (1, 1)]),)])
        with self.assertRaises(ValueError):
            Face("collapsed", [(Line([(0, 0), (1, 0), (0, 0)]),)])
        for keys in [{1: pair(3)}, {0: pair(3), 4: pair(9)}]:
            with self.assertRaises(ValueError):
                Take(keys, 4)
        with self.assertRaises(ValueError):
            Interval(pair(0), pair(1)).draw(-0.1)

    def test_no_silent_guess_when_depth_changes(self):
        a, b = pair(5)
        take = Take({0: (a, b), 2: (b, a)}, 4)
        self.assertIn("depth", take.report()[0]["reason"])
        with self.assertRaises(NeedsDrawing):
            take.pages()
        pages = take.pages(hold=[1])
        self.assertEqual(pages[1], pages[0])
        self.assertEqual(pages[3], pages[2])
        self.assertNotEqual(pages[2], pages[1])
        with self.assertRaises(ValueError):
            take.pages(hold=[2])
        replacement = Take({0: (a, b), 1: pair(8), 2: (b, a)}, 4)
        self.assertEqual(replacement.report(), [])
        self.assertEqual(replacement.pages()[1], freeze(pair(8)))

    def test_advisory_and_optional_solver(self):
        class Cautious(Interval):
            def measures(self):
                return {"rotation": 110.0}

        take = Take({0: pair(6), 4: pair(10)}, 6, solver=Cautious)
        self.assertEqual([r["inspect"] for r in take.report()], [[], ["rotation"], []])
        full = take.pages()
        short = take.pages(hold=[2])
        self.assertEqual(full[2], freeze(pair(8)))
        self.assertEqual(short[2], full[1])
        self.assertEqual(short[3:], full[3:])
        self.assertEqual(review({"visibility": 0.6}, 0.5), ["visibility"])

    def test_review_hold_reopen_and_verify(self):
        canvas = Canvas(24, 16)

        def paint(page):
            strokes = []
            for i, (name, path) in enumerate(visible(thaw(page))):
                mark = canvas.mark(str(i), name, path.points.ravel().tolist(), 1, 0.9, "ink")
                strokes.append(Stroke(mark, (121, 42, 38)))
            return canvas, strokes

        pages = Take({0: pair(6), 3: pair(14)}, 5).pages(hold=[2])
        with TemporaryDirectory() as tmp, patch.dict(os.environ, TINGHUA_DEVICE="cpu"):
            root = Path(tmp)
            token = sequence.propose(root / "proof", paint, pages, focus=lambda p: (2, 0, 18, 12))
            sequence.accept(root / "proof", token, "synthetic fixture")
            saved = sequence.read(root / "proof")
            for verify in (False, True):
                redraw(root / "frames", len(saved), lambda i: paint(saved[i]), verify=verify)
            self.assertEqual(
                sequence.verify_history([root / "proof"], root / "frames/frames.tsv"), 5
            )
            self.assertEqual(
                (root / "frames/000001.png").read_bytes(), (root / "frames/000002.png").read_bytes()
            )


@skipUnless(find_spec("scipy") and find_spec("cv2"), "optional correspondence extension")
class Matching(TestCase):
    def test_phase_and_direction(self):
        from tinghua.correspondence import Interval as Match

        a = Face("shape", [square()])
        b = Face("shape", [(Line([(10, 10), (10, 0), (0, 0), (0, 10), (10, 10)]),)])
        m = Match([a], [b])
        for t in [0.25, 0.5, 0.75]:
            (f,) = m.draw(t)
            self.assertTrue(f.contains((5, 5)))
            self.assertAlmostEqual(f.distance((5, 5)), -5, delta=0.3)
        self.assertIs(m.draw(0)[0], a)
        self.assertIs(m.draw(1)[0], b)

    def test_seam_and_unknown_identity(self):
        from tinghua.correspondence import Interval as Match

        for t in [0.25, 0.5, 0.75]:
            self.assertEqual(len(drawing(Match(pair(3), pair(11)).draw(t))), 2)
        with self.assertRaises(NeedsDrawing):
            Match([Face("front", [square()])], [Face("back", [square()])])

    def test_one_band_to_two_patches(self):
        from tinghua.correspondence import Interval as Match

        before = [Face("band", [square(), square(3, 4)])]

        def split(name, y, z):
            return Face(
                name,
                [
                    (
                        Line([(0, 5), (0, y), (10, y), (10, 5)]),
                        Line([(10, 5), (7, 5)], seam=True),
                        Line([(7, 5), (7, z), (3, z), (3, 5)]),
                        Line([(3, 5), (0, 5)], seam=True),
                    )
                ],
            )

        top = split("far", 0, 3)
        bottom = split("band", 10, 7)
        bottom = Face(
            "band",
            [
                (
                    Line(e.points[::-1], seam=e.seam)
                    for e in (bottom.contours[0][0], *reversed(bottom.contours[0][1:]))
                )
            ],
        )
        for a, b in [(before, [top, bottom]), ([top, bottom], before)]:
            m = Match(a, b)
            self.assertTrue(m.measures()["patches"])
            for t in (0.25, 0.5, 0.75):
                layers = m.draw(t)
                self.assertFalse(any(f.contains((5, 5)) for f in layers))
                self.assertTrue(any(f.contains((2, 2)) for f in layers))


class AgentWorkflow(TestCase):
    def test_cli_guide_and_new_output(self):
        from contextlib import chdir, redirect_stderr, redirect_stdout
        from io import StringIO

        from tinghua.draw_cli import main

        def cli(*args):
            with redirect_stdout(StringIO()) as output:
                main(list(args))
                return output.getvalue()

        with TemporaryDirectory() as tmp, chdir(tmp):
            agent = json.loads(cli("agent", "--schema"))
            work = json.loads(cli("work", "--schema"))
            self.assertEqual(agent["guidance"], work["guidance"])
            self.assertIn("assess_sparse", agent["guidance"]["sparse"])
            self.assertIn("feedback", agent["guidance"]["sparse"])
            self.assertIn("fp64 OpenCL", agent["guidance"]["routing"])
            self.assertIn("SciPy", agent["guidance"]["dependencies"])
            self.assertNotIn("accept", [t["name"] for t in agent["tools"]])
            command = agent["guidance"]["guide"]
            for topic in ("start", "practice", "continuity"):
                self.assertIn(command, cli("guide", topic))
            doc = cli(*command.split()[1:])
            code = doc.split("~~~python\n")[1].split("~~~")[0]
            with redirect_stdout(StringIO()):
                exec(code, {})  # noqa: S102 - exercise the bundled example, never user input
            report = json.loads(cli("between", "keys.json", "--output", "pages.json"))
            self.assertEqual(report["guidance"], agent["guidance"])
            self.assertEqual(report["blocked"], [])
            self.assertEqual(report["checks"], [])
            saved = Path("pages.json").read_bytes()
            self.assertEqual(len(json.loads(saved)), 6)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli("between", "keys.json", "--output", "pages.json")
            self.assertEqual(Path("pages.json").read_bytes(), saved)
            data = json.loads(Path("keys.json").read_text())
            data["keys"][1]["faces"][0]["name"] = "changed"
            Path("bad.json").write_text(json.dumps(data))
            blocked = json.loads(cli("between", "bad.json"))
            self.assertEqual(blocked["blocked"], [1, 2, 3])
            self.assertEqual(blocked["checks"][0]["check"], "draw_or_hold")
            self.assertEqual(blocked["checks"][0]["frames"], [1, 2, 3])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli("between", "bad.json", "--output", "failed.json")
            self.assertFalse(Path("failed.json").exists())
            data["hold"] = [1, 2, 3]
            Path("hold.json").write_text(json.dumps(data))
            result = json.loads(cli("between", "hold.json", "--output", "held.json"))
            self.assertEqual([f["action"] for f in result["frames"]], ["hold"] * 3)

            self.assertEqual(result["checks"][0]["check"], "hold")
            self.assertEqual(result["blocked"], [])

    def test_structure_and_declared_interaction(self):
        a, b = pair(8)
        prop = Face("prop", [square()])
        take = Take({0: (a, b, prop), 1: (a, b, prop)}, 2)
        self.assertEqual(take.structure(), [])
        self.assertEqual(take.structure({1: [("right", "prop", "hold")]}), [])
        (row,) = take.structure({0: [("right", "prop", "touch")], 1: [("right", "prop", "hold")]})
        self.assertEqual(row["faces"], ["prop", "right"])
        self.assertEqual(row["neighbors"], ["left"])
        self.assertEqual(row["contacts_before_only"], [("right", "prop", "touch")])
        self.assertEqual(row["contacts_after_only"], [("right", "prop", "hold")])
        self.assertEqual(row["seam_changes"], [])
        with self.assertRaises(ValueError):
            take.structure({1: [("missing", "prop", "hold")]})
        (row,) = Take({0: (a, b, prop), 1: (a, prop, b)}, 2).structure()
        self.assertEqual(row["layer_reversals"], [("right", "prop")])
        self.assertEqual(row["neighbors"], ["left"])

    def test_selective_disclosure(self):
        from tinghua.inbetween import inspect_take

        a = Face("stroke", [square()])
        shape = Line([(10, 0), (10, 10), (0, 10), (0, 0), (10, 0)], "outline")
        b = Face("stroke", [(shape,)])
        report = inspect_take(
            {
                "count": 5,
                "keys": [{"frame": 0, "faces": freeze([a])}, {"frame": 4, "faces": freeze([b])}],
            }
        )
        self.assertEqual([c["check"] for c in report["checks"]], ["distortion"])
        self.assertEqual(report["checks"][0]["frames"], [1, 2, 3])
        self.assertFalse(report["blocked"])

    def test_probe_degenerate_midpoint(self):
        a = Face("test", [square()])
        b = Face("test", [(Line([(10, 10), (0, 10), (0, 0), (10, 0), (10, 10)], "outline"),)])
        take = Take({0: [a], 2: [b]}, 3)
        self.assertIn("reason", take.report(probe=True)[0])
        with self.assertRaises(NeedsDrawing):
            take.pages()
        self.assertEqual(take.pages(hold=[1])[1], freeze([a]))
