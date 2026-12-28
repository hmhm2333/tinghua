"""Projection and guide access without sample subjects or gallery assets."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

from tinghua.draw_cli import main
from tinghua.model import Canvas
from tinghua.studies.techniques.projection import project


class Projection(unittest.TestCase):
    def setUp(self):
        self.canvas = Canvas(157, 109)
        opts = dict(yaw=[0], tilt=[0], w=[1], p=[.5], pen="hb", face=False, edge=False)
        self.back = dict(opts, id=1, group="rear", xyz=[[-105, 0, -12], [105, 0, -12]], radius=0)
        self.front = dict(opts, id=2, group="front", xyz=[[0, -26, 5], [0, 26, 5]], radius=9)

    def view(self):
        return list(project(self.canvas, [self.back, self.front], 0, pitch=0))

    def test_crossing_and_group_clearance(self):
        a, b, c = self.view()
        self.assertLess(max(a.mark.xy[::2]), min(b.mark.xy[::2]))
        self.assertGreaterEqual(min(a.mark.xy[::2]), 0)
        self.assertLessEqual(max(b.mark.xy[::2]), self.canvas.width)
        self.back.update(group="x", clearance=30)
        self.front.update(group="y")
        self.assertEqual([a.mark.xy, b.mark.xy, c.mark.xy], [s.mark.xy for s in self.view()])
        self.front.update(group="x")
        self.assertEqual(len(self.view()), 2)

    def test_invalid_input(self):
        self.front.update(radius=-1)
        with self.assertRaises(ValueError):
            self.view()
        self.back.update(xyz=[[0, 0, 1]] * 2)
        with self.assertRaisesRegex(ValueError, "adjacent"):
            self.view()

    def test_offline_guides(self):
        for args, title in (([], "从空白纸作画"), (["ink"], "墨纸"),
                            (["silk"], "绢与油彩"), (["pastel"], "六种纸")):
            out = StringIO()
            with redirect_stdout(out):
                main(["guide", *args])
            self.assertIn(title, out.getvalue())
