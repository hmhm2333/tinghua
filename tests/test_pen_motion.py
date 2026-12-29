"""Plain-paper prefix geometry and persistence through the normal drawing API."""
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from tinghua.brush import Stroke, _path, _smooth, render
from tinghua.model import Canvas, DEFAULT
from tinghua.pen_motion import frames
from tinghua.sheet import Sheet


def line(xy, canvas=DEFAULT, **kwargs):
    return Stroke(canvas.mark('stroke', 'artist', xy, **kwargs), (30, 90, 120), .47)


class MotionTests(TestCase):
    def test_straight_tip_and_profiles_use_distance(self):
        s = line([10, 40, 11, 40, 310, 40], w=(1, 13), p=(.1, 1))
        stages = frames(s, DEFAULT)
        self.assertIsInstance(stages, tuple)
        self.assertEqual(len(stages), 12)
        self.assertIs(stages[-1], s)
        for i, step in enumerate(stages, 1):
            m = step.mark
            self.assertEqual((m.id, m.owner, step.load()), ('stroke', 'artist', s.load()))
            self.assertEqual(m.xy[:2], (10, 40))
            self.assertAlmostEqual(m.xy[-2], 10 + 25*i)
            self.assertAlmostEqual(m.w[-1], 1 + i)
            self.assertAlmostEqual(m.p[-1], .1 + .9*i/12)

    def test_curved_tip_uses_full_brush_parameter_not_arc_fraction(self):
        c = Canvas(800, 100, (1200, 450))
        s = line([500, 80, 620, 0, 740, 80], c, w=(.1, 14, 2), p=(.015, .8, .3))
        stages = frames(s, c)
        target = _path(s.mark, c)
        arc = np.r_[0., np.cumsum(np.hypot(*np.diff(target[:, :2], axis=0).T))]
        for i, step in enumerate(stages[:-1], 1):
            stop = arc[-1]*i/len(stages)
            expected = [np.interp(stop, arc, axis) for axis in target.T[:2]]
            tip = _path(step.mark, c)[-1]
            np.testing.assert_allclose(tip[:2], expected, atol=1e-7)
            # x is linear in the engine parameter on this symmetric curve.
            u = (step.mark.xy[-2]-500)/240
            for values, actual, tol in [(s.mark.w, step.mark.w, .16), (s.mark.p, step.mark.p, .03)]:
                t, v = _smooth(np.array([0., .5, 1.]), np.array(values)[:, None], tol)
                self.assertAlmostEqual(actual[-1], np.interp(u, t, v[:, 0]))
        self.assertLess(stages[2].mark.xy[-1], 36)  # not the straight chord

    def test_reversal_keeps_turn_and_pressure_on_both_passes(self):
        s = line([10, 40, 160, 40, 10, 40], p=(.1, 1))
        stages = frames(s, DEFAULT)
        self.assertAlmostEqual(stages[5].mark.xy[-2], 160)
        self.assertAlmostEqual(stages[2].mark.xy[-2], stages[8].mark.xy[-2])
        self.assertLess(stages[2].mark.p[-1], stages[8].mark.p[-1])
        for step in stages[6:]:
            self.assertIn(160, step.mark.xy[::2])
        near = line([0, 0, 119.9, 0, 0, 0, .2, 0.6])
        # A tip less than .5 past a turn must not cut back across the turn.
        self.assertEqual(frames(near, DEFAULT)[5].mark.xy[-2:], (119.9, 0.))

    def test_dabs_scale_fit_and_materials(self):
        for c in (DEFAULT, Canvas(1, 1, (256, 256)), Canvas(paper='xuan')):
            s = line([0, 0, .5, 0], c)
            self.assertEqual(frames(s, c), (s,))
        c = Canvas(paper='graphite')
        s = line([0, 0, 300, 180], c, pen='hb')
        self.assertEqual(frames(s, c), (s,))
        s = line([20, 20, 120, 20])
        self.assertEqual(len(frames(s, Canvas(pixels=(960, 36)))), 1)
        self.assertGreater(len(frames(s, DEFAULT)), len(frames(s, Canvas(pixels=(480, 360)))))

    def test_linear_two_point_pressure_and_zoomed_short_legs(self):
        c = Canvas(2, 1, (1000, 500))
        s = line([0, 0, 2, 0], c, p=(1, .015), w=(14, .1))
        stages = frames(s, c)
        self.assertGreater(len(stages), 1)
        for step in stages:
            u = step.mark.xy[-2] / 2
            self.assertGreaterEqual(u, .25)
            self.assertAlmostEqual(step.mark.p[-1], 1-.985*u)
            self.assertAlmostEqual(step.mark.w[-1], 14-13.9*u)
        folded = line([0, 0, .5, 0, 0, 0, .5, 0], c)
        parts = frames(folded, c)
        self.assertEqual([step.mark.xy for step in parts],
                         [folded.mark.xy[:n] for n in (4, 6, 8)])

    def test_dense_control_limits(self):
        xy = [v for i in range(32) for v in (i*10, 80*(i%2))]
        stages = frames(line(xy, w=[.1, 14]*16, p=[1, .015]*16), DEFAULT)
        for step in stages:
            m = step.mark
            pts = list(zip(m.xy[::2], m.xy[1::2]))
            self.assertLessEqual(max(len(pts), len(m.w), len(m.p)), 32)
            self.assertTrue(all(dist(a, b) >= .5 for a, b in zip(pts, pts[1:])))

    def test_preview_replace_accept_and_reopen(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        c = Canvas(630, 120, (315, 90))
        under = Stroke(c.mark('base', 'artist', [490, 60, 620, 60], w=14), (80, 10, 0))
        for pen in ('ink', 'side', 'dry', 'lift'):
            path = root / f'{pen}.th'
            sheet = Sheet.create(path, [under], canvas=c)
            s = line([500, 62, 560, 45, 610, 62], c, w=(1, 8, 2), p=(.1, 1, .2), pen=pen)
            stages = frames(s, c)
            self.assertGreater(len(stages), 1)
            for step in stages:
                draft = sheet.preview([under, step])
                self.assertTrue(draft.rgb == render([under, step], c))
            self.assertTrue(draft.rgb == render([under, s], c))
            self.assertEqual(Sheet.open(path).current.strokes, (under,))
            half = sheet.preview([under, stages[0]])
            self.assertTrue(half.rgb != draft.rgb)
            sheet.accept(half)
            reopened = Sheet.open(path)
            self.assertEqual(reopened.current, half)
            over = Stroke(c.mark('over', 'artist', [550, 10, 550, 100], w=6), (15, 70, 20))
            items = (*half.strokes, over)
            reopened.accept(reopened.preview(items))
            self.assertTrue(Sheet.open(path).current.rgb == render(items, c))
