"""Plain-paper progress is a stop on the full contact path, not a new Mark."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua import actions, agent, brush
from tinghua.brush import Stroke, render
from tinghua.model import Canvas
from tinghua.pen_motion import frames, prefix, steps
from tinghua.sheet import Sheet, compare
from tinghua.work import Work


class PlainPrefix(TestCase):
    def setUp(self):
        self.c = Canvas(240, 100, (480, 220))
        self.s = Stroke(self.c.mark('a', 'g', [8, 70, 85, 20, 121, 78, 215, 55],
                                    [1, 14, 3, 8], [.03, .91, .16, 1], 'dry'),
                        (7, 34, 65), .63)

    def test_long_single_span_and_dab(self):
        c = Canvas(1024, 60, (1024, 60))
        s = Stroke(c.mark('line', 'g', [4, 20, 1004, 20], [2, 14], [.04, 1]), self.s.rgb)
        self.assertEqual(s.load(), dict(rgb=list(s.rgb), opacity=1.))
        self.assertNotIn('until', actions.paint(s))
        self.assertIs(prefix(s, c, 1), s)
        self.assertIs(type(steps(s, c)), int)
        self.assertGreater(steps(s, c), 12)
        self.assertEqual(len(frames(s, c)), 12)
        half = prefix(s, c, .5)
        self.assertIs(half.mark, s.mark)
        np.testing.assert_allclose(brush._stroke_path(half, c),
                                   [[4, 20, .8, .04], [504, 20, 7.4, .52]])
        self.assertEqual(len({render([prefix(s, c, i/16)], c) for i in range(1, 17)}), 16)
        zoom = Canvas(1, 1, (256, 256))
        dab = Stroke(zoom.mark('dot', 'g', [0, 0, .5, 0]), s.rgb)
        self.assertEqual(steps(dab, zoom), 1)

    def test_original_contacts_and_pixels(self):
        c = self.c
        under = Stroke(c.mark('base', 'g', [10, 48, 230, 48], 14, 1), (25, 70, 40))
        full = brush._path(self.s.mark, c)
        lengths = np.linalg.norm(np.diff(full[:, :2], axis=0), axis=1)
        i = len(full) * 2 // 3
        fraction = float((lengths[:i].sum() + lengths[i]*.37) / lengths.sum())
        expected = np.vstack([full[:i+1], full[i]*.63 + full[i+1]*.37])

        def start(image):
            return np.frombuffer(image, np.uint8).reshape(220, 480, 3)[:, :120]

        for pen in ('ink', 'side', 'dry', 'lift'):
            s = replace(self.s, mark=replace(self.s.mark, pen=pen))
            part = prefix(s, c, fraction)
            path = brush._stroke_path(part, c)
            np.testing.assert_array_equal(path[:-1], full[:i+1])
            np.testing.assert_allclose(path[-1], expected[-1], atol=1e-10)
            rgb = render([under, part], c)
            complete = render([under, s], c)
            self.assertTrue(rgb != complete)
            np.testing.assert_array_equal(start(rgb), start(complete))
            # Feed a frozen contact sequence to the CPU as an independent
            # reference for either backend, keeping the base stroke intact.
            with patch.dict(os.environ, TINGHUA_DEVICE='cpu'), patch.object(
                    brush, '_path', side_effect=[brush._path(under.mark, c), expected]):
                self.assertTrue(rgb == render([under, s], c))

    def test_reversal_preserves_the_turn_and_composites_once(self):
        c = self.c
        for pen in ('ink', 'side', 'dry'):
            s = Stroke(c.mark('fold', 'g', [10, 30, 210, 30, 10, 30], 7, 1, pen),
                       self.s.rgb, .45)
            outward = prefix(s, c, .5)
            back = prefix(s, c, .75)
            path = brush._stroke_path(back, c)
            self.assertAlmostEqual(path[:, 0].max(), 420)
            self.assertAlmostEqual(path[-1, 0], 220)
            self.assertTrue(render([back], c) == render([outward], c) == render([s], c))

    def test_halfway_at_a_dry_turn_has_no_spurious_cap(self):
        c = self.c
        s = Stroke(c.mark('fold', 'g', [14, 18, 121, 69, 14, 18],
                          [2, 13, 2], [.1, .9, .1], 'dry'), (1, 2, 3))
        full = brush._path(s.mark, c)
        outward = full[:len(full)//2+1]
        part = prefix(s, c, .5)
        np.testing.assert_array_equal(brush._stroke_path(part, c), outward)
        with patch.object(brush, '_path', return_value=outward):
            expected = render([s], c)
        self.assertTrue(render([part], c) == expected)

    def test_saved_prefix_edit_and_action_conversion(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / 'partial.th'
        s = prefix(self.s, self.c, .42)
        self.assertEqual(steps(s, self.c), 1)
        self.assertIs(prefix(s, self.c, .9), s)
        self.assertEqual(frames(s, self.c), (s,))
        original = Sheet.create(path, [s], canvas=self.c)
        self.assertEqual(Sheet.open(path).current, original.current)
        work = root / 'copy.th'
        Work.copy_sheet(path, work)
        copied = Work.open(work)
        self.assertEqual(actions.stroke_of(copied.actions[0], self.c), s)
        self.assertTrue(copied.rgb == original.current.rgb)
        for fields, expected in [({'opacity': .1}, .42), ({'until': .73}, .73), ({'until': None}, None)]:
            req = dict(op='preview', current=Sheet.open(path).token, edits=[dict(id='a', **fields)])
            trial = agent.handle(path, req)
            agent.handle(path, dict(req, op='accept', confirm=trial['confirm']), allow_accept=True)
            current = Sheet.open(path).current
            self.assertEqual(current.strokes, (replace(s, opacity=.1, until=expected),))
            self.assertTrue(current.rgb == render(current.strokes, self.c))
        self.assertNotIn('until', current.strokes[0].score())
        self.assertEqual(Sheet.open(path).undo().strokes[0].until, .73)
        self.assertIsNone(Sheet.open(path).redo().strokes[0].until)

    def test_comparison_binds_the_stop_even_when_pixels_match(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'clear.th'
        s = replace(self.s, opacity=0, until=.25)
        sheet = Sheet.create(path, [s], canvas=self.c)
        first = compare(path)
        sheet.accept(sheet.preview([replace(s, until=.75)]))
        second = compare(path)
        self.assertTrue(first.local.rgb == second.local.rgb)
        self.assertNotEqual(first.token, second.token)

    def test_invalid_stops_and_materials(self):
        for bad in (0, -.1, 1.1, True, '1', float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                prefix(self.s, self.c, bad)
            with self.assertRaises(ValueError):
                replace(self.s, until=bad)
        with self.assertRaises(ValueError):
            prefix(self.s, self.c, None)
        for paper in ('graphite', 'oil', 'xuan'):
            c = replace(self.c, paper=paper)
            self.assertEqual(steps(self.s, c), 1)
            with self.assertRaisesRegex(ValueError, 'plain'):
                prefix(self.s, c, .5)
            part = replace(self.s, until=.2)
            with self.assertRaisesRegex(ValueError, 'plain'):
                render([part], c)
            with self.assertRaisesRegex(ValueError, 'plain'):
                actions.stroke_of(actions.paint(part), c)
