"""The same fibre wash from an editable work, a running desk and a cold reopen."""
from contextlib import closing
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tinghua.actions import evaluate
from tinghua.desk import Desk
from tinghua.observe import observe
from tinghua.painting import Painting
from tinghua.studies.samples import sample
from tinghua.work import Work


class Wash(unittest.TestCase):
    def test_explicit_recipe(self):
        self.assertEqual(Painting('wash-ink').recipe, 21)
        self.assertEqual(Painting('ink').recipe, 6)
        self.assertEqual(Painting('wash-ink').canvas.pixels, (1280, 720))


@unittest.skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu',
                     'requires a studio GPU')
class WashReplay(unittest.TestCase):
    def setUp(self):
        self.p = sample('wash-ink')
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'rain.th'

    def draw(self, rows):
        rgb, _, issues = evaluate(rows, self.p.canvas, self.p.recipe, 0)
        self.assertFalse(issues)
        return rgb

    def test_prewet_is_clear_but_changes_next_wash(self):
        first, second = self.p.actions
        first['load']['depth'] = 0
        self.assertEqual(self.draw([first]), self.draw([]))
        self.assertNotEqual(self.draw([first, second]), self.draw([second]))

    def test_unsupported_options_do_not_change_recipe(self):
        from tinghua.atelier.wash import Player
        for section, option, value in [('params', 'settle', 1), ('load', 'mode', 'glaze')]:
            rows = deepcopy(self.p.actions)
            rows[0][section][option] = value
            with self.assertRaisesRegex(ValueError, 'wash-ink'):
                Player(rows, self.p.canvas)

    def test_priming_and_trials_leave_the_same_final_wetness(self):
        from tinghua.atelier.wash import Player
        rows = self.p.actions
        with closing(Player(rows[:1], self.p.canvas)) as player:
            player.prime(1)
            player.extend(rows[1:])
            a = player.advance(.35)[-1]
            b = player.advance(.7)[-1]
            self.assertNotEqual(a, b)
            self.assertEqual(player.advance()[-1], self.draw(rows))
        rows[1]['params']['until'] = .35
        self.assertEqual(a, self.draw(rows))

    def test_accept_earlier_visible_frame_reopen_undo_and_resume(self):
        w = Painting('wash-ink', 180, 108).save(self.path)
        edits = [dict(a, op='add', top=True) for a in self.p.actions]
        with closing(Desk(self.path, continuous=True)) as desk:
            live = desk.live

            def step(op, **kw):
                return live.call(op, frame=live.frame, **kw)

            step('start', current=w.current, edits=edits)
            first = step('next')
            self.assertTrue(first['in_stroke'])
            rgb = live.visible.rgb
            step('next')
            live.call('pause', frame=first['frame'])
            step('accept')
            saved = Work.open(self.path)
            self.assertEqual(saved.rgb, rgb)
            self.assertEqual(len(saved.actions), 1)
            self.assertLess(saved.actions[0]['params']['until'], 1)
            self.assertEqual(observe(saved, points=[[155, 57]])['points'][0]['candidate_ids'], [])
            step('undo')
            self.assertEqual(live.visible.rgb, w.rgb)
            step('redo')
            self.assertEqual(live.visible.rgb, rgb)
        self.assertEqual(Work.open(self.path).rgb, rgb)
