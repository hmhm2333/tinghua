"""Check live material pixels against independent cold evaluations."""
from contextlib import closing
import os
from pathlib import Path
import tempfile
import unittest

from tinghua import store
from tinghua.actions import evaluate
from tinghua.atelier.works import STUDIOS
from tinghua.desk import Desk
from tinghua.live_work import Frame
from tinghua.material_plan import MaterialPlan
from tinghua.painting import Painting
from tinghua.studies.samples import sample
from tinghua.work import Work


@unittest.skipUnless(os.getenv('TINGHUA_DEVICE') in ('gpu', 'metal'), 'requires a studio GPU')
class StudioPlayback(unittest.TestCase):
    def test_overlapping_contacts_and_atomic_press(self):
        for key in STUDIOS:
            with self.subTest(material=key):
                p = sample(key)
                rgb = evaluate(p.actions, p.canvas, p.recipe, 0)[0]
                blank = evaluate([], p.canvas, p.recipe, 0)[0]
                visible = Frame(b'[]', blank, p.canvas)
                final = Frame(store.encode(p.actions), rgb, p.canvas)
                with closing(MaterialPlan(final, len(p.actions), 0, {}, True, p.recipe)) as plan:
                    for i, row in enumerate(p.actions):
                        motion = None
                        if row['kind'] == 'contact':
                            visible, motion, _ = plan.advance(visible, i, None, .48)
                            self.assertEqual(motion, .48)
                            self.assertEqual(visible.actions[-1]['params']['until'], .48)
                            cold = evaluate(visible.actions, p.canvas, p.recipe, 0)[0]
                            self.assertTrue(cold == visible.rgb, (key, i))
                        else:
                            with self.assertRaisesRegex(ValueError, 'atomic transfer'):
                                plan.advance(visible, i, None, .48)
                        visible, motion, _ = plan.advance(visible, i, motion, 1. if motion else None)
                        self.assertIsNone(motion)
                    self.assertTrue(rgb == visible.rgb)
                    self.assertNotEqual(rgb, blank)

    def test_late_pause_does_not_commit_the_next_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            p = sample('wax')
            path = Path(folder) / 'paper.th'
            blank = Painting('wax', p.canvas.width, p.canvas.height).save(path)
            with closing(Desk(path, continuous=True)) as desk:
                live = desk.live

                def step(op, **kwargs):
                    return live.call(op, frame=live.frame, **kwargs)

                step('start', current=blank.current, edits=[dict(a, op='add', top=True) for a in p.actions])
                old = step('next', fraction=.37)
                shown = live.visible.rgb
                step('next', fraction=.74)
                self.assertNotEqual(shown, live.visible.rgb)
                live.call('pause', frame=old['frame'])
                step('accept')
                reopened = Work.open(path)
                self.assertTrue(shown == reopened.rgb)
                self.assertEqual(reopened.actions[0]['params']['until'], .37)
                step('undo')
                self.assertTrue(live.visible.rgb == blank.rgb)
                step('redo')
                self.assertTrue(live.visible.rgb == shown)
