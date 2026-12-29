"""Same-path ink studies use ordinary contacts and require no renderer."""
from inspect import getsource
from unittest import TestCase
from unittest.mock import patch

from tinghua.curves import Curve
from tinghua.motif import Motifs
from tinghua.painting import Painting
from tinghua.studies.lessons import passes
from tinghua.studies.palettes.ink import scuff, sweep


class PassesTest(TestCase):
    def test_standalone_source_builds_fresh_ink_contacts(self):
        source = getsource(passes)
        with patch('tinghua.atelier.works._runtime', side_effect=AssertionError):
            ns = {}
            with patch.object(Painting, '__init__', side_effect=AssertionError):
                exec(source, ns)
            p = ns['build']()
            self.assertEqual((p.material, p.canvas.paper, p.recipe), ('ink', 'xuan', 6))
            self.assertEqual([a['brush'] for a in p.actions], ['扫', '渴'])
            self.assertEqual(p.actions, passes.build().actions)
            self.assertIsNot(p.actions, ns['build']().actions)

    def test_single_passes_can_change_side_span_and_order(self):
        p = Painting('ink', 128, 96)
        curve = Curve([10, 40, 110, 40])
        dry = passes.along(p, curve, scuff, '#212631', start=.75, end=.25,
                           offset=[4, 0, -2], n=3, w=[.4, .2], pressure=.31, depth=.9)
        self.assertEqual(len(p.actions), 1)
        a = p.actions[0]
        self.assertEqual((a['id'], a['brush']), (dry, '渴'))
        self.assertEqual(a['xy'], (85, 44, 60, 40, 35, 38))
        self.assertEqual((a['w'], a['p'], a['load']['depth']), ((.4, .2), (.31,), .9))
        wet = passes.along(p, curve, sweep, '#375b62', offset=-3, n=2)
        b = p.actions[1]
        self.assertEqual((b['id'], b['brush'], b['xy']), (wet, '扫', (10, 37, 110, 37)))
        self.assertNotEqual(a['load']['pigment'], b['load']['pigment'])

    def test_redo_bends_both_paths_or_changes_one_load_in_isolation(self):
        book = Motifs(Painting('ink', 180, 108), seed=11)
        book.define('pair', passes.paired)
        broad = dict(color='#375b62', depth=.48)
        dry = dict(color='#212631', start=.1, end=.9, offset=[1, 3, 1])
        book.call('one', 'pair', spine=[16, 72, 60, 35, 145, 45], broad=broad, dry=dry)
        book.call('other', 'pair', spine=[20, 92, 71, 77, 139, 79], broad=broad, dry=dry)
        before = book.data()['actions']
        spine = [16, 75, 92, 63, 130, 16]
        bend = book.redo('one', spine=spine).actions
        curve = Curve(spine)
        for i, xy in enumerate([curve.track(), curve.track([1, 3, 1], .1, .9)]):
            self.assertNotEqual(before[i]['xy'], xy)
            self.assertEqual(bend[i], dict(before[i], xy=xy))
        self.assertEqual(bend[2:], before[2:])
        load = book.redo('one', broad=dict(broad, depth=1.4)).actions
        self.assertEqual(load[0], dict(before[0], load=dict(before[0]['load'], depth=1.4)))
        self.assertEqual(load[1:], before[1:])
        self.assertEqual(book.actions, before)

    def test_bad_interval_does_not_leave_a_partial_group(self):
        book = Motifs(Painting('ink', 128, 96))
        book.define('pair', passes.paired)
        with self.assertRaisesRegex(ValueError, 'distinct start and end'):
            book.call('one', 'pair', spine=[10, 40, 110, 40], broad=dict(color='#375b62'),
                      dry=dict(color='#212631', start=.5, end=.5))
        self.assertEqual(book.actions, [])
