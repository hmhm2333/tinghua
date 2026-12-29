"""Local authoring, isolated calls and data-only replay."""
import json
import os
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from tinghua.model import Canvas, Conflict
from tinghua.motif import Motifs
from tinghua.painting import Painting
from tinghua.work import Work
from tinghua.work_api import edit


example = run_path(str(Path(__file__).resolve().parents[1] / 'examples' / 'motif.py'))
cluster, compose, wave = example['cluster'], example['compose'], example['wave']


def line(x, **options):
    return dict(kind='paint', owner='hand', xy=[x, 3, x+5, 7], w=1, p=.8,
                rgb=[22, 55, 88], **options)


def lines(c, n, options):
    for i in range(n):
        c.emit(line(2+i*4, **options))


class MotifTests(TestCase):
    def test_waves_shrink_only_one_named_call(self):
        p, m = compose()
        before = m.data()['actions']
        self.assertIs(m.actions, p.actions)
        self.assertEqual(len(before), 67)
        first, last = before[0]['id'], before[34]['id']
        self.assertEqual(m.source(first)['maker'], 'wave')
        self.assertEqual(m.source(first)['function'], 'cluster')
        self.assertEqual(m.source(first)['palettes'], {'sea': 1})
        self.assertEqual(m.source(before[-1]['id'])['palettes'], {'sea': 2})
        self.assertIsNone(m.source('glint'))
        change = m.redo('left', n=34)
        self.assertEqual(change.edits, [dict(op='delete', id=last)])
        self.assertEqual(change.actions, before[:34]+before[35:])
        self.assertEqual(edit(before, change.edits), change.actions)
        self.assertEqual(m.data()['actions'], before)
        change.actions[0].clear()
        change.apply()
        self.assertEqual(m.data()['actions'], change.actions)
        self.assertIsNone(m.source(last))
        self.assertEqual(m.source(first)['params']['n'], 34)
        self.assertEqual(m.redo('left', n=35).actions, before)
        self.assertEqual(m.redo('right').edits, [])

    def test_versions_and_local_stream_do_not_depend_on_call_order(self):
        def mark(c):
            c.emit(dict(line(c.rng.randrange(10)), rgb=c.palette('tint')))
        def old(c):
            c.use('mark')
        def new(c):
            c.emit(line(17))
        colors = [2, 7, 23]
        m = Motifs([], seed='one')
        m.palette('tint', colors)
        colors.clear()
        m.define('mark', mark)
        m.define('run', old)
        a = m.call('a', 'run')
        m.palette('tint', [9, 8, 7])
        m.define('mark', new)
        b = m.call('b', 'run')
        m.define('run', new)
        d = m.call('d', 'run')
        self.assertEqual(m.actions[0]['rgb'], [2, 7, 23])
        self.assertEqual(m.source(a[0])['maker_version'], 1)
        self.assertEqual(m.source(b[0])['maker_version'], 2)
        self.assertEqual(m.source(d[0])['version'], 2)
        self.assertEqual(m.redo('a').edits, [])
        self.assertEqual(m.redo('b').edits, [])
        other = Motifs([], seed='one')
        other.palette('tint', [2, 7, 23])
        other.define('run', mark)
        other.call('unrelated', 'run')
        other.call('a', 'run')
        self.assertEqual(other.actions[-1], m.actions[0])

    def test_json_replay_needs_no_functions_and_regeneration_requires_exact_version(self):
        _, m = compose()
        m.define('wave', lambda c: self.fail('wrong version'))
        payload = json.dumps(m.data(), allow_nan=False)
        copy = Motifs.from_data(json.loads(payload))
        self.assertEqual(copy.data(), m.data())
        self.assertEqual(copy.source(copy.actions[0]['id']), m.source(m.actions[0]['id']))
        with self.assertRaisesRegex(ValueError, 'cluster version 1'):
            copy.redo('left')
        copy.define('cluster', cluster, version=1)
        self.assertEqual(copy.define('wave', lambda c: None), 3)
        with self.assertRaisesRegex(ValueError, 'wave version 1'):
            copy.redo('left')
        copy.define('wave', wave, version=1)
        with self.assertRaisesRegex(ValueError, 'already registered'):
            copy.define('wave', wave, version=1)
        self.assertEqual(copy.redo('left', n=34).actions, m.redo('left', n=34).actions)

    def test_live_edits_cover_insert_remove_and_optional_field_removal(self):
        for count, offset in [(1, False), (3, True), (2, False)]:
            with self.subTest(count=count, offset=offset):
                rows = [line(9, id='free')] if offset else []
                m = Motifs(rows)
                m.define('lines', lines)
                opts = {'opacity': .6}
                ids = m.call('lines', 'lines', n=count, options=opts)
                opts.clear()
                self.assertEqual(m.redo('lines').edits, [])
                if count > 1:
                    rows.append(line(12, id='last'))
                for n in [4, 1, 0]:
                    change = m.redo('lines', n=n, options={})
                    self.assertEqual(edit(rows, change.edits), change.actions)
                    change.apply()
                    self.assertEqual(rows, change.actions)
                self.assertIsNone(m.source(ids[0]))

    def test_errors_leave_no_partial_rows_and_stale_changes_cannot_overwrite(self):
        p = Painting('wet-oil', 90, 90)
        def pair(c, x):
            c.stroke('厚', '#736995', [15, 25, 23, 28], 1., .7)
            c.stroke('厚', '#736995', [30, 35, x, 35], 1., .7)
        m = Motifs(p)
        m.define('pair', pair)
        with self.assertRaises(ValueError) as error:
            m.call('first', 'pair', x=100)
        self.assertIn('first (pair), output 2', error.exception.__notes__[0])
        self.assertEqual(p.actions, [])
        m.call('first', 'pair', x=49)
        before = m.data()
        with self.assertRaises(ValueError):
            m.redo('first', x=110)
        with self.assertRaises(ValueError):
            m.call('first', 'pair', x=10)
        self.assertEqual(m.data(), before)
        pending = m.redo('first', x=17)
        p.stroke('厚', '#736995', [30, 35, 60, 35], 1., .7, id='free')
        with self.assertRaises(Conflict):
            pending.apply()
        self.assertEqual(len(p.actions), 3)
        p.actions.insert(1, p.actions.pop())
        with self.assertRaises(Conflict):
            m.redo('first')
        with self.assertRaises(Conflict):
            m.data()

    def test_bad_data_or_duplicate_ids_fail_before_adoption(self):
        _, m = compose()
        for field, value in [('versions', {'wave': 2, 'cluster': 1}),
                             ('palettes', {'sea': 99}), ('ids', ['glint'])]:
            data = m.data()
            data['groups']['left'][field] = value
            with self.assertRaises(ValueError):
                Motifs.from_data(data)
        data = m.data()
        data['code'] = 'unrecognized'
        with self.assertRaises(ValueError):
            Motifs.from_data(data)
        data = m.data()
        del data['groups']['right']['ids']
        with self.assertRaises(ValueError):
            Motifs.from_data(data)
        duplicate = m.redo('left', n=36).actions[35]
        m.actions.append(duplicate)
        with self.assertRaisesRegex(ValueError, 'duplicate action'):
            m.redo('left', n=36)

    def test_ordinary_work_preview_accept_and_reopen(self):
        rows = [line(25, id='free')]
        m = Motifs(rows)
        m.define('lines', lines)
        m.call('test', 'lines', n=3, options={})
        with TemporaryDirectory() as folder:
            path = Path(folder)/'plain.th'
            work = Work.create(path, canvas=Canvas(40, 20), actions=rows)
            change = m.redo('test', n=2)
            trial = work.preview(change.actions)
            self.assertNotEqual(work.rgb, trial.rgb)
            self.assertEqual(work.actions, rows)
            work.accept(trial)
            change.apply()
            self.assertEqual(Work.open(path).actions, rows)
            self.assertEqual(Work.open(path).rgb, trial.rgb)

    @skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu',
                'optional NVIDIA OpenCL materials')
    def test_wet_oil_replay(self):
        p, m = compose()
        with TemporaryDirectory() as folder:
            path = Path(folder)/'wet.th'
            work = p.save(path)
            proposal = m.redo('left', n=34)
            trial = work.preview(proposal.actions)
            self.assertNotEqual(trial.rgb, work.rgb)
            work.accept(trial)
            proposal.apply()
            replay = Work.open(path)
            self.assertEqual(replay.actions, Motifs.from_data(m.data()).actions)
            self.assertEqual(replay.rgb, trial.rgb)
