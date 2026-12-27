"""Acceptance tests using only the package under test, NumPy and the standard library."""
from contextlib import closing, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tinghua import saved, store
from tinghua.brush import Stroke, render
from tinghua.demo import flower, recolor
from tinghua.draw_cli import main
from tinghua.model import Mark, Conflict
from tinghua.sheet import Sheet, compare

A = Stroke(Mark('one','stem',(120,80,140,160),4,.8), (13,119,92))
B = Stroke(Mark('two','leaf',(139,140,222,126),(2,7,1),.7,'side'), (55,99,131))


class Alpha(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.file = self.root / '纸上 #1.th'

    def cli(self, *args):
        buf = StringIO()
        with redirect_stdout(buf):
            main([str(a) for a in args])
        return json.loads(buf.getvalue())

    def test_propose_reject_then_branch(self):
        s = Sheet.create(self.file)
        initial = self.file.read_bytes()
        bad = s.preview([B])
        s.reject(bad)
        with self.assertRaises(Conflict):
            s.accept(bad)
        stale = s.preview([B])
        fresh = s.preview([A])
        with self.assertRaises(Conflict):
            s.accept(stale)
        self.assertEqual(initial, self.file.read_bytes())
        s.accept(fresh)
        self.assertEqual(Sheet.open(self.file).current, fresh)
        self.assertEqual(saved.pick(self.file, 120, 80)[1].geometry_owner, 'stem')
        s.accept(s.preview([B, A]))
        s.undo()
        self.assertEqual(saved.picture(self.file), (1, fresh.rgb))
        s.redo()
        self.assertEqual(Sheet.open(self.file).current.strokes, (B, A))
        s.undo()
        s.accept(s.preview([A, B]))
        self.assertEqual(s.snapshot, 3)
        self.assertEqual(saved.picture(self.file, 2)[1], render([B,A]))
        with self.assertRaises(ValueError):
            s.redo()
        self.assertEqual([v['parent'] for v in saved.history(self.file)['versions']], [None,0,1,1])

    def test_stale_writer_and_invalid_reuse(self):
        first = Sheet.create(self.file)
        other = Sheet.open(self.file)
        draft = first.preview([A])
        with self.assertRaises(Conflict):
            other.accept(draft)
        other.accept(other.preview([B]))
        with self.assertRaises(Conflict):
            first.accept(draft)
        with self.assertRaises(ValueError):
            other.preview([A,A])
        with self.assertRaises(FileExistsError):
            Sheet.create(self.file)
        self.assertEqual(Sheet.open(self.file).current.strokes, (B,))

    def test_saved_after_different_render_requires_explicit_copy(self):
        here = Sheet.create(self.file, [A])
        old = self.file.read_bytes()
        mismatch = render([B])
        with patch('tinghua.sheet.render', return_value=mismatch):
            with self.assertRaisesRegex(ValueError, 'replay differs'):
                Sheet.open(self.file)
            self.assertEqual(saved.picture(self.file)[1], here.current.rgb)
            pair = compare(self.file)
            self.assertEqual(pair.local.rgb, mismatch)
            self.assertNotEqual(pair.local.rgb, pair.saved.rgb)
            proof = self.cli('compare', self.file, '--output', self.root/'side')
            self.assertFalse(proof['identical'])
            copy = self.root/'second.th'
            self.cli('copy', self.file, '--output', copy, '--confirm', proof['confirm'])
            self.assertEqual(Sheet.open(copy).current.rgb, mismatch)
        with self.assertRaises(SystemExit):
            self.cli('copy', self.file, '--output', self.root/'wrong.th', '--confirm', proof['confirm'])
        self.assertFalse((self.root/'wrong.th').exists())
        self.assertEqual(old, self.file.read_bytes())

    def test_old_and_new_writers_cannot_mix(self):
        Sheet.create(self.file)
        with self.assertRaises(ValueError):
            store.connect(self.file)
        with closing(sqlite3.connect(self.file)) as db:
            db.execute('PRAGMA user_version=6')
        with self.assertRaises(ValueError):
            Sheet.open(self.file)

    def test_geometry_and_damaged_data(self):
        Sheet.create(self.file, [A, replace(B, mark=replace(A.mark, id='two', owner='sky'))])
        self.assertEqual(saved.pick(self.file,120,80)[1].status, 'ambiguous')
        with closing(sqlite3.connect(self.file)) as db, db:
            db.execute("DELETE FROM blocks WHERE kind='rgb'")
        with self.assertRaises(ValueError):
            Sheet.open(self.file)
        with self.assertRaises(SystemExit):
            self.cli('export', self.file, '--output', self.root/'missing.png')
        self.assertFalse((self.root/'missing.png').exists())

    def test_no_replace_on_late_create(self):
        with self.assertRaises(FileExistsError):
            with store.destination(self.file) as stage:
                stage.write_bytes(b'first')
                self.file.write_bytes(b'other creator')
        self.assertEqual(self.file.read_bytes(), b'other creator')

    def test_cli_confirmation_binds_data_and_observed_version(self):
        token = self.cli('new', self.file)['current']
        score = self.root/'order.json'
        score.write_text(json.dumps([asdict(A)]), encoding='utf8')
        args = [self.file, score, '--if-current', token]
        view = self.cli('preview', *args, '--output', self.root/'view.png')
        self.assertEqual(self.cli('history', self.file)['current'], 0)
        score.write_text(json.dumps([asdict(B)]), encoding='utf8')
        with self.assertRaises(SystemExit):
            self.cli('apply', *args, '--confirm', view['confirm'])
        score.write_text(json.dumps([asdict(A)]), encoding='utf8')
        changed = self.cli('apply', *args, '--confirm', view['confirm'])
        self.assertEqual(changed['snapshot'], 1)
        self.assertEqual(self.cli('pick', self.file, 120, 80)['geometry']['geometry_owner'], 'stem')
        self.assertEqual(self.cli('score', self.file)['score'], json.loads(score.read_bytes()))
        with self.assertRaises(SystemExit):
            self.cli('apply', *args, '--confirm', view['confirm'])
        undone = self.cli('undo', self.file, '--if-current', changed['current'])
        self.assertEqual(undone['snapshot'], 0)
        self.cli('redo', self.file, '--if-current', undone['current'])
        self.cli('export', self.file, '--output', self.root/'result.png')
        self.assertEqual((self.root/'result.png').read_bytes(), (self.root/'view.png').read_bytes())

    def test_bad_input_does_not_persist(self):
        s = Sheet.create(self.file, [A])
        initial = self.file.read_bytes()
        for data in ('[] trailing', '[{"mark":{}}]', '[]'*4300000):
            score = self.root/'bad.json'
            score.write_text(data, encoding='utf8')
            with self.assertRaises(SystemExit):
                self.cli('preview', self.file, score, '--output', self.root/'bad.png',
                         '--if-current', s.token)
        self.assertEqual(initial, self.file.read_bytes())

    def test_large_create_score_and_replacement(self):
        def rows():
            for i in range(2050):
                yield replace(A, mark=replace(A.mark,id=f'a{i}'), opacity=0)
            yield B
        Sheet.create(self.file, rows())
        data = self.cli('score', self.file)
        self.assertEqual(len(data['score']), 2051)
        self.assertEqual(data['score'][-1]['mark']['id'],B.mark.id)
        data['score'][-1]['rgb'] = [230,10,100]
        path = self.root/'many.json'
        path.write_text(json.dumps(data['score']),encoding='utf8')
        opts = (self.file,path,'--if-current',data['current'])
        view = self.cli('preview',*opts,'--output',self.root/'many.png')
        self.cli('apply',*opts,'--confirm',view['confirm'])
        self.assertEqual(Sheet.open(self.file).current.strokes[-1].rgb,(230,10,100))

    def test_preview_bound_and_newer_work_on_same_path(self):
        s = Sheet.create(self.file)
        from itertools import repeat
        with self.assertRaises(ValueError):
            s.preview(repeat(A))
        draft = s.preview([A])
        self.file.rename(self.root/'saved.th')
        replacement = Sheet.create(self.file, [B])
        with self.assertRaises(Conflict):
            s.accept(draft)
        self.assertEqual(Sheet.open(self.file).current, replacement.current)

    def test_example_is_local_and_editable(self):
        original = flower()
        modified = recolor(original)
        self.assertEqual([s.mark for s in original], [s.mark for s in modified])
        self.assertEqual({a.mark.owner for a,b in zip(original,modified) if a!=b}, {'poppy'})
        s = Sheet.create(self.file, original)
        new = s.preview(modified)
        self.assertNotEqual(new.rgb, s.current.rgb)
        s.accept(new)
        self.assertEqual(Sheet.open(self.file).current, new)
