"""Synthetic .th works only. No image library or renderer in the fixture."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from tinghua import store
from tinghua.saved import history, picture


class SavedTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / '画 #1.th'
        self.db = self.enterContext(closing(sqlite3.connect(self.path)))
        pack = store.Pack()
        paper = pack.json('paper', {'kind': 'colour'})
        load = pack.json('load', {'colour': 'blue'})
        stroke = pack.json('stroke', {'id': 'a', 'load': load})
        tiles = [pack.put('rgb', b''.join(bytes((x, y, row)) * 96 for row in range(80)))
                 for y in range(9) for x in range(10)]
        black = pack.put('rgb', bytes(96 * 80 * 3))
        with self.db as db:
            store.create_schema(db)
            db.execute(f'PRAGMA user_version={store.IMPRINT}')
            db.execute("INSERT INTO document VALUES('doc',?)", (paper,))
            for n, parent in enumerate((None, 0, 1, 1)):
                data = dict(document='doc', paper=paper, snapshot=n, parent=parent,
                            strokes=[stroke] if n else [], png='a' * 64)
                if n == 0:
                    data['legacy'] = dict(png=data['png'], palette=None)
                else:
                    data['tiles'] = tiles if n == 1 else [black] * 90
                key = pack.json('version', data)
                db.execute('INSERT INTO revisions VALUES(?,?,?)', (n, parent, key))
            pack.write(db)
            db.execute('INSERT INTO history VALUES(0,0),(1,1),(2,3)')
            db.execute("INSERT INTO head VALUES(1,1,'private',0,4,0,1,'private request')")
            db.execute("INSERT INTO operations VALUES('op',0,1,1,'edit','private edit')")

    def test_current_redo_branch_and_privacy(self):
        before = self.path.read_bytes()
        self.assertEqual(history(self.path), dict(format=store.IMPRINT, current=1, versions=[
            dict(snapshot=0, parent=None, strokes=0, available=False),
            dict(snapshot=1, parent=0, strokes=1, available=True),
            dict(snapshot=2, parent=1, strokes=1, available=True),
            dict(snapshot=3, parent=1, strokes=1, available=True),
        ]))
        n, rgb = picture(str(self.path))
        self.assertEqual(n, 1)
        self.assertIs(type(rgb), bytes)
        self.assertEqual(rgb, b''.join(bytes((x, row // 80, row % 80)) * 96
                                       for row in range(720) for x in range(10)))
        self.assertEqual(picture(self.path, 2), (2, bytes(960 * 720 * 3)))
        self.assertEqual(self.path.read_bytes(), before)

    def test_current_without_pixels_does_not_fall_back_to_another_version(self):
        with self.db as db:
            db.execute('UPDATE head SET pos=0')
        self.assertEqual(history(self.path)['current'], 0)
        with self.assertRaisesRegex(ValueError, 'no saved RGB'):
            picture(self.path)
        self.assertEqual(picture(self.path, 3)[0], 3)

    def test_missing_or_invalid_selection(self):
        with self.assertRaisesRegex(ValueError, 'no saved RGB'):
            picture(self.path, 0)
        with self.assertRaisesRegex(ValueError, 'unknown snapshot'):
            picture(self.path, 4)
        for n in (-1, True, 1.0, '1', 2**63):
            with self.subTest(n=n), self.assertRaises(ValueError):
                picture(self.path, n)
        missing = self.path.with_name('missing.th')
        for read in (history, picture):
            with self.assertRaises(FileNotFoundError):
                read(missing)
        self.assertFalse(missing.exists())

    def check_failure(self, reason):
        for read in (history, picture):
            with self.subTest(read=read), self.assertRaisesRegex(ValueError, reason):
                read(self.path)

    def test_broken_redo_chain(self):
        with self.db as db:
            db.execute('UPDATE history SET snapshot=0 WHERE pos=2')
        self.check_failure('broken undo chain')

    def test_missing_load(self):
        with self.db as db:
            db.execute("DELETE FROM blocks WHERE kind='load'")
        self.check_failure('missing load block')

    def test_corrupt_tile(self):
        with self.db as db:
            db.execute("UPDATE blocks SET size=size+1 WHERE kind='rgb'")
        self.check_failure('corrupt rgb block')

    def test_valid_blocks_with_invalid_manifest_or_tile(self):
        with self.db as db:
            key, = db.execute('SELECT manifest FROM revisions WHERE id=1').fetchone()
            data = store.Reader(db).json('version', key)
            pack = store.Pack()
            short = pack.put('rgb', b'bad')
        for change, reason in ((dict(parent=None), 'identity mismatch'),
                               (dict(tiles=[]), 'invalid RGB tiles'),
                               (dict(tiles=[short] * 90), 'invalid RGB tile size')):
            with self.db as db:
                key = pack.json('version', data | change)
                pack.write(db)
                db.execute('UPDATE revisions SET manifest=? WHERE id=1', (key,))
            self.check_failure(reason)
