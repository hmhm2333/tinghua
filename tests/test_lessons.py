"""Creator handoffs stay small, opt-in, offline and independent of rendering."""
from contextlib import redirect_stdout
from hashlib import sha256
from importlib import import_module, resources
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tinghua.draw_cli import main
from tinghua.lesson import export
from tinghua.studies.lessons import READINGS


class LessonTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dest = self.root / 'out'

    def test_no_dependencies_or_pictures_in_reading(self):
        with patch('tinghua.atelier.works._runtime', side_effect=AssertionError):
            for topic in READINGS:
                path = self.root / topic
                result = export(topic, path)
                self.assertEqual(result['files'], ['README.md'])
                self.assertEqual(list(path.iterdir()), [path / 'README.md'])
                self.assertIn('未附', (path / 'README.md').read_text('utf8'))

    def test_snippets_match_library_without_rendering(self):
        sizes = dict(graphite=20, ink=6, silk=15, lingnan=14, monet=17,
                     script=13, vuillard=11, vangogh=17)
        self.assertEqual(READINGS.keys(), sizes.keys())
        with patch('tinghua.atelier.works._runtime', side_effect=AssertionError):
            for topic, recipe in sizes.items():
                with self.subTest(topic=topic):
                    path = self.root / topic
                    export(topic, path, code=True)
                    # Only exercise this package's own source in the test.
                    ns = {}
                    exec((path / 'gestures.py').read_text('utf8'), ns)
                    p = ns['build']()
                    if topic in ('vangogh', 'vuillard'):
                        base = import_module('tinghua.studies.palettes.' + topic).swatch()
                    else:
                        base = import_module('tinghua.studies.lessons.' + topic).build()
                    self.assertEqual(p.recipe, recipe)
                    self.assertTrue(p.actions)
                    self.assertEqual(p.actions, base.actions)
                    self.assertIsNot(p.actions, ns['build']().actions)
                    self.assertEqual(sorted(x.name for x in path.iterdir()), ['README.md','gestures.py'])

    def test_only_reviewed_bytes_cross_the_boundary(self):
        src = self.root / 'ink'
        src.mkdir()
        data = {'1.jpg': b'one', '2.jpg': b'two', 'SOURCES.md': b'notes'}
        manifest = ''.join(f'{sha256(v).hexdigest()}  ink/{k}\n' for k,v in data.items())
        for k,v in data.items():
            (src/k).write_bytes(v)
        (src/'old.png').write_bytes(b'not part of the selection')
        (src/'danger.py').write_text('raise Exception', 'utf8')
        with patch('tinghua.lesson.files') as pkg:
            pkg.return_value.joinpath.return_value.read_text.return_value = manifest
            export('ink', self.dest, self.root)
            fresh = self.root / 'fresh'
            self.assertEqual({p.name:p.read_bytes() for p in (self.dest/'originals').iterdir()}, data)
            for k,v in data.items():
                (src/k).write_bytes(v+b'changed')
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    export('ink', fresh, self.root)
                self.assertFalse(fresh.exists())
                (src/k).write_bytes(v)
            with self.assertRaisesRegex(ValueError, 'no reviewed'):
                export('script', fresh, self.root)
            (src/'1.jpg').unlink()
            with self.assertRaises(FileNotFoundError):
                export('ink', fresh, self.root)
            self.assertFalse(fresh.exists())

    def test_packaged_checksums_are_complete(self):
        index = resources.files('tinghua').joinpath('guides','originals.sha256').read_text('utf8')
        groups = {}
        for row in index.splitlines():
            digest, name = row.split('  ')
            self.assertRegex(digest, '^[0-9a-f]{64}$')
            group, leaf = name.split('/')
            self.assertIn(group, READINGS)
            groups.setdefault(group, []).append(leaf)
        self.assertTrue({'vangogh','vuillard'} <= groups.keys())
        for names in groups.values():
            self.assertEqual(sorted(Path(n).stem for n in names), ['1','2','SOURCES'])

    def test_cli_new_directory_only_and_known_topics(self):
        args = ['guide','ink-study','--export',str(self.dest),'--code']
        buf = StringIO()
        with redirect_stdout(buf):
            main(args)
        self.assertEqual(json.loads(buf.getvalue())['topic'], 'ink')
        before = (self.dest / 'README.md').read_bytes()
        for bad in [args, ['guide','--code'], ['guide','wax','--export',str(self.root/'x')],
                    ['guide','practice','--references',str(self.root)]]:
            with self.assertRaises(SystemExit):
                main(bad)
        self.assertEqual(before, (self.dest/'README.md').read_bytes())
        self.assertFalse((self.root/'x').exists())
        with self.assertRaises(ValueError):
            export('../../private', self.root/'other', code=True)
