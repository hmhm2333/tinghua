"""Exercise the packaged skill without relying on a particular agent host."""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tinghua.draw_cli import main
from tinghua.frames import redraw


def cli(*args):
    with redirect_stdout(StringIO()) as out:
        main(list(args))
    return out.getvalue()


class PortableSkill(TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))

    def test_sparse_instructions_reach_the_creator(self):
        for call in [('skill',), ('guide', 'motion'), ('guide', 'observation')]:
            text = cli(*call)
            for term in ('Astra', 'assess_sparse', 'feedback', 'reduce_keys'):
                self.assertIn(term, text)

    def test_motion_entry_points_and_requirements(self):
        skill = cli('skill')
        for term in ('tinghua between', 'SourceTake', 'StrokeMotion', 'passage_check',
                     'route_views', 'solve_material', 'SciPy', 'fp64 OpenCL', 'verify=True'):
            self.assertIn(term, skill)

    def test_revision_guidance_points_to_the_bundled_skill(self):
        skill = cli('skill')
        hint = json.loads(cli('agent', '--schema'))['guidance']['revision']
        self.assertIn('tinghua skill', hint)
        self.assertIn('创作原则.md', skill)
        self.assertIn('Work.accept', skill)
        for term in ('approved effects', 'source strokes', 'same scale'):
            self.assertIn(term, hint)
            self.assertIn(term, skill)

    def test_one_text_no_implicit_install_or_overwrite(self):
        text = cli('skill')
        self.assertEqual(list(Path.cwd().iterdir()), [])
        self.assertTrue(text.startswith('---\nname: tinghua\n'))
        destination = Path('test skills/tinghua')
        response = json.loads(cli('skill', '--export', str(destination)))
        self.assertEqual(response['files'], ['SKILL.md'])
        doc = destination / 'SKILL.md'
        self.assertEqual(text, doc.read_text('utf8'))
        doc.write_text('local notes', 'utf8')
        with self.assertRaises(SystemExit):
            cli('skill', '--export', str(destination))
        self.assertEqual(doc.read_text('utf8'), 'local notes')

    def test_published_example_and_detection(self):
        code, = re.findall(r'```python\n(.*?)```', cli('skill'), re.S)
        namespace = {}
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            exec(code, namespace)
            folder = Path('frames')
            self.assertEqual(len(list(folder.glob('*.png'))), 8)
            with self.assertRaises(TypeError):
                redraw(folder, 8, lambda i: b'pixels', verify=True)
            with self.assertRaises(FileExistsError):
                redraw(folder, 8, namespace['draw'])
            with self.assertRaisesRegex(ValueError, 'Frame 1'):
                redraw(folder, 8, lambda i: namespace['draw'](0), verify=True)
            (folder / '000004.png').write_bytes((folder / '000003.png').read_bytes())
            with self.assertRaisesRegex(ValueError, 'Frame 4'):
                redraw(folder, 8, namespace['draw'], verify=True)

    @skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires studio hardware')
    def test_repeated_hold_is_rendered_from_source(self):
        from tinghua.painting import Painting
        calls = []

        def draw(i):
            calls.append(i)
            page = Painting('wash-ink', 90, 70)
            page.stroke('写', '#425146', [14, 60, 29, 25, 61, 34], [1, 4, .4], .7)
            return page

        redraw('hold', 2, draw)
        redraw('hold', 2, draw, verify=True)
        self.assertEqual(calls, [0, 1, 0, 1])
