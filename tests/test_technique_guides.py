"""An optional technique is portable without photos, project files or a GPU."""
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tinghua.draw_cli import main
from tinghua.lesson import TECHNIQUES, export


def guide(*args):
    log = StringIO()
    with redirect_stdout(log):
        main(['guide', *args])
    return log.getvalue().strip()


class TechniqueGuides(TestCase):
    def test_portable_with_and_without_source(self):
        self.assertEqual(set(TECHNIQUES), {'passes', 'pace', 'continuity', 'xieyi'})
        with TemporaryDirectory() as folder, patch(
            'tinghua.atelier.works._runtime', side_effect=AssertionError
        ):
            for topic in TECHNIQUES:
                with self.subTest(topic=topic):
                    self.assertIn('guide ' + topic, guide('practice'))
                    page = guide(topic)
                    self.assertTrue(page.startswith('# '))
                    for code in (False, True):
                        d = Path(folder) / (topic + str(code))
                        result = json.loads(guide(topic, '--export', str(d),
                                                  *(['--code'] if code else [])))
                        self.assertEqual(result['topic'], topic)
                        expected = ['README.md', 'gestures.py'] if code else ['README.md']
                        self.assertEqual(result['files'], expected)
                        self.assertEqual(sorted(f.name for f in d.iterdir()), expected)
                        self.assertTrue((d / 'README.md').read_text('utf8').startswith(page))
                        if code:
                            ns = {}
                            exec((d / 'gestures.py').read_text('utf8'), ns)
                            p = ns['build']()
                            self.assertTrue(p.actions)
                            base = import_module('tinghua.studies.lessons.' + topic).build()
                            self.assertEqual((p.actions, p.recipe, p.canvas),
                                             (base.actions, base.recipe, base.canvas))
                            self.assertIsNot(p.actions, ns['build']().actions)

    def test_no_unreviewed_reference_or_partial_output(self):
        with TemporaryDirectory() as folder:
            d = Path(folder) / 'out'
            for topic in TECHNIQUES:
                with self.assertRaisesRegex(ValueError, 'no reviewed originals'):
                    export(topic, d, references=folder, code=True)
                self.assertFalse(d.exists())
