"""Offline host exchange. Uses the source example and the package under test."""
from argparse import Namespace
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest import TestCase

from tinghua.brush import Stroke
from tinghua.model import Mark
from tinghua.sheet import Sheet

host = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples' / 'agent_handoff.py'))


class Handoff(TestCase):
    def test_private_context_and_fresh_process_commit(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        work = root / '换手 1.th'
        a = Stroke(Mark('a', 'petal', (4, 5, 15, 10), 2, .6), (25, 30, 40))
        b = Stroke(Mark('b', 'leaf', (9, 5, 17, 8), 1, .8), (10, 80, 70))
        original = Sheet.create(work, [a, b])
        args = Namespace(action='brief', work=work, owner='petal')
        brief = host['run'](args)
        self.assertEqual(brief['current'], original.token)
        self.assertEqual(brief['share'], [['a', a.mark.pen, 25, 30, 40, 4, 5, 15, 10]])
        args.if_current = brief['current']
        args.reply = root / 'reply.json'
        args.output = root / 'trial.png'
        args.action = 'preview'
        args.reply.write_text('[["a", 99, 70, 42]]', encoding='utf-8')
        before = work.read_bytes()
        args.confirm = host['run'](args)['confirm']
        self.assertTrue(args.output.is_file())
        self.assertEqual(work.read_bytes(), before)
        args.action = 'apply'
        args.reply.write_text('[["a", 99, 70, 43]]', encoding='utf-8')
        with self.assertRaisesRegex(SystemExit, 'preview changed'):
            host['run'](args)
        self.assertEqual(work.read_bytes(), before)
        args.reply.write_text('[["a", 99, 70, 42]]', encoding='utf-8')
        result = host['run'](args)
        fresh = Sheet.open(work)
        self.assertEqual(fresh.token, result['current'])
        self.assertEqual(tuple(fresh.current.strokes), (Stroke(a.mark, (99, 70, 42)), b))
        with self.assertRaisesRegex(ValueError, 'stale proposal'):
            host['run'](args)

    def test_constrain_reply(self):
        score = [dict(mark=dict(id=k, owner=v), rgb=[1, 2, 3])
                 for k, v in [('a', 'petal'), ('b', 'leaf'), ('c', 'petal')]]
        row = ['a', 8, 9, 10]
        for bad in (None, [], {}, [row, row], [row, ['b', 1, 2, 3]], [['x', 1, 2, 3]],
                    [['a', 0, 0, 256]], [['a', -1, 2, 3]], [['a', True, 2, 3]],
                    [['a', 1.5, 2, 3]], [['a', 1, 2, 3, 'path']], [{'run': 'x'}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                host['merge'](score, 'petal', bad)
        self.assertEqual(score[0]['rgb'], [1, 2, 3])
