"""Recipe 2 xuan at the work boundary and at the kernel boundary."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua import _opencl, saved, wet_runtime
from tinghua.actions import evaluate
from tinghua.model import Canvas, Conflict
from tinghua.work import Work

C = Canvas(110, 60, (220, 120), 'xuan')
WET = dict(kind='wet', id='water', box=[10, 5, 48, 55], water=.9)
LINE = dict(kind='paint', id='stroke', owner='first', pen='ink', xy=[6, 30, 104, 30],
            w=5, p=.87, rgb=[10, 16, 50], tool='brush')


def run(actions, canvas=C):
    rgb, info, conflicts = evaluate(actions, canvas, 2, 0)
    if conflicts:
        raise AssertionError(conflicts)
    return rgb, info


def array(rgb):
    return np.frombuffer(rgb, np.uint8).reshape(120, 220, 3)


class WetTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))/'xuan.th'

    def test_same_rgb_distinct_proofs_and_replay(self):
        w = Work.create(self.path, canvas=C)
        dry = w.preview([LINE])
        a = w.preview([WET])
        b = w.preview([dict(WET, box=[60, 5, 98, 55])])
        self.assertEqual(w.rgb, a.rgb)
        self.assertEqual(a.rgb, b.rgb)
        self.assertNotEqual(a.confirm, b.confirm)
        self.assertNotEqual(a.info['water_sha256'], b.info['water_sha256'])
        self.assertEqual(a.info['wet_pixels'], 76*100)
        with self.assertRaises(Conflict):
            w.accept(a)
        w.reject(b)
        self.assertEqual(w.preview([LINE]).rgb, dry.rgb)
        w.accept(w.preview([WET]))
        w = Work.open(self.path)
        self.assertEqual(w.info['water_sha256'], a.info['water_sha256'])
        stained = w.preview([*w.actions, LINE])
        changes = np.any(array(dry.rgb) != array(stained.rgb), axis=2)
        self.assertGreater(changes[:, 30:80].sum(), 40)
        self.assertFalse(changes[:, 120:].any())
        self.assertTrue(changes[:51, :100].any())
        w.accept(stained)
        self.assertEqual(Work.open(self.path).rgb, stained.rgb)
        w.undo()
        self.assertEqual(w.rgb, a.rgb)
        self.assertEqual(w.info['water_sha256'], a.info['water_sha256'])
        w.redo()
        self.assertEqual(w.rgb, stained.rgb)

    def test_follow_is_resolved_before_wetting(self):
        anchor = dict(LINE, id='anchor', xy=[10, 8, 14, 8], w=1)
        moved = dict(anchor, xy=[60, 8, 64, 8])
        follow = dict(WET, follow='anchor', origin=[10, 8])
        self.assertEqual(run([anchor, WET, LINE]), run([anchor, follow, LINE]))
        self.assertNotEqual(run([moved, WET, LINE])[0], run([moved, follow, LINE])[0])
        self.assertEqual(run([moved, dict(WET, box=[60,5,98,55]), LINE]),
                         run([moved, follow, LINE]))

    def test_tool_belongs_to_brush_not_owner(self):
        dip = dict(kind='dip', id='d', tool='brush', amount=.75)
        blot = dict(kind='blot', id='b', tool='brush', amount=.5)
        lead = dict(LINE, id='one', xy=[1, 10, 109, 10])
        other = dict(LINE, owner='second')
        self.assertEqual(run([dip, blot])[1]['tools'], {'brush': .25})
        self.assertEqual(run([blot, dip])[1]['tools'], {'brush': .75})
        self.assertEqual(run([lead, LINE]), run([lead, other]))
        seq = [dip, blot, lead]
        used, info = run([*seq, other])
        fresh, new = run([*seq, dict(other, tool='new')])
        self.assertNotEqual(fresh, used)
        self.assertLess(info['tools']['brush'], new['tools']['brush'])
        self.assertLess(new['tools']['brush'], .25)
        self.assertGreater(new['tools']['new'], .75)
        self.assertEqual(fresh, run([*seq, dict(other, charge=1)])[0])
        self.assertEqual(run([dict(blot, amount=1), LINE])[0], run([])[0])
        self.assertEqual(run([dip, dict(LINE, opacity=0, charge=0)]), run([dip]))

    def test_brush_profiles_drying_and_edges(self):
        choices = [run([dict(LINE, pen=p)])[0] for p in ('ink','side','split','wash','dry')]
        self.assertEqual(len(set(choices)), 5)
        self.assertNotEqual(run([dict(LINE, pen='side', angle=[0])])[0],
                            run([dict(LINE, pen='side', angle=[1.5])])[0])
        away = [dict(LINE, id=str(i), xy=[75,4,95,5], w=1) for i in range(11)]
        self.assertEqual(run([WET, *away, LINE])[0], run([*away, LINE])[0])
        c = Canvas(110, 60, (220, 160), 'xuan')
        rgb, info = run([dict(WET, box=[0,0,110,60])], c)
        self.assertEqual(rgb[:220*20*3], b'\xff'*(220*20*3))
        self.assertEqual(info['wet_pixels'], 220*120)
        self.assertEqual(run([WET, dict(LINE, pen='lift')])[0], run([])[0])

    def test_unavailable_and_build_failure(self):
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            ref = run([WET, LINE])
        with patch.object(_opencl, '_probe', return_value=(None, 'no fp64')):
            with patch.dict(os.environ, TINGHUA_DEVICE='auto'):
                rgb, info = run([WET, LINE])
                self.assertEqual(rgb, ref[0])
                self.assertEqual(info['reason'], 'no fp64')
                self.assertEqual(info['backend'], 'cpu')
            with patch.dict(os.environ, TINGHUA_DEVICE='gpu'):
                with self.assertRaises(_opencl.Unavailable):
                    run([WET])
        with patch.dict(os.environ, TINGHUA_DEVICE='auto'), \
             patch.object(_opencl, '_probe', return_value=(object(), None)), \
             patch.object(wet_runtime, '_program', side_effect=RuntimeError('bad kernel')):
            with self.assertRaisesRegex(RuntimeError, 'bad kernel'):
                run([WET])

    def test_gpu_equivalence_and_failed_trial(self):
        with patch.dict(os.environ, TINGHUA_DEVICE='auto'):
            engine, reason = _opencl.select()
            if engine is None:
                self.skipTest(reason)
        items = [WET]+[dict(LINE, id=p, pen=p, xy=[0,3,70,42,108,1],
                            angle=[-.64,.2], w=[2,9,4], p=[.35,.89,.74])
                       for p in ('wash','dry','side','ink','split','lift')]
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            ref = [run(items[:i]) for i in range(1, len(items)+1)]
        with patch.dict(os.environ, TINGHUA_DEVICE='gpu'):
            for i, (expected, reference) in enumerate(ref, 1):
                rgb, info = run(items[:i])
                self.assertEqual(rgb, expected)
                for key in ('water_sha256', 'tools', 'clock', 'wet_pixels'):
                    self.assertEqual(info[key], reference[key])
                self.assertEqual(info['backend'], 'gpu')
                self.assertGreater(info['kernels'], 0)
            w = Work.create(self.path, actions=[WET], canvas=C)
            data = self.path.read_bytes()
            trial = w.preview([WET, LINE])
            program = wet_runtime._program()
            with patch.object(program, 'read', return_value=-5):
                with self.assertRaisesRegex(RuntimeError, 'OpenCL error -5'):
                    w.preview(items)
                self.assertEqual(saved.picture(self.path)[1], w.rgb)
            with patch.object(program, 'read', return_value=0):
                with self.assertRaisesRegex(RuntimeError, 'invalid xuan readback'):
                    w.preview(items)
            with self.assertRaises(Conflict):
                w.accept(trial)
            self.assertEqual(data, self.path.read_bytes())
            self.assertEqual(w.preview([WET, LINE]).rgb, trial.rgb)
