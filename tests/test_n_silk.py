"""Silk glazing and bounded dye transfer on recipe 3."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua import _opencl, silk
from tinghua.actions import evaluate
from tinghua.model import Canvas
from tinghua.work import Work

C = Canvas(100,60,(200,120),'xuan')
SEAL = dict(kind='wet', id='w', box=[20,10,60,50], water=.85, seal=True)
A = dict(kind='paint', id='a', owner='dyer', tool='f', pen='wash',
         xy=[25,35,50,28,89,32], w=[5,9,7], p=.8, charge=1,
         opacity=.76, rgb=[176,32,15])
B = dict(A, id='b', rgb=[18,55,172])
M = dict(A, mode='mix', second=B['rgb'], ratio=.5)


def sample(*actions):
    rgb, info, errors = evaluate(actions,C,3,0)
    if errors:
        raise AssertionError(errors)
    return rgb, info


def mask(a,b):
    shape = (120,200,3)
    return np.any(np.frombuffer(a,np.uint8).reshape(shape) != np.frombuffer(b,np.uint8).reshape(shape),2)


class SilkTests(TestCase):
    def test_seal_is_invisible_and_bounds_both_directions(self):
        none, dry = sample()
        blank, info = sample(SEAL)
        self.assertEqual(none, blank)
        self.assertEqual(info['sealed_pixels'], 80*80)
        self.assertEqual(info['dye_sha256'], dry['dye_sha256'])
        self.assertNotEqual(info['seal_sha256'], dry['seal_sha256'])
        self.assertNotEqual(info['water_sha256'], dry['water_sha256'])
        self.assertGreater(len(set(np.frombuffer(blank,np.uint8)[::3])), 5)
        bounded = mask(blank, sample(SEAL, A)[0])
        unbounded = mask(blank, sample(dict(SEAL,seal=False), A)[0])
        outside = mask(blank, sample(SEAL, dict(A,xy=[90,32,26,32]))[0])
        zone = np.zeros((120,200),bool)
        zone[20:100,40:120] = True
        self.assertGreater(bounded.sum(),100)
        self.assertFalse(bounded[~zone].any())
        self.assertTrue(unbounded[~zone].any())
        self.assertFalse(outside[zone].any())
        self.assertTrue(outside[~zone].any())
        self.assertNotEqual(sample(dict(SEAL,water=0), A)[0], sample(SEAL, A)[0])

    def test_overlapping_boundaries_and_removal(self):
        stamp = dict(SEAL, id='w2', box=[40,10,84,50])
        blank = sample()[0]
        early = mask(blank, sample(SEAL,stamp,A)[0])
        late = mask(blank, sample(stamp,SEAL,A)[0])
        self.assertFalse(early[:,80:].any())
        self.assertTrue(late[:,80:120].any())
        self.assertFalse(late[:,120:].any())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'s.th'
            w = Work.create(path,canvas=C,recipe=3,actions=[SEAL,stamp,A])
            w = Work.open(path)
            w.accept(w.preview([SEAL,A]))
            self.assertEqual(w.rgb, sample(SEAL,A)[0])
            w.undo()
            self.assertEqual(w.rgb, sample(SEAL,stamp,A)[0])

    def test_mix_before_paint_is_not_two_glazes(self):
        self.assertEqual(sample(A)[0], sample(dict(M,ratio=0))[0])
        self.assertEqual(sample(B)[0], sample(dict(M,ratio=1))[0])
        self.assertEqual(sample(M)[0], sample(dict(B,mode='mix',second=A['rgb'],ratio=.5))[0])
        a,b = dict(A,opacity=.38),dict(B,opacity=.38)
        rgb1, info1 = sample(M)
        rgb2, info2 = sample(a,b)
        rgb3, info3 = sample(b,a)
        self.assertEqual(len({rgb1,rgb2,rgb3}),3)
        self.assertEqual(len({i['dye_sha256'] for i in (info1,info2,info3)}),3)
        self.assertEqual(info1['mixed_strokes'],1)
        self.assertEqual(info2['mixed_strokes'],0)

    def test_validation_and_device_failure(self):
        for item in (dict(M, ratio=True), dict(M, second=[-1,2,3]), dict(M,mode='glaze'),
                     dict(M, pen='lift', charge=None), dict(SEAL, seal=1), dict(A,mode='unsupported')):
            with self.assertRaises(ValueError):
                sample(item)
        with self.assertRaises(ValueError):
            evaluate([M], C, 2, 0)
        with patch.dict(os.environ,TINGHUA_DEVICE='auto'), \
             patch.object(_opencl,'_probe',return_value=(None,'no device')):
            self.assertEqual(sample(SEAL,M)[1]['backend'],'cpu')
            with patch.dict(os.environ,TINGHUA_DEVICE='gpu'):
                with self.assertRaises(_opencl.Unavailable):
                    sample(SEAL,M)
        with patch.dict(os.environ,TINGHUA_DEVICE='auto'), \
             patch.object(_opencl,'_probe',return_value=(object(),None)), \
             patch.object(silk,'_program',side_effect=RuntimeError('build -11')):
            with self.assertRaisesRegex(RuntimeError,'build -11'):
                sample(SEAL,M)

    def test_full_layers_gpu_cpu_and_failed_read(self):
        with patch.dict(os.environ,TINGHUA_DEVICE='auto'):
            engine, reason = _opencl.select()
            if engine is None:
                self.skipTest(reason)
        seq = [SEAL, M, B, dict(SEAL,id='w2',box=[40,15,80,42])]
        seq.extend(dict(A,id=pen,pen=pen,xy=[50,35,85,22],angle=[-.8,.1],charge=None)
                   for pen in ('side','dry','split','ink','lift'))
        with patch.dict(os.environ,TINGHUA_DEVICE='cpu'):
            expected = [sample(*seq[:i]) for i in range(1,len(seq)+1)]
        with patch.dict(os.environ,TINGHUA_DEVICE='gpu'):
            for i,(rgb, ref) in enumerate(expected,1):
                actual, info = sample(*seq[:i])
                self.assertEqual(actual,rgb)
                for k in ('water_sha256','dye_sha256','seal_sha256','tools'):
                    self.assertEqual(info[k],ref[k])
                self.assertEqual(info['backend'],'gpu')
                self.assertGreater(info['kernels'],0)
            with patch.object(silk._program(),'read',return_value=-5):
                with self.assertRaisesRegex(RuntimeError,'OpenCL error -5'):
                    sample(SEAL,M)
            self.assertEqual(sample(SEAL,M)[0],expected[1][0])
