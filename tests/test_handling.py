"""Local coordinates and visible coverage measured on a real trial."""
import json
from math import hypot
import os
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from tinghua.curves import Curve
from tinghua.handling import coverage, local, tangent
from tinghua.model import Canvas, Conflict
from tinghua.observe import observe, try_strokes
from tinghua.work import Work


class Handling(TestCase):
    def test_frame_follows_curve_normal(self):
        c = Curve([10, 10, 10, 90])
        self.assertEqual(local(c, .5, [-5, 0, 0, 4, 7, -2]), [10, 45, 6, 50, 12, 57])
        c = Curve([0, 10, 18, 15, 24, 29, 65, 26])
        for t in (0, .24, .71, 1):
            self.assertAlmostEqual(hypot(*tangent(c, t)), 1.)
            for a, b in zip(local(c, t, [0, 5]), c.point(t, 5)):
                self.assertAlmostEqual(a, b)
        with self.assertRaisesRegex(ValueError, 'reversal'):
            tangent(Curve([0, 0, 10, 0, 0, 0]), .5)
        for xy in ([], [1], [True, 1], [1, float('inf')]):
            with self.assertRaises(ValueError):
                local(c, .2, xy)

    def test_width_excludes_disconnected_marks_and_counts_holes(self):
        with TemporaryDirectory() as tmp:
            w = Work.create(Path(tmp)/'trial.th', canvas=Canvas(80, 40))
            marks = [dict(kind='paint', id=str(y), owner='hand', xy=[5, y, 75, y],
                          w=3, p=1, rgb=[15, 25, 35]) for y in (10, 20)]
            trial = try_strokes(w, marks)
            stats = coverage(w, trial, [15, 5, 65, 35])
            self.assertEqual(stats['threshold'], 16)
            self.assertEqual(stats['pixel_box'], [30, 10, 130, 70])
            self.assertEqual(json.loads(json.dumps(stats)), stats)
            # Independent run-length check from the actual displayed bytes.
            before, after = (np.frombuffer(rgb, np.uint8).reshape(80, 160, 3).astype(int)
                             for rgb in (w.rgb, trial.rgb))
            mask = (np.abs(after-before) >= 16).any(2)[10:70, 30:130]
            widths = []
            for column in mask.T:
                i = j = 30
                while i and column[i-1]:
                    i -= 1
                while j < len(column) and column[j]:
                    j += 1
                widths.append((j-i)/2 if column[30] else 0)
            self.assertEqual(stats['width_min'], min(widths))
            self.assertEqual(stats['width_max'], max(widths))
            self.assertEqual(stats['width_median'], float(np.median(widths)))
            self.assertEqual(stats['below_pixels'], int((~mask).sum()))
            self.assertGreater(stats['width_median'], 0)
            self.assertLess(stats['width_median'], mask.sum(0).mean()/2)
            self.assertEqual(coverage(w, trial, [15, 5, 65, 35], threshold=255)['width_max'], 0)
            for bad in (False, 0, -1, 256, 1.5):
                with self.assertRaises(ValueError):
                    coverage(w, trial, [10, 5, 75, 35], threshold=bad)
            w.reject(trial)
            with self.assertRaises(Conflict):
                coverage(w, trial, [10, 5, 75, 35])

    @skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu', 'NVIDIA OpenCL')
    def test_real_paper_pairs(self):
        example = run_path(str(Path(__file__).resolve().parents[1] / 'examples' / 'observe.py'))
        PAPERS, swatch = example['PAPERS'], example['swatch']
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for paper in PAPERS:
                with self.subTest(material=paper[0]):
                    result = swatch(folder, *paper)
                    self.assertGreater(result['single']['width_min'], 0)
                    wide, close = result['wide'], result['close']
                    self.assertLess(close['below_pixels']/close['pixels'],
                                    wide['below_pixels']/wide['pixels'])
                    self.assertEqual(result['after'][1]['candidate_ids'], ['s5', 's4'])
                    ground = Work.open(folder/(paper[0]+'.th'))
                    self.assertEqual(observe(ground)['count'], 0)
                    self.assertEqual(result['before'][1]['rgb'],
                                     observe(ground, points=[[112, 160]])['points'][0]['rgb'])

class Variation(TestCase):
    def test_sampling_does_not_shift_randomness(self):
        from random import Random
        from tinghua.handling import variation
        rng = Random(173)
        width = variation(rng, 4, .2, .8)
        state = rng.getstate()
        other = variation(Random(173), 4, .2, .8)
        fine = [width(i/40) for i in range(41)]
        self.assertEqual(fine[::4], [other(i/10) for i in range(11)])
        self.assertTrue(all(.2 <= v <= .8 for v in fine))
        self.assertEqual(rng.getstate(),state)
        self.assertNotEqual(fine[0],fine[-1])
        for t in (-.01, 1.001):
            with self.assertRaises(ValueError):
                width(t)
