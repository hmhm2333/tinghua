"""The optional timing study runs independently of a material renderer."""
from importlib.resources import files
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua.painting import Painting
from tinghua.studies.lessons import pace


class PaceTest(TestCase):
    def test_reference_press_reversal_and_lift(self):
        samples = [[0, 0, 1], [1.34, 0, 3], [2.68, 0, 4], [1.34, 0, 2], [1.34, 1.34, 0]]
        phase, weight = pace.brush_pace(samples)
        # Pinned to the original study, including the initial press and the short convolution.
        np.testing.assert_allclose(phase, [.07213721360759529, .30383124811675727,
                                           .5572834698398259, .7982849323877992, 1.],
                                   rtol=1e-12)
        self.assertAlmostEqual(weight, .4575282743402214, places=12)
        for t in (0., phase[0] / 2, phase[0]):
            self.assertEqual(pace.distance_at(samples, phase, t), 0.)
        for t, q in zip(phase, np.linspace(0, 1, len(samples))):
            self.assertAlmostEqual(pace.distance_at(samples, phase, t), q)
        self.assertAlmostEqual(pace.distance_at(samples, phase, (phase[2]+phase[3])/2), .625)

    def test_smallest_stroke_and_invalid_samples(self):
        pair = [[0, 0, 0], [1, 0, 0]]
        phase, _ = pace.brush_pace(pair)
        np.testing.assert_array_equal(phase, [0., 1.])
        for bad in ([], [0, 0, 1], [[0, 0, 1]], [[0, 0], [1, 0]], [[0, 0, 1], [0, 0, 2]],
                    [[0, 0, 1], [1, 0, -1]], [[0, np.nan, 1], [1, 0, 2]],
                    [[0, 0, 1], [1, 0, np.inf]]):
            with self.subTest(samples=bad), self.assertRaises(ValueError):
                pace.brush_pace(bad)

    def test_hand_timing_uses_travel_not_sample_index_or_displacement(self):
        samples = [[0, 0, 1], [3, 0, 1], [3, 0, 1], [2, 0, 1]]
        phase, _ = pace.brush_pace(samples)
        self.assertEqual(phase[1], phase[2])
        self.assertEqual(pace.distance_at(samples, phase, phase[1]), .75)
        manual = [0, .25, .75, 1]
        self.assertEqual(pace.distance_at(samples, manual, .5), .75)
        self.assertEqual(pace.distance_at(samples, manual, .875), .875)
        for bad in ([0, .25, 1], [0, .25, .75, .9], [-1, .25, .75, 1],
                    [0, .75, .25, 1], [0, np.nan, .75, 1], [0, 0, .75, 1]):
            with self.subTest(phase=bad), self.assertRaises(ValueError):
                pace.distance_at(samples, bad, .5)
        for t in (-.01, 1.01, np.nan):
            with self.subTest(t=t), self.assertRaises(ValueError):
                pace.distance_at(samples, manual, t)

    def test_standalone_source_and_one_untimed_contact(self):
        source = files('tinghua').joinpath('studies', 'lessons', 'pace.py').read_text('utf8')
        ns = {}
        with patch('tinghua.atelier.works._runtime', side_effect=AssertionError):
            exec(source, ns)
            p = ns['build']()
            samples = ns['trial_samples']()
            phase, _ = ns['brush_pace'](samples)
            progress = [ns['distance_at'](samples, phase, t) for t in np.linspace(0, 1, 13)]
        self.assertIsInstance(p, Painting)
        self.assertEqual(p.material, 'wet-oil')
        self.assertEqual(p.actions, pace.build().actions)
        self.assertIsNot(p.actions, ns['build']().actions)
        mark, = p.actions
        self.assertEqual(mark['kind'], 'contact')
        self.assertEqual(mark['params'], {'smooth': True})
        np.testing.assert_equal(samples[[0, -1], :2].ravel(), mark['xy'])
        np.testing.assert_allclose(samples[::20, 2], mark['w'])
        np.testing.assert_allclose(np.linalg.norm(np.diff(samples[:, :2], axis=0), axis=1),
                                   1.34, atol=.001)
        self.assertEqual((progress[0], progress[-1]), (0., 1.))
        self.assertTrue(np.all(np.diff(progress) > 0))
        self.assertLess(progress[6], .5)
