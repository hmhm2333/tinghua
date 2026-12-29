"""Run the small-sheet playback comparisons with TINGHUA_DEVICE=gpu on Windows."""
from contextlib import closing
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tinghua.actions import evaluate
from tinghua.atelier.oil.player import Player
from tinghua.atelier.oil.pull import _prefix, _srgb_thresholds
from tinghua.atelier.pigment import encode_rgb
from tinghua.model import Canvas
from tinghua.painting import Painting
from tinghua.work import Work


def drawing():
    p = Painting('wet-oil', 160, 96)
    p.stroke('横', '#bf5321', [0,20,50,45,130,15,160,40], [.4,1.4,.9], [.6,.2,.9])
    p.stroke('铲', '#139cbc', [30,30,98,12,33,32,135,60], [2,2.8,.4], [.7,.5],
             smooth=True, thickness=7.5, wipe=.45)
    p.stroke('挑', '#fbe463', [70,22,70.5,22], .8, .6)
    return p


def boundary_samples():
    cuts = _srgb_thresholds()
    return np.column_stack((np.nextafter(cuts, np.float32(0)), cuts,
                            np.nextafter(cuts, np.float32(1))))


class ContactTests(unittest.TestCase):
    def test_all_float32_rounding_boundaries(self):
        values = boundary_samples()
        self.assertEqual(values.dtype, np.float32)
        codes = np.arange(1, 256)
        np.testing.assert_array_equal(encode_rgb(values), np.column_stack((codes-1, codes, codes)))

    def test_prefix_uses_complete_segments_by_distance(self):
        contact = tuple(np.arange(16, dtype='f').reshape(4, 4) for _ in range(3))
        contact[2][:, 3] = [2, 3, 4, 11]  # travelled 1, 2, 3, 10
        for fraction, n in ((.01, 1), (.2, 2), (.5, 3), (.99, 3), (1, 4)):
            for actual, full in zip(_prefix(contact, fraction), contact):
                np.testing.assert_array_equal(actual, full[:n])

    def test_material_and_action_boundary(self):
        with self.assertRaises(ValueError):
            Player([], Canvas())
        with self.assertRaises(ValueError):
            Player([dict(kind='paint')], drawing().canvas)


@unittest.skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu',
                     'requires Windows NVIDIA OpenCL')
class OilPlayerTests(unittest.TestCase):
    def setUp(self):
        self.p = drawing()
        self.rows = self.p.actions

    def render(self, actions):
        return evaluate(actions, self.p.canvas, self.p.recipe, 0)[0]

    def paste(self, frame, rect):
        x, y, w, h, rgb = rect
        width, height = self.p.canvas.pixels
        self.assertTrue(all(type(v) is int for v in rect[:4]))
        self.assertTrue(0 <= x < x+w <= width and 0 <= y < y+h <= height)
        self.assertIs(type(rgb), bytes)
        screen = np.frombuffer(frame, np.uint8).reshape(height, width, 3).copy()
        screen[y:y+h, x:x+w] = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
        return screen.tobytes()

    def test_device_encoding_on_both_sides_of_every_boundary(self):
        width, height = self.p.canvas.pixels
        pixels = np.random.default_rng(481).random((height, width, 3), dtype=np.float32)
        pixels[0, :255] = boundary_samples()
        pixels[0, 255] = (0., 1., .0031308)
        with closing(Player([], self.p.canvas)) as player:
            renderer = player._renderer
            renderer._sheet._gpu.put(renderer.wet, pixels)
            actual = renderer.read_region(0, 0, width, height, False)
            self.assertEqual(actual, encode_rgb(pixels).tobytes())

    def test_each_displayed_prefix_matches_cold_render(self):
        frame = self.render([])
        original = deepcopy(self.rows)
        with closing(Player(self.rows, self.p.canvas)) as player:
            player.prime(0)
            for i, mark in enumerate(self.rows):
                for fraction in (.13, .5, .92, 1):
                    with self.subTest(brush=mark['brush'], fraction=fraction):
                        shown = deepcopy(mark)
                        if fraction < 1:
                            shown.setdefault('params', {})['until'] = fraction
                        rect = player.advance(fraction)
                        if i == 2:
                            self.assertLess(len(rect[-1]), len(frame))
                        frame = self.paste(frame, rect)
                        self.assertEqual(frame, self.render(self.rows[:i] + [shown]))
            with self.assertRaises(StopIteration):
                player.advance()
        self.assertEqual(self.rows, original)

    def test_prime_no_readback_and_saved_prefix_replay(self):
        base = self.render(self.rows[:1])
        with closing(Player(self.rows, self.p.canvas)) as player:
            with patch('tinghua.atelier.opencl.Program.get', side_effect=AssertionError):
                self.assertIsNone(player.prime(1))
            paused = self.paste(base, player.advance(.47))
        self.assertNotEqual(paused, base)
        self.assertNotEqual(paused, self.render(self.rows[:2]))
        self.rows[1]['params']['until'] = .47
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'paused.th'
            Work.create(path, canvas=self.p.canvas, actions=self.rows[:2], recipe=17)
            reopened = Work.open(path)
            self.assertEqual(reopened.rgb, paused)
            self.assertEqual(reopened.actions[1]['params'], self.rows[1]['params'])
        with closing(Player(self.rows, self.p.canvas)) as player:
            player.prime(1)
            with self.assertRaises(ValueError):
                player.advance(.2)
            self.assertEqual(self.paste(base, player.advance()), paused)
            self.assertEqual(self.paste(paused, player.advance()), self.render(self.rows))
        with closing(Player(self.rows, self.p.canvas)) as player:
            player.prime(2)
            self.assertEqual(self.paste(paused, player.advance()), self.render(self.rows))

    def test_bounds_abort_and_close(self):
        with closing(Player([], self.p.canvas)) as empty:
            empty.prime(0)
            with self.assertRaises(StopIteration):
                empty.advance()
        player = Player(self.rows, self.p.canvas)
        with closing(player):
            for n in (-1, 4, 1.5, True):
                with self.assertRaises(ValueError):
                    player.prime(n)
            player.prime(1)
            with self.assertRaises(RuntimeError):
                player.prime(0)
            player.advance(.6)
            for f in (-1, 0, .5, .6, 2, True, float('nan'), '1'):
                with self.assertRaises(ValueError):
                    player.advance(f)
        player.close()
        with self.assertRaises(RuntimeError):
            player.advance()

    def test_legacy_and_invalid_until(self):
        mark = self.rows[0]
        old = dict(mark, params=dict(relief=True, pre_wipe=.1))
        self.assertNotEqual(self.render([old]), self.render([]))
        with closing(Player([old], self.p.canvas)) as player:
            player.advance()
        for recipe, params in ((16, {}), (18, {}), (17, old['params'])):
            half = dict(mark, params=dict(params, until=.5))
            partial, _, _ = evaluate([half], self.p.canvas, recipe, 0)
            full, _, _ = evaluate([dict(mark, params=params)], self.p.canvas, recipe, 0)
            self.assertNotEqual(partial, full)
        for value in (0, 1., True, float('nan'), '0.5'):
            with self.assertRaisesRegex(ValueError, 'invalid oil parameters'):
                self.render([dict(mark, params=dict(until=value))])
