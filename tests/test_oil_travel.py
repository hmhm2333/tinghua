"""Compare displayed oil travel with independently rendered source actions."""
from contextlib import closing
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tinghua.actions import evaluate
from tinghua.atelier import opencl
from tinghua.atelier.oil.player import Player
from tinghua.painting import Painting
from tinghua.work import Work


CASES = (
    ('impasto', '横厚折', {}),
    ('relief-oil', '厚铲膏横挑折', dict(wipe=.48)),
    ('wet-oil', '折铺厚铲膏横挑', dict(relief=True, pre_wipe=.3, wipe=.45, smooth=True)),
    ('wet-oil', '横膏挑厚铺铲折', dict(thickness=5.3, wipe=.27)),
)


def drawing(studio, brushes, params):
    p = Painting(studio, 176, 80)
    for i, brush in enumerate(brushes):
        # Overlap previous paint, then leave a long, spatially separate tail.
        p.stroke(brush, ('#e77923', '#67b8b2', '#d44274')[i % 3],
                 [0, 12+i*6, 38, 62-i*4, 76, 32, 176, 60-i*5],
                 [.6, 1.4, .8], [.35, .92, .7], depth=.8+i*.2, **params)
    return p


def cold(p, rows):
    rgb, info, issues = evaluate(rows, p.canvas, p.recipe, 0)
    assert info['contact'] == 'gpu' and not issues
    return np.frombuffer(rgb, np.uint8).reshape(160, 352, 3)


@unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires OpenCL and atelier extras')
class OilTravel(unittest.TestCase):
    def paste(self, frame, rect):
        x, y, w, h, rgb = rect
        self.assertTrue(all(type(n) is int for n in rect[:4]))
        self.assertTrue(0 <= x < x+w <= 352 and 0 <= y < y+h <= 160)
        self.assertIs(type(rgb), bytes)
        frame[y:y+h, x:x+w] = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)

    def test_wet_kernel_buffers_do_not_alias(self):
        p = drawing('wet-oil', '厚铲', {})
        call = opencl.Program.call
        seen = []

        def checked(gpu, name, n, *args):
            if name == 'begin_sheet':
                self.assertEqual(len(args), 2)
                self.assertIsNot(args[0], args[1])
                seen.append(name)
            elif name == 'read_region':
                self.assertEqual(len({id(buf) for buf in args[:6]}), 6)
                seen.append(args[-1])
            return call(gpu, name, n, *args)

        with patch.object(opencl.Program, 'call', checked), closing(Player(p.actions, p.canvas)) as player:
            player.advance()
            player.advance(.5)
            player.advance()
        self.assertEqual(seen, ['begin_sheet', 0, 1, 0])

    def test_all_brushes_no_tail_no_accumulation(self):
        for studio, brushes, params in CASES:
            p = drawing(studio, brushes, params)
            original = deepcopy(p.actions)
            frame = cold(p, []).copy()
            with closing(Player(p.actions, p.canvas, studio=studio)) as player:
                for i, mark in enumerate(p.actions):
                    with self.subTest(studio=studio, brush=mark['brush'], params=params):
                        before = frame.copy()
                        with patch.object(player._renderer, 'sample',
                                          wraps=player._renderer.sample) as sample:
                            for f in (.08, .43, .81, 1.):
                                rect = player.advance(f)
                                self.paste(frame, rect)
                                if f <= .43:
                                    self.assertLess(len(rect[-1]), frame.nbytes)
                                    np.testing.assert_array_equal(frame[:, 268:], before[:, 268:])
                                if f == .43:
                                    self.assertFalse(np.array_equal(frame, before))
                                    cut = dict(mark, params=dict(params, until=f))
                                    np.testing.assert_array_equal(frame, cold(p, p.actions[:i]+[cut]))
                        self.assertEqual(sample.call_count, 1)
                        self.assertFalse(np.array_equal(frame[:, 268:], before[:, 268:]))
                        np.testing.assert_array_equal(frame, cold(p, p.actions[:i+1]))
            self.assertEqual(p.actions, original)

    def test_saved_stop_prime_and_append(self):
        for studio, brushes, params in CASES:
            with self.subTest(studio=studio, params=params), TemporaryDirectory() as folder:
                p = drawing(studio, brushes[:3], params)
                base = cold(p, p.actions[:1])
                shown = base.copy()
                with closing(Player(p.actions, p.canvas, studio=studio)) as player:
                    player.prime(1)
                    self.paste(shown, player.advance(.35))
                    self.paste(shown, player.advance(.57))
                p.actions[1]['params'] = dict(params, until=.57)
                path = Path(folder) / 'paused.th'
                Work.create(path, canvas=p.canvas, recipe=p.recipe, actions=p.actions[:2])
                reopened = Work.open(path)
                self.assertEqual(reopened.rgb, shown.tobytes())
                self.assertEqual(reopened.actions[1]['params'], p.actions[1]['params'])
                self.assertEqual(reopened.actions[1]['xy'], list(p.actions[1]['xy']))
                final = cold(p, p.actions)
                with closing(Player(reopened.actions, p.canvas, studio=studio)) as player:
                    player.prime(1)
                    with self.assertRaisesRegex(ValueError, 'saved prefix'):
                        player.advance(.1)
                    frame = base.copy()
                    self.paste(frame, player.advance())
                    np.testing.assert_array_equal(frame, shown)
                    player.extend(p.actions[2:])
                    self.paste(frame, player.advance(.4))
                    self.paste(frame, player.advance())
                    np.testing.assert_array_equal(frame, final)
                with closing(Player(p.actions, p.canvas, studio=studio)) as player:
                    player.prime(2)
                    self.paste(shown, player.advance())
                    np.testing.assert_array_equal(shown, final)

    def test_first_append_selects_legacy_relief_on_empty_sheet(self):
        p = drawing('wet-oil', '铺', dict(relief=True, pre_wipe=.4))
        frame = cold(p, []).copy()
        with closing(Player([], p.canvas)) as player:
            player.prime(0)
            player.extend(p.actions)
            self.paste(frame, player.advance(.44))
            self.paste(frame, player.advance())
            np.testing.assert_array_equal(frame, cold(p, p.actions))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                player.extend(p.actions)

    def test_stop_keeps_recipe_boundaries(self):
        for studio, brushes, params in CASES:
            p = drawing(studio, brushes[:1], params)
            for value in (True, 1., float('nan')):
                with self.subTest(studio=studio, params=params, value=value):
                    row = dict(p.actions[0], params=dict(params, until=value))
                    with self.assertRaisesRegex(ValueError, 'invalid oil parameters'):
                        cold(p, [row])
        mixed = drawing('wet-oil', '横铺', dict(relief=True))
        mixed.actions[1]['params'] = dict(until=.5)
        with self.assertRaisesRegex(ValueError, 'invalid oil parameters'):
            Player(mixed.actions, mixed.canvas)
