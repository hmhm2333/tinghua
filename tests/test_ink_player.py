"""Xuan contact playback, including process-local material checkpoints."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tinghua.atelier.ink import Player, render
from tinghua.atelier.pigment import encode_rgb
from tinghua.model import Canvas
from tinghua.painting import Painting
from tinghua.work import Work


def drawing():
    p = Painting('ink', 192, 96)
    p.stroke('扫', '#484949', [12, 36, 174, 34], [.3, .9, .5], .51)
    p.stroke('破', '#145680', [22, 37, 146, 25, 74, 42, 174, 60], [.4, 1, .2], [.8, .24, .9])
    p.stroke('枯', '#331221', [166, 76, 28, 74], [.5, 1, .3], .69)
    return p


def cold(actions):
    rows = [{k: v for k, v in a.items() if k != 'kind'} for a in actions]
    return render(rows, width=192, height=96)


class InkInputs(unittest.TestCase):
    def test_canvas_and_action_boundary(self):
        with self.assertRaises(ValueError):
            Player([], Canvas())
        with self.assertRaises(ValueError):
            Player([dict(kind='paint')], drawing().canvas)

    @unittest.skipUnless(find_spec('cv2'), 'requires atelier extras')
    def test_parameters_and_zero_depth(self):
        from tinghua.atelier.ink.renderer import parse
        row = drawing().actions[0]
        row.pop('kind')
        for params in (None, [], {'bad': 1}, {'until': 0}, {'until': 1.01}, {'until': True},
                       {'until': None}, {'water': float('nan')}, {'water': False}, {'water': None},
                       {'water': -.1}, {'water': 1.01}, {'settle': 1.0}, {'settle': True},
                       {'settle': -1}, {'settle': 257}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                parse(dict(row, params=params), 192, 96)
        parse(dict(row, params=dict(water=0, until=1, settle=256)), 192, 96)
        row['load']['depth'] = 0
        for params in ({}, {'water': 0}, {'settle': 2}):
            with self.assertRaisesRegex(ValueError, 'depth'):
                parse(dict(row, params=params), 192, 96)
        parse(dict(row, params=dict(water=1)), 192, 96)

    @unittest.skipUnless(find_spec('cv2'), 'requires atelier extras')
    def test_travel_not_segment_count(self):
        from tinghua.atelier.ink import renderer
        xy = np.array([[0, 0, 3, 4], [3, 4, 3, 5], [3, 5, 3, 15]], dtype='f')
        full = xy, xy+1, xy+2
        with patch.object(renderer, 'touch', return_value=full):
            contact = renderer._Contact(None)
        for fraction, n in ((.001, 1), (.375, 2), (.99, 2), (1, 3)):
            for part, original in zip(contact.prefix(fraction), full):
                np.testing.assert_array_equal(part, original[:n])


@unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires OpenCL and atelier extras')
class InkPlayerTests(unittest.TestCase):
    def setUp(self):
        p = drawing()
        self.actions, self.canvas = p.actions, p.canvas

    def paste(self, frame, rect):
        x, y, w, h, rgb = rect
        self.assertTrue(all(type(v) is int for v in rect[:4]))
        self.assertIs(type(rgb), bytes)
        self.assertTrue(0 <= x < x+w <= 384 and 0 <= y < y+h <= 192)
        frame[y:y+h, x:x+w] = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)

    def assert_state(self, cp, actions):
        expected, info = cold(actions)
        self.assertEqual(cp.count, len(actions))
        self.assertEqual(cp.segments, info['segments'])
        self.assertEqual(encode_rgb(cp.paint).tobytes(), expected)
        self.assertEqual(sha256(cp.paint).hexdigest(), info['paint_sha256'])
        self.assertEqual(sha256(cp.water).hexdigest(), info['wet_sha256'])

    def test_trials_match_independent_prefixes_without_resampling_or_mutating(self):
        from tinghua.atelier.ink import renderer
        frame = np.frombuffer(cold([])[0], np.uint8).reshape(192, 384, 3).copy()
        with closing(Player(self.actions, self.canvas)) as player:
            for i, mark in enumerate(self.actions):
                before = player.checkpoint()
                with patch.object(renderer, 'touch', wraps=renderer.touch) as touch:
                    patches = []
                    for u in (.001, .4, .83):
                        patches.append(player.advance(u))
                        np.testing.assert_array_equal(player._sheet.paint, before.paint)
                        np.testing.assert_array_equal(player._sheet.water, before.water)
                    patches.append(player.advance())
                    self.assertEqual(touch.call_count, 1)
                self.assertLess(len(patches[0][-1]), frame.nbytes)
                for u, rect in zip((.001, .4, .83, 1), patches):
                    self.paste(frame, rect)
                    self.assertEqual(frame.tobytes(), cold(self.actions[:i] + [dict(mark, params={'until': u})])[0])
                self.assert_state(player.checkpoint(), self.actions[:i+1])

    def test_split_uses_full_stroke_even_for_first_dab(self):
        from tinghua.atelier.ink import paper
        with patch.object(paper, 'split_ink', wraps=paper.split_ink) as split:
            with closing(Player(self.actions[2:], self.canvas)) as player:
                player.advance(.001)
                player.advance(.6)
                player.advance()
        self.assertEqual(split.call_count, 3)
        for call in split.call_args_list[:2]:
            for trial, full in zip(call.args[:2], split.call_args.args[:2]):
                np.testing.assert_array_equal(trial, full)

    def test_prime_extend_bounds_and_close(self):
        with closing(Player(self.actions[:1], self.canvas)) as player:
            for n in (-1, True, 2, .5):
                with self.assertRaises(ValueError):
                    player.prime(n)
            with self.assertRaises(RuntimeError):
                player.extend([])
            with patch('tinghua.atelier.ink.player.encode_rgb', side_effect=AssertionError):
                player.prime(1)
            with self.assertRaises(RuntimeError):
                player.prime(0)
            for rows in (self.actions[:1], self.actions[1:2]*2):
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    player.extend(rows)
            player.extend(self.actions[1:])
            player.advance(.6)
            with self.assertRaises(RuntimeError):
                player.checkpoint()
            for u in (0, .6, .1, 1.5, True, float('nan'), '1'):
                with self.assertRaisesRegex(ValueError, 'increase'):
                    player.advance(u)
            player.advance()
            player.advance()
            self.assert_state(player.checkpoint(), self.actions)
            with self.assertRaises(StopIteration):
                player.advance()
        player.close()
        for method in (player.advance, player.checkpoint):
            with self.assertRaises(RuntimeError):
                method()

    def test_restore_rejects_revised_history_allows_new_tail_and_discards_trial(self):
        actions = deepcopy(self.actions)
        with closing(Player(actions, self.canvas)) as player:
            player.prime(1)
            cp = player.checkpoint()
            actions[0]['load']['depth'] = 2
            partial = player.advance(.4)
            player.restore(cp)
            self.assertEqual(player.advance(.4), partial)
        self.assert_state(cp, self.actions[:1])
        for a in (cp.paint, cp.water):
            self.assertEqual(a.dtype, np.float32)
            with self.assertRaises(ValueError):
                a.setflags(write=True)
        for rows, canvas in ((actions, self.canvas), ([], self.canvas),
                             ([dict(self.actions[0], owner='other')], self.canvas),
                             (self.actions, Canvas(193, 96, paper='xuan'))):
            with closing(Player(rows, canvas)) as player, self.assertRaisesRegex(ValueError, 'prefix'):
                player.restore(cp)
        branch = self.actions[::2]
        with closing(Player(branch, self.canvas)) as player:
            player.restore(cp)
            player.advance()
            self.assert_state(player.checkpoint(), branch)
        self.assert_state(cp, self.actions[:1])

    def test_clear_water_changes_wetness_and_later_colour(self):
        a, b = self.actions[:2]
        clear = dict(a, load=dict(a['load'], depth=0), params={'water': 1})
        blank, dry = cold([])
        rgb, wet = cold([clear])
        self.assertEqual(blank, rgb)
        self.assertEqual(dry['paint_sha256'], wet['paint_sha256'])
        self.assertNotEqual(dry['wet_sha256'], wet['wet_sha256'])
        self.assertNotEqual(cold([clear, b])[0], cold([b])[0])
        self.assertEqual(cold([dict(a, params={'water': 0})])[1]['wet_sha256'], dry['wet_sha256'])

    def test_settle_only_at_end_and_resume_material_phase(self):
        from tinghua.atelier.ink import wicking
        a, b = self.actions[:2]
        first = dict(a, params=dict(water=.65, settle=5))
        last = dict(b, params=dict(water=.44, settle=7))
        saved = dict(last, params=dict(last['params'], until=.5))
        with closing(Player([first, last], self.canvas)) as player:
            player.prime(1)
            cp = player.checkpoint()
            self.assertEqual(cp.steps, 5)
            with patch.object(wicking, 'advance', side_effect=AssertionError):
                trial = player.advance(.5)
        frame = encode_rgb(cp.paint)
        self.paste(frame, trial)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'prefix.th'
            Work.create(path, canvas=self.canvas, actions=[first, saved], recipe=6)
            reopened = Work.open(path)
            self.assertEqual(reopened.rgb, frame.tobytes())
            self.assertEqual(reopened.actions[-1]['params'], saved['params'])
        with closing(Player(reopened.actions, self.canvas)) as player:
            player.restore(cp)
            with self.assertRaisesRegex(ValueError, 'saved prefix'):
                player.advance(.2)
            with patch.object(wicking, 'advance', side_effect=AssertionError):
                self.assertEqual(player.advance(), trial)
            self.assertEqual(player.checkpoint().steps, 5)
            self.assert_state(player.checkpoint(), [first, saved])
        with closing(Player([first, last], self.canvas)) as player:
            player.restore(cp)
            self.assertEqual(player.advance(.5), trial)
            with patch.object(wicking, 'advance', wraps=wicking.advance) as flow:
                patch_rgb = player.advance()
            self.assertEqual([c.kwargs for c in flow.call_args_list], [dict(start=5, steps=7)])
            self.assertEqual(patch_rgb[:4], (0, 0, 384, 192))
            self.assertEqual(patch_rgb[4], cold([first, last])[0])
            self.assertEqual(player.checkpoint().steps, 12)
            self.assert_state(player.checkpoint(), [first, last])


if __name__ == '__main__':
    unittest.main()
