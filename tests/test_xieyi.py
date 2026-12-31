"""Moving xuan contact, profile validation and real GPU replay."""
from contextlib import closing
from importlib.util import find_spec
import os
import unittest

import numpy as np

from tinghua.atelier.ink import Player, render
from tinghua.painting import Painting


def drawing(**options):
    p = Painting('ink', 200, 100)
    p.stroke('运', '#101619', [15, 50, 185, 50], 2.5, .86,
             seed='fixed', water=0, **options)
    return p


def row(p):
    return {k: v for k, v in p.actions[0].items() if k != 'kind'}


@unittest.skipUnless(find_spec('cv2'), 'requires atelier extras')
class Profiles(unittest.TestCase):
    def test_controls_only_on_xuan_moving_brush(self):
        from tinghua.atelier.ink.renderer import parse
        from tinghua.atelier.wash import _read
        p = drawing(roll=[-1, 1], charge=.4, split=(0, 1))
        r = row(p)
        self.assertEqual(parse(r, 200, 100).charge, (.4,))
        with self.assertRaises(ValueError):
            parse(dict(r, brush='扫'), 200, 100)
        with self.assertRaises(ValueError):
            parse(dict(r, pen='dry'), 200, 100)
        with self.assertRaisesRegex(ValueError, '运'):
            _read([r], p.canvas)
        for key in ('roll', 'charge', 'split'):
            for bad in ([], [1]*33, True, None, float('nan'), 1.001,
                        -1.001 if key == 'roll' else -.01):
                with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                    parse(dict(r, params={key: bad}), 200, 100)


@unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires atelier GPU')
class MovingBrush(unittest.TestCase):
    def test_roll_reverses_the_loaded_edge_and_split_exposes_paper(self):
        def light(**params):
            rgb, _ = render([row(drawing(**params))], width=200, height=100)
            return np.frombuffer(rgb, np.uint8).reshape(200, 400, 3)[:, 80:320, 1]

        upper, lower = light(roll=1), light(roll=-1)
        self.assertLess(upper[81:95].mean()+25, upper[105:119].mean())
        self.assertLess(lower[105:119].mean()+25, lower[81:95].mean())
        self.assertGreater(light(split=.95)[85:115].mean(), light()[85:115].mean()+25)
        fade = light(charge=[1, 0])
        self.assertGreater(fade[90:110, -45:].mean(), fade[90:110, :45].mean()+25)
        blank, _ = render([], width=200, height=100)
        self.assertEqual(render([row(drawing(charge=0))], width=200, height=100)[0], blank)

    def test_returning_contact_matches_partial_and_full_replay(self):
        p = Painting('ink', 200, 100)
        p.stroke('运', '#231915', [14, 70, 130, 20, 170, 34, 80, 74, 156, 86],
                 [.2, 2, .7, 2, .1], [.36, .84, .65], roll=[.8, -.9, .7],
                 split=[0, .85, .3], charge=[1, .3], water=.6, settle=5)
        r = row(p)
        blank, _ = render([], width=200, height=100)
        with closing(Player(p.actions, p.canvas)) as player:
            for f in (.17, .58, .9, 1.):
                frame = np.frombuffer(blank, np.uint8).reshape(200, 400, 3).copy()
                x, y, w, h, rgb = player.advance(f)
                frame[y:y+h, x:x+w] = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
                expected, _ = render([dict(r, params=dict(r['params'], until=f))],
                                     width=200, height=100)
                self.assertEqual(frame.tobytes(), expected)
                self.assertEqual(player._sheet.steps, 5 if f == 1 else 0)
            self.assertEqual(player.checkpoint().count, 1)
