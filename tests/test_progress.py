"""The same stops must be visible to the author, the desk and a cold reader."""
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tinghua.model import Canvas, Conflict
from tinghua.observe import observe
from tinghua.realtime import Live
from tinghua.sheet import Sheet
from tinghua.work import Work


class Progress(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))/'paper.th'
        self.canvas = Canvas(160, 80, (320, 160))
        self.row = dict(id='a', owner='hand', xy=[8,40,150,40], pen='ink',
                        w=[2], p=[.9], rgb=[31,35,91], op='add', top=True)

    def begin(self, row):
        live = self.enterContext(closing(Live(self.path, continuous=True)))
        live.call('start', frame=live.frame, current=live.sheet.token, edits=[row])
        return live

    def stop(self, live):
        first = live.call('next', frame=live.frame, fraction=.37)
        self.assertTrue(first['in_stroke'])
        front = live.visible.rgb
        for q in [0, .3, .37, None, True, float('nan'), 1.001]:
            with self.assertRaises(ValueError):
                live.call('next', frame=first['frame'], fraction=q)
        live.call('next', frame=first['frame'], fraction=.82)
        live.call('pause', frame=first['frame'])
        self.assertEqual(front, live.visible.rgb)
        live.call('resume', frame=live.frame)
        live.call('next', frame=live.frame, fraction=.5)
        live.call('pause', frame=live.frame)
        half = live.visible.rgb
        self.assertNotEqual(front, half)
        live.call('accept', frame=live.frame)
        return half

    def replay(self, live, image):
        live.call('replay', frame=live.frame)
        with self.assertRaises(ValueError):
            live.call('next', frame=live.frame, fraction=.6)
        state = live.call('next', frame=live.frame)
        self.assertEqual(state['phase'], 'ready')
        self.assertEqual(live.visible.rgb, image)
        with self.assertRaises(Conflict):
            live.call('accept', frame=live.frame)
        live.call('discard', frame=live.frame)
        self.assertEqual(live.visible.rgb, image)

    def check_work(self, live):
        half = self.stop(live)
        work = Work.open(self.path)
        self.assertEqual(work.rgb, half)
        front, tail = observe(work, points=[[20,40], [125,40]])['points']
        self.assertEqual(front['candidate_ids'], ['a'])
        self.assertEqual(tail['candidate_ids'], [])
        self.replay(live, half)

    def test_plain_sheet(self):
        Sheet.create(self.path, canvas=self.canvas)
        live = self.begin(self.row)
        half = self.stop(live)
        self.assertEqual(Sheet.open(self.path).current.rgb, half)
        self.replay(live, half)

    def test_plain_work(self):
        Work.create(self.path, canvas=self.canvas)
        self.check_work(self.begin(self.row))

    @unittest.skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu', 'ink GPU')
    def test_ink_work(self):
        from tinghua.painting import Painting
        p = Painting('ink', 160, 80)
        p.save(self.path)
        p.stroke('扫', '#172133', [8,40,150,40], 1, .8, id='a', water=.8, settle=5)
        self.check_work(self.begin(dict(p.actions[0], op='add', top=True)))

    @unittest.skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu', 'ink GPU')
    def test_ink_patches_and_water_survive_overtaken_display(self):
        from tinghua.painting import Painting
        p = Painting('ink', 160, 80)
        p.stroke('扫', '#172133', [8,40,150,40], 2, .8, water=.8, settle=5)
        p.stroke('破', '#459383', [70,10,90,79], 1.5, .7, settle=7)
        before = p.save(self.path)
        with closing(Live(self.path, continuous=True)) as live:
            live.call('replay', frame=live.frame)
            stop = live.call('next', frame=live.frame, fraction=.5)
            live.call('next', frame=live.frame, fraction=1)
            live.call('pause', frame=stop['frame'])
            live.call('resume', frame=live.frame)
            for q in (.6, 1, .3, 1):
                live.call('next', frame=live.frame, fraction=q)
                self.assertIsNotNone(live.patch)
            self.assertEqual(live.visible.rgb, before.rgb)
            self.assertEqual(Work.open(self.path).current, before.current)
