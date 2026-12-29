"""The desktop is a viewer of real, resumable wet paint, not a second renderer."""
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tinghua.desk import Desk
from tinghua.model import Conflict
from tinghua.painting import Painting
from tinghua.work import Work
from tinghua.work_api import call


def example():
    p = Painting('wet-oil', 120, 96)
    p.stroke('横', '#785787', [1,25,70,48,119,50], 2, .77)
    p.stroke('铲', '#ffbd42', [10,54,50,21,70,64,112,39], [2,4,1], [.9,.4], wipe=.52)
    p.stroke('折', '#efb82a', [12,9,13,10], 2, .37)
    return p


@unittest.skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu',
                     'requires wet-oil GPU')
class WetDesk(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root/'sea.th'
        self.sample = example()
        self.edits = [dict(a, op='add', top=True) for a in self.sample.actions]

    def open(self, source=None):
        w = (source or Painting('wet-oil', 120, 96)).save(self.path)
        self.desk = self.enterContext(closing(Desk(self.path, continuous=True)))
        self.live = self.desk.live
        return w

    def step(self, op, **args):
        return self.live.call(op, frame=self.live.frame, **args)

    def test_replay_readonly_binary_patches(self):
        w = self.open(self.sample)
        self.step('replay')
        pixels = np.frombuffer(self.live.visible.rgb, np.uint8).reshape(192,240,3).copy()
        n = 0
        while self.live.phase == 'playing':
            header, rgb = self.desk.call(dict(op='next',frame=self.live.frame,region=True),
                                         binary=True).split(b'\n',1)
            meta = json.loads(header)
            self.assertIsNone(meta['png'])
            x,y,b,h = meta['region']
            pixels[y:y+h,x:x+b] = np.frombuffer(rgb,np.uint8).reshape(h,b,3)
            self.assertEqual(pixels.tobytes(), self.live.visible.rgb)
            n += 1
            if n == 1:
                self.step('pause')
                with self.assertRaises(Conflict):
                    self.step('accept')
                self.step('resume')
        self.assertGreater(n,3)
        self.assertEqual(pixels.tobytes(),w.rgb)
        self.step('discard')
        self.assertEqual(Work.open(self.path).current,w.current)

    def test_late_pause_commit_real_prefix(self):
        w = self.open()
        self.step('start',current=w.current,edits=self.edits)
        seen = self.step('next')
        self.assertTrue(seen['in_stroke'])
        rgb = self.live.visible.rgb
        self.step('next')
        self.live.call('pause',frame=seen['frame'])
        self.assertEqual(self.live.visible.rgb,rgb)
        self.step('accept')
        again = Work.open(self.path)
        self.assertEqual(again.rgb,rgb)
        self.assertEqual(len(again.actions),1)
        self.assertLess(again.actions[0]['params']['until'],1)
        self.step('undo')
        self.assertEqual(self.live.visible.rgb,w.rgb)
        self.step('redo')
        self.assertEqual(self.live.visible.rgb,rgb)

    def test_resume_after_overtake_and_change_mind(self):
        w = self.open()
        self.step('start',current=w.current,edits=self.edits)
        shown = self.step('next')
        self.step('next')
        next_rgb = self.live.visible.rgb
        self.live.call('pause',frame=shown['frame'])
        self.step('resume')
        self.step('next')
        self.assertEqual(next_rgb,self.live.visible.rgb)
        old = self.live.frame
        self.step('say',text='only a single glint')
        with self.assertRaises(Conflict):
            self.live.call('reply',frame=old,edits=self.edits,note='stale')
        self.step('reply',edits=self.edits[-1:],note='glint')
        self.step('next')
        rgb = self.live.visible.rgb
        self.step('accept')
        source = Work.open(self.path)
        self.assertEqual([a['id'] for a in source.actions],['s1','s3'])
        self.assertEqual(source.rgb,rgb)

    def test_corrections_before_new_paint_and_inspection(self):
        starter = example()
        starter.actions.pop()
        w = self.open(starter)
        self.step('start',current=w.current,edits=[
            dict(id='s1',op='delete'),dict(id='s2',op='delete'),self.edits[-1]])
        self.assertEqual(self.step('next')['done'],2)
        self.assertEqual(self.step('next')['phase'],'ready')
        self.step('accept')
        info = call(self.path,dict(op='observe',box=[8,4,16,16],points=[[12,9]]))
        self.assertEqual(info['count'],1)
        self.assertIn('s3',info['candidate_ids'])
        self.assertNotIn('actions',info)

    def test_extend_only_after_pure_append(self):
        w = self.open()
        self.step('start',current=w.current,edits=self.edits[:1])
        while self.live.phase == 'playing':
            self.step('next')
        player = self.live.plan.player
        self.assertIsNotNone(player)
        self.step('observe')
        self.step('reply',edits=self.edits[1:],note='continue')
        self.assertIs(player,self.live.plan.player)
        while self.live.phase == 'playing':
            self.step('next')
        self.assertEqual(self.live.visible.rgb,w.preview(self.sample.actions).rgb)
        self.step('observe')
        self.step('reply',edits=[dict(op='delete',id='s1')],note='take out first')
        self.assertIsNone(self.live.plan)
        self.step('next')
        self.assertEqual(self.live.visible.rgb,w.preview(self.sample.actions[1:]).rgb)
