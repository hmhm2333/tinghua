"""Cross-frame and display tests for the local CPU host."""
from contextlib import closing
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time
import unittest

from tinghua.agent import handle
from tinghua.brush import render
from tinghua.desk import Desk
from tinghua.demo import flower
from tinghua.model import Canvas, Conflict
from tinghua.realtime import Live
from tinghua.sheet import Sheet


def add(i):
    return dict(op='add', id=f's{i}', owner='wave', top=True,
                xy=[0, 14+i, 38, i+10, 46, 40], pen='side', w=[3, 1, 6], rgb=[30,50,60])


class Realtime(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root/'ink.th'
        Sheet.create(self.path, canvas=Canvas(50,70,(111,165)))
        self.l = Live(self.path)

    def go(self, op, **args):
        return self.l.call(op,frame=self.l.frame,**args)

    def plan(self):
        return self.go('start',current=self.l.sheet.token,edits=[add(i) for i in range(3)])

    def test_pause_overruns_only_unseen_frame(self):
        original = self.path.read_bytes()
        step0 = self.plan()
        step1 = self.go('next')
        seen = self.l.visible
        step2 = self.go('next')
        self.assertEqual(original,self.path.read_bytes())
        with self.assertRaises(Conflict):
            self.l.call('pause',frame=step0['frame'])
        self.l.call('pause',frame=step1['frame'])
        self.assertEqual(self.l.visible,seen)
        with self.assertRaises(Conflict):
            self.l.call('next',frame=step2['frame'])
        self.go('accept')
        self.assertEqual(Sheet.open(self.path).current,seen)
        self.assertEqual(handle(self.path,dict(op='index'))['count'],1)
        self.assertEqual(self.go('undo')['count'],0)
        self.assertEqual(self.go('redo')['count'],1)

    def test_supersede_wait_or_playing_without_saving(self):
        self.plan()
        s = self.go('next')
        self.go('next')
        first = self.l.call('say',frame=s['frame'],text='keep this')
        self.assertEqual(len(self.l.request()['strokes']),1)
        second = self.go('say',text='blue')
        with self.assertRaises(Conflict):
            self.l.call('reply',frame=first['frame'],edits=[add(7)],note='late')
        self.go('reply',edits=[dict(id='s0',rgb=[10,15,200])],note='blue')
        with self.assertRaises(Conflict):
            self.l.call('reply',frame=second['frame'],edits=[add(6)],note='duplicate')
        self.assertEqual(self.go('next')['phase'],'ready')
        self.assertEqual(Sheet.open(self.path).snapshot,0)
        self.go('accept')
        self.assertEqual(Sheet.open(self.path).current.strokes[0].rgb,(10,15,200))
        self.assertEqual(self.go('undo')['count'],0)

    def test_bad_tail_and_stale_authority(self):
        with self.assertRaises(ValueError):
            self.go('start',current=self.l.sheet.token,edits=[add(1),add(1)])
        self.assertEqual(self.l.phase,'idle')
        self.plan()
        self.go('next')
        self.go('pause')
        self.go('resume')
        self.go('next')
        self.go('next')
        other = Sheet.open(self.path)
        other.accept(other.preview([]))
        with self.assertRaises(Conflict):
            self.go('accept')
        self.assertEqual(self.go('reload')['count'],0)
        self.assertEqual(self.l.sheet.token,other.token)

    def test_stalled_consumer_discard_and_close(self):
        ticket = self.plan()
        for _ in range(3):
            self.assertEqual(self.l.call('state'),ticket)
        self.go('next')
        self.l.call('discard',frame=ticket['frame'])
        self.assertEqual(self.l.visible,self.l.sheet.current)
        self.plan()
        self.go('next')
        self.assertEqual(Live(self.path).sheet.snapshot,0)

    def test_demo_diagonal_and_partial_replay(self):
        path = self.root/'flower.th'
        Sheet.create(path)
        desk = self.enterContext(closing(Desk(path,batch=4)))
        def step(op, **args):
            return desk.call(dict(op=op,frame=desk.live.frame,**args))
        step('say',text='画一瓶花')
        for i in range(10):
            step('next')
        step('pause')
        self.assertTrue(desk.live.visible.rgb == render(flower()[:40]))
        step('accept')
        self.assertEqual(Sheet.open(path).current.strokes,flower()[:40])
        self.assertIn('__TOKEN__',files('tinghua').joinpath('desk.html').read_text('utf8'))

    def test_external_text_worker_cancel_and_replace(self):
        script = self.root/'artist.py'
        script.write_text(
            'import json,sys,time\nr=json.load(sys.stdin)\n'
            'assert r["png"] and not r["strokes"]\n'
            'if r["text"]=="slow": time.sleep(15)\n'
            'print(json.dumps(dict(note=r["text"],edits=['+repr(add(2))+'])))',encoding='utf8')
        desk = self.enterContext(closing(Desk(self.path,painter=script)))
        def step(op, **args):
            return desk.call(dict(op=op,frame=desk.live.frame,**args))
        self.assertEqual(step('say',text='slow')['phase'],'waiting')
        proc = desk.job[0]
        step('say',text='blue')
        proc.wait(timeout=5)
        deadline = time.monotonic()+8
        while time.monotonic() < deadline:
            state = step('state')
            if state['phase']!='waiting':
                break
            time.sleep(.02)
        self.assertEqual(state['note'],'blue')
        self.assertEqual(step('next')['count'],1)
        self.assertEqual(step('discard')['count'],0)
        with self.assertRaises(ValueError):
            step('reply',edits=[add(1)],note='not a browser operation')
        self.assertEqual(Sheet.open(self.path).snapshot,0)
