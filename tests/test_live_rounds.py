"""Check the boundaries between displayed ink, the painter and persistent sheets."""
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from tinghua.brush import render
from tinghua.pen_motion import steps
from tinghua.desk import Desk
from tinghua.model import Conflict
from tinghua.realtime import Live
from tinghua.sheet import Sheet


def mark(key):
    return dict(id=key, op='add', top=True, owner='stem', pen='side',
                xy=[25, 26, 88, 50, 100, 100, 150, 40], w=[2, 8, 3], p=[.2, 1, .3],
                rgb=[20, 91, 160], opacity=.58)


class Rounds(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root/'plain.th'
        Sheet.create(self.path)

    def begin(self, **options):
        live = Live(self.path, **options)
        live.call('start', frame=live.frame, current=live.sheet.token,
                  edits=[mark('a'), mark('b')])
        return live

    def test_pause_accept_last_displayed_prefix(self):
        live = self.begin(continuous=True)
        stage = live.call('next', frame=live.frame)
        self.assertTrue(stage['in_stroke'])
        self.assertEqual(stage['done'], 0)
        first = live.visible
        self.assertEqual(first.strokes[0].mark.xy[-2:], (150, 40))
        self.assertTrue(0 < first.strokes[0].until < 1)
        self.assertNotEqual(first.rgb, live.sheet.current.rgb)
        live.call('next', frame=live.frame)
        live.call('pause', frame=stage['frame'])
        self.assertEqual(live.visible, first)
        self.assertFalse(Sheet.open(self.path).current.strokes)
        live.call('accept', frame=live.frame)
        self.assertEqual(Sheet.open(self.path).current, first)

    def test_resume_then_commit_matches_atomic_render(self):
        live = self.begin(continuous=True)
        reference = self.begin(batch=2, continuous=True)
        self.assertEqual(reference.call('next',frame=reference.frame)['phase'],'ready')
        stage = live.call('next',frame=live.frame)
        live.call('next',frame=live.frame)
        second = live.visible
        live.call('pause', frame=stage['frame'])
        live.call('resume', frame=live.frame)
        live.call('next', frame=live.frame)
        self.assertEqual(live.visible,second)
        for _ in range(sum(steps(s, reference.visible.canvas) for s in reference.visible.strokes)):
            if live.phase=='ready':
                break
            live.call('next',frame=live.frame)
        self.assertEqual(live.visible,reference.visible)
        self.assertEqual(live.visible.rgb,render(live.visible.strokes))
        live.call('accept',frame=live.frame)
        self.assertEqual(Sheet.open(self.path).current,reference.visible)

    def stream(self):
        f=self.root/'artist.py'
        f.write_text("""import json,sys,time
for turn,line in enumerate(sys.stdin):
    v=json.loads(line)
    if v['text']=='change':
        assert len(v['strokes'])==1
        edits=[dict(id='a',rgb=[100,0,40])]
        done=True
    elif turn==0:
        first=v
        edits=[%r]
        done=False
    else:
        assert len(v['strokes'])==1 and v['png']!=first['png']
        assert first['current']==v['current'] and v['frame']!=first['frame']
        if v['text']=='wait':time.sleep(60)
        edits=[]
        done=True
    print(json.dumps(dict(frame=v['frame'],edits=edits,note='ok',done=done)),flush=True)
    if done:break
""" % mark('a'),encoding='utf8')
        return self.enterContext(closing(Desk(self.path,stream_painter=f,continuous=True)))

    def ask(self, desk, text, frame=None):
        desk.call(dict(op='say',text=text,frame=frame or desk.live.frame))
        state=self.poll(desk)
        self.assertEqual(state['phase'],'playing',state['note'])

    def poll(self,desk):
        end=time.monotonic()+8
        while time.monotonic()<end:
            state=desk.call(dict(op='state'))
            if state['phase']!='waiting':
                return state
            time.sleep(.01)
        self.fail('timed out waiting for test painter')

    def finish_first(self,desk):
        for _ in range(80):
            state=desk.call(dict(op='next', frame=desk.live.frame))
            if not state['in_stroke']:
                break
        self.assertEqual((state['phase'],state['done']),('playing',1))
        self.assertEqual(desk.call({'op':'state'}),state)
        self.assertIsNone(desk.stream.proc.poll())
        with self.assertRaises(Conflict):
            desk.call(dict(op='next',frame='old'))
        self.assertEqual(desk.call(dict(op='next',frame=state['frame']))['phase'],'waiting')
        return state

    def test_image_context_is_optional_and_one_round_only(self):
        painter = self.root/'image.py'
        painter.write_text("""
import sys, json
for i,line in enumerate(sys.stdin):
    v=json.loads(line)
    if i==1:
        assert v['context']=='image' and v['count']==1 and 'strokes' not in v
        assert v['png']!=initial
    else:
        assert len(v['strokes'])==i
    ans=dict(frame=v['frame'],done=i==2,note='confirmed',edits=[])
    if i==0:
        initial=v['png']
        ans['next_context']='image'
        ans['edits']=[%r]
    if i==1:
        ans['edits']=[%r]
    print(json.dumps(ans),flush=True)
    if i==2:break
""" % (mark('a'),mark('b')),encoding='utf8')
        desk = self.enterContext(closing(Desk(self.path,stream_painter=painter)))
        self.ask(desk,'observe')
        for expected in ('playing','ready'):
            self.assertEqual(desk.call(dict(op='next',frame=desk.live.frame))['phase'],'playing')
            desk.call(dict(op='next',frame=desk.live.frame))
            result = self.poll(desk)
            self.assertEqual(result['phase'],expected,result['note'])
        self.assertEqual(result['note'],'confirmed')

    def test_display_ack_then_empty_finish(self):
        desk=self.stream()
        self.ask(desk,'two')
        first=self.finish_first(desk)
        end=self.poll(desk)
        self.assertEqual((end['note'],end['phase'],end['png']),('ok','ready',first['png']))
        self.assertIsNone(desk.stream)
        self.assertFalse(Sheet.open(self.path).current.strokes)

    def test_interrupt_with_inflight_stroke_then_change_color(self):
        desk=self.stream()
        self.ask(desk,'two')
        old=desk.stream.proc
        frame=desk.call(dict(op='next',frame=desk.live.frame))
        seen=desk.live.visible.strokes[0].mark
        desk.call(dict(op='next',frame=desk.live.frame))
        self.ask(desk,'change',frame['frame'])
        self.assertIsNotNone(old.poll())
        new=desk.call(dict(op='next',frame=desk.live.frame))
        self.assertEqual(new['phase'],'ready')
        desk.call(dict(op='accept',frame=new['frame']))
        saved=Sheet.open(self.path).current
        self.assertEqual(len(saved.strokes),1)
        self.assertEqual(saved.strokes[0].mark,seen)
        self.assertEqual(saved.strokes[0].rgb,(100,0,40))

    def test_pause_overtakes_observation(self):
        desk=self.stream()
        self.ask(desk,'wait')
        last=self.finish_first(desk)
        process=desk.stream.proc
        state=desk.call(dict(op='pause',frame=last['frame']))
        self.assertIsNotNone(process.poll())
        self.assertEqual((state['phase'],state['png']),('ready',last['png']))
        desk.call(dict(op='accept',frame=state['frame']))
        self.assertEqual(Sheet.open(self.path).current,desk.live.visible)
