from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from tinghua.work import Work
from tinghua.model import Canvas,Conflict
from tinghua.surfaces import locate,across


class Panels(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p=Path(d.name)/'cloth.th'
        self.a=dict(kind='panel',id='a',box=[0,0,50,60],side='front')
        self.b=dict(self.a,id='b',box=[50,0,100,60])
        self.join=dict(kind='seam',id='s',left='a',right='b',gap=1)
        self.dot=dict(kind='paint',id='moon',owner='night',panel='a',side='front',
                      xy=[13,22,24,14],w=4,rgb=[2,61,113])
        self.press=dict(kind='press',id='print',seam='s',source='moon',reach=2,ratio=.7)
        self.open=dict(kind='unseam',id='open',seam='s')
        self.base=[self.a,self.b,self.join,self.dot,self.press]
        self.w=Work.create(self.p,canvas=Canvas(100,60),actions=self.base)

    def test_two_sides_and_overlap(self):
        w=self.w
        a=dict(self.a,side='back')
        b=dict(self.b,box=a['box'])
        back=dict(self.dot,id='thread',side='back',rgb=[161,44,12])
        w.accept(w.preview([a,b,self.dot,back]))
        info=Work.open(self.p).info['surface']
        points=locate(info,12,10)
        self.assertEqual([p['uv'] for p in points],[[38,10],[12,10]])
        self.assertEqual(w.rgb,w.preview([a,b,back]).rgb)
        self.assertEqual(w.preview([self.a,b,self.dot,back]).rgb,w.preview([self.a,self.dot]).rgb)

    def test_conditional_print_and_open(self):
        w=self.w
        self.assertEqual(across(w.info['surface'],'s','a',12),dict(panel='b',uv=[0,12]))
        w.accept(w.preview(self.base+[self.open]))
        self.assertIsNone(across(w.info['surface'],'s','a',12))
        self.assertEqual(Work.open(self.p).rgb,w.preview(self.base).rgb)
        none=w.preview(self.base[:-1]+[self.open,self.press])
        self.assertFalse(none.info['surface']['prints']['print']['contact'])
        self.assertNotEqual(none.rgb,w.rgb)
        far=w.preview(self.base[:-1]+[dict(self.press,reach=.5)])
        self.assertEqual(far.rgb,none.rgb)
        self.assertTrue(w.preview(self.base[:3]+[self.press]).conflicts)

    def test_protect_receiver_and_repaint_source(self):
        w=self.w
        w.accept(w.preview(self.base,protect={'right':{'box':[50,0,100,60]}}))
        red=dict(self.dot,rgb=[202,21,47])
        overlay=w.preview(self.base+[dict(red,id='more')])
        self.assertFalse(overlay.conflicts)
        recolor=self.base[:3]+[red,self.press]
        with self.assertRaises(Conflict):
            w.accept(w.preview(recolor))
        w.accept(w.preview(recolor,update=['right']))
        self.assertNotEqual(w.rgb,overlay.rgb)
        self.assertEqual(w.info['surface']['prints']['print']['source'],'moon')
