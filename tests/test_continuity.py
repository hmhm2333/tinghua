import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tinghua.model import Canvas,Conflict
from tinghua.work import Work


def mark(k,x):
    return dict(id=k,kind='paint',owner='field',xy=[x,70,x,25,x+6,15],
                w=[1,3,1],rgb=[107,69,19])


class Continuity(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p=Path(d.name)/'flight.th'
        self.field=[mark('left',20),mark('ear',48),mark('right',75)]
        self.wind=dict(kind='sway',id='wind',lanes=[
            dict(pivot=a['xy'][:2],targets=[a['id']]) for a in self.field])
        self.kick=dict(kind='kick',id='touch',field='wind',lane=1,at=80,dv=-.47)
        self.bird=dict(mark('bird',88),xy=[84,9,87,5,91,9])
        self.w=Work.create(self.p,canvas=Canvas(100,80),actions=self.field)

    def test_impact_merge_and_retrospective(self):
        w=self.w
        items=self.field+[self.wind,self.kick,self.bird]
        before=w.preview(self.field+[self.wind,self.bird],tick=80)
        after=w.preview(items,tick=80)
        self.assertEqual(before.rgb,after.rgb)
        self.assertNotEqual(before.confirm,after.confirm)
        w.accept(after)
        w=Work.open(self.p)
        self.assertEqual(w.info['motion']['wind']['v'][1],-.47)
        first=w.preview(items,tick=81)
        self.assertNotEqual(first.rgb,after.rgb)
        self.assertEqual(first.info['motion']['wind']['events'],1)
        self.assertGreater(w.preview(items,tick=111).info['motion']['wind']['q'][0]**2,0)
        merged=self.field+[dict(self.wind,merge=112),self.kick,self.bird]
        w.accept(w.preview(merged,tick=112))
        w=Work.open(self.p)
        later=w.preview(merged,tick=113)
        self.assertTrue(later.info['motion']['wind']['merged'])
        self.assertEqual(len(set(later.info['motion']['wind']['q'])),1)
        w.accept(later)
        broken=w.preview(self.field+[self.kick,self.bird])
        with self.assertRaises(Conflict):
            w.accept(broken)
        w.accept(w.preview(self.field+[self.bird]))
        self.assertNotEqual(w.rgb,later.rgb)
        self.assertEqual(Work.open(self.p).actions[-1],self.bird)
        with patch.dict(os.environ,TINGHUA_DEVICE='cpu'):
            w.undo()
            self.assertEqual(w.rgb,later.rgb)

    def test_tip_and_release(self):
        w=self.w
        g=dict(self.wind['lanes'][1],tips={'ear':[54,15]},v=1)
        wind=dict(self.wind,lanes=[g])
        w.accept(w.preview(self.field+[wind],tick=16))
        w=Work.open(self.p)
        other=[dict(self.field[1],xy=[25,60,48,25,54,15])]
        self.assertFalse(w.preview(other+[wind]).conflicts)
        self.assertTrue(w.preview([self.bird,wind]).conflicts)
        self.assertTrue(w.preview([mark('ear',49),wind]).conflicts)
        w.accept(w.preview(self.field))
        self.assertEqual(w.actions,self.field)
        self.assertNotIn('motion',w.info)

    def test_expose_whole_new_picture(self):
        w=self.w
        reel=[dict(a,show=[0,8]) for a in self.field]+[dict(self.bird,show=[8,12])]
        self.assertEqual(w.preview(reel,tick=7).rgb,w.rgb)
        self.assertEqual(w.preview(reel,tick=8).rgb,w.preview([self.bird]).rgb)
        self.assertEqual(w.preview(reel,tick=12).rgb,w.preview([]).rgb)
        with self.assertRaises(ValueError):
            w.preview([self.bird,self.bird])
