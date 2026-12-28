"""Opt-in material replay at the work and desk boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tinghua import actions, methods
from tinghua.desk import Desk
from tinghua.model import Canvas
from tinghua.work import Work


C = Canvas(140, 100, paper='xuan')
DRY = dict(kind='paint', id='a', owner='studio', pen='dry', xy=[20,70,72,20,126,56],
           w=[1,10,.2], p=[.15,.86,.1], rgb=[182,41,39], depth=2.08)
WASH = dict(DRY, id='b', pen='wash', rgb=[24,53,83], depth=.54, w=[9])
WET = dict(kind='wet', id='w', box=[10,5,130,90], water=.8)


class MaterialWork(unittest.TestCase):
    def test_silk_boundaries_follow_action_order(self):
        edge = dict(kind='size',id='edge',xy=[10,10,130,10,10,90,10,10])
        other = dict(kind='size',id='other',xy=[130,90,130,10,10,90,130,90])
        paint = dict(WASH,within='edge',xy=[12,48,125,48],w=[18],p=[1])
        with TemporaryDirectory() as folder:
            path = Path(folder)/'silk.th'
            work = Work.create(path,canvas=C,recipe=5,actions=[edge,paint])
            plain = actions.evaluate([],C,5,0)[0]
            def pixel(rgb,x):
                i = 3*(96*C.pixels[0]+2*x)
                return rgb[i:i+3]
            self.assertEqual(pixel(work.rgb,110),pixel(plain,110))
            self.assertNotEqual(pixel(work.rgb,34),pixel(plain,34))
            self.assertTrue(actions.resolve([paint,edge],C,5,0)[1])
            self.assertEqual(Work.open(path).rgb,work.rgb)
            more = [edge,other,paint,dict(paint,id='c',within='other'),dict(paint,id='d')]
            trial = work.preview(more)
            self.assertNotEqual(pixel(trial.rgb,110),pixel(plain,110))
            work.accept(trial)
            self.assertEqual(Work.open(path).rgb,actions.evaluate(more,C,5,0)[0])
        for row in [dict(edge,xy=edge['xy'][:-2]),dict(edge,xy=[1,1,2,2,3,3,1,1]),
                    dict(WASH,mode='glaze'),dict(WET,seal=True)]:
            with self.assertRaises(ValueError):
                actions.evaluate([row],C,5,0)

    def test_dry_media_reopen(self):
        with TemporaryDirectory() as folder:
            for paper,pen in [('oil','hog'),('graphite','side')]:
                canvas = Canvas(140,100,paper=paper)
                row = dict(DRY,pen=pen)
                with self.assertRaises(ValueError):
                    actions.evaluate([row],canvas,4,0)
                del row['depth']
                path = Path(folder)/(paper+'.th')
                w = Work.create(path,canvas=canvas,actions=[row],recipe=4)
                self.assertNotEqual(w.rgb,actions.evaluate([],canvas,4,0)[0])
                self.assertEqual(w.rgb,Work.open(path).rgb)

    def test_wet_and_reject(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'piece.th'
            w = Work.create(path, canvas=C, actions=[DRY,WASH], recipe=4)
            base = w.rgb
            trial = w.preview([WET,DRY,WASH])
            self.assertNotEqual(base,trial.rgb)
            w.reject(trial)
            self.assertEqual(Work.open(path).rgb,base)
            w.accept(w.preview([WET,DRY,WASH]))
            again = Work.open(path)
            self.assertEqual(again.info['water_sha256'],w.info['water_sha256'])
            self.assertEqual(again.rgb,trial.rgb)
            again.undo()
            self.assertEqual(again.rgb,base)
            again.redo()
            again.accept(again.preview([DRY,WASH]))
            self.assertEqual(again.rgb,base)
            method = Path(folder)/'method.json'
            methods.save(again,method,title='two-touches',ids=['a','b'])
            self.assertEqual(methods.load(again,method),[DRY,WASH])

    def test_desk(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'work.th'
            w = Work.create(path,canvas=C,recipe=4,actions=[DRY])
            d = Desk(path)
            try:
                a = d.call(dict(op='state'))
                view = d.call(dict(op='start',frame=a['frame'],current=a['current'],
                                   edits=[dict(op='edit',id='a',depth=.19)]))
                while view['phase']=='playing':
                    view = d.call(dict(op='next', frame=view['frame']))
                self.assertEqual(view['phase'],'ready')
                self.assertNotEqual(view['png'],a['png'])
                after = d.call(dict(op='accept',frame=view['frame']))
                self.assertEqual(after['png'],view['png'])
                self.assertNotEqual(w.rgb,Work.open(path).rgb)
            finally:
                d.close()

    def test_depth_is_explicit(self):
        for recipe,d in [(1,1),(2,1),(3,1),(4,-1),(4,101),(4,True),(4,float('nan'))]:
            with self.assertRaises(ValueError):
                actions.evaluate([dict(DRY,depth=d)],C,recipe,0)
        for row in [dict(DRY,depth=0),dict(DRY,opacity=0)]:
            self.assertEqual(actions.evaluate([row],C,4,0)[0],actions.evaluate([],C,4,0)[0])

    def test_cut_and_replay(self):
        rows = [dict(kind='dip',tool='brush',id='dip',amount=.7),dict(DRY,tool='brush'),
                dict(kind='blot',tool='brush',id='blot',amount=.12),
                dict(WASH,tool='brush'),dict(DRY,pen='lift',id='cut')]
        rgb,info,issues = actions.evaluate(rows,C,4,0)
        self.assertFalse(issues)
        self.assertLess(info['tools']['brush'],.58)
        self.assertEqual(info['clock'],72)
        self.assertNotEqual(rgb,actions.evaluate(rows[:-1],C,4,0)[0])
