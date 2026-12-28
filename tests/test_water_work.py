from pathlib import Path
import tempfile
import unittest
from tinghua.model import Canvas,Conflict
from tinghua.work import Work
from tinghua import saved
from tinghua.realtime import Live

class Water(unittest.TestCase):
    def test_restored_branch_cannot_take_over_old_handle(self):
        import shutil
        from tinghua.work_api import call
        with tempfile.TemporaryDirectory() as folder:
            p,q=Path(folder)/'a.th',Path(folder)/'b.th'
            a=Work.create(p,canvas=Canvas(80,60,paper='xuan'))
            a.backup(q)
            b=Work.open(q)
            water=dict(kind='wet',id='w',box=[1,1,20,20],water=.8)
            a.accept(a.preview([water]))
            b.accept(b.preview([dict(water,box=[21,1,40,20])],protect={'hold':{'source':'w'}}))
            self.assertEqual(a.rgb,b.rgb)
            self.assertNotEqual(a.current,b.current)
            d=a.preview([])
            shutil.copyfile(q,p)
            with self.assertRaises(Conflict):
                a.accept(d)
            self.assertEqual(Work.open(p).state,b.state)
            report=call(q,dict(op='actions',snapshot=0))
            self.assertEqual(report['count'],0)
            self.assertEqual(report['guards'],{})

    def test_rebase_as_one_step(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'w.th'
            a=dict(kind='paint',owner='ink',id='line',xy=[1,1,10,10],rgb=[10,20,30])
            b=dict(kind='wet',id='w',box=[1,1,30,30],water=.9,follow='line',origin=[1,1])
            w=Work.create(path,canvas=Canvas(60,40,paper='xuan'),actions=[a,b])
            host=Live(path)
            edits=[dict(id='line',xy=[45,1,54,10]),dict(id='w',origin=[45,1])]
            host.call('start',frame=host.frame,current=w.current,edits=edits)
            self.assertEqual(host.call('next',frame=host.frame)['done'],2)
            host.call('accept',frame=host.frame)
            self.assertEqual(Work.open(path).actions[1]['origin'],[45,1])

    def test_one_time_window(self):
        with tempfile.TemporaryDirectory() as folder:
            canvas=Canvas(80,50,paper='xuan')
            window=dict(kind='paint',id='window',owner='wall',xy=[8,4,34,4],rgb=[24,80,110],tool='window')
            moved=dict(window,xy=[48,4,74,4])
            path=Path(folder)/'x.th'
            w=Work.create(path,canvas=canvas,actions=[window])
            wet=dict(kind='wet',id='water',box=[6,12,34,36],water=1)
            linked=dict(wet,follow='window',origin=[8,4])
            a=w.preview([window,wet])
            b=w.preview([window,linked])
            self.assertEqual(a.rgb,b.rgb)
            self.assertEqual(w.rgb,a.rgb)
            self.assertNotEqual(a.confirm,b.confirm)
            with self.assertRaises(Conflict):
                w.accept(a)
            w.reject(b)
            self.assertEqual(saved.history(path)['current'],0)
            ink=dict(kind='paint',id='fish',owner='fish',xy=[5,25,75,25],rgb=[21,37,86],p=.68,w=4,pen='wash')
            proof=[]
            for action in (wet,linked):
                w.accept(w.preview([window,action]))
                w.accept(w.preview([moved,action]))
                w=Work.open(path)
                before=w.rgb
                trial=w.preview(w.actions+[ink])
                proof.append(trial.rgb)
                w.reject(trial)
                self.assertEqual(w.rgb,before)
                self.assertEqual(w.preview(w.actions+[ink]).rgb,proof[-1])
                if action==linked:
                    d=w.preview([linked,ink])
                    self.assertTrue(d.conflicts)
                    with self.assertRaises(Conflict):
                        w.accept(d)
                w.undo()
                w.undo()
            self.assertNotEqual(*proof)
            live=Live(path)
            live.call('start',frame=live.frame,current=live.sheet.token,
                      edits=[dict(wet,op='add',top=True)])
            live.call('next',frame=live.frame)
            self.assertTrue(live.state()['changed'])
            live.call('accept',frame=live.frame)
            self.assertEqual(Work.open(path).actions[-1],wet)

    def test_tool_ownership(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'x.th'
            w=Work.create(path,canvas=Canvas(80,60,paper='xuan'))
            dip=dict(kind='dip',id='dip',tool='one',amount=.8)
            blot=dict(kind='blot',id='blot',tool='one',amount=.62)
            w.accept(w.preview([dip,blot]))
            w=Work.open(path)
            brush=dict(kind='paint',id='tail',owner='other',xy=[5,25,75,25],rgb=[25,37,70],p=.65,w=5,pen='wash')
            other=w.preview(w.actions+[dict(brush,tool='two')])
            same=w.preview(w.actions+[dict(brush,tool='one')])
            self.assertNotEqual(same.rgb,other.rgb)
            w.accept(same)
            self.assertEqual(Work.open(path).rgb,same.rgb)
