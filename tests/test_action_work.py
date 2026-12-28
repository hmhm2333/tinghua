import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from tinghua import saved
from tinghua.actions import paint
from tinghua.brush import Stroke
from tinghua.model import Canvas, Conflict
from tinghua.sheet import Sheet
from tinghua.work import Work
from tinghua.work_api import call, edit
from tinghua.realtime import Live


def mark(key,x,y=10):
    return dict(id=key,kind='paint',owner='a',xy=[x,y,x+6,y],w=2,p=1,rgb=[30,30,30])


class WorkTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)/'work.th'
        self.c=Canvas(60,40)
        self.eye=mark('eye',16)
        self.face=mark('face',28)
        self.w=Work.create(self.p,canvas=self.c,actions=[self.eye,self.face])

    def test_same_eye_scope_protect(self):
        w=self.w
        changed={**self.face,'rgb':[200,200,201]}
        unrestricted=w.preview([self.eye,changed])
        self.assertNotEqual(w.rgb,unrestricted.rgb)
        w.reject(unrestricted)
        with self.assertRaises(PermissionError):
            w.preview([self.eye,changed],allowed=['eye'])
        w.accept(w.preview(w.actions,protect={'eye':{'source':'eye'},'light':{'box':[14,5,24,15]}}))
        cover={**self.eye,'id':'veil','rgb':[255]*3}
        conflict=w.preview([*w.actions,cover])
        self.assertEqual(conflict.conflicts,('protected: light',))
        with self.assertRaises(Conflict):
            w.accept(conflict)
        self.assertEqual(Work.open(self.p).actions,w.actions)
        with self.assertRaises(PermissionError):
            w.preview(w.actions,allowed=['eye'],release=['light'])

    def test_one_exception_or_rebase(self):
        w=self.w
        orig=w.rgb
        w.accept(w.preview(w.actions,protect={'light':{'box':[14,4,24,16]}},intent='keep the light'))
        original=w.state['guards']
        dark=[{**self.eye,'rgb':[166]*3},self.face]
        w.accept(w.preview(dark,once=['light']))
        exception=w.rgb
        w=Work.open(self.p)
        self.assertTrue(w.preview(dark+[mark('extra',38)]).conflicts)
        self.assertEqual(w.state['guards'],original)
        w.undo()
        self.assertEqual(w.rgb,orig)
        w.accept(w.preview(dark,update=['light']))
        w=Work.open(self.p)
        self.assertEqual(w.rgb,exception)
        self.assertFalse(w.preview(dark+[mark('extra',38)]).conflicts)
        self.assertTrue(w.preview([self.eye,self.face]).conflicts)
        self.assertEqual(w.state['intent'],'keep the light')
        self.assertEqual(w.at(2)['guards'],original)
        w.undo()
        self.assertEqual(w.state['guards'],original)
        w.redo()
        self.assertNotEqual(w.state['guards'],original)

    def test_outside_and_explicit_reuse(self):
        from tinghua import methods, studies
        w=self.w
        old=studies.catalog()
        w.accept(w.preview(w.actions,protect={'edges':{'outside':[8,1,25,18]}}))
        trial=w.preview([self.eye,dict(self.face,rgb=[253,35,72])])
        self.assertTrue(trial.conflicts)
        w.reject(trial)
        before=self.p.read_bytes()
        path=self.p.with_suffix('.json')
        methods.save(w,path,title='eye',ids=['eye'])
        self.assertEqual(methods.load(w,path),[self.eye])
        self.assertEqual(studies.catalog(),old)
        self.assertEqual(before,self.p.read_bytes())
        with self.assertRaises(FileExistsError):
            methods.save(w,path,title='eye',ids=['eye'])

    def test_proof_stale_and_duplicate(self):
        w=self.w
        rival=Work.open(self.p)
        edits=[dict(id='eye',p=.2)]
        q=dict(op='preview',current=w.current,edits=edits)
        proof=call(self.p,q)['confirm']
        save=dict(q,op='accept',confirm=proof,operation='take')
        with self.assertRaises(PermissionError):
            call(self.p,save)
        with self.assertRaises(Conflict):
            call(self.p,{**save,'edits':[dict(id='eye',p=.3)]},allow_accept=True)
        with self.assertRaises(PermissionError):
            call(self.p,save,allow_accept=True,only=['face'])
        self.assertEqual(call(self.p,save,allow_accept=True)['accepted'],1)
        self.assertTrue(call(self.p,save,allow_accept=True)['repeated'])
        with self.assertRaises(Conflict):
            call(self.p,{**save,'edits':[dict(id='eye',p=.3)]},allow_accept=True)
        with self.assertRaises(Conflict):
            rival.accept(rival.preview([]))
        self.assertEqual(saved.history(self.p)['current'],1)

    def test_restore_slots_and_branch(self):
        w=self.w
        base=w.actions
        leak=mark('leak',35)
        writes=[base[0],leak,base[1]]
        w.accept(w.preview(writes))
        w.accept(w.preview(edit(w.actions,[dict(id='eye',op='delete'),dict(id='face',p=.3)])))
        restore=edit(w.actions,[dict(**w.at(1)['actions'][0],op='add',before='leak')])
        self.assertEqual([x['id'] for x in restore],['eye','leak','face'])
        w.accept(w.preview(restore))
        self.assertEqual(w.actions[1],leak)
        w.undo()
        w.accept(w.preview(w.actions))
        self.assertEqual(w.redo(),3)
        with self.assertRaises(ValueError):
            w.preview(w.actions+[dict(id='unknown',kind='python')])

    def test_copy_legacy_and_page_boundaries(self):
        source=self.p.with_name('legacy.th')
        rows=[Stroke(self.c.mark(f'a{n}','a',[2,2,3,3]),(6,7,8)) for n in range(257)]
        sheet=Sheet.create(source,rows,canvas=self.c)
        before=source.read_bytes()
        dest=self.p.with_name('new.th')
        result=Work.copy_sheet(source,dest)
        self.assertEqual(sheet.current.rgb,result.rgb)
        self.assertEqual(Work.open(dest).actions[256],paint(rows[256]))
        self.assertEqual(saved.history(dest)['versions'][0]['strokes'],257)
        with self.assertRaises(ValueError):
            Sheet.open(dest)
        self.assertEqual(before,source.read_bytes())

    def test_live_prefix(self):
        live=Live(self.p)
        live.call('start',frame=live.frame,current=live.sheet.token,
                  edits=[dict(id='eye',p=.3),dict(id='face',p=.6)])
        live.call('next',frame=live.frame)
        shown=live.frame
        live.call('next',frame=shown)
        live.call('pause',frame=shown)
        live.call('accept',frame=live.frame)
        w=Work.open(self.p)
        self.assertEqual(w.actions[0]['p'],.3)
        self.assertEqual(w.actions[1]['p'],1)
        live.call('say',frame=live.frame,text='move the light')
        self.assertEqual(live.request()['actions'],w.actions)
        old=live.frame
        live.call('say',frame=old,text='leave it')
        with self.assertRaises(Conflict):
            live.call('reply',frame=old,edits=[],note='late')
