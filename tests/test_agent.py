"""Agent protocol, including independent host processes and occlusion recovery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json
import sqlite3
import subprocess
import sys
from struct import unpack
from unittest.mock import patch

from tinghua.agent import handle, session, tools
from tinghua.model import Canvas, Conflict
from tinghua.sheet import Sheet
from tinghua.brush import Stroke


class Agent(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.work = self.root/'作品 1.th'
        c = Canvas(300, 600, (300, 600))
        self.sheet = Sheet.create(self.work, [
            Stroke(c.mark('bg','wash',(80,500,230,500), 11, 1), (0,0,220)),
            Stroke(c.mark('fg','leaf',(140,435,140,565), 10,1), (0,180,0)),
        ], canvas=c)

    def proposal(self, edits):
        return dict(op='preview', current=self.sheet.token, edits=edits)

    def call(self, args, *opts, ok=True):
        flags = ['-S'] if sys.flags.no_site else []
        p = subprocess.run([sys.executable,'-B','-P',*flags,'-X','utf8','-m','tinghua.draw_cli',
                            'agent',self.work,*opts], input=json.dumps(args), capture_output=True,
                           encoding='utf8')
        self.assertEqual(p.returncode, 0 if ok else 1, p.stderr)
        return json.loads(p.stdout if ok else p.stderr)

    def test_discover_view_and_transfer(self):
        self.assertEqual([t['name'] for t in tools()], ['index','strokes','view','preview'])
        self.assertEqual(self.call({}, '--schema','--allow-accept')['tools'][-1]['name'],'accept')
        info = self.call(dict(op='index'))
        self.assertEqual(info['canvas']['design'], [300,600])
        self.assertEqual(info['groups']['wash']['count'],1)
        read = self.call(dict(op='strokes',groups=['wash']))
        self.assertEqual(read['strokes'][0]['position'],0)
        req = self.proposal([dict(id='bg',xy=[80,505,240,505])])
        before = self.work.read_bytes()
        out = self.root/'trial.png'
        proof = self.call(dict(req,text=True),'--output',out)
        self.assertTrue(proof['view']['rows'])
        self.assertEqual(proof['changes']['edited'],['bg'])
        self.assertEqual(self.work.read_bytes(),before)
        take = dict(req,op='accept',confirm=proof['confirm'])
        self.assertEqual(self.call(take,ok=False)['error'],'PermissionError')
        self.assertEqual(self.work.read_bytes(),before)
        new = self.call(take,'--allow-accept')
        self.assertNotEqual(new['current'],info['current'])
        self.assertEqual(self.call(take,'--allow-accept',ok=False)['error'],'Conflict')
        actual = self.root/'current.png'
        self.call(dict(op='view'),'--output',actual)
        self.assertEqual(out.read_bytes(),actual.read_bytes())
        crop = self.root/'crop.png'
        handle(self.work,dict(op='view',box=[100,400,200,590]),output=crop)
        self.assertEqual(unpack('>II',crop.read_bytes()[16:24]),(100,190))

    def test_in_place_and_insert(self):
        patch = self.proposal([dict(id='bg',rgb=[20,30,40])])
        first = handle(self.work,patch)
        add = dict(op='add',id='new',owner='wash',xy=[80,500,230,500],
                   w=[11],p=[1],rgb=[20,30,40])
        delete = dict(op='delete',id='bg')
        anchored = self.proposal([delete,dict(add,before='fg')])
        above = self.proposal([delete,dict(add,top=True)])
        self.assertIn('rows', first['view'])
        self.assertEqual(first['view'],handle(self.work,anchored)['view'])
        self.assertNotEqual(first['view'],handle(self.work,above)['view'])
        with self.assertRaises(Conflict):
            handle(self.work,dict(anchored,op='accept',confirm=first['confirm']),allow_accept=True)
        self.assertEqual(Sheet.open(self.work).snapshot,0)

    def test_session_reuses_reads_and_observes_external_commits(self):
        req = self.proposal([dict(id='fg', rgb=[25,40,125])])
        with session(self.work) as call:
            with patch.object(Sheet, '_load', wraps=Sheet._load) as load:
                with patch('tinghua.sheet.render', side_effect=AssertionError('unexpected replay')):
                    for row in [dict(op='index'),dict(op='view'),dict(op='strokes',groups=['leaf'])]:
                        self.assertEqual(call(row), handle(self.work,row))
                self.assertEqual(load.call_count, 4)  # one session load plus three standalone
            proof = call(req)
            take = dict(req,op='accept',confirm=proof['confirm'])
            with self.assertRaises(PermissionError):
                call(take)
            changed = call(take,allow_accept=True)
            self.assertEqual(call(dict(op='view'))['view'],proof['view'])
            other = Sheet.open(self.work)
            other.undo()
            now = call(dict(op='index'))
            self.assertEqual(now['snapshot'],0)
            self.assertNotIn(now['current'],(req['current'],changed['current']))
            with self.assertRaises(Conflict):
                call(take,allow_accept=True)
            other.redo()
            self.assertEqual(call(dict(op='view'))['current'],other.token)
            with sqlite3.connect(self.work) as db:
                db.execute("UPDATE blocks SET data=X'00' WHERE kind='rgb'")
            db.close()
            with self.assertRaises(ValueError):
                call(dict(op='view'))

    def test_large_batch_and_tail_after_reopen(self):
        for tool in tools(allow_accept=True):
            fields = tool['parameters']['properties']
            if 'edits' in fields:
                self.assertNotIn('maxItems',fields['edits'])
        edits = [dict(op='add',top=True,id=f's{i}',owner='dots',xy=[0,1,5,1],
                      rgb=[40,110,210],opacity=0) for i in range(4097)]
        edits[-1].update(opacity=1, w=[3])
        req = self.proposal(edits)
        trial = self.call(req)
        self.assertGreater(trial['changes']['pixels'],0)
        take = dict(req,op='accept',confirm=trial['confirm'])
        self.assertEqual(self.call(take,'--allow-accept')['count'],4099)
        sheet = Sheet.open(self.work)
        self.assertEqual(sheet.current.strokes[-1].mark.id,'s4096')
        self.assertEqual(len(sheet.undo().strokes),2)
        self.assertEqual(len(sheet.redo().strokes),4099)
        self.assertEqual(self.call(dict(op='view'))['view'],trial['view'])

    def test_inspection_preserves_saved_pixels_but_edit_requires_replay(self):
        self.sheet.accept(self.sheet.preview(self.sheet.current.strokes[::-1]))
        request = self.proposal([dict(id='fg',rgb=[20,30,40])])
        with patch('tinghua.sheet.render',return_value=b'wrong'):
            self.assertEqual(handle(self.work,dict(op='view'))['count'],2)
            with self.assertRaisesRegex(ValueError,'replay differs'):
                handle(self.work,request)
        self.assertEqual(Sheet.open(self.work).snapshot,1)

    def test_failures_preserve_the_work(self):
        before = self.work.read_bytes()
        new = dict(op='add',id='fresh',xy=[15,30,60,90],owner='leaf',top=True)
        with self.assertRaisesRegex(ValueError,r'edits\[0\] .*fresh.*missing rgb'):
            handle(self.work,self.proposal([new]))
        for edits in ([dict(id='bg',xy=[0,0,300,601])],[dict(new,rgb=[0,0,0],after='fg')],
                      [dict(id='fg',op='delete'),dict(id='fg',op='delete')],
                      [dict(id='bg',before='fg')],[dict(id='bg',rgb=[False,0,1])],
                      [dict(id='bg',rgb=[0,0,1]),dict(id='not-here',op='delete')]):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                handle(self.work,self.proposal(edits))
        for bad in (dict(op='view',output='other.png'),dict(op='view',box=[0,1,1,0]),
                    dict(op='accept',allow_accept=True),dict(op='strokes',groups=['unknown'])):
            with self.assertRaises((ValueError,PermissionError)):
                handle(self.work,bad)
        self.assertEqual(self.work.read_bytes(),before)
