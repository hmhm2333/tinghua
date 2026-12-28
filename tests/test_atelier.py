"""Fast contract and compatibility tests. Actual GPU comparisons live outside the wheel."""
from dataclasses import replace
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tinghua.work import Work
from tinghua.model import Canvas
from tinghua.atelier import works
from tinghua.actions import evaluate
from tinghua.studies.techniques.gestures import expand
from tinghua.atelier.pigment import mix, presets


class AtelierTests(unittest.TestCase):
    def test_gestures_are_only_ordered_marks(self):
        c = Canvas(920,640)
        axis = [528,33,681,35,714,42]
        edges = expand('double','test','edge',axis=axis,plus=8,minus=4,canvas=c)
        self.assertNotEqual(edges[0].xy, edges[1].xy)
        self.assertEqual(len(expand('daubs','test','dab',canvas=c,axis=axis,span=15)),3)
        self.assertEqual(expand('sweep','test','single',canvas=c,xy=axis)[0].xy,tuple(axis))
        lines = expand('hatch','test','parallel',canvas=c,first=axis,last=[528,76,681,78,714,85],count=3)
        self.assertEqual(lines[1].xy[1],54.5)
        self.assertEqual(lines[-1].id,'parallel.03')

    def test_explicit_historical_device_and_dimensions(self):
        self.assertEqual(len(works.BY_NUMBER),len(works.STUDIOS)+1)
        for studio,(n,_,_,_,_) in works.STUDIOS.items():
            canvas=works.canvas_for(studio)
            with self.assertRaisesRegex(ValueError,'double sampling'):
                evaluate([],replace(canvas,pixels=(8,8)),n,0)
            with patch.dict(os.environ,TINGHUA_DEVICE='cpu'):
                with self.assertRaisesRegex(ValueError,'OpenCL GPU'):
                    evaluate([],canvas,n,0)
            with self.assertRaisesRegex(ValueError,'contact'):
                evaluate([dict(kind='paint',id='x')],canvas,n,0)

    def test_two_colour_paints_are_separate_from_opaque(self):
        palette=presets()
        same=mix([palette['cyan'],palette['yellow']],[1,0])
        self.assertEqual(same,palette['cyan'])
        self.assertNotEqual(mix([same,palette['yellow']],[1,1]),same)

    def test_reopen_cache_validates_all_blocks_and_device(self):
        from tinghua import work
        with TemporaryDirectory() as folder:
            path=Path(folder)/'a.th'
            with patch.dict(os.environ,TINGHUA_DEVICE='cpu'):
                w=Work.create(path,canvas=Canvas(20,20))
                with patch.object(work,'evaluate',wraps=work.evaluate) as renderer:
                    Work.open(path).info.clear()
                    self.assertTrue(Work.open(path).info)
                    self.assertEqual(renderer.call_count,1)
                    trial=w.preview([],intent='test')
                    w.accept(trial)
                    Work.open(path)
                    self.assertEqual(renderer.call_count,3)
                    with patch.dict(os.environ,TINGHUA_DEVICE='invalid'):
                        with self.assertRaises(ValueError):
                            Work.open(path)
                db=sqlite3.connect(path)
                try:
                    with db:
                        db.execute("UPDATE blocks SET data=x'00' WHERE kind='rgb'")
                finally:
                    db.close()
                with self.assertRaises(ValueError):
                    Work.open(path)

    def test_work_undo_and_redo_require_observed_version(self):
        from tinghua.draw_cli import execute, _args
        from tinghua.model import Conflict
        with TemporaryDirectory() as folder, patch.dict(os.environ,TINGHUA_DEVICE='cpu'):
            path=Path(folder)/'undo.th'
            w=Work.create(path,canvas=Canvas(10,10))
            original=w.current
            w.accept(w.preview([],intent='second'))
            for command, target in (('undo',0), ('redo',1)):
                with self.assertRaises(Conflict):
                    execute(_args([command,str(path),'--if-current',original]))
                current=Work.open(path).current
                result=execute(_args([command,str(path),'--if-current',current]))
                self.assertEqual(result['snapshot'],target)
