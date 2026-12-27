"""Standalone variable-paper acceptance tests."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
from struct import unpack
from tempfile import TemporaryDirectory
from unittest import TestCase

from tinghua import saved
from tinghua.brush import Stroke, render
from tinghua.draw_cli import main
from tinghua.model import Canvas, DEFAULT
from tinghua.pick import Viewport
from tinghua.sheet import Sheet, compare


def cli(*args):
    out = StringIO()
    with redirect_stdout(out):
        main(list(map(str, args)))
    return json.loads(out.getvalue())


class CanvasTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.work = self.root / 'canvas.th'

    def test_shapes_tiles_and_picking(self):
        for i, (w, h, px) in enumerate([(360, 640, (243, 431)), (600, 600, (257, 257)),
                                        (900, 300, (901, 300)), (17, 21, (1, 1)),
                                        (960, 960, (96, 80))]):
            with self.subTest(pixels=px):
                canvas = Canvas(w, h, px)
                path = self.root / f'{i}.th'
                strokes = [Stroke(canvas.mark(str(j), 'line', (0, 0, w, h), 7, .7, pen),
                                  (30, 100, 45)) for j, pen in enumerate(('side', 'dry'))]
                sheet = Sheet.create(path, strokes, canvas=canvas)
                self.assertEqual(saved.history(path)['format'], 8)
                n, restored, rgb = saved.raster(path)
                self.assertEqual((n, restored, rgb), (0, canvas, sheet.current.rgb))
                self.assertEqual(len(rgb), 3*px[0]*px[1])
                self.assertEqual(saved.pick(path, w, h)[1].geometry_owner, 'line')
                self.assertEqual(Sheet.open(path).current, sheet.current)
                view = Viewport(0, 0, *px, canvas=canvas)
                self.assertEqual(view.to_paper(*view.to_screen(w/2, h/2)), (w/2, h/2))
                self.assertEqual(view.to_screen(0, 0), canvas.transform[:2])
                with self.assertRaises(ValueError):
                    canvas.mark('bad', 'bad', (0, 0, w, h+1))

    def test_fit_and_resize_export(self):
        sheet = cli('new', self.work, '--design', 200, 400, '--pixels', 400, 400)
        self.assertEqual(sheet['canvas']['offset'], [100, 0])
        score = self.root / 'score.json'
        score.write_text(json.dumps([dict(mark=dict(id='a', owner='b', xy=[0, 0, 0, 400], w=12),
                                          rgb=[10, 20, 30])]), 'utf8')
        args = [self.work, score, '--if-current', sheet['current']]
        trial = cli('preview', *args, '--output', self.root/'proof.png')
        cli('apply', *args, '--confirm', trial['confirm'])
        rgb = saved.picture(self.work)[1]
        self.assertEqual(rgb[:300], b'\xff'*300)
        self.assertEqual(rgb[300:303], bytes([10,20,30]))
        prior = self.work.read_bytes()
        out = self.root/'scaled.png'
        cli('export', self.work, '--pixels', 301, 602, '--output', out)
        self.assertEqual(unpack('>II', out.read_bytes()[16:24]), (301,602))
        proof = cli('compare', self.work, '--pixels', 300,600, '--output', self.root/'cmp')
        copy = self.root/'other.th'
        cli('copy', self.work, '--pixels', 300,600, '--output', copy, '--confirm', proof['confirm'])
        self.assertEqual(Sheet.open(copy).canvas, Canvas(200,400,(300,600)))
        self.assertEqual(prior, self.work.read_bytes())
        other = Sheet.open(self.work)
        other.undo()
        other.redo()
        self.assertEqual(other.current.rgb, rgb)

    def test_reject_invalid_and_mismatched(self):
        for args in [(0,10), (4,True), (1,2,[100,0]), (1,2,[100,3.5]), (1,2,[8192,8192])]:
            with self.assertRaises(ValueError):
                Canvas(*args)
        big = Canvas(700, 700)
        with self.assertRaises(ValueError):
            render([Stroke(big.mark('a','a',(0,0,520,540)), (1,2,3))], DEFAULT)
        Sheet.create(self.work, canvas=Canvas(360,640))
        db = sqlite3.connect(self.work)
        try:
            db.execute('PRAGMA user_version=7')
        finally:
            db.close()
        for read in (Sheet.open, saved.picture, compare):
            with self.assertRaises(ValueError):
                read(self.work)

    def test_local_preview_matches_full_replay(self):
        c = Canvas(140, 95, (317, 337))
        def stroke(i, xy, pen):
            return Stroke(c.mark(str(i),'g',xy,[1,12,3],[1,.3,.9],pen), (10,25,120),.63)
        base = [stroke(1,[0,0,80,65,140,95],'dry'),stroke(2,[1,95,66,34,132,1],'side'),
                stroke(3,[45,40,65,45],'lift'),stroke(4,[32,34,74,38],'ink')]
        sheet = Sheet.create(self.work,base,canvas=c)
        for edits in (base[:2]+base[3:], base+[stroke(5,[0,0,5,2],'side')],
                      base[:2]+[stroke(3,[88,65,94,85],'dry')]+base[3:], base[::-1], base):
            self.assertTrue(sheet.preview(edits).rgb == render(edits,c))
