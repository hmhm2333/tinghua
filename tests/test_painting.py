"""Authoring without a study, old label, sample image or checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import os
import json
import numpy as np

from tinghua.atelier.works import canvas_for
from tinghua.atelier.pigment import apply, encode_rgb, mix
from tinghua.painting import Painting, pigment
from tinghua.draw_cli import _args, execute
from tinghua.work import Work


class Composing(TestCase):
    def test_pigment_matches_srgb_at_full_coverage(self):
        for swatch in ("#000000", "#ff005a", "#ffFFff", "#7096c5"):
            rgb = apply(np.zeros(3), pigment(swatch), 1., 'opaque')
            self.assertEqual(encode_rgb(rgb).tobytes().hex(), swatch[1:].lower())
        with self.assertRaises(ValueError):
            pigment("#123")
        color = mix([pigment('#abedf0'),pigment('#b88d88')],[2,1])
        p = Painting('ink', 100, 153)
        p.stroke('写', color, [36,25,40,150], .7, .5)
        self.assertTrue(json.dumps(p.actions, allow_nan=False))

    def test_materials_and_public_drawings_are_independent(self):
        data = execute(_args(['studies']))
        self.assertFalse(data['studies'])
        self.assertEqual(len(data['brushes']), 6)
        self.assertIn('wet-oil',data['materials'])
        self.assertNotIn('koi',data['materials'])
        for mat in data['materials']:
            if mat != 'transfer':
                self.assertEqual(canvas_for(mat, 95, 211).pixels, (190,422))
        with self.assertRaises(ValueError):
            Painting('transfer', 120, 140)
        with self.assertRaises(ValueError):
            Painting('wax', 63, 160)

    def test_width_message_matches_material_limits(self):
        p = Painting('ink', 80, 96)
        for width in (.09, 15):
            with self.assertRaisesRegex(ValueError, r"material half-width outside \[0.1, 14\]"):
                p.stroke('写', '#111111', [5, 12, 24, 40], width, .5)
        self.assertEqual(p.actions, [])

    def test_inputs_are_not_shared(self):
        p = Painting('plane',130,85)
        angle = [.13,.33]
        k = p.stroke('排', '#890c5a', [10,15,70,45], [2.,4.], [.2,.4,.5,.8], angle=angle)
        angle[0] = .7
        row = p.actions[0]
        self.assertEqual(row['params']['angle'], [.13,.33])
        self.assertEqual(row['id'],k)
        self.assertEqual(row['seed'],k)
        with self.assertRaises(ValueError):
            p.stroke('排', '#890c5a', [10,15,131,45], 1, .1, angle=angle)
        self.assertEqual(len(p.actions),1)


@skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu',
            'optional NVIDIA OpenCL materials')
class NewSheets(TestCase):
    def test_graphite_in_unrotated_portrait_and_landscape(self):
        with TemporaryDirectory() as temp:
            for w,h in ((96,144),(145,90)):
                drawing = Painting('graphite',w,h)
                drawing.stroke('hb',None,[3,10,w-7,h-2],2,.6)
                drawing.stroke('lift',None,[5,10,w-4,h-3],3,.8)
                target = Path(temp)/f'{w}.th'
                work = drawing.save(target)
                self.assertEqual(work.canvas_info()['rotation'],0)
                self.assertEqual(work.canvas.pixels,(2*w,2*h))
                self.assertEqual(Work.open(target).rgb,work.rgb)
                trial=work.preview(work.actions[:1])
                self.assertNotEqual(trial.rgb,work.rgb)
                work.reject(trial)

    def test_opaque_contacts_are_explicit_and_editable(self):
        with TemporaryDirectory() as tmp:
            for material,brush in [('wet-oil','挑'),('silk','晕'),('ink','扫'),('wax','沿')]:
                drawing = Painting(material,120,75)
                drawing.stroke(brush,'#3C6890',[8,30,74,41,90,26],2,.5,id='a')
                work=drawing.save(Path(tmp)/(material+'.th'))
                proposal=work.actions
                proposal[0].update(id='different',owner='nobody')
                trial=work.preview(proposal)
                self.assertEqual(trial.rgb,work.rgb)
                work.accept(trial)
                self.assertEqual(Work.open(work.path).actions,proposal)

    def test_press_uses_separate_contacts(self):
        with TemporaryDirectory() as tmp:
            p = Painting('transfer')
            key=p.stroke('ink','#CD9933',[18,23,153,80],3,.63,face='right')
            p.press('right',[key],.4)
            work=p.save(Path(tmp)/'pair.th')
            self.assertGreater(work.info['transferred'],0)
            self.assertEqual(work.info['kept']+work.info['transferred'],work.info['original'])
