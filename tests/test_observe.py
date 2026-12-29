"""Read-only observation, round trips and actual replay on the current ground."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from tinghua.model import Canvas, Conflict
from tinghua.observe import observe, try_strokes
from tinghua.preview import _png
from tinghua.work import Work
from tinghua.work_api import call


def line(key, xy, **options):
    return dict(kind='paint', id=key, owner='hand', xy=xy, w=2, p=1,
                rgb=[18, 70, 118], **options)


class Observation(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.base = line('base', [4, 10, 36, 10])
        self.work = Work.create(self.folder/'base.th', canvas=Canvas(40, 20, (100, 60)),
                                actions=[self.base])

    def test_visible_rgb_and_native_crop_with_letterbox(self):
        w = self.work
        path = self.folder/'crop.png'
        q = dict(box=[5.5, 8, 20, 12], points=[[12.5, 10], [39.9, 19.9]])
        result = observe(w, **q, output=path)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        image = np.frombuffer(w.rgb, np.uint8).reshape(60, 100, 3)
        crop = image[25:35, 13:50].tobytes()
        self.assertEqual(path.read_bytes(), _png(crop, (37, 10)))
        self.assertEqual(result['view'], dict(pixel_box=[13, 25, 50, 35],
                                              rgb_sha256=sha256(crop).hexdigest()))
        hit, miss = result['points']
        self.assertEqual(hit['pixel'], [31, 30])
        self.assertEqual(hit['rgb'], image[30, 31].tolist())
        self.assertNotEqual(hit['rgb'], [255]*3)
        self.assertEqual(miss['pixel'], [99, 54])
        self.assertEqual(miss['candidate_ids'], [])
        with self.assertRaises(FileExistsError):
            observe(w, output=path)
        self.assertEqual(path.read_bytes(), _png(crop, (37, 10)))

    def test_reject_replay_accept_and_reopen(self):
        w = self.work
        old = w.path.read_bytes()
        strokes = [line('slash', [2, 2, 38, 18]), line('extra', [2, 18, 7, 18])]
        q = dict(box=[19, 9, 21, 11], points=[[20, 10], [36, 3]], limit=1)
        trial = try_strokes(w, strokes)
        data = observe(w, draft=trial, **q)
        self.assertEqual(data['candidate_count'], 2)
        self.assertEqual(data['candidate_ids'], ['slash'])
        self.assertEqual(data['points'][1]['candidate_ids'], [])
        self.assertEqual(data['confirm'], trial.confirm)
        self.assertEqual(w.path.read_bytes(), old)
        self.assertEqual(observe(w, **q)['candidate_ids'], ['base'])
        diff = np.any(np.frombuffer(w.rgb, np.uint8).reshape(60, 100, 3) !=
                      np.frombuffer(trial.rgb, np.uint8).reshape(60, 100, 3), axis=2)
        y, x = np.where(diff)
        self.assertEqual(data['change']['pixel_box'], [x.min(), y.min(), x.max()+1, y.max()+1])
        self.assertEqual(data['change']['inside_pixels'], int(diff[27:33, 47:53].sum()))
        self.assertGreater(data['change']['pixels'], data['change']['inside_pixels'])
        w.reject(trial)
        self.assertEqual(w.path.read_bytes(), old)
        with self.assertRaises(Conflict):
            observe(w, draft=trial)
        retry = try_strokes(w, strokes)
        self.assertEqual(observe(w, draft=retry, **q), data)
        w.accept(retry)
        reopened = Work.open(w.path)
        self.assertEqual(reopened.rgb, trial.rgb)
        self.assertEqual(reopened.actions, [self.base, *strokes])
        self.assertEqual(observe(reopened, **q)['view'], data['view'])

    def test_guard_conflict_and_unmodified_view(self):
        w = self.work
        w.accept(w.preview(w.actions, protect={'keep': {'source': 'base'}}))
        draft = w.preview([dict(self.base, owner='other')])
        data = observe(w, draft=draft)
        self.assertEqual(data['change'], dict(pixels=0, inside_pixels=0, box=None, pixel_box=None))
        self.assertEqual(data['conflicts'], ['protected: keep'])
        with self.assertRaises(Conflict):
            w.accept(draft)
        with self.assertRaises(Conflict):
            observe(Work.open(w.path), draft=draft)

    def test_move_one_source_checks_old_and_new_footprints(self):
        w = self.work
        trial = w.preview([dict(self.base, xy=[4, 16, 36, 16])])
        data = observe(w, draft=trial, box=[0, 7, 40, 13], points=[[15, 10], [15, 16]])
        self.assertEqual(data['candidate_ids'], [])
        self.assertEqual([p['candidate_ids'] for p in data['points']], [[], ['base']])
        self.assertGreater(data['change']['inside_pixels'], 0)
        self.assertGreater(data['change']['pixels'], data['change']['inside_pixels'])
        l, t, r, b = data['change']['pixel_box']
        self.assertEqual(data['change']['box'], [l/2.5, (t-5)/2.5, r/2.5, (b-5)/2.5])

    def test_projection_and_exposure(self):
        w = self.work
        panel = dict(kind='panel', id='panel', box=[20, 2, 40, 18], side='back')
        ink = line('print', [2, 4, 9, 4], panel='panel', side='back', show=[1, 3])
        draft = w.preview([panel, ink])
        self.assertEqual(observe(w, draft=draft)['candidate_ids'], [])
        draft = w.preview([panel, ink], tick=1)
        hits = observe(w, draft=draft, points=[[34, 6], [5, 4]])['points']
        self.assertEqual([p['candidate_ids'] for p in hits], [['print'], []])

    def test_limits_and_host_only_output(self):
        w = self.work
        path = self.folder/'bad.png'
        for bad in (dict(points=None), dict(points=[[True, 1]]), dict(points=[[1, 2, 3]]),
                    dict(points=[[1, float('nan')]]), dict(points=[[0, 20]]),
                    dict(points=[[1, 1]]*33), dict(box=[1, 2, 40.1, 4]),
                    dict(limit=True), dict(limit=65), dict(limit=-1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                observe(w, output=path, **bad)
        with self.assertRaises(ValueError):
            call(w.path, dict(op='observe', output=str(path)))
        self.assertFalse(path.exists())
        result = call(w.path, dict(op='observe', limit=0, points=[[16, 10]]))
        self.assertNotIn('actions', result)
        self.assertEqual(result['candidate_ids'], [])
        self.assertEqual(result['points'][0]['candidate_count'], 1)
        self.assertEqual(result['points'][0]['candidate_ids'], [])

    @skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu', 'NVIDIA OpenCL')
    def test_partial_oil_uses_actual_prefix(self):
        from tinghua.painting import Painting
        p = Painting('wet-oil', 160, 80)
        p.stroke('横', '#f7bc34', [8, 40, 150, 40], 1.5, .9, until=.4)
        work = p.save(self.folder/'partial.th')
        front, future = observe(work, points=[[28, 46], [130, 40]])['points']
        self.assertEqual(front['candidate_ids'], ['s1'])
        self.assertEqual(future['candidate_ids'], [])

    @skipUnless(os.name == 'nt' and os.getenv('TINGHUA_DEVICE') == 'gpu', 'NVIDIA OpenCL')
    def test_display_space_for_rotated_graphite_and_pressed_faces(self):
        from tinghua.painting import Painting
        p = Painting('graphite', 960, 720)
        p.stroke('hb', None, [100, 55, 140, 55], 2, .9)
        old = Work.create(self.folder/'old.th', canvas=Canvas(720, 960, paper='graphite'),
                          recipe=7, actions=p.actions)
        samples = observe(old, points=[[55, 840], [120, 55]])['points']
        self.assertEqual([s['candidate_ids'] for s in samples], [['s1'], []])
        p = Painting('transfer')
        p.stroke('ink', '#663311', [100, 55, 140, 55], 2, .8, face='right')
        p.press('right', ['s1'], .5)
        faces = p.save(self.folder/'faces.th')
        data = observe(faces, points=[[120, 55], [600, 55], [360, 55]])
        self.assertEqual(data['candidate_count'], 1)
        self.assertEqual([s['candidate_ids'] for s in data['points']], [[], ['s1'], ['s1']])
