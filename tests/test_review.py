from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua import store
from tinghua.actions import paint
from tinghua.brush import Stroke
from tinghua.model import Canvas
from tinghua.preview import _png
from tinghua.review import review
from tinghua.sheet import Sheet
from tinghua.work import Work


class ReviewTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path, self.other, self.out = root/'甲 #1.th', root/'乙.th', root/'view.png'
        self.enterContext(patch.dict(os.environ, TINGHUA_DEVICE='cpu'))
        self.canvas = Canvas(40, 20, pixels=(120, 80))
        self.line = Stroke(self.canvas.mark('line', 'a', [4, 4, 18, 12], w=2), (40, 80, 160))

    def test_current_full_work_after_undo_without_renderer(self):
        work = Work.create(self.path, canvas=self.canvas)
        work.accept(work.preview([paint(self.line)]))
        rgb = work.rgb
        work.accept(work.preview([]))
        work.undo()
        before = self.path.read_bytes()
        with patch('tinghua._opencl.select', side_effect=AssertionError('device requested')):
            info = review(str(self.path), str(self.out))
        self.assertEqual(json.loads(json.dumps(info))['snapshot'], 1)
        self.assertEqual(info['pixels'], [120, 80])
        self.assertEqual(self.out.read_bytes(), _png(rgb, (120, 80)))
        self.assertEqual(self.path.read_bytes(), before)

    def test_absolute_mask_crop_and_mirror_each_panel(self):
        work = Work.create(self.path, canvas=self.canvas, actions=[paint(self.line)])
        sheet = Sheet.create(self.other, canvas=Canvas(80, 40, (120, 80)))
        before = [p.read_bytes() for p in (self.path, self.other)]
        with patch('tinghua._opencl.select', side_effect=AssertionError('device requested')):
            info = review(self.path, self.out, compare=self.other, mirror=True,
                          box=[3, 2, 21, 16], mask=[1, 5, 8, 8])
        self.assertEqual(info['pixel_box'], [9, 16, 63, 58])
        self.assertEqual(info['pixel_mask'], [3, 25, 24, 34])
        self.assertEqual(info['compare_snapshot'], 0)
        self.assertEqual(info['gap'], 12)
        expected = np.full((42, 120, 3), 64, dtype=np.uint8)
        for start, rgb in ((0, work.rgb), (66, sheet.current.rgb)):
            image = np.frombuffer(rgb, dtype=np.uint8).reshape(80, 120, 3)
            expected[:, start:start+54] = image[16:58, 9:63][:, ::-1]
            expected[9:18, start+39:start+54] = 128
        self.assertEqual(self.out.read_bytes(), _png(expected.tobytes(), (120, 42)))
        self.assertEqual([p.read_bytes() for p in (self.path, self.other)], before)

    def test_sheet_fractional_edges_multiple_sampling_rates(self):
        for i, (pixels, bounds) in enumerate([((60, 30), [3, 4, 17, 14]),
                                              ((40, 16), [5, 2, 13, 8])]):
            with self.subTest(pixels=pixels):
                path = self.path.with_name(f'{i}.th')
                out = path.with_suffix('.png')
                sheet = Sheet.create(path, [self.line], canvas=Canvas(40, 20, pixels))
                info = review(path, out, box=(2.25, 3, 11, 9))
                self.assertEqual(info['pixel_box'], bounds)
                x, y, u, v = bounds
                image = np.frombuffer(sheet.current.rgb, dtype=np.uint8).reshape(pixels[1], pixels[0], 3)
                self.assertEqual(out.read_bytes(), _png(image[y:v, x:u].tobytes(), (u-x, v-y)))

    def test_reject_mismatch_and_bad_options_before_writing(self):
        Sheet.create(self.path, canvas=self.canvas)
        for i, canvas in enumerate((Canvas(40, 20), Canvas(40, 21, (120, 80)))):
            path = self.other.with_name(f'other{i}.th')
            Sheet.create(path, canvas=canvas)
            with self.assertRaisesRegex(ValueError, 'comparison'):
                review(self.path, self.out, compare=path)
        for bad in ([2, 1, 2, 4], [0, 0, 1, 21], [False, 1, 3, 4], [0, 1, float('nan'), 2], 'code'):
            for key in ('box', 'mask'):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    review(self.path, self.out, **{key: bad})
        with self.assertRaises(ValueError):
            review(self.path, self.out, mirror='false')
        with self.assertRaises(FileNotFoundError):
            review(self.path, self.out, compare=self.other)
        self.assertFalse(self.other.exists())
        self.assertFalse(self.out.exists())

    def test_only_saved_data_and_new_png(self):
        Sheet.create(self.path, canvas=self.canvas)
        script = self.other.with_suffix('.py')
        script.write_text('raise AssertionError()', encoding='utf8')
        with self.assertRaises(ValueError):
            review(script, self.out)
        with self.assertRaises(ValueError):
            review(self.path, self.out, compare=script)
        with self.assertRaises(ValueError):
            review(self.path, self.other)
        self.other.write_bytes(script.read_bytes())
        with self.assertRaises(sqlite3.DatabaseError):
            review(self.other, self.out)
        self.assertFalse(self.out.exists())
        self.out.write_bytes(b'previous')
        with self.assertRaises(FileExistsError):
            review(self.path, self.out)
        self.assertEqual(self.out.read_bytes(), b'previous')

    def test_corrupt_current_work_does_not_replay_or_use_older_pixels(self):
        work = Work.create(self.path, canvas=self.canvas)
        work.accept(work.preview([paint(self.line)]))
        with closing(sqlite3.connect(self.path)) as db, db:
            key, = db.execute('SELECT manifest FROM revisions WHERE id=1').fetchone()
            tile = store.Reader(db).json('version', key)['tiles'][0]
            db.execute('UPDATE blocks SET size=size+1 WHERE key=?', (tile,))
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'corrupt rgb block'):
            review(self.path, self.out)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.path.read_bytes(), before)
