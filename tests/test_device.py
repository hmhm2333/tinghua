"""Backend selection and colour replay share the same contract."""
from dataclasses import replace
import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tinghua import _opencl, brush, demo, draw_cli
from tinghua.model import Canvas


class DeviceTests(TestCase):
    @patch("sys.platform", "win32")
    def test_selection(self):
        with patch.dict(os.environ, {}, clear=False), patch.object(_opencl, '_probe') as probe:
            os.environ.pop('TINGHUA_DEVICE', None)
            probe.return_value = (object(), None)
            self.assertIs(_opencl.select()[0], probe.return_value[0])
            probe.return_value = (None, 'no device')
            self.assertEqual(draw_cli.execute(draw_cli._args(['device'])),
                             dict(backend='cpu', device='NumPy', reason='no device'))
            os.environ['TINGHUA_DEVICE'] = 'gpu'
            with self.assertRaisesRegex(_opencl.Unavailable, 'no device'):
                brush.render(demo.flower())
            os.environ['TINGHUA_DEVICE'] = 'invalid'
            with self.assertRaises(ValueError):
                _opencl.select()

    @patch("sys.platform", "win32")
    def test_cpu_bypasses_probe_and_auto_reports_errors(self):
        with patch.object(_opencl, '_probe', side_effect=RuntimeError('build failed')):
            with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
                self.assertIsNone(_opencl.select()[0])
            with patch.dict(os.environ, TINGHUA_DEVICE='auto'):
                with self.assertRaisesRegex(RuntimeError, 'build failed'):
                    _opencl.select()

    def test_demo_pixels(self):
        with patch.dict(os.environ, TINGHUA_DEVICE='auto'):
            actual = brush.render(demo.flower())
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            self.assertEqual(actual, brush.render(demo.flower()))

    def test_contact_edges_and_patch(self):
        rng = np.random.default_rng(7)
        canvas = Canvas(320, 220, (657, 470))
        strokes = []
        for i in range(70):
            xy = rng.uniform(0, [320, 220], (rng.integers(2, 12), 2)).ravel().tolist()
            pressure = rng.uniform(.015, 1, 4).tolist()
            width = rng.uniform(.1, 14, 4).tolist()
            pen = ('ink', 'side', 'lift', 'dry')[i % 4]
            mark = canvas.mark(str(i), 'g', xy, width, pressure, pen)
            strokes.append(brush.Stroke(mark, rng.integers(0, 256, 3).tolist(), float(rng.random())))
        revised = strokes[:-1] + [replace(strokes[-1], rgb=(0, 30, 80))]
        with patch.dict(os.environ, TINGHUA_DEVICE='auto'):
            rgb = brush.render(strokes, canvas)
            area = brush._repaint(strokes, rgb, revised, canvas)
            self.assertEqual(area, brush.render(revised, canvas))
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            self.assertEqual(rgb, brush.render(strokes, canvas))
            self.assertEqual(area, brush.render(revised, canvas))
