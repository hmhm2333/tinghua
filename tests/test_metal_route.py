"""Selection, precision and fragment order. No emulated result is a Metal GPU pass."""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

from tinghua import _metal, _opencl, brush, demo, platform_backend as backend
from tinghua.draw_cli import execute, _args
from tinghua.model import Canvas


class _Reference:
    """Interpret the native kernel's packed integer wire format in a test."""
    def __init__(self, code, names):
        assert names == ('compose',) and b'kernel void compose' in code

    def buffer(self, size):
        return bytearray(size)

    def put(self, buf, pixels):
        buf[:pixels.nbytes] = pixels.tobytes()

    def call(self, name, n, dst, src, count):
        assert name == 'compose' and n == count
        table = np.frombuffer(src, np.uint32).reshape(-1, 4)[:n]
        paper = np.frombuffer(dst, np.uint16).reshape(-1, 3)
        assert np.all(table[1:, 0] >= table[:-1, 0])
        for pos, red, green, packed in table.tolist():
            alpha = packed >> 16
            color = np.array([red, green, packed & 65535], np.uint32)
            paper[pos] = (paper[pos].astype(np.uint32)*(255-alpha)+color*alpha+127)//255

    def get(self, buf, shape, dtype):
        return np.frombuffer(buf, dtype).reshape(shape).copy()

    def close(self):
        pass


class MetalRoute(unittest.TestCase):
    def test_plain_no_driver_fallback_or_swallowed_build_errors(self):
        with patch.object(sys, 'platform', 'darwin'), patch.object(backend, 'load_opencl', side_effect=AssertionError), \
                patch.object(_metal, 'device_name', side_effect=backend.Unavailable('no Metal device')):
            with patch.dict(os.environ, TINGHUA_DEVICE='auto'):
                self.assertEqual(_opencl.select_plain(), (None, 'no Metal device'))
                self.assertEqual(backend.capabilities()['ordinary']['backend'], 'cpu')
                self.assertEqual(backend.capabilities()['atelier']['backend'], 'unavailable')
            for choice in ('gpu', 'metal'):
                with patch.dict(os.environ, TINGHUA_DEVICE=choice), self.assertRaises(backend.Unavailable):
                    _opencl.select_plain()
        with patch.dict(os.environ, TINGHUA_DEVICE='auto'), patch.object(sys, 'platform', 'darwin'), \
                patch.object(_metal, 'device_name', return_value='Test GPU'), \
                patch.object(_metal, 'MetalProgram', side_effect=RuntimeError('compile failed')):
            with self.assertRaisesRegex(RuntimeError, 'compile failed'):
                brush.render([], Canvas(64, 64))

    def test_device_cli_and_mode_switches(self):
        with patch.object(sys, 'platform', 'darwin'), patch.object(_metal, 'device_name', return_value='Test GPU'), \
                patch.object(backend, 'load_opencl', side_effect=AssertionError):
            for choice in ('auto', 'metal', 'gpu'):
                with patch.dict(os.environ, TINGHUA_DEVICE=choice):
                    info = execute(_args(['device', '--capabilities']))
                    self.assertEqual(info['ordinary']['backend'], 'metal')
                    self.assertEqual(info['atelier']['backend'], 'metal')
                    self.assertEqual(execute(_args(['device']))['backend'], 'metal')
            with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
                self.assertEqual(execute(_args(['device']))['backend'], 'cpu')
            with patch.dict(os.environ, TINGHUA_DEVICE='metal'):
                with self.assertRaisesRegex(backend.Unavailable, 'legacy'):
                    _opencl.select()

    def test_ordered_plain_contact_and_partial_repaint(self):
        canvas = Canvas(90, 64)
        marks = [brush.Stroke(canvas.mark(str(j), 'g', [4, 6, 42, 51, 78, 8, 41, 51],
                                          [2, 6, 1], [.35, .85, .3], pen),
                              (13*j, 30, 128), .63)
                 for j, pen in enumerate(['ink', 'side', 'dry', 'lift'] * 3)]
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            expected = brush.render(marks, canvas)
            first = brush.render(marks[:2], canvas)
            crop = brush._region(marks, canvas, (5, 11, 74, 57))
        with patch.dict(os.environ, TINGHUA_DEVICE='metal'), \
                patch.object(_metal, 'device_name', return_value='test'), \
                patch.object(_metal, 'MetalProgram', _Reference):
            self.assertEqual(brush.render(marks, canvas), expected)
            self.assertEqual(brush._repaint(marks[:2], first, marks, canvas), expected)
            np.testing.assert_array_equal(brush._region(marks, canvas, (5, 11, 74, 57)), crop)

    @unittest.skipUnless(sys.platform == 'darwin' and os.getenv('TINGHUA_DEVICE') in ('metal', 'gpu'),
                         'real macOS Metal device required')
    def test_native_ordinary_exact(self):
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            expected = brush.render(demo.flower())
        with patch.dict(os.environ, TINGHUA_DEVICE='metal'):
            self.assertEqual(brush.render(demo.flower()), expected)
