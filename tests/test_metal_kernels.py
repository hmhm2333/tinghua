"""Capture the actual atelier programs before device selection, including brush inserts."""
from contextlib import closing
from importlib import import_module
import os
import re
import sys
import unittest
from unittest.mock import patch

import numpy as np

from tinghua import atelier
from tinghua.atelier import base, dots, oil, opencl
from tinghua.atelier.graphite.opencl import OpenCL as Graphite
from tinghua.atelier.ink import wicking
from tinghua.atelier.ink.contact import Xuan
from tinghua.atelier.metal_kernels import compile_source
from tinghua.atelier.wash.stock import Stock


def _capture(build, *args, **kwargs):
    class Captured(Exception):
        pass

    def stop(self, code, kernels):
        raise Captured(code, kernels)

    with patch.object(opencl.Program, '__init__', stop):
        try:
            build(*args, **kwargs)
        except Captured as result:
            return result.args
    raise AssertionError(f'{build} did not construct a Program')


def _programs():
    size = 67, 43
    yield 'grain', _capture(opencl.OpenCL, *size)
    yield 'xuan', _capture(Xuan, *size)
    yield 'graphite', _capture(Graphite, *size)
    # Plane imports optional OpenCV for paper texture. No texture is made here.
    with patch.dict(sys.modules, cv2=object()), patch.object(atelier, 'plane', create=True):
        plane = import_module('tinghua.atelier.plane')
    for label, setup in [('flat', plane.setup), ('square', dots.setup)]:
        sheet, glaze = base._paper(*size)
        setup(sheet, glaze)
        yield label, _capture(sheet.OpenCL, *size)
    for variant, initial in [('impasto', False), ('relief-oil', False),
                             ('wet-oil', True), ('wet-oil', False)]:
        sheet, glaze = base._paper(*size)
        oil._install(sheet, glaze, variant, initial)
        yield 'legacy-oil' if initial else variant, _capture(sheet.OpenCL, *size)
    yield 'wash', _capture(Stock, *size)
    rgb = np.ones((1, 1, 3), 'f')
    water = np.ones((1, 1), 'f')
    yield 'ink', _capture(wicking.advance, rgb, water, water, rgb, start=0, steps=1)


class MetalKernelTests(unittest.TestCase):
    def test_real_programs_keep_their_grid_and_argument_order(self):
        programs = dict(_programs())
        self.assertEqual(len(programs), 11)
        self.assertEqual(len(set(programs.values())), 10)
        self.assertEqual([label for label, (code, _) in programs.items()
                          if b'tool==19' in code], ['xuan'])
        self.assertEqual(len({k for _, keys in programs.values() for k in keys}), 16)
        for label, (code, keys) in programs.items():
            with self.subTest(label=label):
                msl = compile_source(code, keys).decode()
                self.assertTrue(msl.startswith('#include <metal_stdlib>'))
                self.assertNotRegex(msl, r'\b(global|get_global_id|native_\w+|convert_\w+|'
                                         r'atomic_add|as_uint|vload3|vstore3|hypot|pown)\b')
                self.assertNotRegex(msl, r'\((float[234]|uchar3|int[34])\)\s*\(')
                self.assertEqual(msl.count('[[thread_position_in_grid]]'), len(keys))
                entries = re.findall(r'kernel void (\w+)\(([^{}]+)\)\s*\{', msl)
                self.assertCountEqual([name for name, _ in entries], keys)
                for name, params in entries:
                    orig = re.search(rf'kernel void {name}\(([^)]+)\)', code.decode())[1]
                    *args, thread = params.split(',')
                    self.assertEqual(thread.strip(), 'uint th_gid [[thread_position_in_grid]]')
                    for i, (cl, metal) in enumerate(zip(orig.split(','), args, strict=True)):
                        cl = cl.strip()
                        if cl.startswith('global '):
                            decl = cl.replace('global ', 'device ')
                            if name == 'deposit' and i == 0:
                                decl = 'device atomic_uint *plane'
                        else:
                            dtype, var = cl.split()
                            decl = f'constant {dtype}& {var}'
                        self.assertEqual(metal.strip(), f'{decl} [[buffer({i})]]')
                for macro in re.findall(r'#define .*', code.decode()):
                    self.assertIn(macro, msl)
                self.assertEqual(msl.count('th_add(&plane'), code.count(b'atomic_add(&plane'))
                self.assertEqual(msl.count('th_gid') - len(keys), code.count(b'get_global_id(0)'))
                self.assertEqual(msl.count('as_type<uint>'), code.count(b'as_uint'))

    def test_program_sends_msl_to_metal(self):
        with patch('tinghua.platform_backend.use_metal', return_value=True), \
             patch('tinghua._metal.MetalProgram') as metal:
            for label, (code, keys) in _programs():
                with self.subTest(label=label):
                    opencl.Program(code, keys).close()
                    metal.assert_called_once_with(compile_source(code, keys), keys)
                    metal.reset_mock()

    def test_float_scalar_and_unsupported_source(self):
        code = b'kernel void stock(global float *a, float scale) {a[get_global_id(0)] *= scale;}'
        self.assertIn(b'constant float& scale [[buffer(1)]]', compile_source(code, ('stock',)))
        for bad in (b'', b'// ' + code, code.replace(b'float scale', b'double scale'),
                    code.replace(b'id(0)', b'id(1)'), code + code):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compile_source(bad, ('stock',))
        with self.assertRaises(ValueError):
            compile_source(code, ('wick',))

    @unittest.skipUnless(sys.platform == 'darwin' and os.getenv('TINGHUA_DEVICE') in ('gpu', 'metal'),
                         'requires macOS and TINGHUA_DEVICE=gpu or metal')
    def test_native_libraries_and_pipelines(self):
        from tinghua._metal import MetalProgram

        for label, (code, keys) in _programs():
            with self.subTest(label=label), closing(MetalProgram(compile_source(code, keys), keys)) as gpu:
                if label == 'grain':
                    self._overlap(gpu)
                elif label == 'wash':
                    # Three tightly packed pixels. Include ties and both saturation limits.
                    pixels = np.array([[-1, .5, 1.5, 0], [2.5, 3.5, 256, 0], [4, 7, 11, 0]], 'f')
                    sheet, rgb = gpu.buffer(pixels.nbytes), gpu.buffer(9)
                    gpu.put(sheet, pixels)
                    gpu.call('view', 3, sheet, rgb)
                    self.assertEqual(gpu.get(rgb, (9,), np.uint8).tolist(),
                                     [0, 0, 2, 2, 4, 255, 4, 7, 11])

    def _overlap(self, gpu):
        # Multiple groups deposit on the same pixels. No integer contribution may be lost.
        n, count = 67 * 43, 33
        tooth, plane = gpu.buffer(4*n), gpu.buffer(4*n)
        gpu.call('stock', n, tooth)
        inputs = [gpu.buffer(16*count) for _ in range(3)]
        for buf, v in zip(inputs, [(28, 20, 34, 20), (3, 3, 3, 3), (.8, .8, 4, 1)]):
            gpu.put(buf, np.tile(np.array(v, 'f'), (count, 1)))

        def render(copies):
            gpu.call('empty', n, plane)
            gpu.call('deposit', 32*copies, plane, tooth, *inputs, 0, 0, 0, 67, 43)
            return gpu.get(plane, (n,), np.uint32)

        single = render(1)
        self.assertTrue(single.any())
        np.testing.assert_array_equal(render(count), single * count)
