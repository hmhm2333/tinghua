"""Host policy tests. Mock devices do not establish cross-platform pixel parity."""
import ctypes as ct
import json
import os
import sys
import unittest
from unittest.mock import Mock, patch

from tinghua import _opencl, brush, platform_backend as backend
from tinghua.atelier import works
from tinghua.model import Canvas


def gpu(vendor='Apple', units=8, fp64=False):
    return backend.GPU(ct.c_void_p(1), vendor + ' GPU', vendor, units, fp64)


class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, TINGHUA_DEVICE='auto'))
        _opencl._probe.cache_clear()
        self.addCleanup(_opencl._probe.cache_clear)

    def test_system_loaders(self):
        with patch.object(sys, 'platform', 'win32'), patch.object(ct, 'WinDLL', create=True) as load:
            backend.load_opencl()
            load.assert_called_once_with('OpenCL.dll', winmode=0x800)
        for platform, path in [('darwin', '/System/Library/Frameworks/OpenCL.framework/OpenCL'),
                               ('linux', 'libOpenCL.so.1')]:
            with patch.object(sys, 'platform', platform), patch.object(ct, 'CDLL') as load:
                backend.load_opencl()
                load.assert_called_once_with(path)

    def test_no_platform_is_distinct_from_unexpected_driver_errors(self):
        lib = Mock()
        lib.clGetPlatformIDs.return_value = -1001
        with self.assertRaisesRegex(backend.Unavailable, 'no OpenCL platform'):
            list(backend._devices(lib))
        lib.clGetPlatformIDs.return_value = -5
        with self.assertRaisesRegex(RuntimeError, 'OpenCL error -5'):
            list(backend._devices(lib))
        lib.clGetDeviceIDs.assert_not_called()

    def test_windows_preserves_different_selection_rules(self):
        first, fast, last = gpu('NVIDIA'), gpu('AMD', 64, True), gpu('NVIDIA', 32, True)
        with patch.object(sys, 'platform', 'win32'):
            devices = [first, fast, last]
            self.assertIs(backend.ordinary_gpu(devices), fast)
            self.assertIs(backend.atelier_gpu(devices), first)
            with self.assertRaisesRegex(backend.Unavailable, 'NVIDIA'):
                backend.atelier_gpu([fast])

    def test_mac_explicit_opencl_keeps_float_only_atelier(self):
        with patch.object(sys, 'platform', 'darwin'), patch.object(backend, 'load_opencl'), \
             patch.object(backend, '_devices', return_value=[gpu()]), \
             patch.dict(os.environ, TINGHUA_DEVICE='opencl'):
            with self.assertRaisesRegex(backend.Unavailable, 'cl_khr_fp64'):
                _opencl.select_plain()
            self.assertEqual(backend.atelier_device()[1].name, 'Apple GPU')
            report = json.loads(json.dumps(backend.capabilities()))
            self.assertTrue(report['experimental'])
            self.assertEqual(report['verification'], 'device-selection-only')
            self.assertEqual(report['ordinary']['backend'], 'unavailable')
            self.assertEqual(report['atelier']['backend'], 'opencl')

    def test_linux_opencl_is_never_automatic(self):
        with patch.object(sys, 'platform', 'linux'), patch.object(backend, 'load_opencl'), \
             patch.object(backend, '_devices', return_value=[gpu(fp64=True)]):
            self.assertEqual(backend.capabilities()['ordinary']['backend'], 'cpu')
            with patch.dict(os.environ, TINGHUA_DEVICE='gpu'):
                report = backend.capabilities()
                self.assertEqual(report['ordinary']['backend'], 'opencl')
                self.assertEqual(report['atelier']['backend'], 'unavailable')
                with patch.object(_opencl, '_Engine', return_value=object()):
                    self.assertIsNotNone(_opencl.select()[0])
            self.assertIsNone(_opencl.select()[0])

    def test_force_cpu_and_invalid_mode_do_not_touch_driver(self):
        with patch.object(backend, 'load_opencl') as load:
            os.environ['TINGHUA_DEVICE'] = 'cpu'
            self.assertEqual(backend.capabilities()['ordinary']['backend'], 'cpu')
            self.assertIsNone(_opencl.select()[0])
            with self.assertRaisesRegex(ValueError, 'OpenCL GPU'):
                backend.atelier_device()
            os.environ['TINGHUA_DEVICE'] = 'other'
            for call in (_opencl.select, backend.atelier_device, backend.capabilities):
                with self.assertRaisesRegex(ValueError, 'TINGHUA_DEVICE'):
                    call()
            load.assert_not_called()

    @patch("sys.platform", "win32")
    def test_missing_runtime_vs_driver_failure(self):
        with patch.object(backend, 'load_opencl', side_effect=backend.Unavailable('missing runtime')):
            self.assertEqual(_opencl.select(), (None, 'missing runtime'))
            with patch.dict(os.environ, TINGHUA_DEVICE='gpu'):
                with self.assertRaisesRegex(backend.Unavailable, 'missing runtime'):
                    _opencl.select()
        _opencl._probe.cache_clear()
        with patch.object(backend, 'load_opencl'), \
             patch.object(backend, '_devices', side_effect=RuntimeError('OpenCL error -5')):
            for call in (_opencl.select, backend.capabilities):
                with self.assertRaisesRegex(RuntimeError, 'OpenCL error -5'):
                    call()
