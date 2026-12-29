"""Metal host tests. Only NativeMetalTests submit work to a GPU."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os
import struct
import sys
from threading import Event, get_ident
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from tinghua import _metal as metal
from tinghua.platform_backend import Unavailable


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        metal._runtime.cache_clear()
        self.addCleanup(metal._runtime.cache_clear)

    def test_non_mac_never_loads_frameworks(self):
        with patch.object(sys, 'platform', 'win32'), patch.object(ct, 'CDLL') as load:
            with self.assertRaisesRegex(Unavailable, 'macOS'):
                metal.device_name()
            with self.assertRaisesRegex(Unavailable, 'macOS'):
                metal.MetalProgram(b'', ())
            load.assert_not_called()

    def test_missing_loader_and_access_error(self):
        with patch.object(sys, 'platform', 'darwin'), patch.object(ct, 'CDLL') as load:
            load.side_effect = OSError('missing')
            with self.assertRaisesRegex(Unavailable, 'missing'):
                metal.device_name()
            load.side_effect = PermissionError('denied')
            with self.assertRaises(PermissionError):
                metal.device_name()


class HostTests(unittest.TestCase):
    """Substitute the C symbols only. Exercise the real selectors and memory copies."""

    def setUp(self):
        self.symbols = Mock()
        self.symbols.objc_getClass.side_effect = lambda key: key
        self.symbols.sel_registerName.side_effect = lambda key: key.decode()
        self.symbols.MTLCreateSystemDefaultDevice.return_value = 0x100000001
        self.msg = defaultdict(Mock)
        self.types = {}
        native = ct.CFUNCTYPE

        def prototype(result, *args):
            def bind(symbol):
                name, lib = symbol
                if name != 'objc_msgSend':
                    return getattr(lib, name)
                selector = lib.sel_registerName.call_args.args[0].decode()
                self.types[selector] = (result, *args)
                # Cross the local libffi boundary for both by-value MTLSize
                # arguments and the buffer/scalar pointers (not a macOS ABI test).
                if selector in ('dispatchThreadgroups:threadsPerThreadgroup:',
                                'dispatchThreads:threadsPerThreadgroup:',
                                'setBuffer:offset:atIndex:', 'setBytes:length:atIndex:'):
                    thunk = native(result, *args)(
                        lambda obj, cmd, *values: self.msg[selector](obj, *values))
                    return lambda obj, sel, *values: thunk(obj, 1, *values)
                return lambda obj, sel, *values: self.msg[sel](obj, *values)
            return bind

        with patch.object(ct, 'CDLL', return_value=self.symbols), \
             patch.object(ct, 'CFUNCTYPE', side_effect=prototype):
            api = metal._Runtime()
        self.enterContext(patch.object(metal, '_runtime', return_value=api))
        self.msg['new'].side_effect = lambda cls: get_ident()
        self.msg['name'].return_value = b'Test GPU'
        self.msg['respondsToSelector:'].return_value = False
        self.msg['localizedDescription'].return_value = b'test driver detail'
        self.msg['UTF8String'].side_effect = lambda text: text
        self.msg['stringWithUTF8String:'].side_effect = lambda cls, text: text
        self.msg['newCommandQueue'].return_value = 2
        self.compile = self.msg['newLibraryWithSource:options:error:']
        self.compile.return_value = 3
        self.msg['newFunctionWithName:'].return_value = 4
        self.pipeline = self.msg['newComputePipelineStateWithFunction:error:']
        self.pipeline.return_value = 5
        self.msg['maxTotalThreadsPerThreadgroup'].return_value = 64
        self.memory = {}

        def allocate(device, size, options):
            block = ct.create_string_buffer(size)
            handle = ct.addressof(block)
            self.memory[handle] = block
            return handle

        self.msg['newBufferWithLength:options:'].side_effect = allocate
        self.msg['contents'].side_effect = lambda handle: ct.addressof(self.memory[handle])
        self.msg['commandBuffer'].return_value = 6
        self.msg['computeCommandEncoder'].return_value = 7
        self.msg['status'].return_value = 4
        self.release = self.msg['release']

    def program(self):
        program = metal.MetalProgram(b'// test', ('paint',))
        self.addCleanup(program.close)
        return program

    def test_probe_does_not_compile_and_nil_device_is_unavailable(self):
        self.assertEqual(metal.device_name(), 'Test GPU')
        self.release.assert_called_once_with(0x100000001)
        self.symbols.MTLCreateSystemDefaultDevice.return_value = None
        with self.assertRaisesRegex(Unavailable, 'GPU'):
            metal.device_name()
        with self.assertRaisesRegex(Unavailable, 'GPU'):
            self.program()
        self.msg['newCommandQueue'].assert_not_called()
        self.compile.assert_not_called()
        self.assertEqual(self.msg['drain'].call_count, 3)

    def test_compile_pipeline_and_missing_function_unwind(self):
        def fail(*args):
            ct.cast(args[-1], ct.POINTER(ct.c_void_p))[0] = 44
            return None

        self.compile.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, 'compilation.*test driver detail') as err:
            self.program()
        self.assertNotIsInstance(err.exception, Unavailable)
        self.assertEqual(self.release.call_args_list, [call(2), call(0x100000001)])
        self.compile.side_effect = None
        self.release.reset_mock()
        self.pipeline.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, 'pipeline.*paint.*test driver detail'):
            self.program()
        self.assertEqual(self.release.call_args_list, [call(4), call(3), call(2), call(0x100000001)])
        self.release.reset_mock()
        self.msg['newFunctionWithName:'].return_value = None
        with self.assertRaisesRegex(RuntimeError, 'function lookup.*paint'):
            self.program()
        self.assertEqual(self.release.call_args_list, [call(3), call(2), call(0x100000001)])

    def test_untyped_partial_transfers_and_independent_readback(self):
        program = self.program()
        self.assertEqual(program.device, 'Test GPU')
        buf = program.buffer(24)
        self.assertNotIsInstance(buf, int)
        self.msg['newBufferWithLength:options:'].assert_called_once_with(0x100000001, 24, 0)
        raw = np.arange(24, dtype=np.uint8)
        program.put(buf, raw)
        old = program.get(buf, (2, 4, 3), np.uint8)
        data = np.array([0xFFEEDDCC, 0, 0x7FC00001, 0], np.uint32)[::2]
        program.put(buf, data)
        copy = program.get(buf, (6,), np.int32)
        self.assertEqual(copy.tobytes(), data.tobytes() + raw[8:].tobytes())
        self.assertEqual(program.get(buf, (2,), np.float32).tobytes(), data.tobytes())
        columns = np.asfortranarray(raw.reshape(4, 6))
        program.put(buf, columns)
        self.assertEqual(program.get(buf, (24,), np.uint8).tobytes(), columns.tobytes('A'))
        program.close()
        program.close()
        self.assertEqual(old.tobytes(), raw.tobytes())
        self.assertEqual(self.release.call_args_list, [
            call(4), call(3), call(next(iter(self.memory))), call(5), call(2), call(0x100000001)])
        for operation in (lambda: program.buffer(8), lambda: program.put(buf, raw),
                          lambda: program.get(buf, (1,), np.uint8), lambda: program.call('paint', 1)):
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                operation()

    def test_reject_unsafe_copies_and_arguments_before_encoding(self):
        program = self.program()
        buf = program.buffer(4)
        other = self.program().buffer(4)
        for size in (0, -1, 1 << 64):
            with self.assertRaises(ValueError):
                program.buffer(size)
        for operation in (lambda: program.put(buf, np.zeros(5, np.uint8)),
                          lambda: program.get(buf, (2,), np.float32),
                          lambda: program.get(other, (1,), np.int32),
                          lambda: program.call('paint', 1, other),
                          lambda: program.call('paint', -1, buf),
                          lambda: program.call('paint', 1 << 32, buf)):
            with self.assertRaises(ValueError):
                operation()
        with self.assertRaises(TypeError):
            program.get(buf, (1,), object)
        with self.assertRaises(TypeError):
            program.put(buf, np.array([None], object))
        with self.assertRaises(OverflowError):
            program.call('paint', 1, buf, 1 << 31)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            program.call('paint', 1, buf, 5, buf)
        program.call('paint', 0, buf)
        self.msg['commandBuffer'].assert_not_called()

    def test_nil_resources_are_not_submitted_or_dereferenced(self):
        self.msg['newCommandQueue'].return_value = None
        with self.assertRaisesRegex(RuntimeError, 'command queue'):
            self.program()
        self.release.assert_called_once_with(0x100000001)
        self.msg['newCommandQueue'].return_value = 2
        program = self.program()
        self.msg['newBufferWithLength:options:'].side_effect = None
        self.msg['newBufferWithLength:options:'].return_value = None
        with self.assertRaisesRegex(RuntimeError, 'allocation'):
            program.buffer(8)
        self.msg['contents'].assert_not_called()
        self.msg['computeCommandEncoder'].return_value = None
        with self.assertRaisesRegex(RuntimeError, 'encoder'):
            program.call('paint', 1)
        self.msg['commandBuffer'].return_value = None
        with self.assertRaisesRegex(RuntimeError, 'command buffer'):
            program.call('paint', 1)
        self.msg['commit'].assert_not_called()

    def test_scalar_bytes_indices_and_exact_grid(self):
        program = self.program()
        buf = program.buffer(4)
        scalars = []
        self.msg['setBytes:length:atIndex:'].side_effect = (
            lambda enc, data, size, i: scalars.append((enc, i, ct.string_at(data, size))))
        program.call('paint', 257, -3, buf, 1.25, np.int64(810), np.float32(-0.5))
        self.assertEqual(scalars, [(7, 0, struct.pack('i', -3)), (7, 2, struct.pack('f', 1.25)),
                                   (7, 3, struct.pack('i', 810)), (7, 4, struct.pack('f', -0.5))])
        self.msg['setBuffer:offset:atIndex:'].assert_called_once_with(7, next(iter(self.memory)), 0, 1)
        key = 'dispatchThreadgroups:threadsPerThreadgroup:'
        self.assertEqual(self.types[key], (None, ct.c_void_p, ct.c_void_p, metal._Size, metal._Size))
        self.assertEqual(ct.sizeof(metal._Size), 3 * ct.sizeof(ct.c_size_t))
        for n in (1, 2, 63, 64, 65, 257, 4096, 1920 * 1080):
            program.call('paint', n, buf)
            encoder, groups, threads = self.msg[key].call_args.args
            self.assertEqual((encoder, groups.height, groups.depth, threads.height, threads.depth),
                             (7, 1, 1, 1, 1))
            self.assertEqual(groups.width * threads.width, n)
            self.assertLessEqual(threads.width, 64)
        self.msg['supportsFamily:'].assert_not_called()

    def test_apple_gpu_uses_exact_threads_even_for_large_prime(self):
        self.msg['respondsToSelector:'].return_value = True
        self.msg['supportsFamily:'].return_value = True
        program = self.program()
        self.msg['supportsFamily:'].assert_called_once_with(0x100000001, 1004)
        program.call('paint', 1_000_003)
        self.msg['dispatchThreadgroups:threadsPerThreadgroup:'].assert_not_called()
        enc, grid, group = self.msg['dispatchThreads:threadsPerThreadgroup:'].call_args.args
        self.assertEqual((enc, grid.width, grid.height, grid.depth), (7, 1_000_003, 1, 1))
        self.assertEqual((group.width, group.height, group.depth), (64, 1, 1))

    def test_execution_failure_after_completion_is_reported(self):
        program = self.program()
        events = Mock()
        for name in ('endEncoding', 'commit', 'waitUntilCompleted', 'status', 'error'):
            events.attach_mock(self.msg[name], name)
        self.msg['status'].return_value = 5
        self.msg['error'].return_value = 44
        with self.assertRaisesRegex(RuntimeError, 'paint.*status 5.*test driver detail') as err:
            program.call('paint', 1)
        self.assertNotIsInstance(err.exception, Unavailable)
        self.assertEqual(events.mock_calls, [call.endEncoding(7), call.commit(6),
                                            call.waitUntilCompleted(6), call.status(6), call.error(6)])

    def test_close_waits_for_worker_and_pool_is_thread_local(self):
        program = self.program()
        entered, finish, closing = Event(), Event(), Event()

        def wait(command):
            entered.set()
            self.assertTrue(finish.wait(5))

        def close():
            closing.set()
            program.close()

        self.msg['waitUntilCompleted'].side_effect = wait
        self.release.reset_mock()
        with ThreadPoolExecutor(2) as executor:
            run = executor.submit(program.call, 'paint', 3)
            try:
                self.assertTrue(entered.wait(5))
                done = executor.submit(close)
                self.assertTrue(closing.wait(5))
                self.release.assert_not_called()
            finally:
                finish.set()
            run.result()
            done.result()
        self.assertEqual(self.msg['drain'].call_count, 3)
        self.assertEqual(len({c.args[0] for c in self.msg['drain'].call_args_list}), 3)


_SOURCE = b"""
#include <metal_stdlib>
using namespace metal;
kernel void transform_values(device const int *x [[buffer(0)]], constant int &bias [[buffer(1)]],
                             device float *out [[buffer(2)]], constant float &scale [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    out[i] = float(x[i] + bias) * scale;
}
kernel void increment_values(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] += 1.0f;
}
"""


@unittest.skipUnless(sys.platform == 'darwin' and os.getenv('TINGHUA_DEVICE') in ('gpu', 'metal'),
                     'native Metal requires macOS and TINGHUA_DEVICE=gpu')
class NativeMetalTests(unittest.TestCase):
    def test_two_pipelines_worker_dispatch_and_untouched_tail(self):
        name = metal.device_name()
        self.assertTrue(name)
        program = metal.MetalProgram(_SOURCE, ('transform_values', 'increment_values'))
        self.addCleanup(program.close)
        self.assertEqual(program.device, name)
        x = np.arange(2048, dtype=np.int32)
        expected = np.full(x.size, -99., np.float32)
        src, dst = program.buffer(x.nbytes), program.buffer(expected.nbytes)
        program.put(src, x)
        program.put(dst, expected)
        with ThreadPoolExecutor(1) as worker:
            worker.submit(program.call, 'transform_values', 257, src, -7, dst, 0.25).result()
        program.call('increment_values', 256, dst)
        expected[:257] = (x[:257] - 7) * 0.25
        expected[:256] += 1
        out = program.get(dst, x.shape, np.float32)
        program.close()
        np.testing.assert_array_equal(out, expected)

    def test_real_compiler_error_then_reopen(self):
        with self.assertRaisesRegex(RuntimeError, 'source compilation') as err:
            metal.MetalProgram(b'kernel void broken( {', ('broken',))
        self.assertNotIsInstance(err.exception, Unavailable)
        with self.assertRaisesRegex(RuntimeError, 'function lookup.*absent'):
            metal.MetalProgram(_SOURCE, ('absent',))
        program = metal.MetalProgram(_SOURCE, ('increment_values',))
        program.close()
        program.close()
