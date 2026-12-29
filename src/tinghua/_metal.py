"""Synchronous macOS Metal compute host. Loading this module needs no Apple libraries."""
import ctypes as ct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache
from operator import index
import sys
from threading import Lock
from weakref import finalize

import numpy as np

from .platform_backend import Unavailable

_P, _Z, _C = ct.c_void_p, ct.c_size_t, ct.c_char_p


class _Size(ct.Structure):
    _fields_ = [('width', _Z), ('height', _Z), ('depth', _Z)]


def _required(value, operation):
    if not value:
        raise RuntimeError(f'Metal {operation} failed')
    return value


class _Runtime:
    """Fixed function prototypes, including both by-value MTLSize arguments on arm64."""

    def __init__(self):
        try:
            objc = ct.CDLL('/usr/lib/libobjc.A.dylib')
            self._foundation = ct.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
            metal = ct.CDLL('/System/Library/Frameworks/Metal.framework/Metal')
        except PermissionError:
            raise
        except OSError as exc:
            raise Unavailable(f'cannot load system Metal: {exc}') from exc

        self.create_device = ct.CFUNCTYPE(_P)(('MTLCreateSystemDefaultDevice', metal))
        get_class = ct.CFUNCTYPE(_P, _C)(('objc_getClass', objc))
        register = ct.CFUNCTYPE(_P, _C)(('sel_registerName', objc))

        def method(name, result=_P, *types):
            # Never mutate the shared objc_msgSend signature or call it as a vararg.
            selector = register(name.encode('ascii'))
            send = ct.CFUNCTYPE(result, _P, _P, *types)(('objc_msgSend', objc))
            return lambda obj, *args: send(obj, selector, *args)

        self._pool = get_class(b'NSAutoreleasePool')
        self._string = get_class(b'NSString')
        self._new = method('new')
        self._drain = method('drain', None)
        self.release = method('release', None)
        self._from_utf8 = method('stringWithUTF8String:', _P, _C)
        self._utf8 = method('UTF8String', _C)
        self.name = method('name')
        self.description = method('localizedDescription')
        self.responds = method('respondsToSelector:', ct.c_bool, _P)
        self.family_selector = register(b'supportsFamily:')
        self.supports_family = method('supportsFamily:', ct.c_bool, ct.c_ssize_t)
        self.queue = method('newCommandQueue')
        self.library = method('newLibraryWithSource:options:error:', _P, _P, _P, ct.POINTER(_P))
        self.function = method('newFunctionWithName:', _P, _P)
        self.pipeline = method('newComputePipelineStateWithFunction:error:', _P, _P, ct.POINTER(_P))
        self.max_threads = method('maxTotalThreadsPerThreadgroup', _Z)
        self.buffer = method('newBufferWithLength:options:', _P, _Z, _Z)
        self.contents = method('contents')
        self.command = method('commandBuffer')
        self.encoder = method('computeCommandEncoder')
        self.set_pipeline = method('setComputePipelineState:', None, _P)
        self.set_buffer = method('setBuffer:offset:atIndex:', None, _P, _Z, _Z)
        self.set_bytes = method('setBytes:length:atIndex:', None, _P, _Z, _Z)
        self.threads = method('dispatchThreads:threadsPerThreadgroup:', None, _Size, _Size)
        self.groups = method('dispatchThreadgroups:threadsPerThreadgroup:', None, _Size, _Size)
        self.end = method('endEncoding', None)
        self.commit = method('commit', None)
        self.wait = method('waitUntilCompleted', None)
        self.status = method('status', _Z)
        self.error = method('error')

    @contextmanager
    def pool(self):
        # A command buffer and its encoder are borrowed on the calling thread.
        pool = _required(self._new(self._pool), 'autorelease pool')
        try:
            yield
        finally:
            self._drain(pool)

    def string(self, data):
        if b'\0' in data:
            raise ValueError('embedded NUL in Metal source or function name')
        return _required(self._from_utf8(self._string, data), 'UTF-8 input')

    def text(self, obj):
        return _required(self._utf8(obj), 'UTF-8 output').decode('utf-8')

    def failure(self, stage, error):
        detail = self.text(self.description(error)) if error else 'no NSError supplied'
        return RuntimeError(f'Metal {stage} failed: {detail}')

    def own(self, stack, obj, stage, error=None):
        # Create/new return +1. A valid library can also carry compiler warnings.
        if not obj:
            raise self.failure(stage, error)
        stack.callback(self.release, obj)
        return obj

    def device(self, stack):
        device = self.create_device()
        if not device:
            raise Unavailable('no default Metal GPU')
        stack.callback(self.release, device)
        return device, self.text(self.name(device))

    def dispose(self, stack):
        with self.pool():
            stack.close()


@cache
def _runtime():
    if sys.platform != 'darwin':
        raise Unavailable('Metal requires macOS')
    return _Runtime()


def device_name() -> str:
    """Probe the default GPU without compiling or executing a kernel."""
    api = _runtime()
    with api.pool(), ExitStack() as owned:
        return api.device(owned)[1]


@dataclass(frozen=True, eq=False, slots=True)
class _Buffer:
    handle: int
    address: int
    nbytes: int


class MetalProgram:
    """One queue per program. All shared-memory access is fenced by call()."""

    def __init__(self, source: bytes, kernels: tuple[str, ...]):
        api = self._api = _runtime()
        self._lock = Lock()
        self._buffers = set()
        self._kernels = {}
        with api.pool(), ExitStack() as owned, ExitStack() as temporary:
            device, self.device = api.device(owned)
            self._device = device
            # supportsFamily: arrived in macOS 10.15. Apple4+ can run a partial last group.
            self._nonuniform = (api.responds(device, api.family_selector)
                                and api.supports_family(device, 1004))  # MTLGPUFamilyApple4
            self._queue = api.own(owned, api.queue(device), 'command queue')
            error = _P()
            lib = api.library(device, api.string(source), None, ct.byref(error))
            api.own(temporary, lib, 'source compilation', error.value)
            for name in kernels:
                fn = api.function(lib, api.string(name.encode('utf-8')))
                api.own(temporary, fn, f'function lookup {name!r}')
                error = _P()
                state = api.pipeline(device, fn, ct.byref(error))
                api.own(owned, state, f'pipeline {name!r}', error.value)
                limit = _required(api.max_threads(state), 'threadgroup limit')
                self._kernels[name] = state, limit
            self._owned = owned.pop_all()
            self._dispose = finalize(self, api.dispose, self._owned)

    def _check_open(self):
        if not self._dispose.alive:
            raise RuntimeError('Metal program is closed')

    def buffer(self, nbytes):
        api = self._api
        with self._lock, api.pool():
            self._check_open()
            nbytes = index(nbytes)
            if not 0 < nbytes <= sys.maxsize:
                raise ValueError('invalid Metal buffer byte count')
            handle = api.buffer(self._device, nbytes, 0)  # MTLResourceStorageModeShared
            api.own(self._owned, handle, f'buffer allocation ({nbytes} bytes)')
            buf = _Buffer(handle, _required(api.contents(handle), 'buffer contents'), nbytes)
            self._buffers.add(buf)
            return buf

    def _check_buffer(self, buf):
        if not isinstance(buf, _Buffer) or buf not in self._buffers:
            raise ValueError('expected a buffer owned by this Metal program')

    @staticmethod
    def _check_copy(buf, array):
        if array.dtype.hasobject:
            raise TypeError('Metal buffers cannot contain Python objects')
        if array.nbytes > buf.nbytes:
            raise ValueError('transfer exceeds Metal buffer length')

    def put(self, buf, data: np.ndarray):
        with self._lock:
            self._check_open()
            self._check_buffer(buf)
            # Preserve the byte layout of contiguous inputs, including Fortran order.
            array = data if data.flags.forc else np.ascontiguousarray(data)
            self._check_copy(buf, array)
            ct.memmove(buf.address, array.ctypes.data, array.nbytes)

    def get(self, buf, shape, dtype):
        with self._lock:
            self._check_open()
            self._check_buffer(buf)
            array = np.empty(shape, dtype=dtype)
            self._check_copy(buf, array)
            ct.memmove(array.ctypes.data, buf.address, array.nbytes)
            return array

    def _argument(self, value):
        if isinstance(value, _Buffer):
            self._check_buffer(value)
            return value
        if isinstance(value, (float, np.floating)):
            return ct.c_float(value)
        integer = index(value)  # Includes NumPy integer slice bounds.
        if not -(1 << 31) <= integer < (1 << 31):
            raise OverflowError('Metal scalar does not fit int32')
        return ct.c_int32(integer)

    def call(self, name, n, *args):
        api = self._api
        with self._lock, api.pool():
            self._check_open()
            state, limit = self._kernels[name]
            n = index(n)
            if not 0 <= n < (1 << 32):
                raise ValueError('Metal grid length must fit uint32')
            values = [self._argument(arg) for arg in args]
            if not n:
                return
            # MSL 5.2 forbids overlapping device arguments to one kernel.
            buffers = [v for v in values if isinstance(v, _Buffer)]
            if len(set(buffers)) != len(buffers):
                raise ValueError(f'Metal kernel {name!r} has overlapping device buffers')
            command = _required(api.command(self._queue), f'command buffer for {name!r}')
            encoder = _required(api.encoder(command), f'compute encoder for {name!r}')
            try:
                api.set_pipeline(encoder, state)
                for i, value in enumerate(values):
                    if isinstance(value, _Buffer):
                        api.set_buffer(encoder, value.handle, 0, i)
                    else:
                        api.set_bytes(encoder, ct.byref(value), ct.sizeof(value), i)
                width = min(n, limit, 256)
                if self._nonuniform:
                    api.threads(encoder, _Size(n, 1, 1), _Size(width, 1, 1))
                else:
                    # Uniform dispatch needs an exact divisor. Kernels have no tail guard.
                    while n % width:
                        width -= 1
                    api.groups(encoder, _Size(n // width, 1, 1), _Size(width, 1, 1))
            finally:
                api.end(encoder)
            api.commit(command)
            api.wait(command)
            status = api.status(command)
            if status != 4:  # MTLCommandBufferStatusCompleted
                raise api.failure(f'execution of {name!r} (status {status})', api.error(command))

    def close(self):
        with self._lock:
            self._dispose()
            self._buffers.clear()
