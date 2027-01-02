"""Small OpenCL 1.2 host for the colour rasterizer. No bundled driver."""
from weakref import finalize
import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache
from importlib.resources import files
import sys
from threading import Lock

from . import platform_backend as backend
from .platform_backend import Bits, I, P, U, Z, Unavailable, bind, check

_lock = Lock()


def _select(lib):
    gpu = backend.ordinary_gpu(list(backend._devices(lib)))
    return gpu.name, gpu.handle


class _Engine:
    def __init__(self, source='color.cl', *, defines=b''):
        self.lib = backend.load_opencl()
        self.name, device = _select(self.lib)
        with ExitStack() as stack:
            self.context = self.create(stack, 'Context', (P,U,P,P,P), None, 1, ct.byref(device), None, None)
            self.queue = self.create(stack, 'CommandQueue', (P,P,Bits), self.context, device, 0)
            src = ct.c_char_p(files(__package__).joinpath(source).read_bytes())
            program = self.create(stack, 'ProgramWithSource', (P,U,P,P), self.context, 1,
                                  ct.byref(src), None, release='Program')
            build = bind(self.lib, 'BuildProgram', I, P,U,P,ct.c_char_p,P,P)
            rc = build(program, 1, ct.byref(device), b'-cl-std=CL1.2 ' + defines, None, None)
            if rc:
                log = ct.create_string_buffer(16384)
                check(bind(self.lib, 'GetProgramBuildInfo', I, P,P,U,Z,P,P)(
                    program, device, 0x1183, len(log), log, None))
                raise RuntimeError(f'OpenCL build {rc}: {log.value.decode("utf8", "replace")}')
            self.kernel = self.create(stack, 'Kernel', (P,ct.c_char_p), program, b'paint')
            self.set_arg = bind(self.lib, 'SetKernelArg', I, P,U,Z,P)
            self.enqueue = bind(self.lib, 'EnqueueNDRangeKernel', I, P,P,U,P,P,P,U,P,P)
            self.read = bind(self.lib, 'EnqueueReadBuffer', I, P,P,U,Z,Z,P,U,P,P)
            # Release callbacks retain OpenCL functions, never the owning engine.
            finalize(self, stack.pop_all().close)

    def create(self, stack, kind, types, *args, release=None):
        err = I()
        handle = bind(self.lib, 'Create'+kind, P, *types, P)(*args, ct.byref(err))
        check(err.value)
        free = bind(self.lib, 'Release'+(release or kind), I, P)
        stack.callback(free, handle)
        return P(handle)

    def run(self, paper, inputs, dims, *, local=None):
        # One kernel object owns mutable arguments. The read is a blocking fence.
        with _lock, ExitStack() as stack:
            for i, array in enumerate((paper, *inputs)):
                flags = 32 | (4 if i else 1)  # COPY_HOST_PTR, READ_ONLY or READ_WRITE
                buf = self.create(stack, 'Buffer', (P,Bits,Z,P), self.context, flags,
                                  array.nbytes, array.ctypes.data, release='MemObject')
                if i == 0:
                    result = buf
                check(self.set_arg(self.kernel, i, ct.sizeof(P), ct.byref(buf)))
            w, h, left, top = dims
            shape = (I*4)(*dims)
            check(self.set_arg(self.kernel, i+1, ct.sizeof(shape), shape))
            check(self.enqueue(self.queue, self.kernel, 2, None, (Z*2)(w,h), (Z*2)(*local) if local else None, 0, None, None))
            check(self.read(self.queue, result, 1, 0, paper.nbytes, paper.ctypes.data, 0, None, None))


@lru_cache(maxsize=2)
def _probe(explicit=False):
    # Keep a non-Windows opt-in separate from a cached auto decision.
    try:
        return _Engine(), None
    except Unavailable as exc:
        return None, str(exc)


def select_plain():
    if backend.use_metal():
        from ._metal import device_name
        from ._metal_plain import Compositor
        try:
            return Compositor(device_name()), None
        except Unavailable as exc:
            if backend.mode() != 'auto':
                raise
            return None, str(exc)
    return select()


def select():
    mode = backend.mode()
    if mode == 'cpu':
        return None, 'requested CPU'
    if backend.use_metal():
        reason = 'legacy material simulation requires FP64 OpenCL or CPU'
        if mode != 'auto':
            raise Unavailable(reason)
        return None, reason
    engine, reason = _probe(sys.platform != 'win32' and mode in ('gpu', 'opencl'))
    if engine is None and mode in ('gpu', 'opencl'):
        raise Unavailable(reason)
    return engine, reason
