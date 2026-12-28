"""Small Windows OpenCL 1.2 host for the colour rasterizer. No bundled driver."""
import atexit
import ctypes as ct
from contextlib import ExitStack
from functools import lru_cache
from importlib.resources import files
import os
import sys
from threading import Lock

P, U, I, Z, Bits = ct.c_void_p, ct.c_uint, ct.c_int, ct.c_size_t, ct.c_uint64
_lock = Lock()


class Unavailable(RuntimeError):
    """Only missing capabilities permit auto mode to use the CPU."""


def check(rc):
    if rc:
        raise RuntimeError(f'OpenCL error {rc}')


def bind(lib, name, result, *args):
    fn = getattr(lib, 'cl' + name)
    fn.argtypes, fn.restype = args, result
    return fn


def _select(lib):
    platforms = bind(lib, 'GetPlatformIDs', I, U, P, P)
    devices = bind(lib, 'GetDeviceIDs', I, P, Bits, U, P, P)
    info = bind(lib, 'GetDeviceInfo', I, P, U, Z, P, P)
    count = U()
    rc = platforms(0, None, ct.byref(count))
    if rc == -1001:
        raise Unavailable('no OpenCL platform')
    check(rc)
    ids = (P * count.value)()
    check(platforms(count, ids, None))
    options = []
    for platform in ids:
        rc = devices(platform, 4, 0, None, ct.byref(count))  # GPU only
        if rc == -1:
            continue
        check(rc)
        gpus = (P * count.value)()
        check(devices(platform, 4, count, gpus, None))
        for gpu in gpus:
            def get(key, value):
                check(info(gpu, key, ct.sizeof(value), ct.byref(value), None))
                return value.value
            if not get(0x1027, U()) or not get(0x1028, U()):  # available, compiler
                continue
            extensions = get(0x1030, ct.create_string_buffer(16384)).split()
            if b'cl_khr_fp64' not in extensions:
                continue
            name = get(0x102B, ct.create_string_buffer(1024)).decode('utf8', 'replace')
            options.append((get(0x1002, U()), name, P(gpu)))
    if not options:
        raise Unavailable('no available OpenCL GPU with cl_khr_fp64')
    _, name, device = max(options, key=lambda x: x[0])
    return name, device


class _Engine:
    def __init__(self, source='color.cl'):
        if sys.platform != 'win32' or ct.sizeof(P) != 8:
            raise Unavailable('GPU backend requires 64-bit Windows')
        try:
            self.lib = ct.WinDLL('OpenCL.dll', winmode=0x800)  # system32
        except FileNotFoundError as exc:
            raise Unavailable('OpenCL runtime not installed') from exc
        self.name, device = _select(self.lib)
        with ExitStack() as stack:
            self.context = self.create(stack, 'Context', (P,U,P,P,P), None, 1, ct.byref(device), None, None)
            self.queue = self.create(stack, 'CommandQueue', (P,P,Bits), self.context, device, 0)
            src = ct.c_char_p(files(__package__).joinpath(source).read_bytes())
            program = self.create(stack, 'ProgramWithSource', (P,U,P,P), self.context, 1,
                                  ct.byref(src), None, release='Program')
            build = bind(self.lib, 'BuildProgram', I, P,U,P,ct.c_char_p,P,P)
            rc = build(program, 1, ct.byref(device), b'-cl-std=CL1.2', None, None)
            if rc:
                log = ct.create_string_buffer(16384)
                check(bind(self.lib, 'GetProgramBuildInfo', I, P,P,U,Z,P,P)(
                    program, device, 0x1183, len(log), log, None))
                raise RuntimeError(f'OpenCL build {rc}: {log.value.decode("utf8", "replace")}')
            self.kernel = self.create(stack, 'Kernel', (P,ct.c_char_p), program, b'paint')
            self.set_arg = bind(self.lib, 'SetKernelArg', I, P,U,Z,P)
            self.enqueue = bind(self.lib, 'EnqueueNDRangeKernel', I, P,P,U,P,P,P,U,P,P)
            self.read = bind(self.lib, 'EnqueueReadBuffer', I, P,P,U,Z,Z,P,U,P,P)
            atexit.register(stack.pop_all().close)

    def create(self, stack, kind, types, *args, release=None):
        err = I()
        handle = bind(self.lib, 'Create'+kind, P, *types, P)(*args, ct.byref(err))
        check(err.value)
        free = bind(self.lib, 'Release'+(release or kind), I, P)
        stack.callback(free, handle)
        return P(handle)

    def run(self, paper, inputs, dims):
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
            check(self.enqueue(self.queue, self.kernel, 2, None, (Z*2)(w,h), None, 0, None, None))
            check(self.read(self.queue, result, 1, 0, paper.nbytes, paper.ctypes.data, 0, None, None))


@lru_cache(maxsize=1)
def _probe():
    try:
        return _Engine(), None
    except Unavailable as exc:
        return None, str(exc)


def select():
    mode = os.environ.get('TINGHUA_DEVICE', 'auto')
    if mode == 'cpu':
        return None, 'requested CPU'
    if mode not in ('auto', 'gpu'):
        raise ValueError('TINGHUA_DEVICE must be auto, gpu or cpu')
    engine, reason = _probe()
    if engine is None and mode == 'gpu':
        raise Unavailable(reason)
    return engine, reason
