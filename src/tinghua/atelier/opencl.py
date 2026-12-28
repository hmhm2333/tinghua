"""The OpenCL 1.2 calls needed by grain.cl.

One NVIDIA GPU, one in-order queue, blocking transfers.
"""
import ctypes as c
from contextlib import ExitStack
from pathlib import Path

import numpy as np

_p, _i, _u, _z = c.c_void_p, c.c_int, c.c_uint, c.c_size_t
_flags = c.c_ulonglong
_lib = c.WinDLL("OpenCL.dll")


def _bind(name, result, *args):
    fn = getattr(_lib, "cl" + name)
    fn.argtypes = args
    fn.restype = result
    return fn


def _check(code):
    if code:
        raise RuntimeError(f"OpenCL returned {code}")


def _gpu():
    count = _u()
    platforms = _bind("GetPlatformIDs", _i, _u, _p, _p)
    _check(platforms(0, None, c.byref(count)))
    ids = (_p * count.value)()
    _check(platforms(count, ids, None))
    info = _bind("GetPlatformInfo", _i, _p, _u, _z, _p, _p)
    name = c.create_string_buffer(512)
    for platform in ids:
        _check(info(platform, 0x902, len(name), name, None))  # CL_PLATFORM_NAME
        if b"NVIDIA" in name.value:
            device = _p()
            devices = _bind("GetDeviceIDs", _i, _p, _flags, _u, _p, _p)
            _check(devices(platform, 4, 1, c.byref(device), None))  # CL_DEVICE_TYPE_GPU
            info = _bind("GetDeviceInfo", _i, _p, _u, _z, _p, _p)
            _check(info(device, 0x102B, len(name), name, None))  # CL_DEVICE_NAME
            return device, name.value.decode()
    raise RuntimeError("NVIDIA OpenCL GPU unavailable")


def _release(kind, handle):
    _check(_bind("Release" + kind, _i, _p)(handle))


class Program:
    def __init__(self, code, kernels):
        device, self.device = _gpu()
        with ExitStack() as owned:
            self._owned = owned
            self._context = self._create("Context", "Context", (_p, _u, _p, _p, _p),
                                         None, 1, c.byref(device), None, None)
            self._queue = self._create("CommandQueue", "CommandQueue", (_p, _p, _flags),
                                       self._context, device, 0)
            source = c.c_char_p(code)
            program = self._create("ProgramWithSource", "Program", (_p, _u, _p, _p),
                                   self._context, 1, c.byref(source), None)
            build = _bind("BuildProgram", _i, _p, _u, _p, _p, _p, _p)
            error = build(program, 1, c.byref(device), None, None, None)
            if error:
                log = c.create_string_buffer(32768)
                info = _bind("GetProgramBuildInfo", _i, _p, _p, _u, _z, _p, _p)
                _check(info(program, device, 0x1183, len(log), log, None))
                raise RuntimeError(f"OpenCL build failed ({error}): {log.value!r}")
            self._kernels = {
                name: self._create("Kernel", "Kernel", (_p, c.c_char_p), program, name.encode())
                for name in kernels
            }
            self._owned = owned.pop_all()

    def _create(self, name, kind, types, *args):
        err = _i()
        create = _bind("Create" + name, _p, *types, _p)
        handle = _p(create(*args, c.byref(err)))
        _check(err.value)
        self._owned.callback(_release, kind, handle)
        return handle

    def buffer(self, nbytes):
        return self._create("Buffer", "MemObject", (_p, _flags, _z, _p),
                            self._context, 1, nbytes, None)

    def put(self, buffer, data):
        a = np.ascontiguousarray(data, dtype=np.float32)
        write = _bind("EnqueueWriteBuffer", _i, _p, _p, _u, _z, _z, _p, _u, _p, _p)
        _check(write(self._queue, buffer, 1, 0, a.nbytes, a.ctypes.data, 0, None, None))

    def get(self, buffer, shape, dtype):
        a = np.empty(shape, dtype=dtype)
        read = _bind("EnqueueReadBuffer", _i, _p, _p, _u, _z, _z, _p, _u, _p, _p)
        _check(read(self._queue, buffer, 1, 0, a.nbytes, a.ctypes.data, 0, None, None))
        return a

    def call(self, name, n, *args):
        kernel = self._kernels[name]
        set_arg = _bind("SetKernelArg", _i, _p, _u, _z, _p)
        for index, value in enumerate(args):
            arg = value if isinstance(value, _p) else _i(value)
            _check(set_arg(kernel, index, c.sizeof(arg), c.byref(arg)))
        enqueue = _bind("EnqueueNDRangeKernel", _i, _p, _p, _u, _p, _p, _p, _u, _p, _p)
        _check(enqueue(self._queue, kernel, 1, None, c.byref(_z(n)), None, 0, None, None))

    def close(self):
        self._owned.close()


class OpenCL(Program):
    def __init__(self, width, height, lanes=32):
        self.lanes = lanes
        macros = f"#define W {width}\n#define H {height}\n#define FIBRE 1\n#define LANES {lanes}\n"
        super().__init__(macros.encode() + Path(__file__).with_name("grain.cl").read_bytes(),
                         ("stock", "empty", "deposit"))

    def call(self, name, n, *args):
        super().call(name, n*self.lanes if name == "deposit" else n, *args)
