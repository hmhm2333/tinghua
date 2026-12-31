"""The OpenCL 1.2 calls needed by grain.cl.

One GPU, one in-order queue, blocking transfers.
"""
import ctypes as c
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..platform_backend import (Bits as _flags, I as _i, P as _p, U as _u, Z as _z,
                                atelier_device, bind, check as _check)


class _CLProgram:
    def _bind(self, name, result, *args):
        return bind(self._lib, name, result, *args)

    def _release(self, kind, handle):
        _check(self._bind("Release" + kind, _i, _p)(handle))

    def __init__(self, code, kernels):
        self._lib, gpu = atelier_device()
        device, self.device = gpu.handle, gpu.name
        with ExitStack() as owned:
            self._owned = owned
            self._context = self._create("Context", "Context", (_p, _u, _p, _p, _p),
                                         None, 1, c.byref(device), None, None)
            self._queue = self._create("CommandQueue", "CommandQueue", (_p, _p, _flags),
                                       self._context, device, 0)
            source = c.c_char_p(code)
            program = self._create("ProgramWithSource", "Program", (_p, _u, _p, _p),
                                   self._context, 1, c.byref(source), None)
            build = self._bind("BuildProgram", _i, _p, _u, _p, _p, _p, _p)
            error = build(program, 1, c.byref(device), None, None, None)
            if error:
                log = c.create_string_buffer(32768)
                info = self._bind("GetProgramBuildInfo", _i, _p, _p, _u, _z, _p, _p)
                _check(info(program, device, 0x1183, len(log), log, None))
                raise RuntimeError(f"OpenCL build failed ({error}): {log.value!r}")
            self._kernels = {
                name: self._create("Kernel", "Kernel", (_p, c.c_char_p), program, name.encode())
                for name in kernels
            }
            self._owned = owned.pop_all()

    def _create(self, name, kind, types, *args):
        err = _i()
        create = self._bind("Create" + name, _p, *types, _p)
        handle = _p(create(*args, c.byref(err)))
        _check(err.value)
        self._owned.callback(self._release, kind, handle)
        return handle

    def buffer(self, nbytes):
        return self._create("Buffer", "MemObject", (_p, _flags, _z, _p),
                            self._context, 1, nbytes, None)

    def put(self, buffer, data):
        a = np.ascontiguousarray(data, dtype=np.float32)
        write = self._bind("EnqueueWriteBuffer", _i, _p, _p, _u, _z, _z, _p, _u, _p, _p)
        _check(write(self._queue, buffer, 1, 0, a.nbytes, a.ctypes.data, 0, None, None))

    def get(self, buffer, shape, dtype):
        a = np.empty(shape, dtype=dtype)
        read = self._bind("EnqueueReadBuffer", _i, _p, _p, _u, _z, _z, _p, _u, _p, _p)
        _check(read(self._queue, buffer, 1, 0, a.nbytes, a.ctypes.data, 0, None, None))
        return a

    def call(self, name, n, *args):
        kernel = self._kernels[name]
        set_arg = self._bind("SetKernelArg", _i, _p, _u, _z, _p)
        for index, value in enumerate(args):
            arg = value if isinstance(value, _p) else _i(value)
            _check(set_arg(kernel, index, c.sizeof(arg), c.byref(arg)))
        enqueue = self._bind("EnqueueNDRangeKernel", _i, _p, _p, _u, _p, _p, _p, _u, _p, _p)
        _check(enqueue(self._queue, kernel, 1, None, c.byref(_z(n)), None, 0, None, None))

    def close(self):
        self._owned.close()


class Program:
    """Use the same buffer layout and kernel argument order on both APIs."""
    def __init__(self, code, kernels):
        from ..platform_backend import use_metal
        if use_metal():
            from .._metal import MetalProgram
            from .metal_kernels import compile_source
            self._program = MetalProgram(compile_source(code, kernels), kernels)
        else:
            self._program = _CLProgram(code, kernels)
        self.device = self._program.device

    def buffer(self, nbytes):
        return self._program.buffer(nbytes)

    def put(self, buffer, data):
        self._program.put(buffer, np.ascontiguousarray(data, dtype=np.float32))

    def get(self, buffer, shape, dtype):
        return self._program.get(buffer, shape, dtype)

    def call(self, name, n, *args):
        self._program.call(name, n, *args)

    def close(self):
        self._program.close()


class OpenCL(Program):
    source = Path(__file__).with_name("grain.cl")
    insert = None

    def __init__(self, width, height, lanes=32):
        self.lanes = lanes
        macros = f"#define W {width}\n#define H {height}\n#define FIBRE 1\n#define LANES {lanes}\n"
        code = self.source.read_bytes()
        if self.insert is not None:
            pos = code.index(b'if (tool==14)')
            code = code[:pos] + self.insert.read_bytes() + code[pos:]
        super().__init__(macros.encode() + code, ("stock", "empty", "deposit"))

    def call(self, name, n, *args):
        super().call(name, n*self.lanes if name == "deposit" else n, *args)
