"""Host-to-host FP64 thin-plate evaluation using the Windows OpenCL ICD."""

import ctypes as ct
import math
import threading
from pathlib import Path

import numpy as np

P = ct.c_void_p
I = ct.c_int32
U = ct.c_uint32
Z = ct.c_size_t
Q = ct.c_uint64
R = ct.byref


def _ok(code):
    if code:
        raise RuntimeError("OpenCL status %d" % code)


class _API:
    def __init__(self):
        dll = ct.WinDLL("OpenCL.dll", winmode=0x800)
        self.dll = dll

        def fn(name, ret, *args):
            f = getattr(dll, "cl" + name)
            f.restype = ret
            f.argtypes = args
            setattr(self, name, f)

        fn("GetPlatformIDs", I, U, P, P)
        fn("GetDeviceIDs", I, P, Q, U, P, P)
        fn("GetDeviceInfo", I, P, U, Z, P, P)
        fn("CreateContext", P, P, U, P, P, P, P)
        fn("CreateCommandQueue", P, P, P, Q, P)
        fn("CreateProgramWithSource", P, P, U, P, P, P)
        fn("BuildProgram", I, P, U, P, ct.c_char_p, P, P)
        fn("GetProgramBuildInfo", I, P, P, U, Z, P, P)
        fn("CreateKernel", P, P, ct.c_char_p, P)
        fn("CreateBuffer", P, P, Q, Z, P, P)
        fn("SetKernelArg", I, P, U, Z, P)
        fn("EnqueueWriteBuffer", I, P, P, U, Z, Z, P, U, P, P)
        fn("EnqueueReadBuffer", I, P, P, U, Z, Z, P, U, P, P)
        fn("EnqueueNDRangeKernel", I, P, P, U, P, P, P, U, P, P)
        fn("Finish", I, P)
        fn("Flush", I, P)
        fn("ReleaseEvent", I, P)
        for obj in ("MemObject", "Kernel", "Program", "CommandQueue", "Context"):
            fn("Release" + obj, I, P)

    def info(self, d, key):
        raw = ct.create_string_buffer(4096)
        _ok(self.GetDeviceInfo(d, key, len(raw), raw, None))
        return raw.value.decode("ascii")

    def select(self):
        n = U()
        _ok(self.GetPlatformIDs(0, None, R(n)))
        platforms = (P * n.value)()
        _ok(self.GetPlatformIDs(n, platforms, None))
        for platform in platforms:
            status = self.GetDeviceIDs(platform, 4, 0, None, R(n))
            if status == -1:
                continue
            _ok(status)
            devices = (P * n.value)()
            _ok(self.GetDeviceIDs(platform, 4, n, devices, None))
            for dev in devices:
                if (
                    "NVIDIA" in self.info(dev, 0x102C)
                    and "RTX" in self.info(dev, 0x102B)
                    and "cl_khr_fp64" in self.info(dev, 0x1030).split()
                ):
                    return P(dev)
        raise RuntimeError("NVIDIA RTX OpenCL GPU with cl_khr_fp64 required")


class _Engine:
    def __init__(self, bits=12, unroll=4, spans=True, local=64, streams=16):
        self.api = a = _API()
        d = self.device = a.select()
        self.name = a.info(d, 0x102B)
        self.driver = a.info(d, 0x102D)
        self.spans = spans
        self.local = Z(local)
        self.flags = ("-cl-std=CL1.2 -DBITS=%d -DUNROLL=%d -DSPANS=%d" % (bits, unroll, spans)).encode()
        err = I()
        self.ctx = a.CreateContext(None, 1, R(d), None, None, R(err))
        _ok(err.value)
        self.queues = []
        for _ in range(streams):
            self.queues.append(a.CreateCommandQueue(self.ctx, d, 0, R(err)))
            _ok(err.value)
        self.queue = self.queues[0]
        src = ct.c_char_p(Path(__file__).with_name("transport.cl").read_bytes())
        self.program = a.CreateProgramWithSource(self.ctx, 1, R(src), None, R(err))
        _ok(err.value)
        code = a.BuildProgram(self.program, 1, R(d), self.flags, None, None)
        if code:
            buf = ct.create_string_buffer(65536)
            _ok(a.GetProgramBuildInfo(self.program, d, 0x1183, len(buf), buf, None))
            raise RuntimeError(buf.value.decode("utf8", "replace"))
        self.kernel = a.CreateKernel(self.program, b"transport", R(err))
        _ok(err.value)
        self.bufs = [None] * 6
        self.cap = [0] * 6
        self.dims = None
        inv = [1.0 / (1.0 + (j + 0.5) / (1 << bits)) for j in range(1 << bits)]
        lut = np.asarray([(x, -math.log(x)) for x in inv], dtype=np.float64)
        self._reserve(5, lut.nbytes)
        _ok(
            a.EnqueueWriteBuffer(
                self.queue, self.bufs[5], 1, 0, lut.nbytes, lut.ctypes.data, 0, None, None
            )
        )
        self.frame_ids = None

    def _reserve(self, i, size):
        if size <= self.cap[i]:
            return
        code = I()
        b = self.api.CreateBuffer(self.ctx, 2 if i == 4 else 4, size, None, R(code))
        _ok(code.value)
        _ok(self.api.SetKernelArg(self.kernel, i, ct.sizeof(P), R(P(b))))
        if self.bufs[i]:
            _ok(self.api.ReleaseMemObject(self.bufs[i]))
        self.bufs[i] = b
        self.cap[i] = size

    def run(self, xy, slot, nodes, params, count):
        total = xy.shape[0]
        frames = len(params)
        out = np.empty((total, 2), np.float64)
        if not total:
            return out
        if self.spans:
            if self.frame_ids is None or len(self.frame_ids) != frames:
                self.frame_ids = np.arange(frames, dtype=np.int32)
            offsets = np.searchsorted(slot, self.frame_ids).astype(np.int32)
        else:
            offsets = slot
        data = (xy, offsets, nodes, params)
        a = self.api
        q = self.queue
        b = self.bufs
        for i, v in enumerate(data):
            self._reserve(i, v.nbytes)
        self._reserve(4, out.nbytes)
        dims = (count, total, frames)
        if self.dims != dims:
            for i, value in enumerate(dims, 6):
                _ok(a.SetKernelArg(self.kernel, i, 4, R(I(int(value)))))
            self.dims = dims
        local = self.local
        global_size = Z((total + local.value - 1) // local.value * local.value)
        # All sources, including the transient frame starts, stay alive to the
        # blocking read. The in-order queue also completes every earlier upload.
        streams = min(len(self.queues), max(2, round(math.sqrt(total * count / 200000))))
        if streams > 1 and total >= 6144:
            return self._pipe(data, out, total, streams)
        try:
            for buf, v in zip(b, data):
                _ok(a.EnqueueWriteBuffer(q, buf, 0, 0, v.nbytes, v.ctypes.data, 0, None, None))
            _ok(a.EnqueueNDRangeKernel(q, self.kernel, 1, None, R(global_size), R(local), 0, None, None))
            _ok(a.EnqueueReadBuffer(q, b[4], 1, 0, out.nbytes, out.ctypes.data, 0, None, None))
        except BaseException:
            _ok(a.Finish(q))
            raise
        return out

    def _pipe(self, data, out, n, streams):
        a = self.api
        q = self.queues[:streams]
        b = self.bufs
        local = self.local
        L = local.value
        count = len(q)
        chunk = ((n + count * L - 1) // (count * L)) * L
        gate = P()
        src = data[0].ctypes.data
        dst = out.ctypes.data
        try:
            for i in range(1, 4):
                v = data[i]
                _ok(
                    a.EnqueueWriteBuffer(
                        q[0], b[i], 0, 0, v.nbytes, v.ctypes.data, 0, None, R(gate) if i == 3 else None
                    )
                )
            for j, queue in enumerate(q):
                start = j * chunk
                size = min(chunk, n - start)
                if size <= 0:
                    break
                offset = start * 16
                amount = size * 16
                _ok(a.EnqueueWriteBuffer(queue, b[0], 0, offset, amount, src + offset, 0, None, None))
                _ok(
                    a.EnqueueNDRangeKernel(
                        queue,
                        self.kernel,
                        1,
                        R(Z(start)),
                        R(Z((size + L - 1) // L * L)),
                        R(local),
                        1,
                        R(gate),
                        None,
                    )
                )
                _ok(a.Flush(queue))
            for j, queue in enumerate(q):
                start = j * chunk
                size = min(chunk, n - start)
                if size <= 0:
                    break
                offset = start * 16
                amount = size * 16
                _ok(a.EnqueueReadBuffer(queue, b[4], 0, offset, amount, dst + offset, 0, None, None))
                _ok(a.Flush(queue))
        finally:
            for queue in q:
                _ok(a.Finish(queue))
            if gate.value:
                _ok(a.ReleaseEvent(gate))
        return out

    def close(self):
        for b in self.bufs:
            if b:
                _ok(self.api.ReleaseMemObject(b))
        _ok(self.api.ReleaseKernel(self.kernel))
        _ok(self.api.ReleaseProgram(self.program))
        for queue in self.queues:
            _ok(self.api.ReleaseCommandQueue(queue))
        _ok(self.api.ReleaseContext(self.ctx))


_engine = None
_lock = threading.Lock()


def run(xy, slot, nodes, params, count):
    global _engine
    with _lock:
        if _engine is None:
            _engine = _Engine()
        return _engine.run(xy, slot, nodes, params, count)
