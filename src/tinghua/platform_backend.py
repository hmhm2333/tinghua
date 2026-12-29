"""System GPU discovery and policy. Enumeration never compiles or executes a kernel."""
import ctypes as ct
from dataclasses import dataclass
import os
import sys

P, U, I, Z, Bits = ct.c_void_p, ct.c_uint, ct.c_int, ct.c_size_t, ct.c_uint64


class Unavailable(RuntimeError):
    """Only missing capabilities permit auto mode to use the CPU."""


def mode():
    value = os.getenv('TINGHUA_DEVICE', 'auto')
    if value not in ('auto', 'gpu', 'cpu', 'metal', 'opencl'):
        raise ValueError('TINGHUA_DEVICE must be auto, gpu, cpu, metal or opencl')
    return value


def use_metal():
    choice = mode()
    return choice == 'metal' or (sys.platform == 'darwin' and choice in ('auto', 'gpu'))


def load_opencl():
    if ct.sizeof(P) != 8:
        raise Unavailable('OpenCL requires a 64-bit process')
    try:
        if sys.platform == 'win32':
            return ct.WinDLL('OpenCL.dll', winmode=0x800)  # System32 only
        if sys.platform == 'darwin':
            return ct.CDLL('/System/Library/Frameworks/OpenCL.framework/OpenCL')
        if sys.platform == 'linux':
            return ct.CDLL('libOpenCL.so.1')
    except PermissionError:
        raise
    except OSError as exc:
        if sys.platform == 'win32' and not isinstance(exc, FileNotFoundError):
            raise
        raise Unavailable(f'cannot load system OpenCL on {sys.platform}: {exc}') from exc
    raise Unavailable(f'no system OpenCL loader configured for {sys.platform}')


def check(rc):
    if rc:
        raise RuntimeError(f'OpenCL error {rc}')


def bind(lib, name, result, *args):
    fn = getattr(lib, 'cl' + name)
    fn.argtypes, fn.restype = args, result
    return fn


@dataclass(frozen=True)
class GPU:
    handle: P
    name: str
    vendor: str
    units: int
    fp64: bool


def _devices(lib):
    platforms = bind(lib, 'GetPlatformIDs', I, U, P, P)
    devices = bind(lib, 'GetDeviceIDs', I, P, Bits, U, P, P)
    info = bind(lib, 'GetDeviceInfo', I, P, U, Z, P, P)
    count = U()
    rc = platforms(0, None, ct.byref(count))
    if rc == -1001 or (not rc and not count.value):
        raise Unavailable('no OpenCL platform')
    check(rc)
    ids = (P * count.value)()
    check(platforms(count, ids, None))
    for platform in ids:
        rc = devices(platform, 4, 0, None, ct.byref(count))  # CL_DEVICE_TYPE_GPU
        if rc == -1 or (not rc and not count.value):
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
            name = get(0x102B, ct.create_string_buffer(1024)).decode('utf8', 'replace')
            vendor = get(0x102C, ct.create_string_buffer(1024)).decode('utf8', 'replace')
            extensions = get(0x1030, ct.create_string_buffer(16384)).split()
            yield GPU(P(gpu), name, vendor, get(0x1002, U()), b'cl_khr_fp64' in extensions)


def ordinary_gpu(devices):
    if not devices:
        raise Unavailable('no available OpenCL GPU with online compiler')
    options = [gpu for gpu in devices if gpu.fp64]
    if not options:
        raise Unavailable('ordinary rendering requires cl_khr_fp64, missing on available OpenCL GPUs')
    if sys.platform != 'win32' and mode() not in ('gpu', 'opencl'):
        raise Unavailable(f'unverified OpenCL on {sys.platform} requires explicit TINGHUA_DEVICE=gpu')
    return max(options, key=lambda gpu: gpu.units)


def require_atelier():
    requested = mode()
    if requested == 'cpu':
        raise ValueError('material needs Metal or OpenCL GPU, use stored image for read-only viewing')
    if use_metal():
        if sys.platform != 'darwin':
            raise Unavailable('Metal requires macOS')
        return
    if sys.platform not in ('win32', 'darwin'):
        raise Unavailable('atelier requires Windows NVIDIA OpenCL or experimental macOS Metal/OpenCL')


def atelier_gpu(devices):
    # Preserve the original first NVIDIA device and float kernels on Windows.
    require_atelier()
    for gpu in devices:
        if sys.platform == 'darwin' or 'NVIDIA' in gpu.vendor.upper():
            return gpu
    vendor = 'NVIDIA ' if sys.platform == 'win32' else ''
    raise Unavailable(f'no available {vendor}OpenCL GPU with online compiler')


def atelier_device():
    require_atelier()
    lib = load_opencl()
    return lib, atelier_gpu(list(_devices(lib)))


def capabilities():
    """Report eligible routes only. Neither kernel builds nor replay are tested here."""
    requested = mode()
    ordinary = dict(backend='unavailable', device=None, reason=None, precision='fp64')
    atelier = dict(backend='unavailable', device=None, reason=None, precision='fp32')
    result = dict(platform=sys.platform, requested=requested, ordinary=ordinary, atelier=atelier,
                  verification='device-selection-only',
                  experimental=sys.platform != 'win32')
    if requested == 'cpu':
        ordinary.update(backend='cpu', device='NumPy', reason='requested CPU')
        atelier.update(reason='material needs Metal or OpenCL GPU')
        return result
    if use_metal():
        from ._metal import device_name
        ordinary.update(precision='fp64 CPU coverage + uint32 Metal composition')
        result['experimental'] = True
        try:
            name = device_name()
        except Unavailable as exc:
            ordinary.update(reason=str(exc))
            atelier.update(reason=str(exc))
            if requested == 'auto':
                ordinary.update(backend='cpu', device='NumPy', precision='fp64')
        else:
            ordinary.update(backend='metal', device=name)
            atelier.update(backend='metal', device=name)
        return result
    try:
        devices = list(_devices(load_opencl()))
    except Unavailable as exc:
        ordinary.update(reason=str(exc))
        try:
            require_atelier()
        except Unavailable as policy:
            atelier.update(reason=str(policy))
        else:
            atelier.update(reason=str(exc))
    else:
        for route, choose in ((ordinary, ordinary_gpu), (atelier, atelier_gpu)):
            try:
                gpu = choose(devices)
            except Unavailable as exc:
                route.update(reason=str(exc))
            else:
                route.update(backend='opencl', device=gpu.name)
    if requested == 'auto' and ordinary['reason']:
        ordinary.update(backend='cpu', device='NumPy')
    return result
