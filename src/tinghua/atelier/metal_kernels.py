"""Lower the atelier's assembled OpenCL subset to Metal, keeping one set of brush formulas."""
from pathlib import Path
import re


_ENTRY = re.compile(r'\bkernel\s+void\s+(\w+)\s*\(([^()]*)\)\s*\{')
_POINTER = re.compile(r'global\s+((?:const\s+)?(?:float4|float|int|uint|uchar))\s*\*\s*(\w+)')
_SCALAR = re.compile(r'(int|float)\s+(\w+)')
_NAMES = {
    'stock', 'empty', 'deposit', 'wick',
    'fibres', 'blank', 'prep', 'clearall', 'spread', 'applyink', 'view',
    'begin_sheet', 'carry', 'raking', 'save_region', 'read_region',
}
_WORDS = {
    'global': 'device',  # pointers in the non-kernel helper functions
    'address': 'th_address',  # avoid the metal::address sampler enum
    'as_uint': 'as_type<uint>',
    'convert_float': 'float',
    'convert_float3': 'float3',
    'native_exp': 'exp',
    'native_powr': 'powr',
    'native_sin': 'sin',
    'convert_uint_rte': 'th_uint_rte',
    'convert_int_rtp': 'th_int_rtp',
    'convert_uchar3_sat_rte': 'th_rgb8',
    'atomic_add': 'th_add',
    'hypot': 'th_hypot',
    'pown': 'th_pown',
    'vload3': 'th_load3',
    'vstore3': 'th_store3',
}
_WORD = re.compile(r'\b(?:' + '|'.join(_WORDS) + r')\b')


def _entry(match):
    name, params = match.groups()
    args = []
    for i, arg in enumerate(params.split(',')):
        arg = arg.strip()
        if pointer := _POINTER.fullmatch(arg):
            dtype, var = pointer.groups()
            # Only deposit has competing writers. empty and prep use plain uint
            # in separate dispatches, one thread per pixel.
            if name == 'deposit' and i == 0:
                dtype = 'atomic_uint'
            decl = f'device {dtype} *{var}'
        elif scalar := _SCALAR.fullmatch(arg):
            dtype, var = scalar.groups()
            decl = f'constant {dtype}& {var}'
        else:
            raise ValueError(f'unsupported atelier Metal argument {name}[{i}]: {arg}')
        args.append(f'{decl} [[buffer({i})]]')
    args.append('uint th_gid [[thread_position_in_grid]]')
    return f'kernel void {name}(\n    ' + ',\n    '.join(args) + ') {'


def compile_source(code: bytes, kernels: tuple[str, ...]) -> bytes:
    """Translate a complete atelier Program after its defines and brush inserts."""
    source = re.sub(r'//[^\n]*|/\*.*?\*/', ' ', code.decode('utf-8'), flags=re.S)
    names = [m[1] for m in _ENTRY.finditer(source)]
    # Wash registers its entries in a different order from the source.
    if (not names or len(set(names)) != len(names) or not set(names) <= _NAMES
            or sorted(names) != sorted(kernels)):
        raise ValueError(f'unexpected atelier Metal kernels: {names} for {kernels}')
    source = _ENTRY.sub(_entry, source)
    source = re.sub(r'\bget_global_id\s*\(\s*0\s*\)', 'th_gid', source)
    # OpenCL vector literals would otherwise parse as comma expressions in C++.
    source = re.sub(r'\((float[234]|int[34]|uchar3)\)\s*(?=\()', r'\1', source)
    source = _WORD.sub(lambda m: _WORDS[m[0]], source)
    bad = re.search(r'\b(?:__\w+|get_\w+|native_\w+|convert_\w+|atomic_(?!uint\b)\w+|v(?:load|store)\d+)\b',
                    source)
    if bad:
        raise ValueError(f'unsupported OpenCL operation in atelier Metal source: {bad[0]}')
    return Path(__file__).with_name('atelier.metal').read_bytes() + b'\n' + source.encode('utf-8')
