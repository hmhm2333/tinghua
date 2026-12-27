"""Read the saved canvas of a local .th, without loading any renderer."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from struct import pack
import zlib


HELP = '只读查看 .th 已存版本或导出已存画面，无需驱动，不重演'


def options(parser):
    parser.add_argument('--version', type=int, help='导出的快照编号，默认是当前选定版')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--output', type=Path, help='另存为新 PNG，省略时列出版本')
    group.add_argument('--pick', type=float, nargs=2, metavar=('X','Y'), help='静画几何指点，使用作品设计坐标')


def _chunk(kind, data):
    return pack('>I', len(data)) + kind + data + pack('>I', zlib.crc32(kind + data))


def _png(rgb, size=(960, 720)):
    # Filter type 0 preserves the stored RGB bytes. The encoding can differ
    # from the original PNG, whose digest belongs to strict replay only.
    width, height = size
    stride = width * 3
    if len(rgb) != stride * height:
        raise ValueError('invalid saved canvas dimensions')
    rows = b''.join(b'\0' + rgb[i:i+stride] for i in range(0, len(rgb), stride))
    header = pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', header)
            + _chunk(b'IDAT', zlib.compress(rows, 1)) + _chunk(b'IEND', b''))


def run(args):
    from .saved import history, raster, pick
    if args.version is not None and args.output is None and args.pick is None:
        raise SystemExit('--version 需要同时指定 --output 或 --pick')
    try:
        if args.pick is not None:
            snapshot, hit = pick(args.document, *args.pick, snapshot=args.version)
            result = dict(snapshot=snapshot, geometry=asdict(hit))
        elif args.output is None:
            result = history(args.document)
        else:
            if args.output.suffix.lower() != '.png':
                raise ValueError('导出路径须以 .png 结尾')
            snapshot, canvas, rgb = raster(args.document, args.version)
            data = _png(rgb, canvas.pixels)
            with args.output.open('xb') as stream:
                stream.write(data)
            result = dict(snapshot=snapshot, rgb_sha256=sha256(rgb).hexdigest(),
                          output=str(args.output))
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise SystemExit(f'无法读取或导出已存画面：{exc}') from exc
    print(json.dumps(dict(mode='saved', readonly=True, **result)))


def main():
    parser = argparse.ArgumentParser(description=HELP)
    parser.add_argument('document', type=Path, help='本机 .th 文件')
    options(parser)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
