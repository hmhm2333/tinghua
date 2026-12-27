"""Local drawing commands. Only JSON data, never code, is read as a score."""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from . import saved, store
from .model import Canvas
from .preview import _png


class _AgentParser(ArgumentParser):
    def error(self, message):
        self.exit(2, json.dumps(dict(error='UsageError', message=message)) + '\n')


def _args(argv):
    argv = sys.argv[1:] if argv is None else list(argv)
    # Unknown options reach the root parser, missing values the subparser.
    parser_type = _AgentParser if argv and argv[0] == 'agent' else ArgumentParser
    parser = parser_type(
        prog='tinghua', description=__doc__, formatter_class=RawDescriptionHelpFormatter,
        epilog="""Draw and export from the command line (use fresh filenames):
  tinghua demo still.th
  tinghua export still.th --output still.png

Agent calls (one JSON request on stdin or in a file):
  tinghua agent --schema
  tinghua agent still.th --request request.json
  Example request.json contents: {"op":"index"}

Optional browser desk:
  tinghua desk still.th""")
    commands = parser.add_subparsers(dest='cmd', required=True)
    commands.add_parser('device', help='show the selected rendering device (TINGHUA_DEVICE=auto, gpu or cpu)')
    for cmd, help_text in (
        ('new', 'create a blank work'),
        ('demo', 'create an original still life'),
        ('history', 'list saved versions without rendering'),
        ('export', 'write the saved canvas to a new PNG'),
        ('pick', 'find nearby static stroke groups in design coordinates'),
        ('score', 'read the ordered strokes as JSON'),
        ('preview', 'try a replacement score without changing the work'),
        ('apply', 'accept the score bound to a preview token'),
        ('undo', 'move to the previous accepted version'),
        ('redo', 'move forward on the current branch'),
        ('compare', 'compare saved and locally rendered canvases'),
        ('copy', 'start a new history with the confirmed local rendering'),
    ):
        p = commands.add_parser(cmd, help=help_text)
        p.add_argument('work', type=Path)
        if cmd == 'new':
            p.add_argument('--design', type=int, nargs=2, default=(480, 360), metavar=('WIDTH','HEIGHT'))
        if cmd in ('new','demo','export','compare','copy'):
            p.add_argument('--pixels', type=int, nargs=2, metavar=('WIDTH','HEIGHT'))
        if cmd in ('pick', 'export', 'compare', 'copy'):
            p.add_argument('--version', type=int)
        if cmd == 'pick':
            p.add_argument('x', type=float)
            p.add_argument('y', type=float)
        if cmd in ('preview', 'apply'):
            p.add_argument('score', type=Path, help='complete ordered score or - for stdin')
            p.add_argument('--if-current', required=True, help='current token from score')
        if cmd in ('undo', 'redo'):
            p.add_argument('--if-current', required=True)
        if cmd in ('export', 'preview', 'compare', 'copy'):
            p.add_argument('--output', type=Path, required=True)
        if cmd in ('copy', 'apply'):
            p.add_argument('--confirm', required=True)
    p = commands.add_parser('desk', help='open the local writing and painting desk for an existing work')
    p.add_argument('work', type=Path)
    p.add_argument('--batch', type=int, default=1, help='edits per visible step (default 1)')
    p.add_argument('--painter', type=Path, help='trusted Python program receiving each prompt, image and current strokes')
    p.add_argument('--no-browser', action='store_true', help='print the loopback address only')
    p = commands.add_parser('agent', allow_abbrev=False, help='one JSON tool call using a host-selected work')
    p.add_argument('work', type=Path, nargs='?')
    p.add_argument('--request', type=Path, default=Path('-'), help='UTF-8 JSON file or - for stdin')
    p.add_argument('--output', type=Path, help='host-selected new PNG for view or preview')
    p.add_argument('--allow-accept', action='store_true', help='enable saving a confirmed proposal')
    p.add_argument('--schema', action='store_true', help='list JSON tool definitions')
    return parser.parse_args(argv)


def _json(path):
    limit = 8 * 1024 * 1024
    if str(path) == '-':
        blob = sys.stdin.buffer.read(limit + 1)
    else:
        with path.open('rb') as f:
            blob = f.read(limit + 1)
    if len(blob) > limit:
        raise ValueError('JSON exceeds 8 MiB')
    return json.loads(blob.decode('utf-8-sig'))


def _load(path, canvas):
    from .brush import Stroke
    data = _json(path)
    if not isinstance(data, list):
        raise ValueError('expected a list of strokes')
    result = []
    for pos, raw in enumerate(data):
        if not isinstance(raw, dict) or set(raw) - {'mark','rgb','opacity'}:
            raise ValueError(f'invalid stroke {pos}')
        try:
            result.append(Stroke(canvas.mark(**raw['mark']), raw['rgb'], raw.get('opacity', 1)))
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f'invalid stroke {pos}: {exc}') from exc
    return result


def _state(s):
    return dict(current=s.token, snapshot=s.snapshot, strokes=len(s.current.strokes), canvas=s.canvas.info())


def execute(a):
    if a.cmd == 'device':
        from ._opencl import select
        engine, reason = select()
        return dict(backend='opencl' if engine else 'cpu',
                    device=engine.name if engine else 'NumPy', reason=reason)
    cmd, path = a.cmd, a.work
    if cmd == 'agent':
        from .agent import handle, tools, PROTOCOL
        if a.schema:
            return dict(protocol=PROTOCOL, tools=tools(allow_accept=a.allow_accept))
        if path is None:
            raise ValueError('expected a work path')
        return handle(path, _json(a.request), output=a.output, allow_accept=a.allow_accept)
    if cmd == 'history':
        return saved.history(path)
    if cmd == 'pick':
        n, result = saved.pick(path, a.x, a.y, a.version)
        return dict(snapshot=n, geometry=asdict(result))
    if cmd == 'export':
        if a.output.suffix.lower() != '.png':
            raise ValueError('expected a .png output')
        if a.pixels is None:
            n, canvas, rgb = saved.raster(path, a.version)
        else:
            from .sheet import compare
            pair = compare(path, a.version, pixels=a.pixels)
            n, canvas, rgb = pair.snapshot, pair.local.canvas, pair.local.rgb
        data = _png(rgb, canvas.pixels)
        with a.output.open('xb') as out:
            out.write(data)
        return dict(snapshot=n, canvas=canvas.info(), output=str(a.output), rgb_sha256=sha256(rgb).hexdigest())

    from .sheet import Sheet, compare
    if cmd == 'new':
        return _state(Sheet.create(path, canvas=Canvas(*a.design, pixels=a.pixels)))
    if cmd == 'demo':
        from .demo import flower
        return _state(Sheet.create(path, flower(), canvas=Canvas(pixels=a.pixels)))
    if cmd in ('compare', 'copy'):
        pair = compare(path, a.version, pixels=a.pixels)
        if cmd == 'compare':
            a.output.mkdir()
            pair.saved.export(a.output / 'saved.png')
            pair.local.export(a.output / 'local.png')
            return dict(snapshot=pair.snapshot, identical=pair.saved == pair.local,
                        confirm=pair.token)
        if a.confirm != pair.token:
            raise ValueError('comparison changed; review again')
        return _state(Sheet.create(a.output, pair.local.strokes, canvas=pair.local.canvas))

    if cmd == 'score':
        s = Sheet._load(path)
        return dict(**_state(s), score=[asdict(b) for b in s.current.strokes])
    s = Sheet.open(path)
    if s.token != a.if_current:
        raise ValueError('work changed; read the current score again')
    if cmd in ('undo', 'redo'):
        s.undo() if cmd == 'undo' else s.redo()
        return _state(s)
    trial = s.preview(_load(a.score, s.canvas))
    key = sha256(store.encode([s.token, s.canvas.info(), [asdict(b) for b in trial.strokes]]))
    key.update(trial.rgb)
    if cmd == 'preview':
        trial.export(a.output)
        s.reject(trial)
        return dict(current=s.token, confirm=key.hexdigest(), output=str(a.output))
    if key.hexdigest() != a.confirm:
        raise ValueError('preview changed; review again')
    s.accept(trial)
    return _state(s)


def main(argv=None):
    args = _args(argv)
    try:
        if args.cmd == 'desk':
            from .desk import serve
            return serve(args.work, painter=args.painter, batch=args.batch, browser=not args.no_browser)
        print(json.dumps(execute(args), allow_nan=False))
    except (sqlite3.Error, OSError, ValueError, RuntimeError) as exc:
        if args.cmd == 'agent':
            print(json.dumps(dict(error=type(exc).__name__, message=str(exc))), file=sys.stderr)
            raise SystemExit(1) from exc
        raise SystemExit(f'tinghua: {exc}') from exc


if __name__ == '__main__':
    main()
