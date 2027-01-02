"""Local drawing commands. Only JSON data, never code, is read as a score."""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from . import saved, store
from .lesson import TECHNIQUES
from .model import Canvas, PAPERS, Conflict
from .preview import _png
from .atelier import works as atelier


_PALETTES = {
    'graphite': ('graphite', 'graphite-study'),
    'vuillard': ('plane', 'vuillard'),
    'lingnan': ('fine-silk', 'lingnan'),
    'ink': ('ink', 'ink-study'),
    'xieyi': ('ink', 'xieyi'),
    'silk': ('silk', 'silk-study'),
    'vangogh': ('wet-oil', 'vangogh'),
    'monet': ('wet-oil', 'monet'),
}
_TOPICS = {*TECHNIQUES, 'start', 'practice', 'samples', 'studio', 'figure', 'observation', 'motion', *(topic for _, topic in _PALETTES.values())}


def _guidance():
    """Host-readable discovery without changing tool permissions or requests."""
    return dict(
        guide='tinghua guide observation',
        motion='tinghua guide motion',
        revision='For revisions read tinghua skill and the work notes. Recover approved effects '
                 'and source strokes by scope. State what to keep and change. Compare each affected '
                 'effect to its own reference at the same scale and event. Restore losses, keep '
                 'trials separate and update only choices the user confirms.',
        uncertain='For stills and motion inspect supplied evidence first. If unsure, proactively '
                  'search and view real references when allowed. For motion watch before and '
                  'after the event. Respect privacy and offline limits. Mark unresolved details. '
                  'Do not invent a rig or script a pose trajectory to cover missing evidence.',
        keys='Artist: observe the reference and last drawing. Compose each key around who '
             'initiates the action, its target if any and the response. Roles can change.',
        construction='Draw enough to read the action and its effect. Reconsider both sides where '
                     'the meaning changes. Preserve hidden connections as needed. No anatomical '
                     'checklist. Compute settled transitions for either side. Contact labels do '
                     'not enforce contact between keys.',
        between='Engine: propose geometry between known keys. Artist: compare neighboring '
                'drawings, choose a candidate, hold if readable, or draw a new key and recompute.',
        sparse='Python tinghua.motion: assess_sparse checks matched points and supplied event '
               'windows. Read feedback by group and interval. Astra revisits references, regroups '
               'or redraws affected forms and rechecks both sides. Check intent even without alerts. '
               'Use reduce_keys only on existing drawings.',
        routing='CLI between checks face candidates on CPU. It does not run sparse, material or '
                'multiview checks. Read tinghua guide motion for Python calls. GPU motion kernels '
                'require fp64 OpenCL. Device discovery does not verify execution.',
        dependencies='NumPy for basic motion and confirmed junctions. The atelier extra adds SciPy '
                     'for junction suggestions and default partial guides, plus OpenCV for --match. '
                     'The contact extra provides IPC Toolkit.',
        redraw='Engine: render every exposure from blank paper with complete source strokes, '
               'including holds. No image warps or copied frames. No model call per tick required.',
        preview='Review full and detail views in motion. Consider path, timing and what actually '
                'becomes visible. Overlap alone cannot establish contact.'
    )


class _AgentParser(ArgumentParser):
    def error(self, message):
        self.exit(2, json.dumps(dict(error='UsageError', message=message)) + '\n')


def _args(argv):
    argv = sys.argv[1:] if argv is None else list(argv)
    # Unknown options reach the root parser, missing values the subparser.
    parser_type = _AgentParser if argv and argv[0] in ('agent','work','between') else ArgumentParser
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
    device = commands.add_parser('device', help='show the selected rendering device (TINGHUA_DEVICE=auto, gpu, cpu, metal or opencl)')
    device.add_argument('--capabilities', action='store_true', help='inspect platform and material support')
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
            p.add_argument('--paper', choices=sorted(PAPERS), default='plain')
            p.add_argument('--ground', type=int, nargs=3, metavar=('R','G','B'), help='oil ground RGB')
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
    p.add_argument('--whole-strokes', action='store_true', help='skip intermediate contact previews')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--painter', type=Path, help='trusted Python program receiving each prompt, image and current strokes')
    mode.add_argument('--stream-painter', type=Path, help='trusted Python painter receiving a fresh observation after each batch')
    p.add_argument('--no-browser', action='store_true', help='print the loopback address only')
    p = commands.add_parser('agent', allow_abbrev=False, help='one JSON tool call using a host-selected work')
    p.add_argument('work', type=Path, nargs='?')
    p.add_argument('--request', type=Path, default=Path('-'), help='UTF-8 JSON file or - for stdin')
    p.add_argument('--output', type=Path, help='host-selected new PNG for view or preview')
    p.add_argument('--allow-accept', action='store_true', help='enable saving a confirmed proposal')
    p.add_argument('--schema', action='store_true', help='list JSON tool definitions')
    p = commands.add_parser('work', allow_abbrev=False, help='action work (tinghua/2)')
    p.add_argument('work', type=Path, nargs='?')
    p.add_argument('--schema',action='store_true')
    p.add_argument('--request',type=Path,default=Path('-'))
    p.add_argument('--only', action='append', help='restrict proposals to this source id')
    p.add_argument('--output',type=Path)
    p.add_argument('--controls',action='store_true')
    p.add_argument('--allow-accept',action='store_true')
    p = commands.add_parser('between', allow_abbrev=False,
                            help='inspect short face transitions on CPU (guide observation)',
                            description='Inspect 2D face candidates on CPU. For sparse keys, materials '
                                        'or multiple views use the Python API in tinghua guide motion.')
    p.add_argument('source', type=Path, help='JSON count, keys and optional hold list')
    p.add_argument('--match', action='store_true', help='use optional dense contour correspondence')
    p.add_argument('--output', type=Path, help='new JSON file for solved pages before painting')
    p = commands.add_parser('skill', allow_abbrev=False, help='read or export the portable Tinghua agent skill')
    p.add_argument('--export', type=Path, help='create a new skill directory, e.g. ./skills/tinghua')
    p = commands.add_parser('guide', help='offline help: start (English), practice (中文), passes, pace, continuity, observation, motion')
    p.add_argument('material', nargs='?', choices=sorted(_TOPICS.union(atelier.STUDIOS)))
    p.add_argument('--export', type=Path, help='new folder for one painting lesson (see guide practice)')
    p.add_argument('--references', type=Path, help='optional local originals pack root, requires --export')
    p.add_argument('--code', action='store_true', help='include readable local brush code with --export')
    commands.add_parser('studies', help='list brushes, materials and optional palettes')
    p = commands.add_parser('swatch', help='paint a palette sample on new paper (atelier)')
    p.add_argument('palette', choices=sorted(_PALETTES))
    p.add_argument('output', type=Path)
    p = commands.add_parser('sample', help='try one material on new paper (atelier)')
    p.add_argument('material', choices=sorted(atelier.STUDIOS))
    p.add_argument('output', type=Path)
    p = commands.add_parser('review', help='inspect saved pixels without replay or changes')
    p.add_argument('work', type=Path)
    p.add_argument('output', type=Path)
    for flag, text in (('--box', 'crop'), ('--mask', 'cover in grey before cropping')):
        p.add_argument(flag, type=float, nargs=4, metavar=('X', 'Y', 'X2', 'Y2'),
                       help=text + ' (absolute design coordinates)')
    p.add_argument('--mirror', action='store_true', help='flip each view horizontally')
    p.add_argument('--compare', type=Path, help='show a second saved work on the right')
    p = commands.add_parser('new-work',help='create an action work (format 10)')
    p.add_argument('work',type=Path)
    p.add_argument('--atelier', choices=sorted(atelier.STUDIOS),
                   help='material for a new painting, at twice the design resolution')
    p.add_argument('--from-sheet',type=Path)
    p.add_argument('--recipe',type=int,choices=(1,2,3,4,5))
    p.add_argument('--paper',choices=sorted(PAPERS))
    p.add_argument('--design',type=int,nargs=2)
    p.add_argument('--pixels',type=int,nargs=2)
    p.add_argument('--score', type=Path,help='ordered JSON action list')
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
        if not isinstance(raw, dict) or set(raw) - {'mark','rgb','opacity','charge','angle','until'}:
            raise ValueError(f'invalid stroke {pos}')
        try:
            result.append(Stroke(canvas.mark(**raw['mark']), raw['rgb'], raw.get('opacity', 1),
                                 raw.get('charge'), raw.get('angle', ()), raw.get('until')))
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f'invalid stroke {pos}: {exc}') from exc
    return result


def _state(s):
    return dict(current=s.token, snapshot=s.snapshot, strokes=len(s.current.strokes), canvas=s.canvas.info())


def execute(a):
    if a.cmd == 'between':
        from .inbetween import inspect_take
        return dict(guidance=_guidance(), **inspect_take(_json(a.source), a.output, match=a.match))
    if a.cmd=='studies':
        from .studies import brush_catalog
        return dict(studies=[], brushes=brush_catalog(), materials=sorted(atelier.STUDIOS),
                    palettes=[dict(name=k, material=m, guide=t)
                              for k, (m, t) in _PALETTES.items()])
    if a.cmd in ('sample', 'swatch'):
        if a.output.suffix.lower() != '.png':
            raise ValueError('expected a .png output')
        if a.cmd == 'sample':
            from .studies.samples import sample
            painting = sample(a.material)
            result = {}
        else:
            from importlib import import_module
            painting = import_module('.studies.palettes.' + a.palette, __package__).swatch()
            result = dict(palette=a.palette)
        return dict(**result, material=painting.material, count=len(painting.actions),
                    output=str(a.output), info=painting.preview(a.output))
    if a.cmd == 'review':
        from .review import review
        return review(a.work, a.output, box=a.box, mirror=a.mirror,
                      mask=a.mask, compare=a.compare)
    if a.cmd=='new-work':
        from .work import Work
        if a.atelier:
            if a.from_sheet or a.paper or a.recipe or a.pixels:
                raise ValueError('atelier selects paper and sampling, use --design for size')
            canvas = atelier.canvas_for(a.atelier, *(a.design or ()))
            records = _json(a.score) if a.score else []
            if type(records) is not list:
                raise ValueError('expected an ordered action array')
            w = Work.create(a.work, canvas=canvas, actions=records,
                            recipe=atelier.STUDIOS[a.atelier][0])
        elif a.from_sheet:
            if a.paper or a.design or a.pixels or a.score or a.recipe:
                raise ValueError('copy preserves original canvas and actions')
            w=Work.copy_sheet(a.from_sheet,a.work)
        else:
            c=Canvas(*(a.design or (480,360)),pixels=a.pixels,paper=a.paper or 'plain')
            actions=_json(a.score) if a.score else []
            if type(actions) is not list:
                raise ValueError('expected an action array')
            w=Work.create(a.work,canvas=c,actions=actions,recipe=a.recipe or 2)
        return dict(current=w.current,snapshot=w.snapshot,canvas=w.canvas_info(),info=w.info)
    if a.cmd=='work':
        from .work_api import call, schema
        if a.schema:
            return dict(schema(), guidance=_guidance())
        if not a.work:
            raise ValueError('expected a work path')
        return call(a.work,_json(a.request),only=a.only,controls=a.controls,
                    allow_accept=a.allow_accept,output=a.output)
    if a.cmd == 'device':
        if a.capabilities:
            from .platform_backend import capabilities
            return capabilities()
        from ._opencl import select_plain
        engine, reason = select_plain()
        return dict(backend=getattr(engine, 'backend', 'opencl') if engine else 'cpu',
                    device=engine.name if engine else 'NumPy', reason=reason)
    cmd, path = a.cmd, a.work
    if cmd in ('undo','redo') and saved.is_work(path):
        from .work import Work
        w=Work.open(path)
        if w.current != a.if_current:
            raise Conflict('work changed; read the current version again')
        return dict(snapshot=getattr(w,cmd)(),current=w.current)
    if cmd == 'agent':
        from .agent import handle, tools, PROTOCOL
        if a.schema:
            return dict(protocol=PROTOCOL, guidance=_guidance(), tools=tools(allow_accept=a.allow_accept))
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
        return _state(Sheet.create(path, canvas=Canvas(*a.design, pixels=a.pixels, paper=a.paper, ground=a.ground)))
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
        return dict(**_state(s), score=[b.score() for b in s.current.strokes])
    s = Sheet.open(path)
    if s.token != a.if_current:
        raise ValueError('work changed; read the current score again')
    if cmd in ('undo', 'redo'):
        s.undo() if cmd == 'undo' else s.redo()
        return _state(s)
    trial = s.preview(_load(a.score, s.canvas))
    key = sha256(store.encode([s.token, s.canvas.info(), [b.score() for b in trial.strokes]]))
    key.update(trial.rgb)
    if cmd == 'preview':
        trial.export(a.output)
        s.reject(trial)
        return dict(current=s.token, confirm=key.hexdigest(), output=str(a.output))
    if key.hexdigest() != a.confirm:
        raise ValueError('preview changed; review again')
    s.accept(trial)
    return _state(s)


def _write_guide(data):
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout.buffer.write(data)
    else:
        sys.stdout.write(data.decode('utf8'))


def main(argv=None):
    args = _args(argv)
    try:
        if args.cmd == 'skill':
            from importlib.resources import files
            data = files('tinghua').joinpath('SKILL.md').read_bytes()
            if args.export is None:
                _write_guide(data)
            else:
                args.export.mkdir(parents=True, exist_ok=False)
                with (args.export / 'SKILL.md').open('xb') as output:
                    output.write(data)
                print(json.dumps(dict(output=str(args.export), files=['SKILL.md'])))
            return
        if args.cmd == 'guide':
            from importlib.resources import files
            material = args.material
            if args.export is not None:
                from .lesson import export
                topic = next((k for k, (_, t) in _PALETTES.items() if material == t), material)
                print(json.dumps(export(topic, args.export, args.references, args.code)))
                return
            if args.code or args.references is not None:
                raise ValueError('--code and --references require --export')
            if material in _TOPICS:
                page = material.upper().replace('-', '_')
            elif material in (None, 'graphite', 'transfer'):
                page = 'ATELIER'
            elif material in ('ink', 'wash-ink'):
                page = 'INK'
            elif atelier.STUDIOS[material][-1] in ('oil', 'silk'):
                page = 'SILK_OIL'
            else:
                page = 'DRY'
            _write_guide(files('tinghua').joinpath('guides', page + '.md').read_bytes())
            return
        if args.cmd == 'desk':
            from .desk import serve
            return serve(args.work, painter=args.painter, stream_painter=args.stream_painter,
                         batch=args.batch, continuous=not args.whole_strokes, browser=not args.no_browser)
        print(json.dumps(execute(args), allow_nan=False))
    except (sqlite3.Error, OSError, ValueError, RuntimeError) as exc:
        if args.cmd in ('agent','work','between'):
            print(json.dumps(dict(error=type(exc).__name__, message=str(exc))), file=sys.stderr)
            raise SystemExit(1) from exc
        raise SystemExit(f'tinghua: {exc}') from exc


if __name__ == '__main__':
    main()
