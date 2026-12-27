"""Local host example. Share only the brief's 'share' value, never authority to apply."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def engine(*args, data=None):
    flags = ['-S'] if sys.flags.no_site else []
    cmd = [sys.executable, '-B', '-P', *flags, '-X', 'utf8', '-m', 'tinghua.draw_cli', *args]
    proc = subprocess.run(cmd, input=data, capture_output=True, encoding='utf-8')
    if proc.returncode:
        raise SystemExit(proc.stderr.strip() or f'engine exited {proc.returncode}')
    return json.loads(proc.stdout)


def merge(score, owner, edits):
    """Validate the entire color proposal before constructing a replacement score."""
    allowed = {s['mark']['id'] for s in score if s['mark']['owner'] == owner}
    if not isinstance(edits, list) or not 0 < len(edits) <= len(allowed):
        raise ValueError('expected one or more edits within the selected group')
    colors = {}
    for row in edits:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError('expected [id, red, green, blue]')
        key, *rgb = row
        if not isinstance(key, str) or key not in allowed or key in colors:
            raise ValueError('unknown, out-of-scope or duplicate stroke')
        if any(type(c) is not int or not 0 <= c <= 255 for c in rgb):
            raise ValueError('expected integer channels in 0..255')
        colors[key] = rgb
    return [dict(s, rgb=colors.get(s['mark']['id'], s['rgb'])) for s in score]


def run(a):
    doc = engine('score', a.work)
    if a.action == 'brief':
        rows = [[s['mark']['id'], s['mark']['pen'], *s['rgb'], *s['mark']['xy']]
                for s in doc['score'] if s['mark']['owner'] == a.owner]
        if not rows:
            raise ValueError('no strokes for this group')
        return dict(current=doc['current'], share=rows)
    if doc['current'] != a.if_current:
        raise ValueError('stale proposal; request a new brief')
    with a.reply.open('rb') as f:
        raw = f.read(256 * 1024 + 1)
    if len(raw) > 256 * 1024:
        raise ValueError('proposal exceeds 256 KiB')
    score = merge(doc['score'], a.owner, json.loads(raw.decode('utf-8-sig')))
    extra = ['--output', a.output] if a.action == 'preview' else ['--confirm', a.confirm]
    return engine(a.action, a.work, '-', '--if-current', a.if_current, *extra,
                  data=json.dumps(score, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('brief', 'preview', 'apply'):
        p = sub.add_parser(action)
        p.add_argument('work', type=Path)
        p.add_argument('owner')
        if action != 'brief':
            p.add_argument('reply', type=Path)
            p.add_argument('--if-current', required=True)
            p.add_argument('--output' if action == 'preview' else '--confirm', required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args)))
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(1, f'handoff: {exc}\n')


if __name__ == '__main__':
    main()
