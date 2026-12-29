"""Host-neutral tools. The host supplies work paths, image destinations and write authority."""
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
from hashlib import sha256
from math import ceil, floor
from os.path import samestat
from pathlib import Path

import numpy as np

from . import store
from .brush import Stroke, _validate_paint
from .model import Conflict, name, PAPERS
from .preview import _png
from .sheet import Sheet, _connect, _verify

# Reuse one successful replay in a long-lived host. The key is the complete
# immutable drawing (including RGB), never a file name or revision number.
_verify_current = lru_cache(maxsize=1)(_verify)

PROTOCOL = 'tinghua/1'
_FIELDS = {'owner','xy','w','p','pen','rgb','opacity','charge','angle','until'}


def _object(props, required=()):
    return dict(type='object', properties=props, required=list(required), additionalProperties=False)


def _array(items, **limits):
    return dict(type='array', items=items, **limits)


def tools(*, allow_accept=False):
    """JSON tool definitions. Dispatch a call as {op: tool.name, ...arguments}."""
    string = dict(type='string')
    number = dict(type='number')
    widths = _array(dict(type='number', minimum=.1, maximum=144, description="Maximum 14 on plain paper, 144 on material paper."), minItems=1, maxItems=32)
    pressures = _array(dict(type='number', minimum=.015, maximum=1), minItems=1, maxItems=32)
    edit = _object(dict(id=string, op=dict(type='string', enum=['edit','add','delete']),
                        owner=string, xy=_array(number, minItems=4, maxItems=64), w=widths, p=pressures,
                        rgb=_array(dict(type='integer', minimum=0, maximum=255), minItems=3, maxItems=3),
                        opacity=dict(type='number', minimum=0, maximum=1), pen=dict(type='string', enum=sorted(frozenset.union(*PAPERS.values())),
                                 description='Use canvas.pens from index, or ink/side/dry/lift on plain paper.'),
                        charge=dict(type=['number','null'], minimum=0, maximum=1,
                                    description='Initial load on xuan or oil. Null continues xuan reserves or uses the oil brush default.'),
                        angle=_array(dict(type='number', minimum=-1000, maximum=1000), maxItems=32,
                                     description='Nib angles in radians on material paper.'),
                        until=dict(type=['number','null'], exclusiveMinimum=0, maximum=1,
                                   description='Stop at this path fraction on plain paper. Null restores the full stroke.'),
                        before=string, after=string, top=dict(type='boolean')), ['id'])
    patch = dict(current=string, edits=_array(edit, minItems=1))
    view = dict(box=_array(number, minItems=4, maxItems=4), text=dict(type='boolean'))
    rows = [
        ('index', 'Read revision, canvas and group centerline bounds in design units.', {}, []),
        ('strokes', 'Read selected groups in paint order with zero-based positions.',
         dict(groups=_array(string, minItems=1)), ['groups']),
        ('view', 'View current work. Optional design box [left,top,right,bottom]. Without a PNG destination, returns sampled RGB cells by default.',
         view, []),
        ('preview', 'Try edits without saving. Default edit preserves the original slot. Add needs new id, '
         'owner, xy, rgb and one of before ID, after ID or top=true. Delete takes id only. '
         'Use design coordinates x right, y down. xy is a flat list of point pairs, w half-width, p pressure. '
         'Each preview starts from current. Returns pixel changes and a confirmation.',
         {**patch, **view}, ['current','edits'])]
    if allow_accept:
        rows.append(('accept', 'Commit exactly the reviewed edits using the original revision and confirmation.',
                     dict(**patch, confirm=string), ['current','edits','confirm']))
    return [dict(name=k, description=d, parameters=_object(fields, required))
            for k,d,fields,required in rows]


def _apply(drawing, edits):
    if not isinstance(edits, list) or not edits:
        raise ValueError('expected a nonempty list of edits')
    rows = {s.mark.id: s for s in drawing.strokes}
    order = list(rows)
    seen = set()
    for i, raw in enumerate(edits):
        if not isinstance(raw, dict):
            raise ValueError(f'edits[{i}] must be an object')
        fields = dict(raw)
        key = fields.pop('id', None)
        op = fields.pop('op', 'edit')
        try:
            name(key)
            if key in seen:
                raise ValueError('use one change per id')
            seen.add(key)
            if op == 'add':
                if key in rows:
                    raise ValueError('id exists, use edit to repaint in place')
                missing = {'owner','xy','rgb'} - fields.keys()
                if missing:
                    raise ValueError('missing ' + ', '.join(sorted(missing)))
                slots = fields.keys() & {'before','after','top'}
                if len(slots) != 1:
                    raise ValueError('specify before, after or top=true for the new stroke')
                slot = slots.pop()
                anchor = fields.pop(slot)
                if slot == 'top':
                    if anchor is not True:
                        raise ValueError('expected top=true')
                    order.append(key)
                else:
                    name(anchor)
                    if anchor not in rows:
                        raise ValueError(f'unknown anchor {anchor}')
                    order.insert(order.index(anchor) + (slot == 'after'), key)
                data = dict(id=key)
            elif op in ('edit','delete'):
                if key not in rows:
                    raise ValueError('unknown stroke')
                if op == 'delete':
                    if fields:
                        raise ValueError('delete takes id only')
                    del rows[key]
                    order.remove(key)
                    continue
                src = rows[key]
                data = dict(**src.mark.data(), **src.load())
            else:
                raise ValueError('unknown operation')
            if not fields or fields.keys() - _FIELDS:
                raise ValueError('empty edit or unsupported field')
            data.update(fields)
            rgb, opacity = data.pop('rgb'), data.pop('opacity', 1)
            charge, angle = data.pop('charge', None), data.pop('angle', ())
            until = data.pop('until', None)
            rows[key] = Stroke(drawing.canvas.mark(**data), rgb, opacity, charge, angle, until)
            _validate_paint(rows[key], drawing.canvas)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'edits[{i}] ({key}): {exc}') from exc
    return [rows[k] for k in order]


def _image(d):
    width, height = d.canvas.pixels
    return np.frombuffer(d.rgb, np.uint8).reshape(height, width, 3)


def _changes(old, new):
    left = {s.mark.id:s for s in old.strokes}
    right = {s.mark.id:s for s in new.strokes}
    mask = np.any(_image(old) != _image(new), axis=2)
    xs, ys = np.flatnonzero(mask.any(0)), np.flatnonzero(mask.any(1))
    bounds = [int(xs[0]), int(ys[0]), int(xs[-1])+1, int(ys[-1])+1] if xs.size else None
    return dict(added=sorted(right.keys()-left.keys()), deleted=sorted(left.keys()-right.keys()),
                edited=sorted(k for k in left.keys() & right.keys() if left[k] != right[k]),
                pixels=int(mask.sum()), pixel_box=bounds)


def _view(drawing, box, text, output):
    canvas = drawing.canvas
    width, height = canvas.pixels
    l, t, r, b = 0, 0, width, height
    if box is not None:
        if (not isinstance(box, list) or len(box) != 4 or any(type(n) not in (int,float) for n in box)
                or not 0 <= box[0] < box[2] <= canvas.width or not 0 <= box[1] < box[3] <= canvas.height):
            raise ValueError('invalid design box')
        ox, oy, scale = canvas.transform
        l, t = floor(ox+box[0]*scale), floor(oy+box[1]*scale)
        r, b = min(width, ceil(ox+box[2]*scale)), min(height, ceil(oy+box[3]*scale))
        if r <= l or b <= t:
            raise ValueError('view has no pixels')
    pixels = _image(drawing)[t:b,l:r]
    result = dict(pixel_box=[l,t,r,b], rgb_sha256=sha256(pixels.tobytes()).hexdigest())
    if text:
        # Choose colors by frequency on a small grid, with no object labels.
        nx, ny = min(88,r-l), min(50,b-t)
        xs = np.linspace(0,r-l-1,nx,dtype=int)
        ys = np.linspace(0,b-t-1,ny,dtype=int)
        sample = pixels[ys[:,None],xs].reshape(-1,3).astype(np.int32)
        colors, counts = np.unique(sample, axis=0, return_counts=True)
        palette = colors[np.argsort(-counts, kind='stable')[:24]]
        indices = ((sample[:,None]-palette)**2).sum(2).argmin(1).reshape(ny,nx)
        keys = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        result['palette'] = {keys[i]:color.tolist() for i,color in enumerate(palette)}
        result['rows'] = [''.join(keys[c] for c in row) for row in indices]
    if output is not None:
        dest = Path(output)
        if dest.suffix.lower() != '.png':
            raise ValueError('host output must end in .png')
        png = _png(pixels.tobytes(), (r-l, b-t))
        with dest.open('xb') as f:
            f.write(png)
    return result


def _state(s):
    return dict(protocol=PROTOCOL, current=s.token, snapshot=s.snapshot,
                canvas=s.canvas.info(), count=len(s.current.strokes))


def handle(path, request, *, output=None, allow_accept=False):
    """One JSON request. No implicit external I/O, no paths in guest arguments."""
    return _dispatch(lambda: Sheet._load(path), request, output, allow_accept)


@contextmanager
def session(path):
    """Bind a serial host to one open work. No transaction spans two calls."""
    path = Path(path).resolve(strict=True)
    original = path.stat()
    with _connect(path) as db:
        version = cached = None

        def load():
            nonlocal version, cached
            if not samestat(path.stat(), original):
                raise Conflict('work replaced; reopen the session')
            # Compare only on this connection. Read the counter *before*
            # loading so a concurrent commit can only cause an extra reload.
            now = db.execute('PRAGMA data_version').fetchone()[0]
            if now != version:
                cached = Sheet._load(path)
                version = now
            return copy(cached)  # share immutable drawing, never a pending trial

        def call(request, *, output=None, allow_accept=False):
            return _dispatch(load, request, output, allow_accept)

        yield call


def _dispatch(load, request, output, allow_accept):
    if not isinstance(request, dict):
        raise ValueError('expected a request object')
    op = request.get('op')
    if op == 'accept' and allow_accept is not True:
        raise PermissionError('accept requires explicit host permission')
    schema = next((t['parameters'] for t in tools(allow_accept=allow_accept) if op==t['name']), None)
    if schema is None:
        raise ValueError('unknown operation')
    if set(request)-{'op'}-schema['properties'].keys() or set(schema['required'])-request.keys():
        raise ValueError(f"expected {op} fields {list(schema['properties'])}, required {schema['required']}")
    if output is not None and op not in ('view','preview'):
        raise ValueError('only view and preview take an output path')
    text = request.get('text', output is None)
    if type(text) is not bool:
        raise ValueError('text must be a boolean')
    s = load()
    result = _state(s)
    if op == 'index':
        groups = {}
        for stroke in s.current.strokes:
            m = stroke.mark
            xs, ys = m.xy[::2], m.xy[1::2]
            g = groups.setdefault(m.owner, dict(count=0, box=[min(xs),min(ys),max(xs),max(ys)]))
            g['count'] += 1
            l,t,r,b = g['box']
            g['box'] = [min(l,*xs), min(t,*ys), max(r,*xs), max(b,*ys)]
        return dict(**result, groups=groups)
    if op == 'strokes':
        groups = request['groups']
        if not isinstance(groups, list) or not groups:
            raise ValueError('expected group names')
        selected = {name(k) for k in groups}
        if selected - {v.mark.owner for v in s.current.strokes}:
            raise ValueError('unknown group')
        return dict(**result, strokes=[dict(position=i, **v.mark.data(), **v.load())
                    for i,v in enumerate(s.current.strokes) if v.mark.owner in selected])
    if op == 'view':
        return dict(**result, view=_view(s.current, request.get('box'), text, output))
    if request['current'] != s.token:
        raise Conflict('stale proposal, read the current work again')
    items = _apply(s.current, request['edits'])
    _verify_current(s.current)
    trial = s.preview(items)
    proof = sha256(store.encode([PROTOCOL, s.token, s.canvas.info(), request['edits'],
                                 [v.score() for v in trial.strokes]]))
    proof.update(s.current.rgb)
    proof.update(trial.rgb)
    if op == 'accept':
        if request['confirm'] != proof.hexdigest():
            raise Conflict('proposal differs from preview')
        s.accept(trial)
        return _state(s)
    return dict(**result, confirm=proof.hexdigest(), changes=_changes(s.current,trial),
                view=_view(trial,request.get('box'),text,output))
