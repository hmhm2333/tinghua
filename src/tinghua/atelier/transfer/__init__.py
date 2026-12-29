"""Two registered fronts. One press shares integer contacts before either film is drawn."""
from __future__ import annotations


import numpy as np

from ...model import Mark, name
from ..pigment import Pigment, apply, decode_rgb, encode_rgb, mix


def _fraction(ratio):
    if type(ratio) is not float or not 0 < ratio < 1:
        raise ValueError("choose a transfer fraction strictly between zero and one")


def split_contact(q, ratio):
    """Split P6 Q16 samples with binary64 ties-to-even. Receiver x is local."""
    _fraction(ratio)
    if (not isinstance(q, np.ndarray) or q.dtype != np.int32 or q.ndim != 2
            or not q.size or q.min() < 0):
        raise ValueError("expected a nonnegative int32 contact plane")
    sent = np.rint(q.astype(np.float64) * ratio).astype(np.int32)
    return q - sent, sent[:, ::-1]


_FACES = ('left', 'right')
WIDTH, HEIGHT = 480, 360  # Units per front, both use local coordinates.


def _pigment(raw):
    if (not isinstance(raw, dict) or raw.keys() != {'k', 's'} or
            any(type(v) not in (list, tuple) or any(type(x) not in (int, float) for x in v)
                for v in raw.values())):
        raise ValueError("expected numeric k and s channels")
    return Pigment(**raw)


def _load(raw):
    from ..base import Load
    if not isinstance(raw, dict):
        raise ValueError("expected paint")
    data = raw.copy()
    if 'pigments' in data:
        colors = [_pigment(p) for p in data.pop('pigments')]
        weights = data.pop('weights')
        if type(weights) not in (tuple, list) or any(type(x) not in (float, int) for x in weights):
            raise ValueError("expected relative volumes")
        color = mix(colors, weights)
    else:
        color = _pigment(data.pop('pigment'))
    return Load(color, **data)


def _plan(rows):
    from ..base import Touch, _TOOLS, cutoff
    seen = set()
    actions = []
    event = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a stroke or press")
        key = name(row.get('id'))
        name(row.get('owner'))
        if key in seen:
            raise ValueError("duplicate action id")
        seen.add(key)
        if row.get('op') == 'press':
            if event or row.keys() != {'op', 'id', 'owner', 'donor', 'target', 'strokes', 'ratio'}:
                raise ValueError("expected one press with both faces, strokes and ratio")
            _fraction(row['ratio'])
            donor, target = row['donor'], row['target']
            if donor not in _FACES or target not in _FACES or donor == target:
                raise ValueError("choose different donor and receiving fronts")
            wet = row['strokes']
            if (type(wet) not in (tuple, list) or not wet or
                    [(f, m.id) for f, m, _ in actions[-len(wet):]] != [(donor, name(i)) for i in wet]):
                raise ValueError("press the immediately preceding continuous run on the donor")
            event = row
            continue
        data = row.copy()
        try:
            face = data.pop('face')
            params = data.pop('params', {})
            if type(params) is not dict or params.keys() - {'until'}:
                raise ValueError('invalid transfer parameters')
            until = cutoff(params.copy())
            seed = name(data.pop('seed', key))
            load = _load(data.pop('load'))
            mark = Mark(**data)
        except (TypeError, KeyError) as exc:
            raise ValueError("invalid transfer stroke or paint") from exc
        if face not in _FACES or mark.pen == 'lift' or mark.pen not in _TOOLS:
            raise ValueError("expected a supported colour stroke on left or right")
        touch = Touch(mark.id, mark.owner, mark.xy, mark.w, mark.p, mark.pen, seed, mark.pen, {}, until)
        actions.append((face, touch, load))
    return actions, event


def _sheet():
    from ...platform_backend import require_atelier
    require_atelier()
    from ..base import _paper
    sheet, _ = _paper(WIDTH, HEIGHT)
    return sheet.Graphite()


def _stock(sheet):
    # P6 V2 Paper.tint. Apply offsets to the original grey stock before sRGB decode.
    level = np.arange(256, dtype=np.float64)[:, None]
    tint = np.clip((level - 18) / 215, 0., 1.) * (14, -1, -25)
    palette = np.clip(np.floor(level + tint + .5), 0, 255).astype(np.uint8)
    return decode_rgb(palette[sheet.photo(sheet.blank())]).astype(np.float32)


def _paint(image, q, load, *, commit=True):
    y = np.flatnonzero(q.any(axis=1))
    if not y.size:
        return np.s_[0:1, 0:1], image[:1, :1]
    x = np.flatnonzero(q.any(axis=0))
    box = np.s_[y[0]:y[-1]+1, x[0]:x[-1]+1]
    amount = q[box].astype(np.float64) * (load.depth / 65536.)
    if load.mode != 'glaze':
        amount = -np.expm1(-amount)
    patch = apply(image[box], load.pigment, amount, load.mode)
    if commit:
        image[box] = patch
    return box, patch


def _sample(sheet, mark, ratio):
    q = sheet.blank()
    sheet.apply(q, mark)
    if ratio is None:
        return q, q, None
    retained, received = split_contact(q, ratio)
    return q, retained, received


def contacts(rows):
    """Yield (stroke_id, raw, retained, received) for each printed stroke, in order.

    Each array is a fresh 720 x 960 int32 plane in the named face's own space.
    """
    actions, event = _plan(rows)
    if not event:
        return
    wet = set(event['strokes'])
    sheet = _sheet()
    try:
        for _, mark, _ in actions:
            if mark.id in wet:
                yield (mark.id, *_sample(sheet, mark, event['ratio']))
    finally:
        sheet.close()


def _images(sheet):
    stock = _stock(sheet)
    return {'left': stock, 'right': stock.copy()}


def _imprint(sheet, actions, event):
    images = _images(sheet)
    wet = set(event['strokes']) if event else set()
    total = kept = sent = 0
    for face, mark, load in actions:
        ratio = event['ratio'] if mark.id in wet else None
        raw, local, received = _sample(sheet, mark, ratio)
        _paint(images[face], local, load)
        if received is not None:
            _paint(images[event['target']], received, load)
            total += int(raw.sum(dtype=np.int64))
            kept += int(local.sum(dtype=np.int64))
            sent += int(received.sum(dtype=np.int64))
    info = dict(backend='mixed', contact='gpu', device=sheet.device,
                pixels=[4*WIDTH, 2*HEIGHT], faces=list(_FACES), wet=len(wet),
                original=total, kept=kept, transferred=sent)
    if event:
        info.update(donor=event['donor'], target=event['target'], ratio=event['ratio'])
    return images, info


def render(rows):
    """Replay complete history. Return RGB8 left | right and serializable allocation totals."""
    actions, event = _plan(rows)
    sheet = _sheet()
    try:
        images, info = _imprint(sheet, actions, event)
        rgb = np.concatenate([encode_rgb(images[f]) for f in _FACES], axis=1)
        return rgb.tobytes(), info
    finally:
        sheet.close()
