"""Author-directed observation and short takes, independent of subject and renderer.

A take stores JSON instructions, never executable code. The caller supplies a
single-page painter. Each take is a new directory; there is no mutable head.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import atan2, degrees, dist, isfinite
from pathlib import Path

import numpy as np

from .frames import _frame
from .preview import _png


def _pair(point):
    x, y = point
    if not (isfinite(x) and isfinite(y)):
        raise ValueError("expected a finite point")
    return float(x), float(y)


@dataclass(frozen=True)
class Ruler:
    """Directed segment. Coordinates in its frame are fractions of the span."""
    start: tuple
    end: tuple

    def __post_init__(self):
        object.__setattr__(self, 'start', _pair(self.start))
        object.__setattr__(self, 'end', _pair(self.end))
        if self.start == self.end:
            raise ValueError("coincident ruler ends")

    def local(self, point):
        a, b = self.start
        u, v = self.end[0]-a, self.end[1]-b
        x, y = _pair(point)
        d = u*u + v*v
        return ((x-a)*u + (y-b)*v)/d, ((y-b)*u - (x-a)*v)/d

    def paper(self, point):
        a, b = self.start
        u, v = self.end[0]-a, self.end[1]-b
        x, y = _pair(point)
        return a+x*u-y*v, b+x*v+y*u


def track(times, points, *, rulers=None):
    """Timed 2D readings. None breaks the track. Positive turns on paper are clockwise.

    An optional ruler sequence removes that frame's translation, angle and
    scale. Do not swap landmark identities. No association is inferred.
    """
    times = list(times)
    refs = [None]*len(times) if rulers is None else rulers
    result = []
    for t, p, r in zip(times, points, refs, strict=True):
        if not isfinite(t) or (result and t <= result[-1]['time']):
            raise ValueError("times must be finite and strictly increasing")
        xy = None if p is None else _pair(p)
        if rulers is not None:
            xy = None if xy is None or r is None else r.local(xy)
        velocity = speed = turn = error = None
        if xy is not None and result and result[-1]['xy'] is not None:
            last = result[-1]
            dt = t-last['time']
            x, y = velocity = tuple((b-a)/dt for a,b in zip(last['xy'], xy))
            speed = dist(velocity, (0, 0))
            if last['velocity'] is not None:
                u, v = last['velocity']
                error = dist(velocity, (u, v))*dt
                if last['speed'] and speed:
                    turn = degrees(atan2(u*y-v*x, u*x+v*y))
        result.append(dict(time=t, xy=xy, velocity=velocity, speed=speed,
                           turn_deg=turn, prediction_error=error))
    return result


def _bytes(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False,
                      sort_keys=True, separators=(',', ':')).encode()


def _digest(data):
    return sha256(data).hexdigest()


def _write(path, data):
    with path.open('xb') as stream:
        stream.write(data)


def _strip(pages, step):
    # Area averaging is for the inspection strip only. Never feeds draw().
    tiles = []
    for a in pages:
        h, w = (n//step for n in a.shape[:2])
        if min(h, w) < 1:
            raise ValueError("reduction too large")
        if step > 1:
            a = a[:h*step, :w*step].reshape(h,step,w,step,3).mean((1,3)).astype('uint8')
        if tiles:
            tiles.append(np.full((h,2,3), 80, dtype='uint8'))
        tiles.append(a)
    img = np.concatenate(tiles, axis=1)
    return _png(img.tobytes(), (img.shape[1], img.shape[0]))


def _crop(rgb, canvas, box):
    """Fixed size even at the page edge; missing margins shown in grey."""
    x, y, w, h = box
    dx, dy, k = canvas.transform
    left, top = round(dx+k*x), round(dy+k*y)
    width, height = round(k*w), round(k*h)
    l, t = max(0, left), max(0, top)
    r, b = min(rgb.shape[1], left+width), min(rgb.shape[0], top+height)
    if l >= r or t >= b:
        raise ValueError("empty detail")
    out = np.full((height,width,3), 80, dtype='uint8')
    out[t-top:b-top, l-left:r-left] = rgb[t:b, l:r]
    return out


def _accepted(folder):
    folder = Path(folder)
    raw = (folder/'take.json').read_bytes()
    receipt = json.loads((folder/'accepted.json').read_bytes())
    if _digest(raw) != receipt['take']:
        raise ValueError("accepted take changed")
    return json.loads(raw)


def read(folder):
    """Reopen the accepted JSON recipes. Retain the matching painter separately."""
    return _accepted(folder)['pages']


def _check(folder, raw):
    data = json.loads(raw)
    info = {k: data[k] for k in ('start', 'stop', 'note', 'parent_pages', 'pages')}
    if (folder/'proposal.json').read_bytes() != _bytes(info):
        raise ValueError("original proposal changed")
    for name, digest in data['outputs'].items():
        if _digest((folder/name).read_bytes()) != digest:
            raise ValueError(f"changed inspection output: {name}")
    return data


def accept(folder, token, note):
    """Sign off one previously inspected candidate, leaving its parent untouched."""
    folder = Path(folder)
    raw = (folder/'take.json').read_bytes()
    if _digest(raw) != token:
        raise ValueError("different candidate")
    _check(folder, raw)
    _write(folder/'accepted.json', _bytes(dict(take=token, note=note)))


def propose(folder, draw, pages, *, parent=None, start=None, note='',
            context=1, focus=None, reduce=1):
    """Append or replace consecutive recipes. Render both joins and a moving detail.

    Indices are zero-based in this take. draw(recipe) returns a complete scene.
    focus(recipe) returns x, y, width, height in design units. Read the resulting
    full.png and optional detail.png before accepting. Never writes the parent.
    """
    if type(context) is not int or context < 0 or type(reduce) is not int or reduce < 1:
        raise ValueError("invalid context or reduction")
    folder = Path(folder)
    prior = []
    seen = {}
    if parent is not None:
        previous = _accepted(parent)
        prior = previous['pages']
        seen = {row['index']: row for row in previous['observations']}
    if start is None:
        start = len(prior)
    pages = list(pages)
    if not pages or type(start) is not int or not 0 <= start <= len(prior):
        raise ValueError("empty take or invalid start")
    end = start+len(pages)
    if start < len(prior) < end:
        raise ValueError("replace and append separately")
    plan = prior[:start]+pages+prior[end:]
    # Require a stable data representation across review and cold replay.
    encoded = _bytes(plan)
    plan = json.loads(encoded)
    if _bytes(plan) != encoded:
        raise ValueError("unstable JSON keys")
    parent_id = _digest(_bytes(prior)) if prior else None
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(parent_pages=parent_id, start=start, stop=end, note=note, pages=plan)
    _write(folder/'proposal.json', _bytes(info))
    whole, details, records, outputs = [], [], [], {}
    first = None

    def save(name, data):
        _write(folder/name, data)
        outputs[name] = _digest(data)

    for i in range(max(0,start-context), min(len(plan),end+context)):
        recipe = _bytes(plan[i])
        scene = draw(json.loads(recipe))
        size, count, source, rgb = _frame(scene)
        canvas = scene[0] if isinstance(scene, tuple) else scene.canvas
        if first is None:
            first = canvas
        elif canvas != first:
            raise ValueError("different canvases in inspection range")
        image = np.frombuffer(rgb, np.uint8).reshape(size[1],size[0],3)
        whole.append(image)
        record = dict(index=i, source=source, rgb=_digest(rgb), actions=count)
        if focus is not None:
            box = tuple(float(v) for v in focus(json.loads(recipe)))
            patch = _crop(image, canvas, box)
            if details and patch.shape != details[0].shape:
                raise ValueError("different detail sizes")
            details.append(patch)
            record['box'] = box
        records.append(record)
        save(f'{i:06}.png', _png(rgb, size))
        if i in seen and not start <= i < end:
            if any(seen[i][key] != record[key] for key in ('source', 'rgb')):
                raise ValueError(f"repainted context changed at {i} in {folder}")
    save('full.png', _strip(whole, reduce))
    if details:
        save('detail.png', _strip(details, 1))
    raw = _bytes(dict(info, observations=records, outputs=outputs))
    _write(folder/'take.json', raw)
    return _digest(raw)


def verify_history(folders, log):
    """Compare reviewed joins and selected source/pixel digests with a redraw log.

    Supply the chosen chain in order. Also use frames.redraw(..., verify=True)
    for an independent replay of the actual frame files.
    """
    previous, records = [], []
    for folder in map(Path, folders):
        pages = read(folder)
        data = _check(folder, (folder/'take.json').read_bytes())
        key = _digest(_bytes(previous)) if previous else None
        a, b = data['start'], data['stop']
        if (key != data['parent_pages'] or previous[:a] != pages[:a]
                or previous[b:] != pages[b:]):
            raise ValueError(f"wrong history at {folder}")
        changed = []
        for row in data['observations']:
            i = row['index']
            entry = f"{i}\t{row['actions']}\t{row['source']}\t{row['rgb']}"
            if a <= i < b:
                changed.append(entry)
            elif entry != records[i]:
                raise ValueError(f"repainted context changed at {i} in {folder}")
        if len(changed) != b-a:
            raise ValueError(f"incomplete review at {folder}")
        records[a:b] = changed
        previous = pages
    if not records or Path(log).read_text('utf8').splitlines()[1:] != records:
        raise ValueError("render log differs from reviewed frames")
    return len(records)
