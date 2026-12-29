"""Per-work helpers for trusted Python authors. Only ordinary actions reach replay."""
from copy import deepcopy
from hashlib import sha256
import json
from random import Random

from .model import Conflict, name
from .painting import Painting
from .store import encode


def _data(value):
    return json.loads(encode(value))


def _prefix(key):
    return 'm.' + sha256(key.encode()).hexdigest()[:16]


def _ids(rows):
    ids = []
    for row in rows:
        if type(row) is not dict or type(row.get('kind')) is not str:
            raise ValueError('expected action objects')
        ids.append(name(row.get('id')))
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate action id')
    return ids


def _start(ids, group):
    keys = group['ids']
    if not keys or keys[0] not in ids:
        raise Conflict('missing motif group')
    i = ids.index(keys[0])
    if ids[i:i+len(keys)] != keys:
        raise Conflict('motif group was split, reordered or shortened')
    return i


class _Call:
    """Local output buffer. Nested helpers share the named call's random stream."""
    def __init__(self, book, key, group):
        self._book, self._group = book, group
        self._prefix = _prefix(key)
        self._seed = sha256(encode([book._seed, key])).hexdigest()
        self.rng = Random(self._seed)
        self._page = Painting(*book._studio) if book._studio else None
        self.rows = []
        self._helper = None

    def palette(self, key):
        return deepcopy(self._book._colors[key][self._group['palettes'][key]-1])

    def use(self, helper, /, **params):
        version = self._group['versions'][helper]
        fn = self._book._functions.get((helper, version))
        if fn is None:
            raise ValueError(f'register {helper} version {version} before regenerating')
        previous, self._helper = self._helper, helper
        try:
            return fn(self, **params)
        finally:
            self._helper = previous

    def emit(self, action):
        """Copy an action, assigning identity by group and one-based output slot."""
        row = _data(action)
        slot = len(self.rows) + 1
        row['id'] = name(f'{self._prefix}.{slot}')
        if row['kind'] == 'contact':
            row['seed'] = f'{self._seed[:32]}.{slot}'
        self.rows.append(row)
        self._group['makers'].append(self._helper)
        return row['id']

    def stroke(self, *args, **kwargs):
        """Use Painting.stroke or an existing preset that calls it."""
        if self._page is None:
            raise TypeError('stroke requires a Painting target, use emit for actions')
        self._page.stroke(*args, **kwargs)
        return self.emit(self._page.actions.pop())


class Change:
    """A staged replacement. Review actions with Work.preview or submit edits once."""
    def __init__(self, book, key, group, start, rows):
        self._book, self._key, self._group = book, key, group
        self._start, self._rows = start, rows
        self._previous = book._groups[key]
        self._base = encode(book.actions)

    @property
    def actions(self):
        result = json.loads(self._base)
        result[self._start:self._start+len(self._previous['ids'])] = deepcopy(self._rows)
        return result

    @property
    def edits(self):
        """Minimal touched slots. Reinsert when a field disappears (edit merges)."""
        ids = self._previous['ids']
        base = json.loads(self._base)
        old = base[self._start:self._start+len(ids)]
        edits = []
        for i, row in enumerate(self._rows):
            if i >= len(old):
                edits.append(dict(row, op='add', after=self._rows[i-1]['id']))
            elif old[i].keys() - row.keys():
                edits.append(dict(op='delete', id=ids[i]))
                pos = self._start + i
                if pos:
                    edits.append(dict(row, op='add', after=base[pos-1]['id']))
                elif len(base) > 1:
                    edits.append(dict(row, op='add', before=base[1]['id']))
                else:
                    edits.append(dict(row, op='add', top=True))
            elif encode(old[i]) != encode(row):
                edits.append(dict(row, op='edit'))
        edits.extend(dict(op='delete', id=key) for key in ids[len(self._rows):])
        return edits

    def apply(self):
        """Adopt the reviewed rows locally. This does not accept or save a Work."""
        book = self._book
        if (book._groups.get(self._key) is not self._previous
                or encode(book.actions) != self._base):
            raise Conflict('stale motif change')
        end = self._start + len(self._previous['ids'])
        book.actions[self._start:end] = deepcopy(self._rows)
        if self._rows:
            book._groups[self._key] = self._group
        else:
            del book._groups[self._key]


class Motifs:
    """Borrow a Painting's actions or a list. Append direct strokes between calls.

    Functions take a call context followed by named JSON arguments. Keep dependencies
    in use()/palette() and randomness in rng for reproducible group regeneration.
    Python code, mutable globals and side effects are outside the saved data.
    """
    def __init__(self, target, *, seed=0):
        if type(seed) not in (int, str):
            raise ValueError('expected integer or string seed')
        self._seed = seed
        self._studio = None
        if isinstance(target, Painting):
            self._studio = [target.material, target.canvas.width, target.canvas.height]
            target = target.actions
        if type(target) is not list:
            raise TypeError('expected Painting or list of actions')
        _ids(target)
        self.actions = target
        self._versions, self._functions, self._colors, self._groups = {}, {}, {}, {}

    def define(self, helper, function, *, version=None):
        """Append a new version, or bind a specific saved version after loading."""
        latest = self._versions.get(name(helper), 0)
        if not callable(function):
            raise TypeError('expected a Python callable')
        if version is None:
            version = latest + 1
            self._versions[helper] = version
        elif type(version) is not int or not 1 <= version <= latest:
            raise ValueError('expected a saved version')
        if (helper, version) in self._functions:
            raise ValueError('already registered')
        self._functions[helper, version] = function
        return version

    def palette(self, key, colors):
        """Snapshot a JSON palette. Each replacement creates a fresh version."""
        colors = _data(colors)
        values = self._colors.setdefault(name(key), [])
        values.append(colors)
        return len(values)

    def _run(self, key, group):
        group['makers'] = []
        ctx = _Call(self, key, group)
        try:
            ctx.use(group['function'], **deepcopy(group['params']))
        except Exception as error:
            error.add_note(f"motif {key} ({group['function']}), output {len(ctx.rows)+1}")
            raise
        group['ids'] = _ids(ctx.rows)
        return ctx.rows

    def call(self, key, function, /, **params):
        """Append one named group, pinning the current helper and palette versions."""
        if name(key) in self._groups:
            raise ValueError('duplicate motif group')
        if name(function) not in self._versions:
            raise ValueError(f'unknown function {function}')
        group = dict(function=function, params=_data(params), versions=self._versions.copy(),
                     palettes={k: len(v) for k, v in self._colors.items()})
        rows = self._run(key, group)
        if not rows:
            raise ValueError('expected a nonempty group')
        _ids(self.actions + rows)
        self.actions.extend(rows)
        self._groups[key] = group
        return group['ids'].copy()

    def redo(self, key, /, **params):
        """Stage only this call with parameter overrides. Empty output removes it."""
        group = deepcopy(self._groups[key])
        start = _start(_ids(self.actions), group)
        group['params'].update(_data(params))
        rows = self._run(key, group)
        change = Change(self, key, group, start, rows)
        _ids(change.actions)
        return change

    def source(self, stroke_id):
        """Look up the generating call and innermost helper. Direct strokes return None."""
        for key, group in self._groups.items():
            if stroke_id in group['ids']:
                index = group['ids'].index(stroke_id)
                maker = group['makers'][index]
                return dict(group=key, slot=index+1, function=group['function'],
                            version=group['versions'][group['function']], maker=maker,
                            maker_version=group['versions'][maker],
                            params=deepcopy(group['params']), palettes=group['palettes'].copy())
        return None

    def data(self):
        """Portable JSON data, independent of the trusted author script."""
        ids = _ids(self.actions)
        for group in self._groups.values():
            _start(ids, group)
        return _data(dict(seed=self._seed, studio=self._studio, actions=self.actions,
                          versions=self._versions, colors=self._colors, groups=self._groups))

    @classmethod
    def from_data(cls, data):
        """Restore generated actions and their index without loading any functions."""
        data = _data(data)
        if (type(data) is not dict
                or data.keys() != {'seed', 'studio', 'actions', 'versions', 'colors', 'groups'}
                or any(type(data[k]) is not dict for k in ('versions', 'colors', 'groups'))
                or type(data['actions']) is not list):
            raise ValueError('invalid motif data')
        target = data['actions']
        if data['studio'] is not None:
            if type(data['studio']) is not list or len(data['studio']) != 3:
                raise ValueError('invalid painting descriptor')
            target = Painting(*data['studio'])
            target.actions = data['actions']
        book = cls(target, seed=data['seed'])
        book._versions, book._colors = data['versions'], data['colors']
        for helper, version in book._versions.items():
            name(helper)
            if type(version) is not int or version < 1:
                raise ValueError('invalid function version')
        for key, values in book._colors.items():
            name(key)
            if type(values) is not list or not values:
                raise ValueError('invalid palette history')
        ids = _ids(book.actions)
        for key, group in data['groups'].items():
            name(key)
            if (type(group) is not dict
                    or group.keys() != {'function', 'params', 'versions', 'palettes', 'ids', 'makers'}
                    or any(type(group[k]) is not dict for k in ('params', 'versions', 'palettes'))
                    or type(group['makers']) is not list or type(group['ids']) is not list
                    or len(group['makers']) != len(group['ids'])
                    or any(name(f) not in group['versions'] for f in [group['function'], *group['makers']])):
                raise ValueError('invalid motif origin')
            _start(ids, group)
            for f, v in group['versions'].items():
                if type(v) is not int or not 1 <= v <= book._versions.get(f, 0):
                    raise ValueError('invalid function reference')
            for k, v in group['palettes'].items():
                if type(v) is not int or not 1 <= v <= len(book._colors.get(k, [])):
                    raise ValueError('invalid palette reference')
            prefix = _prefix(key)
            if group['ids'] != [f'{prefix}.{i+1}' for i in range(len(group['ids']))]:
                raise ValueError('invalid motif ids')
            book._groups[key] = group
        return book
