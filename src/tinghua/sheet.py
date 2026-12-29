"""Editable CPU sheets. Each operation uses a short-lived SQLite connection."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3
from uuid import uuid4

from . import saved, store
from .brush import BRUSH_VERSION, Stroke, _ordered, _repaint, render
from .model import DEFAULT, Canvas, Conflict
from .preview import _png

def _paper(canvas):
    data = dict(canvas=list(canvas.pixels), brush=BRUSH_VERSION, kind='cpu-rgb')
    if canvas.paper != 'plain':
        data.update(kind='material', paper=canvas.paper, recipe=1)
    if canvas.ground is not None:
        data['ground'] = list(canvas.ground)
    if canvas != DEFAULT:
        data['design'] = [canvas.width, canvas.height]
    return data


@dataclass(frozen=True, slots=True)
class Drawing:
    strokes: tuple[Stroke, ...]
    rgb: bytes
    canvas: Canvas = DEFAULT

    def export(self, path):
        """Create a PNG without overwriting a previous export."""
        path = Path(path)
        if path.suffix.lower() != '.png':
            raise ValueError('expected a .png output')
        data = _png(self.rgb, self.canvas.pixels)
        with path.open('xb') as out:
            out.write(data)


def _record(drawing, uid, snapshot, parent):
    pack = store.Pack()
    canvas = drawing.canvas
    pack.format = store.CPU if canvas == DEFAULT else store.SIZED
    if canvas.paper != 'plain':
        pack.format = store.MATERIAL
    paper = pack.json('paper', _paper(canvas))
    refs = []
    for s in drawing.strokes:
        load = pack.json('load', s.load())
        refs.append(pack.json('stroke', dict(s.mark.data(), load=load)))
    tiles = []
    step = canvas.pixels[0] * 3
    for offset, stride, rows in saved._tiles(canvas):
        tile = b''.join(drawing.rgb[i:i+stride] for i in range(offset, offset+rows*step, step))
        tiles.append(pack.put('rgb', tile))
    version = pack.json('version', dict(document=uid, paper=paper, snapshot=snapshot,
                                        parent=parent, strokes=refs, tiles=tiles))
    return paper, version, pack


def _identity(db):
    rows = db.execute('SELECT id,paper FROM document').fetchmany(2)
    reader = store.Reader(db)
    if len(rows) != 1 or reader.json('paper', rows[0][1]) != _paper(saved._canvas(reader, rows[0][1])):
        raise ValueError('unknown CPU paper or brush revision')
    return rows[0]


def _read(db, identity, snapshot):
    """Read a particular version and keep both interpretations until compared."""
    reader = store.Reader(db)
    selected = saved._selected(db, snapshot, None)
    canvas = saved._canvas(reader, identity[1])
    data = saved._manifest(reader, identity, *selected, canvas=canvas)
    if set(data) != {'document', 'paper', 'snapshot', 'parent', 'strokes', 'tiles'}:
        raise ValueError('invalid CPU manifest')
    strokes = []
    extra = {'until'} if canvas.paper == 'plain' else {'charge', 'angle'}
    for ref in data['strokes']:
        raw = reader.json('stroke', ref)
        if not isinstance(raw, dict) or 'load' not in raw or 'texture' in raw:
            raise ValueError('invalid CPU stroke')
        load = reader.json('load', raw.pop('load'))
        if (not isinstance(load, dict) or not {'rgb', 'opacity'} <= load.keys()
                or load.keys() - {'rgb', 'opacity'} - extra):
            raise ValueError('invalid CPU paint')
        try:
            strokes.append(Stroke(canvas.mark(**raw), **load))
        except TypeError as exc:
            raise ValueError('invalid stroke geometry') from exc
    items = tuple(_ordered(strokes, canvas))
    return Drawing(items, saved._rgb(reader, data['tiles'], canvas=canvas, assemble=True), canvas)


def _verify(drawing):
    if render(drawing.strokes, drawing.canvas) != drawing.rgb:
        raise ValueError('CPU replay differs from saved RGB; inspect or compare before making a copy')
    return drawing


def _connect(path, readonly=True):
    return closing(store.connect(path, readonly=readonly, formats=(store.CPU, store.SIZED, store.MATERIAL)))


@dataclass(frozen=True, slots=True)
class Comparison:
    snapshot: int
    saved: Drawing
    local: Drawing

    @property
    def token(self):
        """Bind confirmation to the exact saved image, source strokes and new image."""
        h = sha256(self.saved.rgb)
        h.update(self.local.rgb)
        h.update(store.encode(self.local.canvas.info()))
        old_format = self.local.canvas.paper == 'plain'
        for s in self.local.strokes:
            data = [s.mark.data(), s.rgb, s.opacity] if old_format and s.until is None else s.score()
            h.update(store.encode(data))
        return h.hexdigest()


def compare(path, snapshot=None, *, pixels=None):
    """Preview a fresh rendering. No changes to the original or its undo position."""
    with _connect(path) as db:
        db.execute('BEGIN')
        head = store.current(db)
        store.verify_history(db, head)
        n = saved._selected(db, head.snapshot, snapshot)[0]
        old = _read(db, _identity(db), n)
    canvas = old.canvas if pixels is None else Canvas(old.canvas.width, old.canvas.height, pixels, old.canvas.paper, old.canvas.ground)
    return Comparison(n, old, Drawing(old.strokes, render(old.strokes, canvas), canvas))


class Sheet:
    """One observed revision. Concurrent publication invalidates this handle."""

    @classmethod
    def create(cls, path, strokes=(), *, canvas=DEFAULT):
        """Publish a complete new file with exactly one root, never overwrite."""
        strokes = tuple(_ordered(strokes, canvas))
        drawing = Drawing(strokes, render(strokes, canvas), canvas)
        uid = uuid4().hex
        paper, version, pack = _record(drawing, uid, 0, None)
        with store.destination(path) as stage:
            with closing(sqlite3.connect(stage)) as db, db:
                store.create_schema(db)
                db.execute(f'PRAGMA user_version={pack.format}')
                pack.write(db)
                db.execute('INSERT INTO document VALUES(?,?)', (uid, paper))
                db.execute('INSERT INTO revisions VALUES(0,NULL,?)', (version,))
                db.execute('INSERT INTO history VALUES(0,0)')
                db.execute("INSERT INTO head VALUES(1,0,?,0,0,0,0,'')", (uuid4().hex,))
                head = store.current(db)
        return cls(path, (uid, paper), head, drawing)

    @classmethod
    def _load(cls, path):
        """Check the stored revision and all referenced blocks without replay."""
        with _connect(path) as db:
            db.execute('BEGIN')
            head = store.current(db)
            store.verify_history(db, head)
            identity = _identity(db)
            drawing = _read(db, identity, head.snapshot)
        return cls(path, identity, head, drawing)

    @classmethod
    def open(cls, path):
        sheet = cls._load(path)
        _verify(sheet.current)
        return sheet

    def __init__(self, path, identity, head, drawing):
        self._path = Path(path).resolve()
        self._identity = identity
        self._head = head
        self._drawing = drawing
        self._pending = None

    @property
    def current(self):
        return self._drawing

    @property
    def canvas(self):
        return self.current.canvas

    @property
    def snapshot(self):
        return self._head.snapshot

    @property
    def revision(self):
        return self._head.revision

    @property
    def token(self):
        """A command-line editor must identify the document and revision it saw."""
        return f'{self._identity[0]}-{self.revision}'

    def preview(self, strokes):
        """Propose a complete ordered list. A newer preview retires the earlier one."""
        self._pending = None
        items = tuple(_ordered(strokes, self.canvas))
        rgb = _repaint(self.current.strokes, self.current.rgb, items, self.canvas)
        self._pending = Drawing(items, rgb, self.canvas)
        return self._pending

    def _check(self, draft):
        if draft is None or draft is not self._pending:
            raise Conflict('preview is no longer current')

    def reject(self, draft):
        self._check(draft)
        self._pending = None

    def _publish(self, db, drawing, pos, new=None):
        h = self._head
        self._head = store.publish(db, h, pos=pos, intent=h.intent+1, revision=h.revision+1,
                                   control=h.control+1, paused=False, text='', new=new)
        self._drawing = drawing
        self._pending = None
        return drawing

    def _observe(self, db):
        db.execute('BEGIN')
        if store.current(db) != self._head or _identity(db) != self._identity:
            raise Conflict('work changed; reopen before editing')
        return store.verify_history(db, self._head)

    def accept(self, draft):
        self._check(draft)
        with _connect(self._path, False) as db:
            n = self._observe(db)
            db.rollback()
            _, key, pack = _record(draft, self._identity[0], n, self.snapshot)
            return self._publish(db, draft, self._head.pos+1, new=(n, key, pack))

    def _move(self, step):
        pos = self._head.pos + step
        with _connect(self._path, False) as db:
            self._observe(db)
            row = db.execute('SELECT snapshot FROM history WHERE pos=?', (pos,)).fetchone()
            if row is None:
                raise ValueError('no version in that direction')
            drawing = _verify(_read(db, self._identity, row[0]))
            db.rollback()
            return self._publish(db, drawing, pos)

    def undo(self):
        return self._move(-1)

    def redo(self):
        return self._move(1)
