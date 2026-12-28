"""Read stored RGB without a renderer, a driver or third-party packages.

Each call checks the history in one read transaction. For the versions it reads
it checks document identity, paper, stroke and load blocks, and the integrity
and dimensions of every RGB tile. This does not validate drawing semantics,
replay dependencies, or the digest of the original encoded PNG.

Invalid data, unsupported formats and unavailable versions raise ValueError.
Filesystem errors (including FileNotFoundError) and sqlite3.Error propagate.
"""
from contextlib import closing, contextmanager

from . import store
from .model import DEFAULT, Canvas


def _canvas(reader, key):
    paper = reader.json('paper', key)
    fmt = reader.db.execute('PRAGMA user_version').fetchone()[0]
    if fmt < store.CPU:
        return DEFAULT
    try:
        if fmt in (store.SIZED, store.MATERIAL, store.WORK):
            design = paper['design']
            if not isinstance(design, list) or len(design) != 2 or paper['canvas'] is None:
                raise ValueError('invalid paper dimensions')
            kind = paper['paper'] if fmt in (store.MATERIAL, store.WORK) else 'plain'
            if fmt == store.MATERIAL and kind == 'plain':
                raise ValueError('expected material paper')
            return Canvas(*design, pixels=paper['canvas'], paper=kind, ground=paper.get('ground'))
        if paper['canvas'] != list(DEFAULT.pixels) or 'design' in paper:
            raise ValueError('invalid legacy CPU paper')
        return DEFAULT
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid CPU paper') from exc


def _tiles(canvas):
    width, height = canvas.pixels
    for y in range(0, height, 80):
        for x in range(0, width, 96):
            yield (y * width + x) * 3, min(96, width-x)*3, min(80, height-y)



@contextmanager
def _open(path):
    with closing(store.connect(path, readonly=True, formats=range(store.FORMAT, store.WORK+1))) as db:
        db.execute('BEGIN')
        head = store.current(db)
        store.verify_history(db, head)
        rows = db.execute('SELECT id,paper FROM document').fetchmany(2)
        if len(rows) != 1:
            raise ValueError('expected one work document')
        reader = store.Reader(db)
        yield db, head.snapshot, reader, rows[0], _canvas(reader, rows[0][1])


def _manifest(reader, identity, snapshot, parent, key, *, canvas):
    data = reader.json('version', key)
    if (not isinstance(data, dict) or (data.get('document'), data.get('paper')) != identity
            or type(data.get('snapshot')) is not int or data['snapshot'] != snapshot
            or 'parent' not in data or type(data['parent']) is not type(parent)
            or data['parent'] != parent):
        raise ValueError('version identity mismatch')
    if reader.db.execute('PRAGMA user_version').fetchone()[0] == store.WORK:
        from .work_codec import unpack
        state = unpack(reader, data)
        if len(data['tiles']) != ((canvas.pixels[0]+95)//96)*((canvas.pixels[1]+79)//80):
            raise ValueError("invalid work tiles")
        data = dict(data, strokes=[], actions=state["actions"])
    strokes = data.get('strokes')
    if not isinstance(strokes, list):
        raise ValueError('invalid stroke list')
    if 'legacy' in data:
        legacy = data['legacy']
        if ('tiles' in data or not isinstance(legacy, dict) or not isinstance(legacy.get('png'), str)
                or legacy['png'] != data.get('png')):
            raise ValueError('invalid legacy image')
    else:
        tiles = data.get('tiles')
        w, h = canvas.pixels
        if not isinstance(tiles, list) or len(tiles) != ((w+95)//96) * ((h+79)//80):
            raise ValueError('missing or invalid RGB tiles')
    return data


def _version(reader, identity, snapshot, parent, key, *, canvas, marks=None):
    data = _manifest(reader, identity, snapshot, parent, key, canvas=canvas)
    strokes = data['strokes']
    if 'actions' in data and reader.db.execute('PRAGMA user_version').fetchone()[0] == store.WORK:
        if marks is not None:
            raise ValueError("use the work inspector for action-based works")
        return sum(a['kind']=='paint' for a in data['actions']), data['tiles']
    if marks is not None and ('playback' in data or 'surface' in data):
        raise ValueError('only a static flat drawing supports geometric picks')
    for ref in strokes:
        stroke = reader.json('stroke', ref)
        if not isinstance(stroke, dict):
            raise ValueError('invalid stroke block')
        if 'load' in stroke:
            reader.json('load', stroke['load'])
        if marks is not None:
            from .model import Mark
            try:
                marks.append(Mark(canvas=canvas, **{k: v for k, v in stroke.items() if k not in ('load', 'texture')}))
            except TypeError as exc:
                raise ValueError('invalid stroke geometry') from exc
    return len(strokes), data.get('tiles')


def _rgb(reader, tiles, *, canvas, assemble):
    width, height = canvas.pixels
    result = bytearray(width * height * 3) if assemble else None
    for key, (offset, stride, rows) in zip(tiles, _tiles(canvas), strict=True):
        tile = reader.get('rgb', key)
        if len(tile) != rows * stride:
            raise ValueError('invalid RGB tile size')
        if assemble:
            for start in range(0, len(tile), stride):
                result[offset:offset+stride] = tile[start:start+stride]
                offset += width * 3
    if assemble:
        return bytes(result)


def history(path) -> dict:
    """List all snapshots in ID order, including branches outside the undo chain.

    Legacy versions with just an image digest have available=False. Damaged tiles raise.
    Operation text, session and authoring metadata are never returned.
    """
    with _open(path) as (db, current, reader, identity, canvas):
        fmt = db.execute('PRAGMA user_version').fetchone()[0]
        versions = []
        for n, parent, key in db.execute('SELECT id,parent,manifest FROM revisions ORDER BY id'):
            count, tiles = _version(reader, identity, n, parent, key, canvas=canvas)
            if tiles is not None:
                _rgb(reader, tiles, canvas=canvas, assemble=False)
            versions.append(dict(snapshot=n, parent=parent, strokes=count, available=tiles is not None))
        result = dict(format=fmt, current=current, versions=versions)
        if fmt >= store.CPU:
            result['canvas'] = canvas.info()
        return result


def _selected(db, current, snapshot):
    if snapshot is None:
        snapshot = current
    if type(snapshot) is not int or not 0 <= snapshot < 2**63:
        raise ValueError('invalid snapshot number')
    row = db.execute('SELECT parent,manifest FROM revisions WHERE id=?', (snapshot,)).fetchone()
    if row is None:
        raise ValueError('unknown snapshot')
    return snapshot, *row


def pick(path, x, y, snapshot=None):
    """Return the snapshot and geometric candidates, not a visibility judgment."""
    from .pick import rank
    with _open(path) as (db, current, reader, identity, canvas):
        selected = _selected(db, current, snapshot)
        marks = []
        _version(reader, identity, *selected, canvas=canvas, marks=marks)
        return selected[0], rank(marks, x, y, canvas=canvas)


def picture(path, snapshot: int | None = None) -> tuple[int, bytes]:
    """Return selected snapshot and RGB. Use raster for dimensions too."""
    n, _, rgb = raster(path, snapshot)
    return n, rgb


def is_work(path):
    with closing(store.connect(path, readonly=True, formats=range(store.FORMAT, store.WORK+1))) as db:
        return db.execute('PRAGMA user_version').fetchone()[0] == store.WORK


def raster(path, snapshot=None):
    """Return snapshot, Canvas and RGB from the same transaction, top row first.

    Only the selected version's blocks are checked. Never substitute a replay
    or another snapshot for a version without saved pixels.
    """
    with _open(path) as (db, current, reader, identity, canvas):
        selected = _selected(db, current, snapshot)
        _, tiles = _version(reader, identity, *selected, canvas=canvas)
        if tiles is None:
            raise ValueError('legacy snapshot has no saved RGB')
        return selected[0], canvas, _rgb(reader, tiles, canvas=canvas, assemble=True)
