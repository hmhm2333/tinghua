"""SQLite backing for a .th document. No image generation while holding a transaction."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import os
import sqlite3
from tempfile import TemporaryDirectory
import zlib

from .model import Conflict, name

APPLICATION = 0x54485732  # THW2
FORMAT = 2
TIMED = 3
MOUNTED = 4
SURFACE = 5
IMPRINT = 6
CPU = 7
SIZED = 8
MATERIAL = 9
WORK = 10
LIMIT = 64 << 20  # A single raw block, not the size of an artwork.


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                      sort_keys=True, allow_nan=False).encode('utf8')


def key_of(kind, raw):
    return sha256(kind.encode('ascii') + b'\0' + raw).hexdigest()


class Pack:
    """Collect the immutable pieces before entering the short publication transaction."""
    def __init__(self):
        self.items = {}
        self.format = FORMAT

    def put(self, kind, raw):
        if not isinstance(raw, bytes) or not 0 < len(raw) <= LIMIT:
            raise ValueError('invalid block size')
        key = key_of(kind, raw)
        if key not in self.items:
            self.items[key] = (kind, len(raw), zlib.compress(raw, 1))
        return key

    def json(self, kind, value):
        return self.put(kind, encode(value))

    def write(self, db):
        db.executemany("INSERT INTO blocks VALUES(?,?,?,?) ON CONFLICT(key) DO NOTHING",
                       ((key, *item) for key, item in self.items.items()))


class Reader:
    def __init__(self, db):
        self.db = db

    def get(self, kind, key):
        if type(key) is not str or len(key) != 64:
            raise ValueError('invalid block reference')
        row = self.db.execute('SELECT kind, size, data FROM blocks WHERE key=?', (key,)).fetchone()
        if row is None or row[0] != kind:
            raise ValueError(f'missing {kind} block')
        _, size, data = row
        if type(size) is not int or not 0 < size <= LIMIT or type(data) is not bytes:
            raise ValueError(f'invalid {kind} block')
        try:
            stream = zlib.decompressobj()
            raw = stream.decompress(data, size + 1)
        except zlib.error as exc:
            raise ValueError(f'unreadable {kind} block') from exc
        if len(raw) != size or not stream.eof or stream.unused_data or key_of(kind, raw) != key:
            raise ValueError(f'corrupt {kind} block')
        return raw

    def json(self, kind, key):
        return json.loads(self.get(kind, key))


@dataclass(frozen=True, slots=True)
class Operation:
    operation: str
    source: int | None
    snapshot: int
    revision: int | None
    kind: str
    text: str | None


@dataclass(frozen=True, slots=True)
class Head:
    pos: int
    session: str
    intent: int
    revision: int
    control: int
    paused: int
    text: str
    snapshot: int


def current(db):
    row = db.execute("""SELECT pos,session,intent,revision,control,paused,text,snapshot
        FROM head JOIN history USING(pos) WHERE id=1""").fetchone()
    if row is None:
        raise ValueError("no current version")
    return Head(*row)


def verify_history(db, seen):
    parents = dict(db.execute("SELECT id,parent FROM revisions ORDER BY id"))
    if not parents or parents.get(0, -1) is not None or seen.revision < len(parents)-1:
        raise ValueError('invalid work history')
    for n, parent in parents.items():
        if n and (parent not in parents or parent >= n):
            raise ValueError('broken work parent')
    previous = None
    for i, (pos, n) in enumerate(db.execute('SELECT pos,snapshot FROM history ORDER BY pos')):
        if i != pos or n not in parents or parents[n] != previous:
            raise ValueError('broken undo chain')
        previous = n
    return max(parents) + 1


def operation(db, op):
    row = db.execute("""SELECT id,source,snapshot,revision,kind,text
                        FROM operations WHERE id=?""", (name(op),)).fetchone()
    return Operation(*row) if row is not None else None


def connect(path, readonly=False, *, formats=range(FORMAT, IMPRINT + 1)):
    url = Path(path).resolve(strict=True).as_uri()
    db = sqlite3.connect(url + ('?mode=ro' if readonly else '?mode=rw'),
                         uri=True, check_same_thread=False)
    try:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA foreign_keys=ON')
        if (db.execute('PRAGMA application_id').fetchone()[0] != APPLICATION
                or db.execute('PRAGMA user_version').fetchone()[0] not in formats):
            raise ValueError('not a supported Tinghua work file')
        return db
    except BaseException:
        db.close()
        raise


def create_schema(db):
    db.executescript(f"""
        PRAGMA application_id={APPLICATION};
        PRAGMA user_version={FORMAT};
        CREATE TABLE document(id TEXT PRIMARY KEY,paper TEXT NOT NULL) STRICT;
        CREATE TABLE blocks(key TEXT PRIMARY KEY,kind TEXT NOT NULL,size INTEGER NOT NULL,
                            data BLOB NOT NULL) STRICT, WITHOUT ROWID;
        CREATE TABLE revisions(id INTEGER PRIMARY KEY,parent INTEGER REFERENCES revisions(id),
                               manifest TEXT NOT NULL) STRICT;
        CREATE TABLE history(pos INTEGER PRIMARY KEY,snapshot INTEGER NOT NULL REFERENCES revisions(id)) STRICT;
        CREATE TABLE head(id INTEGER PRIMARY KEY CHECK(id=1),pos INTEGER NOT NULL,
                          session TEXT NOT NULL,intent INTEGER NOT NULL,revision INTEGER NOT NULL,
                          control INTEGER NOT NULL,paused INTEGER NOT NULL,text TEXT NOT NULL) STRICT;
        CREATE TABLE operations(id TEXT PRIMARY KEY,source INTEGER REFERENCES revisions(id),
                         snapshot INTEGER NOT NULL REFERENCES revisions(id),
                         revision INTEGER,kind TEXT NOT NULL,text TEXT) STRICT;
    """)


@contextmanager
def destination(path):
    """Only publish a closed, complete SQLite main file in the destination directory."""
    target = Path(path).absolute()
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent, prefix='.tinghua-') as folder:
        stage = Path(folder) / 'new.th'
        yield stage
        # Both operations fail if a second creator already published this name.
        if os.name == 'nt':
            stage.rename(target)
        else:
            os.link(stage, target)


def backup(source, destination_path):
    with destination(destination_path) as stage:
        out = sqlite3.connect(stage)
        try:
            source.backup(out)
            if out.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                raise ValueError('damaged work copy')
        finally:
            out.close()


def chain(db, snapshot):
    result = []
    while snapshot is not None:
        row = db.execute('SELECT parent FROM revisions WHERE id=?', (snapshot,)).fetchone()
        if row is None or (row[0] is not None and row[0] >= snapshot):
            raise ValueError('invalid undo parent')
        result.append(snapshot)
        snapshot = row[0]
    return tuple(reversed(result))


def take_over(db, seen, session):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if current(db) != seen:
            raise Conflict("document changed while opening")
        db.execute("UPDATE head SET session=?,control=control+1,paused=1 WHERE id=1",
                   (session,))


def publish(db, seen, *, pos, intent, revision, control, paused, text,
            new=None, result=None, path=None, expected_manifest=None):
    """The caller owns the Studio control lock. A CAS also covers other processes."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        if current(db) != seen:
            raise Conflict("drawing changed before publication")
        if expected_manifest is not None and db.execute(
                'SELECT manifest FROM revisions WHERE id=?',(seen.snapshot,)).fetchone() != (expected_manifest,):
            raise Conflict("work was replaced before publication")
        if new is not None:
            snapshot, manifest, pack = new
            # Earlier writers must never silently discard data they cannot understand.
            if pack.format > db.execute('PRAGMA user_version').fetchone()[0]:
                db.execute(f'PRAGMA user_version={pack.format}')
            pack.write(db)
            db.execute('INSERT INTO revisions VALUES(?,?,?)', (snapshot, seen.snapshot, manifest))
            db.execute("DELETE FROM history WHERE pos>?", (seen.pos,))
            db.execute("INSERT INTO history VALUES(?,?)", (pos, snapshot))
        elif path is not None:
            db.execute('DELETE FROM history')
            db.executemany("INSERT INTO history VALUES(?,?)", enumerate(path))
        if result is not None:
            db.execute('INSERT INTO operations VALUES(?,?,?,?,?,?)',
                       (result.operation, result.source, result.snapshot,
                        result.revision, result.kind, result.text))
        db.execute("""UPDATE head SET pos=?,intent=?,revision=?,control=?,paused=?,text=?
                      WHERE id=1""", (pos, intent, revision, control, int(paused), text))
        updated = current(db)
    return updated
