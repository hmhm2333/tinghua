"""Versioned actions on one canvas. History reads never request model output."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import os
from threading import local
from copy import deepcopy
from uuid import uuid4

from . import store, saved, work_codec
from .model import DEFAULT, Conflict, name
from .actions import evaluate, paint
from .decisions import check_scope, decide
from .preview import _png


# Only a successful check is remembered. The manifest binds the paper, all
# action and setting blocks, and all RGB tiles. _load verifies every block on
# every read. No pigment arrays or pictures are retained by this one-entry cache.
_verified = local()


@dataclass(frozen=True, slots=True)
class Trial:
    payload: bytes
    rgb: bytes
    confirm: str
    conflicts: tuple
    info: dict

    @property
    def state(self):
        return json.loads(self.payload)

    @property
    def actions(self):
        return self.state['actions']


def _prepare(current, state, rgb, conflicts, info, evidence):
    payload = store.encode(state)
    h = sha256(store.encode(['tinghua/2',current,evidence,conflicts]))
    h.update(payload)
    h.update(rgb)
    return Trial(payload,rgb,h.hexdigest(),tuple(conflicts),info)


def _load(db, head, identity, canvas, snapshot=None):
    reader = store.Reader(db)
    index, parent, key = saved._selected(db, head.snapshot, snapshot)
    data = saved._manifest(reader, identity, index, parent, key, canvas=canvas)
    rgb = saved._rgb(reader,data['tiles'],canvas=canvas,assemble=True)
    state = reader.json('settings',data['settings'])
    state['actions'] = data['actions']
    return state,rgb,key


def _connect(path, readonly=True):
    return closing(store.connect(path, readonly=readonly, formats=(store.WORK,)))


class Work:
    """Single observed editor. Call preview again after a change of authority."""

    def canvas_info(self):
        info = self.canvas.info()
        if self.recipe > 5:
            # These contacts have their own tools and pressure/width ranges.
            info.pop('pens', None)
            info.pop('max_half_width', None)
            info['source_design'] = self.info['source_design']
            info['rotation'] = self.info['rotation']
        return info

    @classmethod
    def create(cls, path, *, canvas=DEFAULT, actions=(), recipe=2, tick=0, intent=''):
        actions = json.loads(store.encode(list(actions)))
        if type(intent) is not str:
            raise ValueError('intent must be text')
        rgb,info,errors = evaluate(actions,canvas,recipe,tick)
        if errors:
            raise Conflict('; '.join(errors))
        state = dict(actions=actions,guards={},tick=tick,intent=intent)
        uid = uuid4().hex
        paper, key, pack = work_codec.pack(canvas,recipe,uid,0,None,state,rgb)
        with store.destination(path) as stage:
            with closing(sqlite3.connect(stage)) as db, db:
                store.create_schema(db)
                db.execute(f'PRAGMA user_version={store.WORK}')
                pack.write(db)
                db.execute('INSERT INTO document VALUES (?,?)',(uid,paper))
                db.execute('INSERT INTO revisions VALUES(0,NULL,?)',(key,))
                db.execute('INSERT INTO history VALUES(0,0)')
                db.execute("INSERT INTO head VALUES(1,0,?,0,0,0,0,'')",(uuid4().hex,))
                head = store.current(db)
        return cls(path,head,(uid,paper),canvas,recipe,state,rgb,info,key)

    @classmethod
    def copy_sheet(cls, source, path):
        """Explicit copy, old recipe and selected snapshot only."""
        from .sheet import Sheet
        old = Sheet.open(source)
        return cls.create(path,canvas=old.canvas,recipe=1,
            actions=[paint(s) for s in old.current.strokes],
            intent=f'From {old.token} snapshot {old.snapshot}')

    @classmethod
    def open(cls,path):
        with _connect(path) as db:
            db.execute('BEGIN')
            head = store.current(db)
            store.verify_history(db,head)
            rows = db.execute('SELECT id,paper FROM document').fetchmany(2)
            if len(rows)!=1:
                raise ValueError('expected one document')
            identity = rows[0]
            reader = store.Reader(db)
            canvas = saved._canvas(reader,identity[1])
            paper = reader.json('paper',identity[1])
            if paper.get('kind')!='work':
                raise ValueError('unknown work type')
            recipe = paper.get('recipe')
            state,rgb,key = _load(db,head,identity,canvas)
        proof = (key, os.getenv('TINGHUA_DEVICE', 'auto'))
        if getattr(_verified, 'proof', None) == proof:
            info = deepcopy(_verified.info)
        else:
            info = cls._check(state,rgb,canvas,recipe)
            _verified.info = deepcopy(info)
            _verified.proof = proof
        return cls(path,head,identity,canvas,recipe,state,rgb,info,key)

    @staticmethod
    def _check(state,rgb,canvas,recipe):
        actual,info,errors = evaluate(state['actions'],canvas,recipe,state['tick'])
        if errors or actual!=rgb:
            raise Conflict('replay differs from saved work; inspect stored picture')
        return info

    def __init__(self,path,head,identity,canvas,recipe,state,rgb,info,key):
        self._manifest = key
        self.path = Path(path).resolve()
        self._head,self._identity = head,identity
        self._canvas,self._recipe = canvas,recipe
        self._state,self._rgb,self.info = store.encode(state),rgb,info
        self._pending = None

    @property
    def current(self):
        return f'{self._manifest}-{self._head.revision}'

    @property
    def snapshot(self):
        return self._head.snapshot

    @property
    def canvas(self):
        return self._canvas

    @property
    def recipe(self):
        return self._recipe

    @property
    def actions(self):
        return self.state['actions']

    @property
    def state(self):
        return json.loads(self._state)

    @property
    def rgb(self):
        return self._rgb

    def export(self,path):
        with Path(path).open('xb') as out:
            out.write(_png(self.rgb,self.canvas.pixels))

    def backup(self, path):
        """Exact local backup including history and receipts. Never overwrite."""
        with _connect(self.path) as db:
            self._observe(db)
            store.backup(db, path)

    def _observe(self,db):
        db.execute('BEGIN')
        if (store.current(db)!=self._head or
                saved._selected(db,self.snapshot,None)[2]!=self._manifest or
                db.execute('SELECT id,paper FROM document').fetchall()!=[self._identity]):
            raise Conflict('work changed; reopen before editing')
        return store.verify_history(db,self._head)

    def at(self,snapshot):
        with _connect(self.path) as db:
            self._observe(db)
            return _load(db,self._head,self._identity,self.canvas,snapshot)[0]

    def preview(self,actions,*,tick=None,intent=None,allowed=None,protect=None,
                once=(),update=(),release=()):
        self._pending = None
        state = self.state
        items = json.loads(store.encode(list(actions)))
        if any(type(a) is not dict or 'id' not in a for a in items):
            raise ValueError('invalid action')
        check_scope(state['actions'],items,allowed)
        if allowed is not None and (once or update or release or protect or intent is not None
                                   or tick is not None and tick!=state['tick']):
            raise PermissionError('source-only edit cannot change work controls')
        if tick is not None:
            state['tick'] = tick
        if intent is not None:
            if not isinstance(intent,str):
                raise ValueError('intent must be text')
            state['intent'] = intent
        rgb,info,errors = evaluate(items,self.canvas,self.recipe,state['tick'])
        guards,conflicts = decide(state['guards'],items,rgb,self.canvas,
            protect={} if protect is None else protect,once=once,update=update,release=release)
        state.update(actions=items,guards=guards)
        self._pending = _prepare(self.current,state,rgb,errors+conflicts,info,
            [self._identity,sha256(self._state).hexdigest(),allowed,once,update,release])
        return self._pending

    def reject(self,draft):
        if self._pending is not draft or draft is None:
            raise Conflict('stale trial')
        self._pending = None

    def accepted(self,operation,confirm):
        with _connect(self.path) as db:
            receipt = store.operation(db,name(operation))
        if receipt is not None:
            if receipt.text!=confirm:
                raise Conflict('operation already used for a different proposal')
            return receipt.snapshot

    def accept(self,draft,*,operation=None,request_digest=None):
        if not isinstance(draft,Trial):
            raise Conflict('expected preview')
        proof = request_digest or draft.confirm
        if operation is not None:
            previous = self.accepted(operation,proof)
            if previous is not None:
                return previous
        if draft is None or draft is not self._pending or draft.conflicts:
            raise Conflict('unresolved or stale trial')
        with _connect(self.path,False) as db:
            n = self._observe(db)
            db.rollback()
            if draft.payload == self._state:
                self._pending = None
                if operation is not None:
                    raise Conflict('unchanged work cannot record an operation')
                return self.snapshot
            paper,key,pack = work_codec.pack(self.canvas,self.recipe,self._identity[0],
                                             n,self.snapshot,draft.state,draft.rgb)
            if paper!=self._identity[1]:
                raise Conflict('paper changed')
            receipt = None if operation is None else store.Operation(name(operation),self.snapshot,
                                   n,self._head.revision+1,'accept',proof)
            self._publish(db,self._head.pos+1,(n,key,pack),receipt)
        self._manifest = key
        self._state,self._rgb,self.info = draft.payload,draft.rgb,draft.info
        return n

    def _publish(self,db,pos,new=None,receipt=None):
        h = self._head
        self._head = store.publish(db,h,pos=pos,intent=h.intent+1,revision=h.revision+1,
                    control=h.control+1,paused=False,text='',new=new,result=receipt,
                    expected_manifest=self._manifest)
        self._pending = None

    def _move(self,step):
        with _connect(self.path,False) as db:
            self._observe(db)
            pos = self._head.pos+step
            row = db.execute('SELECT snapshot FROM history WHERE pos=?',(pos,)).fetchone()
            if row is None:
                raise Conflict('no history at requested position')
            state,rgb,key = _load(db,self._head,self._identity,self.canvas,row[0])
            db.rollback()
            info = self._check(state,rgb,self.canvas,self.recipe)
            self._publish(db,pos)
        self._manifest = key
        self._state,self._rgb,self.info = store.encode(state),rgb,info
        return self.snapshot

    def undo(self):
        return self._move(-1)

    def redo(self):
        return self._move(1)
