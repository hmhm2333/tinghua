"""Pull-driven drawing. A client advances only after showing the last frame."""
from base64 import b64encode
from copy import deepcopy
from uuid import uuid4

from .agent import _apply
from .brush import _repaint
from .demo import flower
from .model import Conflict
from .preview import _png
from .sheet import Drawing, Sheet, _connect
from . import saved


def record(s):
    return dict(**s.mark.data(), **s.load())


class Live:
    """Single-writer controller shared by the headless host and the local desk.

    Call from one serial dispatcher. Only accept, undo and redo write to disk.
    An async painter receives request() and replies to that exact frame.
    """
    def __init__(self, path, *, batch=1):
        if type(batch) is not int or batch < 1:
            raise ValueError('batch must be a positive integer')
        self.batch = batch
        self.action_work = saved.is_work(path)
        self._open(path)
        self.path = self.sheet._path
        self._reset()

    def _open(self,path):
        if self.action_work:
            from .live_work import DeskWork
            self.sheet = DeskWork(path)
        else:
            self.sheet = Sheet.open(path)

    def _reset(self):
        self.visible = self.sheet.current
        self.prompt = self.note = ''
        self.edits = []
        self.done = 0
        if self.action_work:
            from .work import _connect as connect
        else:
            connect = _connect
        with connect(self.path) as db:
            self.redo = db.execute('SELECT 1 FROM history WHERE pos=?',
                                   (self.sheet._head.pos+1,)).fetchone() is not None
        self._issue('idle')

    def _issue(self, phase, previous=None):
        self.previous = previous
        self.phase = phase
        self.frame = uuid4().hex

    def _require(self, frame, *phases):
        if self.frame != frame:
            raise Conflict('stale frame, inspect the displayed work again')
        if self.phase not in phases:
            raise Conflict(f'operation unavailable while {self.phase}')

    def state(self):
        c = self.visible.canvas
        conflicts = self.visible.conflicts if self.action_work else ()
        note = ' · '.join(conflicts) if conflicts else self.note
        count=len(self.visible.strokes)
        if self.action_work:
            count+=sum(a["kind"]=="contact" for a in self.visible.actions)
        return dict(frame=self.frame, current=self.sheet.token, phase=self.phase,
                    changed=self.visible != self.sheet.current,
                    count=count, done=self.done,
                    total=len(self.edits), canvas=self.sheet.work.canvas_info() if self.action_work else c.info(), prompt=self.prompt, note=note,
                    undo=self.sheet._head.pos > 0, redo=self.redo,
                    demo=not self.visible.strokes and (c.width,c.height)==(480,360)
                         and (not self.action_work or not self.visible.actions))

    def request(self):
        """An isolated snapshot for a painter. No paths, history or write authority."""
        if self.phase != 'waiting':
            raise Conflict('no pending instruction')
        extra = {}
        if self.action_work:
            w=self.sheet.work
            if w.recipe > 5:
                extra["material"] = w.info
            extra.update(protocol="tinghua/2",actions=self.visible.actions,guards=w.state['guards'],
                       tick=w.state['tick'],intent=w.state['intent'],conflicts=self.visible.conflicts)
        return dict(**extra,text=self.prompt, current=self.sheet.token, canvas=self.sheet.work.canvas_info() if self.action_work else self.visible.canvas.info(),
                    strokes=[record(s) for s in self.visible.strokes],
                    png=b64encode(_png(self.visible.rgb, self.visible.canvas.pixels)).decode('ascii'))

    def _plan(self, edits, note=''):
        # Validate all rows and anchors before exposing even the first prefix.
        edits = deepcopy(edits)
        if self.action_work:
            final = self.sheet.simulate(self.visible,edits)
            # Moving an anchor and rebasing its wet region is one visible operation.
            # A partial translation may run off the page before the second patch.
            self.linked = {}
            last = {e['id']:i+1 for i,e in enumerate(edits)}
            for a in self.visible.actions + final.actions:
                if a.get('follow') in last and a['id'] in last:
                    edge=max(last[a['id']],last[a['follow']])
                    for key in (a['id'],a['follow']):
                        self.linked[key]=max(self.linked.get(key,0),edge)
        else:
            _apply(self.visible, edits)
        if not isinstance(note, str):
            raise ValueError('expected a text note')
        self.edits, self.done, self.note = edits, 0, note
        pending = (self.frame, self.visible, 0) if self.phase == 'waiting' else None
        self._issue('playing', pending)

    def _advance(self):
        stop = min(len(self.edits), self.done + self.batch)
        old = self.visible
        previous = (self.frame, old, self.done)
        if self.action_work:
            i=self.done
            while i<stop:
                stop=max(stop,self.linked.get(self.edits[i]['id'],0))
                i+=1
            self.visible = self.sheet.simulate(old,self.edits[self.done:stop])
        else:
            items = tuple(_apply(old, self.edits[self.done:stop]))
            image = _repaint(old.strokes, old.rgb, items, old.canvas)
            self.visible = Drawing(items, image, old.canvas)
        self.done = stop
        self._issue('ready' if stop == len(self.edits) else 'playing', previous)

    def _displayed(self, frame):
        # At most one response may be in flight. Stop can overtake its display.
        if self.previous and frame == self.previous[0]:
            _, self.visible, self.done = self.previous
        elif frame != self.frame:
            raise Conflict('stale display, refresh the work')

    def call(self, op, *, frame=None, **args):
        """Return metadata. Read visible.rgb or visible.export(path) for the frame."""
        expected = {'start': {'current','edits'}, 'say': {'text'}, 'reply': {'edits','note'},
                    'failed': {'note'}}
        if set(args) != expected.get(op,set()):
            raise ValueError(f'invalid fields for {op}')
        if op == 'state':
            return self.state()
        if op == 'say':
            text = args['text']
            if not isinstance(text,str) or not text.strip():
                raise ValueError('expected a drawing instruction')
            self._displayed(frame)
            self.prompt, self.note = text.strip(), ''
            self.edits, self.done = [], 0
            self._issue('waiting')
        elif op == 'pause':
            if self.phase not in ('playing','ready'):
                raise Conflict('no drawing to pause')
            self._displayed(frame)
            self._issue('paused')
        elif op in ('reply','failed'):
            self._require(frame,'waiting')
            if op == 'reply':
                self._plan(**args)
            else:
                self.note = str(args['note'])
                self._issue('ready' if self.visible != self.sheet.current else 'idle',
                            (self.frame, self.visible, 0))
        elif op in ('start','demo'):
            self._require(frame,'idle')
            if op == 'demo':
                if not self.state()['demo']:
                    raise ValueError('demo needs empty 480 by 360 paper')
                self._plan([dict(op='add',top=True,**record(s)) for s in flower()])
            else:
                if args['current'] != self.sheet.token:
                    raise Conflict('stale proposal')
                self._plan(args['edits'])
        elif op == 'next':
            self._require(frame,'playing')
            self._advance()
        elif op == 'resume':
            self._require(frame,'paused')
            self._issue('playing' if self.done < len(self.edits) else 'ready')
        elif op == 'accept':
            self._require(frame,'paused','ready')
            if self.visible == self.sheet.current:
                raise Conflict('no visible edits to keep')
            if self.action_work:
                self.sheet.keep(self.visible)
            else:
                draft = self.sheet.preview(self.visible.strokes)
                if draft != self.visible:
                    raise Conflict('display differs from final replay')
                self.sheet.accept(draft)
            self._reset()
        elif op == 'discard':
            if self.phase == 'idle':
                raise Conflict('nothing to discard')
            self._displayed(frame)
            self._reset()
        elif op in ('undo','redo'):
            self._require(frame,'idle')
            getattr(self.sheet, op)()
            self._reset()
        elif op == 'reload':
            self._require(frame,self.phase)
            self._open(self.path)
            self._reset()
        else:
            raise ValueError('unknown live operation')
        return self.state()
