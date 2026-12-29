"""Pull-driven drawing. A client advances only after showing the last frame."""
from base64 import b64encode
from copy import deepcopy
from uuid import uuid4

from .agent import _apply
from .brush import _fraction, _repaint, render
from .demo import flower
from .model import Conflict
from .preview import _png
from .sheet import Drawing, Sheet, _connect
from . import saved
from .material_plan import MaterialFrame, MaterialPlan, progress, supported


def record(s):
    return dict(**s.mark.data(), **s.load())


def _simple(row):
    return (row.get('kind', 'paint') == 'paint'
            and not row.keys() & {'show', 'panel', 'side'})


class Live:
    """Single-writer controller shared by the headless host and the local desk.

    Call from one serial dispatcher. Only accept, undo and redo write to disk.
    An async painter receives request() and replies to that exact frame.
    """
    def __init__(self, path, *, batch=1, continuous=False):
        if type(batch) is not int or batch < 1:
            raise ValueError('batch must be a positive integer')
        self.batch = batch
        self.continuous = continuous and batch == 1
        self.plan = None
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

    def close(self):
        if self.plan is not None:
            self.plan.close()
            self.plan = None
        self.patch = None

    def _reset(self):
        self.close()
        self.replaying = False
        self.visible = self.sheet.current
        # Eligibility belongs to the accepted revision. Never decode its
        # entire action history on each pull of a single stroke.
        self.plain = self.visible.canvas.paper == 'plain'
        self.material = False
        if self.action_work:
            recipe = self.sheet.work.recipe
            rows = self.visible.actions
            self.plain = self.plain and recipe in (1, 2) and all(_simple(a) for a in rows)
            from .atelier.works import BY_NUMBER
            self.material = recipe in BY_NUMBER and supported(rows)
        self.motion = None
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
        if isinstance(self.visible, MaterialFrame):
            count = self.visible.count
        elif self.action_work:
            count = sum(a['kind'] in ('paint', 'contact') for a in self.visible.actions)
        else:
            count = len(self.visible.strokes)
        return dict(frame=self.frame, current=self.sheet.token, phase=self.phase,
                    changed=self.visible != self.sheet.current,
                    count=count, done=self.done, in_stroke=self.motion is not None,
                    total=len(self.edits), canvas=self.sheet.work.canvas_info() if self.action_work else c.info(), prompt=self.prompt, note=note,
                    undo=self.sheet._head.pos > 0, redo=self.redo,
                    replaying=self.replaying,
                    replayable=self.batch == 1 and count > 0 and (self.material or self.plain),
                    demo=not count and (c.width,c.height)==(480,360)
                         and (not self.action_work or not self.visible.actions))

    def request(self, *, image_only=False):
        """An isolated snapshot for a painter. No paths, history or write authority."""
        if self.phase != 'waiting':
            raise Conflict('no pending instruction')
        if image_only:
            state = self.state()
            return dict(text=self.prompt, current=self.sheet.token, canvas=state['canvas'],
                        context='image', count=state['count'],
                        conflicts=self.visible.conflicts if self.action_work else (),
                        png=b64encode(_png(self.visible.rgb, self.visible.canvas.pixels)).decode('ascii'))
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
        plan = None
        if self.batch == 1 and self.material and supported(final.actions):
            # Apply earlier revisions together, then animate the top additions.
            prefix = len(edits)
            while (prefix and edits[prefix-1].get('op') == 'add'
                   and edits[prefix-1].get('top') is True):
                prefix -= 1
            if prefix < len(edits):
                plan = MaterialPlan(final, len(edits), prefix, self.sheet.work.state['guards'],
                               self.continuous, self.sheet.work.recipe)
                if self.plan and self.visible is self.plan.final:
                    plan.continue_from(self.plan)
        self.close()
        self.plan = plan
        self.edits, self.done, self.note = edits, 0, note
        pending = (self.frame, self.visible, 0, None) if self.phase == 'waiting' else None
        self._issue('playing', pending)

    def _plain_step(self, edit, requested):
        from .pen_motion import prefix, steps
        if self.motion is None:
            base = self.visible
            if self.action_work:
                from .actions import stroke_of
                stroke = stroke_of({k:v for k,v in edit.items() if k not in ('op','top')}, base.canvas)
            else:
                stroke = _apply(base, [edit])[-1]
            previous = None
            stages = steps(stroke, base.canvas)
        else:
            base, stroke, stages, previous = self.motion
        if requested is not None and stroke.until is not None:
            raise ValueError('a saved stop replays in one step')
        q = progress(previous, stages, requested)
        if self.action_work:
            self.visible = self.sheet.simulate(base, [edit if q == 1 else dict(edit, until=q)])
        else:
            items = base.strokes + (prefix(stroke, base.canvas, q),)
            self.visible = Drawing(items, _repaint(base.strokes, base.rgb, items, base.canvas), base.canvas)
        self.motion = (base, stroke, stages, q) if q < 1 else None

    def _advance(self, requested):
        stop = min(len(self.edits), self.done + self.batch)
        old = self.visible
        previous = (self.frame, old, self.done, self.motion)
        edit = self.edits[self.done]
        plain = (self.continuous and self.plain and _simple(edit)
                 and edit.get('op') == 'add' and edit.get('top') is True)
        if requested is not None and not (plain or (self.continuous and self.plan is not None
                                                     and self.done >= self.plan.corrections)):
            raise ValueError('fraction requires a continuous top stroke')
        self.patch = None
        if self.plan is not None:
            if self.done < self.plan.corrections:
                stop = self.plan.corrections
                self.visible = self.sheet.simulate(old, self.edits[:stop])
            else:
                try:
                    self.visible, self.motion, self.patch = self.plan.advance(old, self.done, self.motion, requested)
                except Exception:
                    self.plan.close()
                    raise
                if self.motion:
                    stop = self.done
        elif plain:
            self._plain_step(edit, requested)
            if self.motion:
                stop = self.done
        elif self.action_work:
            i=self.done
            while i<stop:
                stop=max(stop,self.linked.get(self.edits[i]['id'],0))
                i+=1
            self.visible = self.sheet.simulate(old,self.edits[self.done:stop])
        else:
            items = tuple(_apply(old, self.edits[self.done:stop]))
            self.visible = Drawing(items, _repaint(old.strokes, old.rgb, items, old.canvas), old.canvas)
        if self.replaying and stop == len(self.edits) and self.visible.rgb != self.sheet.current.rgb:
            raise Conflict('playback differs from saved work')
        self.done = stop
        self._issue('ready' if stop == len(self.edits) else 'playing', previous)

    def _displayed(self, frame):
        # At most one response may be in flight. Stop can overtake its display.
        if self.previous and frame == self.previous[0]:
            _, self.visible, self.done, self.motion = self.previous
        elif frame != self.frame:
            raise Conflict('stale display, refresh the work')

    def call(self, op, *, frame=None, **args):
        """Return metadata. Read visible.rgb or visible.export(path) for the frame."""
        expected = {'start': {'current','edits'}, 'say': {'text'}, 'reply': {'edits','note'},
                    'failed': {'note'}, 'finished': {'note'}}
        requested = _fraction(args.pop('fraction')) if op == 'next' and 'fraction' in args else None
        if set(args) != expected.get(op,set()):
            raise ValueError(f'invalid fields for {op}')
        if op == 'state':
            return self.state()
        if self.replaying and op not in ('pause','resume','next','discard','reload'):
            raise Conflict('return to the saved work before editing')
        if op == 'replay':
            self._require(frame, 'idle')
            if not self.state()['replayable']:
                raise ValueError('replay requires single steps on plain paper or a studio work')
            saved_frame = self.sheet.current
            if self.action_work:
                from .live_work import Frame
                draft = self.sheet.work.preview([])
                self.visible = Frame(b'[]', draft.rgb, self.sheet.canvas)
                self.sheet.work.reject(draft)
                rows = saved_frame.actions
                if self.material:
                    self.edits = rows
                    self.plan = MaterialPlan(saved_frame, len(rows), 0, {}, self.continuous,
                                             self.sheet.work.recipe)
                else:
                    self.linked = {}
                    self.edits = [dict(op='add', top=True, **a) for a in rows]
            else:
                c = saved_frame.canvas
                self.visible = Drawing((), render((), c), c)
                self.edits = [dict(op='add', top=True, **record(s)) for s in saved_frame.strokes]
            self.replaying = True
            self._issue('playing')
        elif op == 'say':
            text = args['text']
            if not isinstance(text,str) or not text.strip():
                raise ValueError('expected a drawing instruction')
            self._displayed(frame)
            self.close()
            self.prompt, self.note = text.strip(), ''
            self.motion = None
            self.edits, self.done = [], 0
            self._issue('waiting')
        elif op == 'observe':
            self._require(frame, 'ready')
            self.edits, self.done = [], 0
            self._issue('waiting', (frame, self.visible, 0, None))
        elif op == 'pause' and self.phase == 'waiting' and self.visible != self.sheet.current:
            self._displayed(frame)
            self._issue('ready')
        elif op == 'pause':
            if self.phase not in ('playing','ready'):
                raise Conflict('no drawing to pause')
            self._displayed(frame)
            self._issue('paused')
        elif op in ('reply','failed','finished'):
            self._require(frame,'waiting')
            if op == 'reply':
                self._plan(**args)
            else:
                self.close()
                self.note = str(args['note'])
                self._issue('ready' if self.visible != self.sheet.current else 'idle',
                            (self.frame, self.visible, 0, None))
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
            self._advance(requested)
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
