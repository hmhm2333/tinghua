"""Adapter for the pull-driven desk and action work. The host keeps authority."""
from dataclasses import dataclass
from . import store
from .model import Conflict
from .work import Work
from .actions import stroke_of
from .work_api import edit
from .preview import _png
from pathlib import Path


@dataclass(frozen=True)
class Frame:
    payload: bytes
    rgb: bytes
    canvas: object
    conflicts: tuple = ()

    @property
    def actions(self):
        import json
        return json.loads(self.payload)

    @property
    def strokes(self):
        return tuple(stroke_of({k:v for k,v in x.items() if k not in ('show','panel','side')},self.canvas)
                     for x in self.actions if x['kind']=='paint')

    def export(self,path):
        with Path(path).open('xb') as out:
            out.write(_png(self.rgb,self.canvas.pixels))


class DeskWork:
    def __init__(self,path):
        self._path = Path(path).resolve()
        self.work = Work.open(path)
        self._sync()

    def _sync(self):
        w = self.work
        self.current = Frame(store.encode(w.actions),w.rgb,w.canvas)
        self._head = w._head
        self.token = w.current
        self.canvas = w.canvas

    def simulate(self,frame,edits):
        trial = self.work.preview(edit(frame.actions,edits))
        return Frame(store.encode(trial.actions),trial.rgb,self.canvas,trial.conflicts)

    def keep(self,frame):
        trial = self.work.preview(frame.actions)
        if trial.rgb!=frame.rgb or frame.conflicts or trial.conflicts:
            raise Conflict('unresolved preview or changed display')
        self.work.accept(trial)
        self._sync()

    def undo(self):
        self.work.undo()
        self._sync()

    def redo(self):
        self.work.redo()
        self._sync()
