"""In-process playback and optional stroke-boundary snapshots on xuan paper."""
from dataclasses import dataclass

import numpy as np

from ...model import Canvas
from ..pigment import encode_rgb
from ..works import canvas_for


def _parse(actions, canvas, read):
    rows = []
    for action in actions:
        if type(action) is not dict or action.get('kind') != 'contact':
            raise ValueError('expected ink contact')
        rows.append({k: v for k, v in action.items() if k != 'kind'})
    return read(rows, canvas)


def _snapshot(array):
    # An immutable backing store keeps a reused checkpoint independent of both players.
    return np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, eq=False)
class Checkpoint:
    """One completed prefix, including the material clock. No device handles."""
    canvas: Canvas
    prefix: tuple
    segments: int
    steps: int
    paint: np.ndarray
    water: np.ndarray

    @property
    def count(self):
        return len(self.prefix)


class _Playback:
    """Keep one sheet. The caller owns the displayed RGB image and applies patches."""

    def __init__(self, actions, canvas):
        if canvas != canvas_for(self.material, canvas.width, canvas.height):
            raise ValueError('expected an ink canvas')
        self._canvas = canvas
        self._marks = _parse(actions, canvas, self._read)
        self._ids = {m.id for m in self._marks}
        self._fraction = 0
        self._primed = False
        self._sheet = self._open(canvas)

    def extend(self, actions):
        """Append new contacts after all existing rows have been committed."""
        if self._sheet is None or self._sheet.count != len(self._marks):
            raise RuntimeError('finish playback before appending')
        marks = _parse(actions, self._canvas, self._read)
        ids = {m.id for m in marks}
        if ids & self._ids:
            raise ValueError('duplicate mark id')
        self._marks.extend(marks)
        self._ids.update(ids)

    def prime(self, count):
        """Replay an already visible prefix once, without encoding RGB."""
        if self._sheet is None or self._primed or self._sheet.count or self._fraction:
            raise RuntimeError('prime requires a fresh player')
        if type(count) is not int or not 0 <= count <= len(self._marks):
            raise ValueError('invalid prime count')
        self._primed = True
        try:
            for i in range(count):
                self._sheet.deposit(self._marks[i])
        except BaseException:
            self.close()
            raise

    def advance(self, fraction=1.):
        """Return (left, top, width, height, RGB8 bytes). Only 1 commits a contact."""
        sheet = self._sheet
        if sheet is None:
            raise RuntimeError('player is closed')
        if sheet.count == len(self._marks):
            raise StopIteration
        if type(fraction) not in (int, float) or not self._fraction < fraction <= 1:
            raise ValueError('fraction must increase up to 1')
        mark = self._marks[sheet.count]
        if fraction < 1 and mark.until is not None:
            raise ValueError('replay a saved prefix as one stroke')
        try:
            patch = self._step(sheet, mark, fraction)
        except BaseException:
            self.close()
            raise
        self._fraction = 0 if fraction == 1 else fraction
        return patch

    def close(self):
        """Discard unfinished previews and release the GPU."""
        sheet, self._sheet = self._sheet, None
        self._marks.clear()
        self._ids.clear()
        if sheet is not None:
            sheet.close()


class Player(_Playback):
    material = 'ink'

    @staticmethod
    def _read(rows, canvas):
        from .renderer import _marks
        return _marks(rows, canvas)

    @staticmethod
    def _open(canvas):
        from .renderer import _Session
        return _Session(canvas)

    @staticmethod
    def _step(sheet, mark, fraction):
        (y, x), paint = sheet.deposit(mark, fraction)
        h, w = paint.shape[:2]
        return int(x.start), int(y.start), w, h, encode_rgb(paint).tobytes()

    def checkpoint(self):
        """Copy the committed float32 state on demand, only between contacts."""
        sheet = self._sheet
        if sheet is None:
            raise RuntimeError('player is closed')
        if self._fraction:
            raise RuntimeError('finish the current stroke before taking a checkpoint')
        return Checkpoint(self._canvas, tuple(self._marks[:sheet.count]), sheet.segments, sheet.steps,
                          _snapshot(sheet.paint), _snapshot(sheet.water))

    def restore(self, checkpoint):
        """Reset to a matching prefix, discarding any trial. Restore the display separately."""
        sheet = self._sheet
        if sheet is None:
            raise RuntimeError('player is closed')
        if (not isinstance(checkpoint, Checkpoint) or checkpoint.canvas != self._canvas
                or checkpoint.prefix != tuple(self._marks[:checkpoint.count])):
            raise ValueError('checkpoint requires the same ink canvas and completed prefix')
        sheet.paint[:] = checkpoint.paint
        sheet.water[:] = checkpoint.water
        sheet.count, sheet.segments, sheet.steps = checkpoint.count, checkpoint.segments, checkpoint.steps
        sheet.contact = None
        self._fraction = 0
        self._primed = True
