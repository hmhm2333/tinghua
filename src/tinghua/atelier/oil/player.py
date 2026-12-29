"""Serial playback of an already previewed oil action list."""
from ..base import _contacts, _prepare
from ..works import canvas_for
from . import _initial, _setup


def _rows(actions):
    rows = []
    for action in actions:
        row = dict(action)
        if row.pop('kind', None) != 'contact':
            raise ValueError('expected oil contact')
        rows.append(row)
    return rows


class Player:
    """Keep one GPU sheet. The caller supplies the corresponding initial image."""

    def __init__(self, actions, canvas, *, studio='wet-oil'):
        if canvas != canvas_for(studio, canvas.width, canvas.height):
            raise ValueError('expected oil canvas')
        self._canvas = canvas
        self._studio = studio
        self._index = 0
        self._fraction = 0
        self._contact = None
        self._primed = False
        rows = _rows(actions)
        self._open(rows, _initial(studio, rows))

    def _open(self, rows, initial):
        canvas = self._canvas
        setup = _setup(self._studio, initial)
        self._renderer, self._marks = _prepare(rows, canvas.width, canvas.height, setup)
        try:
            if len(self._renderer._loads) != len(self._marks):
                raise ValueError('duplicate contact')
            self._renderer.start_player(self._marks)
        except BaseException:
            self.close()
            raise

    def extend(self, actions):
        """Continue after the last displayed mark, never across a revision."""
        if self._renderer is None or self._index != len(self._marks):
            raise RuntimeError('finish playback before appending')
        rows = _rows(actions)
        if not self._marks and _initial(self._studio, rows):
            # The first contact selects legacy relief on an empty wet-oil sheet.
            self.close()
            self._open(rows, True)
            return
        loads, marks = _contacts(rows, self._canvas.width, self._canvas.height)
        if len(loads) != len(marks) or loads.keys() & self._renderer._loads.keys():
            raise ValueError('duplicate contact')
        try:
            self._renderer.add_loads(loads)
            self._renderer.check(marks)
        except BaseException:
            self.close()
            raise
        self._marks.extend(marks)

    def prime(self, count):
        """Replay the already visible strokes once without encoding display RGB."""
        if self._renderer is None or self._primed or self._index or self._fraction:
            raise RuntimeError('prime requires a fresh player')
        if type(count) is not int or not 0 <= count <= len(self._marks):
            raise ValueError('invalid prime count')
        self._primed = True
        try:
            for i in range(count):
                mark = self._marks[i]
                self._renderer.deposit(mark, self._renderer.sample(mark))
            self._index = count
        except BaseException:
            self.close()
            raise

    def advance(self, fraction=1.0):
        """Return a replacement RGB8 rectangle. Only 1 commits the current mark."""
        if self._renderer is None:
            raise RuntimeError('player is closed')
        if self._index == len(self._marks):
            raise StopIteration
        if type(fraction) not in (int, float) or not self._fraction < fraction <= 1:
            raise ValueError('fraction must increase up to 1')
        mark = self._marks[self._index]
        if fraction < 1 and 'until' in mark.params:
            raise ValueError('replay a saved prefix as one stroke')
        try:
            if self._contact is None:
                self._contact = self._renderer.sample(mark)
            patch = self._renderer.advance(mark, self._contact, fraction)
        except BaseException:
            self.close()
            raise
        if fraction == 1:
            self._index += 1
            self._contact = None
            self._fraction = 0
        else:
            self._fraction = fraction
        return patch

    def close(self):
        """Discard an unfinished stroke and release the GPU resources."""
        renderer, self._renderer = self._renderer, None
        self._contact = None
        self._marks = []
        if renderer is not None:
            renderer.close()
