"""Playback for prepared colour stocks, graphite and two-face transfer."""
from copy import copy
from dataclasses import replace
from functools import partial

import numpy as np

from . import base, graphite, transfer
from .pigment import encode_rgb
from .works import BY_NUMBER, _runtime


def _setup(material):
    if material in ('silk', 'fine-silk'):
        from .silk.paint import setup
        return partial(setup, variant=material)
    return _runtime(material).setup


def _rows(actions):
    for action in actions:
        row = dict(action)
        kind = row.pop('kind')
        if kind == 'share':
            row['op'] = 'press'
        elif kind != 'contact':
            raise ValueError('expected a material contact')
        yield row


def stopped_path(action, canvas, recipe):
    """Sample the same visible centre line for nearby-stroke inspection."""
    rows = list(_rows([action]))
    w, h = canvas.width, canvas.height
    if recipe in (7, 20):
        mark, = graphite._prepare(rows, 960 if recipe == 7 else w, 720 if recipe == 7 else h)
        batch = base._contact(mark)
    elif recipe == 19:
        mark = transfer._plan(rows)[0][0][1]
        batch = base._contact(mark)
    else:
        _, (mark,) = base._contacts(rows, w, h, travel=True)
        sheet, glaze = base._paper(w, h)
        _setup(BY_NUMBER[recipe])(sheet, glaze)
        batch = sheet._contact(mark)
    xy, sides, _ = base.prefix(batch, mark.until)
    return (np.vstack([xy[:, :2], xy[-1, 2:]]) / 2).tolist(), float(np.abs(sides).max()) / 2


class _Colour:
    def __init__(self, canvas, material):
        self.size = canvas.width, canvas.height
        self.renderer, _ = base._prepare([], *self.size, _setup(material), travel=True)
        self.paint = self.renderer._base

    def parse(self, rows):
        loads, marks = base._contacts(rows, *self.size, travel=True)
        self.renderer._loads.update(loads)
        return marks

    def deposit(self, mark, stop, display):
        renderer = self.renderer
        if stop is not None:
            # Reuse immutable paper, GPU and scratch. Do not commit wetness or sizing.
            renderer = copy(renderer)
            sheet = renderer._sheet = copy(renderer._sheet)
            for key in ('boundary', 'wet'):
                if hasattr(sheet, key):
                    setattr(sheet, key, getattr(sheet, key).copy())
            mark = replace(mark, until=stop)
        area, patch = renderer._contact(self.paint, mark, commit=stop is None)
        if display:
            return area, encode_rgb(patch)

    def close(self):
        self.renderer.close()


class _Graphite:
    def __init__(self, canvas, rotate):
        from .graphite.sheet import Graphite, _PALETTE
        self.palette = _PALETTE
        self.rotate = rotate
        self.size = (960, 720) if rotate else (canvas.width, canvas.height)
        self.sheet = Graphite(*self.size)
        self.q = self.sheet.blank()

    def parse(self, rows):
        return graphite._prepare(rows, *self.size)

    def deposit(self, mark, stop, display):
        if stop is not None:
            mark = mark._replace(until=stop)
        area, depth = self.sheet.contact(mark)
        q = self.q[area]
        if stop is not None:
            q = q.copy()
        self.sheet.apply_tile(q, mark, np.s_[:, :], depth)
        if display:
            rgb = self.palette[self.sheet.photo(q, area)]
            if self.rotate:
                y, x = area
                width = self.q.shape[1]
                area = np.s_[width-x.stop:width-x.start, y]
                rgb = np.rot90(rgb)
            return area, rgb

    def close(self):
        self.sheet.close()


class _Faces:
    def __init__(self):
        self.sheet = transfer._sheet()
        self.history = []
        self.images = transfer._images(self.sheet)

    def parse(self, rows):
        # A press may include donor marks committed in a previous batch.
        return rows

    def deposit(self, row, stop, display):
        images = self.images
        if row.get('op') == 'press':
            actions, event = transfer._plan([*self.history, row])
            images, _ = transfer._imprint(self.sheet, actions, event)
            self.images = images
            if display:
                rgb = np.concatenate([encode_rgb(images[f]) for f in transfer._FACES], axis=1)
                result = np.s_[0:rgb.shape[0], 0:rgb.shape[1]], rgb
        else:
            face, mark, load = transfer._plan([row])[0][0]
            if stop is not None:
                mark = replace(mark, until=stop)
            raw, _, _ = transfer._sample(self.sheet, mark, None)
            (y, x), patch = transfer._paint(images[face], raw, load, commit=stop is None)
            if display:
                left = int(face == 'right') * images[face].shape[1]
                area = np.s_[y, x.start+left:x.stop+left]
                result = area, encode_rgb(patch)
        if stop is None:
            self.history.append(row)
        if display:
            return result

    def close(self):
        self.sheet.close()


class Player:
    """Only the material plan feeds validated rows and increasing fractions."""
    def __init__(self, actions, canvas, recipe):
        if recipe in (7, 20):
            self.medium = _Graphite(canvas, recipe == 7)
        elif recipe == 19:
            self.medium = _Faces()
        else:
            self.medium = _Colour(canvas, BY_NUMBER[recipe])
        self.index, self.marks = 0, []
        try:
            self.extend(actions)
        except BaseException:
            self.close()
            raise

    def extend(self, actions):
        self.marks.extend(self.medium.parse(list(_rows(actions))))

    def prime(self, count):
        for mark in self.marks[:count]:
            self.medium.deposit(mark, None, False)
        self.index = count

    def advance(self, fraction=1.):
        stop = fraction if fraction < 1 else None
        (y, x), pixels = self.medium.deposit(self.marks[self.index], stop, True)
        self.index += int(stop is None)
        h, w = pixels.shape[:2]
        return int(x.start), int(y.start), w, h, pixels.tobytes()

    def close(self):
        self.medium.close()
