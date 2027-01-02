"""Fibre-directed wet contacts. Stock holds colour and moisture for one sheet."""
from contextlib import closing

import numpy as np

from ...platform_backend import use_metal
from ..ink.player import _Playback
from ..pigment import _flat, encode_rgb
from ..works import canvas_for
from .stock import Stock


_WATER = dict(泼=1., 破=.9, 扫=.55, 点=.34, 写=.22, 勾=0., 枯=0., 擦=0., 渴=0.)


def _read(rows, canvas):
    from ..ink.renderer import _marks
    marks = _marks(rows, canvas)
    for row, mark in zip(rows, marks):
        if mark.brush == '运':
            raise ValueError('运 requires the ink sheet')
        if 'settle' in row.get('params', {}) or mark.mode != 'opaque':
            raise ValueError('wash-ink requires opaque colour and does not support settle')
    return marks


class _Sheet:
    def __init__(self, canvas):
        self.pixels = canvas.pixels
        self.stock = Stock(*self.pixels)
        self.count = self.segments = 0
        self.contact = None

    def close(self):
        self.stock.close()

    def deposit(self, mark, fraction=1.):
        if self.contact is None:
            from ..ink.renderer import _Contact
            self.contact = _Contact(mark)
        batch = self.contact.prefix(mark.until or fraction)
        # This stock deposits a ticket of display colour, unlike the linear ink sheet.
        colour = _flat(np.asarray(mark.pigment.k), np.asarray(mark.pigment.s), mark.mode)
        rgb = int.from_bytes(encode_rgb(colour).tobytes(), 'big')
        water = _WATER[mark.brush] if mark.water is None else mark.water
        self.stock.paint(*batch, rgb, mark.depth, water, commit=fraction == 1)
        if fraction == 1:
            self.contact = None
            self.count += 1
            self.segments += len(batch[0])


class Player(_Playback):
    material = 'wash-ink'
    _read = staticmethod(_read)
    _open = _Sheet

    @staticmethod
    def _step(sheet, mark, fraction):
        sheet.deposit(mark, fraction)
        return 0, 0, *sheet.pixels, sheet.stock.rgb()


def render(rows, *, width=640, height=360):
    canvas = canvas_for('wash-ink', width, height)
    marks = _read(rows, canvas)
    with closing(_Sheet(canvas)) as sheet:
        for mark in marks:
            sheet.deposit(mark)
        return sheet.stock.rgb(), dict(api='Metal' if use_metal() else 'OpenCL', device=sheet.stock.device,
                                       pixels=list(sheet.pixels), count=sheet.count,
                                       segments=sheet.segments)
