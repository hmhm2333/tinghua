"""Wet paint and directional lighting remain on the GPU between marks."""
import numpy as np
from ..pigment import encode_rgb


def _srgb_thresholds():
    """First float32 input for each nonzero byte, using the cold renderer as oracle."""
    # Nonnegative IEEE float bit patterns are ordered just like the values.
    codes = np.arange(1, 256)
    lo = np.zeros(255, dtype=np.uint32)
    hi = np.full_like(lo, np.float32(1).view(np.uint32))
    while np.any(hi - lo > 1):
        mid = (lo + hi) // 2
        encoded = encode_rgb(mid.view(np.float32).reshape(-1, 3)).ravel()
        lower = encoded < codes
        lo = np.where(lower, mid, lo)
        hi = np.where(lower, hi, mid)
    return hi.view(np.float32)


def _prefix(contact, fraction):
    """Keep whole segments up to the travelled distance, at least the first dab."""
    if fraction == 1:
        return contact
    # Oil stores cumulative travel + 1 in the fourth pressure component.
    ends = contact[2][:, 3]
    limit = 1 + (float(ends[-1]) - 1) * fraction
    count = max(1, ends.searchsorted(limit, side='right'))
    return tuple(a[:count] for a in contact)


def wet(Ground, sheet, glaze, thickness, knives):
    class Wet(Ground):
        def add_loads(self, loads):
            self._loads.update(loads)
            self.swatch.update({
                k: np.rint(glaze.apply(np.zeros((1, 1, 3), dtype='f'), v.pigment,
                                       1., v.mode)[0, 0]*1e6).astype(int).tolist()
                for k, v in loads.items()
            })

        def _start(self, loads):
            self.swatch = {}
            self.add_loads(loads)
            gpu = self._sheet._gpu
            self.oil = gpu.buffer(16*sheet._W*sheet._H)
            self.wet = gpu.buffer(self._base.nbytes)

        def begin(self):
            gpu = self._sheet._gpu
            gpu.put(self.wet, self._base)
            gpu.call('begin_sheet', sheet._W*sheet._H, self.wet, self.oil)

        def draw(self, marks):
            self.check(marks)
            self.begin()
            for mark in marks:
                self.deposit(mark, self.sample(mark))
            paint = self._sheet._gpu.get(self.wet, self._base.shape, np.float32)
            return encode_rgb(paint).tobytes()

        def deposit(self, mark, contact, *, display=False, trial=False):
            s = self._sheet
            gpu = s._gpu
            xy, width, _ = contact
            ys, xs = sheet._bounds(xy, width)
            left, top = max(0, int(xs.start)-11), max(0, int(ys.start)-13)
            w, h = min(sheet._W, int(xs.stop)+11)-left, min(sheet._H, int(ys.stop)+13)-top
            for buf, data in zip(s._inputs, contact):
                gpu.put(buf, data)
            if trial:
                gpu.call('save_region', w*h, self.oil, self.wet, self.before, self.saved_wet,
                         left, top, w)
            gpu.call('empty', w*h, s._scratch)
            gpu.call('deposit', len(xy), s._scratch, s._tooth, *s._inputs, 0, left, top, w, h)
            fill = int(mark.brush in knives)
            layer = mark.params.get('thickness', thickness[mark.brush])
            wipe = mark.params.get('wipe', .37 if fill else .135)
            load = self._loads[mark.owner]
            gpu.call('carry', w*h, s._scratch, self.oil, left, top, w,
                     *self.swatch[mark.owner], round(load.depth*10000), round(1000*layer),
                     round(float(np.mean(mark.p))*10000), fill, round(wipe*10000))
            gpu.call('raking', w*h, s._scratch, self.oil, self.wet, left, top, w, fill)
            if display:
                return left, top, w, h, self.read_region(left, top, w, h, trial)

        def read_region(self, left, top, w, h, trial):
            # After raking the 4-byte deposit buffer is free for packed RGB8.
            gpu = self._sheet._gpu
            out = self._sheet._scratch
            # Metal requires distinct bindings even for unused restore slots.
            backups = (self.before, self.saved_wet) if trial else self._sheet._inputs[:2]
            gpu.call('read_region', w*h, self.oil, self.wet, *backups,
                     self.thresholds, out, left, top, w, int(trial))
            return gpu.get(out, (h, w, 3), np.uint8).tobytes()

        def start_player(self, marks):
            self.check(marks)
            self.begin()
            gpu = self._sheet._gpu
            thresholds = _srgb_thresholds()
            self.thresholds = gpu.buffer(thresholds.nbytes)
            gpu.put(self.thresholds, thresholds)
            self.before = None

        def advance(self, mark, contact, fraction):
            trial = fraction < 1
            if trial and self.before is None:
                self.before = self._sheet._gpu.buffer(16*sheet._W*sheet._H)
                self.saved_wet = self._sheet._gpu.buffer(self._base.nbytes)
            return self.deposit(mark, _prefix(contact, fraction), display=True, trial=trial)

    return Wet
