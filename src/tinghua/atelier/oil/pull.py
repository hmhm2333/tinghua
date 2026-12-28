"""Wet paint and directional lighting remain on the GPU between marks."""
import numpy as np


def wet(Ground, sheet, glaze, thickness, knives):
    class Wet(Ground):
        def _start(self, loads):
            self.swatch = {
                k: np.rint(glaze.apply(np.zeros((1, 1, 3), dtype='f'), v.pigment,
                                       1., v.mode)[0, 0]*1e6).astype(int).tolist()
                for k, v in loads.items()
            }
            gpu = self._sheet._gpu
            self.oil = gpu.buffer(16*sheet._W*sheet._H)
            self.wet = gpu.buffer(self._base.nbytes)

        def draw(self, marks):
            self.remaining = len(marks)
            gpu = self._sheet._gpu
            gpu.put(self.wet, self._base)
            gpu.call('begin_sheet', sheet._W*sheet._H, self.wet, self.oil, self.wet)
            return super().draw(marks)

        def _contact(self, paint, mark):
            s = self._sheet
            gpu = s._gpu
            xy, width, pressure = sheet._contact(mark)
            if len(xy) > sheet._CAPACITY:
                raise ValueError('contact exceeds GPU capacity')
            ys, xs = sheet._bounds(xy, width)
            left, top = max(0, xs.start-11), max(0, ys.start-13)
            w, h = min(sheet._W, xs.stop+11)-left, min(sheet._H, ys.stop+13)-top
            for buf, data in zip(s._inputs, (xy, width, pressure)):
                gpu.put(buf, data)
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
            self.remaining -= 1
            if self.remaining == 0:
                paint[:] = gpu.get(self.wet, self._base.shape, np.float32)

    return Wet
