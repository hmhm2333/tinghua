"""Earlier knife recipe. Per-stroke colour, pressure and local relief on the host."""
import cv2
import numpy as np


_THICKNESS = {'膏': 6.6, '铲': 5.3, '挑': 3.35, '横': .41, '厚': .88, '折': .72}


def relief(Ground, glaze, knives, initial):
    thickness = dict(_THICKNESS, 铺=4.6, 膏=5.85) if initial else _THICKNESS

    def margin(mark):
        return 15 if mark.brush in knives else 4

    class Relief(Ground):
        def _start(self, loads):
            self.height = np.zeros(self._base.shape[:2], dtype='f')
            self.colour = self._base.copy()
            self.sun = np.array([1., .866, .62], dtype='f')
            self.swatch = {}
            self.add_loads(loads)

        def add_loads(self, loads):
            super().add_loads(loads)
            self.swatch.update({
                k: glaze.apply(np.zeros((1, 1, 3), dtype='f'), v.pigment, 1., v.mode)[0, 0]
                for k, v in loads.items()
            })

        def trial_state(self, mark):
            return margin(mark), (self.paint, self.colour, self.height)

        def _contact(self, paint, mark):
            q = self._sheet.blank()
            self._sheet.apply(q, mark)
            y, x = q.nonzero()
            if not y.size:
                return
            fill = mark.brush in knives
            halo = margin(mark)
            box = np.s_[max(0, y.min()-halo):y.max()+halo+1, max(0, x.min()-halo):x.max()+halo+1]
            m = np.asarray(q)[box].astype('f') / 65536.
            amount = -np.expm1(-m*self._loads[mark.owner].depth)
            pigment = self.colour[box]
            rgb = self.swatch[mark.owner]
            bed = self.height[box]
            press = float(np.mean(mark.p))
            if fill:
                take = np.clip(.39-.245*m, .028, .34)
                body = amount*(1-take)
                pigment += (rgb-pigment)*body[:, :, None]
                charge = (m-1.28).clip(-.78, 1.28)*amount
                pigment += rgb*charge[:, :, None]*np.array([.155, .126, .074], dtype='f')
                np.clip(pigment, 0, 1, out=pigment)
            else:
                pigment += (rgb-pigment)*amount[:, :, None]
            carried = thickness[mark.brush]*(1.28-.44*press)*np.log1p(m*1.36)
            if 'pre_wipe' in mark.params:
                bed *= 1-mark.params['pre_wipe']*amount
            if fill:
                rest = cv2.GaussianBlur(bed, (9, 9), 2.6)
                bed += amount*(.74*press*(rest-bed)-.28*bed)
            else:
                bed *= 1-.095*amount
            if 'wipe' in mark.params:
                bed *= 1-mark.params['wipe']*amount
            bed += carried

            h = cv2.GaussianBlur(bed, (5, 5), .92)
            dx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
            dy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
            inv = 1/np.sqrt(1+dx*dx+dy*dy)
            tilt = .56*dx+.74*dy
            diffuse = np.maximum(0, (.46+tilt)*inv)
            gleam = np.maximum(0, (.85+.568*tilt)*inv)**28
            light = .36+1.39*diffuse
            shine = np.maximum(0, gleam-.011)*.086
            weight = np.minimum(amount*2.6, 1.)
            if fill:
                occlusion = np.zeros_like(m)
                source = np.uint8(m > .004)
                for v, u, drop in ((2, 1, 1.1), (4, 3, 2.48), (7, 5, 4.35), (10, 7, 6.35)):
                    delta = h[:-v, :-u]-h[v:, u:]-drop
                    np.maximum(occlusion[v:, u:], delta, out=occlusion[v:, u:])
                    np.maximum(weight[v:, u:], source[:-v, :-u], out=weight[v:, u:])
                occlusion = np.minimum(occlusion*.18, .63)
                light *= 1-occlusion
                shine *= 1-occlusion
            exposed = np.minimum(1, pigment*light[:, :, None]+shine[:, :, None]*self.sun)
            wet = paint[box]
            wet += weight[:, :, None]*(exposed-wet)

    return Relief
