"""Flat hog brush, GPU wet knife and the earlier CPU-lit knife."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tinghua.atelier import opencl
from tinghua.atelier.base import run
from ..pigment import encode_rgb
from .pull import _prefix

_FLAT = {'横': 7, '厚': 2, '折': 1}
_KNIFE = {'铺': 9, '膏': 5, '铲': 2, '挑': 1}
_PULL = {'铺': 4.35, '膏': 5.9, '铲': 5.2, '挑': 3.48, '横': .65, '厚': 1.1, '折': .74}
_TINT = {'impasto': '1e325a', 'wet-oil': '102d32', 'relief-oil': '102d32'}


def _install(sheet, glaze, variant, initial):
    tint = np.frombuffer(bytes.fromhex(_TINT[variant]), np.uint8)
    glaze._PALETTE = np.clip(tint[None, :] + (np.arange(256)[:, None] - 233)*.84,
                             0, 255).round().astype('uint8')
    fibres = sheet._fibres

    def grain(base):
        h, b = fibres(base)
        y, x = np.ogrid[:h.shape[0], :h.shape[1]]
        thread = (.28*np.sin(x*1.57+.4*h) + .25*np.sin(y*1.36-.24*h)).astype('f')
        return .77*h+thread, 233+(b-233)*.8+thread*4

    class Hog(opencl.OpenCL):
        def __init__(self, width, height, lanes=32):
            self.lanes = lanes
            head = f"#define W {width}\n#define H {height}\n#define FIBRE 1\n#define LANES {lanes}\n"
            code = Path(opencl.__file__).with_name('grain.cl').read_bytes()
            pos = code.index(b'if (tool==14)')
            here = Path(__file__).parent
            extra = (here/'flat.cl').read_bytes()
            if variant != 'impasto':
                extra = (here/'knife.cl').read_bytes() + extra
            source = head.encode() + code[:pos] + extra + code[pos:]
            kernels = ('stock', 'empty', 'deposit')
            if variant == 'wet-oil' and not initial:
                source += b'\n' + (here/'wet.cl').read_bytes()
                kernels += ('begin_sheet', 'carry', 'raking', 'save_region', 'read_region')
            opencl.Program.__init__(self, source, kernels)

    native = sheet._contact

    def touch(mark):
        k, params = mark.brush, mark.params
        if k not in _FLAT and (variant == 'impasto' or k not in _KNIFE
                               or (variant == 'relief-oil' and k == '铺')):
            raise ValueError('unknown brush for this oil variant')
        if params.get('smooth', False):
            a = np.array(mark.xy).reshape(-1, 2)
            d = sheet._travel(a)
            u = np.linspace(0, 1, max(12, 7*len(a), int(np.ceil(d[-1]/1.6))))
            xy = sheet._pairs(sheet._path(a, d)(u)*2)
            width = sheet._curve(mark.w, u)
            w = sheet._pairs(np.c_[width, width]*2)
            p = np.zeros_like(w)
            p[:, :2] = sheet._pairs(np.clip(sheet._curve(mark.p, u), .015, 1))
        else:
            xy, w, p = native(mark)
            w, p = w.copy(), p.copy()
        p[:, 3] = 1+np.cumsum(np.hypot(xy[:, 2]-xy[:, 0], xy[:, 3]-xy[:, 1]))
        if k in _FLAT:
            p[:, 2] = 16
            w *= _FLAT[k]
            if k in ('折', '厚'):
                w[:, ::2] *= 1.23
                w[:, 1::2] *= .77
        else:
            p[:, 2] = 17
            w *= _KNIFE[k]
            w[:, ::2] *= .83
            w[:, 1::2] *= 1.11
        return xy, w, p

    sheet._fibres, sheet.OpenCL, sheet._contact = grain, Hog, touch


def _surface(sheet, renderer):
    """Clear and search only the last deposit rectangle on each call."""
    class Paper(np.ndarray):
        def nonzero(self):
            y, x = self.area
            r, c = np.asarray(self)[self.area].nonzero()
            return r+y.start, c+x.start

    pad = renderer._sheet.blank().view(Paper)
    pad.area = np.s_[0:0, 0:0]
    bounds = sheet._bounds

    def track(xy, sides):
        pad.area = bounds(xy, sides)
        return pad.area

    def blank():
        pad[pad.area] = 0
        return pad

    sheet._bounds = track
    renderer._sheet.blank = blank


def _initial(variant, rows):
    return variant == 'wet-oil' and any(
        isinstance(row.get('params'), dict) and row['params'].get('relief') is True
        for row in rows)


def _setup(variant, initial=False):
    if variant not in _TINT:
        raise ValueError('unknown oil variant')
    allowed = {'impasto': {'until'}, 'wet-oil': {'smooth', 'wipe', 'thickness', 'until'},
               'relief-oil': {'wipe', 'until'}}[variant]

    if initial:
        allowed = {'smooth', 'relief', 'pre_wipe', 'wipe', 'until'}

    def setup(sheet, glaze):
        _install(sheet, glaze, variant, initial)
        touch, bounds = sheet._contact, sheet._bounds

        def sampled(mark):
            contact = touch(mark)
            if len(contact[0]) > sheet._CAPACITY:
                raise ValueError('contact exceeds GPU capacity')
            return _prefix(contact, mark.params.get('until', 1))

        sheet._contact = sampled

        class Ground(glaze.ColourRenderer):
            sample = staticmethod(sampled)

            def __init__(self, loads):
                super().__init__(loads)
                try:
                    if variant != 'wet-oil' or initial:
                        _surface(sheet, self)
                    self._start(loads)
                except BaseException:
                    self.close()
                    raise

            def _start(self, loads):
                pass

            def add_loads(self, loads):
                self._loads.update(loads)

            def check(self, marks):
                for m in marks:
                    if self._loads[m.owner].mode != 'opaque' or m.pen != 'ink':
                        raise ValueError('expected opaque oil and ink contact')
                    p = m.params
                    if (p.keys() - allowed or type(p.get('smooth', False)) is not bool
                            or ('until' in p and (type(p['until']) is not float
                                                  or not 0 < p['until'] < 1))
                            or p.get('relief', False) is not initial
                            or type(p.get('pre_wipe', 0)) not in (float, int)
                            or not 0 <= p.get('pre_wipe', 0) <= 1
                            or type(p.get('wipe', 0)) not in (float, int)
                            or not 0 <= p.get('wipe', 0) <= 1
                            or type(p.get('thickness', 1)) not in (float, int)
                            or not 0 < p.get('thickness', 1) <= 2147483):
                        raise ValueError('invalid oil parameters')

            def draw(self, marks):
                self.check(marks)
                return super().draw(marks)

            def start_player(self, marks):
                self.check(marks)
                self.paint = self._base.copy()
                # Graphite.apply normally samples on demand. The player already
                # sampled this stroke, and passes just its travelled segments.
                sheet._contact = lambda mark: mark.contact

            def deposit(self, mark, contact):
                self._contact(self.paint, SimpleNamespace(**vars(mark), contact=contact))

            def trial_state(self, mark):
                return 0, (self.paint,)

            def advance(self, mark, contact, fraction):
                contact = _prefix(contact, fraction)
                # Use the untracked bounds: blank() still needs the previous
                # scratch rectangle. Include the knife's projected shadow.
                y, x = bounds(*contact[:2])
                halo, layers = self.trial_state(mark)
                left, top = max(0, int(x.start)-halo), max(0, int(y.start)-halo)
                box = np.s_[top:y.stop+halo, left:x.stop+halo]
                saved = [layer[box].copy() for layer in layers] if fraction < 1 else []
                try:
                    self.deposit(mark, contact)
                    rgb = encode_rgb(self.paint[box])
                    h, w = rgb.shape[:2]
                    return left, top, w, h, rgb.tobytes()
                finally:
                    for layer, before in zip(layers, saved):
                        layer[box] = before

        if variant == 'impasto':
            return Ground
        if variant == 'wet-oil' and not initial:
            from .pull import wet
            return wet(Ground, sheet, glaze, _PULL, _KNIFE)
        from .bridge import relief
        return relief(Ground, glaze, _KNIFE, initial)
    return setup


def render(rows, variant, *, width=1600, height=900):
    rows = list(rows)
    initial = _initial(variant, rows)
    if type(width) is not int or type(height) is not int or min(width, height) < 64:
        raise ValueError("design width and height must be integers of at least 64")
    return run(rows, width, height, _setup(variant, initial))
