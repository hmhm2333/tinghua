"""Compose a material painting with ordinary Python. No subject or step plan."""
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from .actions import evaluate
from .atelier.pigment import Pigment, decode_rgb
from .atelier.works import STUDIOS, canvas_for
from .model import curve, name
from .preview import _png
from .work import Work


@lru_cache(maxsize=256)
def pigment(color):
    """Convert an sRGB swatch to unit scattering and matching opaque reflectance."""
    if not isinstance(color, str) or not re.fullmatch('#[0-9A-Fa-f]{6}', color):
        raise ValueError('expected #rrggbb or a Pigment')
    rgb = decode_rgb(np.frombuffer(bytes.fromhex(color[1:]), np.uint8))
    # A black channel has infinite K/S. Zero scattering gives exact zero
    # reflectance while retaining finite coefficients for a translucent film.
    s = (rgb > 0).astype(float)
    k = np.divide((1-rgb)**2, 2*rgb, out=np.full(3, 2048.), where=rgb > 0)
    return Pigment(k, s)


class Painting:
    """New blank sheet. The author controls the ordered, editable actions."""
    def __init__(self, material, width=None, height=None):
        self.canvas = canvas_for(material, width, height)
        self.material = material
        self.recipe = STUDIOS[material][0]
        self.actions = []

    def stroke(self, brush, color, xy, w, p, *, depth=1., mode='opaque',
               id=None, owner='hand', seed=None, pen='ink', **options):
        """Append one stroke and return its id. Width is a half width."""
        key = name(f's{len(self.actions)+1}' if id is None else id)
        is_graphite = self.material == 'graphite'
        is_transfer = self.material == 'transfer'
        if (is_transfer or is_graphite) and pen != 'ink':
            raise ValueError('choose the pen using brush on this material')
        w = curve(w, .1, 14, "material half-width")
        mark = self.canvas.mark(key, owner, xy, w, p,
                                brush if is_transfer or is_graphite else pen)
        row = dict(kind='contact', seed=name(key if seed is None else seed),
                   **asdict(mark))
        if (is_transfer or is_graphite) and 'until' in options:
            row['params'] = {'until': options.pop('until')}
        if is_graphite:
            if color is not None or options or depth != 1. or mode != 'opaque':
                raise ValueError('graphite takes color=None and no paint load')
        else:
            paint = color if isinstance(color, Pigment) else pigment(color)
            row['load'] = dict(pigment=asdict(paint), depth=depth, mode=mode)
            if is_transfer:
                if set(options) != {'face'}:
                    raise ValueError('provide face for a transfer stroke')
                row.update(options)
            else:
                row['brush'] = name(brush)
                if options:
                    row['params'] = deepcopy(options)
        self.actions.append(row)
        return key

    def press(self, donor, strokes, ratio, *, owner='hand', id=None):
        """Share wet contacts from one registered face with its opposite."""
        if self.material != 'transfer' or donor not in ('left', 'right'):
            raise ValueError('press requires a transfer sheet and a donor face')
        key = name(f's{len(self.actions)+1}' if id is None else id)
        self.actions.append(dict(kind='share', id=key, owner=name(owner),
                                 donor=donor, target='right' if donor=='left' else 'left',
                                 strokes=list(strokes), ratio=ratio))
        return key

    def preview(self, png):
        """Render the current actions to a new file without changing any work."""
        rgb, info, issues = evaluate(self.actions, self.canvas, self.recipe, 0)
        if issues:
            raise ValueError('; '.join(issues))
        with Path(png).open('xb') as output:
            output.write(_png(rgb, self.canvas.pixels))
        return info

    def save(self, path, *, intent=''):
        """Create a new work. For revisions use Work.preview and Work.accept."""
        return Work.create(path, canvas=self.canvas, recipe=self.recipe,
                           actions=self.actions, intent=intent)
