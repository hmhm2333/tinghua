"""Display a validated material prefix without evaluating its history per frame."""
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .decisions import decide
from .model import Conflict
from .preview import _png


def supported(actions):
    return all(a['kind'] in ('contact', 'share') for a in actions)


def _stages(action, canvas):
    """Small dabs take one pull. Longer gestures travel in design order."""
    if action['kind'] == 'share' or 'until' in action.get('params', {}):
        return 1
    xy = action['xy']
    length = sum(math.hypot(xy[i]-xy[i-2], xy[i+1]-xy[i-1])
                 for i in range(2, len(xy), 2))
    return max(1, math.ceil(length * canvas.transform[2] / 22))


def progress(previous, stages, requested):
    """An explicit stop is absolute. Automatic pulls rejoin the distance grid."""
    previous = previous or 0.
    if requested is not None:
        if requested <= previous:
            raise ValueError('fraction must advance the current stroke')
        return requested
    return min(1., (math.floor(previous * stages + 1e-9) + 1) / stages)


@dataclass(frozen=True, eq=False)
class MaterialFrame:
    # A view into a private, never mutated plan. Materialize only on observation.
    _plan: list
    count: int
    until: float
    rgb: bytes
    canvas: object
    conflicts: tuple = ()
    strokes = ()

    @property
    def actions(self):
        actions = deepcopy(self._plan[:self.count])
        if self.until < 1:
            actions[-1].setdefault('params', {})['until'] = self.until
        return actions

    def export(self, path):
        with Path(path).open('xb') as out:
            out.write(_png(self.rgb, self.canvas.pixels))


def _changed(before, after, left, top):
    """The GPU bounds include earlier segments. Send only changed pixels."""
    h, w, _ = after.shape
    if h*w > 4096:
        diff = np.bitwise_xor(before, after)
        ys = np.flatnonzero(diff.any(axis=(1, 2)))
        if not ys.size:
            return left, top, 1, 1, after[0, 0].tobytes()
        xs = np.flatnonzero(diff.any(axis=(0, 2)))
        x, y = int(xs[0]), int(ys[0])
        left += x
        top += y
        after = after[y:ys[-1]+1, x:xs[-1]+1]
        h, w = after.shape[:2]
    return left, top, w, h, after.tobytes()


class MaterialPlan:
    """Handle a leading correction and an ordered tail of new contacts.

    One GPU session per proposed batch. On an overtaken display, rebuild from
    the last acknowledged prefix. The device never owns the user's revision.
    """
    def __init__(self, final, total, corrections, guards, continuous, recipe):
        self.recipe = recipe
        self.final = final
        self.rows = final.actions
        self.base = len(self.rows) - total + corrections
        self.corrections = corrections
        self.guards = guards
        self.continuous = continuous
        self.player = self.cursor = None

    def close(self):
        if self.player is not None:
            self.player.close()
            self.player = self.cursor = None

    def continue_from(self, previous):
        """Transfer one completed GPU sheet after a pure append."""
        if not self.corrections and previous.cursor == (self.base, None):
            previous.player.extend(self.rows[self.base:])
            self.player, self.cursor = previous.player, previous.cursor
            previous.player = previous.cursor = None

    def advance(self, old, done, motion, requested):
        if self.recipe == 6:
            from .atelier.ink.player import Player
        elif self.recipe == 21:
            from .atelier.wash import Player
        elif self.recipe in (16, 17, 18):
            from .atelier.oil.player import Player
        else:
            from .atelier.travel import Player
        i = self.base + done - self.corrections
        if requested is not None and self.rows[i]['kind'] == 'share':
            raise ValueError('press is an atomic transfer')
        stages = _stages(self.rows[i], old.canvas) if self.continuous else 1
        if requested is not None and 'until' in self.rows[i].get('params', {}):
            raise ValueError('a saved stop replays in one step')
        fraction = progress(motion, stages, requested)
        # A pause may have restored the frame before an in-flight response.
        if self.cursor != (i, motion):
            self.close()
            if self.recipe in (6, 21):
                self.player = Player(self.rows, old.canvas)
            elif self.recipe in (16, 17, 18):
                from .atelier.works import BY_NUMBER
                self.player = Player(self.rows, old.canvas, studio=BY_NUMBER[self.recipe])
            else:
                self.player = Player(self.rows, old.canvas, self.recipe)
            self.player.prime(i)
        left, top, w, h, rgb = self.player.advance(fraction)
        width, height = old.canvas.pixels
        image = np.frombuffer(old.rgb, np.uint8).reshape(height, width, 3).copy()
        region = image[top:top+h, left:left+w]
        pixels = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
        patch = _changed(region, pixels, left, top)
        region[:] = pixels
        result = image.tobytes()
        motion = fraction if fraction < 1 else None
        self.cursor = (i if motion else i+1, motion)
        if not motion and i+1 == len(self.rows):
            if result != self.final.rgb:
                raise Conflict('material playback differs from verified proposal')
            frame = self.final
        else:
            frame = MaterialFrame(self.rows, i+1, fraction, result, old.canvas)
            if self.guards:
                _, conflicts = decide(self.guards, frame.actions, result, old.canvas,
                                      protect={}, once=(), update=(), release=())
                frame = MaterialFrame(self.rows, i+1, fraction, result, old.canvas, tuple(conflicts))
        return frame, motion, patch
