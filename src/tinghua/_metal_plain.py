"""Retain the FP64 reference contact and composite ordered fragments on Metal."""
from contextlib import closing
from dataclasses import dataclass
from importlib.resources import files

import numpy as np


@dataclass(frozen=True)
class Compositor:
    name: str
    backend = 'metal'

    def paint(self, paper, strokes, canvas, box):
        from .brush import _paint
        from ._metal import MetalProgram

        with closing(MetalProgram(files(__package__).joinpath('compose.metal').read_bytes(),
                                  ('compose',))) as gpu:
            dst = gpu.buffer(paper.nbytes)
            gpu.put(dst, paper)
            # Each CPU contact band contains at most 2**20 pixels. Grouping by
            # pixel once per bounded batch preserves order across intersections.
            capacity = min(1 << 20, max(4096, paper.shape[0] * paper.shape[1]))
            fragments = np.empty((capacity, 4), np.uint32)
            src = gpu.buffer(fragments.nbytes)
            used = 0

            def flush():
                nonlocal used
                if used:
                    block = fragments[:used]
                    order = block[:, 0].argsort(kind='stable')
                    gpu.put(src, block[order])
                    gpu.call('compose', used, dst, src, used)
                    used = 0

            def emit(rows, cols, alpha, color):
                nonlocal used
                if used + len(rows) > capacity:
                    flush()
                dst_rows = fragments[used:used + len(rows)]
                dst_rows[:, 0] = rows * paper.shape[1] + cols
                dst_rows[:, 1:4] = color
                dst_rows[:, 3] |= alpha[:, 0] << 16
                used += len(rows)

            for stroke in strokes:
                if stroke.opacity:
                    _paint(paper, stroke, canvas, box, emit=emit)
            flush()
            paper[:] = gpu.get(dst, paper.shape, paper.dtype)
