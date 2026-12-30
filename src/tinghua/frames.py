"""Render complete Tinghua source frames. The caller keeps the editable draw(i) program."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from . import brush
from .actions import evaluate
from .model import Canvas
from .painting import Painting
from .preview import _png
from .store import encode


def _frame(scene):
    if isinstance(scene, Painting):
        canvas = scene.canvas
        rows = scene.actions
        source = encode([scene.recipe, asdict(canvas), rows])
        rgb, _, issues = evaluate(rows, canvas, scene.recipe, 0)
        if issues:
            raise ValueError(issues)
    elif (isinstance(scene, tuple) and len(scene) == 2 and
          isinstance(scene[0], Canvas) and scene[0].paper == 'plain'):
        canvas, strokes = scene
        rows = tuple(strokes)
        if not all(isinstance(s, brush.Stroke) for s in rows):
            raise TypeError('Expected a sequence of Tinghua strokes')
        source = encode(['plain', asdict(canvas), [asdict(s) for s in rows]])
        rgb = brush.render(rows, canvas)
    else:
        raise TypeError('Return a Tinghua Painting or (plain Canvas, strokes) for each frame')
    return canvas.pixels, len(rows), sha256(source).hexdigest(), rgb


def redraw(folder, count, draw, *, verify=False):
    """Write new frames or independently re-evaluate and check every source and PNG."""
    if type(count) is not int or count < 1:
        raise ValueError('Expected a positive frame count')
    folder = Path(folder)
    log = folder / 'frames.tsv'
    header = 'frame\tactions\tsource_sha256\trgb_sha256'
    if verify:
        records = log.read_text(encoding='utf8').splitlines()
        if len(records) != count + 1 or len(list(folder.glob('*.png'))) != count:
            raise ValueError('Frame count mismatch')
        if records[0] != header:
            raise ValueError('Invalid frame log header')
    else:
        folder.mkdir(parents=True, exist_ok=False)
        records = [header]
    for i in range(count):
        size, n, source, rgb = _frame(draw(i))
        if i == 0:
            first = size
        if size != first:
            raise ValueError(f'Frame {i} changed raster dimensions')
        row = f'{i}\t{n}\t{source}\t{sha256(rgb).hexdigest()}'
        path = folder / f'{i:06d}.png'
        png = _png(rgb, size)
        if verify:
            if records[i + 1] != row or path.read_bytes() != png:
                raise ValueError(f'Frame {i} source or output changed')
        else:
            with path.open('xb') as output:
                output.write(png)
            records.append(row)
    if not verify:
        with log.open('x', encoding='utf8', newline='\n') as f:
            f.write('\n'.join(records) + '\n')
    return log
