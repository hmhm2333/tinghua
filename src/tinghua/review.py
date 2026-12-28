"""Read-only views of the current saved pixels, without replay or a device."""
from pathlib import Path

import numpy as np

from . import saved
from .decisions import pixel_box
from .preview import _png


def _read(path):
    path = Path(path)
    if path.suffix.lower() != '.th':
        raise ValueError('expected a saved .th work')
    return saved.raster(path)


def _window(box, canvas):
    left, top, right, bottom = pixel_box(box, canvas)
    # A centered fit can put the origin a fraction below zero through roundoff.
    left, top = max(0, left), max(0, top)
    if left >= right or top >= bottom:
        raise ValueError('window has no pixels')
    return [left, top, right, bottom]


def review(path, output, *, box=None, mirror=False, mask=None, compare=None):
    """Write a new PNG. Both half-open rectangles use the first design's coordinates.

    Keep all saved pixels (including margins) if box is omitted. Comparisons
    require equal raster sizes and design aspect ratios. Apply the same pixel
    windows to both sides and mirror each independently, keeping the original left.
    """
    output = Path(output)
    if output.suffix.lower() != '.png':
        raise ValueError('expected a .png output')
    if type(mirror) is not bool:
        raise ValueError('mirror must be a boolean')
    snapshot, canvas, rgb = _read(path)
    width, height = canvas.pixels
    crop = [0, 0, width, height] if box is None else _window(box, canvas)
    cover = None if mask is None else _window(mask, canvas)

    def panel(data):
        image = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        if cover is not None:
            x, y, u, v = cover
            image = image.copy()
            image[y:v, x:u] = 128
        x, y, u, v = crop
        view = image[y:v, x:u]
        return view[:, ::-1] if mirror else view

    result = panel(rgb)
    other_snapshot, gap = None, 0
    if compare is not None:
        other_snapshot, other, second = _read(compare)
        if (other.pixels != canvas.pixels
                or other.width * canvas.height != canvas.width * other.height):
            raise ValueError('comparison requires equal pixel dimensions and design aspect ratio')
        gap = 12
        divider = np.full((result.shape[0], gap, 3), 64, dtype=np.uint8)
        result = np.concatenate((result, divider, panel(second)), axis=1)

    pixels = [result.shape[1], result.shape[0]]
    png = _png(result.tobytes(), pixels)
    with output.open('xb') as stream:
        stream.write(png)
    return dict(readonly=True, snapshot=snapshot, compare_snapshot=other_snapshot,
                pixel_box=crop, pixel_mask=cover, mirror=mirror, gap=gap,
                pixels=pixels, output=str(output))
