"""Run with a new output directory on a machine supporting the atelier materials.

    python examples/observe.py swatches

Each sheet shows one stroke, then two pairs at different spacings. All three
bands are trial strokes. The saved ground stays unchanged. Inspect the PNGs
alongside the measurements, particularly where the ground and paint are close.
"""
import argparse
import json
from pathlib import Path

from tinghua.handling import coverage
from tinghua.observe import observe, try_strokes
from tinghua.painting import Painting


# Material, brush, swatch color, nominal half-width, two center spacings.
PAPERS = [
    ('wet-oil', '横', '#edbe75', 2, 36, 18),
    ('graphite', 'coal', None, 10, 26, 10),
    ('ink', '扫', '#23384a', 2, 32, 14),
    ('silk', '平', '#85443b', 4, 28, 12),
]


def swatch(folder, material, brush, color, width, wide, close):
    base = Painting(material, 224, 192)
    work = base.save(folder / (material + '.th'))
    strokes = Painting(material, 224, 192)
    for y in (32, 96-wide/2, 96+wide/2, 160-close/2, 160+close/2):
        strokes.stroke(brush, color, [15, y, 209, y], width, .9, seed='sample')
    draft = try_strokes(work, strokes.actions)
    if draft.conflicts:
        raise ValueError(draft.conflicts)
    point = [[112, 96], [112, 160]]
    before = observe(work, points=point, output=folder / (material + '-ground.png'))
    after = observe(work, draft=draft, points=point, output=folder / (material + '.png'))
    single = coverage(work, draft, [48, 4, 176, 60])

    def gap(y, spacing):
        strip = coverage(work, draft, [48, y-spacing/2, 176, y+spacing/2])
        return dict(spacing=spacing, below_pixels=strip['below_pixels'], pixels=strip['pixels'])

    report = dict(material=material, brush=brush, half_width=width, single=single,
                  wide=gap(96, wide), close=gap(160, close),
                  before=before['points'], after=after['points'])
    work.reject(draft)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    folder.mkdir()
    for paper in PAPERS:
        print(json.dumps(swatch(folder, *paper), ensure_ascii=False))
