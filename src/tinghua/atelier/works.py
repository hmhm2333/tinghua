"""Explicit physical media and versioned replay. No studio code or paths are read from a work."""
import importlib
import sys
from ..platform_backend import require_atelier, use_metal
from ..model import Canvas, name

# Recipe, physical family (for Canvas), original design and runtime module.
# Projection and sampling are part of the original recipe.
STUDIOS = {
    'ink': (6, 'xuan', 1920, 1080, 'ink'),
    'wash-ink': (21, 'xuan', 640, 360, 'wash'),
    'graphite': (20, 'graphite', 720, 960, 'graphite'),
    'wax': (8, 'plain', 1600, 900, 'wax'),
    'pastel': (9, 'plain', 1600, 900, 'pastel'),
    'ornament': (10, 'plain', 1920, 1080, 'ornament'),
    'plane': (11, 'plain', 1920, 1080, 'plane'),
    'dots': (12, 'plain', 1280, 720, 'dots'),
    'script': (13, 'xuan', 1920, 1080, 'script'),
    'fine-silk': (14, 'xuan', 2560, 1440, 'silk'),
    'silk': (15, 'xuan', 2560, 1440, 'silk'),
    'impasto': (16, 'oil', 1600, 900, 'oil'),
    'wet-oil': (17, 'oil', 1600, 900, 'oil'),
    'relief-oil': (18, 'oil', 1600, 900, 'oil'),
    'transfer': (19, 'plain', 960, 360, 'transfer'),
}
BY_NUMBER = {v[0]: k for k, v in STUDIOS.items()}


# Recipe 7 accepts paths on a landscape sheet and stores a rotated raster.
# It remains readable but is never selected for new paintings.
BY_NUMBER[7] = 'graphite'


def canvas_for(studio, width=None, height=None):
    if studio not in STUDIOS:
        raise ValueError('unknown painting material')
    _, paper, w, h, _ = STUDIOS[studio]
    if width is None and height is None:
        width, height = w, h
    if studio == 'transfer' and (width, height) != (w, h):
        raise ValueError('transfer requires a pair of 480 by 360 faces')
    if any(type(n) is not int or n < 64 for n in (width, height)):
        raise ValueError('design dimensions must be integers of at least 64')
    return Canvas(width, height, paper=paper)


def _runtime(studio):
    require_atelier()
    return importlib.import_module('.' + STUDIOS[studio][-1], __package__)


def describe(studio, canvas, recipe):
    return dict(studio=studio, recipe=recipe, design=[canvas.width, canvas.height],
                pixels=list(canvas.pixels), source_design=[960,720] if recipe == 7
                else [canvas.width,canvas.height], rotation=90 if recipe == 7 else 0,
                operation='contact', required_device=(
                    'macOS Metal (experimental) or OpenCL GPU' if sys.platform == 'darwin'
                    else 'Windows NVIDIA OpenCL'))


def evaluate(actions, canvas, recipe):
    studio = BY_NUMBER[recipe]
    expected = canvas_for(studio) if recipe == 7 else canvas_for(studio, canvas.width, canvas.height)
    if canvas != expected:
        raise ValueError('material requires its own stock and double sampling')
    stream = []
    for a in actions:
        if a.get('kind') != 'contact' and not (studio == 'transfer' and a.get('kind') == 'share'):
            raise ValueError('expected a contact in this studio')
        name(a.get('owner'))
        if 'seed' in a:
            name(a['seed'])
        data = a.copy()
        if data.pop('kind') == 'share':
            data['op'] = 'press'
        elif 'op' in data:
            raise ValueError('unexpected operation in contact')
        stream.append(data)
    try:
        module = _runtime(studio)
        size = dict(width=canvas.width, height=canvas.height)
        if STUDIOS[studio][-1] in ('oil', 'silk'):
            rgb, info = module.render(stream, studio, **size)
        elif recipe == 20:
            rgb, info = module.render(stream, rotate=False, **size)
        elif recipe in (7, 19):
            rgb, info = module.render(stream)
        else:
            rgb, info = module.render(stream, **size)
    except ImportError as exc:
        raise RuntimeError(f'optional studio dependency unavailable: {exc}') from exc
    if tuple(info['pixels']) != canvas.pixels or len(rgb) != 3*canvas.pixels[0]*canvas.pixels[1]:
        raise ValueError('unexpected historical output size')
    return rgb, {**info, **describe(studio, canvas, recipe), 'backend':'mixed','contact':'gpu',
                 'api': 'Metal' if use_metal() else 'OpenCL'}, []
