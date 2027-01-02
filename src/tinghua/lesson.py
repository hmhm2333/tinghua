"""Hand off a single observation, optionally with original works and local brush code."""
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory


TECHNIQUES = ('passes', 'pace', 'continuity', 'xieyi')


def _originals(topic, root):
    manifest = files('tinghua').joinpath('guides', 'originals.sha256').read_text('utf8')
    result = {}
    for line in manifest.splitlines():
        digest, name = line.split('  ')
        group, leaf = name.split('/')
        if group != topic:
            continue
        data = (Path(root) / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'originals pack mismatch: {name}')
        result['originals/' + leaf] = data
    if not result:
        raise ValueError(f'no reviewed originals for {topic}')
    return result


def _code(topic):
    from inspect import getsource
    from .studies.palettes import oil, vuillard, vangogh

    # Reuse abstract exercises with the actual source of their shared tools.
    if topic in ('vangogh', 'vuillard'):
        if topic == 'vangogh':
            parts = ['from tinghua.painting import Painting', oil.sweep, oil.turn, oil.ridge]
            build = vangogh.swatch
        else:
            parts = ['from math import atan2, pi\nfrom tinghua.painting import Painting',
                     vuillard.field, vuillard.drag, vuillard.fragment]
            build = vuillard.swatch
        parts.append(getsource(build).replace('def swatch(', 'def build(', 1))
        return '\n\n'.join(s if isinstance(s, str) else getsource(s) for s in parts)
    return files('tinghua').joinpath('studies', 'lessons', topic + '.py').read_text('utf8')


def export(topic, destination, references=None, code=False):
    """Never open a painting or execute a lesson while preparing the handoff."""
    from .studies.lessons import READINGS

    if topic not in READINGS and topic not in TECHNIQUES:
        raise ValueError('choose a lesson from tinghua guide practice')
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'choose a new folder: {destination}')
    payload = _originals(topic, references) if references is not None else {}
    if topic in TECHNIQUES:
        text = files('tinghua').joinpath('guides', topic.upper() + '.md').read_text('utf8')
    else:
        text = READINGS[topic]
    reading = text.strip() + '\n\n'
    if references is not None:
        reading += '原作见 originals/SOURCES.md。观察原作里一处选择，另起构图，不描摹、取样或拼接原作。\n'
    else:
        reading += '本次未附人类原作。\n'
    if code:
        payload['gestures.py'] = _code(topic).encode('utf8')
        reading += ('gestures.py 是可改的局部笔迹。可选用、改写或自行落笔。需要试笔时，'
                    '在本目录从 Python 调用 `from gestures import build`，用 '
                    '`build().preview("trial.png")` 在独立试纸上看效果。\n')
    payload['README.md'] = reading.encode('utf8')
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / 'lesson'
        stage.mkdir()
        for name, data in payload.items():
            path = stage / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        stage.rename(destination)
    return dict(topic=topic, output=str(destination), files=sorted(payload))
