"""Opt-in extraction of a self-contained sequence to a new, local data file."""
from pathlib import Path
import json

from . import store
from .model import name
from .actions import evaluate


def save(work, path, *, title, ids):
    """Select named operations only. Reject selections with missing dependencies."""
    if type(ids) not in (list, tuple) or not ids:
        raise ValueError('select a nonempty list of action ids')
    keep = {name(k) for k in ids}
    actions = [a for a in work.actions if a['id'] in keep]
    if len(actions) != len(ids):
        raise ValueError('unknown or repeated id')
    _, _, missing = evaluate(actions, work.canvas, work.recipe, work.state['tick'])
    if missing:
        raise ValueError('incomplete method: ' + ', '.join(missing))
    data = dict(format='tinghua-method/1', title=name(title), recipe=work.recipe,
                design=[work.canvas.width, work.canvas.height], paper=work.canvas.paper,
                actions=actions)
    with Path(path).open('xb') as output:
        output.write(store.encode(data))


def load(work, path):
    """Return ordered operations to preview. Loading never edits or registers."""
    data = json.loads(Path(path).read_bytes())
    if (not isinstance(data, dict) or data.get('format') != 'tinghua-method/1'
            or data.get('recipe') != work.recipe or data.get('paper') != work.canvas.paper
            or data.get('design') != [work.canvas.width, work.canvas.height]
            or type(data.get('actions')) is not list):
        raise ValueError('incompatible method')
    name(data.get('title'))
    return data['actions']
