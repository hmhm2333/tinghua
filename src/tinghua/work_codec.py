"""Format 10: data only. A saved picture can be read without the renderer."""
from . import store

PAGE = 256


def pack(canvas, recipe, uid, snapshot, parent, state, rgb):
    from .saved import _tiles
    out = store.Pack()
    out.format = store.WORK
    paper = out.json('paper', dict(canvas=list(canvas.pixels), design=[canvas.width, canvas.height],
                                   kind='work', recipe=recipe, paper=canvas.paper, ground=canvas.ground))
    actions = state['actions']
    pages = [out.json('actions', [out.json('action', a) for a in actions[i:i+PAGE]])
             for i in range(0, len(actions), PAGE)]
    settings = out.json('settings', {k: v for k, v in state.items() if k != 'actions'})
    step = canvas.pixels[0] * 3
    tiles = []
    if len(rgb) != step * canvas.pixels[1]:
        raise ValueError('unexpected raster dimensions')
    for offset, stride, rows in _tiles(canvas):
        raw = b''.join(rgb[j:j+stride] for j in range(offset, offset+step*rows, step))
        tiles.append(out.put('rgb', raw))
    key = out.json('version', dict(document=uid, paper=paper, snapshot=snapshot,
                                   parent=parent, pages=pages, settings=settings, tiles=tiles))
    return paper, key, out


def unpack(reader, data):
    if (set(data) != {'document','paper','snapshot','parent','pages','settings','tiles'}
            or type(data['pages']) is not list or type(data['tiles']) is not list):
        raise ValueError('invalid work manifest')
    state = reader.json('settings', data['settings'])
    if type(state) is not dict or set(state) != {'tick','guards','intent'}:
        raise ValueError('invalid work settings')
    actions = []
    ids = set()
    for page in data['pages']:
        keys = reader.json('actions', page)
        if not isinstance(keys, list) or not 1 <= len(keys) <= PAGE:
            raise ValueError('invalid action page')
        for key in keys:
            action = reader.json('action', key)
            if (type(action) is not dict or type(action.get('id')) is not str
                    or action['id'] in ids or type(action.get('kind')) is not str):
                raise ValueError('invalid action')
            ids.add(action['id'])
            actions.append(action)
    state['actions'] = actions
    return state
