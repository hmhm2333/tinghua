"""Small, read-only views of a Work or its current uncommitted trial."""
from math import floor

import numpy as np

from .agent import _image, _view
from .decisions import rectangle
from .model import Canvas, Conflict
from .sheet import Drawing


def try_strokes(work, actions):
    """Append on the actual ground by replay. As with preview, only one trial is current."""
    return work.preview([*work.actions, *actions])


def _partial_path(a, canvas, recipe):
    # Only an interrupted stroke needs actual wrist sampling. Use the same
    # prefix as playback, without opening a device or cutting control points.
    from .atelier.base import _paper, Touch
    from .atelier.oil import _install
    from .atelier.oil.pull import _prefix
    sheet, glaze = _paper(canvas.width, canvas.height)
    from .atelier.works import BY_NUMBER
    _install(sheet, glaze, BY_NUMBER[recipe], a['params'].get('relief', False))
    source = Canvas(canvas.width, canvas.height).mark(
        **{k: a[k] for k in ('id', 'owner', 'xy', 'w', 'p', 'pen') if k in a})
    mark = Touch(a['id'], a['id'], source.xy, source.w, source.p, source.pen,
                 a.get('seed', a['id']), a['brush'], a['params'])
    xy, sides, _ = _prefix(sheet._contact(mark), a['params']['until'])
    return (np.vstack([xy[:, :2], xy[-1, 2:]])/2).tolist(), float(sides.max())/2


def _paths(state, canvas, recipe, info):
    """Projected source polylines, newest first. No claim of pigment visibility."""
    rows = state['actions']
    if 'surface' in info:
        from .surfaces import project
        rows, _, _ = project(rows, canvas)
    if 'motion' in info:
        from .continuity import project
        rows, _, _ = project(rows, canvas, state['tick'])
    factors = {}
    if recipe in (16, 17, 18):
        from .atelier.oil import _FLAT, _KNIFE
        factors = {**_FLAT, **_KNIFE}
    elif recipe in (6, 21):
        from .atelier.ink.paper import WIDTH_FACTOR
        factors = {k: 1.5*v for k, v in WIDTH_FACTOR.items()}
    elif recipe in (14, 15):
        from .atelier.silk.paint import _BROAD_WASH, _SCALE, _WIDTH
        factors = {**_WIDTH, **{k: v[0] for k, v in _BROAD_WASH.items()}}
    shared = set()
    for a in reversed(rows):
        if a['kind'] == 'share':
            shared.update(a['strokes'])
        if a['kind'] not in ('paint', 'contact'):
            continue
        width = a.get('w', 1)
        radius = max(width) if isinstance(width, list) else width
        brush = a.get('brush')
        radius *= factors.get(brush, 1)
        if recipe == 15:
            radius *= _SCALE.get(brush, 2.56)
        if recipe in (7, 20):
            # The graphite kernel cuts off the radial tail at t² = 6.76.
            radius *= 2.6
        xy = a['xy']
        points = list(zip(xy[::2], xy[1::2]))
        if recipe in (7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20) and 'until' in a.get('params', {}):
            from .atelier.travel import stopped_path
            points, radius = stopped_path(a, canvas, recipe)
            if recipe in (7, 20):
                radius *= 2.6
        if recipe == 7:  # Historical landscape graphite rotated into portrait.
            points = [(y, canvas.height-x) for x, y in points]
        if a['kind'] == 'paint' and 'until' in a:
            from .actions import stroke_of
            from .brush import _stroke_path
            ox, oy, scale = canvas.transform
            path = _stroke_path(stroke_of(a, canvas), canvas)
            points = ((path[:, :2] - (ox, oy)) / scale).tolist()
            radius = float(path[:, 2].max()) / scale
        if recipe in (6, 21) and 'until' in a.get('params', {}):
            from .atelier.ink.renderer import _Contact, parse
            mark = parse({k:v for k,v in a.items() if k != 'kind'}, canvas.width, canvas.height)
            xy, sides, _ = _Contact(mark).prefix(mark.until)
            points = (np.vstack([xy[:, :2], xy[-1, 2:]]) / 2).tolist()
            radius = float(sides.max()) / 2
        if recipe in (16, 17, 18) and 'until' in a.get('params', {}):
            points, radius = _partial_path(a, canvas, recipe)
        if recipe == 19 and a['face'] == 'right':
            points = [(x+canvas.width/2, y) for x, y in points]
        yield a['id'], points, radius
        if a['id'] in shared:
            yield a['id'], [(canvas.width-x, y) for x, y in points], radius


def _near(points, radius, box):
    # Intersect each segment with the box expanded by the nominal half-width.
    l, t, r, b = box
    l, t, r, b = l-radius, t-radius, r+radius, b+radius
    for (x, y), (u, v) in zip(points, points[1:]):
        if max(x, u) < l or min(x, u) > r or max(y, v) < t or min(y, v) > b:
            continue
        # The third separating axis is normal to the segment.
        dx, dy = u-x, v-y
        if abs(dx*(t+b-2*y)-dy*(l+r-2*x)) <= abs(dx)*(b-t)+abs(dy)*(r-l):
            return True
    return False


def _difference(work, drawing, region):
    mask = np.any(_image(work) != _image(drawing), axis=2)
    xs, ys = np.flatnonzero(mask.any(0)), np.flatnonzero(mask.any(1))
    pixels = box = None
    if xs.size:
        pixels = [int(xs[0]), int(ys[0]), int(xs[-1])+1, int(ys[-1])+1]
        c = work.canvas
        ox, oy, scale = c.transform
        box = [max(0., min(extent, (n-origin)/scale))
               for n, origin, extent in zip(pixels, (ox, oy)*2, (c.width, c.height)*2)]
    l, t, r, b = region
    return dict(pixels=int(mask.sum()), pixel_box=pixels, box=box,
                inside_pixels=int(mask[t:b, l:r].sum()))


def observe(work, *, box=None, points=(), limit=12, output=None, draft=None):
    """Read visible RGB and nearby source IDs in displayed design coordinates.

    The box selects a native-resolution crop. Points independently use half-open
    paper coordinates. IDs are geometric leads only: source paths with maximum
    nominal width, including covered strokes. Curvature, texture, partial paths
    and pigment transport can all differ. Trial changes compare actual RGB8.
    """
    c = work.canvas
    if draft is not None and draft is not work._pending:
        raise Conflict('expected the current trial of this work')
    if type(limit) is not int or not 0 <= limit <= 64:
        raise ValueError('expected a candidate limit in 0..64')
    if type(points) not in (list, tuple) or len(points) > 32:
        raise ValueError('expected at most 32 points')
    box = [0, 0, c.width, c.height] if box is None else rectangle(box, c)
    source = work if draft is None else draft
    drawing = Drawing((), source.rgb, c)
    image = _image(drawing)
    ox, oy, scale = c.transform
    samples = []
    for pair in points:
        if (type(pair) not in (list, tuple) or len(pair) != 2
                or any(type(a) not in (int, float) or not 0 <= a < bound
                       for a, bound in zip(pair, (c.width, c.height)))):
            raise ValueError('expected an on-paper [x, y] point')
        x, y = pair
        i = min(floor(ox+x*scale), image.shape[1]-1)
        j = min(floor(oy+y*scale), image.shape[0]-1)
        samples.append(dict(xy=list(pair), pixel=[i, j], rgb=image[j, i].tolist()))

    state = source.state
    paths = list(_paths(state, c, work.recipe, source.info))

    def candidates(area):
        ids = dict.fromkeys(key for key, path, width in paths if _near(path, width, area))
        return dict(candidate_ids=list(ids)[:limit], candidate_count=len(ids))

    for point in samples:
        point.update(candidates(point['xy']*2))
    view = _view(drawing, box, False, output)
    result = dict(current=work.current, snapshot=work.snapshot, count=len(state['actions']),
                  box=box, view=view, points=samples, **candidates(box))
    if draft is not None:
        result.update(confirm=draft.confirm, conflicts=list(draft.conflicts),
                      change=_difference(work, drawing, view['pixel_box']))
    return result
