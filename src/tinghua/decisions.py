"""Host-selected source scope, composited appearance and persistent choices."""
from hashlib import sha256
from math import ceil, floor

from .model import name
from .store import encode


def rectangle(box, canvas):
    if type(box) not in (tuple,list) or len(box)!=4 or any(type(x) not in (int,float) for x in box):
        raise ValueError('box needs four coordinates')
    x,y,u,v = box
    if not (0 <= x < u <= canvas.width and 0 <= y < v <= canvas.height):
        raise ValueError('invalid or out-of-paper box')
    return list(box)


def pixel_box(box, canvas):
    x,y,u,v = rectangle(box, canvas)
    ox,oy,s = canvas.transform
    return floor(ox+x*s),floor(oy+y*s),min(canvas.pixels[0],ceil(ox+u*s)),min(canvas.pixels[1],ceil(oy+v*s))


def sample(rgb, canvas, box, *, outside=False):
    l,t,r,b = pixel_box(box,canvas)
    pitch = canvas.pixels[0]*3
    h = sha256()
    if outside:
        h.update(rgb[:t*pitch])
        for i in range(t*pitch,b*pitch,pitch):
            h.update(rgb[i:i+3*l])
            h.update(rgb[i+3*r:i+pitch])
        h.update(rgb[b*pitch:])
    else:
        for i in range(t*pitch,b*pitch,pitch):
            h.update(rgb[i+3*l:i+3*r])
    return h.hexdigest()


def check_scope(old, new, allowed):
    if allowed is None:
        return
    if type(allowed) not in (list,tuple):
        raise ValueError("expected a sequence of source ids")
    scope = {name(x) for x in allowed}
    def outside(items):
        return [a for a in items if a['id'] not in scope]
    if encode(outside(old)) != encode(outside(new)):
        raise PermissionError('edit outside authorized source actions')


def baseline(spec, actions, rgb, canvas):
    if set(spec)=={'source'}:
        target = name(spec['source'])
        value = next((a for a in actions if a['id']==target), None)
        if value is not None:
            return sha256(encode(value)).hexdigest()
    elif set(spec)=={'box'}:
        return sample(rgb, canvas, spec['box'])
    else:
        if set(spec)=={'outside'}:
            return sample(rgb, canvas, spec['outside'], outside=True)
        raise ValueError('guard requires one source, box or outside')


def decide(prior, actions, rgb, canvas, *, protect, once, update, release):
    keys = [name(k) for group in (once,update,release) for k in group]
    if len(set(keys))!=len(keys) or set(keys)-prior.keys() or prior.keys() & protect.keys():
        raise ValueError('unknown, duplicate or contradictory guard request')
    new, conflicts = {}, []
    for k, guard in prior.items():
        if k in release:
            continue
        spec = guard['spec']
        actual = baseline(spec,actions,rgb,canvas)
        if actual is None:
            conflicts.append('missing protected action: '+k)
        elif k in update:
            guard = dict(spec=spec, expected=actual)
        elif actual != guard['expected'] and k not in once:
            conflicts.append('protected: '+k)
        new[k] = guard
    for k,spec in protect.items():
        name(k)
        if type(spec) is not dict:
            raise ValueError('expected a protection specification')
        val = baseline(spec,actions,rgb,canvas)
        if val is None:
            raise ValueError('missing target for new protection')
        new[k] = dict(spec=spec, expected=val)
    return new, conflicts
