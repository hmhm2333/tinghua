"""Data-only operations. A tool instance is independent of the artist."""
from .brush import Stroke, _validate_paint, render
from .decisions import rectangle
from .model import name


def paint(stroke, *, tool=None):
    a = dict(kind='paint', **stroke.mark.data(), **stroke.load())
    for k in ('xy','p','w'):
        a[k]=list(a[k])
    if tool is not None:
        a['tool'] = name(tool)
    return a


def scalar(x):
    if type(x) not in (int,float) or not 0 <= x <= 1:
        raise ValueError('expected a fraction')
    return x


def stroke_of(a, canvas):
    fields = a.keys() - {'kind','tool','rgb','opacity','angle','charge','until','mode','second','ratio','depth','within'}
    try:
        s = Stroke(canvas.mark(**{k:a[k] for k in fields}), a['rgb'], a.get('opacity',1),
                   a.get('charge'), a.get('angle',()), a.get('until'))
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid paint action') from exc
    _validate_paint(s,canvas)
    return s


def resolve(actions,canvas,recipe,tick):
    seen, anchors, pairs, unresolved = set(), {}, [], []
    boundaries = set()
    for item in actions:
        if not isinstance(item,dict):
            raise ValueError('expected an action')
        key = name(item.get('id'))
        if key in seen:
            raise ValueError('duplicate action id')
        seen.add(key)
        kind = item.get('kind')
        a = dict(item)
        s = None
        if kind == 'paint':
            if recipe==3:
                mode = a.get('mode','glaze')
                if mode not in ('glaze','mix'):
                    raise ValueError('unknown dye method')
                if mode=='mix':
                    rgb=a.get('second')
                    if (not isinstance(rgb,list) or len(rgb)!=3 or
                            any(type(x) is not int or not 0<=x<=255 for x in rgb)):
                        raise ValueError('a mixture needs a second RGB colour')
                    scalar(a.get('ratio'))
                elif 'ratio' in a or 'second' in a:
                    raise ValueError('mixture fields require mix')
            elif a.keys() & {'mode','second','ratio'}:
                raise ValueError('dye settings require silk')
            if 'depth' in a:
                if recipe not in (4,5) or canvas.paper!='xuan':
                    raise ValueError('depth requires an integrated ink or silk recipe')
                if type(a['depth']) not in (int,float) or not 0 <= a['depth'] <= 100:
                    raise ValueError('depth must be in [0, 100]')
            if 'within' in a:
                if recipe!=5:
                    raise ValueError('path sizing requires recipe 5')
                if name(a['within']) not in boundaries:
                    unresolved.append(f'{key}: missing size path')
                    continue
            s = stroke_of(a,canvas)
            anchors[key] = s.mark.xy[:2]
        elif kind=='size' and recipe==5:
            from .sizing import validate
            validate(a,canvas)
            boundaries.add(key)
        elif kind == 'wet':
            follow = 'follow' in a
            need = {'kind','id','box','water'} | ({'follow','origin'} if follow else set())
            if recipe==3 and 'seal' in a and type(a['seal']) is bool:
                need.add('seal')
            if set(a)!=need or canvas.paper!='xuan' or recipe==1:
                raise ValueError('wet requires a xuan work with a box and water')
            rectangle(a['box'],canvas)
            scalar(a['water'])
            if follow:
                ref = name(a['follow'])
                origin = a['origin']
                if not isinstance(origin,list) or len(origin)!=2 or any(type(x) not in (float,int) for x in origin):
                    raise ValueError('invalid reference origin')
                canvas.check(origin)
                if ref not in anchors:
                    unresolved.append(f'{key}: missing anchor {ref}')
                    continue
                delta = [x-y for x,y in zip(anchors[ref],origin)]
                a['box'] = rectangle([x+delta[i%2] for i,x in enumerate(a['box'])],canvas)
        elif kind in ('dip','blot'):
            if (set(a)!={'kind','id','tool','amount'} or recipe==1
                    or canvas.paper not in ('xuan','oil')):
                raise ValueError('unsupported tool operation')
            scalar(a['amount'])
        else:
            raise ValueError(f'unknown action kind {kind}')
        if 'tool' in a and (recipe==1 or canvas.paper not in ('xuan','oil')):
            raise ValueError('this medium does not carry tools')
        if canvas.paper in ('xuan','oil') and recipe!=1 and kind not in ('wet','size'):
            a['tool'] = name(a.get('tool','default'))
        pairs.append((a,s))
    return pairs,unresolved


def evaluate(actions,canvas,recipe,tick):
    from .atelier import works
    if (type(recipe) is not int or (recipe not in (1,2,3,4,5) and recipe not in works.BY_NUMBER)
            or recipe in (3,5) and canvas.paper!='xuan' or recipe==4 and canvas.paper=='plain'):
        raise ValueError('unknown recipe')
    if type(tick) is not int or tick<0:
        raise ValueError('expected nonnegative work tick')
    ids=set()
    for a in actions:
        if type(a) is not dict or type(a.get('kind')) is not str or name(a.get('id')) in ids:
            raise ValueError('invalid or duplicate action')
        ids.add(a['id'])
    if recipe in works.BY_NUMBER:
        return works.evaluate(actions, canvas, recipe)
    extra,issues={},[]
    if any(a['kind'] in ('panel','seam','press','unseam') or 'panel' in a for a in actions):
        from .surfaces import project
        actions,errors,extra['surface']=project(actions,canvas)
        issues.extend(errors)
    if any(a['kind'] in ('sway','kick') or 'show' in a for a in actions):
        from .continuity import project
        actions,errors,extra['motion']=project(actions,canvas,tick)
        issues.extend(errors)
    pairs, conflicts = resolve(actions,canvas,recipe,tick)
    if recipe==1 or canvas.paper=='plain':
        from ._opencl import select, select_plain
        rgb = render((s for _,s in pairs),canvas)
        gpu, reason = select_plain() if canvas.paper == 'plain' else select()
        info = dict(backend='gpu' if gpu else 'cpu',reason=reason,recipe=recipe)
        if getattr(gpu, 'backend', None) == 'metal':
            info.update(backend='mixed', api='Metal', contact='cpu', composition='gpu', device=gpu.name)
        if recipe==1 and canvas.paper!='plain' and gpu:
            info.update(backend='mixed',contact='gpu',medium='cpu')
    else:
        options = {}
        if recipe in (4,5) and canvas.paper=='xuan':
            from .flow import render as material
            options['silk'] = recipe==5
        elif recipe==3:
            from .silk import render as material
        elif canvas.paper=='xuan':
            from .wet import render as material
        elif canvas.paper=='graphite':
            from .powder import render as material
            options['textured'] = recipe==4
        else:
            from .impasto import render as material
            options['woven'] = recipe==4
        rgb, info = material(pairs,canvas,**options)
    return rgb,{**info,**extra},issues+conflicts
