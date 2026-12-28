"""Explicit exposures and opt-in local angular motion. One clock at 192 Hz."""
from functools import lru_cache
from math import sin,cos
import numpy as np

from . import _opencl
from .model import name

UNIT=10**9


def instant(t):
    if type(t) is not int or t<0:
        raise ValueError("expected nonnegative tick")
    return t


def number(v):
    if type(v) not in (float,int) or not -32<=v<=32:
        raise ValueError("invalid angle or angular speed")
    return round(v*UNIT)


@lru_cache(maxsize=1)
def _kernel():
    return _opencl._Engine('sway.cl')


def _divide(x,n):
    return x//n if x>=0 else -((-x)//n)


def _step(q,v,events,steps,merge):
    n=len(q)
    if _opencl.select()[0]:
        state=np.array(q+v,dtype=np.int64)
        data=[n,steps,merge,4+3*len(events)]
        for row in events:
            data.extend(row)
        _kernel().run(state,[np.array(data,dtype=np.int64)],(1,1,0,0))
        return state[:n].tolist(),state[n:].tolist(),'gpu'
    k=0
    for t in range(steps+1):
        if t:
            for i in range(n):
                lap=q[max(0,i-1)]+q[min(n-1,i+1)]-2*q[i]
                v[i]+=_divide(-1150*q[i]-63*v[i]+400*lap,19200)
            q=[x+_divide(y,192) for x,y in zip(q,v)]
        while k<len(events) and events[k][0]==t:
            _,i,delta=events[k]
            v[i]+=delta
            k+=1
        if t==merge:
            q=[_divide(sum(q),n)]*n
            v=[_divide(sum(v),n)]*n
    return q,v,'cpu'


def project(actions,canvas,tick):
    from .actions import stroke_of
    items={a['id']:dict(a) for a in actions if a['kind']=='paint'}
    systems={a['id']:a for a in actions if a['kind']=='sway'}
    conflicts,info,claimed=[],{},set()
    events={key:[] for key in systems}
    hidden=set()
    for key,a in items.items():
        if 'show' in a:
            interval=a.pop('show')
            if (type(interval) is not list or len(interval)!=2
                    or instant(interval[0])>=instant(interval[1])):
                raise ValueError("expected a nonempty exposure")
            if not interval[0]<=tick<interval[1]:
                hidden.add(key)
            stroke_of(a,canvas)
    for a in actions:
        if a['kind']!='kick':
            continue
        if set(a)!={'kind','id','field','lane','at','dv'}:
            raise ValueError("invalid impulse")
        f=name(a['field'])
        event=(instant(a['at']),instant(a['lane']),number(a['dv']))
        if f not in systems:
            conflicts.append(a['id']+': missing motion '+f)
        else:
            events[f].append(event)
    for key,a in systems.items():
        lanes=a.get('lanes')
        if (a.keys()-{'kind','id','start','merge','lanes'} or type(lanes) is not list
                or not 1<=len(lanes)<=32):
            raise ValueError('expected 1 to 32 motion lanes')
        start=instant(a.get('start',0))
        end=instant(a['merge']) if 'merge' in a else None
        steps=max(0,tick-start)
        if steps>100000 or (end is not None and end<start) or len(events[key])>4096:
            raise ValueError('unsupported local time range or event count')
        q,v,queue=[],[],[]
        for at,i,dv in sorted(events[key],key=lambda e:e[0]):
            if at<start or i>=len(lanes) or end is not None and at>=end:
                conflicts.append(key+': impulse without an active lane')
            elif at<=tick:
                queue.append((at-start,i,dv))
        for group in lanes:
            if (type(group) is not dict or group.keys()-{'pivot','targets','q','v','tips'}
                    or not {'pivot','targets'}<=group.keys()):
                raise ValueError('invalid motion lane')
            q.append(number(group.get('q',0)))
            v.append(number(group.get('v',0)))
        q,v,backend=_step(q,v,queue,steps,end-start if end is not None and end<=tick else -1)
        info[key]=dict(q=[x/UNIT for x in q],v=[y/UNIT for y in v],events=len(queue),
                       active=tick>=start,merged=end is not None and tick>=end,backend=backend)
        for group,angle in zip(lanes,q):
            pivot,targets,tips=group['pivot'],group['targets'],group.get('tips',{})
            if (type(pivot) is not list or len(pivot)!=2 or
                    any(type(x) not in (int,float) or not 0<=x<=limit
                        for x,limit in zip(pivot,(canvas.width,canvas.height)))
                    or type(targets) is not list or not targets
                    or type(tips) is not dict or any(k not in targets for k in tips)):
                raise ValueError('missing or invalid pivot and targets')
            px,py=pivot
            c,s=cos(angle/UNIT),sin(angle/UNIT)
            for target in targets:
                name(target)
                if target in claimed:
                    raise ValueError('multiple motion bindings on one action')
                claimed.add(target)
                if target not in items:
                    conflicts.append(key+': missing selected mark '+target)
                    continue
                row=items[target]
                xy=list(stroke_of(row,canvas).mark.xy)
                first=0
                if target in tips:
                    pos=tips[target]
                    if type(pos) is not list or len(pos)!=2 or pos!=xy[-2:]:
                        conflicts.append(key+': tip must be reselected for '+target)
                        continue
                    first=len(xy)-2
                if tick<start or angle==0:
                    continue
                for i in range(first,len(xy),2):
                    x,y=xy[i]-px,xy[i+1]-py
                    xy[i:i+2]=[px+c*x-s*y,py+s*x+c*y]
                row['xy']=xy
    return [items.get(a['id'],a) for a in actions if a['kind'] not in ('sway','kick')
            and a['id'] not in hidden],conflicts,info
