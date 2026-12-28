"""Recipe 4. Keep geometric coverage, transferred mass and colour separate."""
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from math import ceil, exp, hypot

import numpy as np

from . import _opencl, bristle, deposition, stock
from ._footprint import contact
from .wet import _blur


@lru_cache(maxsize=1)
def _kernel():
    return _opencl._Engine('flow.cl')


def _spread(mass, steps, gpu):
    # Ping-pong device buffers. The only host read is the last local field.
    if gpu is None:
        for step in steps:
            mass = _blur(mass, step)
        return mass
    import ctypes as ct
    from ._opencl import Bits, I, P, Z, check, _lock
    e = _kernel()
    h, w = mass.shape
    with _lock, ExitStack() as stack:
        a = e.create(stack,'Buffer',(P,Bits,Z,P),e.context,33,mass.nbytes,mass.ctypes.data,release='MemObject')
        b = e.create(stack,'Buffer',(P,Bits,Z,P),e.context,1,mass.nbytes,None,release='MemObject')
        for step in steps:
            for i, v in enumerate((b, a, (I*4)(w,h,step,0))):
                check(e.set_arg(e.kernel, i, ct.sizeof(v), ct.byref(v)))
            check(e.enqueue(e.queue,e.kernel,2,None,(Z*2)(w,h),None,0,None,None))
            a,b = b,a
        out = np.empty_like(mass)
        check(e.read(e.queue,a,1,0,out.nbytes,out.ctypes.data,0,None,None))
        return out


def _wet(stroke, canvas, relief, load, end, gpu, silk=False, resist=None):
    m = stroke.mark
    ys,xs,cover,pressure,travel,cross = contact(stroke, canvas, aspect=2.4 if m.pen=='side' else 1.)
    if m.pen=='lift':
        return ys,xs,np.ascontiguousarray(np.rint(cover*65536),np.uint32),0
    strength = load+(end-load)*travel
    if silk and m.pen=='ink':
        # A fine outline stays at the contact, without the wash halo.
        mass = cover*strength*(.26+pressure**1.54*3.9)
        return ys,xs,np.rint(mass*65536).astype(np.uint32),0
    if m.pen=='side':
        strength *= np.clip(1+cross*.58, .15, 1.7)
    wash = m.pen=='wash'
    # Convert pressure to a load integrated along the width of the contact.
    value = cover*strength*(.32+pressure**1.54*(10.8 if wash else 7.25))
    if wash:
        # Less liquid at either side of the belly and on lifting away.
        value *= (1-.59*np.minimum(1,cross*cross)) * (1-.5*travel**5)
    # Fixed substrate relief modulates fine marks without moving with the brush.
    tooth = relief[ys,xs].astype(np.float32)/1024
    value *= np.clip(1+tooth*(.13 if wash else .21), .1, 1.85)
    width = max(m.w)
    radius = min(.24*width, 9 if wash else 1.5)
    pad = round(canvas.transform[2]*radius*2)
    if not pad:
        return ys,xs,np.rint(value*65536).astype(np.uint32),0
    w,h = canvas.pixels
    l,t = max(0,xs.start-pad), max(0,ys.start-pad)
    r,b = min(w,xs.stop+pad), min(h,ys.stop+pad)
    field = np.zeros((b-t,r-l),np.uint32)
    field[ys.start-t:ys.stop-t,xs.start-l:xs.stop-l] = np.rint(value*65536)
    steps = []
    while pad:
        s = min(1<<len(steps), pad)
        steps.append(s)
        pad -= s
    if resist is not None:
        field = resist.constrain(field,slice(t,b),slice(l,r))
    soft = _spread(field, steps, gpu)
    core = 0 if silk and wash else 2 if wash else 4
    return slice(t,b),slice(l,r),(core*field+(16-core)*soft+8)//16,len(steps)


def render(pairs, canvas, *, silk=False):
    gpu, reason = _opencl.select()
    if silk:
        from .sizing import Resist, fabric
        base,relief,absorb = fabric(canvas)
    else:
        base,relief,absorb = stock.fields(canvas)
        # The response is steep near the onset of wicking.
        uptake = np.arange(65536, dtype=np.float64)/4096
        response = np.rint(4096*np.clip(1+3.4*(uptake-1),.32,1.9)).astype(np.uint16)
        absorb = response[absorb]
    ox,oy,scale = canvas.transform
    w,h = canvas.pixels
    margins = (min(round(ox),(w-1)//2),min(round(oy),(h-1)//2))
    tools = {}
    sizes = {}
    active_path = mask = None
    count = clock = passes = dry_count = 0
    with ExitStack() as stack:
        page = deposition.Page(stack,canvas,base,absorb,gpu)
        for a,stroke in pairs:
            kind = a['kind']
            if kind=='size':
                sizes[a['id']] = a['xy']
                continue
            if kind=='wet':
                x,y,u,v = a['box']
                box = (ceil(ox+x*scale-.5),ceil(oy+y*scale-.5),
                       ceil(ox+u*scale-.5),ceil(oy+v*scale-.5))
                if box[0]<box[2] and box[1]<box[3]:
                    page.water(box,round(255*a['water']),clock)
                continue
            key = a['tool']
            load = tools.get(key,1.)
            if kind=='dip':
                tools[key] = a['amount']
                continue
            if kind=='blot':
                tools[key] = max(0.,load-a['amount'])
                continue
            depth = a.get('depth',1.5)*stroke.opacity
            if not depth:
                continue
            if stroke.charge is not None:
                load = stroke.charge
            m = stroke.mark
            if not load and m.pen!='lift':
                tools[key] = load
                continue
            xy = m.xy
            length = sum(hypot(x-u,y-v) for x,y,u,v in zip(xy[::2],xy[1::2],xy[2::2],xy[3::2]))
            cost = length*(.55+sum(m.w)/len(m.w)/32)
            end = load if m.pen=='lift' else load*exp(-cost/1100)
            path = a.get('within')
            if path is not None and path != active_path:
                mask = Resist(sizes[path], canvas)
                active_path = path
            resist = mask if path is not None else None
            if m.pen in ('dry','split'):
                ys,xs,mass = bristle.deposit(stroke,canvas,relief,load,end,gpu)
                dry_count += 1
            else:
                ys,xs,mass,n = _wet(stroke,canvas,relief,load,end,gpu,silk,resist)
                passes += n
            if resist is not None:
                mass = resist.constrain(mass,ys,xs)
            page.paint(ys,xs,mass,stroke.rgb,depth,m.pen,clock)
            tools[key] = end
            count += 1
            clock += 24
        rgb,wet = page.finish(clock,margins)
    return rgb,dict(recipe=5 if silk else 4,backend='gpu' if gpu else 'cpu',device=gpu.name if gpu else 'NumPy',
                    reason=reason,tools=tools,strokes=count,clock=clock,dry_strokes=dry_count,
                    wet_pixels=int(np.count_nonzero(wet)),water_sum=int(wet.sum()),
                    water_sha256=sha256(wet).hexdigest(),rgb_sha256=sha256(rgb).hexdigest(),
                    deposition_kernels=page.kernels,spread_kernels=passes if gpu else 0,
                    size_paths=len(sizes))
