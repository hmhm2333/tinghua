from functools import lru_cache
import numpy as np
from .base import bounded_renderer, run
from pathlib import Path
from . import opencl
root = Path(__file__).parent


def setup(sheet, glaze):
    original=sheet.Graphite.apply

    tint=np.frombuffer(bytes.fromhex('14274b'),np.uint8)
    glaze._PALETTE=np.clip(tint[None,:]+(np.arange(256)[:,None]-233)*.84,0,255).round().astype('uint8')
    native=sheet._contact
    fibres=sheet._fibres
    def grain(base):
        h,b=fibres(base)
        y,x=np.ogrid[:h.shape[0],:h.shape[1]]
        thread=(.28*np.sin(x*1.57+.4*h)+.25*np.sin(y*1.36-.24*h)).astype('f')
        return .77*h+thread,233+(b-233)*.8+thread*4
    sheet._fibres=grain
    class Hog(opencl.OpenCL):
        # 单张画纸内加一款扁猪鬃笔，原工程磁盘上无更改。
        def __init__(self,width,height,lanes=32):
            self.lanes=lanes
            head=f"#define W {width}\n#define H {height}\n#define FIBRE 1\n#define LANES {lanes}\n"
            code=Path(opencl.__file__).with_name('grain.cl').read_bytes()
            pos=code.index(b'if (tool==14)')
            opencl.Program.__init__(self,head.encode()+code[:pos]+(root/'square.cl').read_bytes()+code[pos:],('stock','empty','deposit'))
    sheet.OpenCL=Hog
    @lru_cache(8)
    def touch(m):
        if m.brush not in ('折', '横', '厚', '苔') or m.params:
            raise ValueError("unknown brush or options for this stock")
        k=m.brush
        xy,w,p=native(m)
        w=w.copy();p=p.copy()
        p[:,2]=16
        p[:,3]=1+np.cumsum(np.hypot(xy[:,2]-xy[:,0],xy[:,3]-xy[:,1]))
        w*={'折':1,'厚':2,'苔':1,'横':5}[k]
        if k in ('折','厚'):
            w[:,::2]*=1.23
            w[:,1::2]*=.77
        return xy,w,p
    sheet._contact=touch
    def deposit(self,q,m):
        xy,w,p=touch(m)
        box=q.area=sheet._bounds(xy,w)
        original(self,q,m)
    sheet.Graphite.apply=deposit
    return bounded_renderer(glaze)


def render(rows, *, width=1280, height=720):
    if any(type(n) is not int or n < 64 for n in (width, height)):
        raise ValueError("design dimensions must be integers of at least 64")
    return run(rows, width, height, setup, travel=True)
