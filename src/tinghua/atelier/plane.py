from functools import lru_cache
import cv2
import numpy as np
from .base import bounded_renderer, run
from pathlib import Path
from . import opencl
root = Path(__file__).parent


def setup(sheet, glaze):
    tooth = None
    fibres=sheet._fibres
    def linen(base):
        nonlocal tooth
        h,v=fibres(base)
        y,x=np.ogrid[:h.shape[0],:h.shape[1]]
        curl=cv2.GaussianBlur(h,(0,0),6)*3.9
        thread=np.cos(x.astype('f')*1.72+curl)*np.cos(y.astype('f')*1.97+.54*curl)
        tooth=np.clip(1+.16*h+.18*thread,.17,1.9)
        return h*.66+.42*thread, np.clip(232+(v-233)*.34+3.6*thread+2*curl,38,255)
    sheet._fibres=linen
    glaze._PALETTE=np.rint(np.minimum(255,np.arange(256)[:,None]*np.array([[243,232,207]])/233)).astype('uint8')
    class Broad(opencl.OpenCL):
        def __init__(self,width,height,lanes=32):
            self.lanes=lanes
            header=f"#define W {width}\n#define H {height}\n#define FIBRE 1\n#define LANES {lanes}\n"
            code=Path(opencl.__file__).with_name('grain.cl').read_bytes()
            pos=code.index(b'if (tool==14)')
            opencl.Program.__init__(self,header.encode()+code[:pos]+(root/'flat.cl').read_bytes()+code[pos:],('stock','empty','deposit'))
    sheet.OpenCL=Broad
    bounds=sheet._bounds
    sheet._bounds=lambda xy,w:bounds(xy,np.abs(w))
    native=sheet._contact
    @lru_cache(12)
    def touch(m):
        if m.brush not in ('圆', '铺', '抹', '排') or (m.params and m.brush!="排"):
            raise ValueError("unknown brush or options for this stock")
        k=m.brush
        if k=='排':
            if (set(m.params) != {'angle'} or type(m.params['angle']) is not list or len(m.params['angle'])!=2
                    or not all(type(a) in (float,int) and np.isfinite(a) for a in m.params['angle'])
                    or len(m.xy)!=4 or len(m.w)!=2 or len(m.p)!=4):
                raise ValueError('flat brush needs two angles, two points, two widths, four pressures')
            # 四个压力样本指笔根笔梢在起笔、收笔时各自的吃色。两端笔锋方向以弧度传入。
            a=np.asarray(m.params['angle'],float)
            x=np.array(m.xy).reshape(-1,2)*2
            d=np.c_[np.cos(a),np.sin(a)]*np.array(m.w)[:,None]*96
            dist=np.linalg.norm(x[1]-x[0])
            t=np.linspace(0,1,max(5,int((dist+np.linalg.norm(d[0]-d[1]))/6)))[:,None]
            interp=lambda z:z[0]+(z[1]-z[0])*t
            pu=interp(np.asarray(m.p).reshape(-1,2))
            return sheet._pairs(interp(x)),sheet._pairs(interp(d)),np.c_[pu[:-1],np.full(len(t)-1,18),dist*t[:-1]].astype('f')
        xy,w,p=native(m)
        p[:,2]=15
        p[:,3]=.48
        return xy,w*{'圆':1.5,'铺':24,'抹':6}[k],p
    sheet._contact=touch
    original=sheet.Graphite.apply
    def deposit(self,q,m):
        xy,w,p=touch(m)
        q.area=sheet._bounds(xy,np.abs(w))
        original(self,q,m)
        z=np.asarray(q)[q.area]
        # 宽锋蘸料，毫间留浅槽。横向分束随运笔方向，强弱受触纸原量限制。
        coat=tooth[q.area]
        z[:]=np.rint(z*coat)
    sheet.Graphite.apply=deposit
    return bounded_renderer(glaze)


def render(rows, *, width=1920, height=1080):
    if any(type(n) is not int or n < 64 for n in (width, height)):
        raise ValueError("design dimensions must be integers of at least 64")
    return run(rows, width, height, setup, travel=True)
