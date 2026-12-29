from functools import lru_cache
import cv2
import numpy as np
from .base import bounded_renderer, run


def setup(sheet, glaze):
    original=sheet.Graphite.apply

    tint=np.array([8,25,42])
    glaze._PALETTE=np.clip(tint[None,:]+(np.arange(256)[:,None]-233)*.47,0,255).round().astype('uint8')
    native=sheet._contact
    fibres=sheet._fibres
    def grain(base):
        h,b=fibres(base)
        return h*.31,233+(b-233)*.53
    sheet._fibres=grain
    @lru_cache(8)
    def touch(m):
        if m.brush not in ('规', '阔', '广', '矾', '拓') or m.params:
            raise ValueError("unknown brush or options for this stock")
        k=m.brush
        xy,w,p=native(m)
        p=p.copy()
        p[:,2]=15
        p[:,3]=.58
        a=np.array(m.xy).reshape(-1,2)
        t=sheet._travel(a)
        u=np.linspace(0,1,len(xy)+1)
        q=sheet._path(a,t)(u)
        width=sheet._curve(m.w,u)*{'规':1,'阔':4,'广':8,'矾':1,'拓':5}[k]
        xy=sheet._pairs(q*2)
        w=sheet._pairs(np.c_[width,width]*2)
        return xy,w,p
    sheet._contact=touch
    def deposit(self,q,m):
        xy,w,p=touch(m)
        box=q.area=sheet._bounds(xy,w)
        original(self,q,m)
        a=np.asarray(q)[box]
        k=m.brush
        if k=='矾':
            if not hasattr(self,'boundary'):self.boundary=np.zeros(q.shape,'uint8')
            if hasattr(self,'sized'):del self.sized
            self.boundary[box]|=(a>5800).astype('uint8')
            a.fill(0)
            return
        if k=='拓':
            if not hasattr(self,'boundary'):raise ValueError('paint a sizing boundary before filling')
            if not hasattr(self,'sized'):
                dry=self.boundary.copy()
                cv2.floodFill(dry,None,(0,0),2,flags=4)
                self.sized=cv2.GaussianBlur((dry<2).astype('f'),(5,5),.76)
                if not np.any(dry==0):raise ValueError('sizing boundary is open')
            a[:]=np.rint(a*self.sized[box])
    sheet.Graphite.apply=deposit
    return bounded_renderer(glaze)


def render(rows, *, width=1920, height=1080):
    if any(type(n) is not int or n < 64 for n in (width, height)):
        raise ValueError("design dimensions must be integers of at least 64")
    return run(rows, width, height, setup, travel=True)
