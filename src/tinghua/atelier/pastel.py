from functools import lru_cache
import cv2
import numpy as np
from .base import bounded_renderer, run


def setup(sheet, glaze):
    stock = None
    original=sheet.Graphite.apply

    tint=np.frombuffer(bytes.fromhex('161427'),np.uint8)
    glaze._PALETTE=np.clip(tint[None,:]+(np.arange(256)[:,None]-233)*.47,0,255).round().astype('uint8')
    native=sheet._contact
    fibres=sheet._fibres
    def grain(base):
        nonlocal stock
        h,b=fibres(base)
        stock=h
        h=h*.8+cv2.GaussianBlur(h,(0,0),1.3)*1.4
        return h,233+(b-233)*.94
    sheet._fibres=grain
    @lru_cache(8)
    def touch(m):
        if m.brush not in ('粉', '蹭', '粉角', '扇') or m.params:
            raise ValueError("unknown brush or options for this stock")
        k=m.brush
        xy,w,p=native(m)
        w=w.copy();p=p.copy()
        p[:,2]=15;p[:,3]=.56
        if k=='扇':
            # 规线沿指定的中轴和左右实际笔宽运行，不引入抖动。圆弧用密一些的控制位置。
            a=np.array(m.xy).reshape(-1,2)
            t=sheet._travel(a)
            u=np.linspace(0,1,len(xy)+1)
            q=sheet._path(a,t)(u)
            width=sheet._curve(m.w,u)*10
            xy=sheet._pairs(q*2);w=sheet._pairs(np.c_[width,width]*2)
        else:
            p[:,2]=14
            p[:,3]=1+np.cumsum(np.hypot(xy[:,2]-xy[:,0],xy[:,3]-xy[:,1]))
            w*={'粉':6,'蹭':10,'粉角':1}[k]
            if k in ('粉','蹭'):
                w[:,::2]*=1.23
                w[:,1::2]*=.77
        return xy,w,p
    sheet._contact=touch
    def deposit(self,q,m):
        xy,w,p=touch(m)
        box=q.area=sheet._bounds(xy,w)
        original(self,q,m)
        a=np.asarray(q)[box]
        k=m.brush
        if k in ('粉','蹭','粉角'):
            # 揉色笔让一部分松粉滑入纸谷，硬角只挂在纸纹上
            if k=='蹭':
                rubbed=cv2.GaussianBlur(a.astype('f'),(0,0),6.5)
                a[:]=np.rint((a*.16+rubbed*.84)*np.clip(.89+stock[box]*.29,.1,1.7))
            elif k=='粉':a[:]=np.rint(a*np.clip(1.14+stock[box]*.38,.22,1.8))
            else:a[:]=np.rint(a*np.clip(1.08+stock[box]*.65,.065,2.1))
        if k=='扇':a[:]=np.rint(a*np.clip(1+stock[box]*.046,.6,1.3))
    sheet.Graphite.apply=deposit
    return bounded_renderer(glaze)


def render(rows, *, width=1600, height=900):
    if any(type(n) is not int or n < 64 for n in (width, height)):
        raise ValueError("design dimensions must be integers of at least 64")
    return run(rows, width, height, setup, travel=True)
