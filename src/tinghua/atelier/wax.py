"""Warm stock, asymmetric edges and pressure-driven wax."""
from functools import lru_cache
import cv2
import numpy as np
from .base import bounded_renderer, run


def setup(sheet, glaze):
    fibres=sheet._fibres
    def stock(base):
        h,b=fibres(base)
        # 纸面的大齿从同一纸坯的相邻纤维取得，不改落笔后的图像。
        pulp=cv2.GaussianBlur(h,(0,0),1.75,sigmaY=1.15)
        pulp/=pulp.std()
        return h*.8+pulp*.54,233+(b-233)*.19+pulp*1.26
    sheet._fibres=stock
    glaze._PALETTE=np.rint(np.minimum(255,np.arange(256)[:,None]*np.array([[253,241,212]])/233)).astype('uint8')
    native=sheet._contact
    @lru_cache(8)
    def touch(m):
        xy,w,p=native(m)
        k=m.brush
        # 14 是听画原生蜡块。侧立的硬棱向外，宽腹向内，中心线顺时针。
        if k not in ('大','中','沿','尖') or m.params:raise ValueError('unknown wax brush or options')
        w=w.copy()
        if k=='沿':
            w[:,::2]*=1.7
            w[:,1::2]*=.16
        w*=1.25
        w*={'大':4.,'中':2.,'沿':1.,'尖':1.}[k]
        p=p.copy()
        p[:,2]=14
        p[0,3]=1.
        p[1:,3]=1.+np.cumsum(np.linalg.norm(xy[:,2:]-xy[:,:2],axis=1)[:-1])
        return xy,w,p
    sheet._contact=touch
    original=sheet.Graphite.apply
    def deposit(self,q,m):
        xy,w,p=touch(m)
        box=sheet._bounds(xy,w)
        q.area=box
        original(self,q,m)
    sheet.Graphite.apply=deposit
    return bounded_renderer(glaze)


def render(rows, *, width=1600, height=900):
    if any(type(n) is not int or n < 64 for n in (width, height)):
        raise ValueError("design dimensions must be integers of at least 64")
    return run(rows, width, height, setup, travel=True)
