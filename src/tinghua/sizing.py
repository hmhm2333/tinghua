"""Artist-defined resist paths. Bounds only limit storage, never the shape."""
import numpy as np

from .model import _numbers


def validate(a, canvas):
    if a.keys() != {'kind','id','xy'}:
        raise ValueError('size expects one closed xy path')
    xy = _numbers(a['xy'],8,8192,0,max(canvas.width,canvas.height),'size path')
    if len(xy)%2 or xy[:2]!=xy[-2:]:
        raise ValueError('size path must close explicitly')
    canvas.check(xy)
    pts = np.array(xy).reshape(-1,2)
    if np.linalg.matrix_rank(pts-pts[0])<2:
        raise ValueError('size path has no area')


class Resist:
    """Even-odd scan conversion with four vertical samples and exact span edges."""
    def __init__(self, xy, canvas):
        ox,oy,scale = canvas.transform
        points = np.array(xy,dtype=float).reshape(-1,2)*scale + (ox,oy)
        self.left,self.top = np.floor(points.min(axis=0)).astype(int)
        r,b = np.minimum(canvas.pixels, np.ceil(points.max(axis=0)).astype(int))
        self.field = np.zeros((b-self.top,r-self.left),np.uint8)
        x1,y1 = points[:-1].T
        x2,y2 = points[1:].T
        lo,hi = np.minimum(y1,y2),np.maximum(y1,y2)
        for j in range(b-self.top):
            # Integrate sub-pixel spans via their horizontal differences.
            delta = np.zeros(r-self.left+2)
            for offset in (.125,.375,.625,.875):
                y = j+self.top+offset
                hit = (lo<=y)&(hi>y)
                crosses = np.sort(x1[hit]+(y-y1[hit])*(x2[hit]-x1[hit])/(y2[hit]-y1[hit]))-self.left
                at = np.floor(crosses).astype(int)
                signs = np.ones(len(at))
                signs[1::2] = -1
                np.add.at(delta,at,signs*(1-(crosses-at)))
                np.add.at(delta,at+1,signs*(crosses-at))
            self.field[j] = np.rint(delta.cumsum()[:-2].clip(0,4)*63.75)

    def constrain(self, mass, ys, xs):
        l,t = max(xs.start,self.left), max(ys.start,self.top)
        r = min(xs.stop,self.left+self.field.shape[1])
        b = min(ys.stop,self.top+self.field.shape[0])
        result = np.zeros_like(mass)
        if r>l and b>t:
            region = np.s_[t-ys.start:b-ys.start,l-xs.start:r-xs.start]
            mask = self.field[t-self.top:b-self.top,l-self.left:r-self.left]
            result[region] = (mass[region].astype(np.uint64)*mask+127)//255
        return result


def fabric(canvas):
    from .stock import fields, _noise
    rgb, relief, pulp = fields(canvas)
    w,h = canvas.pixels
    ox,oy,scale = canvas.transform
    x = (np.arange(w)+.5-ox)*(2/scale)-.5
    for start in range(0,h,128):
        band = slice(start,min(start+128,h))
        y = (np.arange(start,band.stop)+.5-oy)*(2/scale)-.5
        bend = _noise(x,y,21,31,573)
        fibre = relief[band]/1024.
        warp = np.sin(1.91*x+.34*bend+.13*fibre)
        fill = np.cos(2.21*y[:,None]+.28*bend+.23*fibre)
        tint = (rgb[band,:,0].astype(float)-247)+1.25*warp+.88*fill+1.13*bend
        rgb[band] = np.rint((1+tint[...,None]/233)*(231,213,178)).clip(0,255)
    uptake = np.rint(4096+.55*relief+2.5*(pulp.astype(np.int32)-4096)).clip(1350,7168).astype(np.uint16)
    return rgb,relief,uptake
