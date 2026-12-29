from functools import lru_cache
import cv2
import numpy as np
from .base import bounded_renderer, run


def setup(sheet, glaze):
    absorb, ridges = None, None
    fibres=sheet._fibres
    def xuan(base):
        nonlocal absorb, ridges
        h,base0=fibres(base)
        def pulp(a,b):
            t=cv2.GaussianBlur(h,(0,0),a,sigmaY=b)
            return t/t.std()
        lint=pulp(1.2,2.8)
        cloud=pulp(8.,6.)
        coarse=pulp(21.,18.)
        absorb=np.clip(1.+.014*h+.033*lint+.052*cloud+.027*coarse,.37,1.8)
        ridges=.61*h+.45*lint+.24*cloud
        return h*.74,233+(base0-233)*.34+1.2*lint+.83*cloud+.88*coarse
    sheet._fibres=xuan
    glaze._PALETTE=np.rint(np.minimum(255,np.arange(256)[:,None]*np.array([[18,26,54]])/233)).astype('uint8')
    native=sheet._contact
    @lru_cache(12)
    def touch(m):
        if m.brush not in ('片', '泼', '破', '渴', '擦', '枯', '点', '扫', '写', '勾', '蜡') or m.params:
            raise ValueError("unknown brush or options for this stock")
        k=m.brush
        if k=='片':
            if len(m.xy)!=4: raise ValueError('foil must have two points')
            # 定宽圆端段直接连接两端，不加腕偏。
            xy=np.asarray(m.xy,dtype='f').reshape(1,4)*2
            width=m.w[0]*6*3/.99
            w=np.full((1,4),width,dtype='f')
            length=np.linalg.norm(xy[0,2:]-xy[0,:2])
            p=np.array([[1.,1.,15.,max(1.,width/length)]],dtype='f')
            return xy,w,p
        xy,w,p=native(m)
        p=p.copy()
        w=(w*.38+np.repeat(np.interp(np.linspace(0,1,len(w)+1),np.linspace(0,1,len(m.w)),m.w)[:,None],2,axis=1)[:-1].repeat(2,1)*1.24).astype("f") if k in "泼破" else w
        w=w*dict(泼=12,破=8,渴=4,擦=1,枯=4,点=1,扫=4,写=1,勾=1,蜡=2)[k]
        if k=='蜡':
            p[:,2]=14
            p[:,3]=1+np.r_[0,np.cumsum(np.linalg.norm(xy[:-1,:2]-xy[:-1,2:],axis=1))]
        elif k in '渴擦枯':
            p[:,2]=14
            p[:,3]=1+np.r_[0,np.cumsum(np.linalg.norm(xy[:-1,:2]-xy[:-1,2:],axis=1))]
            w[:,::2]*=1.22
            w[:,1::2]*=.8
        elif k=='勾':p[:,2]=15
        return xy,w*1.5,p
    sheet._contact=touch
    original=sheet.Graphite.apply
    def split_ink(xy,w,box,sl,d):
        # 散锋。按实际接触中心线辨横竖，主轴单向，笔腹的三个开叉随提按分开、合拢。
        axis=int(abs(xy[-1,2]-xy[0,0])<abs(xy[-1,3]-xy[0,1]))
        a=xy[:,axis]
        b=xy[:,1-axis]
        width=(w[:,0]+w[:,1])*.5
        if a[0]>a[-1]:a,b,width=a[::-1],b[::-1],width[::-1]
        if np.any(np.diff(a)<=0):raise ValueError('散锋须顺着单向行笔')
        dy,dx=box
        yy,xx=np.ogrid[dy.start+sl[0].start:dy.start+sl[0].start+d.shape[0],dx.start+sl[1].start:dx.start+sl[1].start+d.shape[1]]
        u,v=(xx,yy) if not axis else (yy,xx)
        span=np.interp(u,a,width).astype('f')
        pos=(v-np.interp(u,a,b)).astype('f')
        t=np.clip((u-a[0])/(a[-1]-a[0]),0,1)
        if xy[0,axis]>xy[-1,axis+2]:t=1-t
        s=pos/(span+1.8)
        # 三处笔毫蓄水不同，中央重墨带与旁支错开。
        split=np.interp(t,[0,.21,.54,.8,1],[.21,.85,.62,1,.13])
        exposed=np.minimum(np.abs(s-.46+.23*t)-.11*split,np.abs(s+.53-.11*t)-.16*split)
        exposed=np.minimum(exposed,np.abs(s+.12-.19*t)-.042*split+.074*t)
        return np.clip(.54+10*exposed+.22*d,.025,1.32)
    def deposit(self,q,m):
        xy,w,p=touch(m)
        box=sheet._bounds(xy,w)
        q.area=box
        original(self,q,m)
        k=m.brush
        if k in ('勾','蜡','片'):return
        a=np.asarray(q)[box]
        x,y,w0,h0=cv2.boundingRect(cv2.compare(a,0,cv2.CMP_GT))
        if not w0:return
        wet={'泼':9.1,'破':5.6,'扫':2.3,'点':1.23,'枯':0.,'写':1.02,'擦':0.,'渴':0.}[k]
        r=min(wet*1.35,.24*w.max())
        rim=int(3*r+4)
        y0,x0=max(0,y-rim),max(0,x-rim)
        sl=np.s_[y0:y+h0+rim,x0:x+w0+rim]
        a=a[sl]
        f=absorb[box][sl]
        d=ridges[box][sl]
        m0=a.astype('f')/65536.
        if wet:
            if not hasattr(self,'wet'):self.wet=np.zeros(q.shape,'f')
            paper=self.wet[box][sl]
            # 前一遍的笔痕使宣纸更易吃水，干区保持硬边。
            light=cv2.GaussianBlur(m0,(0,0),max(.51,r*.31))
            pool=cv2.GaussianBlur(light*f,(0,0),max(.62,r),sigmaY=max(.52,r*.8))
            g=.26+.5*paper
            amount=m0*.19+light*(.81-g)+pool*g
            amount*=f**(.78 if k in '泼破' else .42)
            if k=='写':amount*=np.clip(.86+.21*d,.21,1.36)*.72
            if k in '泼破扫':
                paper[:]=np.minimum(1.,paper*.88+pool*.45)
        else:
            amount=(.31*m0+.69*cv2.GaussianBlur(m0,(0,0),1.17))*np.clip(1.+d*.28,.12,1.6)
        if k=='枯':amount*=split_ink(xy,w,box,sl,d)
        a[:]=np.rint(amount*65536.)
    sheet.Graphite.apply=deposit
    return bounded_renderer(glaze)


def render(rows, *, width=1920, height=1080):
    if any(type(n) is not int or n < 64 for n in (width, height)):
        raise ValueError("design dimensions must be integers of at least 64")
    return run(rows, width, height, setup, travel=True)
