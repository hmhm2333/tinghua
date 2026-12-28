"""Registered rectangular panels in design units. Screen overlap never creates a seam."""
from .decisions import rectangle
from .model import name

OPS={'panel','seam','press','unseam'}
SIDES=('front','back')


def _distance(x):
    if type(x) not in (float,int) or not 0<=x<=1000000:
        raise ValueError('invalid material distance')
    return x


def _size(p):
    x,y,r,b=p['box']
    return r-x,b-y


def locate(info,x,y):
    """All projected sheet locations, including overlapping surfaces."""
    _distance(x)
    _distance(y)
    out=[]
    for key,p in info['panels'].items():
        l,t,r,b=p['box']
        if l<=x<=r and t<=y<=b:
            out.append(dict(panel=key,side=p['side'],uv=[x-l if p['side']=='front' else r-x,y-t]))
    return out


def across(info,seam,panel,y):
    """A horizontal seam connects the right edge of left to the left edge of right."""
    s=info['seams'][name(seam)]
    if panel not in (s['left'],s['right']):
        raise ValueError('panel is not on seam')
    if not s['joined']:
        return None
    target=s['right'] if panel==s['left'] else s['left']
    width,height=_size(info['panels'][target])
    if _distance(y)>height:
        raise ValueError('outside seam')
    return dict(panel=target,uv=[0 if target==s['right'] else width,y])


def project(actions,canvas):
    from .actions import scalar,stroke_of
    if canvas.paper!='plain':
        raise ValueError('rectangular transfers currently require plain paper')
    panels,seams,links,sources={},{},{},{}
    issues,output=[],[]
    def put(row,key,side):
        a=dict(row)
        if key not in panels:
            issues.append(a['id']+': missing panel '+key)
            return
        p=panels[key]
        if side not in SIDES:
            raise ValueError('invalid material side')
        raw=stroke_of({k:v for k,v in a.items() if k!='show'},canvas)
        x,y,r,b=p['box']
        xy=list(raw.mark.xy)
        for i in range(0,len(xy),2):
            if xy[i]>r-x or xy[i+1]>b-y:
                raise ValueError('outside material panel')
            xy[i]=x+xy[i] if side=='front' else r-xy[i]
            xy[i+1]+=y
        sources[a['id']]=(row,key,side)
        if p['side']==side:
            output.append(dict(a,xy=xy))
    for a in actions:
        kind,k=a['kind'],a['id']
        if kind=='panel':
            if set(a)!={'kind','id','box','side'} or a['side'] not in SIDES:
                raise ValueError('expected panel box and side')
            panels[k]=dict(box=rectangle(a['box'],canvas),side=a['side'])
        elif kind=='seam':
            if set(a)!={'kind','id','left','right','gap'}:
                raise ValueError('invalid seam')
            left,right=name(a['left']),name(a['right'])
            if left not in panels or right not in panels:
                issues.append(k+': missing material panel')
                continue
            if left==right or _size(panels[left])!=_size(panels[right]):
                raise ValueError('expected equal registered panels')
            seams[k]=dict(left=left,right=right,joined=True,gap=_distance(a['gap']))
        elif kind=='unseam':
            if set(a)!={'kind','id','seam'}:
                raise ValueError('expected seam')
            seam=seams.get(name(a['seam']))
            if not seam or not seam['joined']:
                issues.append(k+': not joined')
            else:
                seam['joined']=False
        elif kind=='press':
            if set(a)!={'kind','id','seam','source','ratio','reach'}:
                raise ValueError('invalid press')
            seam=seams.get(name(a['seam']))
            source=name(a['source'])
            ratio=scalar(a['ratio'])
            reach=_distance(a['reach'])
            if seam is None or source not in sources:
                issues.append(k+': missing seam or source '+source)
                continue
            row,key,side=sources[source]
            if key not in (seam['left'],seam['right']) or row.get('pen')=='lift':
                raise ValueError('press requires paint on this seam')
            dst=seam['left'] if key==seam['right'] else seam['right']
            hit=seam['joined'] and seam['gap']<=reach
            links[k]=dict(source=source,panel=dst,side=side,contact=hit,
                          ratio=ratio if hit else 0)
            if hit:
                width,_=_size(panels[dst])
                xy=[width-v if i%2==0 else v for i,v in enumerate(row['xy'])]
                put(dict(row,id=k,xy=xy,opacity=row.get('opacity',1)*ratio),dst,side)
        elif kind=='paint' and 'panel' in a:
            row=dict(a)
            panel=name(row.pop('panel'))
            side=row.pop('side',None)
            put(row,panel,side)
        else:
            output.append(a)
    return output,issues,dict(panels=panels,seams=seams,prints=links)
