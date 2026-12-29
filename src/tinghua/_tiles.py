"""Bin stroke segments into 16-pixel tiles. Keep stable order within each tile."""
import numpy as np


def _tiles(ends, box):
    l,t,r,b = box
    a,bp = ends[:,0], ends[:,1]
    pad = np.maximum(a[:,2], bp[:,2])[:,None]+.5
    lo = np.minimum(a[:,:2], bp[:,:2])-pad
    hi = np.maximum(a[:,:2], bp[:,:2])+pad
    x,y = ((lo.clip((l,t),(r-1,b-1))-(l,t)).astype(np.int32)//16).T
    u,v = ((hi.clip((l,t),(r-1,b-1))-(l,t)).astype(np.int32)//16).T
    return x,y,u-x+1,v-y+1


def _bins(layout, box):
    x,y,w,h = layout
    l,t,r,b = box
    across,down = (r-l+15)//16,(b-t+15)//16
    counts = w*h
    starts = np.cumsum(counts,dtype=np.int32)-counts
    ids = np.repeat(np.arange(len(x),dtype=np.int32), counts)
    local = np.arange(len(ids),dtype=np.int32)-starts[ids]
    tile = (y[ids]+local//w[ids])*across+x[ids]+local%w[ids]
    spans = np.bincount(tile,minlength=across*down)
    ranges = np.empty(len(spans)+1, np.int32)
    ranges[0] = 0
    np.cumsum(spans,out=ranges[1:])
    return ranges,ids[tile.argsort(kind='stable')]


def paint(engine, paper, items, canvas, box):
    from .brush import _stroke_path, _grain, _DECODE
    l,t,r,b = box
    grain = None

    def batch(paths, colors, opacities, region):
        nonlocal grain
        left,top,right,bottom = region
        ends = np.concatenate(paths)
        layout = _tiles(ends, region)
        # Bound the temporary index even with long diagonals or a very wide nib.
        if (layout[2]*layout[3]).sum() > 2_000_000:
            if len(paths)>1:
                k = len(paths)//2
                batch(paths[:k],colors[:k],opacities[:k],region)
                batch(paths[k:],colors[k:],opacities[k:],region)
                return
            if right-left >= bottom-top:
                mid = (left+right)//2
                parts = ((left,top,mid,bottom),(mid,top,right,bottom))
            else:
                mid = (top+bottom)//2
                parts = ((left,top,right,mid),(left,mid,right,bottom))
            for part in parts:
                batch(paths,colors,opacities,part)
            return
        ranges, order = _bins(layout,region)
        ids = np.repeat(np.arange(len(paths),dtype=np.int32), [len(p) for p in paths])
        a,bp = ends[:,0],ends[:,1]
        flip = (a[:,0]>bp[:,0]) | ((a[:,0]==bp[:,0]) & (a[:,1]>bp[:,1]))
        ends[flip] = ends[flip,::-1]
        paints = np.array(colors,np.uint32)
        paints[:,:3] = _DECODE[paints[:,:3]]
        if paints[:,3].any():
            if grain is None:
                grain = _grain(*canvas.pixels)
            tooth,fibers,drift = grain
            surface = np.stack((tooth[top:bottom,left:right],drift[top:bottom,left:right]),axis=2)
        else:
            surface = fibers = np.zeros(2,np.float32)
        target = paper[top-t:bottom-t,left-l:right-l]
        patch = np.ascontiguousarray(target)
        engine.run(patch,[ends,ids,paints,np.array(opacities,np.float32),ranges,order,
                          surface,fibers],(right-left,bottom-top,left,top))
        if patch is not target:
            target[:] = patch

    paths,colors,opacities = [],[],[]
    segments = 0
    for s in items:
        if not s.opacity:
            continue
        path = _stroke_path(s,canvas)
        paths.append(np.stack((path[:-1],path[1:]),axis=1))
        rgb = (255,255,255) if s.mark.pen=='lift' else s.rgb
        colors.append((*rgb,{'side':1,'dry':2}.get(s.mark.pen,0)))
        opacities.append(s.opacity*255)
        segments += len(path)-1
        if segments>=65536:
            batch(paths,colors,opacities,box)
            paths,colors,opacities = [],[],[]
            segments = 0
    if paths:
        batch(paths,colors,opacities,box)
