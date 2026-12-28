"""Optional path geometry in design units. No pen, material or scene assumptions."""
from bisect import bisect_right
from math import hypot, isfinite
from numbers import Real


def _numbers(values):
    values = tuple(values)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in values):
        raise ValueError("expected finite coordinates or offsets")
    return tuple(float(v) for v in values)


def _at(values, t):
    if len(values) == 1:
        return values[0]
    u = t * (len(values) - 1)
    i = min(int(u), len(values)-2)
    return values[i] + (values[i+1]-values[i]) * (u-i)


class Curve:
    """A smooth path sampled by approximate arc length. Offsets are signed."""
    def __init__(self, xy):
        xy = _numbers(xy)
        if len(xy) < 4 or len(xy) % 2:
            raise ValueError("need at least two x,y pairs")
        points = list(zip(xy[::2], xy[1::2]))
        if any(a == b for a,b in zip(points,points[1:])):
            raise ValueError("adjacent points must differ")
        # Cubic Hermite segments with chord-scaled endpoint tangents.
        dirs = []
        for a,b in zip(points,points[1:]):
            dx,dy = b[0]-a[0],b[1]-a[1]
            d = hypot(dx,dy)
            dirs.append((dx/d,dy/d))
        tangents = [dirs[0]] + [((a[0]+b[0])/2,(a[1]+b[1])/2)
                                for a,b in zip(dirs,dirs[1:])] + [dirs[-1]]
        self._points = [points[0]]
        self._s = [0.]
        for i,(a,b) in enumerate(zip(points, points[1:])):
            c,d = tangents[i:i+2]
            length = hypot(b[0]-a[0],b[1]-a[1])
            for j in range(1,33):
                t = j/32
                u = t*t*(3-2*t)
                v = length*t*(1-t)
                p = (a[0]*(1-u)+b[0]*u+v*((1-t)*c[0]-t*d[0]),
                     a[1]*(1-u)+b[1]*u+v*((1-t)*c[1]-t*d[1]))
                x,y = self._points[-1]
                self._s.append(self._s[-1]+hypot(p[0]-x,p[1]-y))
                self._points.append(p)
        self.length = self._s[-1]

    def _locate(self,t):
        target = self.length*t
        j = min(bisect_right(self._s,target),len(self._s)-1)
        a,b = self._points[j-1:j+1]
        f = (target-self._s[j-1])/(self._s[j]-self._s[j-1])
        return a[0]+f*(b[0]-a[0]),a[1]+f*(b[1]-a[1])

    def point(self,t,offset=0.):
        """A position at t in [0,1]. Positive offset is down on a rightward axis."""
        t,offset = _numbers((t,offset))
        if not 0 <= t <= 1:
            raise ValueError("expected t in [0,1]")
        return self._point(t, offset)

    def _point(self, t, offset):
        x,y = self._locate(t)
        if not offset:
            return x,y
        step = min(.01, .5/self.length)
        a,b = self._locate(max(0.,t-step)),self._locate(min(1.,t+step))
        dx,dy = b[0]-a[0],b[1]-a[1]
        d = hypot(dx,dy)
        if d < 1e-10:
            raise ValueError("undefined normal at a reversal, split the path")
        return x-dy*offset/d,y+dx*offset/d

    def track(self,offset=0.,start=0.,end=1.,n=12):
        """Return a flat xy path. Offsets interpolate over the selected interval."""
        if type(n) is not int or not 2 <= n <= 32:
            raise ValueError("expected 2..32 samples")
        start,end = _numbers((start,end))
        if not 0 <= start <= 1 or not 0 <= end <= 1 or start == end:
            raise ValueError("expected distinct start and end in [0,1]")
        v = _numbers([offset] if isinstance(offset,Real) else offset)
        if not v:
            raise ValueError("expected offsets")
        path = []
        for i in range(n):
            f = i/(n-1)
            x,y = self._point(end if i == n-1 else start+f*(end-start),_at(v,f))
            if not path or hypot(x-path[-2],y-path[-1]) >= .5:
                path.extend((x,y))
            elif i == n-1:
                while path and hypot(x-path[-2],y-path[-1]) < .5:
                    del path[-2:]
                path.extend((x,y))
        if len(path)<4:
            raise ValueError("segment too short for a stroke")
        return path
