"""宣纸、笔锋和局部水分更新。所有可变状态属于本次绘制。"""
import cv2
import numpy as np

from ..base import _contact, _fibres

WIDTH_FACTOR = dict(泼=12, 破=8, 渴=4, 擦=1, 枯=4, 点=1, 扫=4, 写=1, 勾=1, 运=4)
WATER = dict(泼=9.1, 破=5.6, 扫=2.3, 点=1.23, 枯=0., 写=1.02, 擦=0., 渴=0., 运=3.6)


def xuan(base):
    h, base0 = _fibres(base)

    def pulp(a, b):
        t = cv2.GaussianBlur(h, (0, 0), a, sigmaY=b)
        return t / t.std()

    lint = pulp(1.2, 2.8)
    cloud = pulp(8., 6.)
    coarse = pulp(21., 18.)
    absorb = np.clip(1. + .014*h + .033*lint + .052*cloud + .027*coarse, .37, 1.8)
    ridges = .61*h + .45*lint + .24*cloud
    tone = 233 + (base0-233)*.34 + 1.2*lint + .83*cloud + .88*coarse
    return h*.74, tone, absorb, ridges


def touch(mark):
    k = mark.brush
    xy, w, p = _contact(mark)
    if k in '泼破':
        width = np.interp(np.linspace(0, 1, len(w)+1), np.linspace(0, 1, len(mark.w)), mark.w)
        w = (w*.38 + width[:-1, None]*1.24).astype('f')
    w = w * WIDTH_FACTOR[k]
    if k in '渴擦枯':
        p[:, 2] = 14
        p[:, 3] = 1 + np.r_[0, np.cumsum(np.linalg.norm(xy[:-1, :2]-xy[:-1, 2:], axis=1))]
        w[:, ::2] *= 1.22
        w[:, 1::2] *= .8
    elif k == '勾':
        p[:, 2] = 15
    return xy, w*1.5, p


def split_ink(xy, w, box, sl, d):
    # The split follows the sampled line, including wrist movement.
    axis = int(abs(xy[-1, 2]-xy[0, 0]) < abs(xy[-1, 3]-xy[0, 1]))
    a, b = xy[:, axis], xy[:, 1-axis]
    width = (w[:, 0]+w[:, 1])*.5
    if a[0] > a[-1]:
        a, b, width = a[::-1], b[::-1], width[::-1]
    if np.any(np.diff(a) <= 0):
        raise ValueError('散锋须顺着单向行笔')
    y = box[0].start + sl[0].start
    x = box[1].start + sl[1].start
    yy, xx = np.ogrid[y:y+d.shape[0], x:x+d.shape[1]]
    u, v = (xx, yy) if not axis else (yy, xx)
    span = np.interp(u, a, width).astype('f')
    pos = (v-np.interp(u, a, b)).astype('f')
    t = np.clip((u-a[0])/(a[-1]-a[0]), 0, 1)
    if xy[0, axis] > xy[-1, axis+2]:
        t = 1-t
    s = pos/(span+1.8)
    split = np.interp(t, [0, .21, .54, .8, 1], [.21, .85, .62, 1, .13])
    exposed = np.minimum(np.abs(s-.46+.23*t)-.11*split, np.abs(s+.53-.11*t)-.16*split)
    exposed = np.minimum(exposed, np.abs(s+.12-.19*t)-.042*split+.074*t)
    return np.clip(.54+10*exposed+.22*d, .025, 1.32)


def modulate(q, box, k, xy, w, absorb, ridges, water, *, moisture=None):
    """Shape a Q16 contact and update wetness, independently of pigment depth.

    None retains the historical brush rules. Explicit 0..1 controls fresh
    water on every brush, including a dry tip meeting an already wet sheet.
    """
    if moisture is None and k == '勾':
        return
    x, y, w0, h0 = cv2.boundingRect(cv2.compare(q, 0, cv2.CMP_GT))
    if not w0:
        return
    if moisture is None:
        wet = WATER[k]
        r = min(wet*1.35, .24*w.max())
    else:
        # Scale after the nib-width cap so thin contacts also change width.
        wet = WATER.get(k) or WATER['扫']
        r = moisture * max(1.4, min(wet*1.35, .24*w.max()))
    rim = int(3*r+4)
    sl = np.s_[max(0, y-rim):y+h0+rim, max(0, x-rim):x+w0+rim]
    a = q[sl]
    f = absorb[box][sl]
    d = ridges[box][sl]
    m0 = a.astype('f')/65536.
    if wet:
        paper = water[box][sl]
        light = cv2.GaussianBlur(m0, (0, 0), max(.51, r*.31))
        pool = cv2.GaussianBlur(light*f, (0, 0), max(.62, r), sigmaY=max(.52, r*.8))
        g = .26 + .5*paper
        amount = m0*.19 + light*(.81-g) + pool*g
        amount *= f**(.78 if k in '泼破' else .42)
        if k in '泼破':
            amount *= np.clip(.985+.051*d+.25*(pool-light)+.085*(f-1), .7, 1.27)
        if k == '写':
            amount *= np.clip(.86+.21*d, .21, 1.36)*.72
        if moisture is not None:
            amount = m0 + (amount-m0)*(moisture + (1.-moisture)*paper)
            # Fill only the remaining capacity. No drying at the box edges.
            paper += (1.-paper)*np.minimum(1., pool*.45)*moisture
        elif k in '泼破扫运':
            paper[:] = np.minimum(1., paper*.88+pool*.45)
    else:
        amount = (.31*m0+.69*cv2.GaussianBlur(m0, (0, 0), 1.17))*np.clip(1.+d*.28, .12, 1.6)
    if k == '枯':
        amount *= split_ink(xy, w, box, sl, d)
    a[:] = np.rint(amount*65536.)
