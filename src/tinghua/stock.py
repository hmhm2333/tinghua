"""Fixed stock sampled at pixel centres in design space.

The fibre grid has two sites per design unit. Colour, relief and sizing
are separate fields, so changing a ground never changes a contact.
"""
from statistics import NormalDist

import numpy as np

from ._oil import _ground
from .brush import _ENCODE


# A normal quantile table avoids a sequential random stream and any
# dependency on the number of pixels in preceding bands or other sheets.
_normal = NormalDist().inv_cdf
_NORMAL = np.array([_normal((i + .5) / 4096) for i in range(4096)], np.float32)
_XUAN = np.rint(np.minimum(255, np.arange(256)[:, None] *
                           np.array([247, 242, 228]) / 233)).astype(np.uint8)


def _axis(position):
    """Knot coordinates and interpolation weights, bounded by raster size."""
    cell = np.floor(position).astype(np.int64)
    t = (position - cell).astype(np.float32)
    if not t.any():
        return cell.astype(np.uint32), None
    # Interpolate independent sites at constant variance. Otherwise the
    # tooth vanishes at half-sample offsets, especially on a 1x preview.
    norm = np.sqrt((1-t)**2 + t*t)
    if cell[-1] - cell[0] < 2 * len(cell):
        knots = np.arange(cell[0], cell[-1]+2)
        index = cell - cell[0]
    else:
        # A very small preview may skip millions of unsampled sites.
        knots = np.column_stack((cell, cell+1)).ravel()
        index = np.arange(len(cell)) * 2
    return knots.astype(np.uint32), (index, (1-t)/norm, t/norm)


def _noise(x, y, sx, sy, key):
    """Independent stationary fibres at a given spacing on the 2x grid."""
    u, cols = _axis(x / sx)
    v, rows = _axis(y / sy)
    # Unsigned 32-bit lattice mixing, independent of the frame stride.
    h = (u * 0x92D68CA3) ^ (v[:, None] * 0xB5297A4D) ^ key
    h ^= h >> 16
    h *= 0x7FEB352D
    h ^= h >> 15
    h *= 0x846CA68B
    h ^= h >> 16
    value = _NORMAL[h >> 20]
    if cols is not None:
        i, a, b = cols
        value = np.take(value, i, 1)*a + np.take(value, i+1, 1)*b
    if rows is not None:
        j, a, b = rows
        value = value[j]*a[:, None] + value[j+1]*b[:, None]
    return value


def _paper(x, y, graphite):
    # B2's grey base combines body tone with clipped grain. Short dents
    # affect both reflection and contact, while the fine tones differ.
    fine = _noise(x, y, 1, 1, 1729)
    dent = _noise(x, y, 2.6, 3.1, 3113)
    tip = _noise(x, y, 1, 1, 1117)
    lint = _noise(x, y, 4.4, 9.6, 56541)
    height = .76*tip + .50*dent - .22*fine + .35*lint
    tone = .74*_noise(x, y, 1, 1, 903111) + .60*_noise(x, y, 2.7, 3.6, 6785111) + .33*lint
    grain = (.80*fine + .52*dent + .30*lint) * (1.79*4.75)
    body = 9.7*tone - 2.45*np.maximum(-tone-.82, 0)**2
    base = np.clip(233 + .67*(body + np.clip(grain, -10, 10)), 18, 252)
    if graphite:
        return np.rint(base)[..., None], height, 1.
    # Xuan retains only part of the graphite contrast. Longer pulp scales
    # affect both transmitted colour and local uptake of water.
    cloud = _noise(x, y, 28, 21, 94013)
    coarse = _noise(x, y, 74, 64, 2381)
    shade = 233 + .34*(base-233) + 1.2*lint + .83*cloud + .88*coarse
    uptake = 1 + .014*height + .033*lint + .052*cloud + .027*coarse
    index = np.rint(shade).clip(0, 255).astype(np.uint8)
    return np.take(_XUAN, index, axis=0), height, uptake


def _weave(x, y, ground):
    """Interlaced warp and weft with slow wander and fine surface grit."""
    u = ((x % 9.4)*(2*np.pi/4.7)).astype(np.float32) + .55*_noise(x, y, 16, 48, 4999)
    v = ((y[:, None] % 10.6)*(2*np.pi/5.3)).astype(np.float32) + .55*_noise(x, y, 52, 13, 7001)
    warp, weft = np.cos(u), np.cos(v)
    # Alternate the upper strand at successive crossings.
    over = np.cos(.5*u)*np.cos(.5*v)
    thread = .82*(warp + weft) + .65*over*(warp - weft)
    grit = _noise(x, y, 1.4, 1.6, 77191)
    height = .39*thread + .94*grit
    shade = np.rint(2.1*thread + .55*grit)[..., None]
    return np.clip(ground + shade, 0, 255), height, 1.


def fields(canvas):
    """Return contiguous sRGB8, signed Q10 relief (high positive), Q12 uptake."""
    w, h = canvas.pixels
    ox, oy, scale = canvas.transform
    rgb = np.empty((h, w, 3), np.uint8)
    relief = np.empty((h, w), np.int16)
    absorb = np.empty((h, w), np.uint16)
    oil = canvas.paper == "oil"
    if oil:
        ground = _ENCODE[_ground(canvas)]
    x = (np.arange(w) + .5 - ox) * (2 / scale) - .5
    rows = 131072 // w
    for top in range(0, h, rows):
        bottom = min(h, top + rows)
        y = (np.arange(top, bottom) + .5 - oy) * (2 / scale) - .5
        if oil:
            colour, height, uptake = _weave(x, y, ground)
        else:
            colour, height, uptake = _paper(x, y, canvas.paper == "graphite")
        rgb[top:bottom] = colour
        relief[top:bottom] = np.rint(height * (.74 * 1024))
        absorb[top:bottom] = np.clip(np.rint(uptake * 4096), 1516, 7372)
    return rgb, relief, absorb
