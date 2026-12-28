"""Project spatial pen paths into visible editable pencil contacts."""
from math import ceil, cos, radians, sin, isfinite

import numpy as np

from ..brushes import pencil, spaced


def rotation(i, degrees):
    c, s = cos(radians(degrees)), sin(radians(degrees))
    a, b = (i+1) % 3, (i+2) % 3
    m = np.eye(3)
    m[a, a] = m[b, b] = c
    m[a, b], m[b, a] = -s, s
    return m


def curve(values, t):
    return np.interp(t, np.linspace(0, 1, len(values)), values)


def sample(row, camera, center):
    pts = np.array(row["xyz"]) @ camera.T
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2 or not np.isfinite(pts).all():
        raise ValueError("expected at least two finite 3D points")
    length = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    if np.any(np.diff(length) <= 0):
        raise ValueError("adjacent spatial points must differ")
    t = np.linspace(0, 1, ceil(length[-1]/1.2)+1)
    pos = np.array([np.interp(t, length/length[-1], a) for a in pts.T]).T
    pos[:, :2] += center
    yaw, tilt = [np.radians(curve(row[k], t)) for k in ("yaw", "tilt")]
    normal = np.c_[np.sin(yaw)*np.cos(tilt), -np.sin(tilt), np.cos(yaw)*np.cos(tilt)] @ camera.T
    tangent = np.gradient(pos, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    facing = normal[0, 2]
    normal -= tangent * (tangent*normal).sum(1, keepdims=True)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    return pos, normal, tangent, facing, t


def reserve(field, radius, pos, normal, tangent):
    # A small patch under each source stroke hides more distant lines. Trim
    # it along the tangent so the end of the brush cannot plug a handle.
    if radius == 0:
        return
    for (x,y,z), (a,b,h), (tx,ty,tz) in zip(pos[::2], normal[::2], tangent[::2]):
        if abs(h) < .065:
            continue
        x, y, z = x-2*a, y-2*b, z-2*h-1.8
        l, r = max(0, int(x-radius)), min(field.shape[1], ceil(x+radius))
        top, bottom = max(0, int(y-radius)), min(field.shape[0], ceil(y+radius))
        if l >= r or top >= bottom:
            continue
        dy, dx = np.ogrid[top:bottom, l:r]
        dx, dy = dx-x, dy-y
        dz = -(a*dx + b*dy)/h
        dist = dx*dx + dy*dy + dz*dz
        inside = (dist <= radius**2) & (abs(tx*dx + ty*dy + tz*dz) <= 2.45)
        patch = field[top:bottom, l:r]
        np.maximum(patch, z+dz-.009*dist, out=patch, where=inside)


def project(canvas, rows, angle, *, pitch=-19):
    """Orthographic view in degrees. Source coordinates are relative to the center.

    The caller chooses a radius for occlusion and a clearance for the same group.
    No names or specific subjects are used to interpret depth. View changes
    require the original spatial paths, not just the projected strokes.
    """
    camera = rotation(0, pitch) @ rotation(1, -angle)
    center = (canvas.width / 2, canvas.height / 2)
    fields = {}
    marks = []
    for row in rows:
        pad = row.get("clearance", 0)
        if any(type(n) not in (int, float) or not isfinite(n) or n < 0
               for n in (pad, row["radius"])):
            raise ValueError("expected non-negative finite radius and clearance")
        group = row["group"]
        if group not in fields:
            fields[group] = np.full((canvas.height, canvas.width), -np.inf)
        pos, normal, tangent, facing, t = sample(row, camera, center)
        reserve(fields[group], row["radius"], pos, normal, tangent)
        marks.append((row, pos, facing, t))

    for row, pos, facing, t in marks:
        strength = 1.
        if row["face"]:
            strength = np.clip((facing+.34)/.58, 0, 1)
        if row["edge"]:
            strength *= .095+.905*np.exp(-.5*(facing/.245)**2)
        if strength < .025:
            continue
        pad = row.get("clearance", 0)
        inside = ((pos[:, 0] >= 0) & (pos[:, 0] <= canvas.width) &
                  (pos[:, 1] >= 0) & (pos[:, 1] <= canvas.height))
        x, y = np.rint(pos[inside, :2]).astype(int).T
        x = x.clip(0, canvas.width-1)
        y = y.clip(0, canvas.height-1)
        front = np.maximum.reduce([f[y,x] - (pad if k == row["group"] else 0)
                                   for k, f in fields.items()])
        visible = inside.copy()
        visible[inside] = pos[inside, 2] + row["radius"] >= front
        # Keep separate visible intervals. Never bridge an occluded gap.
        cuts = np.flatnonzero(np.diff(np.r_[False, visible, False])).reshape(-1, 2)
        for i, j in cuts:
            if j-i < 2:
                continue
            ids = np.linspace(i, j-1, min(j-i, 32)).round().astype(int)
            xy = pos[ids, :2]
            kept = spaced(xy)
            if len(kept) == 1:
                # A foreshortened contact still leaves a dab. Use the minimum
                # segment length along its principal displacement.
                delta = xy - xy[0]
                direction = delta[np.argmax(np.linalg.norm(delta, axis=1))]
                distance = np.linalg.norm(direction)
                axis = direction / distance if distance else np.array([1., 0.])
                path = xy.mean(0) + np.array([[-.25], [.25]]) * axis * 1.001
            else:
                path = xy[kept]
            if (path.min() < 0 or path[:,0].max() > canvas.width
                        or path[:,1].max() > canvas.height):
                continue
            yield from pencil(canvas, f"t{row['id']}.{i}", row["group"], path,
                              curve(row["w"], t[ids]), curve(row["p"], t[ids]), row["pen"],
                              load=strength)
