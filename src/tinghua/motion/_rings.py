"""Follow declared seams across ink loops while retaining pen breaks."""

import numpy as np


def _z(pts):
    return np.asarray(pts, float).view(complex).reshape(-1)


def _key(z):
    return complex(np.complex64(z))


def _area(q):
    return 0.5 * np.vdot(q[:-1] - q[0], q[1:] - q[0]).imag


class _Ring:
    """A closed ink loop with its original pen breaks and owning layers."""

    def __init__(self, pieces):
        self.pieces = pieces
        parts = [_z(item[2][0]) for item in pieces]
        self.cuts = np.cumsum([0] + [len(s) - 1 for s in parts])
        self.z = np.r_[np.concatenate([s[:-1] for s in parts]), parts[0][0]]
        self.length = abs(np.diff(self.z)).sum()
        self.sign = 1 if _area(self.z) >= 0 else -1


def _rings(faces):
    if len(faces) == 1:
        f = faces[0]
        loops = [_Ring([(f["name"], i, line) for i, line in enumerate(ring)]) for ring in f["contours"]]
    else:
        # Follow the ink across each seam, not the pen order around a half.
        groups = []
        for f in faces:
            groups.append(
                [(f["name"], i, line) for i, line in enumerate(f["contours"][0]) if not line[3]]
            )
        loops = []
        for item in groups[0]:
            end = _key(complex(*item[2][0][-1]))
            mates = [v for v in groups[1] if _key(complex(*v[2][0][0])) == end]
            if len(mates) != 1 or _key(complex(*mates[0][2][0][-1])) != _key(complex(*item[2][0][0])):
                from tinghua.topology import NeedsDrawing

                raise NeedsDrawing("ambiguous seam ends")
            mate = mates[0]
            loops.append(_Ring([item, mate]))
    return sorted(loops, key=lambda a: -abs(_area(a.z)))
