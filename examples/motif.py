"""Two wave clusters and a free stroke. Pass a fresh .th path (wet-oil GPU)."""
from pathlib import Path
import sys

from tinghua.motif import Motifs
from tinghua.painting import Painting
from tinghua.studies.palettes import oil
from tinghua.work import Work


def wave(c, x, y, length, color, w):
    x = max(0, min(474, x - length/2))
    length = min(length, 480-x)
    y = min(356, y)
    h = c.rng.uniform(-1, 1) * (.5 + (y-206)/52)
    v = c.rng.uniform(-.65, .65) * w
    oil.turn(c, color, [x, y, x+.43*length, min(359, y+v),
                        x+length, min(359, y+h)], w)


def cluster(c, n, x, y, rx, ry, length, w, colors):
    palette = c.palette(colors)
    uniform = c.rng.uniform
    for _ in range(n):
        u = uniform(-1, 1)
        c.use('wave', x=x+u*rx, y=y+uniform(-1, 1)*ry*(1-.65*u*u),
              length=length*uniform(.45, 1.35), color=c.rng.choice(palette),
              w=max(1, w*uniform(.45, 1.2)))


def compose():
    painting = Painting('wet-oil', 480, 360)
    motifs = Motifs(painting, seed=4)
    motifs.define('wave', wave)
    motifs.define('cluster', cluster)
    motifs.palette('sea', ['#645E83', '#806F95', '#736995', '#575D87'])
    motifs.call('left', 'cluster', n=35, x=19, y=224, rx=88, ry=13,
                length=22, w=2.5, colors='sea')
    painting.stroke('厚', '#ED9679', [76, 224, 98, 222], 2, .8, id='glint')
    motifs.palette('sea', ['#765E83', '#956F95', '#886A95', '#666486'])
    motifs.call('right', 'cluster', n=31, x=456, y=219, rx=89, ry=10,
                length=19, w=2, colors='sea')
    return painting, motifs


def main(path):
    painting, motifs = compose()
    work = painting.save(path)
    change = motifs.redo('left', n=34)
    trial = work.preview(change.actions)
    if trial.conflicts:
        raise ValueError(trial.conflicts)
    work.accept(trial)
    change.apply()
    replay = Work.open(path)
    assert replay.actions == motifs.data()['actions'] and replay.rgb == trial.rgb
    replay.export(path.with_suffix('.png'))
    print(len(replay.actions), change.edits)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
