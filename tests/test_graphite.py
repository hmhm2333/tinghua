"""Material behavior measured through the packed RGB drawing API."""
import unittest

import numpy as np

from tinghua.brush import Stroke, render
from tinghua.model import Canvas


PAGE = Canvas(96, 64, paper="graphite")
CORE = np.s_[58:70, 45:144, 1]


def line(pen="hb", *, key="a", xy=(10, 32, 86, 32), w=8, p=.55,
         rgb=(0, 0, 0), opacity=1):
    return Stroke(PAGE.mark(key, "study", xy, w, p, pen), rgb, opacity)


def view(*strokes, canvas=PAGE):
    data = render(iter(strokes), canvas)
    return np.frombuffer(data, np.uint8).reshape(*canvas.pixels[::-1], 3).astype(float)


class GraphiteTests(unittest.TestCase):
    def test_tooth_follows_design_coordinates(self):
        small = Canvas(96, 64, (96, 64), paper="graphite")
        wide = Canvas(96, 64, (222, 128), paper="graphite")
        for strokes in ([], [line()]):
            full = view(*strokes)
            np.testing.assert_array_equal(full, view(*strokes, canvas=wide)[:, 15:-15])
            reduced = full[:, :, 1].reshape(64, 2, 96, 2).mean(axis=(1, 3))
            native = view(*strokes, canvas=small)[:, :, 1]
            # Only measure the middle of a stroke. Its silhouette alone
            # could make two unrelated paper textures correlate well.
            a, b = [img[29:35, 18:76].ravel() for img in (reduced, native)]
            self.assertGreater(np.corrcoef(a, b)[0, 1], .9)
            self.assertLess(abs(a.mean() - b.mean()), 3)

    def test_pressure_reaches_valleys_and_tools_have_distinct_loads(self):
        paper = view()[CORE]

        def density(pen, p=.55):
            return paper - view(line(pen, p=p))[CORE]

        light = density("hb", .3)
        firm = density("hb", .95)
        self.assertGreater(firm.mean(), light.mean())
        self.assertGreater(np.corrcoef(paper.ravel(), light.ravel())[0, 1], .8)
        self.assertGreater(light.std()/light.mean(), 3*firm.std()/firm.mean())
        np.testing.assert_array_equal(density("ink"), density("hb"))
        self.assertGreater(density("coal").mean(), density("hb").mean())
        self.assertGreater(density("dry").std(), density("side").std())

    def test_lift_reveals_powder_hidden_beyond_rgb_saturation(self):
        stack = [line("coal", key=str(i), p=1) for i in range(32)]
        half = stack[:16]
        lift = line("lift", key="lift", p=1, opacity=.96)
        np.testing.assert_array_equal(view(*half)[CORE], view(*stack)[CORE])
        thin, thick = view(*half, lift)[CORE], view(*stack, lift)[CORE]
        self.assertGreater(thin.mean() - thick.mean(), 10)
        erase = line("lift", key="erase", p=1, rgb=(10, 0, 90))
        np.testing.assert_array_equal(view(*half, erase)[CORE], view()[CORE])

    def test_partial_lift_feathers_the_edge_and_preserves_the_layer(self):
        base = line(p=.75, w=12)
        lifted = view(base, line("lift", key="b", p=.6, w=6))
        gain = (lifted - view(base))[:, 48:144, 1].mean(axis=1)
        self.assertGreater(gain[64], 10)
        self.assertLess(gain[64], 45)
        self.assertGreater(gain[71], gain[74])
        self.assertGreater(gain[74], 0)
        self.assertEqual(gain[81], 0)

    def test_rubbing_transports_existing_tint_locally_in_stroke_direction(self):
        pencil = line(p=.85, w=2, xy=(48, 8, 48, 56), rgb=(165, 40, 19))
        rub = line("rub", key="b", w=10, p=1, rgb=(0, 0, 255))
        reverse = line("rub", key="b", w=10, p=1, xy=(86, 32, 10, 32))
        lift = line("lift", key="b", w=10, p=1)
        ahead = np.s_[60:68, 102:112]
        initial = view(pencil)
        moved = view(pencil, rub)
        gained = (initial[ahead] - moved[ahead]).mean(axis=(0, 1))
        self.assertGreater(gained[1], 20)
        self.assertGreater(gained[2], 2*gained[0])
        self.assertGreater(moved[60:68, 94:98].mean(), initial[60:68, 94:98].mean())
        self.assertLess(moved[ahead].mean(), view(pencil, reverse)[ahead].mean())
        np.testing.assert_array_equal(moved[:40], initial[:40])
        np.testing.assert_array_equal(view(pencil, lift)[ahead], initial[ahead])
        np.testing.assert_array_equal(view(rub, pencil), initial)

    def test_zero_opacity_changes_neither_paper_nor_next_stroke(self):
        skipped = [line(pen, key=pen, opacity=0)
                   for pen in ("hb", "coal", "side", "dry", "ink", "lift", "rub")]
        a, b = line("coal"), line(key="b", rgb=(20, 70, 165))
        np.testing.assert_array_equal(view(a, *skipped, b), view(a, b))
