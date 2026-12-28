"""Oil recipe 2. Separate transfer, relief, lighting and tool continuity."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tinghua import impasto, _opencl
from tinghua.actions import evaluate, paint
from tinghua.brush import Stroke, render
from tinghua.model import Canvas
from tinghua.work import Work


C = Canvas(120, 72, pixels=(240, 144), paper="oil", ground=(21, 38, 53))


def mark(key, xy, *, charge=None, tool="knife", owner="first", pen="blade",
         color=(229, 41, 19), opacity=1, pressure=1, width=10, angle=(1.57,)):
    s = Stroke(C.mark(key, owner, xy, width, pressure, pen), color, opacity, charge, angle)
    return paint(s, tool=tool), s


def load(kind, amount):
    return dict(kind=kind, id=kind, tool="knife", amount=amount), None


BASE = mark("base", [8, 24, 43, 24], width=17, charge=1)
SCRAPE = mark("scrape", [15, 24, 53, 24], charge=0, color=(0, 0, 245))
NEXT = mark("next", [65, 53, 106, 53], owner="second", color=(0, 0, 245))


class Oil(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, TINGHUA_DEVICE="cpu"))

    def test_empty_knife_picks_upstream_and_flattens_face(self):
        a = impasto._material([BASE], C, None)[0]
        b = impasto._material([BASE, SCRAPE], C, None)[0]
        center = np.s_[44:52, 44:80, 3]
        self.assertLess(b[center].mean(), a[center].mean())
        self.assertEqual(a[48, 101, 3], 0)
        self.assertGreater(b[48, 101, 3], 0)
        self.assertGreater(b[48, 101, 0], b[48, 101, 2])
        reverse = mark("reverse", [53, 24, 15, 24], charge=0)
        back = impasto._material([BASE, reverse], C, None)[0]
        self.assertEqual(back[48, 101, 3], 0)

    def test_tool_survives_owner_change_and_reload_clears_residue(self):
        def probe(next_pair, extra=()):
            state = impasto._material([BASE, SCRAPE, *extra, next_pair], C, None)[0]
            return state[106, 140]
        same = probe(NEXT)
        self.assertGreater(same[0], same[2])
        other = probe(mark("new", [65, 53, 106, 53], tool="new", charge=0))
        self.assertEqual(other[3], 0)
        self.assertEqual(probe(NEXT, [load("blot", 1)])[3], 0)
        blue = probe(NEXT, [load("dip", 1)])
        self.assertGreater(blue[2], blue[0])

    def test_dip_blot_and_charge_are_independent_of_pressure(self):
        s = mark("low", [35, 24, 70, 24], pressure=.3)
        a, info = impasto.render([load("dip", .75), load("blot", .25), s], C)
        b, explicit = impasto.render([mark("low", [35, 24, 70, 24], pressure=.3, charge=.5)], C)
        self.assertEqual((a, info["tools"]), (b, explicit["tools"]))
        self.assertTrue(0 < info["tools"]["knife"] < .5)
        self.assertEqual(impasto.render([s], C)[0], impasto.render([load("blot", 0), s], C)[0])
        self.assertEqual(impasto.render([], C)[0], impasto.render([load("dip", .5)], C)[0])
        self.assertEqual(impasto.render([mark("skip", [3, 3, 8, 8], opacity=0)], C)[1]["tools"], {})
        json.dumps(info, allow_nan=False)

    def test_multiscale_relief_and_light_leave_state_intact(self):
        state = impasto._material([BASE], C, None)[0]
        before = state.copy()
        ridge = state[15:81, 47, 3]
        self.assertGreater(len(np.unique(ridge)), 20)
        self.assertGreater(ridge[:9].max(), ridge[12:-12].mean())
        rgb = impasto._light(state, C, None)
        self.assertTrue(np.array_equal(before, state))
        self.assertNotEqual(rgb, impasto._ENCODE[state[:, :, :3]].tobytes())
        tiny = Canvas(1, 1, pixels=(1, 1), paper="oil", ground=(1, 9, 17))
        self.assertEqual(impasto.render([], tiny)[0], bytes(tiny.ground))

    def test_old_recipe_is_unchanged(self):
        rgb, info, errors = evaluate([paint(BASE[1])], C, 1, 0)
        self.assertEqual(rgb, render([BASE[1]], C))
        self.assertEqual((info["recipe"], errors), (1, []))

    def test_reopen_reject_and_continue(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "oil.th"
            w = Work.create(file, canvas=C, actions=[BASE[0], SCRAPE[0]])
            original = w.rgb
            draft = w.preview(w.actions+[load("blot", 1)[0], NEXT[0]])
            w.reject(draft)
            again = Work.open(file)
            self.assertEqual(again.rgb, original)
            d = again.preview(again.actions+[NEXT[0]])
            self.assertNotEqual(d.rgb, draft.rgb)
            again.accept(d)
            self.assertEqual(Work.open(file).rgb, impasto.render([BASE, SCRAPE, NEXT], C)[0])

    def test_invalid_input_and_device_errors(self):
        for rows in [[load("dip", -1)], [load("blot", 2)], [({"kind": "wet"}, None)]]:
            with self.assertRaises(ValueError):
                impasto.render(rows, C)
        with self.assertRaises(ValueError):
            impasto.render([], Canvas())
        with patch.object(_opencl, "_probe", return_value=(None, "no GPU")):
            with patch.dict(os.environ, TINGHUA_DEVICE="auto"):
                self.assertEqual(impasto.render([BASE], C)[1]["reason"], "no GPU")
            with patch.dict(os.environ, TINGHUA_DEVICE="gpu"), self.assertRaises(_opencl.Unavailable):
                impasto.render([BASE], C)
        with patch.object(_opencl, "select", return_value=(object(), None)), \
                patch.object(impasto, "_kernel", side_effect=RuntimeError("build failed")):
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                impasto.render([BASE], C)

    def test_gpu_cpu_replay(self):
        with patch.dict(os.environ, TINGHUA_DEVICE="auto"):
            device, reason = _opencl.select()
        if device is None:
            self.skipTest(reason)
        pairs = [BASE, SCRAPE, NEXT, load("dip", .8), load("blot", .2)]
        for i, pen in enumerate(("hog", "dry", "ink", "side", "lift")):
            pairs.append(mark("p"+str(i), [0, 0, 29, 21, 61, 22, 120, 38], pen=pen,
                              pressure=[.15, .84, .59], width=[1, 4, 9, 1], opacity=.69,
                              angle=[1.27, .35, .81]))
        rgb, cpu = impasto.render(pairs, C)
        with patch.dict(os.environ, TINGHUA_DEVICE="gpu"):
            result, gpu = impasto.render(pairs, C)
            with patch.object(impasto._kernel(), "run", side_effect=RuntimeError("dispatch failed")):
                with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
                    impasto.render(pairs, C)
            self.assertEqual((result, gpu), impasto.render(pairs, C))
        self.assertEqual(gpu["backend"], "gpu")
        self.assertEqual(gpu["device"], device.name)
        self.assertEqual(gpu["kernels"], gpu["contact_passes"] + gpu["material_passes"] + 1)
        self.assertEqual(gpu["material_passes"], 2 * gpu["strokes"])
        self.assertEqual(rgb, result)
        for key in ("state_sha256", "height_sum", "height_max", "tools", "picked"):
            self.assertEqual(cpu[key], gpu[key])
