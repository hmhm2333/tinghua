"""Direct ink replay checks. Set TINGHUA_DEVICE=gpu for the OpenCL cases."""
import os
import unittest
from unittest.mock import patch

from tinghua.atelier.ink import render


def line(**changes):
    row = dict(id='a', owner='test', brush='破', pen='ink',
               xy=[7, 31, 54, 28], w=[.4, 1, .3], p=[.2, .73, .25],
               load=dict(mode='opaque', depth=1, pigment=dict(k=[2]*3, s=[.1]*3)))
    return {**row, **changes}


class InkDevice(unittest.TestCase):
    def test_cpu_refused(self):
        with patch.dict(os.environ, TINGHUA_DEVICE='cpu'):
            with self.assertRaisesRegex(ValueError, 'OpenCL GPU'):
                render([], width=64, height=64)


@unittest.skipUnless(os.getenv('TINGHUA_DEVICE') == 'gpu', 'requires NVIDIA OpenCL and atelier extras')
class InkReplay(unittest.TestCase):
    def test_sizes_edges_and_isolation(self):
        first = None
        for w, h in ((64, 107), (107, 64), (64, 107)):
            row = line(brush='勾', xy=[0, 0, w, h], w=[2], p=[1])
            rgb, info = render([row], width=w, height=h)
            self.assertEqual(info['pixels'], [2*w, 2*h])
            self.assertEqual(len(rgb), 12*w*h)
            self.assertLess(max(rgb[-3:]), 150)
            if first is None:
                first = rgb, info
            elif w == 64:
                self.assertEqual((rgb, info), first)

    def test_brushes_water_and_revision(self):
        def draw(*marks):
            return render(list(marks), width=64, height=64)

        blank, paper = draw()
        samples = set()
        for brush in '泼破扫点写渴擦枯勾':
            with self.subTest(brush=brush):
                rgb, info = draw(line(brush=brush))
                self.assertNotEqual(rgb, blank)
                self.assertEqual(info['wet_sha256'] != paper['wet_sha256'], brush in '泼破扫')
                samples.add(rgb)
        self.assertEqual(len(samples), 9)
        first = line()
        last = line(id='b', brush='写', xy=[28, 8, 32, 58])
        original = draw(first, last)
        revised = draw(dict(first, p=[.12]), last)
        self.assertNotEqual(original[0], revised[0])
        self.assertNotEqual(original[1]['wet_sha256'], revised[1]['wet_sha256'])
        self.assertEqual(draw(first, last), original)

    def test_pen_profiles(self):
        images = {render([line(brush='写', pen=pen)], width=64, height=64)[0]
                  for pen in ('hb', 'side', 'ink', 'coal', 'nib', 'dry')}
        self.assertEqual(len(images), 6)

    def test_invalid_input(self):
        for w, h in ((63, 64), (64, 63), (64., 64), (64, True)):
            with self.subTest(width=w, height=h), self.assertRaises(ValueError):
                render([], width=w, height=h)
        for changes in (dict(xy=[1, 1, 65, 70]), dict(xy=[0, 1, 64, 81]),
                        dict(xy=[0, 0, 1, 1, 2]), dict(xy=[3, 3, 3.49, 3]),
                        dict(w=[14.1]), dict(p=[.014]), dict(pen='lift'),
                        dict(brush='wash'), dict(params={'water': 1.01}), dict(params={'unknown': 1}),
                        dict(load=dict(line()['load'], depth=0))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                render([line(**changes)], width=64, height=80)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            render([line(), line()], width=64, height=64)
        with self.assertRaisesRegex(ValueError, '单向'):
            render([line(brush='枯', xy=[4, 32, 57, 32, 11, 32])], width=64, height=64)


if __name__ == '__main__':
    unittest.main()
