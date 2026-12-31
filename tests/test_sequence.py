import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tinghua.brush import Stroke
from tinghua.frames import redraw
from tinghua.model import Canvas
from tinghua.sequence import Ruler, track, propose, accept, read, verify_history


def dash(x):
    paper = Canvas(40, 20, (80, 48))
    line = paper.mark('a', 'dash', [x, 6, x+4, 10], 1, .8, 'ink')
    return paper, [Stroke(line, (40, 20, 8))]


def box(x):
    return x-4, 2, 9, 11


class Measurements(unittest.TestCase):
    def test_reference(self):
        r = Ruler([2, 1], (2, 11))
        self.assertEqual(r.local((7, 5)), (.4, -.5))
        self.assertEqual(r.paper((.4, -.5)), (7, 5))
        with self.assertRaises(ValueError):
            Ruler((2, 3), (2, 3))
        result = track([1, 2, 3], [(7, 5), (8, -10), (7, 5)],
                       rulers=[r, Ruler((0, 0), (20, 0)), None])
        self.assertEqual(result[1]['speed'], 0)
        self.assertIsNone(result[2]['xy'])

    def test_timing(self):
        rows = track([0, 2, 3, 4, 5, 6, 7], [(0, 0), (4, 0), (4, 2),
                     (5, 2), None, (6, 2), (7, 2)])
        self.assertEqual(rows[1]['velocity'], (2, 0))
        self.assertEqual(rows[2]['turn_deg'], 90)
        self.assertAlmostEqual(rows[2]['prediction_error'], 8**.5)
        self.assertEqual(rows[3]['turn_deg'], -90)
        self.assertIsNone(rows[5]['velocity'])
        self.assertIsNone(rows[6]['prediction_error'])
        for times in ([1, 1], [1], [1, float('nan')]):
            with self.assertRaises(ValueError):
                track(times, [(0, 1), (0, 2)])


class Takes(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = self.root/'a'
        self.b = self.root/'b'
        self.token = propose(self.a, dash, [2, 6, 10, 14, 18], focus=box, reduce=2)

    def test_join(self):
        accept(self.a, self.token, "ok")
        original = (self.a/'take.json').read_bytes()
        token = propose(self.b, dash, [11], parent=self.a, start=2, focus=box)
        rows = json.loads((self.b/'take.json').read_bytes())['observations']
        self.assertEqual([r['index'] for r in rows], [1, 2, 3])
        for i in (1, 3):
            self.assertEqual((self.b/f'{i:06}.png').read_bytes(),
                             (self.a/f'{i:06}.png').read_bytes())
        self.assertNotEqual((self.a/'000002.png').read_bytes(),
                            (self.b/'000002.png').read_bytes())
        self.assertEqual((self.a/'take.json').read_bytes(), original)
        accept(self.b, token, 'corrected')
        self.assertEqual(read(self.a), [2, 6, 10, 14, 18])
        self.assertEqual(read(self.b), [2, 6, 11, 14, 18])
        c = self.root/'c'
        accept(c, propose(c, dash, [20], parent=self.b), 'extended')
        seq = read(c)
        self.assertEqual(seq[-2:], [18, 20])
        for verify in (False, True):
            log = redraw(self.root/'frames', len(seq), lambda i: dash(seq[i]), verify=verify)
        self.assertEqual(verify_history([self.a, self.b, c], log), 6)
        with self.assertRaisesRegex(ValueError, 'wrong history'):
            verify_history([self.a, c], log)
        with self.assertRaisesRegex(ValueError, 'render log'):
            verify_history([self.a, self.b], log)

    def test_context_drift(self):
        accept(self.a, self.token, 'ok')
        with self.assertRaisesRegex(ValueError, 'context changed'):
            propose(self.b, lambda x: dash(x+1), [17], parent=self.a)
        self.assertFalse((self.b/'take.json').exists())
        c = self.root/'c'
        accept(c, propose(c, dash, [19], parent=self.a), 'ok')
        d = self.root/'d'
        token = propose(d, lambda x: dash(x+1), [9], parent=c, start=1)
        accept(d, token, 'changed painter far from last inspection')
        with self.assertRaisesRegex(ValueError, 'context changed'):
            verify_history([self.a, c, d], self.root/'unused')

    def test_review(self):
        with self.assertRaises(FileNotFoundError):
            read(self.a)
        with self.assertRaises(FileExistsError):
            propose(self.a, dash, [1])
        with self.assertRaises(ValueError):
            accept(self.a, 'wrong', 'ok')
        (self.a/'detail.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed inspection'):
            accept(self.a, self.token, 'no')
        self.assertFalse((self.a/'accepted.json').exists())

    def test_limits(self):
        accept(self.a, self.token, 'ok')
        with self.assertRaises(FileExistsError):
            accept(self.a, self.token, 'twice')
        for start, pages in [(0, []), (-1, [4]), (4, [5, 6]), (6, [7])]:
            with self.assertRaises(ValueError):
                propose(self.b, dash, pages, parent=self.a, start=start)
        (self.a/'take.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'accepted take changed'):
            read(self.a)

    def test_failed_take(self):
        with self.assertRaisesRegex(ValueError, 'empty detail'):
            propose(self.b, dash, [8], focus=lambda _: (99, 0, 1, 1))
        self.assertTrue((self.b/'proposal.json').exists())
        self.assertFalse((self.b/'take.json').exists())
