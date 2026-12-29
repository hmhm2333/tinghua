"""Exercise real pipes, process lifetime and feedback from the displayed drawing."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from tinghua.realtime import Live
from tinghua.sheet import Sheet
from tinghua.stream_painter import StreamPainter


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'stream_painter.py'
READ = """import json, sys, time
r = json.loads(sys.stdin.readline())
reply = dict(frame=r['frame'], edits=[], note=r.get('text', ''), done=True)
"""


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def fixture(self, body, *, read=True):
        script = self.root / '画者.py'
        script.write_text((READ if read else '') + body, encoding='utf-8')
        return self.enterContext(closing(StreamPainter(script)))

    def receive(self, painter):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            result = painter.poll()
            if result is not None:
                return result
            time.sleep(.005)
        self.fail('no painter response')

    def test_one_in_flight_until_poll_and_final_empty(self):
        painter = self.fixture("""
sys.stderr.write('诊断' * 200000)
print(json.dumps(dict(reply, edits=[{'id':'a'}], done=False), ensure_ascii=False))
next_view = json.loads(sys.stdin.readline())
print(json.dumps(dict(reply, frame=next_view['frame'])))
time.sleep(30)
""")
        self.assertIsNone(painter.poll())
        with self.assertRaisesRegex(ValueError, 'frame'):
            painter.send(dict(current='not-a-frame'))
        painter.send(dict(frame='one', text='深蓝\n飞鸟'))
        with self.assertRaisesRegex(ValueError, 'pending'):
            painter.send(dict(frame='two'))
        self.assertEqual(self.receive(painter), dict(frame='one', edits=[dict(id='a')],
                                                    note='深蓝\n飞鸟', done=False))
        self.assertIsNone(painter.proc.poll())
        self.assertIsNone(painter.poll())
        painter.send(dict(frame='two'))
        self.assertEqual(self.receive(painter), dict(frame='two', edits=[],
                                                    note='深蓝\n飞鸟', done=True))
        self.assertIsNotNone(painter.proc.returncode)
        with self.assertRaisesRegex(ValueError, 'closed'):
            painter.send(dict(frame='three'))

    def test_cancel_blocked_write_and_pending_read(self):
        for read in (False, True):
            with self.subTest(read=read):
                painter = self.fixture('import time\ntime.sleep(30)', read=read)
                request = dict(frame='old', png='' if read else 'x' * (4 << 20))
                start = time.monotonic()
                painter.send(request)
                self.assertIsNone(painter.poll())
                self.assertLess(time.monotonic() - start, 1)
                time.sleep(.15)
                start = time.monotonic()
                painter.close()
                painter.close()
                self.assertLess(time.monotonic() - start, 3)
                self.assertIsNotNone(painter.proc.returncode)
                self.assertIsNone(painter.poll())
                self.assertFalse(painter._worker.is_alive())

    def test_late_reply_cannot_cross_cancellation(self):
        old = self.fixture("print(json.dumps(reply))")
        old.send(dict(frame='old'))
        old.proc.wait(timeout=5)
        old.close()
        new = self.fixture("print(json.dumps(reply))")
        new.send(dict(frame='new'))
        self.assertIsNone(old.poll())
        self.assertEqual(self.receive(new)['frame'], 'new')

    def test_replayed_frame(self):
        painter = self.fixture("""
reply.update(done=False, edits=[{'id':'a'}])
print(json.dumps(reply))
sys.stdin.readline()
print(json.dumps(reply))
""")
        painter.send(dict(frame='first'))
        self.assertEqual(self.receive(painter)['frame'], 'first')
        painter.send(dict(frame='second'))
        with self.assertRaisesRegex(ValueError, 'frame'):
            self.receive(painter)

    def test_exit_before_first_write(self):
        painter = self.fixture('raise SystemExit(5)', read=False)
        self.assertEqual(painter.proc.wait(timeout=5), 5)
        painter.send(dict(frame='early'))
        with self.assertRaisesRegex(ValueError, '退出 5'):
            self.receive(painter)
        painter.close()
        for pipe in (painter.proc.stdin, painter.proc.stdout, painter.proc.stderr):
            self.assertTrue(pipe.closed)

    def test_exit_and_invalid_replies(self):
        cases = [
            ("sys.exit('画者中止')", '画者中止'),
            ("sys.stdout.write(json.dumps(reply))", '换行'),
            ("sys.stdout.buffer.write(b'\\xff\\n')", 'utf-8'),
            ("print('not JSON')", 'Expecting'),
            ("print('[]')", 'frame'),
            ("print(json.dumps(dict(reply, extra=1)))", 'frame'),
            ("print(json.dumps(dict(reply, frame=1)))", 'frame'),
            ("print('{\"frame\":\"other\",' + json.dumps(reply)[1:])", 'duplicate'),
            ("print(json.dumps(dict(reply, done=1)))", 'boolean'),
            ("print(json.dumps(dict(reply, done=False)))", 'edits'),
            ("print(json.dumps(dict(reply, note=None)))", 'note'),
            ("print(json.dumps(dict(reply, edits=[1])))", 'edit'),
            ("print(json.dumps(dict(reply, edits=[{'x':float('nan')}])))", 'number'),
        ]
        for body, error in cases:
            with self.subTest(body=body):
                painter = self.fixture(body)
                painter.send(dict(frame='1'))
                with self.assertRaisesRegex(ValueError, error):
                    self.receive(painter)
                self.assertIsNotNone(painter.proc.returncode)

    def test_exact_limit_and_oversize_before_newline(self):
        for extra in (0, 1):
            with self.subTest(extra=extra):
                painter = self.fixture(r"""
line = json.dumps(reply).encode().ljust((8 << 20) + EXTRA)
sys.stdout.buffer.write(line + (b'' if EXTRA else b'\r\n'))
time.sleep(30)
""".replace('EXTRA', str(extra)))
                painter.send(dict(frame='limit'))
                if extra:
                    with self.assertRaisesRegex(ValueError, '8 MiB'):
                        self.receive(painter)
                else:
                    self.assertTrue(self.receive(painter)['done'])

    def test_example_observes_real_preview(self):
        path = self.root / 'bird.th'
        Sheet.create(path)
        live = Live(path)
        painter = self.enterContext(closing(StreamPainter(EXAMPLE)))
        for index in (0, 1):
            live.call('say', frame=live.frame, text='画飞鸟')
            view = dict(live.request(), frame=live.frame)
            self.assertEqual(len(view['strokes']), index)
            painter.send(view)
            result = self.receive(painter)
            self.assertEqual(result.pop('done'), bool(index))
            if not index:
                self.assertIsNone(painter.proc.poll())
            live.call('reply', **result)
            while live.phase == 'playing':
                live.call('next', frame=live.frame)
            self.assertEqual(len(live.visible.strokes), index + 1)
        left, right = live.visible.strokes
        self.assertEqual(left.mark.xy[-2:], right.mark.xy[:2])
        self.assertFalse(Sheet.open(path).current.strokes)
