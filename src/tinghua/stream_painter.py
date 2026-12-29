"""One local Python painter per instruction. The host owns the displayed frame."""
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread


_LIMIT = 8 << 20


def _object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('duplicate field in painter response')
    return fields


def _invalid_number(value):
    raise ValueError(f'invalid JSON number: {value}')


def _reply(stream, frame):
    # Limit the payload in bytes, excluding the LF or CRLF delimiter.
    line = stream.readline(_LIMIT + 1)
    if line.endswith(b'\r'):
        line += stream.read(1)
    if not line:
        raise ValueError('画者在回复前退出或关闭了输出')
    if not line.endswith(b'\n'):
        if len(line) > _LIMIT:
            raise ValueError('画者回复超过 8 MiB')
        raise ValueError('画者回复缺少换行符')
    result = json.loads(line.decode('utf-8'), object_pairs_hook=_object,
                        parse_constant=_invalid_number)
    if not isinstance(result, dict) or result.keys() - {'next_context'} != {'frame', 'edits', 'note', 'done'}:
        raise ValueError('画者须返回 frame、edits、note 和 done')
    if result.get('next_context', 'full') not in ('image', 'full'):
        raise ValueError('next_context must be full or image')
    if result['frame'] != frame:
        raise ValueError('画者回复的 frame 与请求不符')
    if not isinstance(result['note'], str) or type(result['done']) is not bool:
        raise ValueError('expected a text note and boolean done')
    edits = result['edits']
    if not isinstance(edits, list) or not all(isinstance(row, dict) for row in edits):
        raise ValueError('expected a list of edit objects')
    if not edits and not result['done']:
        raise ValueError('expected edits unless done')
    return result


class StreamPainter:
    """Call serially. Give send() an isolated snapshot, then poll until answered.

    A final reply or an error ends this painter. Call close() to cancel earlier.
    The host validates edit contents against the drawing before displaying them.
    """
    def __init__(self, path):
        script = Path(path).resolve(strict=True)
        self._answers = Queue(maxsize=1)
        self._worker = None
        self._closed = False
        self._tail = b''
        self.proc = subprocess.Popen(
            [sys.executable, '-B', '-X', 'utf8', '-u', str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self._errors = Thread(target=self._drain, daemon=True)
        self._errors.start()

    def _drain(self):
        while chunk := self.proc.stderr.read1(4096):
            self._tail = (self._tail + chunk)[-4096:]

    def send(self, request):
        if self._closed:
            raise ValueError('stream painter is closed')
        if self._worker is not None:
            raise ValueError('a frame is already pending')
        frame = request.get('frame') if isinstance(request, dict) else None
        if not isinstance(frame, str) or not frame:
            raise ValueError('expected a top-level frame')
        self._worker = Thread(target=self._exchange, args=(request, frame), daemon=True)
        self._worker.start()

    def _exchange(self, request, frame):
        try:
            line = json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n'
            remaining = memoryview(line.encode('utf-8'))
            # A buffered writer would retry a failed flush at close on early exit.
            while remaining:
                written = self.proc.stdin.raw.write(remaining)
                if not written:
                    raise BrokenPipeError('painter input pipe closed')
                remaining = remaining[written:]
            del line, remaining
            answer = _reply(self.proc.stdout, frame)
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            answer = str(exc)
        self._answers.put_nowait(answer)

    def poll(self):
        if self._closed or self._worker is None:
            return None
        try:
            answer = self._answers.get_nowait()
        except Empty:
            return None
        self._worker = None
        if isinstance(answer, str):
            status = self.proc.poll()
            self.close()
            if status is not None:
                answer = f'画者退出 {status} · {answer}'
            detail = self._tail.decode('utf-8', 'replace').strip()[-320:]
            raise ValueError(f'{answer} · {detail}' if detail else answer)
        if answer['done']:
            self.close()
        return answer

    def close(self):
        if self._closed:
            return
        # Kill before touching buffered pipes: a pending write may own stdin's lock.
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        if self._worker is not None:
            self._worker.join()
        self._errors.join()
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.proc.stderr.close()
        self._closed = True
