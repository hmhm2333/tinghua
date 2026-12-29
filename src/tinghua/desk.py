"""Loopback-only visual host for one work. A browser cannot choose paths or run code."""
from base64 import b64encode
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from pathlib import Path
from queue import Empty, Queue
import secrets
import sqlite3
import subprocess
import sys
from threading import Lock, Thread
import webbrowser

from .demo import flower, recolor
from .model import Conflict
from .preview import _png
from .realtime import Live, record


def _sample(live):
    """Two explicit offline examples, never a substitute for a configured painter."""
    text = live.prompt.rstrip('。！! ')
    if text == '画一瓶花' and live.state()['demo']:
        return dict(edits=[dict(op='add', top=True, **record(s)) for s in flower()],
                    note='离线示范 · 画一瓶花')
    if text in ('把红花改成紫色', '把紫花改成红色'):
        original = flower()
        target = recolor(original) if '紫色' in text else original
        colors = {s.mark.id: s.rgb for s in target if s.mark.owner == 'poppy'}
        edits = [dict(id=s.mark.id, rgb=colors[s.mark.id]) for s in live.visible.strokes
                 if s.mark.owner == 'poppy' and s.mark.id in colors and s.rgb != colors[s.mark.id]]
        if edits:
            return dict(edits=edits, note='离线示范 · 只修改已画出的红花花瓣')
    raise ValueError('离线示范仅支持在默认空纸上输入“画一瓶花”，有花后输入“把红花改成紫色”或“把紫花改成红色”。自由描述需接入画者。')


def _paint(proc, request, answers):
    """No access to the controller from the background reader."""
    try:
        data, errors = proc.communicate(json.dumps(request, ensure_ascii=False).encode('utf8'))
        if proc.returncode:
            raise ValueError(errors.decode('utf8', 'replace').strip()[:320] or f'画者退出 {proc.returncode}')
        if len(data) > 8 << 20:
            raise ValueError('画者回复超过 8 MiB')
        result = json.loads(data.decode('utf8'))
        if not isinstance(result, dict) or set(result) != {'note','edits'}:
            raise ValueError('画者须返回 edits 和 note')
        answers.put(result)
    except (OSError, ValueError, RecursionError) as exc:
        answers.put(str(exc))


class Desk:
    def __init__(self, path, *, painter=None, stream_painter=None, batch=1, continuous=False):
        if painter and stream_painter:
            raise ValueError('choose a single painter')
        self.live = Live(path, batch=batch, continuous=continuous)
        self.painter = Path(painter).resolve(strict=True) if painter else None
        self.stream_path = Path(stream_painter).resolve(strict=True) if stream_painter else None
        self.stream = None
        self.image_only = False
        self.job = None
        self.lock = Lock()
        self.last = None

    def _cancel(self):
        self.image_only = False
        if self.stream:
            self.stream.close()
            self.stream = None
        if self.job:
            proc, _, _ = self.job
            self.job = None
            if proc.poll() is None:
                proc.terminate()

    def close(self):
        with self.lock:
            self._cancel()
            self.live.close()

    def _ask(self):
        live = self.live
        try:
            if self.stream_path:
                from .stream_painter import StreamPainter
                if not self.stream:
                    self.stream = StreamPainter(self.stream_path)
                self.stream.send(dict(live.request(image_only=self.image_only), frame=live.frame))
                return
            if not self.painter:
                live.call('reply', frame=live.frame, **_sample(live))
                return
            request = live.request()
            proc = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(self.painter)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            answers = Queue()
            self.job = proc, answers, live.frame
            Thread(target=_paint, args=(proc, request, answers), daemon=True).start()
        except (OSError, ValueError) as exc:
            self._cancel()
            live.call('failed', frame=live.frame, note=str(exc))

    def _poll(self):
        if self.stream and self.live.phase == 'waiting':
            live = self.live
            try:
                answer = self.stream.poll()
                if answer is None:
                    return
                self.image_only = answer.get('next_context') == 'image'
                if answer['edits']:
                    live.call('reply', frame=answer['frame'], edits=answer['edits'], note=answer['note'])
                else:  # Only a final reply can have an empty edit list.
                    live.call('finished', frame=answer['frame'], note=answer['note'])
                if answer['done']:
                    self._cancel()
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                self._cancel()
                live.call('failed', frame=live.frame, note=str(exc))
            return
        if not self.job:
            return
        _, answers, frame = self.job
        try:
            answer = answers.get_nowait()
        except Empty:
            return
        self.job = None
        if isinstance(answer, str):
            self.live.call('failed', frame=frame, note=answer)
            return
        try:
            self.live.call('reply', frame=frame, **answer)
        except (ValueError, TypeError) as exc:
            self.live.call('failed', frame=frame, note=str(exc))

    def call(self, data, *, binary=False):
        if not isinstance(data, dict) or data.get('op') not in (
                'state','say','demo','replay','start','next','pause','resume','accept','discard','undo','redo','reload'):
            raise ValueError('invalid desk operation')
        with self.lock:
            live = self.live
            # An opt-in next pull carries the identity of the displayed base.
            # Every other request, including resync and pause, gets a full image.
            data = dict(data)
            region = data.pop('region', False)
            if type(region) is not bool or (region and data['op'] != 'next'):
                raise ValueError('region is only available on next')
            # The next pull acknowledges that the client displayed the last
            # completed batch. Only then send that actual image to the painter.
            observe = data['op'] == 'next' and self.stream and live.phase == 'ready'
            if observe:
                live.call(**{**data, 'op':'observe'})
                self._ask()
            else:
                live.call(**data)
            if data['op'] in ('say','discard','reload','accept') or (
                    data['op'] == 'pause' and live.phase == 'ready'):
                self._cancel()
            if data['op'] == 'say':
                self._ask()
            if data['op'] == 'state':
                self._poll()
            rect = None
            if region and not observe and live.patch is not None:
                left, top, width, height, pixels = live.patch
                rect = [left, top, width, height]
                png = None if binary else b64encode(_png(pixels, (width, height))).decode('ascii')
                self.last = None
            else:
                if self.last is not live.visible:
                    image = _png(live.visible.rgb, live.visible.canvas.pixels)
                    self.png = b64encode(image).decode('ascii')
                    self.last = live.visible
                png = self.png
            state = live.state()
            if self.stream and state['phase'] == 'ready':
                state['phase'] = 'playing'
            result = dict(**state, agent=bool(self.painter or self.stream_path),
                          streaming=bool(self.stream_path), png=png, region=rect)
            if binary and rect:
                # One JSON header line followed by tightly packed RGB8.
                return json.dumps(result, ensure_ascii=False).encode('utf8') + b'\n' + pixels
            return result


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not log local prompts, paths or session URLs.

    def _send(self, status, obj):
        raw = isinstance(obj, bytes)
        body = obj if raw else json.dumps(obj, ensure_ascii=False).encode('utf8')
        self.send_response(status)
        mime = 'application/json; charset=utf-8'
        if raw:
            mime = 'text/html; charset=utf-8' if self.command == 'GET' else 'application/octet-stream'
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Security-Policy', "default-src 'none'; img-src data:; connect-src 'self'; "
                         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The browser may have stopped a pull. No automatic advancement.
            return

    def do_GET(self):
        if self.path != '/' or self.headers.get('Host') != self.server.host:
            return self._send(404, {})
        self._send(200, self.server.page)

    def do_POST(self):
        srv = self.server
        if (self.path != '/api' or self.headers.get('Host') != srv.host
                or self.headers.get('Origin') != 'http://'+srv.host
                or self.headers.get('X-Tinghua') != srv.token
                or self.headers.get_content_type() != 'application/json'):
            return self._send(403, dict(error='PermissionError',message='拒绝画台外部请求'))
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 8 << 20:
                raise ValueError('expected up to 8 MiB JSON')
            data = json.loads(self.rfile.read(size).decode('utf8'))
            result = srv.desk.call(data, binary=self.headers.get('Accept') == 'application/octet-stream')
        except (ValueError, TypeError, OSError, sqlite3.Error, RuntimeError) as exc:
            return self._send(409 if isinstance(exc, Conflict) else 400,
                              dict(error=type(exc).__name__, message=str(exc)))
        self._send(200, result)


def serve(path, *, painter=None, stream_painter=None, batch=1, continuous=True, browser=True):
    page = files('tinghua').joinpath('desk.html').read_text('utf8')
    with closing(Desk(path, painter=painter, stream_painter=stream_painter,
                      batch=batch, continuous=continuous)) as desk:
        with ThreadingHTTPServer(('127.0.0.1', 0), _Handler) as server:
            server.host = '127.0.0.1:'+str(server.server_port)
            server.token = secrets.token_urlsafe(32)
            server.page = page.replace('__TOKEN__', server.token).encode('utf8')
            server.desk = desk
            url = 'http://'+server.host+'/'
            print(url, flush=True)
            if browser:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
