"""
The monitor as a web page: a small server on this machine and what it sends.

    monitor = Monitor(port=8321)
    HARPipeline(source, monitor=monitor).run()

The page (gui/web) is drawn by the graphics card of whoever looks at it. It gets two kinds of messages through one
endless response, /live: every video frame as a JPEG, and after each analysed frame one JSON object with the
procedure, the boxes and the bones of the bodies. Nothing is loaded from the internet.

Only this machine can open it. With share=True everyone in the network can watch; a browser on another machine
still cannot confirm steps, open videos or stop the run.
"""
from __future__ import annotations

from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from itertools import count
import json
import logging
from pathlib import Path
import queue
import re
import shutil
import socket
import struct
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)

WEB = Path(__file__).with_name("web")
MESH = Path(__file__).resolve().parents[1] / "models" / "body_mesh_fine.npz"        # tools/build_body_mesh.py
PAGES = {"/": ("index.html", "text/html"), "/monitor.css": ("monitor.css", "text/css"),
         "/monitor.js": ("monitor.js", "text/javascript"), "/space.js": ("space.js", "text/javascript")}
FRAME, STATE = 1, 2
LOCAL = ("127.0.0.1", "localhost")


def mesh_bytes(outfit):
    """Header (vertices, triangles, bones per vertex) and the arrays of one outfit, each padded to four bytes."""
    from pipeline.body3d import BodyMesh
    m = BodyMesh(outfit, MESH)
    parts = [np.array([len(m.v), len(m.faces), m.bone_ix.shape[1]], "<u4"), m.v.astype("<f4"), m.n.astype("<f4"), m.bone_w.astype("<f4"),
             m.faces.astype("<u4"), m.bone_ix.astype("u1"), m.color.astype("u1")]
    return b"".join(p.tobytes() + b"\0" * (-p.nbytes % 4) for p in parts)


class Viewer:
    """What one open page still has to get. A slow one loses the oldest messages; each stands on its own."""

    def __init__(self):
        self.waiting, self.ready = deque(maxlen=24), threading.Condition()

    def put(self, message):
        with self.ready:
            self.waiting.append(message)
            self.ready.notify()

    def get(self, timeout):
        with self.ready:
            return self.waiting.popleft() if self.ready.wait_for(lambda: self.waiting, timeout) else None


class Monitor:
    def __init__(self, port=8321, share=False, quality=82):
        self.quality, self.share = quality, share
        self._viewers, self._lock, self._last_frame, self._first = [], threading.Lock(), None, None
        self._state, self._events, self._numbers = {"phase": "loading"}, deque(maxlen=40), count(1)
        self._orders, self._pipeline, self._files, self._meshes = queue.Queue(), None, tempfile.TemporaryDirectory(prefix="monitor-"), {}
        handler = type("Handler", (Handler,), {"monitor": self})
        for attempt in range(20):                         # another monitor may hold the port
            try:
                self._server = Server(("0.0.0.0" if share else "127.0.0.1", port + attempt if port else 0), handler)
                break
            except OSError:
                if attempt == 19:
                    raise
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        threading.Thread(target=self._server.serve_forever, name="monitor", daemon=True).start()

    def network_url(self):
        """Address for other machines, or None when nobody else may look."""
        if not self.share:
            return None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:        # connect() sends nothing, it only picks the way out
            try:
                s.connect(("192.0.2.1", 9))
                return f"http://{s.getsockname()[0]}:{self.port}/"
            except OSError:
                return None

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._files.cleanup()

    # ── from the pipeline ────────────────────────────────────────────────

    def frame(self, bgr, t):
        """One video frame, at its capture time in seconds."""
        if self._first is None:
            self._first = t
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            self._last_frame = self._send(FRAME, struct.pack("<d", t) + jpeg.tobytes())

    def show(self, **state):
        """Replace these parts of the picture the pages have, and send all of it. t: time of the frame it is about."""
        if "t" in state and self._first is not None:
            state["clock"] = state["t"] - self._first     # since the run began; a camera's clock starts anywhere
        self._state = {**self._state, **state, "events": list(self._events)}
        self._send(STATE, self._state_bytes())

    def _state_bytes(self):
        return json.dumps(self._state, separators=(",", ":"), default=float).encode()         # default: numpy's numbers

    def begin(self, title, steps, source):
        """A new run is being loaded. source: name of the video, None for the camera."""
        self._last_frame = self._first = None
        self._events.clear()
        self._state = {"phase": "loading", "run": next(self._numbers), "title": title, "source": source,
                       "steps": [{"id": s["id"], "name": s["name"], "number": s.get("number", s["id"]), "status": "PENDING"} for s in steps]}
        self.show()

    def put_nowait(self, event):
        """The pipeline's events; it treats the monitor like the queue of the Qt window."""
        kind, what = event
        if kind == "status":
            self.show(status=what)
            return
        if kind == "step_complete":
            what = {"id": what.step_id, "seconds": what.duration_sec}
        self._events.append({"n": next(self._numbers), "at": time.strftime("%H:%M:%S"), "kind": kind, "what": what})

    def put(self, event, timeout=None):
        self.put_nowait(event)

    def _send(self, kind, payload):
        message = struct.pack("<IB", len(payload), kind) + payload
        with self._lock:
            for viewer in self._viewers:
                viewer.put(message)
        return message

    # ── from the page ────────────────────────────────────────────────────

    def attach(self, pipeline):
        """The run that orders from the page go to."""
        self._pipeline = pipeline

    def next_source(self):
        """Waits for the page to ask for another video or the camera. None: it asked to quit."""
        while True:
            try:
                source = self._orders.get(timeout=1)      # Windows lets no Ctrl-C through to an endless wait
                break
            except queue.Empty:
                pass
        while not self._orders.empty():                   # of several clicks the last one counts
            source = self._orders.get()
        return source

    def order(self, what, handler):
        """Carry out a POST. Returns an error text, or None."""
        path, query = what.path, parse_qs(what.query)
        if path == "/confirm":
            step = query.get("step", [""])[0]
            if self._pipeline is None or not step.isdecimal():
                return "There is no step to confirm."
            self._pipeline.manual_requests.put(int(step))
            return None
        if path == "/open":
            name = re.sub(r"[^\w.-]+", "_", query.get("name", ["video"])[0])[-80:]
            size = int(handler.headers.get("Content-Length") or 0)
            if Path(name).suffix.lower() not in (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"):
                return "Choose a video file: mp4, mov, m4v, avi, mkv or webm."
            if shutil.disk_usage(self._files.name).free < size + 1e9:
                return "There is not enough free disk space for this video."
            target = Path(tempfile.mkdtemp(dir=self._files.name)) / name
            with target.open("wb") as f:
                while size > 0:
                    chunk = handler.rfile.read(min(size, 1 << 20))
                    if not chunk:
                        return "The video did not arrive completely."
                    f.write(chunk)
                    size -= len(chunk)
            source = str(target)
        elif path == "/camera":
            source = "camera"
        elif path == "/again":
            source = "again"
        elif path == "/quit":
            source = None
        else:
            return "Unknown request."
        self._orders.put(source)
        if self._pipeline is not None:
            self._pipeline.stop()
        return None

    def watch(self):
        viewer = Viewer()
        with self._lock:
            self._viewers.append(viewer)
        if self._last_frame:
            viewer.put(self._last_frame)
        state = self._state_bytes()
        viewer.put(struct.pack("<IB", len(state), STATE) + state)
        return viewer

    def leave(self, viewer):
        with self._lock:
            self._viewers.remove(viewer)

    def mesh(self, outfit):
        if outfit not in self._meshes:
            self._meshes[outfit] = mesh_bytes(outfit)
        return self._meshes[outfit]


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False                           # on Windows that would let two monitors share a port

    def handle_error(self, request, client_address):
        logger.debug("page connection ended", exc_info=True)


class Handler(BaseHTTPRequestHandler):
    monitor: Monitor
    timeout = 60

    def log_message(self, *args):
        pass

    def _host(self):
        return self.headers.get("Host", "").rsplit(":", 1)[0]

    def _own_machine(self):
        return self.client_address[0] == "127.0.0.1" and self._host() in LOCAL

    def _may_watch(self):
        """Asked for by address, not by name: a web site can point its own name at this machine to read along."""
        if self._own_machine():
            return True
        try:
            return self.monitor.share and bool(ip_address(self._host()))
        except ValueError:
            return False

    def _answer(self, body, kind, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if not self._may_watch():
            self._answer(b"This monitor is not shared, or not under this name.", "text/plain", HTTPStatus.FORBIDDEN)
        elif path in PAGES:
            name, kind = PAGES[path]
            self._answer((WEB / name).read_bytes(), kind + "; charset=utf-8")
        elif path in ("/mesh/crew", "/mesh/suit"):
            self._answer(self.monitor.mesh(path[6:]), "application/octet-stream")
        elif path == "/me":
            self._answer(json.dumps({"operator": self._own_machine(), "share": self.monitor.network_url()}).encode(), "application/json")
        elif path == "/live":
            self._live()
        else:
            self._answer(b"Not found.", "text/plain", HTTPStatus.NOT_FOUND)

    def _live(self):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        viewer = self.monitor.watch()
        try:
            while True:
                # Silence now and then becomes an empty message: it finds pages that have gone.
                self.wfile.write(viewer.get(5) or struct.pack("<IB", 0, 0))
        finally:
            self.monitor.leave(viewer)

    def do_POST(self):
        what, origin = urlsplit(self.path), self.headers.get("Origin", "")
        if not self._own_machine() or origin != f"http://{self.headers.get('Host')}":
            self.close_connection = True
            self._answer(b"Only the machine that runs the monitor can do this.", "text/plain", HTTPStatus.FORBIDDEN)
            return
        error = self.monitor.order(what, self)
        self.close_connection = True
        self._answer((error or "").encode(), "text/plain; charset=utf-8", HTTPStatus.BAD_REQUEST if error else HTTPStatus.OK)
