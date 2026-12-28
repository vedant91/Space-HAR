"""
The monitor as a web page: a small server on this machine and what it sends.

    monitor = Monitor(port=8321)
    HARPipeline(source, monitor=monitor).run()

The page (gui/web) is drawn by the graphics card of whoever looks at it. It gets two kinds of messages through one
endless response, /live: every video frame as a JPEG, and after each analysed frame one JSON object with the
procedure, the boxes and the bones of the bodies. Nothing is loaded from the internet. What an operator sets up on
the page is kept by gui/console.py.

Only this machine can open it. With share=True everyone in the network can watch; a browser on another machine
still cannot set anything, start or stop a run, or read past ones.
"""
from __future__ import annotations

from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from itertools import count
import json
import logging
import os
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

from config.experiment_config import STEP_CONFIDENCE_THRESHOLD
from config.procedure import ACTIONS
from gui.console import Console
from gui.dictation import Dictation
from pipeline.voice_alert import VoiceAlertSystem
from pipeline.voice_input import Listener
from pipeline.voice_questions import Questions

logger = logging.getLogger(__name__)

WEB = Path(__file__).with_name("web")
MESH = Path(__file__).resolve().parents[1] / "models" / "body_mesh_fine.npz"        # tools/build_body_mesh.py
PAGES = {"/": ("index.html", "text/html"), "/monitor.css": ("monitor.css", "text/css"),
         **{f"/{name}": (name, "text/javascript") for name in ("monitor.js", "scene.js", "timeline.js", "setup.js", "ui.js")}}
FRAME, STATE = 1, 2
ENDS_S = 30                                               # that long a run may take to finish its last sentence and its recording
LOCAL = ("127.0.0.1", "localhost")


def mesh_bytes():
    """Header (vertices, triangles, bones per vertex) and the arrays of the body, each padded to four bytes."""
    from pipeline.body3d import BodyMesh
    m = BodyMesh(path=MESH)
    parts = [np.array([len(m.v), len(m.faces), m.bone_ix.shape[1]], "<u4"), m.v.astype("<f4"), m.n.astype("<f4"), m.bone_w.astype("<f4"),
             m.faces.astype("<u4"), m.bone_ix.astype("u1")]
    return b"".join(p.tobytes() + b"\0" * (-p.nbytes % 4) for p in parts)


def packed(kind, payload):
    return struct.pack("<IB", len(payload), kind) + payload


class Viewer:
    """What one open page still has to get. A slow one loses the oldest messages; each stands on its own.
    own: the page is open on this machine."""

    def __init__(self, own):
        self.own, self.waiting, self.ready = own, deque(maxlen=24), threading.Condition()

    def put(self, message):
        with self.ready:
            self.waiting.append(message)
            self.ready.notify()

    def get(self, timeout):
        with self.ready:
            return self.waiting.popleft() if self.ready.wait_for(lambda: self.waiting, timeout) else None


class Monitor:
    def __init__(self, port=8321, share=False, console=None, project=None, quality=82):
        """project: the experiment of the next run, None for the built-in one. The page may choose another."""
        self.quality, self.share, self.console, self.project = quality, share, console or Console(), project
        self._viewers, self._lock, self._last_frame = [], threading.RLock(), None
        self._state, self._events, self._numbers = {"phase": "loading"}, deque(maxlen=60), count(1)
        self._first, self._clock, self._readings, self._done = None, 0.0, deque(maxlen=300), {}
        self._orders, self._pipeline, self._files, self._mesh = queue.Queue(), None, tempfile.TemporaryDirectory(prefix="monitor-"), None
        self.listener, self._questions, self._voice = Listener(self._heard, self.show), Questions(), None
        self._dictation, self._saved, self._was_on = None, None, False       # a new experiment that is being spoken, the last one saved
        self._one_starts = threading.Lock()               # to speak: a second page waits, or the microphone would stay on
        handler = type("Handler", (Handler,), {"monitor": self})
        for attempt in range(20):                         # another monitor may hold the port
            at = port and port + attempt                  # 0: any free one
            try:
                if at and answers(at):
                    raise OSError(f"Port {at} is in use.")
                self._server = Server(("0.0.0.0" if share else "127.0.0.1", at), handler)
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
        self.listener.close()
        self._hush()
        self._server.shutdown()
        self._server.server_close()
        self._files.cleanup()

    # ── from the pipeline ────────────────────────────────────────────────

    def frame(self, bgr, t):
        """One video frame, at its capture time in seconds."""
        if self._first is None:
            self._first = t
        self._clock = t - self._first                     # since the run began; a camera's clock starts anywhere
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            self._last_frame = self._send(FRAME, struct.pack("<d", t) + jpeg.tobytes())

    def show(self, **state):
        """Replace these parts of the picture the pages have, and send all of it. t: time of the frame it is about."""
        with self._lock:
            if "t" in state and self._first is not None:
                state["clock"] = state["t"] - self._first
                if state.get("reading") and state.get("status"):
                    self._follow(state["clock"], state["reading"], state["status"])
            self._state = {**self._state, **state, "events": list(self._events), "readings": list(self._readings), "done": self._done}
            for own in {viewer.own for viewer in self._viewers}:
                self._send(STATE, self._state_bytes(own), own)

    def _follow(self, clock, reading, status):
        """What the camera was sure to see, for the timeline: spans [from, to, step, whether that step was due]."""
        order = {s["id"]: i for i, s in enumerate(status["steps"])}
        if reading["step"] not in order or reading["sure"] < STEP_CONFIDENCE_THRESHOLD:
            return
        now = sum(s["status"] == "COMPLETED" for s in status["steps"])
        # The end of the step before and the beginning of the next one belong to the plan, unless that is on hold.
        fits = order[reading["step"]] in ((now - 1, now) if status["recovery"]["active"] else (now - 1, now, now + 1))
        last = self._readings[-1] if self._readings else None
        if last and last[2:] == [reading["step"], fits] and clock - last[1] < 1:
            last[1] = clock
        else:
            self._readings.append([clock, clock, reading["step"], fits])

    def _state_bytes(self, own=True):
        """own: for a page on this machine. Others do not get what is dictated, nor its name when it is saved."""
        spoken, mic = self._dictation, dict(self.listener.state)
        mic["ready"] = mic.pop("device") is not None      # not its name, which is often that of its owner
        state = {**self._state, "mic": mic, "dictation": spoken.draft if own and spoken else None, "saved": self._saved if own else None}
        return json.dumps(state, separators=(",", ":"), default=float).encode()               # default: numpy's numbers

    def _send(self, kind, payload, own=None):
        """own: only to the pages on this machine, or only to the others."""
        message = packed(kind, payload)
        with self._lock:
            for viewer in self._viewers:
                if own in (None, viewer.own):
                    viewer.put(message)
        return message

    def begin(self, title, steps, source):
        """A new run is being loaded. source: name of the video, None for the camera."""
        plan = lambda s: s.get("duration_hint_sec") or ACTIONS.get(s.get("action"), {}).get("duration_hint_sec", 5)
        with self._lock:
            self._last_frame = self._first = None
            self._clock, self._done = 0.0, {}
            self._events.clear()
            self._readings.clear()
            self._state = {"phase": "loading", "run": next(self._numbers), "title": title, "source": source,
                           "steps": [{"id": s["id"], "name": s["name"], "number": s.get("number", s["id"]), "status": "PENDING",
                                      "plan": plan(s)} for s in steps]}
        self._end_dictation()                             # and from now on _dictate() refuses to begin one
        self.show()

    def put_nowait(self, event):
        """The pipeline's events; it treats the monitor like the queue of the Qt window."""
        kind, what = event
        if kind == "status":
            self.show(status=what)
            return
        with self._lock:
            if kind == "step_complete":
                what = what.step_id
                self._done = {**self._done, what: round(self._clock, 2)}
            self._events.append({"n": next(self._numbers), "clock": round(self._clock, 2), "kind": kind, "what": what})

    def put(self, event, timeout=None):
        self.put_nowait(event)

    # ── from the page ────────────────────────────────────────────────────

    def attach(self, pipeline):
        """The run that orders from the page go to. It takes over the settings and the microphone."""
        self._pipeline = pipeline
        if pipeline is not None:
            self._hush()
            pipeline.voice.listener = self.listener
            pipeline.configure(**self.console.settings(self.project))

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
        """Carry out a POST. Returns an error text, or None; ValueError is an error text too."""
        path, query = what.path, parse_qs(what.query)
        if path == "/settings":
            self.console.change(handler.json())
            if self._pipeline is not None:
                self._pipeline.configure(**self.console.settings(self.project))
            return None
        if path == "/experiment":
            self.console.save(handler.json())
            return None
        if path == "/microphone" and query.get("on") in (["1"], ["0"]):
            on = query["on"] == ["1"]
            if not on:
                self._end_dictation()
            self.listener.switch(on)
            return None
        if path == "/dictation":
            if "end" in query:
                self._end_dictation()
            else:
                self._dictate(handler.json())
            self.show()
            return None
        if path in ("/stop", "/repeat"):
            if self._pipeline is None:
                return "No experiment is running."
            if path == "/repeat":
                self._pipeline.repeat_instruction()
            else:
                self.show(stopped=True)
                self._pipeline.stop()
            return None
        if path == "/confirm":
            step = query.get("step", [""])[0]
            if self._pipeline is None or not step.isdecimal():
                return "There is no step to confirm."
            self._pipeline.manual_requests.put(int(step))
            return None
        project = self.project
        if "experiment" in parse_qs(what.query, keep_blank_values=True):
            project = self.console.project(query.get("experiment", [""])[0])       # "" is the built-in one
        if path == "/open":
            name = re.sub(r"[^\w.-]+", "_", query.get("name", ["video"])[0])[-80:]
            size = handler.size()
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
        self.project = project
        self._orders.put(source)
        if self._pipeline is not None:
            self._pipeline.stop()
        return None

    # ── from the microphone ──────────────────────────────────────────────

    def _heard(self, sentence):
        """Something was said; the listener's thread tells it."""
        spoken, run = self._dictation, self._pipeline
        if spoken is not None:
            if answer := spoken.hear(sentence):
                self._say(answer)
            if spoken.over:
                self._end_dictation()
        elif run is not None:
            run.hear(sentence)
            return
        elif words := self._questions.addressed(sentence):
            answer = "The experiment is still being loaded." if self._state["phase"] == "loading" else "No experiment is running."
            self._say(answer)
            self.put_nowait(("heard", {"words": words, "answer": answer}))
        self.show()

    def _dictate(self, form):
        """From now on every sentence is about a new experiment, or about the one in the form of the page.
        This ends the running one, but only when speaking can work."""
        loading = "An experiment is being loaded. Try again in a moment."
        with self._one_starts:
            if self._state["phase"] == "loading":
                raise ValueError(loading)
            spoken = Dictation(form, self.console.save)
            question = spoken.begin()
            self._end_dictation()                         # of another page
            self._was_on = self.listener.state["on"]
            self.listener.switch(True)
            late = time.monotonic() + ENDS_S
            if (run := self._pipeline) is not None:
                run.stop()
            while self._pipeline is not None and time.monotonic() < late:
                time.sleep(.05)
            with self._lock:                              # meanwhile somebody may have pressed something else
                problem = ("The running experiment has not ended yet. Try again in a moment." if self._pipeline is not None
                           else loading if self._state["phase"] == "loading"
                           else "The microphone was turned off." if not self.listener.state["on"]
                           else None)
                self._dictation = None if problem else spoken
            if problem:
                if not self._was_on:
                    self.listener.switch(False)
                raise ValueError(problem)
            self._say(question)

    def _end_dictation(self):
        with self._lock:
            spoken, self._dictation = self._dictation, None
        if spoken is not None:
            if spoken.saved:
                self._saved = {"n": next(self._numbers), "name": spoken.saved}
            self.listener.switch(self._was_on)

    def _say(self, text):
        """Between two runs, when no pipeline has a voice."""
        with self._lock:
            if self._voice is None:
                self._voice = VoiceAlertSystem(enabled=False)
                self._voice.listener = self.listener
            self._voice.switch(self.console.settings()["voice"])
            self._voice.speak(text)

    def _hush(self):
        with self._lock:
            voice, self._voice = self._voice, None
        if voice is not None:
            voice.close()

    # ── the pages ────────────────────────────────────────────────────────

    def watch(self, own):
        viewer = Viewer(own)
        with self._lock:
            self._viewers.append(viewer)
        if self._last_frame:
            viewer.put(self._last_frame)
        viewer.put(packed(STATE, self._state_bytes(own)))
        return viewer

    def leave(self, viewer):
        with self._lock:
            self._viewers.remove(viewer)

    def mesh(self):
        if self._mesh is None:
            self._mesh = mesh_bytes()
        return self._mesh

    def setup(self):
        """Everything the page's other tabs start from."""
        return {"settings": self.console.settings(self.project), "experiments": self.console.experiments(),
                "machine": {**self.console.machine(), "share": self.network_url(), "microphone": self.listener.state["device"]}}


def answers(port):
    """Whether something listens there already: an address that may be reused must still never be shared."""
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"                 # so a restarted monitor takes its port back at once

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

    def size(self):
        text = self.headers.get("Content-Length") or ""
        if not text.isdecimal():
            raise ValueError("The request does not say how long it is.")
        return int(text)

    def json(self):
        if self.size() > 1 << 16:
            raise ValueError("The request is too long.")
        return json.loads(self.rfile.read(self.size()))

    def _json(self, data):
        self._answer(json.dumps(data).encode(), "application/json")

    def _file(self, path):
        with path.open("rb") as f:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            shutil.copyfileobj(f, self.wfile)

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
        path, query = urlsplit(self.path).path, parse_qs(urlsplit(self.path).query)
        if not self._may_watch():
            self._answer(b"This monitor is not shared, or not under this name.", "text/plain", HTTPStatus.FORBIDDEN)
        elif path in PAGES:
            name, kind = PAGES[path]
            self._answer((WEB / name).read_bytes(), kind + "; charset=utf-8")
        elif path == "/mesh":
            self._answer(self.monitor.mesh(), "application/octet-stream")
        elif path == "/me":
            self._json({"operator": self._own_machine()})
        elif path == "/live":
            self._live()
        elif not self._own_machine():                     # those who watch need no more
            self._answer(b"Only the machine that runs the monitor can see this.", "text/plain", HTTPStatus.FORBIDDEN)
        elif path == "/setup":
            self._json(self.monitor.setup())
        elif path == "/runs":
            self._json(self.monitor.console.runs())
        elif path == "/draft":
            try:
                steps = self.monitor.console.draft("draft", query.get("step", []))["steps"]
                self._json([{"crew": s["action"] == "manual", "help": ACTIONS.get(s["action"], {}).get("help")} for s in steps])
            except ValueError as exc:
                self._answer(str(exc).encode(), "text/plain; charset=utf-8", HTTPStatus.BAD_REQUEST)
        elif path in ("/log", "/recording") and (file := self.monitor.console.download(path[1:], query.get("name", [""])[0])):
            self._file(file)
        else:
            self._answer(b"Not found.", "text/plain", HTTPStatus.NOT_FOUND)

    def _live(self):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        viewer = self.monitor.watch(self._own_machine())
        try:
            while True:
                # Silence now and then becomes an empty message: it finds pages that have gone.
                self.wfile.write(viewer.get(5) or packed(0, b""))
        finally:
            self.monitor.leave(viewer)

    def do_POST(self):
        what, origin = urlsplit(self.path), self.headers.get("Origin", "")
        if not self._own_machine() or origin != f"http://{self.headers.get('Host')}":
            self.close_connection = True
            self._answer(b"Only the machine that runs the monitor can do this.", "text/plain", HTTPStatus.FORBIDDEN)
            return
        try:
            error = self.monitor.order(what, self)
        except json.JSONDecodeError:
            error = "The request could not be read."
        except ValueError as exc:
            error = str(exc)
        except OSError as exc:
            logger.exception("A change asked for on the page failed.")   # the traceback names it
            error = f"This could not be saved: {exc.strerror or exc}."
        self.close_connection = True
        self._answer((error or "").encode(), "text/plain; charset=utf-8", HTTPStatus.BAD_REQUEST if error else HTTPStatus.OK)
