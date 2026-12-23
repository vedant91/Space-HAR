"""The web monitor: who may do what, what the page is sent, and that a slow analysis costs no video frame."""
import http.client
import json
import struct
import threading
import time

import cv2
import numpy as np
import pytest

from gui import monitor as web
from gui.monitor import FRAME, STATE, Monitor
from pipeline.playback import Playback

STEPS = [{"id": 1, "name": "Open the box"}, {"id": 2, "name": "Close the box"}]


@pytest.fixture
def make():
    made = []

    def make(**options):
        made.append(Monitor(port=0, **options))
        return made[-1]
    yield make
    for m in made:
        m.close()


def ask(m, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", m.port, timeout=5)
    c.request(method, path, body, headers)
    answer = c.getresponse()
    return answer.status, answer.read().decode()


def own(m):
    return {"Origin": f"http://127.0.0.1:{m.port}"}


def messages(m, n):
    c = http.client.HTTPConnection("127.0.0.1", m.port, timeout=5)
    c.request("GET", "/live")
    answer, out = c.getresponse(), []
    while len(out) < n:
        size, kind = struct.unpack("<IB", answer.read(5))
        out.append((kind, answer.read(size)))
        if len(out) == 1:
            yield out[0]                                  # the page is connected now
            continue
        yield out[-1]
    c.close()


class Run:
    """Stands in for the pipeline."""
    def __init__(self):
        import queue
        self.manual_requests, self.stopped = queue.Queue(), False

    def stop(self):
        self.stopped = True


def test_only_the_machine_itself_gives_orders(make):
    m, run = make(), Run()
    m.attach(run)
    assert ask(m, "POST", "/confirm?step=2")[0] == 403                                              # no origin at all
    assert ask(m, "POST", "/confirm?step=2", Origin="http://evil.example")[0] == 403                # another web site
    assert ask(m, "POST", "/confirm?step=2", Origin="http://evil.example", Host="evil.example")[0] == 403      # its name points here
    assert run.manual_requests.empty()
    assert ask(m, "POST", "/confirm?step=2", **own(m))[0] == 200 and run.manual_requests.get_nowait() == 2
    assert ask(m, "POST", "/confirm?step=x", **own(m))[0] == 400
    assert ask(m, "GET", "/", Host="evil.example")[0] == 403 and ask(m, "GET", "/")[0] == 200


def test_a_shared_monitor_can_be_watched_but_not_controlled(make):
    m, run = make(share=True), Run()
    m.attach(run)
    lan = f"192.168.1.20:{m.port}"
    assert ask(m, "GET", "/", Host=lan)[0] == 200 and json.loads(ask(m, "GET", "/me", Host=lan)[1])["operator"] is False
    assert ask(m, "GET", "/live", Host="evil.example")[0] == 403                                    # by name: not even that
    assert ask(m, "POST", "/quit", Host=lan, Origin=f"http://{lan}")[0] == 403 and not run.stopped


def test_only_the_files_of_the_page_are_served(make):
    m = make()
    for path in ("/../main.py", "/monitor.py", "/%2e%2e/main.py", "/mesh/other"):
        assert ask(m, "GET", path)[0] == 404
    assert ask(m, "GET", "/space.js")[0] == ask(m, "GET", "/monitor.css")[0] == 200


def test_an_uploaded_video_becomes_the_next_source(make, tmp_path):
    m, run = make(), Run()
    m.attach(run)
    video = np.random.default_rng(0).integers(0, 255, 3_000_000, np.uint8).tobytes()
    assert ask(m, "POST", "/open?name=notes.txt", b"x", **own(m))[0] == 400
    assert ask(m, "POST", "/again", **own(m))[0] == 200
    assert ask(m, "POST", "/open?name=../../a%20b.mp4", video, **own(m))[0] == 200
    source = m.next_source()                              # the last of the two orders
    assert run.stopped and source.startswith(m._files.name) and source.endswith("a_b.mp4") and ".." not in source.split("/")
    with open(source, "rb") as f:
        assert f.read() == video


def test_the_page_gets_frames_and_state(make):
    m = make()
    m.begin("Sorting", STEPS, "clip.mp4")
    stream = messages(m, 3)
    kind, first = next(stream)
    assert kind == STATE and json.loads(first)["phase"] == "loading" and [s["name"] for s in json.loads(first)["steps"]] == ["Open the box", "Close the box"]
    m.frame(np.full((72, 128, 3), 90, np.uint8), 1.25)
    m.put_nowait(("step_skipped", 1))
    m.show(phase="live", rate=np.float32(12.5), t=3.25)
    kind, frame = next(stream)
    assert kind == FRAME and struct.unpack("<d", frame[:8]) == (1.25,) and cv2.imdecode(np.frombuffer(frame[8:], np.uint8), 1).shape == (72, 128, 3)
    state = json.loads(next(stream)[1])
    assert state["clock"] == 2                            # a camera's times start anywhere, the clock at 0
    assert state["phase"] == "live" and state["rate"] == 12.5 and state["events"][0]["kind"] == "step_skipped"


@pytest.mark.parametrize("outfit", ["crew", "suit"])
def test_the_mesh_for_the_graphics_card_is_whole(outfit):
    data = web.mesh_bytes(outfit)
    n, faces, k = np.frombuffer(data, "<u4", 3).tolist()
    assert k == 5                                         # what the page's shader takes
    pad = lambda size: size + -size % 4
    assert len(data) == 12 + 24 * n + 4 * k * n + 12 * faces + pad(k * n) + pad(3 * n)
    at = 12 + 24 * n
    np.testing.assert_allclose(np.frombuffer(data, "<f4", k * n, at).reshape(n, k).sum(1), 1, atol=1e-3)
    assert np.frombuffer(data, "<u4", 3 * faces, at + 4 * k * n).max() == n - 1
    assert np.frombuffer(data, "u1", k * n, at + 4 * k * n + 12 * faces).max() < 24


class Film:
    """A video of n frames, each holding its own number."""
    def __init__(self, n, fails_at=None):
        self.i, self.n, self.fails_at = -1, n, fails_at

    def read(self):
        self.i += 1
        if self.i == self.fails_at:
            raise OSError("the cable came out")
        return self.i < self.n, np.array([self.i])


def test_a_slow_analysis_loses_no_frame_of_the_video():
    stored, taken = [], []
    start = time.monotonic()
    play = Playback(Film(40), 100, lambda f, t: stored.append((int(f[0]), t)) or f)
    while (got := play.read()) is not None:
        taken.append(got[0])
        time.sleep(.05)
    play.stop()
    assert [i for i, _ in stored] == list(range(40)) and [t for _, t in stored] == [i / 100 for i in range(40)]
    assert .35 < time.monotonic() - start < 2 and taken == sorted(set(taken)) and 4 < len(taken) < 20


def test_every_frame_is_analysed_when_asked():
    taken, play = [], Playback(Film(15), 1000, lambda f, t: f, every=True)
    while (got := play.read()) is not None:
        taken.append(got[0])
        time.sleep(.003)
    assert taken == list(range(15))


def test_a_camera_that_fails_is_reported_and_stop_ends_the_playing():
    play = Playback(Film(9, fails_at=3), None, lambda f, t: f, every=True)
    with pytest.raises(OSError, match="cable"):
        while play.read() is not None:
            pass
    endless = Playback(Film(10 ** 9), 20, lambda f, t: f)
    endless.read()
    endless.stop()
    assert not any(t.name == "playback" for t in threading.enumerate())
