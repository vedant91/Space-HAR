"""A live camera that stops sending pictures is told by the voice, in the log and on the page. A video that ends is not."""
import json
import queue
import threading
import time

import numpy as np
import pytest

from config.experiment_config import STEP_ALARM_FRAMES
from gui.console import Console
from gui.monitor import STATE, Monitor
from pipeline import har_pipeline
from pipeline.har_pipeline import HARPipeline
from pipeline.voice_alert import VoiceAlertSystem

LOST = "Attention. The camera has stopped. Steps are no longer checked."
PAUSED = "Attention. Steps are not being checked. Too few pictures arrive."
PICTURE = np.zeros((180, 320, 3), np.uint8)
EVERYWHERE = pytest.mark.parametrize("display", ["web", "qt", "headless"])       # without the page the voice is all the crew has


class Camera:
    """Stands in for a webcam. After some pictures `then` answers, by default like a camera without its cable."""

    def __init__(self, pictures=5, then=lambda: (False, None)):
        self.pictures, self.then, self.released = pictures, then, False

    def isOpened(self):
        return True

    def set(self, what, value):
        return True

    def get(self, what):
        return 30.0

    def read(self):
        time.sleep(.005)
        if self.pictures == 0:
            return self.then()
        self.pictures -= 1
        return True, PICTURE.copy()

    def release(self):
        self.released = True


@pytest.fixture
def make(monkeypatch, tiny_lstm_ckpt):
    """A run that finds nobody in its pictures."""
    made = []

    def make(camera, source=0, voice=False, **display):
        monkeypatch.setattr(har_pipeline.cv2, "VideoCapture", lambda _: camera)
        made.append(HARPipeline(source=source, enable_voice=voice, enable_recording=False,
                                lstm_path=str(tiny_lstm_ckpt("camera.pt")), **{"headless": True, **display}))
        monkeypatch.setattr(made[-1], "_perceive", lambda frame, timings=None: ([], np.zeros(132, np.float32)))
        return made[-1]
    yield make
    for live in made:
        live.close()


@pytest.fixture
def page(tmp_path, monkeypatch):
    """The real monitor. `sent` is what an open page gets, `on` what happens as soon as the page has such an event."""
    page = Monitor(port=0, console=Console(file=tmp_path / "settings.json"))
    page.sent, page.on = [], {}

    def send(kind, payload):
        if kind == STATE:
            page.sent.append(json.loads(payload))
            for event in page.sent[-1]["events"]:
                page.on.pop(event["kind"], lambda: None)()
    monkeypatch.setattr(page, "_send", send)
    page.begin("Sorting", [], None)
    yield page
    page.close()


def shown_on(display, page):
    return {"web": dict(monitor=page), "qt": dict(gui_queue=queue.Queue(), headless=False), "headless": {}}[display]


def log_of(live):
    return [json.loads(line) for line in live.exp_logger.jsonl_path.read_text().splitlines()]


def test_a_lost_camera_is_told_in_the_terminal(make):
    camera = Camera()
    live = make(camera)
    live.run()
    assert camera.released                                   # or it could not be opened again
    assert live.voice.history[-1] == LOST
    alert, end = log_of(live)[-2:]
    assert alert["event"] == "alert" and "camera has stopped" in alert["message"]
    assert end["event"] == "experiment_ended" and end["outcome"] == "INCOMPLETE"


def test_the_page_knows_at_once_and_closing_waits_for_the_end_of_the_sentence(make, page, monkeypatch):
    heard = []

    def speak(text):
        time.sleep(.3)
        now = page.sent[-1]
        heard.append((text, now["phase"], [e["kind"] for e in now["events"]]))
    monkeypatch.setattr(VoiceAlertSystem, "_backends", lambda self: iter([("no sound", speak)]))
    camera = Camera()
    make(camera, voice=True, monitor=page).run()
    assert heard[-3:] == [(sentence, "ended", ["camera_lost"]) for sentence in LOST.replace(". ", ".|").split("|")]
    assert camera.released


def test_a_lost_camera_stays_the_last_word_when_something_fails_after_it(make, page, monkeypatch):
    """Said once: a second message would take the place of the first, which still waits."""
    show = page.show

    def broken(**state):
        if state.get("phase") == "ended":
            raise OSError("the page is gone")
        show(**state)
    monkeypatch.setattr(page, "show", broken)
    live = make(Camera(), monitor=page)
    with pytest.raises(OSError):
        live.run()
    assert live.voice.history[-1] == LOST


@EVERYWHERE
def test_a_run_that_could_not_even_start_is_not_told_as_one_that_stopped(make, page, display):
    camera = Camera()
    camera.isOpened = lambda: False
    live = make(camera, **shown_on(display, page))
    with pytest.raises(RuntimeError, match="could not be opened"):
        live.run()
    assert live.voice.history == ["Attention. Monitoring could not start. Steps are not being checked."]
    assert "could not be opened" in log_of(live)[-1]["message"]
    if display == "web":
        assert page.sent[-1]["phase"] == "error"
    if display == "qt":                                      # or the window would stay open and look alive
        assert live.gui_queue.queue[-1][0] == "stopped" and "could not be opened" in live.gui_queue.queue[-1][1]


def confirm_all_steps(live):
    for step in range(1, 9):
        for _ in range(STEP_ALARM_FRAMES):
            live.state_machine.feed_prediction(step, .95, entropy=.1)
    assert live.state_machine.experiment_complete


@pytest.mark.parametrize("hangs", [0, .8])
@pytest.mark.parametrize("source, before_the_end", [
    ("clip.mp4", lambda live: None), (0, HARPipeline.stop), (0, confirm_all_steps),
], ids=["a video", "stopped", "all steps confirmed"])
def test_an_expected_end_raises_no_alarm(make, page, monkeypatch, source, before_the_end, hangs):
    monkeypatch.setattr(har_pipeline, "RATE_SPAN_S", .4)
    camera = Camera()
    live = make(camera, source, monitor=page)
    camera.then = lambda: (before_the_end(live), time.sleep(hangs))    # None is as good as False
    live.run()
    assert LOST not in live.voice.history and not [e for e in log_of(live) if "camera" in e.get("message", "")]


def test_a_camera_that_hangs_is_told_once_and_goes_on_by_itself(make, page, monkeypatch):
    monkeypatch.setattr(har_pipeline, "RATE_SPAN_S", .3)
    back = threading.Event()
    live = make(Camera(then=lambda: (back.wait(5), PICTURE.copy())), monitor=page)
    page.on = {"check_paused": lambda: threading.Timer(.7, back.set).start(), "check_resumed": live.stop}
    live.run()
    assert live.voice.history[1:] == [PAUSED, "Steps are being checked again. Approach the main box."]
    paused, resumed = [e["message"] for e in log_of(live) if e["event"] == "alert"]
    assert "the camera sends no pictures" in paused and "again" in resumed
    first = next(i for i, state in enumerate(page.sent) if state["events"])
    before, during = page.sent[first - 1:first + 1]
    assert before["status"]["checking"] and not during["status"]["checking"] and during["rate"] == 0
    assert during["t"] == before["t"]                        # no picture was analysed: the page counts the seconds since


@EVERYWHERE
def test_a_camera_that_never_sends_a_picture_is_told_too(make, page, monkeypatch, display):
    monkeypatch.setattr(har_pipeline, "RATE_SPAN_S", .1)
    live = make(Camera(0, then=lambda: (threading.Event().wait(1), None)), **shown_on(display, page))
    live.run()
    assert live.voice.history[1:] == [PAUSED, LOST]
    paused, lost = [e["message"] for e in log_of(live) if e["event"] == "alert"]
    assert "the camera sends no pictures" in paused and "camera has stopped" in lost
    if display == "web":
        assert [s["phase"] for s in page.sent if s["events"]] == ["live", "ended"]
    if display == "qt":
        assert [status["checking"] for kind, status in live.gui_queue.queue if kind == "status"] == [False]


def test_a_run_can_be_stopped_while_its_camera_hangs(make, page, monkeypatch):
    """A capture that is released while a read still hangs in it brings the whole program down."""
    monkeypatch.setattr(har_pipeline, "RATE_SPAN_S", .1)
    monkeypatch.setattr(har_pipeline.Playback, "stop", lambda self: setattr(self, "_stopping", True))      # the real one waits 10 s for it
    back = threading.Event()
    camera = Camera(then=lambda: (back.wait(20), PICTURE))
    live = make(camera, monitor=page)
    page.on = {"check_paused": live.stop}
    start = time.monotonic()
    live.run()
    took, released = time.monotonic() - start, camera.released
    back.set()
    assert took < 10 and not released
    assert live.voice.history[-1] == PAUSED                  # it was stopped, not lost
