"""An error in the live loop must not cost the recording, leave a window that looks alive or leave the crew unwarned."""
import queue
import signal
import threading
import time

import cv2
import numpy as np
import pytest

import pipeline.har_pipeline as har_pipeline
from config.experiment_config import STEP_ALARM_FRAMES
from gui.console import Console
from gui.monitor import Monitor
from pipeline.voice_alert import SENTENCE_END, VoiceAlertSystem

FAULT = "Attention. Monitoring has stopped. Steps are no longer checked."


@pytest.fixture
def make(tmp_path, monkeypatch, tiny_lstm_ckpt):
    """A run of a film of twelve pictures. `then` happens while the eighth is analysed."""
    film = cv2.VideoWriter(str(tmp_path / "camera.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for shade in range(12):
        film.write(np.full((180, 320, 3), shade * 20, np.uint8))
    film.release()
    monkeypatch.setattr(har_pipeline, "LOCAL_RECORDING_DIR", str(tmp_path / "recordings"))

    def make(then, **options):
        seen, live = [], har_pipeline.HARPipeline(source=str(tmp_path / "camera.mp4"), **{"every_frame": True, **options},
                                                  lstm_path=str(tiny_lstm_ckpt("model.pt", feature_layout="pose132+obj11")))

        def perceive(frame, timings=None):
            seen.append(frame)
            if len(seen) == 8:
                then(live)
            return [], np.zeros(132, np.float32)
        monkeypatch.setattr(live, "_perceive", perceive)
        return live
    return make


def fail(*args, **options):
    raise TypeError("a fault")


def ctrl_c(live):
    raise KeyboardInterrupt


def stop_and_fail(live):
    live.stop()
    fail()


def confirm_all_steps_and_fail(live):
    for step in range(1, 9):
        for _ in range(STEP_ALARM_FRAMES):
            live.state_machine.feed_prediction(step, .95, entropy=.1)
    assert live.state_machine.experiment_complete
    fail()


def fail_to_close(live):
    """The film plays to its end."""
    live.voice.close = fail


@pytest.mark.parametrize("error, broken", [(TypeError("a fault"), None), (KeyboardInterrupt(), None),
                                           (TypeError("a fault"), "speak"), (TypeError("a fault"), "close")],
                         ids=["fault", "ctrl_c", "and the voice cannot speak", "and the voice cannot be closed"])
def test_a_broken_off_live_loop_keeps_the_recording_and_is_reported(error, broken, tmp_path, make):
    window = queue.Queue()

    def then(live):
        if broken:
            setattr(live.voice, broken, lambda *args, **options: 1 / 0)
        raise error
    live = make(then, gui_queue=window, enable_voice=False)
    with pytest.raises(type(error)) as raised:             # still ends up in the console
        live.run()
    assert raised.value is error

    (recording,) = (tmp_path / "recordings").glob("*.mp4")
    assert cv2.VideoCapture(str(recording)).get(cv2.CAP_PROP_FRAME_COUNT) >= 8
    assert list(window.queue)[-1] == ("stopped", repr(error))
    log = open(live.exp_logger.get_log_path(), encoding="utf-8").read()
    assert f"Monitoring stopped: {error!r}" in log and "Steps Completed: 0/8 | Outcome: INCOMPLETE" in log


@pytest.mark.parametrize("display", ["web", "qt", "headless"])
def test_the_crew_hears_all_of_the_message_and_the_display_does_not_wait_for_it(display, tmp_path, monkeypatch, make):
    page, window, broken, heard = Monitor(port=0, console=Console(file=tmp_path / "settings.json")), queue.Queue(), threading.Event(), []
    options, shown = {
        "web": (dict(monitor=page), lambda: page._state.get("error") == "Monitoring stopped. a fault" and page._state["events"][-1]["kind"] == "stopped"),
        "qt": (dict(gui_queue=window), lambda: window.queue[-1] == ("stopped", "TypeError('a fault')")),
        "headless": (dict(headless=True), lambda: True)}[display]

    def say(sentence):                                     # without a sound
        assert broken.wait(20)                             # "Experiment started." is being said when it happens
        time.sleep(.1)
        heard.append((sentence, shown()))
    monkeypatch.setattr(VoiceAlertSystem, "_backends", lambda self: iter([("no sound", say)]))

    def then(live):
        broken.set()
        fail()
    try:
        with pytest.raises(TypeError, match="a fault"):
            make(then, enable_voice=True, **options).run()
    finally:
        page.close()
    assert heard[0][0] == "Experiment started."
    assert heard[-3:] == [(sentence, True) for sentence in SENTENCE_END.split(FAULT)]


@pytest.mark.parametrize("then", [ctrl_c, stop_and_fail, confirm_all_steps_and_fail, fail_to_close, lambda live: None],
                         ids=["ctrl_c", "stopped", "all steps confirmed", "the film ends, closing fails", "the film ends"])
def test_an_expected_end_is_not_announced_as_a_fault(then, make):
    live = make(then, enable_voice=False, headless=True)
    try:
        live.run()
    except (KeyboardInterrupt, TypeError):
        pass
    assert live.voice.history[0].startswith("Experiment started.") and FAULT not in live.voice.history


def test_without_the_page_no_picture_of_a_film_is_left_out(make):
    """Eight pictures last as long as the one that takes long here. The page would leave them out to keep the film's speed."""
    live = make(lambda live: time.sleep(.3), headless=True, every_frame=False)
    live.run()
    assert len(live._times) == live.frame_idx == 12


def test_recording_stream_and_voice_change_while_it_runs(tmp_path, monkeypatch, tiny_lstm_ckpt):
    streams, spoken = [], threading.Event()

    class Streamer:
        def __init__(self, host, port, *_):
            self.to, self.frames, self.available, self.closed = (host, port), 0, host != "10.0.0.9", threading.Event()
            streams.append(self)

        def write(self, frame):
            self.frames += 1

        def close(self):
            self.closed.set()

    monkeypatch.setattr(har_pipeline, "NetworkStreamer", Streamer)
    monkeypatch.setattr(har_pipeline, "LOCAL_RECORDING_DIR", str(tmp_path))
    monkeypatch.setattr(har_pipeline.VoiceAlertSystem, "_backends", lambda self: iter([("test", lambda text: spoken.set())]))
    live = har_pipeline.HARPipeline(source=0, enable_voice=False, lstm_path=str(tiny_lstm_ckpt("model.pt", feature_layout="pose132+obj11")))
    settings = dict(voice=False, reminder_seconds=5, recording=True, streaming=False, stream_host="", stream_port=8554)

    def run(frames=3, **change):
        settings.update(change)
        live.configure(**settings, camera=0)
        for i in range(frames):
            live._store(np.full((180, 320, 3), 9, np.uint8), i / 30)
        return live._gui_status()
    try:
        assert run()["recording_active"] and not streams
        now = run(streaming=True, stream_host="192.168.1.20")
        assert now["streaming_active"] and now["stream_target"] == "192.168.1.20:8554" and streams[0].frames == 3
        now = run(recording=False, stream_port=9000)
        assert not now["recording_active"] and streams[0].closed.wait(2) and streams[1].to == ("192.168.1.20", 9000)
        now = run(stream_host="10.0.0.9")                 # cannot be opened: said, and not tried again with every frame
        assert not now["streaming_active"] and now["stream_target"] == "10.0.0.9:9000" and len(streams) == 3
        assert run(recording=True, streaming=False)["recording_active"] and live._gui_status()["stream_target"] is None
        assert run()["voice"] == "off" and not spoken.is_set()
        live.repeat_instruction()
        assert run(voice=True)["voice"] == "on" and not spoken.is_set()                 # what was said while it was off stays unsaid
        live.repeat_instruction()
        assert spoken.wait(2) and live.voice.history[-1] == "Step 1: Approach the main box."
    finally:
        live.close()
    first, second = sorted(tmp_path.glob("*.mp4"), key=lambda f: f.stat().st_mtime_ns)   # two parts, neither overwritten
    count = lambda f: cv2.VideoCapture(str(f)).get(cv2.CAP_PROP_FRAME_COUNT)
    assert [count(first), count(second)] == [6, 9]


@pytest.mark.parametrize("last, why", [(("stopped", "TypeError('a fault')"), "TypeError('a fault')"), (("camera_lost", None), "camera")],
                         ids=["fault", "camera_lost"])
def test_the_window_no_longer_looks_alive_after_the_loop_stopped(last, why, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    from gui.qt_dashboard import Dashboard
    app = widgets.QApplication.instance() or widgets.QApplication([])     # must outlive the window
    events, confirmed = queue.Queue(), []
    step = {"id": 1, "name": "Open the case", "manual": True}
    window = Dashboard(events, steps=[step], on_confirm=confirmed.append)
    events.put(("status", {"current_step": step, "recording_active": True}))
    window._drain_queue()
    assert "active" in window.footer_label.text() and window.confirm.isEnabled()

    events.put(last)
    window._drain_queue()
    assert "MONITORING STOPPED" in window.alert_label.text() and why in window.alert_label.text()
    assert "active" not in window.footer_label.text()
    window.confirm.click()
    assert confirmed == []                    # nobody would act on it
    window.close()
    app.processEvents()


def test_the_window_says_so_while_steps_are_not_checked(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    from gui.qt_dashboard import Dashboard
    app = widgets.QApplication.instance() or widgets.QApplication([])     # must outlive the window
    events, step, warned = queue.Queue(), {"id": 1, "name": "Open the case"}, []
    window = Dashboard(events, steps=[step])
    for checking in (True, False, True):
        events.put(("status", {"current_step": step, "checking": checking}))
        window._drain_queue()
        warned.append("NOT BEING CHECKED" in window.alert_label.text() and not window.alert_label.isHidden())
    assert warned == [False, True, False]
    window.close()
    app.processEvents()


def test_ctrl_c_ends_the_window_like_closing_it(monkeypatch):
    """It used to abort the whole process, and the recording was never closed."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication
    from gui.qt_dashboard import launch_qt_dashboard
    app = QApplication.instance() or QApplication([])     # must outlive the window
    stopped, handler = [], signal.getsignal(signal.SIGINT)
    QTimer.singleShot(200, lambda: signal.raise_signal(signal.SIGINT))
    launch_qt_dashboard(queue.Queue(), on_close=lambda: stopped.append(True))
    assert stopped == [True]
    assert signal.getsignal(signal.SIGINT) is handler      # a second Ctrl-C works as usual again
