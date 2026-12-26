"""An error in the live loop must not cost the recording or leave a window that looks alive."""
import queue
import signal
import threading

import cv2
import numpy as np
import pytest

import pipeline.har_pipeline as har_pipeline


@pytest.mark.parametrize("error", [TypeError("a fault"), KeyboardInterrupt()], ids=["fault", "ctrl_c"])
def test_a_broken_off_live_loop_keeps_the_recording_and_is_reported(error, tmp_path, monkeypatch, tiny_lstm_ckpt):
    video = cv2.VideoWriter(str(tmp_path / "camera.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for shade in range(12):
        video.write(np.full((180, 320, 3), shade * 20, np.uint8))
    video.release()
    monkeypatch.setattr(har_pipeline, "LOCAL_RECORDING_DIR", str(tmp_path / "recordings"))
    window, seen = queue.Queue(), []
    live = har_pipeline.HARPipeline(source=str(tmp_path / "camera.mp4"), gui_queue=window, enable_voice=False,
                                    lstm_path=str(tiny_lstm_ckpt("model.pt", feature_layout="pose132+obj11")))

    def fails_on_the_eighth_frame(frame, timings=None):
        seen.append(frame)
        if len(seen) == 8:
            raise error
        return [], np.zeros(132, np.float32)

    monkeypatch.setattr(live, "_perceive", fails_on_the_eighth_frame)
    with pytest.raises(type(error)):          # still ends up in the console
        live.run()

    (recording,) = (tmp_path / "recordings").glob("*.mp4")
    assert cv2.VideoCapture(str(recording)).get(cv2.CAP_PROP_FRAME_COUNT) >= 8
    assert list(window.queue)[-1] == ("stopped", repr(error))
    log = open(live.exp_logger.get_log_path(), encoding="utf-8").read()
    assert f"Monitoring stopped: {error!r}" in log and "Steps Completed: 0/8 | Outcome: INCOMPLETE" in log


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
