"""An error in the live loop must not cost the recording or leave a window that looks alive."""
import queue
import signal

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
    assert f"Monitoring stopped: {error!r}" in open(live.exp_logger.get_log_path(), encoding="utf-8").read()


def test_the_window_no_longer_looks_alive_after_the_loop_stopped(monkeypatch):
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

    events.put(("stopped", "TypeError('a fault')"))
    window._drain_queue()
    assert "MONITORING STOPPED" in window.alert_label.text() and "TypeError('a fault')" in window.alert_label.text()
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
