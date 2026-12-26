"""
Plays a camera or video file at its own speed beside the analysis.

Reading, recording and showing happen here for every frame. The analysis takes the newest frame when it is
ready for one, so a slow analysis neither slows the picture down nor leaves holes in the recording.
"""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class Playback:
    def __init__(self, cap, fps, each, every=False):
        """fps: of a file, None for a camera. each(frame, t) is called for every frame, t in seconds: the file's own
        time or the camera's clock. every: wait until the analysis has taken each frame (files only)."""
        self._cap, self._fps, self._each, self._every = cap, fps, each, every and fps is not None
        self._new, self._frame, self._stopping, self._ended = threading.Condition(), None, False, False
        self.error = None
        self._thread = threading.Thread(target=self._run, name="playback", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self._play()
        except Exception as exc:                          # raised again in read(), where somebody listens
            self.error = exc
        with self._new:
            self._ended = True
            self._new.notify_all()

    def _play(self):
        start, i = time.monotonic(), 0
        while not self._stopping:
            ok, frame = self._cap.read()
            if not ok:
                return
            t = time.monotonic()
            if self._fps:
                t = i / self._fps
                ahead = start + t - time.monotonic()
                if ahead < -1:                            # the machine slept or was busy: go on from here, do not race
                    start -= ahead
            with self._new:
                if self._fps and not self._every and ahead > 0:
                    self._new.wait_for(lambda: self._stopping, ahead)
                if self._every:
                    self._new.wait_for(lambda: self._stopping or self._frame is None)
            if self._stopping:
                return
            frame = self._each(frame, t)
            with self._new:
                self._frame = i, t, frame
                self._new.notify_all()
            i += 1

    def stalled(self, seconds):
        """Waits for the next frame or the end. True when neither has come within this time."""
        with self._new:
            return not self._new.wait_for(lambda: self._frame is not None or self._ended, seconds)

    def read(self):
        """The newest (number, time, frame) nobody has taken yet; waits for one. None after the last."""
        with self._new:
            self._new.wait_for(lambda: self._frame is not None or self._ended)
            taken, self._frame = self._frame, None
            self._new.notify_all()
        if taken is None and self.error is not None:
            raise self.error
        return taken

    def stop(self):
        """Ends the playing and waits for it, so that the caller may close what `each` writes to."""
        with self._new:
            self._stopping = True
            self._new.notify_all()
        self._thread.join(10)
        if self.reading:
            logger.warning("The video source did not end within 10 s.")

    @property
    def reading(self):
        """Whether the source is still in use. After stop() that means it hangs."""
        return self._thread.is_alive()
