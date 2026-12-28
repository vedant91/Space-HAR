"""
Offline speech to text: what is said near this machine, as sentences.

    listener = Listener(print)
    listener.switch(True)

The microphone and the recogniser (Moonshine Voice) run in a process of their own: the voice looks for its loudspeaker
again before every sentence, which would cut a microphone in the same process, and a crash there must not end the
monitoring. The sound stays in the memory of that process and is never stored or sent.

The process ends after any fault, and the Listener starts it again. It also ends with its parent, so that no
microphone stays open. It is told "deaf" or "hear", one word a line, and answers with one JSON object a line: device,
problem and speaking change the state, said is a sentence.
"""
from __future__ import annotations

import contextlib
from importlib.util import find_spec
import json
import logging
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "speech" / "small-streaming-en"
COMMAND = [sys.executable, "-m", "pipeline.voice_input"]
WORDS = "Monitor,main box,red box,yellow box,step"          # more likely here than elsewhere
RETRY_S = 3                                   # from a fault to the next try
SILENT_S = 3                                  # without permission macOS gives a microphone that is perfectly silent
GONE_S = 2                                    # no sound at all, not even silence: it was unplugged
LATE_S = 10                                   # so far behind, an answer would come too late
ECHO_S = .4                                   # what the program says stays in the room a little longer
OFF = {"on": False, "device": None, "problem": None, "speaking": False}


def missing() -> str | None:
    """What has to be installed before anybody can be heard."""
    if find_spec("moonshine_voice") is None:
        return "Speech recognition is not installed. Run: pip install moonshine-voice==0.1.6"
    if not (MODEL / "encoder.ort").is_file():
        return "The speech model is not on this machine. Run: python tools/fetch_speech_model.py"
    return None


class Listener:
    """The microphone of this machine. It is off until somebody turns it on.

    hear(sentence) is called for all that is said, changed() when `state` is a new one, both from another thread."""

    def __init__(self, hear, changed=lambda: None):
        self._hear, self._changed = hear, changed
        self._lock, self._process, self._deaf = threading.RLock(), None, False
        self.state = OFF

    def switch(self, on: bool):
        """ValueError says what is missing."""
        with self._lock:
            if on == (self._process is not None):
                return
            if on:
                if problem := missing():
                    raise ValueError(problem)
                try:
                    self._start()
                except OSError as exc:
                    raise ValueError(f"Speech recognition cannot run: {exc}") from None
                self.state = {**OFF, "on": True}
            else:
                process, self._process, self.state = self._process, None, OFF
                with contextlib.suppress(OSError):
                    process.stdin.close()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        self._changed()

    def close(self):
        self.switch(False)

    def deaf(self, on: bool):
        """Take no notice of what is heard, because the program itself speaks."""
        if on != self._deaf:
            self._deaf = on
            self._order(self._process)

    def _order(self, process):
        with contextlib.suppress(OSError, ValueError):       # it has just ended, and _read knows
            if process is not None:
                process.stdin.write("deaf\n" if self._deaf else "hear\n")
                process.stdin.flush()

    def _start(self):
        self._process = subprocess.Popen(COMMAND, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        threading.Thread(target=self._read, args=(self._process,), name="listener", daemon=True).start()
        if self._deaf:                        # "hear" would cost the first words
            self._order(self._process)

    def _tell(self, process, **news):
        with self._lock:
            if process is not self._process:  # switched off meanwhile
                return
            self.state = {**self.state, **news}
        self._changed()

    def _read(self, process):
        for line in process.stdout:
            news = json.loads(line)
            said = news.pop("said", None)
            self._tell(process, **news)
            if said and process is self._process:
                try:
                    self._hear(said)
                except Exception:             # the next sentence may be answered
                    logger.exception("A spoken sentence could not be answered.")
        process.wait()
        if not self.state["problem"]:
            self._tell(process, device=None, speaking=False, problem="The speech recognition has stopped. It starts again.")
        while process is self._process:       # not switched off
            time.sleep(RETRY_S)
            with self._lock, contextlib.suppress(OSError):               # this machine runs too much: once more
                if process is self._process:
                    self._start()


# ── in the process of its own ────────────────────────────────────────────

def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl-C ends the parent, and that ends this
    out = os.dup(1)                                         # for the parent only, whatever a library prints
    os.dup2(2, 1)

    def tell(**news):
        os.write(out, f"{json.dumps(news)}\n".encode())     # in one piece, as two threads may tell something

    def fail(problem):
        try:
            tell(device=None, speaking=False, problem=problem)
        finally:
            os._exit(1)                                     # at once: closing a microphone that was unplugged may hang
    try:
        _listen(tell, fail)
    except Exception as exc:
        fail(f"Speech recognition cannot run: {exc}")


def _listen(tell, fail):
    """Until something fails. fail(problem) never returns."""
    import sounddevice
    deaf_until = 0.

    def orders():
        nonlocal deaf_until
        for order in sys.stdin:
            deaf_until = math.inf if order == "deaf\n" else time.monotonic() + ECHO_S
        os._exit(0)

    sounds, most = queue.Queue(), math.inf                  # pieces of a tenth of a second, None for one that does not count

    def record(sound, *_):
        sounds.put(None if time.monotonic() < deaf_until else sound[:, 0].copy())
        if sounds.qsize() > most:                           # not checked below, where a recogniser that hangs would hide it
            fail("This machine is too slow for speech recognition.")

    def next_sound():
        try:
            return sounds.get(timeout=GONE_S)
        except queue.Empty:
            fail("The microphone does not answer. Is it still connected?")

    threading.Thread(target=orders, daemon=True).start()
    try:
        device = sounddevice.query_devices(kind="input")
    except (sounddevice.PortAudioError, ValueError):
        fail("No microphone is connected.")
    rate = int(device["default_samplerate"])
    stream = sounddevice.InputStream(samplerate=rate, channels=1, dtype="float32", blocksize=rate // 10, callback=record)
    stream.start()                                          # and never closed, see fail()
    since = time.monotonic()
    while (first := next_sound()) is None or not first.any():
        if first is None:
            since = time.monotonic()
        elif time.monotonic() - since > SILENT_S:
            fail("No sound comes from the microphone. Allow it in the privacy settings of this machine, or unmute it.")
    sentences = _sentences(tell)                            # the model is loaded only now: a missing microphone is looked for often
    sounds, most = queue.Queue(), 10 * LATE_S               # what was said while it was loaded would be answered too late
    tell(device=device["name"], problem=None)
    while True:
        sentences(next_sound(), rate)


def _sentences(tell):
    """The recogniser: a function that takes the sound piece by piece and tells what was said."""
    from moonshine_voice.moonshine_api import ModelArch
    from moonshine_voice.transcriber import LineCompleted, LineStarted, Transcriber
    recogniser = Transcriber(str(MODEL), ModelArch.SMALL_STREAMING, update_interval=.3,
                             options={"return_audio_data": False, "keyterms": WORDS, "keyterm_boost": 3.0})
    stream = None

    def happened(event):
        if isinstance(event, LineStarted):
            tell(speaking=True)
        elif isinstance(event, LineCompleted):
            tell(speaking=False, said=event.line.text.strip())

    def feed(sound, rate):
        nonlocal stream
        if sound is None:                                   # forget the sentence that has begun
            if stream is not None:
                stream.close()                              # after stop() and start() a rest of it would be heard, as "you"
                stream = None
                tell(speaking=False)
            return
        if stream is None:
            stream = recogniser.create_stream()
            stream.add_listener(happened)
            stream.start()
        stream.add_audio(sound.tolist(), rate)
    return feed


if __name__ == "__main__":
    main()
