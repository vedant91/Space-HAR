"""Offline spoken guidance for the BAS procedure."""

from collections import deque
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Optional

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.experiment_config import VOICE_NUMBER

logger = logging.getLogger(__name__)
MODEL = Path(__file__).resolve().parents[1] / "models" / "voice" / "model.onnx"
RATE = 24000                                  # samples per second of the bundled voice


def _sentences(text, rewrite):
    """What the bundled voice says for a text, sentence by sentence: "Pause." is heard while the rest is not ready yet.
    `rewrite` is the step of its reader that turns figures and units into words."""
    for sentence in re.split(r"(?<=\w{4}[.!?])\s+(?![a-z\d])", text.strip()):         # not after "No." or "Dr."
        words = rewrite(sentence)
        if any(c.isalpha() and not c.isascii() for c in words):
            # The reader leaves such letters out in silence, and so does an English system voice.
            logger.warning("The bundled voice cannot read %r. Set voice_cue or voice.system_voice.", sentence)
            yield "Please read the screen."
        elif re.search("[a-zA-Z0-9]", words):         # there is something to say, unlike in a cue that is only "-"
            yield sentence


def _load_bundled():
    """The voice in models/voice: a function from a text to the sounds of its sentences."""
    import numpy as np
    import onnxruntime
    from third_party.dizione import tokenize
    from third_party.dizione.engine import Phonemizer

    reader = Phonemizer(MODEL.parent / "phonemizer")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1          # quick enough, and leaves the other cores to the camera
    model = onnxruntime.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    settings = {"voice": np.array([VOICE_NUMBER - 1], np.int64), "speed": np.ones(1, np.float32),
                "pitch_shift": np.zeros(1, np.float32), "pitch_range": np.ones(1, np.float32)}

    def sounds(text):
        for sentence in _sentences(text, reader.normalizer.rewrite):
            read = tokenize(reader.pieces(sentence))
            audio = model.run(None, {"tokens": np.array([read.ids], np.int64),
                                     "stress": np.array([read.stress], np.int64), **settings})[0][0]
            audio *= .9 / np.abs(audio).max()
            start = np.argmax(np.abs(audio) > .02)       # the model begins with 0.2 s of quiet
            yield audio[max(0, start - RATE // 100):]
    return sounds


class VoiceAlertSystem:
    """Speak in a worker thread and keep the latest instruction ahead of stale cues."""

    def __init__(self, enabled: bool = True, system_voice: str | None = None):
        self.enabled = enabled
        self.system_voice = system_voice
        self._pending = deque(maxlen=10)
        self._saying: str | None = None       # The cue being spoken. None stops it.
        self._condition = threading.Condition()
        self._closed = False
        self.history: list[str] = []
        self.spoken = 0  # Count of submitted cues, including when playback is disabled.
        self._thread = None
        self.switch(enabled)

    def switch(self, enabled: bool):
        """Turn playback on or off, also during a run. Cues are kept in the history either way."""
        with self._condition:
            self.enabled = enabled
            if not enabled:
                self._silence()
            elif not self._closed and not self.playing:
                self._thread = threading.Thread(target=self._speaker_loop, daemon=True)
                self._thread.start()

    @property
    def playing(self) -> bool:
        """False too when this machine has nothing to speak with."""
        return self.enabled and self._thread is not None and self._thread.is_alive()

    def _bundled(self):
        try:
            import sounddevice
            sounds = _load_bundled()
        except Exception as exc:              # e.g. a model that Git LFS did not download, or Linux without PortAudio
            logger.warning("The bundled voice cannot be used: %s", exc)
        else:
            yield "the bundled voice", lambda text: self._speak_bundled(sounddevice, sounds(text))

    def _backends(self):
        bundled = self._bundled()
        if not self.system_voice:
            yield from bundled

        if sys.platform == "darwin":
            native = shutil.which("say")
        else:
            native = shutil.which("espeak-ng") or shutil.which("espeak")
        if native:
            rate = "-r" if sys.platform == "darwin" else "-s"
            options = ["-v", self.system_voice] if self.system_voice else []
            yield Path(native).name, lambda text: self._speak_native(text, [native, rate, "165", *options])
            if options:
                yield f"{Path(native).name} default", lambda text: self._speak_native(text, [native, rate, "165"])

        # Some speech drivers need initialization and playback on the same thread.
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            if self.system_voice:
                requested = self.system_voice.casefold()
                voice = next((v for v in engine.getProperty("voices")
                              if requested in (v.id.casefold(), v.name.casefold())), None)
                if voice is None:
                    logger.warning("System voice %s was not found. Using the default.", self.system_voice)
                else:
                    engine.setProperty("voice", voice.id)
        except Exception as exc:
            logger.debug("Could not initialize pyttsx3: %s", exc)
        else:
            def speak(text):                  # ponytail: an alarm waits for the end of the cue here, the driver cannot be cut from this side
                engine.say(text)
                engine.runAndWait()
            yield "pyttsx3", speak

        yield from bundled                    # nothing more when it was the first choice

    def _speak_bundled(self, sounddevice, sounds):
        if sys.platform == "darwin":          # PortAudio looks for the output once. Follow a headset plugged in since.
            sounddevice._terminate()
            sounddevice._initialize()
        for audio in sounds:
            if self._saying is None:
                return
            sounddevice.play(audio, RATE)
            if not self._until_over(lambda: sounddevice.get_stream().active, sounddevice.stop, len(audio) / RATE + 2):
                return

    def _speak_native(self, text, command):
        with subprocess.Popen([*command, "--", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
            if self._until_over(lambda: process.poll() is None, process.terminate, 15 + len(text) / 5) and process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command[0])

    def _until_over(self, active, stop, limit) -> bool:
        """Wait for the end of a sound, `limit` seconds at most. False when the cue was cut."""
        late = time.monotonic() + limit
        try:
            while active():
                if self._saying is None:
                    return False
                if time.monotonic() > late:
                    raise TimeoutError("the sound did not come to an end")
                time.sleep(.01)
            return True
        finally:
            stop()

    def speak(self, text: str, priority: bool = False):
        """Record a cue and queue it for playback. A priority cue replaces what is waiting and what is being said."""
        with self._condition:
            if self._closed:
                return
            self.history.append(text)
            del self.history[:-100]
            self.spoken += 1
            if self.enabled and text != self._saying:            # a reminder does not start again what is being said
                if priority:
                    self._silence()
                self._pending.append(text)
                self._condition.notify()
        logger.info("Voice cue: %s", text)

    def _silence(self):
        """Forget the cues that wait and stop the one being said. The caller holds the lock."""
        self._pending.clear()
        self._saying = None

    def _speaker_loop(self):
        backends = self._backends()
        backend = next(backends, None)
        while backend is not None:
            name, play = backend
            logger.info("Voice playback ready via %s", name)
            while True:
                with self._condition:
                    self._saying = None
                    self._condition.wait_for(lambda: self._closed or self._pending)
                    if not self._pending:
                        return
                    text = self._saying = self._pending.popleft()
                try:
                    play(text)
                except Exception as exc:
                    logger.warning("Voice playback via %s failed: %s", name, exc)
                    with self._condition:
                        if self._saying is not None:          # not cut meanwhile, so the next voice says it
                            self._pending.appendleft(text)
                    break
            backend = next(backends, None)
        logger.error("Offline speech is unavailable. Guidance is still recorded in the log.")

    def discard_pending(self):
        """Drop the cues of the preceding run when a trial resets."""
        with self._condition:
            self._silence()

    def close(self, timeout: float = 15):
        with self._condition:
            self._closed = True
            self._condition.notify()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                logger.warning("Voice playback was still active at shutdown")

    @staticmethod
    def _cue(step: dict) -> str:
        return step.get("voice_cue") or f"Step {step.get('number', step['id'])}. {step['name']}."

    def alert_experiment_start(self, first_step: Optional[dict] = None, project_name: str | None = None):
        message = f"Starting {project_name}." if project_name else "Experiment started."
        if first_step:
            message += f" {self._cue(first_step)}"
        self.speak(message, priority=True)

    def alert_repeat(self, step: dict):
        self.speak(self._cue(step), priority=True)

    def alert_step_complete(self, step_id: int, next_step: Optional[dict] = None):
        message = f"Step {step_id} confirmed."
        if next_step:
            message += f" Next, {self._cue(next_step)}"
        self.speak(message, priority=True)

    def alert_skip(self, expected_id: int, expected_step: Optional[dict] = None):
        instruction = self._cue(expected_step) if expected_step else f"Return to step {expected_id}."
        self.speak(f"Pause. Step {expected_id} has not been confirmed. {instruction}", priority=True)

    def alert_out_of_sequence(self, expected_id: int, expected_step: Optional[dict] = None):
        instruction = self._cue(expected_step) if expected_step else f"Return to step {expected_id}."
        self.speak(f"Pause. Action out of sequence. {instruction}", priority=True)

    def alert_step_recovered(self, step_id: int, next_step: Optional[dict]):
        instruction = f"Next, {self._cue(next_step)}" if next_step else "The experiment is complete."
        self.speak(f"Step {step_id} is now correct. {instruction}", priority=True)

    def alert_uncertain(self, step_id: int, expected_step: Optional[dict] = None):
        instruction = self._cue(expected_step) if expected_step else f"Check step {step_id}."
        self.speak(f"I could not confirm the action. {instruction}")

    def alert_unchecked(self):
        self.speak("Attention. Steps are not being checked. Too few pictures arrive.", priority=True)

    def alert_camera_lost(self):
        self.speak("Attention. The camera has stopped. Steps are no longer checked.", priority=True)

    def alert_checked_again(self, step: dict):
        self.speak(f"Steps are being checked again. {self._cue(step)}", priority=True)

    def alert_experiment_complete(self):
        self.speak("Experiment complete. All steps confirmed.", priority=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="Voice guidance is ready. Step 1. Approach the main box.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    voice = VoiceAlertSystem()
    voice.speak(args.text)
    voice.close()
