"""Offline spoken guidance for the BAS procedure."""

import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.experiment_config import VOICE_NUMBER
from pipeline.voice_input import OFF

logger = logging.getLogger(__name__)
MODEL = Path(__file__).resolve().parents[1] / "models" / "voice" / "model.onnx"
RATE = 24000                                  # samples per second of the bundled voice
LET_FINISH_S = 5                              # that long a message waits for somebody who is speaking
SENTENCE_END = re.compile(r"(?<=\w{4}[.!?])\s+(?![a-z\d])")               # not after "No." or "Dr."


def _readable(sentence, rewrite):
    """What the bundled voice says for a sentence. None when there is nothing to pronounce, as in "-".
    `rewrite` is the step of its reader that turns figures and units into words."""
    words = rewrite(sentence)
    if any(c.isalpha() and not c.isascii() for c in words):
        # The reader leaves such letters out in silence, and so does an English system voice.
        logger.warning("The bundled voice cannot read %r. Set voice_cue or voice.system_voice.", sentence)
        return "Please read the screen."
    return sentence if re.search("[a-zA-Z0-9]", words) else None


def _load_bundled():
    """The voice in models/voice: a function from a sentence to its sound."""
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

    def sound(sentence):
        sentence = _readable(sentence, reader.normalizer.rewrite)
        if sentence is None:
            return None
        read = tokenize(reader.pieces(sentence))
        audio = model.run(None, {"tokens": np.array([read.ids], np.int64),
                                 "stress": np.array([read.stress], np.int64), **settings})[0][0]
        audio *= .9 / np.abs(audio).max()
        heard = np.flatnonzero(np.abs(audio) > .02)      # the model adds 0.2 s of quiet before and 0.3 s after it
        return audio[max(0, heard[0] - RATE // 100):heard[-1] + RATE // 10]
    return sound


class VoiceAlertSystem:
    """Speak in a worker thread: finish the sentence being said, then say the newest cue."""

    def __init__(self, enabled: bool = True, system_voice: str | None = None):
        self.enabled = enabled
        self.system_voice = system_voice
        self.listener = None                  # The microphone (voice_input.Listener), deaf while the voice speaks.
        self._next: str | None = None         # The cue that waits.
        self._urgent = False                  # Whether that is an alarm.
        self._after: str | None = None        # The answer that waits for all else to be said.
        self.saying: str | None = None       # The cue being spoken. None stops it.
        self._over = math.inf                 # When the sentence being spoken ends, as far as that is known.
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
            sound = _load_bundled()
        except Exception as exc:              # e.g. a model that Git LFS did not download, or Linux without PortAudio
            logger.warning("The bundled voice cannot be used: %s", exc)
        else:
            yield "the bundled voice", lambda sentence: self._speak_bundled(sounddevice, sound(sentence))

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
            def speak(text):                  # ponytail: an alarm waits for the end of the sentence here, the driver cannot be cut from this side
                engine.say(text)
                engine.runAndWait()
            yield "pyttsx3", speak

        yield from bundled                    # nothing more when it was the first choice

    def _speak_bundled(self, sounddevice, audio):
        if audio is None or self.saying is None:                    # nothing to pronounce, or stopped meanwhile
            return
        if sys.platform == "darwin":          # PortAudio looks for the output once. Follow a headset plugged in since.
            sounddevice._terminate()
            sounddevice._initialize()

        def stop():
            for _ in range(6 * sounddevice.get_stream().active):     # fade out, a sound that breaks off clicks
                audio[:] *= .5
                time.sleep(.01)
            sounddevice.stop()

        length = len(audio) / RATE
        self._over = time.monotonic() + length
        sounddevice.play(audio, RATE)
        self._until_over(lambda: sounddevice.get_stream().active, stop, length + 2)

    def _speak_native(self, text, command):
        with subprocess.Popen([*command, "--", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
            if self._until_over(lambda: process.poll() is None, process.terminate, 15 + len(text) / 5) and process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command[0])

    def _until_over(self, active, stop, limit) -> bool:
        """Wait for the end of a sound, `limit` seconds at most. False when the cue was cut."""
        late = time.monotonic() + limit
        try:
            while active():
                if self.saying is None:
                    return False
                if time.monotonic() > late:
                    raise TimeoutError("the sound did not come to an end")
                time.sleep(.01)
            return True
        finally:
            stop()

    def speak(self, text: str, priority: bool = False, after: bool = False):
        """Record a cue and say it when the sentence being said is over, in place of a cue that still waits and of the
        rest of the one before. A priority cue stops a sentence that takes longer than another second. An answer, which
        is no news about the run, comes `after` all that, unless there is a newer cue by then."""
        with self._condition:
            if self._closed:
                return
            self.history.append(text)
            del self.history[:-100]
            self.spoken += 1
            if after and self.enabled:
                self._after = text
            elif text == self.saying:                           # a reminder does not start again what is being said
                self._next = self._after = None
            elif self.enabled:
                if priority and self._over - time.monotonic() > 1:
                    self.saying = None
                self._next, self._urgent, self._after = text, priority, None
            self._condition.notify()
        logger.info("Voice cue: %s", text)

    def _silence(self):
        """Stop the cue being said and forget those that wait. The caller holds the lock."""
        self.saying = self._next = self._after = None

    @property
    def ears(self) -> dict:
        """The state of the microphone."""
        return OFF if self.listener is None else self.listener.state

    def _deafen(self, on: bool):
        if self.listener is not None:
            self.listener.deaf(on)

    def _let_crew_finish(self):
        """A message waits while somebody speaks, an alarm does not. The caller holds the lock."""
        late = time.monotonic() + LET_FINISH_S
        while self.ears["speaking"] and self._next and not self._urgent and not self._closed and time.monotonic() < late:
            self._condition.wait(.05)

    def _speaker_loop(self):
        sentences = []                        # what is left to say of the cue
        for name, play in self._backends():   # the next one goes on where one failed
            logger.info("Voice playback ready via %s", name)
            try:
                while True:
                    with self._condition:
                        if self._next or self.saying is None or not sentences:
                            self.saying = None
                            while True:
                                if not self._next:
                                    self._next, self._urgent, self._after = self._after, False, None
                                self._let_crew_finish()             # and the message may be withdrawn meanwhile
                                if self._next:
                                    break
                                self._deafen(False)
                                self._condition.wait_for(lambda: self._closed or self._next or self._after)
                                if self._closed and not self._next:
                                    return
                            self._deafen(True)
                            self.saying, self._next = self._next, None
                            sentences = SENTENCE_END.split(self.saying.strip())
                        self._over = math.inf
                    play(sentences[0])
                    del sentences[0]
            except Exception as exc:
                logger.warning("Voice playback via %s failed: %s", name, exc)
        self.saying = None
        self._deafen(False)
        logger.error("Offline speech is unavailable. Guidance is still recorded in the log.")

    def discard_pending(self):
        """Be silent at once when a trial resets."""
        with self._condition:
            self._silence()

    def close(self, timeout: float = 15):
        """Finish the sentence being said and say the cue that waits. `timeout`: seconds to wait for the latter."""
        with self._condition:
            self._closed, self._after = True, None              # nobody waits for an answer now
            self._condition.notify()
        if self._thread is not None:
            self._thread.join(timeout + len(self.saying or "") / 10)         # no voice reads as slowly as that
            if self._thread.is_alive():
                logger.warning("Voice playback was still active at shutdown")
                self._thread = None                         # it hangs: whoever closes again need not wait again

    # A message about a step names one number and ends with what to do now.

    @staticmethod
    def _cue(step: dict) -> str:
        """The instruction, without a leading "Step 3:"."""
        return re.sub(r"(?i)^step \d+[:.]\s*", "", step.get("voice_cue") or "") or f"{step['name']}."

    def _task(self, step: dict, again=False) -> str:
        """The instruction, and to a crew that somebody listens to, the words that confirm it. Not `again` in every
        reminder: the crew is not heard while the program speaks."""
        cue, ears = self._cue(step), self.ears
        if step.get("manual") and ears["on"] and not ears["problem"]:                # also while it starts
            cue = cue.replace("Confirm manually when done.", "" if again else f"When it is done, say: Monitor, step {self._number(step)} is done.")
        return cue.strip()

    @staticmethod
    def _number(step: dict) -> int:
        return step.get("number", step["id"])

    def alert_experiment_start(self, first_step: dict, project_name: str | None = None):
        begin = f"Starting {project_name}" if project_name else "Experiment started"
        self.speak(f"{begin}. {self._task(first_step)}")

    def alert_repeat(self, step: dict):
        self.speak(f"Step {self._number(step)}: {self._task(step)}")

    def alert_step_complete(self, step: dict, next_step: dict):
        self.speak(f"Step {self._number(step)} confirmed. {self._task(next_step)}")

    def alert_skip(self, missing: dict):
        self.speak(f"Stop. Step {self._number(missing)} is not confirmed. {self._task(missing)}", priority=True)

    def alert_too_early(self, seen: dict, missing: dict):
        self.speak(f"Step {self._number(seen)} is too early. {self._task(missing)}")

    def alert_out_of_sequence(self, seen: dict, expected: dict):
        self.speak(f"Step {self._number(seen)} is already confirmed. {self._task(expected)}")

    def alert_waiting(self, step: dict):
        self.speak(f"Step {self._number(step)} is still not confirmed. {self._task(step, again=True)}")

    def alert_unchecked(self):
        self.speak("Attention. Steps are not being checked. Too few pictures arrive.")

    def alert_camera_lost(self):
        self.speak("Attention. The camera has stopped. Steps are no longer checked.")

    def alert_stopped(self, started: bool):
        self.speak("Attention. Monitoring has stopped. Steps are no longer checked." if started else
                   "Attention. Monitoring could not start. Steps are not being checked.")

    def alert_checked_again(self, step: dict):
        self.speak(f"Steps are being checked again. {self._task(step)}")

    def alert_microphone(self, works: bool):
        self.speak("The microphone works again." if works else "The microphone does not work. Your questions are not heard.", after=True)

    def alert_experiment_complete(self):
        self.speak("Experiment complete. All steps confirmed.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="Voice guidance is ready. Approach the main box.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    voice = VoiceAlertSystem()
    voice.speak(args.text)
    voice.close()
