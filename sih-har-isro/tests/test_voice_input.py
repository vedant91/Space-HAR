"""The microphone and the speech recogniser in their own process. A stand-in sound card plays scenes to it, one for each
time the microphone is opened, and a stand-in recogniser knows the sentences by their loudness. No microphone is used."""
import json
import os
import queue
import subprocess
import sys
import time
import wave

import numpy as np
import pytest

from pipeline import voice_alert, voice_input, voice_questions
from pipeline.voice_input import Listener

SOUND_CARD = '''
import atexit, json, os, threading, time
import numpy as np

class PortAudioError(Exception): pass

def _terminate(): pass
def _initialize(): pass

def next_scene():
    """The scenes go on where the last process stopped."""
    at = int(open("scene").read()) if os.path.exists("scene") else 0
    scenes = json.loads(os.environ["SCENES"])
    open("scene", "w").write(str(at + 1))
    return scenes[min(at, len(scenes) - 1)]

def query_devices(kind):
    global scene
    scene = next_scene()
    if scene == "none":
        raise PortAudioError("Error querying device -1")
    return {"name": "Headset", "default_samplerate": 48000.0}

def hang(*_): time.sleep(60)                                # as a real one may that was unplugged
atexit.register(hang)

class InputStream:
    def __init__(self, samplerate, channels, dtype, blocksize, callback):
        assert (samplerate, channels, dtype) == (48000, 1, "float32")
        self.callback = callback

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    __enter__, __exit__, stop, close = start, hang, hang, hang

    def run(self):
        while True:
            for sound, blocks in (part for part in scene if part != "again"):
                for _ in range(blocks):
                    self.play(sound)
                    if os.path.exists("echo"):              # "Monitor, help." once
                        os.remove("echo")
                        for _ in range(3): self.play(2)
            if "again" not in scene:
                return

    def play(self, sound):
        self.callback(np.full((480, 1), sound / 100 if sound else 0, np.float32), 480, None, None)
        time.sleep(.01)
'''
RECOGNISER = '''
import json, os, time
from types import SimpleNamespace

class LineStarted:
    line = None
class LineCompleted:
    def __init__(self, text): self.line = SimpleNamespace(text=text)

class Transcriber:
    def __init__(self, path, arch, update_interval, options):
        print("a library talks", flush=True)               # must not reach the parent
        if os.path.exists("broken"): raise RuntimeError("wrong macOS")
        if os.path.exists("large"): time.sleep(2)
    def create_stream(self): return Stream()

class Stream:
    said = rest = None
    def add_listener(self, listener): self.tell = listener
    def start(self): self.running = True
    def close(self): self.running = False
    def stop(self):
        self.rest = self.said                               # as the real one: a rest of a half sentence is heard after start()
        self.finish()
        self.running = False
    def finish(self):
        if self.said:
            self.said, said = None, self.said
            if said == "CRASH": os._exit(11)
            self.tell(LineCompleted(said))
    def add_audio(self, audio, rate):
        assert self.running and rate == 48000 and type(audio) is list
        if self.rest:
            self.rest = self.tell(LineCompleted("you"))
        loud = round(100 * audio[0])
        if loud > 1:
            if not self.said: self.tell(LineStarted())
            self.said = json.loads(os.environ["SAID"])[loud - 2]
            if self.said == "STUCK": time.sleep(60)
        else: self.finish()
'''
HELP, NEXT = 2, 3                                           # how loud they are
SAID = ["Monitor, help.", "Monitor, what is next?", "CRASH", "STUCK"]
QUIET, NOTHING = 1, 0


@pytest.fixture
def listen(tmp_path, monkeypatch):
    """Turns a listener on whose sound card plays these scenes."""
    (tmp_path / "moonshine_voice").mkdir()
    for name, text in {"sounddevice.py": SOUND_CARD, "moonshine_voice/__init__.py": "", "moonshine_voice/transcriber.py": RECOGNISER,
                       "moonshine_voice/moonshine_api.py": "class ModelArch: TINY_STREAMING, SMALL_STREAMING = 2, 4"}.items():
        (tmp_path / name).write_text(text)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), str(voice_input.ROOT)]))
    monkeypatch.setenv("SAID", json.dumps(SAID))
    monkeypatch.setattr(voice_input, "ROOT", tmp_path)       # where the process runs
    monkeypatch.setattr(voice_input, "RETRY_S", .1)
    monkeypatch.setattr(voice_input, "COMMAND", [sys.executable, "-c", "from pipeline import voice_input as v; "
                                                 "v.RETRY_S, v.SILENT_S, v.GONE_S, v.ECHO_S, v.LATE_S = .1, .3, 1.5, 1, 5; v.main()"])
    monkeypatch.setattr(voice_input, "missing", lambda: None)
    made = []

    def listen(*scenes, hear=None):
        monkeypatch.setenv("SCENES", json.dumps(scenes))
        heard, states = queue.Queue(), []
        ears = Listener(hear or heard.put, lambda: states.append(ears.state))
        ears.heard, ears.states = heard, states
        made.append(ears)
        ears.switch(True)
        return ears
    yield listen
    for ears in made:
        ears.close()


def until(condition, seconds=15):
    late = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < late, "waited in vain"
        time.sleep(.01)


def test_what_is_said_arrives_as_sentences(listen):
    ears = listen([(QUIET, 5), (HELP, 20), (QUIET, 5), (NEXT, 20), (QUIET, 1000)])
    assert ears.state == {"on": True, "device": None, "problem": None, "speaking": False}
    assert [ears.heard.get(timeout=15), ears.heard.get(timeout=5)] == ["Monitor, help.", "Monitor, what is next?"]
    assert ears.state == {"on": True, "device": "Headset", "problem": None, "speaking": False}
    assert [s["speaking"] for s in ears.states if s["device"]] == [False, True, False, True, False]
    process = ears._process
    ears.switch(False)
    assert process.poll() is not None and ears.state == {"on": False, "device": None, "problem": None, "speaking": False}
    ears.switch(False)


def test_it_does_not_hear_the_program_itself(listen):
    ears = listen([(QUIET, 2), (HELP, 100), (QUIET, 5), "again"])
    until(lambda: ears.state["speaking"])
    ears.deaf(True)                                         # the sentence that has begun is lost
    until(lambda: not ears.state["speaking"])
    time.sleep(1.5)
    assert ears.heard.empty() and not ears.state["speaking"]
    ears.deaf(False)
    assert ears.heard.get(timeout=5) == "Monitor, help."


def test_the_echo_of_the_last_word_is_not_heard(listen, tmp_path):
    ears, echo = listen([(QUIET, 5), "again"]), tmp_path / "echo"
    until(lambda: ears.state["device"])
    ears.deaf(True)
    ears.deaf(False)
    echo.touch()
    time.sleep(1.5)
    assert not echo.exists() and ears.heard.empty()
    echo.touch()                                            # now it is the crew
    assert ears.heard.get(timeout=5) == "Monitor, help."


def test_a_listener_that_starts_while_the_program_speaks_is_deaf_too(listen):
    ears = listen([(QUIET, 2), (HELP, 4), (QUIET, 2), "again"])
    ears.heard.get(timeout=15)
    ears.switch(False)
    ears.deaf(True)
    while not ears.heard.empty():
        ears.heard.get()
    ears.switch(True)
    until(lambda: ears.state["on"])
    time.sleep(2)
    assert ears.heard.empty()
    ears.deaf(False)
    assert ears.heard.get(timeout=15) == "Monitor, help."


def test_every_fault_of_the_microphone_is_told_and_ends(listen):
    """None is there; it gives no sound, as macOS does without permission; it is unplugged; the recogniser dies."""
    ears = listen("none", [(NOTHING, 200)], [(QUIET, 5), (HELP, 5)], [(QUIET, 5), (4, 5), (QUIET, 9)], [(QUIET, 5), (NEXT, 5), (QUIET, 500)])
    assert ears.heard.get(timeout=30) == "Monitor, what is next?"
    told = [s["problem"] for s in ears.states]
    told = [now.split(".")[0] for before, now in zip([None, *told], told) if now and now != before]
    assert told == ["No microphone is connected", "No sound comes from the microphone", "The microphone does not answer", "The speech recognition has stopped"]
    assert ears.state == {"on": True, "device": "Headset", "problem": None, "speaking": False}
    assert not any(s["speaking"] or s["device"] for s in ears.states if s["problem"])


def test_a_recogniser_that_cannot_start_is_told_and_tried_again(listen, tmp_path):
    (tmp_path / "broken").touch()
    ears = listen([(QUIET, 500)])
    until(lambda: ears.state["problem"])
    assert ears.state["problem"] == "Speech recognition cannot run: wrong macOS" and ears.state["device"] is None
    (tmp_path / "broken").unlink()                          # somebody has put it right
    until(lambda: ears.state["device"])
    assert ears.state["problem"] is None


def test_a_recogniser_that_is_too_slow_or_hangs_is_told_and_starts_again(listen):
    """Else every answer would come later than the one before, or never."""
    ears = listen([(QUIET, 5), (5, 200)], [(QUIET, 5), (HELP, 5), (QUIET, 500)])
    assert ears.heard.get(timeout=30) == "Monitor, help."
    assert "This machine is too slow for speech recognition." in [s["problem"] for s in ears.states]


def test_a_model_that_loads_slowly_is_waited_for(listen, tmp_path):
    """Else it would be started again and again, and never be ready."""
    (tmp_path / "large").touch()
    ears = listen([(QUIET, 100), "again"])
    until(lambda: ears.state["device"])
    time.sleep(.5)
    assert not [s["problem"] for s in ears.states if s["problem"]]


def test_a_process_that_cannot_be_started_is_told_and_tried_again(listen, monkeypatch):
    """As when a machine runs too many already."""
    ears, works = listen([(QUIET, 5), "again"]), voice_input.COMMAND
    until(lambda: ears.state["device"])
    monkeypatch.setattr(voice_input, "COMMAND", ["/no/such/program"])
    ears._process.kill()
    until(lambda: ears.state["problem"])
    time.sleep(.5)
    monkeypatch.setattr(voice_input, "COMMAND", works)
    until(lambda: ears.state["device"])
    ears.switch(False)
    monkeypatch.setattr(voice_input, "COMMAND", ["/no/such/program"])
    with pytest.raises(ValueError, match="Speech recognition cannot run"):
        ears.switch(True)
    assert not ears.state["on"]


def test_a_failing_answer_does_not_end_the_listening(listen, caplog):
    calls = []

    def hear(sentence):
        calls.append(sentence)
        raise RuntimeError("the answer failed")
    listen([(QUIET, 2), (HELP, 4), (QUIET, 2), "again"], hear=hear)
    until(lambda: len(calls) > 2)
    assert "the answer failed" in caplog.text


def test_the_microphone_closes_when_the_program_dies(listen):
    ears = listen([(QUIET, 5), "again"])
    until(lambda: ears.state["device"])
    process, ears._process = ears._process, None            # nobody ends it any more
    process.stdin.close()                                   # which is what the system does for a killed program
    assert process.wait(timeout=5) == 0


def test_what_has_to_be_installed_is_said_and_nothing_is_started(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_input, "MODEL", tmp_path / "small-streaming-en")
    ears = Listener(print)
    for there, wanted in ((None, "pip install moonshine-voice"), (True, "python tools/fetch_speech_model.py")):
        monkeypatch.setattr(voice_input, "find_spec", lambda name: there)
        with pytest.raises(ValueError, match=wanted):
            ears.switch(True)
        assert ears.state["on"] is False


@pytest.mark.skipif(voice_input.missing() is not None, reason=f"{voice_input.missing()}")
def test_the_real_recogniser_understands_the_voice_of_the_program():
    """The bundled voice goes straight into the real recogniser: no microphone is opened and nothing is heard."""
    told, voice = [], voice_alert._load_bundled()
    sentences = voice_input._sentences(lambda **news: told.append(news))

    def say(text, blocks=None):
        sound = np.concatenate([np.zeros(12000), *map(np.ravel, voice(text)), np.zeros(36000)]).astype(np.float32)
        for at in range(0, len(sound), 2400)[:blocks]:
            sentences(sound[at:at + 2400], voice_alert.RATE)
    say("Monitor, what is wrong?", blocks=14)
    sentences(None, voice_alert.RATE)                       # the program speaks, so the half sentence is forgotten
    say("Monitor, what is next?")
    assert [voice_questions.Questions().addressed(news["said"]) for news in told if "said" in news] == ["what is next?"]
    assert {"speaking": True} in told and told[-1]["speaking"] is False
