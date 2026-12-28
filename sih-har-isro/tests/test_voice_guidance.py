import inspect
import os
import queue
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from config.experiment_config import EXPERIMENT_STEPS, STEP_ALARM_FRAMES, VOICE_REMINDER_INTERVAL_SEC
from main import model_problem
from pipeline import voice_alert
from pipeline.har_pipeline import HARPipeline
from pipeline.voice_alert import VoiceAlertSystem


def test_procedure_is_guided_with_a_full_dashboard_queue(tiny_lstm_ckpt):
    checkpoint = tiny_lstm_ckpt("voice.pt", feature_dim=143, feature_layout="pose132+obj11",
                               sample_every=3, rack_normalized=True)
    dashboard = queue.Queue(maxsize=1)
    dashboard.put("full")
    pipeline = HARPipeline(lstm_path=str(checkpoint), headless=True, enable_voice=False,
                           enable_recording=False, use_threaded=False, gui_queue=dashboard)
    state = pipeline.state_machine
    history = pipeline.voice.history

    def observe(step, confidence=.95):
        for _ in range(STEP_ALARM_FRAMES):
            state.feed_prediction(step, confidence, entropy=.1)

    try:
        pipeline._start_guidance()
        pipeline._start_guidance()
        assert history == ["Experiment started. Approach the main box."]
        observe(1, confidence=.2)
        assert len(history) == 1

        observe(1)
        assert history[-1] == "Step 1 confirmed. Open the main box."
        observe(3)
        assert state.expected_step_id == 2
        observe(3)                                          # said once
        assert history[-2:] == ["Step 1 confirmed. Open the main box.", "Stop. Step 2 is not confirmed. Open the main box."]
        observe(4)                                          # the crew goes on without step 2
        observe(4)
        assert history[-2:] == ["Stop. Step 2 is not confirmed. Open the main box.", "Step 4 is too early. Open the main box."]
        pipeline._guide_waiting(0)
        pipeline._guide_waiting(VOICE_REMINDER_INTERVAL_SEC)
        assert history[-2:] == ["Step 4 is too early. Open the main box.", "Step 2 is still not confirmed. Open the main box."]

        observe(2)
        assert history[-2:] == ["Step 2 is still not confirmed. Open the main box.", "Step 2 confirmed. Pick up the red box."]
        observe(3)
        observe(1)
        assert history[-1] == "Step 1 is already confirmed. Examine the red box."

        for step in range(4, 9):
            observe(step)
        assert history[-1] == "Experiment complete. All steps confirmed."
        pipeline._guide_waiting(2 * VOICE_REMINDER_INTERVAL_SEC)
        assert history[-1] == "Experiment complete. All steps confirmed."

        pipeline.reset_runtime()
        observe(1)
        observe(3)                                          # the same step is left out again in the next run
        assert history[-1] == "Stop. Step 2 is not confirmed. Open the main box."

        pipeline.reset_runtime()
        pipeline._start_guidance()
        pipeline._guide_waiting(0)
        pipeline._guide_waiting(VOICE_REMINDER_INTERVAL_SEC - 1)
        assert history[-1] == "Experiment started. Approach the main box."
        pipeline._guide_waiting(VOICE_REMINDER_INTERVAL_SEC)
        assert history[-1] == "Step 1 is still not confirmed. Approach the main box."
    finally:
        pipeline.close()


@pytest.mark.parametrize("cue, said", [("Step 3: Pick up the red box.", "Pick up the red box."), ("step 12. Close the lid.", "Close the lid."),
                                       ("Stepwise, open the lid.", "Stepwise, open the lid."), ("Step 3.", "Red box."), (None, "Red box.")])
def test_an_instruction_is_said_without_the_number_that_was_just_said(cue, said):
    assert VoiceAlertSystem._cue({"id": 3, "name": "Red box", "voice_cue": cue}) == said


@pytest.mark.parametrize("meanwhile, said", [
    (lambda voice: None, ["First cue"]),
    (lambda voice: voice.switch(False), []),
    (lambda voice: voice.speak("Another cue"), ["Another cue"]),
    (lambda voice: (voice.speak("Another cue"), voice.speak("Alarm", priority=True)), ["Alarm"]),
    (lambda voice: (voice.switch(False), voice.switch(True), voice.speak("Another cue")), ["Another cue"])])
def test_the_next_voice_goes_on_where_one_failed(monkeypatch, meanwhile, said):
    entered = threading.Event()
    release = threading.Event()
    heard = []

    def broken(text):
        entered.set()
        assert release.wait(timeout=3)
        raise RuntimeError("Playback unavailable")

    def backends(self):
        yield "broken", broken
        yield "working", heard.append

    monkeypatch.setattr(VoiceAlertSystem, "_backends", backends)
    voice = VoiceAlertSystem()
    try:
        voice.speak("First cue")
        assert entered.wait(timeout=3)
        meanwhile(voice)
    finally:
        release.set()
        voice.close()
    assert heard == said


class Speaker:
    """Stands in for the `sounddevice` module, so that a test makes no sound. A sound lasts until it is stopped,
    or ends at once with `ends`."""

    def __init__(self):
        self.sounds, self.active, self.ends = queue.Queue(), False, False
        self.plugged_in = self.output = "loudspeaker"

    def play(self, sound, rate):
        assert rate == 24000
        self.active = not self.ends
        self.sounds.put(sound)

    def stop(self):
        self.active = False

    def get_stream(self):
        return self

    def _terminate(self):
        self.output = None

    def _initialize(self):                    # PortAudio looks here, and only here, where the sound goes
        self.output = self.plugged_in


@pytest.fixture
def speaker(monkeypatch, tmp_path):
    """No way to a real voice: the sound output is a stand-in and no speech program is found."""
    speaker = Speaker()
    monkeypatch.setitem(sys.modules, "sounddevice", speaker)
    monkeypatch.setitem(sys.modules, "pyttsx3", None)
    monkeypatch.setenv("PATH", str(tmp_path))
    return speaker


@pytest.fixture
def bundled(speaker):
    if problem := model_problem(voice_alert.MODEL):
        pytest.skip(f"the voice model is {problem}")
    return speaker


@pytest.fixture
def system_voice(speaker, tmp_path):
    """A speech program that has no voice "Nobody" and speaks for 30 s, or until `end`. Returns a function that waits
    for its nth cue."""
    if os.name == "nt":
        pytest.skip("the stand-in is a shell script")
    log = tmp_path / "said.txt"
    program = tmp_path / ("say" if sys.platform == "darwin" else "espeak-ng")
    program.write_text(f'''#!/bin/sh
case "$*" in *Nobody*) exit 1;; esac
for text; do :; done
echo "$$ $text" >> "{log}"
i=0
while [ ! -e "{tmp_path}/end$$" ] && [ $i -lt 600 ]; do /bin/sleep .05; i=$((i+1)); done
''')
    program.chmod(0o755)

    def said(n):
        until = time.monotonic() + 5
        while time.monotonic() < until:
            lines = log.read_text().splitlines() if log.exists() else []
            if len(lines) >= n:
                process, text = lines[n - 1].split(" ", 1)
                return int(process), text
            time.sleep(.01)
        raise AssertionError(f"cue {n} was not spoken within 5 s")

    def end(process):
        (tmp_path / f"end{process}").touch()
        assert gone(process)
        time.sleep(.2)                                      # until the worker waits for the next cue
    said.end = end
    return said


def gone(process):
    until = time.monotonic() + 5
    while time.monotonic() < until:
        try:
            os.kill(process, 0)
        except ProcessLookupError:
            return True
        time.sleep(.01)
    return False


def finish(voice):
    voice.switch(False)
    voice.close()


def test_the_bundled_voice_has_a_sound_for_every_step(bundled):
    bundled.ends = True
    voice = VoiceAlertSystem()
    for step in EXPERIMENT_STEPS:
        voice.speak(voice._cue(step))
        while voice._next or voice.saying:
            time.sleep(.01)
    voice.close(60)
    sounds = list(bundled.sounds.queue)
    assert len(sounds) == len(EXPERIMENT_STEPS) == 8        # and none is left out: each was waited for
    for sound in sounds:
        assert sound.dtype == np.float32 and 18000 < len(sound) < 4 * 24000
        assert .5 < np.abs(sound).max() <= 1
        assert np.abs(sound[-3600:]).max() > .02            # it does not end in silence, the next sentence follows at once


def test_an_alarm_does_not_wait_for_the_instruction_being_spoken(bundled):
    voice = VoiceAlertSystem()
    try:
        voice.alert_repeat(EXPERIMENT_STEPS[0])
        instruction = bundled.sounds.get(timeout=30)
        voice.alert_skip(EXPERIMENT_STEPS[1])
        alarm = bundled.sounds.get(timeout=5).copy()
    finally:
        finish(voice)
    assert len(alarm) < 1.2 * 24000 < len(instruction)      # only "Pause.", not first the sound of the whole cue
    assert np.abs(alarm[:1200]).max() > .02                 # and no quiet moment before it
    assert np.abs(instruction).max() < .02                  # faded out, a sound that breaks off clicks


def test_an_alarm_does_not_wait_for_a_sentence_that_is_still_being_made(monkeypatch, speaker):
    making, go_on = threading.Event(), threading.Event()

    def sound(sentence):
        if sentence == "Approach the main box.":
            making.set()
            assert go_on.wait(timeout=3)
        return np.full(len(sentence), .5, np.float32)

    monkeypatch.setattr(voice_alert, "_load_bundled", lambda: sound)
    speaker.ends = True
    voice = VoiceAlertSystem()
    try:
        voice.speak("Ready. Approach the main box.")
        assert making.wait(timeout=3)
        voice.speak("Stop.", priority=True)
        go_on.set()
        assert [len(speaker.sounds.get(timeout=3)) for _ in range(2)] == [len("Ready."), len("Stop.")]
    finally:
        finish(voice)


def test_an_alarm_lets_a_sentence_end_that_is_nearly_over(bundled):
    voice = VoiceAlertSystem()
    try:
        voice.speak("Ready.")
        bundled.sounds.get(timeout=30)
        voice.speak("Stop.", priority=True)
        time.sleep(.3)
        assert bundled.active and bundled.sounds.empty()
        bundled.active = False                              # it is over
        assert len(bundled.sounds.get(timeout=5))
    finally:
        finish(voice)


def test_a_sentence_is_finished_and_then_comes_the_newest_message(system_voice):
    voice = VoiceAlertSystem(system_voice="Alex")
    try:
        voice.speak("Step 1 confirmed. Open the main box.")
        process, text = system_voice(1)
        assert text == "Step 1 confirmed."
        voice.speak("Step 2 confirmed. Pick up the red box.")
        voice.speak("Step 3 confirmed. Examine the red box.")
        time.sleep(.3)
        os.kill(process, 0)                                 # still speaking
        for n, sentence in ((2, "Step 3 confirmed."), (3, "Examine the red box.")):     # nothing that is out of date
            system_voice.end(process)
            process, text = system_voice(n)
            assert text == sentence
    finally:
        finish(voice)


def test_only_the_alarm_that_opens_a_hold_may_stop_a_sentence(monkeypatch):
    voice, may = VoiceAlertSystem(enabled=False), []
    monkeypatch.setattr(voice, "speak", lambda text, priority=False, after=False: may.append(name) if priority else None)
    for name in [n for n in dir(voice) if n.startswith("alert_")]:
        alert = getattr(voice, name)
        alert(*[EXPERIMENT_STEPS[0]] * len(inspect.signature(alert).parameters))
    assert may == ["alert_skip"]


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS asks PortAudio again")
def test_the_voice_follows_a_headset_plugged_in_during_the_run(bundled):
    voice = VoiceAlertSystem()
    voice.speak("Ready.")
    bundled.sounds.get(timeout=30)
    assert bundled.output == "loudspeaker"
    bundled.plugged_in = "headset"
    bundled.active = False
    voice.speak("Pause.")
    bundled.sounds.get(timeout=30)
    assert bundled.output == "headset"
    finish(voice)


def test_an_alarm_stops_the_system_voice(system_voice):
    voice = VoiceAlertSystem(system_voice="Alex")
    try:
        voice.speak("Step 1. Approach the main box.")
        process, _ = system_voice(1)
        voice.speak("Pause.", priority=True)
        assert system_voice(2)[1] == "Pause."
        assert gone(process)
    finally:
        finish(voice)


@pytest.mark.parametrize("silence", [lambda voice: voice.switch(False), VoiceAlertSystem.discard_pending])
def test_switching_the_voice_off_or_starting_again_ends_the_cue_being_spoken(system_voice, silence):
    voice = VoiceAlertSystem(system_voice="Alex")
    try:
        voice.speak("Step 1. Approach the main box.")
        process, _ = system_voice(1)
        silence(voice)
        assert gone(process)
    finally:
        finish(voice)


def test_the_last_message_is_heard_to_its_end_also_after_a_long_sentence(monkeypatch):
    begun, heard = threading.Event(), []

    def say(sentence):                                      # without a sound, 200 characters a second
        begun.set()
        time.sleep(len(sentence) / 200)
        heard.append(sentence)
    monkeypatch.setattr(VoiceAlertSystem, "_backends", lambda self: iter([("no sound", say)]))
    instruction = "Take the pipette and put five microliters into every second well" + ", then into the next" * 12 + "."
    voice = VoiceAlertSystem()
    voice.speak(f"{instruction} This is out of date by then.")
    assert begun.wait(5)
    voice.speak("Attention. Steps are no longer checked.")
    voice.close(timeout=1)                                  # the instruction alone takes longer
    assert heard == [instruction, "Attention.", "Steps are no longer checked."]


def test_a_voice_that_hangs_is_waited_for_once(monkeypatch):
    """The web console closes a run a second time, and only then can the next one start."""
    go_on = threading.Event()
    monkeypatch.setattr(VoiceAlertSystem, "_backends", lambda self: iter([("hangs", lambda sentence: go_on.wait(30))]))
    voice = VoiceAlertSystem()
    voice.speak("Stop.")
    try:
        took = []
        for _ in range(2):
            start = time.monotonic()
            voice.close(timeout=1)
            took.append(time.monotonic() - start)
    finally:
        go_on.set()
    assert 1 <= took[0] < 10 and took[1] < 1


def test_a_reminder_of_what_is_being_said_does_not_start_it_again(system_voice):
    voice = VoiceAlertSystem(system_voice="Alex")
    try:
        for cue in ("Stop. Step 2 is not confirmed.", "Step 3 is too early.", "Stop. Step 2 is not confirmed."):
            voice.speak(cue)
            process, text = system_voice(1)
        time.sleep(.3)
        os.kill(process, 0)                                 # still speaking
        system_voice.end(process)
        process, text = system_voice(2)
        assert text == "Step 2 is not confirmed."
        system_voice.end(process)
        assert not voice.saying                            # and not said a second time, nor what came in between
    finally:
        finish(voice)


def test_the_screen_shows_what_the_voice_says_and_without_a_voice_the_newest_message(system_voice):
    voice = VoiceAlertSystem(system_voice="Alex")
    screen = SimpleNamespace(voice=voice, _voice_seen=0, _voice_line=None)

    def shown(t):
        return HARPipeline._spoken_line(screen, t)
    try:
        assert shown(0) == ""
        voice.speak("Step 1.")
        first, _ = system_voice(1)
        voice.speak("Step 2.")                              # has to wait
        assert shown(1) == shown(9) == "Step 1."
        system_voice.end(first)
        second, _ = system_voice(2)
        assert shown(10) == "Step 2."
        system_voice.end(second)
        assert shown(11) == ""
        voice.switch(False)
        assert shown(12) == ""
        voice.speak("Step 3.")
        assert shown(20) == shown(23.9) == "Step 3."
        assert shown(24) == ""
    finally:
        finish(voice)


def test_the_latest_alarm_wins_when_it_was_also_the_one_before(system_voice):
    voice = VoiceAlertSystem(system_voice="Alex")
    try:
        for cue in ("Alarm one.", "Alarm two.", "Alarm one."):
            voice.speak(cue, priority=True)
            if voice.spoken == 1:
                system_voice(1)
        assert system_voice(2)[1] == "Alarm one."
    finally:
        finish(voice)


@pytest.mark.parametrize("text, said", [
    ("Pause. Step 2 has not been confirmed. Step 2: Open the lid.", ["Pause.", "Step 2 has not been confirmed.", "Step 2: Open the lid."]),
    ("Give sample No. 5 to Dr. Rao.", ["Give sample No. 5 to Dr. Rao."]),              # "No." on its own is not "number"
    ("Take approx. 5 mL.", ["Take approx. 5 mL."]),
    ("Fill the crème brûlée tray.", ["Fill the crème brûlée tray."]),
    ("Add 5 µL at 37 °C to the 5 kΩ probe.", ["Add 5 µL at 37 °C to the 5 kΩ probe."]),
    ("-", []), ("Pause. ...", ["Pause."]), ("🚀", []),                                    # nothing to pronounce
    # The reader leaves other letters out in silence, and then the second one names another chemical.
    ("Pause. Step 3: लाल डिब्बा उठाओ.", ["Pause.", "Please read the screen."]),
    ("Pause. Add β-mercaptoethanol.", ["Pause.", "Please read the screen."]),
    ("Pause. Открой box 2.", ["Pause.", "Please read the screen."]),
    ("Pause. Add 5 ng/μL.", ["Pause.", "Please read the screen."])])
def test_the_bundled_voice_says_whole_sentences_or_points_to_the_screen(text, said):
    from third_party.dizione.normalize import Normalizer
    rewrite = Normalizer().rewrite
    assert [s for s in (voice_alert._readable(s, rewrite) for s in voice_alert.SENTENCE_END.split(text)) if s] == said


def test_the_system_voice_takes_over_when_the_sound_output_hangs(bundled, system_voice):
    voice = VoiceAlertSystem()
    try:
        voice.speak("Pause.")
        bundled.sounds.get(timeout=30)                      # it "plays", and never comes to an end
        assert system_voice(1)[1] == "Pause." and not bundled.active
    finally:
        finish(voice)


def test_a_missing_system_voice_is_replaced_by_the_default(system_voice):
    voice = VoiceAlertSystem(system_voice="Nobody")
    try:
        voice.speak("Step 1.")
        assert system_voice(1)[1] == "Step 1."
    finally:
        finish(voice)


def test_the_same_alarm_is_said_again_once_it_is_over(system_voice):
    voice = VoiceAlertSystem(system_voice="Alex")
    try:
        voice.speak("Pause.", priority=True)
        system_voice.end(system_voice(1)[0])
        voice.speak("Pause.", priority=True)
        assert system_voice(2)[1] == "Pause."
    finally:
        finish(voice)


def test_a_machine_without_the_system_voice_uses_the_bundled_one(bundled):
    voice = VoiceAlertSystem(system_voice="Samantha")
    try:
        voice.speak("Pause.")
        assert len(bundled.sounds.get(timeout=30))
    finally:
        finish(voice)


@pytest.mark.parametrize("written, read", [("Add 5 µL.", "microliters"), ("Use 10 mM salt.", "millimolar"), ("Wait 30 s.", "seconds"),
                                           ("Set 100 mA.", "milliamps"), ("Add 5 mg/mL.", "milliliter")])
def test_laboratory_units_are_read_in_full(written, read):
    """Rows added to third_party/dizione/data/units.txt. A fresh copy of the reader says "five l" and "ten millimeters"."""
    from third_party.dizione.normalize import tokens
    assert read in [token.text for token in tokens(written) if hasattr(token, "text")]


# ── together with a microphone ───────────────────────────────────────────

class Ears:
    """Stands in for pipeline/voice_input.py. `log` tells what was said and when nobody listened."""

    def __init__(self):
        self.state, self.log = {"speaking": False, "device": None}, []

    def deaf(self, on):
        if self.log[-1:] != (word := ["deaf" if on else "hears"]):
            self.log += word


@pytest.fixture
def talk(monkeypatch):
    """A voice without a sound, beside a microphone. A sentence with "wait" in it takes until `go_on`."""
    ears, go_on = Ears(), threading.Event()

    def say(sentence):
        if "fail" in sentence:
            raise RuntimeError("no loudspeaker")
        ears.log.append(sentence)
        if "wait" in sentence:
            assert go_on.wait(5)
    monkeypatch.setattr(VoiceAlertSystem, "_backends", lambda self: iter([("no sound", say)]))
    voice = VoiceAlertSystem()
    voice.listener, voice.go_on = ears, go_on
    yield voice
    go_on.set()
    finish(voice)


def logged(ears, *wanted):
    until = time.monotonic() + 5
    while ears.log[-len(wanted):] != list(wanted):
        assert time.monotonic() < until, ears.log
        time.sleep(.01)
    return True


def test_the_microphone_is_deaf_from_the_first_to_the_last_word_of_the_program(talk):
    talk.speak("Step 1 confirmed. Please wait. Open the main box.")
    assert logged(talk.listener, "deaf", "Step 1 confirmed.", "Please wait.")
    talk.speak("Step 2 confirmed.")
    talk.go_on.set()
    assert logged(talk.listener, "Please wait.", "deaf", "Step 2 confirmed.", "hears")


def test_an_answer_waits_until_all_else_is_said_and_gives_way_to_what_is_newer(talk):
    talk.listener.state = {"speaking": True, "device": "Headset"}                                    # "Monitor, what is next?"
    talk.speak("Steps are not being checked.")
    talk.speak("Now step 2.", after=True)
    talk.listener.state = {"speaking": False, "device": "Headset"}
    assert logged(talk.listener, "deaf", "Steps are not being checked.", "deaf", "Now step 2.", "hears")
    talk.speak("Stop. Please wait. Open the main box.", priority=True)
    assert logged(talk.listener, "Stop.", "Please wait.")
    talk.speak("Now step 2.", after=True)
    talk.go_on.set()
    assert logged(talk.listener, "Please wait.", "Open the main box.", "deaf", "Now step 2.", "hears")
    talk.go_on.clear()
    talk.speak("Please wait.")
    assert logged(talk.listener, "Please wait.")
    talk.speak("Now step 2.", after=True)
    talk.speak("Step 2 confirmed.")
    talk.go_on.set()
    assert logged(talk.listener, "Please wait.", "deaf", "Step 2 confirmed.", "hears")


def test_an_answer_that_waits_is_dropped_at_the_end_and_with_the_voice(talk):
    for end in VoiceAlertSystem.discard_pending, lambda voice: voice.switch(False), VoiceAlertSystem.close:
        talk.go_on.clear()
        talk.switch(True)
        talk.speak("Please wait.")
        assert logged(talk.listener, "deaf", "Please wait.")
        talk.speak("Now step 2.", after=True)
        threading.Timer(.1, talk.go_on.set).start()
        end(talk)
        assert logged(talk.listener, "Please wait.", "hears")


def test_a_message_lets_the_crew_finish_also_when_the_voice_is_not_ready_yet(monkeypatch):
    ears, ready, said = Ears(), threading.Event(), []

    def slow(self):
        ready.wait(5)
        yield "no sound", said.append
    monkeypatch.setattr(VoiceAlertSystem, "_backends", slow)
    voice = VoiceAlertSystem()
    voice.listener, ears.state = ears, {"speaking": True, "device": "Headset"}
    voice.speak("What is the name of the experiment?")
    ready.set()
    time.sleep(.3)
    assert not said and "deaf" not in ears.log
    ears.state = {"speaking": False, "device": "Headset"}
    assert logged(ears, "deaf", "hears") and said == ["What is the name of the experiment?"]
    finish(voice)


def test_a_message_lets_the_crew_finish_and_an_alarm_does_not(talk, monkeypatch):
    talk.listener.state = {"speaking": True, "device": "Headset"}
    talk.speak("Step 1 confirmed.")
    time.sleep(.3)
    assert "Step 1 confirmed." not in talk.listener.log
    talk.speak("Stop.", priority=True)
    assert logged(talk.listener, "deaf", "Stop.", "hears")      # in place of the message that waited
    talk.speak("Step 2 confirmed.")
    time.sleep(.3)
    assert talk.listener.log[-1] == "hears"
    talk.listener.state = {"speaking": False}
    assert logged(talk.listener, "deaf", "Step 2 confirmed.", "hears")
    monkeypatch.setattr(voice_alert, "LET_FINISH_S", .4)
    talk.listener.state = {"speaking": True}                    # a fan, or somebody who does not stop
    talk.speak("Step 3 confirmed.")
    assert logged(talk.listener, "deaf", "Step 3 confirmed.", "hears")
    talk.speak("Step 4 confirmed.")
    talk.discard_pending()
    time.sleep(.6)
    assert talk.listener.log[-2:] == ["Step 3 confirmed.", "hears"]


def test_the_crew_hears_how_to_confirm_a_step_by_voice_while_somebody_listens(talk):
    step = {"id": 7, "number": 2, "name": "Verify the seal", "manual": True, "voice_cue": "Step 2. Verify the seal. Confirm manually when done."}
    page, voice = [" Confirm manually when done."] * 2, [" When it is done, say: Monitor, step 2 is done.", ""]    # short, for the crew is not heard meanwhile
    for on, device, problem, (end, reminder) in ((False, None, None, page), (True, "Headset", None, voice), (True, None, "It was unplugged.", page),
                                                 (True, None, None, voice)):                      # it is starting: this may be the first message
        talk.listener.state = {"on": on, "speaking": False, "device": device, "problem": problem}
        talk.alert_repeat(step)
        assert talk.history[-1] == f"Step 2: Verify the seal.{end}"
        talk.alert_waiting(step)
        assert talk.history[-1] == f"Step 2 is still not confirmed. Verify the seal.{reminder}"


@pytest.mark.parametrize("end", [lambda voice: voice.switch(False), VoiceAlertSystem.discard_pending, lambda voice: None])
def test_the_microphone_hears_again_when_the_voice_was_stopped_or_has_failed(talk, end):
    talk.speak("Please wait. This will fail.")
    assert logged(talk.listener, "deaf", "Please wait.")
    end(talk)
    talk.go_on.set()
    assert logged(talk.listener, "Please wait.", "hears")
    assert talk.saying is None                              # or reminders would wait for its end for ever
