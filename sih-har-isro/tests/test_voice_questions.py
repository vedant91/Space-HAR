"""The crew speaks to the program: which sentences are for it, what they mean, and what it answers."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from config.experiment_config import EXPERIMENT_STEPS, STEP_ALARM_FRAMES
from config.procedure import make_procedure
from config.project import load_project
from pipeline.har_pipeline import HARPipeline
from pipeline.state_machine import ExperimentStateMachine
from pipeline.voice_alert import VoiceAlertSystem
from pipeline.voice_questions import Questions, answer


@pytest.mark.parametrize("sentence, words", [
    ("Monitor, what is next?", "what is next?"),
    ("Monitor what is next", "what is next"),
    ("Monitor: What is next?", "What is next?"),
    ("Hey Monitor, help.", "help"),
    ("Mother,, what is next?", "what is next?"),            # what the recogniser wrote for an American voice
    ("Monitors say that again", "say that again"),
    ("Hold on, I dropped it. Monitor, help!", "help"),
    ("Monitor. What did I miss? I am lost.", "What did I miss? I am lost"),                      # written down as one
    ("What is next?", None),
    ("The monitor shows step three.", None),
    ("Look at the monitor, please.", None),
    ("Did you monitor the temperature?", None),
    ("Let us monitor the pressure for a minute.", None),
    ("Monitoring has stopped.", None),
    ("Monitor, hell.", "help"),                             # misheard, and it would stand in the log
    ("", None)])
def test_only_a_sentence_that_begins_with_its_name_is_for_the_program(sentence, words):
    assert Questions().addressed(sentence) == words


def test_after_its_name_alone_the_next_sentence_is_for_the_program():
    crew = Questions()
    assert crew.addressed("Monitor. What did I miss?", now=1) and crew.addressed("Pass me the box.", now=2) is None
    assert crew.addressed("Monitor.", now=10) is None and crew.addressed("What is next?", now=13) == "What is next?"
    assert crew.addressed("What is next?", now=14) is None              # only that one
    crew.addressed("Monitor.", now=20)
    assert crew.addressed("What is next?", now=30) is None              # said to somebody else by now


def see(machine, *steps):
    for step in steps:
        for _ in range(STEP_ALARM_FRAMES):
            machine.feed_prediction(step, .95, entropy=.1)


def said(machine, words, **how):
    text, confirmed = answer(words, machine, **how)
    assert confirmed is None
    return text


@pytest.fixture
def machine():
    return ExperimentStateMachine()


@pytest.mark.parametrize("words", ["help", "Help me with this step.", "what do I do?", "What do I do now", "how do I do this", "repeat that", "say that again",
                                   "where does the red box go",
                                   "save that again", "say that", "helped me with this step."])       # how it was written down
def test_help_names_the_step_that_is_due_and_reads_its_help(machine, words):
    see(machine, 1, 2)
    assert said(machine, words) == f"Step 3 of 8. Pick up the red box. {EXPERIMENT_STEPS[2]['help']}"


@pytest.mark.parametrize("words", ["what is next?", "What's next", "what comes after this", "what is the next step?", "next"])
def test_next_names_the_step_that_is_due_and_the_one_after_it(machine, words):
    assert said(machine, words) == "Now step 1. Approach the main box. Then step 2. Open the main box."
    see(machine, 1, 2, 3, 4, 5, 6, 7)
    assert said(machine, words) == "Now step 8. Place the yellow box in the designated zone. That is the last step."


@pytest.mark.parametrize("words", ["what is wrong", "What's wrong?", "why the hole?", "what did I miss", "did I miss a step", "what is the problem", "which step was left out",
                                   "did I skip a step?", "which step did we skip", "have I skipped one", "we have a problem", "I made a mistake",
                                   "is everything all right?", "did i misunderstand"])                # "did I miss a step", as it was written down
def test_wrong_names_the_step_that_was_left_out(machine, words):
    see(machine, 1)
    assert said(machine, words) == "No step was left out. Step 2 is due. Open the main box."       # more it cannot know
    see(machine, 3)
    assert said(machine, words) == "Step 2 was left out. Open the main box."
    assert said(machine, words, checking=False) == "Steps are not being checked. Too few pictures arrive."
    see(machine, 2)
    assert said(machine, words) == "No step was left out. Step 3 is due. Pick up the red box."


@pytest.mark.parametrize("words", ["how far are we?", "which step are we on", "which step are we all", "how many steps are left", "how much time has passed", "status"])
def test_progress_counts_the_steps_and_tells_the_time(machine, words):
    assert said(machine, words, seconds=12.7) == "0 of 8 steps are confirmed after 12 seconds. Step 1 is due. Approach the main box."
    see(machine, 1, 2)
    assert said(machine, words, seconds=61) == "2 of 8 steps are confirmed after 1 minute and 1 second. Step 3 is due. Pick up the red box."
    assert said(machine, words, seconds=300) == "2 of 8 steps are confirmed after 5 minutes. Step 3 is due. Pick up the red box."


def test_what_it_cannot_do_and_what_it_did_not_understand(machine):
    for words in ("stop", "Stop the experiment.", "skip this step", "can I skip step 3?", "let us skip that", "restart"):
        assert said(machine, words) == "That is not possible by voice. Step 1 is due. Approach the main box."
    hint = "You can ask: help, what is next, what is wrong, or how far are we."
    assert said(machine, "can you hear me?") == f"I can hear you. {hint}"
    assert said(machine, "the temperature please") == f"I did not understand. {hint}"


def test_when_all_steps_are_confirmed_that_is_the_answer(machine):
    see(machine, *range(1, 9))
    for words in ("help", "what is next", "what is wrong", "how far are we", "step 8 is done", "blue"):
        assert said(machine, words) == "All steps are confirmed. The experiment is complete."


# ── "step 5 is done" ─────────────────────────────────────────────────────

@pytest.fixture
def mixed():
    """Two steps for the camera with two for the crew between them. The labels are not the numbers."""
    steps = make_procedure("Seal check", "Pick up the red box\nVerify the seal\nWrite down the temperature.\nPlace the red box")["steps"]
    return ExperimentStateMachine([{**s, "id": 10 * s["id"], "number": s["id"], "manual": s["action"] == "manual"} for s in steps])


@pytest.mark.parametrize("words", ["step two is done", "Step 2 is done.", "step 2 sees done", "Step two was done.", "step to is done", "step 2 done", "confirm step two", "confirms step 2", "I have finished step 2", "I finish step 2.", "iFinished step two",
                                   "I've completed step two", "we are done with step 2", "step two is finished", "step number 2 is complete now"])
def test_the_crew_confirms_the_step_that_is_due(mixed, words):
    see(mixed, 10)
    assert answer(words, mixed) == ("", 20)


@pytest.mark.parametrize("words", ["is step two done?", "step two is done?", "step 2 is not done", "I'll finish step two", "finish step two", "I don't finish step two", "step two is nearly done", "when step 2 is done, tell me", "has step 2 been confirmed"])
def test_nothing_but_a_plain_statement_confirms_a_step(mixed, words):
    see(mixed, 10)
    assert said(mixed, words) == "Step 2 is not confirmed. When it is done, say: Monitor, step 2 is done."


def test_no_other_step_can_be_confirmed_by_voice(mixed):
    assert said(mixed, "step 1 is done") == "Step 1 is not confirmed. The camera has to see it. Pick up the red box."
    assert said(mixed, "step 3 is done") == "Step 3 is not confirmed. Step 1 comes first. Pick up the red box."
    assert said(mixed, "step 12 is done") == "There is no step 12. Step 1 is due. Pick up the red box."
    see(mixed, 10)
    assert said(mixed, "step 1 is done") == "Step 1 is confirmed. Step 2 is due. Verify the seal."
    assert said(mixed, "this step is done") == "Step 2 is not confirmed. When it is done, say: Monitor, step 2 is done."


def test_a_step_before_the_part_that_is_watched_was_not_checked():
    machine = ExperimentStateMachine(start_step=4)
    assert said(machine, "is step 2 confirmed?") == f"Step 2 was not checked. Step 4 is due. {EXPERIMENT_STEPS[3]['voice_cue'].split(': ', 1)[1]}"
    see(machine, 4)
    assert said(machine, "is step 4 confirmed?").startswith("Step 4 is confirmed. Step 5 is due.")


def test_help_for_a_step_of_the_crew_says_how_to_confirm_it(mixed):
    assert said(mixed, "help") == f"Step 1 of 4. Pick up the red box. {EXPERIMENT_STEPS[2]['help']}"       # the built-in step's own
    see(mixed, 10)
    assert said(mixed, "help") == "Step 2 of 4. Verify the seal. When it is done, say: Monitor, step 2 is done."
    mixed.confirm_manual(20)
    mixed.current_step["help"] = "It is on the left display."
    assert said(mixed, "help") == ("Step 3 of 4. Write down the temperature. It is on the left display. "
                                   "When it is done, say: Monitor, step 3 is done.")


def test_a_step_without_a_help_text_says_so():
    machine = ExperimentStateMachine([{"id": 7, "name": "Position the unit", "number": 1, "voice_cue": "Put the unit on the bench."}])
    assert said(machine, "help") == "Step 1 of 1. Put the unit on the bench. There is no help text for this step."


# ── in a run ─────────────────────────────────────────────────────────────

@pytest.fixture
def loaded(tmp_path, monkeypatch):
    """The real pipeline with a step for the crew, one for the camera and another for the crew. `read` is one picture."""
    path, shown = tmp_path / "seal.json", []
    path.write_text(json.dumps(make_procedure("Seal", "Verify the seal\nPick up the red box\nWrite down the time", voice=False)))
    monkeypatch.setattr(HARPipeline, "_load_models", lambda self: None)
    run = HARPipeline(project=load_project(path), headless=True, use_threaded=False,
                      monitor=SimpleNamespace(put_nowait=lambda event: shown.append(event), show=lambda **state: shown.append(state)))
    run.t, run.shown, run.said = 0., shown, run.voice.history

    def read(seconds=0.):
        run.t += seconds
        run._ingest(np.zeros(143), run.t)
    run.read = read
    yield run
    run.close()


@pytest.fixture
def run(loaded):
    loaded._start_guidance()
    return loaded


def log_of(run):
    return [json.loads(line) for line in run.exp_logger.jsonl_path.read_text().splitlines()]


def test_a_question_is_answered_shown_and_logged(run):
    run.hear("Monitor, what is next?")
    text = "Now step 1. Verify the seal. Then step 2. Pick up the red box."
    assert run.said[-1] == text and ("heard", {"words": "what is next?", "answer": text}) in run.shown
    assert [(e["words"], e["answer"]) for e in log_of(run) if e["event"] == "crew_voice"] == [("what is next?", text)]
    assert '[CREW]      "what is next?"' in run.exp_logger.txt_path.read_text()


def test_a_question_while_the_camera_is_being_opened_is_answered_but_not_logged(loaded):
    loaded.hear("Monitor, what is next?")
    assert loaded.said == ["Now step 1. Verify the seal. Then step 2. Pick up the red box."]
    loaded._start_guidance("Camera 0")
    loaded.hear("Monitor, help.")
    assert [e["event"] for e in log_of(loaded)] == ["experiment_start", "crew_voice"]     # only such a log is listed under "Past runs"


@pytest.mark.parametrize("news, begins", [(lambda run: run._camera_stalled(), "Attention."),
                                          (lambda run: run.voice.alert_skip(run.state_machine.current_step), "Stop.")])
def test_a_warning_is_said_before_the_answer(run, monkeypatch, news, begins):
    said = []
    monkeypatch.setattr(VoiceAlertSystem, "_backends", lambda self: iter([("no sound", lambda sentence: said.append(sentence) or time.sleep(.05))]))
    run.voice.listener = SimpleNamespace(deaf=lambda on: None, state={"on": True, "device": "Headset", "problem": None, "speaking": True})
    run.voice.switch(True)
    news(run)                                               # while somebody asks
    run.hear("Monitor, what is next?")
    run.voice.listener.state = {**run.voice.listener.state, "speaking": False}
    until = time.monotonic() + 5
    while said[-1:] != ["Then step 2. Pick up the red box."]:
        assert time.monotonic() < until, said
        time.sleep(.01)
    assert said[0] == begins and said[-2] == "Now step 1. Verify the seal."


def test_what_the_crew_says_to_each_other_is_forgotten(run):
    before = len(run.said), len(run.shown), run.exp_logger.txt_path.read_text()
    run.hear("Can you pass me the red box?")
    assert (len(run.said), len(run.shown), run.exp_logger.txt_path.read_text()) == before


def test_a_step_of_the_crew_is_confirmed_by_voice_and_then_the_next_one_is_said(run):
    run.hear("Monitor, step one is done?")                  # that is a question
    run.read()
    assert run.state_machine.expected_step_id == 1 and run.said[-1].startswith("Step 1 is not confirmed.")
    run.hear("Monitor.")
    run.hear("Step one is done.")
    assert run.state_machine.expected_step_id == 1          # the thread that reads the pictures does it
    run.read()
    assert run.state_machine.expected_step_id == 2 and run.said[-1] == "Step 1 confirmed. Pick up the red box."
    steps = [e for e in log_of(run) if e["event"] == "step_complete"]
    assert [(s["step_id"], s["confirmation"]) for s in steps] == [(1, "crew")]
    run.hear("Monitor, step two is done.")
    run.read()
    assert run.state_machine.expected_step_id == 2 and run.said[-1].startswith("Step 2 is not confirmed. The camera has to see it.")


@pytest.mark.parametrize("device, reminded", [("Headset", 13), (None, 10)])
def test_the_crew_has_time_to_answer_before_the_next_reminder(run, device, reminded):
    """It is not heard while the program speaks, so with a microphone the time counts from the last word."""
    run.voice.listener = SimpleNamespace(deaf=lambda on: None, state={"on": True, "device": device, "problem": None, "speaking": False})
    run._reminder_interval, begin = 10, len(run.said)
    for t in range(14):
        run.voice.saying = "Step 1 confirmed. Please wait." if t < 4 else None
        run._guide_waiting(t)
        if len(run.said) > begin:
            break
    assert t == reminded and "still not confirmed" in run.said[-1]


def test_a_reminder_does_not_come_between_a_question_and_its_answer(run):
    def at(t, speaking):
        """What the program has said by then, from a reminder that is due every ten seconds."""
        run.voice.listener.state = {"on": True, "device": "Headset", "problem": None, "speaking": speaking}
        run._guide_waiting(t)
        return run.said[begin:]
    run.voice.listener = SimpleNamespace(deaf=lambda on: None)
    run._reminder_interval, begin = 10, len(run.said)
    assert not at(0, False) and not at(11, True)
    run.hear("Monitor, what is next?")
    assert at(12, False) == ["Now step 1. Verify the seal. Then step 2. Pick up the red box."]
    assert len(at(23, True)) == 1                           # said to somebody else
    assert at(23.1, False)[1:] == ["Step 1 is still not confirmed. Verify the seal."]
    assert len(at(24, True)) == len(at(37, True)) == 2 and len(at(40, True)) == 3                  # somebody who does not stop


def test_the_crew_hears_when_its_confirmation_has_to_wait_for_pictures(run):
    run._camera_stalled()
    run.hear("Monitor, step one is done.")
    assert run.said[-1] == "Steps are not being checked. Too few pictures arrive."
    run.read()                                              # the pictures are back
    assert run.state_machine.expected_step_id == 2


def test_the_time_since_the_run_began_is_told(run, monkeypatch):
    from pipeline import har_pipeline
    now = har_pipeline.time.monotonic
    monkeypatch.setattr(har_pipeline.time, "monotonic", lambda: now() + 125)
    run.hear("Monitor, how far are we?")
    assert run.said[-1].startswith("0 of 3 steps are confirmed after 2 minutes and 5 seconds. Step 1 is due.")


def test_a_microphone_that_fails_during_a_run_is_told_once_and_that_it_works_again(run):
    ears = SimpleNamespace(deaf=lambda on: None, state={"on": True, "device": None, "problem": None, "speaking": False})
    run.voice.listener = ears
    begin = len(run.said)
    run.read()
    ears.state = {**ears.state, "device": "Headset"}
    run.read(.1)
    assert len(run.said) == begin                           # that it works is no news
    ears.state = {**ears.state, "device": None, "problem": "The microphone does not answer."}
    run.read(.1)
    run.read(.1)
    assert run.said[begin:] == ["The microphone does not work. Your questions are not heard."]
    assert "The microphone does not answer." in [e.get("message") for e in log_of(run)]
    ears.state = {**ears.state, "device": "Headset", "problem": None}
    run.read(.1)
    run.read(.1)
    assert run.said[begin + 1:] == ["The microphone works again."]
    ears.state = {"on": False, "device": None, "problem": None, "speaking": False}
    run.read(.1)
    assert len(run.said) == begin + 2                       # somebody has switched it off
