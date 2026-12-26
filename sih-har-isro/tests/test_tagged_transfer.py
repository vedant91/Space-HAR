from pathlib import Path

import cv2
import pytest

from config.procedure import make_procedure, TRANSFER_LINES
from config.project import load_project
from pipeline.state_machine import ExperimentStateMachine
from pipeline.transfer import Transfer

ROOT = Path(__file__).resolve().parents[1]
PROJECT = load_project(ROOT/"projects/microgravity-transfer.json")


def test_strict_transfer_vocabulary():
    data = make_procedure("Test", TRANSFER_LINES, transfer=True)
    assert [s["action"] for s in data["steps"]] == [s["action"] for s in PROJECT.steps]
    assert not any(s.get("manual") for s in PROJECT.steps)
    for line in ("Check red box for cracks", "Throw white box into bin", "Pick blue box"):
        with pytest.raises(ValueError):
            make_procedure("Test", line, transfer=True)


def test_hold_wrong_color_and_recover():
    sm = ExperimentStateMachine(PROJECT.steps)
    sm.verified_transfer("pick_white",.99)
    assert sm.recovery_required and sm.expected_step_id == 1
    sm.verified_transfer("pick_red",.55)
    assert sm.expected_step_id == 1
    sm.verified_transfer("pick_red",.95)
    assert sm.expected_step_id == 2 and not sm.recovery_required
    sm.verified_transfer("pick_red",.95)
    assert sm.expected_step_id == 2


def test_camera_replay_at_two_speeds():
    cap = cv2.VideoCapture(str(ROOT/"examples/tagged-transfer.mp4"))
    models = [Transfer(PROJECT.checkpoint) for _ in range(2)]
    events = [[],[]]
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        models[0].tags.detect(frame)
        models[1].tags.tracks = models[0].tags.tracks.copy()
        for model, seq, fps in zip(models,events,(20,14)):
            event = model.observe(i/fps)
            if event:
                seq.append(event[0])
        i += 1
    cap.release()
    assert i > 0
    for seq in events:
        assert seq == [step["action"] for step in PROJECT.steps]


def test_missing_glove_and_wrong_paint():
    cap = cv2.VideoCapture(str(ROOT/"examples/tagged-transfer.mp4"))
    ok, frame = cap.read()
    cap.release()
    assert ok
    model = Transfer(PROJECT.checkpoint)
    model.tags.detect(frame)
    assert set(model.tags.tracks) == {"red","glove"}
    model.observe(0)
    assert model.history["red"]
    del model.tags.tracks["glove"]
    assert model.observe(.05) is None and not model.history["red"]
    frame[:,:,2] = frame[:,:,0]
    model.tags.detect(frame)
    assert "red" not in model.tags.tracks
    model.reset()
    assert not model.tags.tracks


def test_markers_need_more_readings_than_the_step_model():
    """A gap over 0.16 s forgets a movement: at 7 a second hardly any is recognised, and the monitor must say so."""
    from pipeline.har_pipeline import HARPipeline
    p = HARPipeline(project=PROJECT, headless=True, enable_voice=False, enable_recording=False, use_threaded=False)
    try:
        for rate, enough in ((7, False), (10, True)):
            start = p._viz_t
            for i in range(1, 5 * rate):
                p._ingest(None, start + i / rate)
            assert p._gui_status()["checking"] is enough
            p.transfer.observe = lambda t: ("pick_red", .95)
            p._ingest(None, p._viz_t + 1 / rate)
            assert p.state_machine.expected_step_id == 1 + enough
    finally:
        p.close()
