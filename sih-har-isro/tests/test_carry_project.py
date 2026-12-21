"""Named-object projects: plain-English steps, regions, the project file, the
pipeline path, and the tools that produce the detector."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from config.procedure import carry_step, make_carry_procedure, parse_region_lines
from config.project import check_regions, load_project

REGIONS = {"rack a": [0.1, 0.4, 0.4, 0.7], "rack b": [0.6, 0.4, 0.9, 0.7]}


def test_sentences_become_checks_or_crew_steps():
    objects = ["computer", "cable bag"]
    assert carry_step("Pick up the computer from Rack A.", objects, REGIONS) == {
        "phase": "pick", "object": "computer", "action": "pick:computer", "from": "rack a"}
    assert carry_step("put the cable bag into rack b", objects, REGIONS)["to"] == "rack b"
    assert carry_step("Carry the computer", objects, REGIONS)["action"] == "move:computer"
    # the camera cannot judge these: crew confirmation, not a guess
    assert carry_step("Check that the computer powers on", objects, REGIONS) == {"action": "manual"}
    assert carry_step("Read the gauge", objects, REGIONS) == {"action": "manual"}


@pytest.mark.parametrize("line, message", [
    ("Pick up the laptopp", "Unknown object"),                    # a typo is never silently manual
    ("Place the computer in rack z", "Unknown region"),
    ("Move the computer to rack b", "verified by travel only"),   # arrival needs a place step
])
def test_recognised_sentences_naming_unknowns_are_refused(line, message):
    with pytest.raises(ValueError, match=message):
        carry_step(line, ["computer"], REGIONS)


def test_order_per_object_and_region_checks():
    ok = make_carry_procedure("Move", "Pick up the computer\nMove the computer\nPlace the computer in rack b", ["computer"], REGIONS)
    assert [s["action"] for s in ok["steps"]] == ["pick:computer", "move:computer", "place:computer"]
    with pytest.raises(ValueError, match="pick, move, place"):
        make_carry_procedure("Bad", "Place the computer in rack b\nPick up the computer", ["computer"], REGIONS)
    with pytest.raises(ValueError, match="pick, move, place"):
        make_carry_procedure("Twice", "Pick up the computer\nPick up the computer", ["computer"], REGIONS)
    assert check_regions({"x": list(np.array([0.1, 0.2, 0.3, 0.4]))})["x"] == (0.1, 0.2, 0.3, 0.4)   # numpy numbers from tools
    for bad in ({"x": [True, 0, 1, 1]}, {"x": [0.5, 0.5, 0.4, 0.6]}, {"x": [0, 0, 1]}, {"x": [0, 0, 1.2, 1]}, []):
        with pytest.raises(ValueError):
            check_regions(bad)
    assert parse_region_lines("rack a: 0.1, 0.4, 0.4, 0.7\n") == {"rack a": [0.1, 0.4, 0.4, 0.7]}
    with pytest.raises(ValueError, match="listed twice"):
        parse_region_lines("a: 0 0 1 1\na: 0 0 1 1")


def write(tmp_path, steps=None, **over):
    data = make_carry_procedure("Move computer", "Pick up the computer from rack a\nMove the computer\n"
                                "Place the computer in rack b\nCheck the computer powers on", ["computer"], REGIONS, voice=False)
    if steps is not None:
        data["steps"] = steps
    data |= over
    path = tmp_path / "move.json"
    path.write_text(json.dumps(data))
    return path


def test_project_loads_and_a_tampered_action_is_refused(tmp_path):
    project = load_project(write(tmp_path, threshold=0.6))
    assert project.library == "carry" and project.carry["threshold"] == 0.6
    assert project.checkpoint == tmp_path / "move-computer.detector.pt"
    assert [s.get("action") for s in project.steps] == ["pick:computer", "move:computer", "place:computer", "manual"]
    assert project.steps[3]["manual"] and project.steps[0]["required_objects"] == ["computer"]
    steps = json.loads((tmp_path / "move.json").read_text())["steps"]
    steps[2]["action"] = "pick:computer"
    with pytest.raises(ValueError, match="does not match"):
        load_project(write(tmp_path, steps=steps))
    with pytest.raises(ValueError, match="threshold"):
        load_project(write(tmp_path, threshold=1.5))


class FakeDetector:
    def __init__(self, *args, **kwargs):
        pass

    def detect(self, frame):
        return []


def box(label, x, y, s=0.06):
    w, h = 1280, 720
    return SimpleNamespace(label=label, bbox=((x - s / 2) * w, (y - s / 2) * h, (x + s / 2) * w, (y + s / 2) * h), confidence=0.9)


def test_pipeline_confirms_steps_from_events_and_holds_on_wrong_order(tmp_path, monkeypatch):
    """The project's own steps and regions through HARPipeline: boxes and
    hand points are injected (perception is not under test), everything from
    the verifier to the state machine is the real code."""
    import pipeline.carry as carry
    from pipeline.har_pipeline import HARPipeline

    monkeypatch.setattr(carry, "ObjectDetector", FakeDetector)
    (tmp_path / "move-computer.detector.pt").write_bytes(b"x")
    p = HARPipeline(project=load_project(write(tmp_path)), headless=True, enable_voice=False, enable_recording=False, use_threaded=False)
    try:
        assert "Named objects" in p.model_banner and p.lstm_model is None and p.lstm_ort_sess is None
        far = np.zeros(132, np.float32)

        def pose_at(x, y):
            pose = np.zeros((33, 4), np.float32)
            pose[13:23] = [x, y, 0, 1]
            return pose.reshape(-1)

        def feed(t, x, y, hand):
            p._prev_dets = [box("computer", x, y)]
            p._observed_pose = pose_at(x, y) if hand else far
            p._ingest(np.zeros(143, np.float32), t)

        t = 0.0
        for _ in range(15):                               # resting in rack a, nobody near
            feed(t, 0.25, 0.55, False); t += 0.1
        assert p.state_machine.expected_step_id == 1
        for x in np.linspace(0.25, 0.75, 25):             # carried with a hand on it
            feed(t, x, 0.55, True); t += 0.1
        for _ in range(15):                               # left in rack b
            feed(t, 0.75, 0.55, False); t += 0.1
        done = [s["id"] for s in p.state_machine.get_status_summary()["steps"] if s["status"] == "COMPLETED"]
        assert done == [1, 2, 3]
        assert p.state_machine.expected_step_id == 4      # the crew-confirmed step is next, never auto-completed

        p.reset_runtime()
        assert not p.carry.verifiers["computer"].events and p.state_machine.expected_step_id == 1
    finally:
        p.close()


def test_object_detector_refuses_weights_missing_an_object(tmp_path):
    from pipeline.carry import ObjectDetector
    with pytest.raises(FileNotFoundError, match="Train it"):
        ObjectDetector(tmp_path / "nope.pt", 0.5, ["computer"])
