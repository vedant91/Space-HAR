import json
from types import SimpleNamespace

import numpy as np
import pytest

from config.procedure import make_procedure
from config.project import load_project
from pipeline.procedure import ProcedureVerifier
from pipeline.state_machine import ExperimentStateMachine


def test_offline_guidelines_are_conservative(tmp_path):
    data = make_procedure("Transfer", "Pick up the red box\nCheck the red box\nCheck the seal\nThrow the red box\nPick up the white box")
    assert [s["action"] for s in data["steps"]] == [3, 4, "manual", "manual", "manual"]
    path = tmp_path / "transfer.json"
    path.write_text(json.dumps(data))
    project = load_project(path)
    sm = ExperimentStateMachine(project.steps)
    verifier = ProcedureVerifier(sm)
    pose = np.zeros((33, 4))
    red = SimpleNamespace(label="red_box", bbox=(40, 40, 60, 60))
    yellow = SimpleNamespace(label="yellow_box", bbox=red.bbox)
    t = 0

    def observe(label, box):
        nonlocal t
        for _ in range(12):
            t += .1
            verifier.track(t, [box], pose, (100, 100))
            verifier.observe(label, .99, .1, t, [box])

    observe(3, red)
    pose[15] = [.5, .5, 0, 1]
    observe(3, yellow)
    assert sm.expected_step_id == 1
    observe(4, red)
    assert sm.recovery_required
    observe(3, red)
    assert sm.expected_step_id == 1
    red.bbox = (45, 40, 65, 60)
    observe(3, red)
    assert sm.expected_step_id == 2 and not sm.recovery_required
    observe(4, red)
    assert sm.expected_step_id == 3
    observe(5, red)
    assert not sm.confirm_manual(4)
    assert sm.confirm_manual(3)
    assert not sm.confirm_manual(3)
    assert sm.expected_step_id == 4
    for _ in range(15):
        sm.feed_prediction(4, 1.0)
    assert sm.expected_step_id == 4
    assert sm.confirm_manual(4) and sm.confirm_manual(5) and sm.experiment_complete

    data["steps"][4]["action"] = 3
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unsupported BAS action"):
        load_project(path)


def test_new_training_project_has_own_destination():
    data = make_procedure("New transfer", "Lift\nRelease", custom=True)
    assert data["checkpoint"] == "new-transfer.pt"
    assert "library" not in data


def test_repeated_and_qualified_instructions_require_review():
    draft = make_procedure("Repeat", "Pick red box\nPick red box\nCheck the red box for cracks")
    assert [s["action"] for s in draft["steps"]] == [3, "manual", "manual"]


def test_manual_request_and_log_are_bound_to_step(tmp_path, monkeypatch):
    from pipeline.har_pipeline import HARPipeline
    from pipeline.logger import ExperimentLogger
    import pipeline.har_pipeline as runtime

    path = tmp_path / "transfer.json"
    path.write_text(json.dumps(make_procedure("Transfer", "Verify the label\nThrow the box", voice=False)))
    project = load_project(path)
    monkeypatch.setattr(runtime, "ExperimentLogger", lambda **kwargs: ExperimentLogger(log_dir=str(tmp_path), **kwargs))
    monkeypatch.setattr(HARPipeline, "_load_models", lambda self: None)
    pipeline = HARPipeline(project=project, headless=True, use_threaded=False)
    try:
        pipeline._start_guidance()
        for request in (2, 1, 1):
            pipeline.manual_requests.put(request)
        pipeline._ingest(np.zeros(143), 0.)
        assert pipeline.state_machine.expected_step_id == 2
        assert "Confirm manually" in pipeline.voice.history[-1]
        events = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
        completed = [event for event in events if event["event"] == "step_complete"]
        assert len(completed) == 1 and completed[0]["confirmation"] == "crew"
    finally:
        pipeline.close()


def test_reusing_an_id_does_not_relabel_trained_actions(tmp_path):
    path = tmp_path / "procedure.json"
    data = make_procedure("Transfer", "Pick up the red box\nPlace the red box", custom=True)
    path.write_text(json.dumps(data))
    project = load_project(path)
    recorded = {"label_names": project.label_names}
    data["steps"][1]["name"] = "Throw the red box"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Action names differ"):
        load_project(path).check_labels(recorded)
    project.check_labels(recorded)
    project.check_labels({})
