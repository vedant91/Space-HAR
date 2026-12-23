"""tools/evaluate_system.py: the arithmetic a claim would rest on."""
import json

import numpy as np
import pytest

from tests.conftest import import_tool

es = import_tool("evaluate_system")


def rows(good, of, key="carry_false"):
    blank = {k: (0, 1) for k in es.METRICS}
    return [{"counts": {**blank, key: (g, n)}, "carry": {o: {"pick_latency_s": 1.0} for o in es.ec.OBJECTS}} for g, n in zip(good, of)]


def test_zero_false_events_is_a_bound_not_a_proof():
    m = es.summarise(rows([0] * 8, [11] * 8))["carry_false"]
    assert m["rate"] == 0 and 0.03 < m["high"] < 0.04          # 0 of 88 does not show "< 1%"
    report = {"metrics": es.summarise(rows([0] * 8, [11] * 8)), "speed": None}
    line = next(x for x in es.show(report).splitlines() if x.startswith("Carry events"))
    assert not line.endswith("met")
    report = {"metrics": es.summarise(rows([0] * 8, [100] * 8)), "speed": None}
    assert next(x for x in es.show(report).splitlines() if x.startswith("Carry events")).endswith("met")


def test_ranges_resample_takes_not_frames():
    """Two takes that disagree completely: thousands of frames do not narrow that."""
    m = es.summarise(rows([5000, 0], [5000, 5000], "wrist_seen"))["wrist_seen"]
    assert m["rate"] == 0.5 and m["low"] == 0.0 and m["high"] == 1.0


def test_object_counts_separate_missed_false_and_hidden():
    from types import SimpleNamespace as D
    truth = {o: {"boxes": np.array([[0.1, 0.1, 0.2, 0.2]] * 4)} for o in es.ec.OBJECTS}
    on, off = (10, 10, 20, 20), (60, 60, 70, 70)
    dets = [[D(label="red_box", bbox=b)] for b in (on, off, on, on)]
    def seen(share):
        return {"visible": share >= 0.15, "visible_fraction": share}
    payload = [{"red_box": seen(share), "yellow_box": seen(0.1)} for share in (1.0, 1.0, 0.1, 0.0)]
    got = es.objects(dets, (100, 100), truth, payload)
    assert got == {"object_recall": (1, 2),        # found, then missed
                   "object_precision": (1, 3),     # the sliver counts as neither; the box nobody could see is wrong
                   "object_hidden": (1, 1)}


def test_a_wrong_order_take_counts_every_step_confirmed_before_it_began(monkeypatch):
    """Yellow first: when step 3 is confirmed during step 6, it is false, though 3 < 6."""
    import build_sequences
    import evaluate_real
    from types import SimpleNamespace as D

    import pipeline.features
    import pipeline.state_machine
    labels = np.repeat([1, 2, 6, 3], 10)

    class Machine:
        def feed_prediction(self, step, confidence, entropy):
            if step:
                self.on_step_completed(D(step_id=step))
            else:
                self.on_step_skipped(*next(alarm))

        def get_status_summary(self):
            return {"experiment_complete": True}
    said, alarm = iter([1, 0, 0, 3]), iter([(3, 6), (3, 1)])      # the first alarm is true, the second is not
    monkeypatch.setattr(evaluate_real, "LSTMRunner", lambda path: D(
        contract={"rack_normalized": True, "feature_layout": "x", "sample_every": 3},
        reader=D(reset=lambda: None), predict=lambda x: (next(said), 1.0, 0.0)))
    monkeypatch.setattr(build_sequences, "take_features", lambda poses, *a: poses)
    monkeypatch.setattr(pipeline.features, "windows", lambda f, y, **k: [] if y is not None else [(np.zeros(27), None)] * 4)   # ends on frames 26-29
    monkeypatch.setattr(pipeline.state_machine, "ExperimentStateMachine", Machine)
    got = es.activity(np.zeros((40, 1)), None, None, labels, 10.0)
    assert got["procedure_false"] == (1, 2)
    assert got["order_alarm"] == got["order_false"] == (1, 1)
    assert got["procedure_complete"] == (0, 0)     # not an eight-step procedure: it is not scored as one


@pytest.mark.parametrize("placed, confirmed, false", [(3.5, False, True), (4.2, False, False), (5.2, True, False)],
                         ids=["still_held", "let_go_but_the_hand_is_still_at_it", "seen"])
def test_a_place_is_scored_against_the_recorded_grip(tmp_path, monkeypatch, placed, confirmed, false):
    """The box lies still from 3 s on, a hand holds it until 4 s and leaves it
    at 5 s. A place at 4.2 s is true, but nothing could have shown it."""
    ec = es.ec
    n, cam = 80, tmp_path / "take_0000" / "cam"
    cam.mkdir(parents=True)
    x = np.interp(np.arange(n) / 10, (1.0, 3.0), (300, 900))
    boxes = [{"red_box": {"bbox": [v, 360, v + 80, 440], "visible": True},
              "yellow_box": {"bbox": [v, 560, v + 80, 640], "visible": True}} for v in x]
    pose = np.zeros((n, 33, 4), np.float32)
    pose[:, 13:23] = [0.05, 0.05, 0, 1]
    pose[10:50, 13:23:2, 0], pose[10:50, 13:23:2, 1] = (x[10:50, None] + 40) / 1280, 400 / 720
    np.save(cam / "pose_2d.npy", pose.reshape(n, -1))
    np.save(cam / "labels.npy", np.ones(n, int))
    (cam / "payload.json").write_text(json.dumps(boxes))
    (cam.parent / "meta.json").write_text(json.dumps({"cameras": ["cam"], "resolution": [1280, 720], "fps": 10,
                                                      "held": [["L" if 10 <= i < 40 else "", ""] for i in range(n)]}))
    import build_sequences
    monkeypatch.setattr(build_sequences, "_frame_inputs", lambda *a, **k: (pose.reshape(n, -1), [[]] * n, (1280, 720), {"detect_rate": 1.0}))
    monkeypatch.setattr(ec, "run", lambda *a, **k: {"pick": 1.2, "move": 1.5, "place": placed})
    red = ec.evaluate_take(cam.parent)["red_box"]
    assert (red["let_go_s"], red["place_ok"], red["early_place"]) == (4.0, confirmed, false)
