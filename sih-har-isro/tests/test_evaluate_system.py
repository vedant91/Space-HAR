"""tools/evaluate_system.py: the arithmetic a claim would rest on."""
import numpy as np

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
    truth = {o: {"boxes": np.array([[0.1, 0.1, 0.2, 0.2]] * 3)} for o in es.ec.OBJECTS}
    on, off = (10, 10, 20, 20), (60, 60, 70, 70)
    dets = [[D(label="red_box", bbox=on)], [D(label="red_box", bbox=off)], [D(label="red_box", bbox=on)]]
    visible = [{"red_box": True, "yellow_box": False}, {"red_box": True, "yellow_box": False}, {"red_box": False, "yellow_box": False}]
    got = es.objects(dets, (100, 100), truth, visible)
    assert got == {"object_recall": (1, 2), "object_precision": (1, 2)}   # a correct box on a mostly hidden object is neither
