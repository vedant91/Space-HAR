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
        def pose_at(x, y):
            pose = np.zeros((33, 4), np.float32)
            pose[13:23] = [x, y, 0, 1]
            return pose.reshape(-1)

        def feed(t, x, y, hand):
            p._prev_dets = [box("computer", x, y)]
            p._observed_pose = pose_at(x, y) if hand else pose_at(0.05, 0.05)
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


def test_nothing_is_confirmed_on_too_few_readings(tmp_path, monkeypatch):
    import pipeline.carry as carry
    from pipeline.har_pipeline import HARPipeline

    monkeypatch.setattr(carry, "ObjectDetector", FakeDetector)
    (tmp_path / "move-computer.detector.pt").write_bytes(b"x")
    p = HARPipeline(project=load_project(write(tmp_path)), headless=True, enable_voice=False, enable_recording=False, use_threaded=False)
    try:
        for i, x in enumerate([*[.25] * 12, *np.linspace(.25, .75, 15), *[.75] * 12]):       # lies in a, is carried, lies in b
            hand = np.zeros((33, 4), np.float32)
            hand[13:23] = [x, .55, 0, 1] if 12 <= i < 27 else [.05, .05, 0, 1]
            p._prev_dets, p._observed_pose = [box("computer", x, .55)], hand.reshape(-1)
            p._ingest(np.zeros(143, np.float32), i / 3)
        assert p.state_machine.expected_step_id == 1
        assert not p._gui_status()["checking"]
    finally:
        p.close()


def test_object_detector_refuses_weights_missing_an_object(tmp_path):
    from pipeline.carry import ObjectDetector
    with pytest.raises(FileNotFoundError, match="Train it"):
        ObjectDetector(tmp_path / "nope.pt", 0.5, ["computer"])


def test_pick_video_returns_the_chosen_file_or_none(monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QFileDialog
    from gui.pick_video import pick_video

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("/tmp/run one.mp4", "Video"))
    assert str(pick_video()) == "/tmp/run one.mp4"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    assert pick_video() is None


# ── review findings on the verifier ──────────────────────────────────────────

AWAY = (0.05, 0.05)


def run_carry(verifier, frames):
    """frames: (t, [(label, x, y, size)], hand). hand is (x, y), AWAY (seen in a
    far corner) or None (no hand observed at all: unknown, not absent)."""
    for t, boxes, hand in frames:
        det = [(lab, (x - s / 2, y - s / 2, x + s / 2, y + s / 2)) for lab, x, y, s in boxes]
        verifier.update(t, det, np.array([[*hand, 1.0, 16]], np.float32) if hand else np.zeros((0, 4), np.float32))
    return [e for e, _ in verifier.events]


def test_verifier_keeps_following_after_a_pick_and_does_not_swap_objects():
    from pipeline.carry import CarryVerifier, Region
    target, source = Region("b", (0.6, 0.4, 0.9, 0.7)), Region("a", (0.1, 0.4, 0.4, 0.7))
    rest = [(i * 0.1, [("box", 0.25, 0.55, 0.06)], None) for i in range(15)]
    carried = [(1.5 + i * 0.1, [("box", x, 0.55, 0.06)], (x, 0.55)) for i, x in enumerate(np.linspace(0.25, 0.75, 20))]

    # hidden for 0.9 s mid-carry (a hand over it), then seen again outside the source region
    hidden = carried[:8] + [(3.4, [("box", 0.75, 0.55, 0.06)], (0.75, 0.55))]
    settle = [(3.5 + i * 0.1, [("box", 0.75, 0.55, 0.06)], AWAY) for i in range(15)]
    assert run_carry(CarryVerifier("box", target, source), rest + hidden + settle) == ["pick", "move", "place"]

    # a neighbouring look-alike while the tracked box is missing: nothing is confirmed for the neighbour
    v = CarryVerifier("box", target, None)
    twins = [(i * 0.1, [("box", 0.25, 0.55, 0.06), ("box", 0.31, 0.55, 0.06)], None) for i in range(10)]
    assert run_carry(v, twins) == []                                   # two candidates, never locked
    v = CarryVerifier("box", target, Region("a1", (0.2, 0.5, 0.28, 0.6)))
    start = [(i * 0.1, [("box", 0.25, 0.55, 0.06), ("box", 0.31, 0.55, 0.06)], None) for i in range(12)]
    gap = [(1.2 + 0.3 + i * 0.05, [("box", 0.31, 0.55, 0.06)], (0.31, 0.55)) for i in range(15)]  # hand on the neighbour
    assert run_carry(v, start + gap) == []


def test_a_shrinking_box_is_not_a_lift_and_time_restarts_cleanly():
    from pipeline.carry import CarryVerifier, Region
    v = CarryVerifier("box", Region("b", (0.6, 0.4, 0.9, 0.7)), None)
    rest = [(i * 0.1, [("box", 0.25, 0.55, 0.08)], None) for i in range(15)]
    covered = [(1.5 + i * 0.1, [("box", 0.25, 0.55, 0.08 - 0.003 * i)], (0.25, 0.55)) for i in range(10)]   # hand closes over it
    assert run_carry(v, rest + covered) == []
    again = [(i * 0.1, [("box", 0.25, 0.55, 0.08)], None) for i in range(15)]                           # clock restarts at 0
    run_carry(v, again)
    assert len(v._window) <= 12


REST = [(i * 0.1, [("box", 0.25, 0.55, 0.06)], AWAY) for i in range(15)]


def carry_to(xs, hand, t0):
    return [(t0 + i * 0.1, [("box", x, 0.55, 0.06)], (x, 0.55) if hand == "on" else hand) for i, x in enumerate(xs)]


def tray_run(*parts):
    from pipeline.carry import CarryVerifier, Region
    return run_carry(CarryVerifier("box", Region("tray", (0.6, 0.4, 0.9, 0.7))), [f for part in parts for f in part])


@pytest.mark.parametrize("after", [None, AWAY], ids=["hand_lost", "hand_seen_away"])
def test_travel_without_a_hand_is_never_a_move_or_a_place(after):
    """A released object keeps travelling in microgravity. The box is grasped,
    then drifts into the tray and stops there with no hand on it."""
    path = np.linspace(0.25, 0.75, 30)
    drift = carry_to(path[2:], after, 1.7)
    rest = carry_to([0.75] * 20, after, 4.5)
    assert tray_run(REST, carry_to(path[:2], "on", 1.5), drift, rest) == ["pick"]
    # and catching it again after it drifted does not credit the drift
    assert tray_run(REST, carry_to(path[:2], "on", 1.5), drift, carry_to([0.75] * 5, "on", 4.5)) == ["pick"]


CASE = (0.25, 0.55)                                   # the middle of a closed case
OUT, BACK = [np.linspace(a, b, 25) for a, b in ((0.30, 0.75), (0.38, 0.25))]


@pytest.mark.parametrize("closed, then, expected", [
    ((0.0, 20), carry_to(OUT, "on", 2.0), ["pick", "move"]),                  # taken out of the case in a hand
    ((0.0, 20), carry_to(OUT, AWAY, 2.0), []),                                # floats out by itself
    ((0.0, 20), carry_to(OUT, None, 2.0), []),                                # no hand observed: unknown is not a hand
    ((0.0, 20), carry_to(BACK, "on", 2.0), []),                               # came from behind the arm, being put back
    ((0.0, 20), [(2.0 + i * 0.1, [("box", 0.25, 0.55 - 0.001 * i, 0.02 + 0.002 * i)], CASE) for i in range(20)], []),   # lid opened over it
    ((0.0, 5), carry_to(OUT, "on", 0.5), []),                                 # watching began half a second before
    ((0.0, 5), carry_to(OUT, "on", 6.0), []),                                 # the video stopped in between
], ids=["taken_out", "drifts_out", "hand_unknown", "put_back", "uncovered", "just_started", "video_gap"])
def test_a_pick_from_a_closed_case_needs_the_object_to_leave_it_in_a_hand(closed, then, expected):
    from pipeline.carry import CarryVerifier, Region
    start, n = closed
    unseen = [(start + i * 0.1, [], CASE) for i in range(n)]
    verifier = CarryVerifier("box", Region("tray", (0.6, 0.4, 0.9, 0.7)), Region("case", (0.1, 0.4, 0.4, 0.7)))
    assert run_carry(verifier, unseen + then) == expected


def test_a_place_needs_an_observed_release():
    carried = carry_to(np.linspace(0.25, 0.75, 30), "on", 1.5)
    assert tray_run(REST, carried, carry_to([0.75] * 30, None, 4.5)) == ["pick", "move"]              # hand lost: unknown
    assert tray_run(REST, carried, carry_to([0.75] * 30, "on", 4.5)) == ["pick", "move"]              # still holding it
    beside = (0.75 + 0.03 + 0.05, 0.55)       # outside the contact zone, not clear of the object: examining it
    assert tray_run(REST, carried, carry_to([0.75] * 30, beside, 4.5)) == ["pick", "move"]
    assert tray_run(REST, carried, carry_to([0.75] * 30, None, 4.5), carry_to([0.75] * 5, AWAY, 7.5)) == ["pick", "move", "place"]


def test_the_other_hand_seen_away_is_not_a_release():
    """The hand that carried the box is lost behind it while the free hand is in
    plain view. Only the wrist that touched the box can show that it let go."""
    from pipeline.carry import CarryVerifier, Region

    def frames(xs, left, t0):                 # rows: x, y, visibility, landmark (15 left wrist, 16 right wrist)
        return [(t0 + i * 0.1, [("box", (x - .03, .52, x + .03, .58))],
                 np.array([[*(left or (x, .55, 1.0)), 15], [.9, .1, 1.0, 16]], np.float32)) for i, x in enumerate(xs)]

    v = CarryVerifier("box", Region("tray", (0.6, 0.4, 0.9, 0.7)))
    for args in frames([.25] * 15, (.5, .9, 1.0), 0.0) + frames(np.linspace(.25, .75, 30), None, 1.5):
        v.update(*args)
    for args in frames([.75] * 30, (.45, .30, .05), 4.5):        # still held: the tracker only guesses that hand
        assert v.update(*args) == []
    shown = [e for args in frames([.75] * 5, (.45, .30, 1.0), 7.5) for e in v.update(*args)]
    assert [e for e, _ in v.events] == ["pick", "move", "place"] and shown == ["place"]


@pytest.mark.parametrize("fps, wrong", [
    (30, lambda t: 5.0 <= t < 5.14),                                          # 0.14 s in one go: 5 frames
    (10, lambda t: any(abs(t - at) < 0.05 for at in (5.0, 6.0, 7.0))),        # three single frames, a second apart
], ids=["short_error_at_30_fps", "single_frames_do_not_add_up"])
def test_a_wrist_briefly_seen_in_the_wrong_place_is_not_a_release(fps, wrong):
    """The hand holds the box still in the tray, lost to the tracker except
    for moments in which it is reported in plain view somewhere else."""
    from pipeline.carry import CarryVerifier, Region
    v = CarryVerifier("box", Region("tray", (0.6, 0.4, 0.9, 0.7)))
    for i in range(int(8.5 * fps)):
        t = i / fps
        x = float(np.interp(t, (1.5, 4.5), (0.25, 0.75)))
        hand = ([.05, .05, 1.0, 16] if t < 1.5 else [x, .55, 1.0, 16] if t < 4.5
                else [.45, .30, 1.0, 16] if wrong(t) else [.45, .30, .1, 16])
        v.update(t, [("box", (x - .03, .52, x + .03, .58))], np.array([hand], np.float32))
    assert [e for e, _ in v.events] == ["pick", "move"]


def test_a_box_that_settled_elsewhere_by_itself_was_not_picked():
    """A lost hand may hold the box, so its new resting place is not known to
    be one. The old one must go too, or the next touch reads as pick and move."""
    from pipeline.carry import CarryVerifier, Region
    v = CarryVerifier("box", Region("tray", (0.6, 0.4, 0.9, 0.7)))
    alone = carry_to([0.25], "on", 1.5) + carry_to(np.linspace(0.25, 0.75, 20), None, 1.6) + carry_to([0.75] * 20, None, 3.6)
    assert run_carry(v, REST + alone + carry_to([0.75] * 5, "on", 5.6) + carry_to([0.75] * 20, AWAY, 6.1)) == []


def test_drifting_into_the_region_after_release_is_not_a_place():
    out = carry_to(np.linspace(0.25, 0.45, 15), "on", 1.5)                                            # let go outside the tray
    assert tray_run(REST, out, carry_to(np.linspace(0.45, 0.75, 20), AWAY, 3.0), carry_to([0.75] * 20, AWAY, 5.0)) == ["pick", "move"]


def test_early_events_hold_the_run_and_must_be_performed_again(tmp_path):
    """The crew carries the computer while a crew check is still due. That is
    not evidence for the later steps: they need a fresh performance."""
    from pipeline.carry import CarryRun
    from pipeline.state_machine import ExperimentStateMachine

    project = load_project(write(tmp_path, steps=[
        {"id": 1, "name": "Check the computer is powered", "action": "manual"},
        {"id": 2, "name": "Pick up the computer from rack a", "action": "pick:computer"},
        {"id": 3, "name": "Move the computer", "action": "move:computer"},
        {"id": 4, "name": "Place the computer in rack b", "action": "place:computer"}]))
    machine = ExperimentStateMachine(project.steps)
    run = CarryRun(project.steps, project.carry["regions"])

    def pose(xy):
        p = np.zeros((33, 4), np.float32)
        p[13:23] = [*xy, 0, 1]
        return p.reshape(-1)

    def perform(t):
        path = [0.25] * 15 + list(np.linspace(0.25, 0.75, 25)) + [0.75] * 15
        for i, x in enumerate(path):
            on = 15 <= i < 40
            run.deliver(run.observe(t, [box("computer", x, 0.55)], pose((x, 0.55) if on else AWAY), (1280, 720)), machine, t)
            t += 0.1
        return t + 1.0

    def done():
        return [s["id"] for s in machine.get_status_summary()["steps"] if s["status"] == "COMPLETED"]

    t = perform(0.0)
    assert machine.expected_step_id == 1 and machine.recovery_required and done() == []
    assert machine.confirm_manual(1)
    run.deliver([], machine, t)
    assert done() == [1]                       # the earlier carry is not credited afterwards
    perform(t)
    assert done() == [1, 2, 3, 4]              # performed again, in order


def test_a_box_held_still_with_the_hand_lost_is_not_at_rest():
    """After a hold the pick must be shown again. A box still in the hand,
    held steady for inspection while the tracker loses the hand, then moved on,
    was never put down: moving it again is not a new pick."""
    from pipeline.carry import CarryVerifier, Region
    v = CarryVerifier("box", Region("tray", (0.6, 0.4, 0.9, 0.7)))
    assert run_carry(v, REST + carry_to(np.linspace(0.25, 0.30, 4), "on", 1.5)) == ["pick"]
    v.rearm("pick")
    held = carry_to([0.30] * 20, None, 2.0) + carry_to(np.linspace(0.30, 0.45, 10), "on", 4.0)
    assert run_carry(v, held) == []
    down = carry_to([0.45] * 15, AWAY, 5.0) + carry_to(np.linspace(0.45, 0.55, 8), "on", 6.5)         # really put down
    assert run_carry(v, down)[0] == "pick"


def test_a_move_asked_for_again_counts_from_there_with_the_hand_still_on_it():
    """The crew carries on without waiting for a check between pick and move:
    the early move is discarded while the box is still in the hand."""
    from pipeline.carry import CarryVerifier, Region
    v = CarryVerifier("box", Region("tray", (0.6, 0.4, 0.9, 0.7)))
    assert run_carry(v, REST + carry_to(np.linspace(0.25, 0.45, 15), "on", 1.5)) == ["pick", "move"]
    v.rearm("move")
    assert run_carry(v, carry_to([0.45] * 3, "on", 3.0)) == ["pick"]           # what came before does not count
    assert run_carry(v, carry_to(np.linspace(0.45, 0.75, 15), "on", 3.3)) == ["pick", "move"]


@pytest.mark.parametrize("released", [True, False], ids=["place_then_confirmed", "place_never_confirmed"])
def test_reaching_for_the_next_object_while_a_place_settles(tmp_path, released):
    """Red is down but a glove still hovers over it; the crew picks yellow.
    That is correct work: no hold, and yellow counts only after red's place.
    If red's release is never seen, yellow was early."""
    from pipeline.carry import CarryRun
    from pipeline.state_machine import ExperimentStateMachine
    data = make_carry_procedure("Two", "Pick up the red\nMove the red\nPlace the red in rack b\nPick up the yellow", ["red", "yellow"], REGIONS)
    path = tmp_path / "two.json"
    path.write_text(json.dumps(data))
    project = load_project(path)
    machine = ExperimentStateMachine(project.steps)
    run = CarryRun(project.steps, project.carry["regions"])

    def feed(t, red, yellow, left, right):
        p = np.zeros((33, 4), np.float32)
        p[13:23:2], p[14:23:2] = [*left, 0, 1], [*right, 0, 1]
        shown = box("red", red, 0.55)
        if red == 0.75 and 5.0 < t < 5.6:                                  # yellow passes in front: red's box loses its lower half
            x0, y0, x1, y1 = shown.bbox
            shown.bbox = (x0, y0, x1, y0 + (y1 - y0) * (0.4 if int(t * 10) % 2 else 0.9))
        run.deliver(run.observe(t, [shown, box("yellow", *yellow)], p.reshape(-1), (1280, 720)), machine, t)

    t = 0.0
    for x in [0.25] * 15:
        feed(t, x, (0.25, 0.2), AWAY, AWAY); t += 0.1
    for x in np.linspace(0.25, 0.75, 25):
        feed(t, x, (0.25, 0.2), (x, 0.55), AWAY); t += 0.1
    for i in range(20):                                                    # glove still over red, other hand lifts yellow
        y = 0.2 if i < 12 else 0.2 + 0.01 * (i - 11)
        feed(t, 0.75, (0.25, y), (0.75, 0.55), (0.25, y) if i >= 11 else AWAY); t += 0.1
    assert machine.expected_step_id == 3 and not machine.recovery_required
    for _ in range(15 if released else 60):
        feed(t, 0.75, (0.25, 0.28), AWAY if released else (0.75, 0.55), (0.25, 0.28)); t += 0.1
    done = [s["id"] for s in machine.get_status_summary()["steps"] if s["status"] == "COMPLETED"]
    assert (done, machine.recovery_required) == (([1, 2, 3, 4], False) if released else ([1, 2], True))


def test_names_that_collide_and_manual_sentences():
    from config.procedure import check_unique_names
    for names in (["Rack-A", "rack a"], ["laptop", "the laptop"], ["!!!"]):
        with pytest.raises(ValueError):
            check_unique_names(names, "region")
    check_unique_names(["rack a", "rack b"], "region")
    with pytest.raises(ValueError, match="cannot be told apart"):
        check_regions({"rack a": [0.1, 0.4, 0.4, 0.7], "Rack-A": [0.6, 0.4, 0.9, 0.7]})
    check_unique_names(["rack a", "rack"], "region")        # distinct: "a" is part of a name at the end of a phrase
    # "rack a" at the end of a sentence is the region, "a laptop" is an article
    assert carry_step("Place the laptop in rack a", ["laptop"], {"rack a": [0, 0, 1, 1], "rack b": [0, 0, 1, 1]})["to"] == "rack a"
    assert carry_step("Pick up a laptop", ["laptop"], REGIONS)["object"] == "laptop"
    # a sentence that merely sounds like an action: refused with the way out, and the way out works
    with pytest.raises(ValueError, match="Crew:"):
        carry_step("Take a photo of the laptop", ["laptop"], REGIONS)
    assert carry_step("Crew: take a photo of the laptop", ["laptop"], REGIONS) == {"action": "manual"}
    data = make_carry_procedure("X", "Crew: set the timer to 10 minutes\nPick up the laptop", ["laptop"], REGIONS)
    assert [s["action"] for s in data["steps"]] == ["manual", "pick:laptop"]


def test_project_detector_stays_in_its_folder(tmp_path):
    for bad in ("../elsewhere.pt", "/tmp/elsewhere.pt"):
        with pytest.raises(ValueError, match="inside the project's folder"):
            load_project(write(tmp_path, detector=bad))
    assert load_project(write(tmp_path, detector="sub/d.pt")).carry["detector"] == tmp_path / "sub" / "d.pt"
