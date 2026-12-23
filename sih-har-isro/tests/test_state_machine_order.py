"""When the state machine calls a procedure out of order, and when it does not."""
import pytest

from config.experiment_config import STEP_ALARM_FRAMES, STEP_CONFIRM_FRAMES
from pipeline.state_machine import ExperimentStateMachine


@pytest.fixture
def machine():
    sm = ExperimentStateMachine()
    sm.alarms = []
    sm.on_step_skipped = sm.on_out_of_sequence = lambda expected, seen: sm.alarms.append((expected, seen))
    return sm


def feed(sm, step, times, confidence=0.95):
    for _ in range(times):
        sm.feed_prediction(step, confidence, entropy=0.1)


def test_a_misreading_between_two_steps_is_no_alarm(machine):
    feed(machine, 1, 2 * STEP_CONFIRM_FRAMES)
    feed(machine, 2, 2 * STEP_CONFIRM_FRAMES)
    for wrong in (1, 4, 6):
        feed(machine, wrong, STEP_ALARM_FRAMES - 1)
        feed(machine, wrong, 1, confidence=0.4)             # a doubtful reading: the count starts again
        feed(machine, wrong, STEP_ALARM_FRAMES - 1)
    assert machine.alarms == [] and not machine.recovery_required and machine.expected_step_id == 3


def test_a_step_really_left_out_is_held_once(machine):
    feed(machine, 1, 2 * STEP_CONFIRM_FRAMES)
    feed(machine, 2, 2 * STEP_CONFIRM_FRAMES)
    feed(machine, 6, STEP_ALARM_FRAMES)
    assert machine.alarms == [(3, 6)] and machine.recovery_required
    feed(machine, 6, 3 * STEP_ALARM_FRAMES)
    assert machine.alarms == [(3, 6)] and machine.expected_step_id == 3
    feed(machine, 3, 2 * STEP_CONFIRM_FRAMES)
    assert not machine.recovery_required and machine.expected_step_id == 4


def test_a_step_seen_and_followed_by_the_next_is_done(machine):
    feed(machine, 1, STEP_CONFIRM_FRAMES)                    # in progress, and already on to the next
    feed(machine, 2, 2 * STEP_CONFIRM_FRAMES)
    assert machine.alarms == [] and machine.expected_step_id == 3


def test_a_step_never_seen_is_not_done_because_the_next_is(machine):
    feed(machine, 1, 2 * STEP_CONFIRM_FRAMES)
    feed(machine, 3, 2 * STEP_ALARM_FRAMES)
    assert machine.alarms == [(2, 3)] and machine.expected_step_id == 2


def test_opening_the_box_proves_the_approach_but_picking_from_it_does_not(machine):
    """A recording that starts at the box: six alarms and no complete procedure came from this."""
    feed(machine, 2, 2 * STEP_CONFIRM_FRAMES)                # enough for step 2, and step 1 takes nothing of it
    assert machine.alarms == [] and machine.expected_step_id == 3
    assert machine.step_records[0].notes == "Not seen, inferred from the next step"
    machine.reset()
    feed(machine, 3, STEP_ALARM_FRAMES)
    assert machine.recovery_required and machine.expected_step_id == 1
