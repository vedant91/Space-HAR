"""With too few readings a second no step is confirmed, no alarm is raised, and everybody is told."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from config.experiment_config import MODEL_FEATURE_DIM
from config.procedure import make_procedure
from config.project import load_project
from pipeline import har_pipeline
from pipeline.har_pipeline import HARPipeline


class Live:
    """A run on the console whose step model answers what the test wants."""

    def __init__(self, **options):
        self.t, self.step, self.events, self.shown = 100.0, 0, [], {}         # a camera's clock starts anywhere
        monitor = SimpleNamespace(put_nowait=self.events.append, show=self.shown.update)
        self.p = HARPipeline(monitor=monitor, headless=True, enable_voice=False, enable_recording=False, use_threaded=False, **options)
        self.p._run_lstm_inference = lambda: (self.step, .95, .1)
        self.p._start_guidance()

    def read(self, seconds, rate, step=0):
        """Let readings arrive, `rate` a second. step: what the model sees in them, 0 for none."""
        self.step = step
        for _ in range(round(seconds * rate)):
            self.p._ingest(np.zeros(MODEL_FEATURE_DIM, np.float32), self.t)
            self.t += 1 / rate

    @property
    def checking(self):
        return self.p._gui_status()["checking"]

    @property
    def due(self):
        return self.p.state_machine.expected_step_id


@pytest.fixture
def make():
    made = []

    def make(**options):
        made.append(Live(**options))
        return made[-1]
    yield make
    for live in made:
        live.p.close()


@pytest.fixture
def live(make, tiny_lstm_ckpt):
    return make(lstm_path=str(tiny_lstm_ckpt("slow.pt", feature_dim=143, feature_layout="pose132+obj11", sample_every=3, rack_normalized=True)))


def test_nothing_is_confirmed_and_no_alarm_raised(live):
    live.read(4, 10, step=1)
    assert live.due == 2
    live.read(4, 2.5)                                     # no gap is over half a second, so the model's window stays full
    live.read(9, 2.5, step=2)                             # the step that is due
    live.read(9, 2.5, step=4)                             # one that comes too early
    assert live.due == 2 and live.p.state_machine.recovery_events == 0
    live.read(3, 10, step=2)
    assert live.due == 3


def test_what_was_seen_before_does_not_count_afterwards(live):
    live.read(4, 10)
    live.read(2.4, 2.5)
    live.read(.4, 2.5, step=1)                            # four of the five samples that start a step
    assert live.checking
    live.read(.4, 2.5, step=1)
    assert not live.checking
    while not live.checking:
        live.read(.1, 10, step=1)                         # the last of these counts again
    live.read(.8, 10, step=1)
    assert live.due == 1
    live.read(.1, 10, step=1)                             # five to start it and five to complete it
    assert live.due == 2


def test_everybody_is_told_once_when_it_stops_and_when_it_goes_on(live):
    live.read(4, 10, step=1)
    live.read(30, 2.5)                                    # longer than an open step waits for its reminder
    assert not live.checking and live.p._last_pred == (0, 0.0)
    assert live.p.voice.history[-2:] == ["Step 1 confirmed. Next, Step 2: Open the main box.",
                                         "Attention. Steps are not being checked. Too few pictures arrive."]
    live.read(3, 10)
    assert live.checking
    assert live.p.voice.history[-1] == "Steps are being checked again. Step 2: Open the main box."
    assert [kind for kind, _ in live.events if kind.startswith("check")] == ["check_paused", "check_resumed"]
    alerts = [json.loads(line).get("message") for line in live.p.exp_logger.jsonl_path.read_text().splitlines()]
    paused, resumed = [text for text in alerts if text]
    assert paused.startswith("Steps are not being checked: only ") and paused.endswith(" pictures a second are analysed, at least 4 are needed.")
    assert resumed.startswith("Steps are being checked again after ")


def test_readings_too_far_apart_for_the_model_are_told_too(live):
    live.read(10, 1.5)                                    # each gap empties the model's window: nothing was ever judged
    assert not live.checking


@pytest.mark.parametrize("arrivals", [
    [(2.9, 1.5)],                                         # the first three seconds say nothing yet
    [(4, 10), (.5, 2), (4, 10)],                          # one picture comes late
    [(20, 4)],
])
def test_enough_readings_are_never_stopped(live, arrivals):
    for seconds, rate in arrivals:
        for _ in range(round(seconds * rate)):
            live.read(1 / rate, rate)
            assert live.checking


def test_it_goes_on_at_the_rate_it_asks_for(live):
    live.read(6, 2)
    live.read(4, 4.5)
    assert not live.checking                              # between the two limits it stays as it is, so it does not flicker
    live.read(4, 5)
    assert live.checking


def test_the_displays_show_the_readings_that_arrive(live, monkeypatch):
    live.read(5, 2.5)
    live.p._times.append(.01)                             # each is computed fast: the camera is the slow part
    live.p._show([], 0, 0.0)
    assert live.shown["rate"] == 2.5 and live.shown["status"]["checking"] is False
    panel = {}
    monkeypatch.setattr(har_pipeline.pv, "render_side_panel", lambda _, status, step, sure, fps, *rest, alert, **more: panel.update(fps=fps, alert=alert))
    live.p._annotate_frame(np.zeros((har_pipeline.FRAME_HEIGHT, har_pipeline.FRAME_WIDTH, 3), np.uint8), [], 0, 0.0)
    assert panel["fps"] == 2.5 and "not being checked" in panel["alert"]


def test_a_new_run_starts_without_the_warning_of_the_last(live):
    live.read(6, 2)
    live.p.reset_runtime()
    assert live.checking
    live.p._show([], 0, 0.0)
    assert live.shown["rate"] is None
    live.t = 0                                            # a film's clock starts there
    live.read(6, 2)
    assert not live.checking


def test_the_crew_can_still_confirm_steps_and_the_warning_ends_with_the_last(make, tmp_path, monkeypatch):
    path = tmp_path / "seal.json"
    path.write_text(json.dumps(make_procedure("Seal", "Verify the label\nCheck the seal", voice=False)))
    monkeypatch.setattr(HARPipeline, "_load_models", lambda self: None)
    live = make(project=load_project(path))
    live.read(6, 2)
    assert not live.checking
    live.p.manual_requests.put(1)
    live.read(1, 2)
    assert live.due == 2
    live.p.manual_requests.put(2)
    live.read(9, 2)
    assert live.p.state_machine.experiment_complete and live.checking
    assert live.p.voice.history[-1] == "Experiment complete. All steps confirmed."
