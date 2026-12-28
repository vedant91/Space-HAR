"""The web monitor: who may do what, what the page is sent, and that a slow analysis costs no video frame."""
import http.client
import json
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from config.experiment_config import EXPERIMENT_STEPS
from config.procedure import make_procedure
from config.project import BAS_CHECKPOINT
from gui import monitor as web
from gui.console import Console
from gui.monitor import FRAME, STATE, Monitor
from pipeline import voice_input
from pipeline.logger import ExperimentLogger
from pipeline.playback import Playback

STEPS = [{"id": 1, "name": "Open the box"}, {"id": 2, "name": "Close the box"}]


@pytest.fixture
def console(tmp_path):
    folders = {name: tmp_path / name for name in ("projects", "logs", "recordings")}
    for folder in folders.values():
        folder.mkdir()
    return lambda **given: Console(given, tmp_path / "settings.json", **folders)


@pytest.fixture
def make(console):
    made = []

    def make(**options):
        made.append(Monitor(port=0, console=console(), **options))
        return made[-1]
    yield make
    for m in made:
        m.close()


def ask(m, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", m.port, timeout=5)
    c.request(method, path, body, headers)
    answer = c.getresponse()
    return answer.status, answer.read().decode()


def own(m):
    return {"Origin": f"http://127.0.0.1:{m.port}"}


def messages(m, n):
    c = http.client.HTTPConnection("127.0.0.1", m.port, timeout=5)
    c.request("GET", "/live")
    answer, out = c.getresponse(), []
    while len(out) < n:
        size, kind = struct.unpack("<IB", answer.read(5))
        out.append((kind, answer.read(size)))
        if len(out) == 1:
            yield out[0]                                  # the page is connected now
            continue
        yield out[-1]
    c.close()


class Run:
    """Stands in for the pipeline."""
    def __init__(self):
        import queue
        self.manual_requests, self.stopped, self.settings, self.repeated = queue.Queue(), False, [], 0
        self.voice, self.heard = SimpleNamespace(listener=None), []
        self.hear = self.heard.append

    def stop(self):
        self.stopped = True

    def configure(self, **settings):
        self.settings.append(settings)

    def repeat_instruction(self):
        self.repeated += 1


def test_a_restarted_monitor_is_back_on_its_port(console):
    """The open page keeps asking at the same address. A second monitor beside it still takes another one."""
    first = Monitor(port=0, console=console())
    assert ask(first, "GET", "/me")[0] == 200            # the server hangs up first, which leaves the port closing
    first.close()
    second = Monitor(port=first.port, console=console())
    third = Monitor(port=first.port, console=console(), share=True)
    try:
        assert second.port == first.port != third.port
    finally:
        second.close()
        third.close()


def test_only_the_machine_itself_gives_orders(make):
    m, run = make(), Run()
    m.attach(run)
    assert ask(m, "POST", "/confirm?step=2")[0] == 403                                              # no origin at all
    assert ask(m, "POST", "/confirm?step=2", Origin="http://evil.example")[0] == 403                # another web site
    assert ask(m, "POST", "/confirm?step=2", Origin="http://evil.example", Host="evil.example")[0] == 403      # its name points here
    assert run.manual_requests.empty()
    assert ask(m, "POST", "/confirm?step=2", **own(m))[0] == 200 and run.manual_requests.get_nowait() == 2
    assert ask(m, "POST", "/confirm?step=x", **own(m))[0] == 400
    assert ask(m, "GET", "/", Host="evil.example")[0] == 403 and ask(m, "GET", "/")[0] == 200


def test_a_shared_monitor_can_be_watched_but_not_controlled(make):
    m, run = make(share=True), Run()
    m.attach(run)
    lan = f"192.168.1.20:{m.port}"
    assert ask(m, "GET", "/", Host=lan)[0] == 200 and json.loads(ask(m, "GET", "/me", Host=lan)[1])["operator"] is False
    assert ask(m, "GET", "/live", Host="evil.example")[0] == 403                                    # by name: not even that
    for path in ("/quit", "/stop", "/settings", "/experiment", "/repeat", "/microphone?on=1", "/dictation"):
        assert ask(m, "POST", path, b"{}", Host=lan, Origin=f"http://{lan}")[0] == 403 and not run.stopped
    for path in ("/setup", "/runs", "/draft?step=x", "/log?name=a.txt", "/recording?name=a.mp4"):
        assert ask(m, "GET", path, Host=lan)[0] == 403 and ask(m, "GET", path)[0] != 403


def test_only_the_files_of_the_page_are_served(make):
    m = make()
    for path in ("/../main.py", "/monitor.py", "/%2e%2e/main.py", "/mesh/crew"):
        assert ask(m, "GET", path)[0] == 404
    page = ask(m, "GET", "/")[1]
    for name in ("monitor.css", "monitor.js", "scene.js", "timeline.js", "setup.js", "ui.js"):
        status, text = ask(m, "GET", f"/{name}")
        assert status == 200
        page += text
    assert "http://" not in page and "https://" not in page                                         # it works offline


def test_an_uploaded_video_becomes_the_next_source(make, tmp_path):
    m, run = make(), Run()
    m.attach(run)
    video = np.random.default_rng(0).integers(0, 255, 3_000_000, np.uint8).tobytes()
    assert ask(m, "POST", "/open?name=notes.txt", b"x", **own(m))[0] == 400
    assert ask(m, "POST", "/again", **own(m))[0] == 200
    assert ask(m, "POST", "/open?name=../../a%20b.mp4", video, **own(m))[0] == 200
    source = m.next_source()                              # the last of the two orders
    assert run.stopped and source.startswith(m._files.name) and source.endswith("a_b.mp4") and ".." not in source.split("/")
    with open(source, "rb") as f:
        assert f.read() == video


def test_the_page_gets_frames_and_state(make):
    m = make()
    m.begin("Sorting", STEPS, "clip.mp4")
    stream = messages(m, 3)
    kind, first = next(stream)
    assert kind == STATE and json.loads(first)["phase"] == "loading" and [s["name"] for s in json.loads(first)["steps"]] == ["Open the box", "Close the box"]
    m.frame(np.full((72, 128, 3), 90, np.uint8), 1.25)
    m.put_nowait(("step_skipped", 1))
    m.show(phase="live", rate=np.float32(12.5), t=3.25)
    kind, frame = next(stream)
    assert kind == FRAME and struct.unpack("<d", frame[:8]) == (1.25,) and cv2.imdecode(np.frombuffer(frame[8:], np.uint8), 1).shape == (72, 128, 3)
    state = json.loads(next(stream)[1])
    assert state["clock"] == 2                            # a camera's times start anywhere, the clock at 0
    assert state["phase"] == "live" and state["rate"] == 12.5 and state["events"][0]["kind"] == "step_skipped"


def test_the_mesh_for_the_graphics_card_is_whole():
    data = web.mesh_bytes()
    n, faces, k = np.frombuffer(data, "<u4", 3).tolist()
    assert k == 5                                         # what the page's shader takes
    pad = lambda size: size + -size % 4
    assert len(data) == 12 + 24 * n + 4 * k * n + 12 * faces + pad(k * n)
    at = 12 + 24 * n
    np.testing.assert_allclose(np.frombuffer(data, "<f4", k * n, at).reshape(n, k).sum(1), 1, atol=1e-3)
    assert np.frombuffer(data, "<u4", 3 * faces, at + 4 * k * n).max() == n - 1
    assert np.frombuffer(data, "u1", k * n, at + 4 * k * n + 12 * faces).max() < 24


def test_the_timeline_tells_what_fits_the_plan(make):
    m = make()
    m.begin("Sorting", [*STEPS, {"id": 3, "name": "Examine the red box", "action": 4}], None)
    pending = [{"id": i, "status": "PENDING"} for i in (1, 2, 3)]
    m.frame(np.zeros((9, 16, 3), np.uint8), 100.0)
    see = lambda t, step, sure=.9: m.show(t=100 + t, reading={"step": step, "sure": sure}, status={"steps": pending, "recovery": {"active": False}})
    for t in (.0, .5, 1.0):
        see(t, 1)
    see(1.5, 3)                                           # two steps early
    see(1.6, 1, sure=.3)                                  # not sure: not shown
    see(1.7, 0)                                           # idle
    see(4.0, 1)                                           # the same step after a gap is a new span
    assert m._state["readings"] == [[0, 1, 1, True], [1.5, 1.5, 3, False], [4, 4, 1, True]]
    assert [s["plan"] for s in m._state["steps"]] == [5, 5, 6]
    m.frame(np.zeros((9, 16, 3), np.uint8), 106.0)
    m.put_nowait(("step_complete", type("Step", (), {"step_id": 1})))
    m.show()
    assert m._state["done"] == {1: 6.0} and m._state["events"][-1]["clock"] == 6.0
    m.begin("Sorting", STEPS, None)                       # a new run starts empty
    assert not m._state["readings"] and not m._state["done"] and not m._state["events"]


# ── settings, experiments, past runs ─────────────────────────────────────

def test_settings_are_checked_kept_and_given_to_the_run(make, console, tmp_path):
    m, run = make(), Run()
    m.attach(run)
    post = lambda raw: ask(m, "POST", "/settings", json.dumps(raw), **own(m))
    for wrong in ({"voice": 1}, {"reminder_seconds": -1}, {"reminder_seconds": True}, {"stream_port": 0}, {"stream_port": 70000}, {"camera": "0"},
                  {"stream_host": "evil.example"}, {"stream_host": "0.0.0.0"}, {"stream_host": "1.2.3.4?x=1"}, {"stream_host": 16909060},
                  {"streaming": True}, {"other": 1}, []):
        assert post(wrong)[0] == 400, wrong
    assert ask(m, "POST", "/settings", "{", **own(m))[0] == 400 and ask(m, "POST", "/settings", b" " * 70000, **own(m))[0] == 400
    assert not (tmp_path / "settings.json").exists() and len(run.settings) == 1
    assert post({"streaming": True, "stream_host": "192.168.1.20", "voice": False})[0] == 200
    assert run.settings[-1]["stream_host"] == "192.168.1.20" and run.settings[-1]["voice"] is False and run.settings[-1]["recording"] is True
    assert console().settings()["streaming"] is True      # the next start
    assert console(streaming=False, voice=None).settings()["streaming"] is False                    # the command line goes first
    again = console(voice=True)
    again.change({"voice": False})
    assert again.settings()["voice"] is False             # until somebody changes it on the page


def test_a_broken_settings_file_does_not_stop_the_monitor(console, tmp_path, caplog):
    for text in ("{", '{"voice": "yes"}', "[]"):
        (tmp_path / "settings.json").write_text(text)
        assert console().settings()["voice"] is True and "ignored" in caplog.text
        caplog.clear()


def test_an_experiment_is_written_changed_and_never_overwritten(make, tmp_path):
    m = make()
    save = lambda **raw: ask(m, "POST", "/experiment", json.dumps(raw), **own(m))
    listed = lambda: {e["file"]: e for e in json.loads(ask(m, "GET", "/setup")[1])["experiments"]}
    lines = ["Pick up the red box", "Verify the seal", "Place the red box"]
    assert json.loads(ask(m, "GET", "/draft?step=Pick%20up%20the%20red%20box&step=Verify%20the%20seal")[1]) == [
        {"crew": False, "help": EXPERIMENT_STEPS[2]["help"]}, {"crew": True, "help": None}]
    assert ask(m, "GET", "/draft")[0] == 400
    for wrong in (dict(name="", steps=lines), dict(name="A", steps=[]), dict(name="A", steps=["x"] * 61), dict(name="A", steps=["a\nb"]),
                  dict(name="A", steps="Pick"), dict(name="A" * 81, steps=lines), dict(steps=lines)):
        assert save(**wrong)[0] == 400, wrong
    assert not list((tmp_path / "projects").iterdir())
    assert save(name="Seal check", steps=lines)[0] == 200
    assert [s["crew"] for s in listed()["seal-check"]["steps"]] == [False, True, False] and listed()["seal-check"]["editable"]
    assert save(name="Seal check", steps=lines[:1])[0] == 400 and len(listed()["seal-check"]["steps"]) == 3
    file = tmp_path / "projects" / "seal-check.json"
    raw = json.loads(file.read_text())
    raw["steps"][1]["voice_cue"], raw["voice"] = "Look at the seal.", {"enabled": False}
    file.write_text(json.dumps(raw))
    assert save(name="Seal check", steps=lines[1:], file="seal-check")[0] == 200
    raw = json.loads(file.read_text())
    assert [s["id"] for s in raw["steps"]] == [1, 2] and raw["steps"][0]["voice_cue"] == "Look at the seal." and raw["voice"] == {"enabled": False}
    assert [f.name for f in (tmp_path / "projects").iterdir()] == ["seal-check.json"]


def test_the_help_text_of_a_step_is_kept_changed_and_removed(make, tmp_path):
    m, lines = make(), ["Pick up the red box", "Verify the seal"]
    save = lambda **raw: ask(m, "POST", "/experiment", json.dumps({"name": "Seal check", "steps": lines, "file": "seal-check", **raw}), **own(m))
    helps = lambda: [s["help"] for e in json.loads(ask(m, "GET", "/setup")[1])["experiments"] if e["file"] == "seal-check" for s in e["steps"]]
    for wrong in (["one"], ["", "x" * 301], ["", "a\nb"], ["", 3], "help"):
        status, text = save(help=wrong)
        assert status == 400 and "help text" in text, wrong
    assert not list((tmp_path / "projects").iterdir())
    assert save(help=["", " It is on the left. "])[0] == 200 and helps() == ["", "It is on the left."]
    assert "help" not in json.loads((tmp_path / "projects" / "seal-check.json").read_text())["steps"][0]
    assert save()[0] == 200 and helps() == ["", "It is on the left."]                               # nothing said about help: it stays
    assert save(steps=lines[::-1], help=["It is on the right.", ""])[0] == 200 and helps() == ["It is on the right.", ""]
    assert save(help=["", ""])[0] == 200 and helps() == ["", ""]
    assert json.loads(ask(m, "GET", "/setup")[1])["experiments"][0]["steps"][0]["help"] == EXPERIMENT_STEPS[0]["help"]


def test_only_an_experiment_that_can_run_is_started(make, tmp_path):
    m, run, projects = make(), Run(), tmp_path / "projects"
    m.attach(run)
    (projects / "bad.json").write_text("{")
    (projects / "untrained.json").write_text(json.dumps(make_procedure("Untrained", "Lift", custom=True)))
    (projects / "good.json").write_text(json.dumps(make_procedure("Good", "Pick up the red box", voice=False)))
    (tmp_path / "outside.json").write_text((projects / "good.json").read_text())
    listed = {e["file"]: e["problem"] for e in m.console.experiments()}
    assert listed["bad"] and "untrained.pt" in listed["untrained"] and listed["good"] is (None if BAS_CHECKPOINT.is_file() else listed["good"])
    for wrong in ("bad", "untrained", "../outside", "nothing", "*"):
        assert ask(m, "POST", f"/camera?experiment={wrong}", **own(m))[0] == 400 and not run.stopped and m.project is None
    assert ask(m, "POST", "/camera?experiment=good", **own(m))[0] == 200 and run.stopped
    assert m.next_source() == "camera" and m.project.name == "Good"
    m.attach(run)
    assert run.settings[-1]["voice"] is False             # the experiment's own setting
    assert ask(m, "POST", "/again", **own(m))[0] == 200 and m.project.name == "Good"
    assert ask(m, "POST", "/camera?experiment=", **own(m))[0] == 200 and m.project is None


def test_a_run_can_be_stopped_and_its_instruction_repeated(make):
    m, run = make(), Run()
    assert ask(m, "POST", "/stop", **own(m))[0] == ask(m, "POST", "/repeat", **own(m))[0] == 400
    m.attach(run)
    assert ask(m, "POST", "/repeat", **own(m))[0] == 200 and run.repeated == 1
    assert ask(m, "POST", "/stop", **own(m))[0] == 200 and run.stopped and m._state["stopped"]
    m.begin("Sorting", STEPS, None)
    assert "stopped" not in m._state


def test_past_runs_are_read_from_their_logs(make, tmp_path):
    m, logs = make(), tmp_path / "logs"
    for source in ("clip.mp4", None):                     # a test or a simulation names no source
        log = ExperimentLogger(log_dir=str(logs), total_steps=2)
        log.log_experiment_start(source)
        log.log_recording("experiment_1.mp4")
        log.log_step_complete(1, "Open the box", .9, 2.)
        log.log_experiment_ended(1)
    log = ExperimentLogger(log_dir=str(logs), total_steps=1, project_name="Other")
    log.log_experiment_start("Camera 0")
    log.log_heard("what is next", "Now step 1. Lift.")
    log.log_step_complete(1, "Lift", .8, 1.)
    log.log_experiment_complete(3., 1, 0, recovery_events=1)
    text = log.txt_path.read_text()
    assert text.count("FINISHED") == 1 and text.endswith("=\n")
    with log.jsonl_path.open("a") as f:
        f.write('{"event": "aler')                        # the power went
    runs = {r["experiment"]: r for r in json.loads(ask(m, "GET", "/runs")[1])}
    assert len(runs) == 2 and runs["Other"]["outcome"] == "RECOVERED" and runs["Other"]["source"] == "Camera 0"
    assert [(a["words"], a["answer"]) for a in runs["Other"]["asked"]] == [("what is next", "Now step 1. Lift.")]
    run = runs["Red and yellow box sorting"]
    assert run["outcome"] == "INCOMPLETE" and run["total"] == 2 and [s["name"] for s in run["steps"]] == ["Open the box"] and run["recordings"] == []
    (tmp_path / "recordings" / "experiment_1.mp4").write_bytes(b"film")
    assert ["experiment_1.mp4"] in [r["recordings"] for r in m.console.runs()]
    assert ask(m, "GET", "/recording?name=experiment_1.mp4") == (200, "film")
    assert ask(m, "GET", f"/log?name={run['run']}.txt")[1].count("Step 01") == 1
    shutil.copy(tmp_path / "recordings" / "experiment_1.mp4", tmp_path / "x.mp4")
    for name in ("../x.mp4", "..%2Fx.mp4", "/etc/passwd", "none.mp4", ""):
        assert ask(m, "GET", f"/recording?name={name}")[0] == ask(m, "GET", f"/log?name={name}")[0] == 404


class Film:
    """A video of n frames, each holding its own number."""
    def __init__(self, n, fails_at=None):
        self.i, self.n, self.fails_at = -1, n, fails_at

    def read(self):
        self.i += 1
        if self.i == self.fails_at:
            raise OSError("the cable came out")
        return self.i < self.n, np.array([self.i])


def test_a_slow_analysis_loses_no_frame_of_the_video():
    stored, taken = [], []
    start = time.monotonic()
    play = Playback(Film(40), 100, lambda f, t: stored.append((int(f[0]), t)) or f)
    while (got := play.read()) is not None:
        taken.append(got[0])
        time.sleep(.05)
    play.stop()
    assert [i for i, _ in stored] == list(range(40)) and [t for _, t in stored] == [i / 100 for i in range(40)]
    assert .35 < time.monotonic() - start < 2 and taken == sorted(set(taken)) and 4 < len(taken) < 20


def test_every_frame_is_analysed_when_asked():
    taken, play = [], Playback(Film(15), 1000, lambda f, t: f, every=True)
    while (got := play.read()) is not None:
        taken.append(got[0])
        time.sleep(.003)
    assert taken == list(range(15))


def test_a_camera_that_fails_is_reported_and_stop_ends_the_playing():
    play = Playback(Film(9, fails_at=3), None, lambda f, t: f, every=True)
    with pytest.raises(OSError, match="cable"):
        while play.read() is not None:
            pass
    endless = Playback(Film(10 ** 9), 20, lambda f, t: f)
    endless.read()
    endless.stop()
    assert not any(t.name == "playback" for t in threading.enumerate())


# ── the microphone ───────────────────────────────────────────────────────

class Ears:
    """Stands in for pipeline/voice_input.py: no microphone. `hear` is what somebody says."""
    missing = None

    def __init__(self, hear, changed):
        self.hear, self._changed, self.state = hear, changed, voice_input.OFF

    def switch(self, on):
        if on and self.missing:
            raise ValueError(self.missing)
        self.state = {**voice_input.OFF, "on": on, "device": "Headset" if on else None}
        self._changed()

    def close(self):
        self.switch(False)


class Voice:
    def __init__(self, enabled):
        self.enabled, self.closed, self.listener = enabled, False, None

    def switch(self, enabled):
        self.enabled = enabled

    def speak(self, text):
        spoken.append(text)

    def close(self, timeout=15):
        self.closed = True


spoken = []


@pytest.fixture
def talking(monkeypatch, make):
    """A monitor, what its pages know, and what it has said between runs."""
    spoken.clear()
    monkeypatch.setattr(web, "Listener", Ears)
    monkeypatch.setattr(web, "VoiceAlertSystem", Voice)
    m = make()
    m.show(phase="ended")
    m.shown = lambda: json.loads(m._state_bytes())
    m.post = lambda path, raw=None: ask(m, "POST", path, None if raw is None else json.dumps(raw), **own(m))
    return m


def test_the_microphone_is_off_until_somebody_turns_it_on(talking):
    m, setup = talking, lambda: json.loads(ask(talking, "GET", "/setup")[1])
    assert m.shown()["mic"] == {"on": False, "ready": False, "problem": None, "speaking": False} and m.shown()["dictation"] is None
    assert setup()["machine"]["microphone"] is None
    assert m.post("/microphone")[0] == m.post("/microphone?on=yes")[0] == 400 and not m.listener.state["on"]
    assert m.post("/microphone?on=1")[0] == 200 and m.shown()["mic"]["ready"]
    assert setup()["machine"]["microphone"] == "Headset" and b"Headset" not in m._state_bytes()     # often a name of its owner
    m.begin("Sorting", STEPS, None)
    assert m.shown()["mic"]["on"]                           # the next run does not change that
    assert m.post("/microphone?on=0")[0] == 200 and not m.shown()["mic"]["on"]
    m.listener.missing = "Speech recognition is not installed."
    assert m.post("/microphone?on=1") == (400, "Speech recognition is not installed.")
    assert "microphone" not in setup()["settings"]          # and it is not remembered


def test_the_run_gets_the_microphone_and_what_is_said(talking):
    m, run = talking, Run()
    m.post("/microphone?on=1")
    m.attach(run)
    m.listener.hear("Can you help me?")
    assert run.voice.listener is m.listener and run.heard == ["Can you help me?"] and not spoken


def test_between_runs_a_question_is_answered_too(talking):
    m = talking
    m.post("/microphone?on=1")
    m.listener.hear("Can you help me?")                     # said to somebody else
    assert not spoken and not m.shown().get("events")
    m.show(phase="loading")
    m.listener.hear("Monitor, what is next?")
    assert spoken == ["The experiment is still being loaded."]
    m.show(phase="ended")
    m.listener.hear("Monitor.")
    m.listener.hear("What is next?")
    assert spoken[1:] == ["No experiment is running."]
    assert m._voice.enabled and m._voice.listener is m.listener                                  # which is deaf while it speaks
    m.post("/settings", {"voice": False})
    m.listener.hear("Monitor, what is next?")
    assert not m._voice.enabled
    event = m.shown()["events"][-2]
    assert event["kind"] == "heard" and event["what"] == {"words": "What is next?", "answer": "No experiment is running."}
    voice, run = m._voice, Run()
    m.attach(run)                                           # a run has its own voice
    assert voice.closed and m._voice is None


def test_an_experiment_is_spoken_and_saved(talking, tmp_path):
    m = talking
    assert m.post("/dictation", {"name": "Seal check", "steps": ["Open the main box"], "help": [""]})[0] == 200
    assert m.shown()["mic"]["on"] and [s["name"] for s in m.shown()["dictation"]["steps"]] == ["Open the main box"]
    assert spoken == ["Say one step after the other."]
    m.listener.hear("Step two.")                            # and after a pause
    assert "" not in spoken and m.shown()["dictation"]["heard"] == "Step two."
    m.listener.hear("Verify the seal.")
    assert spoken[-1] == "Step 2. Verify the seal. The crew confirms it." == m.shown()["dictation"]["answer"]
    m.listener.hear("Save.")
    assert spoken[-1] == "Seal check is saved. It has 2 steps." and m.shown()["dictation"] is None
    assert [s["name"] for s in json.loads((tmp_path / "projects" / "seal-check.json").read_text())["steps"]] == ["Open the main box", "Verify the seal"]
    assert not m.shown()["mic"]["on"]                       # it was off before
    assert m.shown()["saved"]["name"] == "Seal check"


def test_speaking_can_be_ended_on_the_page_and_leaves_the_microphone_as_it_was(talking, tmp_path):
    m = talking
    m.post("/microphone?on=1")
    m.post("/dictation", {})
    m.listener.hear("Verify the seal.")
    assert m.post("/dictation?end=1")[0] == 200
    assert m.shown()["dictation"] is None and m.shown()["mic"]["on"] and not (tmp_path / "projects" / "seal-check.json").exists()
    assert m.post("/dictation?end=1")[0] == 200             # twice does no harm
    m.post("/dictation", {})
    assert m.post("/microphone?on=0")[0] == 200 and m.shown()["dictation"] is None                # nobody listens any more
    assert m.post("/dictation", {"steps": [3]})[0] == 400 and not m.shown()["mic"]["on"]


def test_speaking_an_experiment_ends_the_running_one_first(talking, monkeypatch):
    """The page has asked whether it may. What cannot work must not stop anything."""
    m, run = talking, Run()
    m.attach(run)
    monkeypatch.setattr(Ears, "missing", "Speech recognition is not installed.")
    assert m.post("/dictation", {}) == (400, "Speech recognition is not installed.") and not run.stopped
    monkeypatch.setattr(Ears, "missing", None)
    assert m.post("/dictation", {"steps": [3]})[0] == 400 and not run.stopped and not m.shown()["mic"]["on"]
    run.stop = lambda: threading.Timer(.3, m.attach, [None]).start()                              # it takes a moment
    began = time.monotonic()
    assert m.post("/dictation", {})[0] == 200 and time.monotonic() - began > .3 and m.shown()["dictation"]
    phases, switch = [], m.listener.switch
    m.listener.switch = lambda on: (phases.append(m.shown()["phase"]), switch(on))
    m.begin("Sorting", STEPS, None)                         # the next run ends the speaking
    assert m.shown()["dictation"] is None and not m.shown()["mic"]["on"]
    assert phases == ["loading"]                            # so no page can begin again before it starts
    assert m.post("/dictation", {}) == (400, "An experiment is being loaded. Try again in a moment.")


@pytest.mark.parametrize("was_on", [False, True])
@pytest.mark.parametrize("meanwhile, told, stays", [
    (lambda m: m.begin("Sorting", STEPS, None), "An experiment is being loaded. Try again in a moment.", True),
    (lambda m: m.post("/microphone?on=0"), "The microphone was turned off.", False)])
def test_nobody_speaks_an_experiment_when_another_starts_or_the_microphone_goes_off_meanwhile(talking, meanwhile, told, stays, was_on):
    m, run = talking, Run()
    m.post(f"/microphone?on={int(was_on)}")
    m.attach(run)
    run.stop = lambda: threading.Timer(.1, lambda: (meanwhile(m), m.attach(None))).start()
    assert m.post("/dictation", {}) == (400, told)
    assert m.shown()["dictation"] is None and m.shown()["mic"]["on"] == (was_on and stays) and not spoken


def test_two_pages_that_start_at_once_leave_the_microphone_off(talking):
    m, run = talking, Run()
    m.attach(run)
    run.stop = lambda: threading.Timer(.3, m.attach, [None]).start()
    with ThreadPoolExecutor(2) as pages:
        assert [status for status, _ in pages.map(lambda _: m.post("/dictation", {}), range(2))] == [200, 200]
    m.post("/dictation?end=1")
    assert not m.shown()["mic"]["on"]


def test_what_is_dictated_is_not_sent_to_other_machines(talking):
    elsewhere = talking.watch(own=False)
    talking.post("/dictation", {"name": "Seal check"})
    talking.listener.hear("Verify the seal.")
    assert talking.shown()["dictation"]["steps"]
    talking.listener.hear("Save.")
    talking.show()
    assert talking.shown()["saved"]["name"] == "Seal check"
    states = [json.loads(message[5:]) for viewer in (elsewhere, talking.watch(own=False)) for message in viewer.waiting if message[4] == STATE]
    assert len(states) > 1 and not any(state["dictation"] or state["saved"] for state in states)


def test_a_run_that_does_not_end_is_told_and_the_microphone_is_off_again(talking, monkeypatch):
    m, run = talking, Run()
    monkeypatch.setattr(web, "ENDS_S", .2)
    m.attach(run)
    status, text = m.post("/dictation", {})
    assert status == 400 and "has not ended yet" in text and m.shown()["dictation"] is None and not m.shown()["mic"]["on"]
