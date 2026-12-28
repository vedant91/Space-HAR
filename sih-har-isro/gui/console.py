"""
What an operator sets up on the monitor page: settings, experiments, and the record of past runs.

Settings changed on the page are kept in console_settings.json beside main.py. A command-line option goes before them
until somebody changes that setting on the page. What nobody has set comes from the experiment, then from
config/experiment_config.py.
"""
from __future__ import annotations

from ipaddress import IPv4Address
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading

from config import experiment_config as config
from config.experiment_config import EXPERIMENT_STEPS
from config.procedure import make_procedure
from config.project import load_project

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
BUILT_IN = "Red and yellow box sorting"
NUMBERS = {"reminder_seconds": (0, 3600, "Reminders: enter 0 to 3600 seconds."),
           "stream_port": (1, 65535, "Stream port: enter 1 to 65535."),
           "camera": (0, 63, "Camera number: enter 0 to 63.")}
SWITCHES = ("voice", "recording", "streaming")
HOLDS = ("step_skipped", "out_of_sequence")


def check_address(text):
    """The receiver of the video. It becomes part of an ffmpeg address, so nothing but a plain IPv4 address will do."""
    try:
        address = IPv4Address(text if isinstance(text, str) else "")
    except ValueError:
        address = None
    if address is None or address.is_unspecified:
        raise ValueError("Stream address: enter the receiver's IPv4 address, for example 192.168.1.20.")


def check_settings(raw):
    """ValueError says what the operator has to change."""
    if not isinstance(raw, dict) or not raw.keys() <= {*NUMBERS, *SWITCHES, "stream_host"}:
        raise ValueError("Unknown setting.")
    for name in SWITCHES:
        if name in raw and type(raw[name]) is not bool:
            raise ValueError(f"{name.capitalize()} is either on or off.")
    for name, (low, high, message) in NUMBERS.items():
        if name in raw and (type(raw[name]) is not int or not low <= raw[name] <= high):
            raise ValueError(message)
    if raw.get("stream_host", "") != "":
        check_address(raw["stream_host"])


class Console:
    def __init__(self, given=None, file=ROOT / "console_settings.json", projects=ROOT / "projects",
                 logs=config.LOG_DIR, recordings=config.LOCAL_RECORDING_DIR):
        """given: settings from the command line, None where there was no option."""
        self.file, self.projects, self.logs, self.recordings = map(Path, (file, projects, logs, recordings))
        self._given, self._saved, self._lock = {k: v for k, v in (given or {}).items() if v is not None}, {}, threading.Lock()
        try:
            saved = json.loads(self.file.read_text(encoding="utf-8"))
            check_settings(saved)
            self._saved = saved
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.warning("The settings in %s are ignored: %s", self.file, exc)

    # ── settings ─────────────────────────────────────────────────────────

    def settings(self, project=None):
        """What applies now, for this experiment."""
        own = {} if project is None else {"voice": project.voice_enabled, "reminder_seconds": project.reminder_seconds}
        host = "" if config.STREAM_HOST == "0.0.0.0" else config.STREAM_HOST
        return {"voice": config.VOICE_ENABLED, "reminder_seconds": config.VOICE_REMINDER_INTERVAL_SEC, "recording": True,
                "streaming": config.ENABLE_STREAMING, "stream_host": host, "stream_port": config.STREAM_PORT, "camera": 0,
                **own, **self._saved, **self._given}

    def change(self, raw):
        check_settings(raw)
        with self._lock:
            after = {**self.settings(), **raw}
            if after["streaming"] and raw.keys() & {"streaming", "stream_host"}:
                check_address(after["stream_host"])
            saved = {**self._saved, **raw}
            self._write(self.file, saved)
            self._saved, self._given = saved, {k: v for k, v in self._given.items() if k not in raw}

    @staticmethod
    def _write(path, data, check=lambda path: None):
        """All or nothing: whoever reads the file never meets half of it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_name(f".{path.name}.new")
        try:
            draft.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            check(draft)
            os.replace(draft, path)
        finally:
            draft.unlink(missing_ok=True)

    # ── experiments ──────────────────────────────────────────────────────

    def experiments(self):
        """All that can be chosen. `file` names it, "" is the built-in one. `problem` says why it cannot start."""
        listed = [{"file": "", "name": BUILT_IN, "problem": None, "editable": False,
                   "steps": [{"name": s["name"], "crew": False, "help": s["help"]} for s in EXPERIMENT_STEPS]}]
        for path in sorted(self.projects.glob("*.json")):
            try:
                project = load_project(path)
            except ValueError as exc:
                listed.append({"file": path.stem, "name": path.stem, "problem": str(exc.__cause__ or exc), "editable": False, "steps": []})
                continue
            listed.append({"file": path.stem, "name": project.name, "problem": self._missing(project), "editable": project.library == "bas",
                           "steps": [{"name": s["name"], "crew": bool(s.get("manual")), "help": s.get("help", "")} for s in project.steps]})
        return listed

    @staticmethod
    def _missing(project):
        return None if project.checkpoint.is_file() else f"Its trained model {project.checkpoint.name} is not on this machine."

    def project(self, file):
        """The Project to run, None for the built-in experiment."""
        if file == "":
            return None
        path = self.projects / f"{file}.json"
        if path not in self.projects.glob("*.json"):      # a name from this folder, not a path
            raise ValueError("There is no such experiment.")
        project = load_project(path)
        if self._missing(project):
            raise ValueError(self._missing(project))
        return project

    @staticmethod
    def draft(name, lines, helps=None):
        """The experiment these lines make. Every step is confirmed by the camera or, with action "manual", by the crew.
        helps: what the crew hears on asking for help, one text for each step, "" for none."""
        if not (isinstance(name, str) and len(name) <= 80 and name.isprintable()):
            raise ValueError("Give the experiment a name of at most 80 characters.")
        if not (isinstance(lines, list) and 0 < len(lines) <= 60):
            raise ValueError("An experiment has 1 to 60 steps.")
        if not all(isinstance(s, str) and s.strip() and len(s) <= 160 and s.isprintable() for s in lines):
            raise ValueError("Every step needs a text of at most 160 characters.")
        helps = [""] * len(lines) if helps is None else helps
        if not (isinstance(helps, list) and len(helps) == len(lines) and all(isinstance(h, str) and len(h) <= 300 and h.isprintable() for h in helps)):
            raise ValueError("A help text has at most 300 characters.")
        project = make_procedure(name, "\n".join(lines))
        for step, text in zip(project["steps"], helps):
            if text.strip():
                step["help"] = text.strip()
        return project

    def save(self, raw):
        """raw: name, steps and their help (texts) and, for a changed experiment, the file it came from. A new name makes a
        new experiment."""
        if not isinstance(raw, dict):
            raise ValueError("Unknown request.")
        project = self.draft(raw.get("name"), raw.get("steps"), raw.get("help"))
        path = self.projects / f"{project['id']}.json"
        with self._lock:
            if path.exists():
                if raw.get("file") != path.stem:
                    raise ValueError("There is an experiment with this name already. Choose another name, or edit that one.")
                if load_project(path).library != "bas":
                    raise ValueError("This experiment uses its own model and cannot be edited here.")
                old = json.loads(path.read_text(encoding="utf-8"))
                # keep what only the file can say, such as a voice cue
                known = {s["name"]: {k: v for k, v in s.items() if k != "help" or "help" not in raw} for s in old["steps"]}
                project = {**old, **project, "voice": old.get("voice", project["voice"]),
                           "steps": [{**known.get(s["name"], {}), **s} for s in project["steps"]]}
            self._write(path, project, load_project)

    # ── past runs ────────────────────────────────────────────────────────

    def runs(self, limit=100):
        """The newest runs of this monitor, from their logs. Those of tests and simulations name no source and are left out."""
        found = []
        for path in sorted(self.logs.glob("*.jsonl"), reverse=True):
            with path.open(encoding="utf-8") as log:
                first = log.readline()
                if '"source"' not in first:
                    continue
                run = self._run(path.stem, [first, *log])
            if run:
                found.append(run)
            if len(found) == limit:
                break
        return found

    def _run(self, name, lines):
        events = []
        for line in lines:
            try:
                events.append(json.loads(line))
            except ValueError:                            # the last line of a machine that lost power
                logger.warning("%s holds an unreadable line.", name)
        if not events or events[0].get("event") != "experiment_start":
            return None
        start, of = events[0], lambda *kinds: [e for e in events if e["event"] in kinds]
        clock = lambda e: sum(float(v) * k for v, k in zip(e["timestamp"].split(":"), (3600, 60, 1))) - begun
        begun = 0.
        begun = clock(start)
        end = of("experiment_complete", "experiment_ended")
        return {
            "run": name, "began": start["wall_time"], "experiment": start.get("project") or BUILT_IN, "source": start["source"],
            "total": start["total_steps"], "seconds": clock(events[-1]), "outcome": end[0]["outcome"] if end else None,
            "steps": [{"id": e["step_id"], "name": e["step_name"], "at": clock(e), "status": e["status"], "sure": e["confidence"]}
                      for e in of("step_complete")],
            "holds": [{"at": clock(e), "kind": e["event"], "expected": e["expected_step_id"], "observed": e["observed_step_id"]}
                      for e in of(*HOLDS)],
            "alerts": [{"at": clock(e), "text": e["message"]} for e in of("alert")],
            "asked": [{"at": clock(e), "words": e["words"], "answer": e["answer"]} for e in of("crew_voice")],
            "recordings": [e["file"] for e in of("recording") if (self.recordings / Path(e["file"]).name).is_file()]}

    def download(self, kind, name):
        """The file behind a link on the page, or None. Only names as this program gives them, so never a path."""
        folder, pattern = {"log": (self.logs, r"[\w-]+\.(txt|jsonl)"), "recording": (self.recordings, r"[\w-]+\.mp4")}[kind]
        path = folder / name
        return path if re.fullmatch(pattern, name) and path.is_file() else None

    def machine(self):
        """What the settings page says about this machine."""
        return {"free": shutil.disk_usage(ROOT).free, "ffmpeg": shutil.which("ffmpeg") is not None,
                "logs": str(self.logs.resolve()), "recordings": str(self.recordings.resolve())}
