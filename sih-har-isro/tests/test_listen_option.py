"""Starting the program with --listen, and fetching the speech model."""
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import runpy
import sys
import threading
from types import SimpleNamespace

import pytest

from config.procedure import make_procedure
from config.project import BAS_CHECKPOINT
from pipeline import voice_input
from tools import fetch_speech_model


class Ears:
    def __init__(self, hear, changed=lambda: None):
        self.hear, self.state = hear, voice_input.OFF

    def switch(self, on):
        self.state = {**self.state, "on": on}


@pytest.fixture
def start(monkeypatch):
    """Runs main.py with these options up to the pipeline, and returns that."""
    began = []

    class Run:
        def __init__(self, **options):
            self.voice = SimpleNamespace(listener=None)

        def hear(self, sentence):
            pass

        def run(self):
            began.append(self)

    monkeypatch.setattr("pipeline.har_pipeline.HARPipeline", Run)
    monkeypatch.setattr(voice_input, "Listener", Ears)
    monkeypatch.setattr(voice_input, "missing", lambda: None)

    def start(*options):
        monkeypatch.setattr(sys, "argv", ["main.py", "--headless", *map(str, options)])
        runpy.run_path(str(voice_input.ROOT / "main.py"), run_name="__main__")
        return began.pop()
    return start


def test_the_crew_can_talk_to_a_run_without_a_page(start):
    run = start("--listen")
    assert run.voice.listener.state["on"] and run.voice.listener.hear == run.hear
    assert start().voice.listener is None                 # nobody listens unasked


def test_what_is_missing_is_said_before_anything_starts(start, monkeypatch, capsys):
    monkeypatch.setattr(voice_input, "missing", lambda: "Speech recognition is not installed.")
    with pytest.raises(SystemExit):
        start("--listen")
    assert "Speech recognition is not installed." in capsys.readouterr().err


@pytest.mark.skipif(not BAS_CHECKPOINT.is_file(), reason="needs the model of the steps")
def test_steps_of_the_crew_need_a_page_or_a_microphone(start, tmp_path, capsys):
    (tmp_path / "seal.json").write_text(json.dumps(make_procedure("Seal", "Verify the seal")))
    with pytest.raises(SystemExit):
        start("--project", tmp_path / "seal.json")
    assert "--listen" in capsys.readouterr().err
    assert start("--project", tmp_path / "seal.json", "--listen").voice.listener.state["on"]


class Download(SimpleHTTPRequestHandler):
    """Refuses the name that Python gives itself, as the real server does."""

    def do_GET(self):
        if self.headers["User-Agent"].startswith("Python"):
            self.send_error(403)
        else:
            super().do_GET()


@pytest.fixture
def source(tmp_path):
    """A folder and the address it is served at."""
    (tmp_path / "source").mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Download, directory=tmp_path / "source"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield tmp_path / "source", f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


def test_the_model_is_fetched_once_and_nothing_else_is_kept(source, tmp_path, monkeypatch):
    (source, address), target = source, tmp_path / "speech" / "small"
    files = {"tokenizer.bin": b"words", "encoder.ort": b"sound"}
    for name, content in files.items():
        (source / name).write_bytes(content)
    monkeypatch.setattr(fetch_speech_model, "SOURCE", address)
    monkeypatch.setattr(fetch_speech_model, "MODEL", target)
    monkeypatch.setattr(fetch_speech_model, "FILES", {name: sha256(content).hexdigest() for name, content in files.items()})
    fetch_speech_model.main()
    assert {p.name: p.read_bytes() for p in target.iterdir()} == files
    (target / "tokenizer.bin").write_bytes(b"half")         # it broke off
    (source / "encoder.ort").unlink()                       # what is there already is not fetched again
    fetch_speech_model.main()
    assert (target / "tokenizer.bin").read_bytes() == b"words"
    (target / "encoder.ort").unlink()
    (source / "encoder.ort").write_bytes(b"something else")
    with pytest.raises(SystemExit, match="encoder.ort"):
        fetch_speech_model.main()
    assert [p.name for p in target.iterdir()] == ["tokenizer.bin"]
    (source / "encoder.ort").unlink()
    with pytest.raises(SystemExit, match="encoder.ort could not be downloaded: HTTP Error 404"):
        fetch_speech_model.main()
    (source / "encoder.ort").write_bytes(files["encoder.ort"])
    write = Path.write_bytes

    def full(path, content):
        write(path, content[:2])
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Path, "write_bytes", full)
    with pytest.raises(SystemExit, match="encoder.ort could not be saved: .*No space left"):
        fetch_speech_model.main()
    assert [p.name for p in target.iterdir()] == ["tokenizer.bin"]            # half an encoder would count as a model that is there


def test_the_file_that_shows_the_model_is_there_comes_last():
    assert list(fetch_speech_model.FILES)[-1] == "encoder.ort"
