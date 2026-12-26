"""A .pt file from someone else must not run code when this app loads it."""
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"


class Payload:
    """Pickles as a call to open(marker, "w"): the marker appears only if a loader runs it."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return open, (self.marker, "w")


@pytest.fixture
def booby_trap(tmp_path):
    marker = tmp_path / "code_ran"
    path = tmp_path / "theirs.pt"
    torch.save({"model": Payload(marker)}, path)
    return path, marker


@pytest.mark.parametrize("loader", ["load_checkpoint", "load_yolo_checkpoint"])
def test_a_shared_loader_runs_no_pickled_code(loader, booby_trap):
    from pipeline import checkpoint
    path, marker = booby_trap
    with pytest.raises((pickle.UnpicklingError, TypeError)):
        getattr(checkpoint, loader)(path)
    assert not marker.exists()


def test_yolo_runs_no_pickled_code(booby_trap):
    """Importing `pipeline` turns on Ultralytics' restricted loader for every YOLO() call. A fresh
    process, because Ultralytics reads that switch once, when it is first imported."""
    path, marker = booby_trap
    env = {k: v for k, v in os.environ.items() if k != "ULTRALYTICS_SAFE_LOAD"}
    run = subprocess.run(
        [sys.executable, "-c", "import sys, pipeline; from ultralytics import YOLO; YOLO(sys.argv[1])", str(path)],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert not marker.exists()
    assert run.returncode != 0, run.stderr
    assert "TypeError" in run.stderr, run.stderr


def test_no_script_can_load_unrestricted():
    """No unrestricted torch.load, and `pipeline` comes before Ultralytics wherever that is used."""
    skip = {"tests", "third_party", ".venv", "runs", "dataset"}
    folders = (d for d in REPO.iterdir() if d.is_dir() and d.name not in skip)
    for source in [*REPO.glob("*.py"), *(p for d in folders for p in d.rglob("*.py"))]:
        text, name = source.read_text(encoding="utf-8"), source.relative_to(REPO)
        assert not re.search(r"weights_only\s*=\s*False", text), f"{name}: use pipeline.checkpoint"
        first = re.search(r"^\s*(from|import) ultralytics", text, re.M)
        if first and name.parts[0] != "pipeline":
            assert re.search(r"^\s*(from|import) pipeline\b", text[:first.start()], re.M), \
                f"{name}: import pipeline before ultralytics"


def test_numpy_numbers_in_a_checkpoint_load(tmp_path):
    from pipeline.checkpoint import load_checkpoint
    torch.save({"val_acc": np.float64(0.5), "idx_to_label": {0: np.int64(7)}}, tmp_path / "m.pt")
    assert load_checkpoint(tmp_path / "m.pt") == {"val_acc": 0.5, "idx_to_label": {0: 7}}


@pytest.mark.parametrize("path", sorted(MODELS.rglob("*.pt")), ids=lambda p: p.relative_to(MODELS).as_posix())
def test_every_shipped_checkpoint_loads(path):
    if path.stat().st_size < 1024:
        pytest.skip("Git LFS pointer: the file is not downloaded")
    from pipeline.checkpoint import load_checkpoint, load_yolo_checkpoint
    load = load_yolo_checkpoint if path.name.startswith("yolo") else load_checkpoint
    assert load(path)
