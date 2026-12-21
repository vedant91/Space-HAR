import csv
from pathlib import Path

import cv2
import pytest

from tools.extract_real_frames import extract

VIDEO = Path(__file__).resolve().parents[1] / "examples/tagged-transfer.mp4"


def test_sample_and_preserve_take(tmp_path):
    result = extract(VIDEO, tmp_path, .33)
    folder = Path(result["out_dir"])
    with (folder / "frames.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert result["frames_read"] == 198
    assert result["frames_written"] == len(rows) == 30
    assert [int(r["frame"]) for r in rows[:5]] == [0, 7, 13, 20, 26]
    assert float(rows[-1]["seconds"]) == 191 / 20
    assert all(cv2.imread(str(folder / r["image"])) is not None for r in rows)
    with pytest.raises(FileExistsError):
        extract(VIDEO, tmp_path, 1)


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf")])
def test_reject_invalid_interval(tmp_path, interval):
    with pytest.raises(ValueError):
        extract(VIDEO, tmp_path, interval)
    assert not list(tmp_path.iterdir())


def test_report_write_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError, match="Could not write"):
        extract(VIDEO, tmp_path, 1)
