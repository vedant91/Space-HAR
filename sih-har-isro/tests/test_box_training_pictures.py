"""The box finder's own training pictures and the weight mixing (tools/export_clip_boxes.py, train/train_twin_boxes.py)."""
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from export_clip_boxes import BOXES, boxes_at, paste  # noqa: E402
from train.train_twin_boxes import mix  # noqa: E402


def test_hand_read_boxes_lie_in_the_picture_and_move_between_the_moments_given():
    for clip in BOXES:
        for t in np.arange(0, 10, 0.25):
            for x0, y0, x1, y1 in boxes_at(clip, t).values():
                assert 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 720, (clip, t)
    a, b, c = (boxes_at("cabin", t)["red_box"][0] for t in (4.4, 4.75, 5.1))
    assert a > b > c


def test_a_pasted_payload_is_where_its_boxes_say():
    image = np.zeros((720, 1280, 3), np.uint8)
    boxes = {"main_box": (400, 300, 800, 600), "red_box": (450, 350, 600, 500)}
    image[300:600, 400:800] = 90
    image[350:500, 450:600] = (0, 0, 200)
    for seed in range(20):
        cabin = np.zeros((720, 1280, 3), np.uint8)
        out, moved = paste(cabin, image, boxes, random.Random(seed))
        assert not cabin.any()                                                    # the footage itself stays as it is
        red = np.argwhere((out[..., 2] > 60) & (out[..., 0] < 20))
        x0, y0, x1, y1 = moved["red_box"]
        assert np.allclose(red.min(0)[::-1], (x0, y0), atol=3) and np.allclose(red.max(0)[::-1], (x1, y1), atol=3)


def test_mixed_weights_lie_between_the_two(tmp_path):
    def file(name, value, **more):
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1), torch.nn.BatchNorm2d(1))
        for p in model.parameters():
            torch.nn.init.constant_(p, value)
        torch.save({"model": model, "ema": None, **more}, tmp_path / name)
        return tmp_path / name
    mix(file("old.pt", 1.0), file("new.pt", 2.0, epoch=-1), 0.75, tmp_path / "mixed.pt")
    got = torch.load(tmp_path / "mixed.pt", weights_only=False)
    assert got["epoch"] == -1 and all(torch.allclose(p, torch.tensor(1.75, dtype=p.dtype)) for p in got["model"].parameters())
