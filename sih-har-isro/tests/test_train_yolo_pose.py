"""The parts of train/train_yolo_pose.py that differ from Ultralytics' own pose training."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from ultralytics.utils.instance import Instances
from ultralytics.utils.loss import KeypointLoss
from train.train_yolo_pose import JointLoss, Roll, blend, epoch_list


def loss_of(flags, shift=(), logit=0.):
    """Loss for one person whose joints lie on the truth, except those in `shift`, which are 40 px off."""
    truth = torch.zeros(1, 1, 17, 3)
    truth[..., :2] = torch.linspace(100, 200, 17)[:, None]
    truth[..., 2] = torch.tensor(flags, dtype=torch.float)
    found = truth.clone()
    found[..., 2] = logit
    found[0, 0, list(shift), :2] += 40
    me = SimpleNamespace(keypoint_loss=KeypointLoss(torch.ones(17) / 17), rle_loss=None)
    return JointLoss.calculate_keypoints_loss(me, torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1, dtype=torch.long),
                                              truth, torch.ones(1, 1), torch.tensor([[[90., 90., 210., 210.]]]), found)


def test_unsure_joints_teach_nothing_and_hidden_ones_only_their_place():
    seen = [2] * 17
    assert loss_of(seen, shift=[9])[0] > loss_of(seen)[0]
    for flag, taught in ((0, False), (1, True), (3, False)):
        flags = seen[:9] + [flag] + seen[10:]
        assert (loss_of(flags, shift=[9])[0] > loss_of(flags)[0]) == taught, flag
    sure = [loss_of(seen[:9] + [flag] + seen[10:], logit=6.)[1].item() for flag in (2, 3, 1, 0)]
    assert sure[0] < .01 and sure[1] < .01                # "seen" is right for 2, and not judged for 3
    assert sure[2] > .3 and sure[3] > .3                  # and wrong for a joint nobody can see


def test_the_box_is_drawn_around_the_turned_person():
    joints = np.zeros((1, 17, 3), np.float32)
    joints[0, :, 0], joints[0, :, 1], joints[0, :, 2] = 320, np.linspace(220, 420, 17), 2      # upright, thin
    people = Instances(np.array([[296., 196., 344., 444.]], np.float32), np.zeros((0, 1000, 2), np.float32), joints, bbox_format="xyxy", normalized=False)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    turn = np.array([[c, -s, 320 - 320 * c + 320 * s], [s, c, 320 - 320 * s - 320 * c], [0, 0, 1]])
    roll = Roll(degrees=20, translate=0, scale=0)
    out = roll.apply_instances({"instances": people, "cls": np.zeros((1, 1))}, {"M": turn, "scale": 1., "size": (640, 640), "orig_shape": (640, 640)})
    x0, y0, x1, y1 = out["instances"].bboxes[0]
    on = out["instances"].keypoints[0, :, :2]
    assert (on >= (x0, y0)).all() and (on <= (x1, y1)).all()
    assert x1 - x0 == pytest.approx(200 * c * 1.24, abs=3) and y1 - y0 == pytest.approx(200 * c * 1.24, abs=3)


def test_every_source_has_its_share_of_an_epoch(tmp_path):
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    for name, n in (("clip_a", 40), ("clip_b", 10), ("render-x-take_1-front", 30), ("synthetic", 50)):
        for i in range(n):
            (tmp_path / "images" / "train" / f"{name}_{i:05d}.jpg").touch()
    for i in range(3):
        (tmp_path / "empty" / f"e_{i}.jpg").touch()
    names = [f.name for f in epoch_list(tmp_path, 1000)]
    count = lambda start: sum(n.startswith(start) for n in names)
    assert count("render") == 270 and count("synthetic") == 250 and count("e_") == 80
    assert count("clip_a") == pytest.approx(2 * count("clip_b"), abs=2)      # four times as long, twice the share


def test_a_blend_lies_between_start_and_result(tmp_path):
    a, b = torch.nn.BatchNorm1d(2), torch.nn.BatchNorm1d(2)
    b.weight.data[:], b.num_batches_tracked[...] = 3, 7
    torch.save({"model": a, "ema": None}, tmp_path / "a.pt")
    torch.save({"model": a, "ema": b}, tmp_path / "b.pt")                    # a running average wins over the last step
    blend(tmp_path / "a.pt", tmp_path / "b.pt", .25, tmp_path / "c.pt")
    c = torch.load(tmp_path / "c.pt", weights_only=False)["model"]
    assert c.weight.tolist() == [1.5, 1.5] and c.weight.dtype == torch.half and c.num_batches_tracked == 0
