"""What the step classifier is trained on besides the takes as rendered: the same acts from
other cameras. Without them it learned "yellow box in sight = step 6 to 8", because the
rendered camera cannot see into the case, and said step 8 all the way through footage whose camera can."""
import json

import numpy as np
import pytest
import torch

from pipeline.features import ABSENT
from tests.conftest import import_tool
from pipeline.step_reader import StepReader
from train.train_lstm import SWAP_SIDES, HARLSTMClassifier, SkeletonSequenceDataset, exchange_colours, other_views, read_arms_and_boxes_only

BOX = 132            # red x, y, seen, yellow x, y, seen, main x, y, seen, left and right hand to the nearest box


def _windows(n=400, t=30):
    rng = np.random.default_rng(0)
    x = np.zeros((n, t, 143), dtype=np.float32)
    x[..., :132:4], x[..., 1:132:4] = rng.normal(size=(2, n, t, 33))
    x[..., 3:132:4] = 1.0
    x[..., BOX:BOX + 2], x[..., BOX + 2] = [0.1, -0.2], 1.0                                   # red in sight
    x[..., BOX + 3:BOX + 5] = ABSENT                                                          # yellow is not
    x[..., BOX + 8] = 1.0                                                                     # the case, at the origin
    pose, boxes = x[..., :132].reshape(n, t, 33, 4), np.array([[0.1, -0.2], [0, 0]])
    x[..., BOX + 9:] = np.linalg.norm(pose[:, :, [15, 16], None, :2] - boxes, axis=-1).min(-1)
    return torch.from_numpy(x)


def test_another_view_changes_the_place_of_things_but_not_what_is_there():
    torch.manual_seed(0)
    x = _windows()
    y = other_views(x)
    same = (x == y).all(-1).all(-1)
    assert 0.3 < same.float().mean() < 0.7                         # half of them stay as the camera saw them
    v = y[~same]
    assert torch.equal(v[..., BOX + 3:BOX + 6], x[~same][..., BOX + 3:BOX + 6])               # nothing appears
    red = v[..., BOX + 2] > 0
    assert (v[..., BOX:BOX + 2][~red] == ABSENT).all() and 0.7 < red.float().mean() < 1       # some of it is hidden
    pose = v[..., :132].reshape(*v.shape[:2], 33, 4)
    d = (pose[:, :, 15, :2] - v[..., BOX:BOX + 2]).norm(dim=-1)
    case = (pose[:, :, 15, :2] - v[..., BOX + 6:BOX + 8]).norm(dim=-1)
    both = red & (v[..., BOX + 8] > 0)
    assert torch.allclose(v[..., BOX + 9][both], torch.minimum(d, case)[both], atol=1e-5)     # hands measured again


def test_a_frame_without_a_body_stays_without_one():
    x = _windows(64)
    x[:, 10:20, :132], x[:, 10:20, BOX + 9:] = 0.0, ABSENT
    y = other_views(x)
    assert not y[:, 10:20, :132].any() and (y[:, 10:20, BOX + 9:] == ABSENT).all()


def test_mirroring_swaps_left_and_right_joints():
    assert [SWAP_SIDES[i] for i in (0, 7, 11, 15, 16, 23, 31)] == [0, 8, 12, 16, 15, 24, 32]
    assert [SWAP_SIDES[i] for i in SWAP_SIDES] == list(range(33))


def test_a_camera_above_the_open_case_sees_what_the_side_hides():
    see = import_tool("build_sequences").into_open_case
    at = {"bbox": [90, 50, 180, 100], "visible": False, "on_screen": True}
    payload = [{"red_box": at, "yellow_box": {**at, "on_screen": False}, "main_box": at}] * 8
    dets = see([[] for _ in range(8)], payload, np.array([1, 1, 2, 2, 2, 2, 3, 3]), (1280, 720), (640, 360))
    assert [[d.label for d in f] for f in dets] == [[]] * 4 + [["red_box"]] * 4      # from the middle of step 2
    assert dets[-1][0].bbox == (180, 100, 360, 200) and dets[-1][0].centroid == (270, 150)


def test_a_custom_project_is_not_measured_from_a_case_it_may_not_have(tmp_path, monkeypatch):
    bs = import_tool("build_sequences")
    monkeypatch.setattr(bs, "FEATURE_LAYOUT", "case132+obj11")
    monkeypatch.setattr(bs, "_frame_inputs", lambda *a: (np.ones((120, 132), np.float32), [[]] * 120, (640, 360), {"cache": "off"}))
    for name, extra in (("theirs", {"project_id": "inspection"}), ("ours", {})):
        cam = tmp_path / name / "take_0000" / "cam"
        (cam / "frames").mkdir(parents=True)
        np.save(cam / "labels.npy", np.ones(120, int))
        (cam.parent / "meta.json").write_text(json.dumps({"index": 0, "cameras": ["cam"], **extra}))
        bs.build(str(tmp_path / name), str(tmp_path / f"{name}_seq"), rack_normalize=True)
    layouts = [json.loads((tmp_path / f"{n}_seq" / "metadata.json").read_text())["feature_layout"] for n in ("theirs", "ours")]
    assert layouts == ["pose132+obj11", "case132+obj11"]


def test_exchanged_colours_exchange_the_steps_too():
    torch.manual_seed(0)
    x, steps = _windows(200, 4), {i: i + 1 for i in range(8)}
    y = torch.arange(200) % 8
    a, b = exchange_colours(x, torch.eye(8)[y], steps)
    b = b.argmax(1)
    moved = (a != x).flatten(1).any(1)
    assert 0.3 < moved.float().mean() < 0.7
    assert torch.equal(a[moved][..., BOX:BOX + 3], x[moved][..., BOX + 3:BOX + 6])
    assert torch.equal(a[..., BOX + 6:], x[..., BOX + 6:])                                    # case and hands stay
    assert {(int(i), int(j)) for i, j in zip(y[moved], b[moved])} == {(0, 0), (1, 1), (2, 5), (3, 6), (4, 7), (5, 2), (6, 3), (7, 4)}
    assert torch.equal(b[~moved], y[~moved])


def test_legs_and_face_do_not_reach_the_classifier_even_after_training():
    torch.manual_seed(0)
    model = HARLSTMClassifier(143, 8, 1, 8, 0.0)
    read_arms_and_boxes_only(model)
    x, opt = _windows(32), torch.optim.Adam(model.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(3):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), torch.arange(32) % 8).backward()
        opt.step()
    model.eval()
    legs, wrist = x.clone(), x.clone()
    legs[..., 4 * 25:4 * 33] += 5.0
    wrist[..., 4 * 15] += 5.0
    assert torch.equal(model(x), model(legs)) and not torch.equal(model(x), model(wrist))


def test_nothing_is_put_down_before_it_was_picked_up():
    window, labels = np.zeros((30, 143)), {i: i + 1 for i in range(8)}
    window[:, BOX + 8] = 1.0                                                                  # the case is in view
    place, pick = np.full(8, 0.01), np.full(8, 0.01)
    place[4], place[2], pick[2] = 0.70, 0.24, 0.93
    reader = StepReader()
    assert reader.read(window, place, labels, "case132+obj11")[0] == 3                        # no red box was picked up yet
    assert reader.read(window, pick, labels, "case132+obj11")[0] == 3
    assert reader.read(window, place, labels, "case132+obj11")[0] == 5
    reader.reset()
    assert reader.read(window, place, labels, "case132+obj11")[0] == 3
    assert StepReader(payload_procedure=False).read(window * 0, place, labels, "case132+obj11")[0] == 5


def test_a_window_between_two_steps_is_taught_as_both():
    samples = np.array([[2] * 30, [2] * 18 + [3] * 12])
    data = SkeletonSequenceDataset(np.zeros((2, 30, 143)), np.array([2, 2]), samples[:, :])
    assert data.num_classes == 1                                                              # step 3 is nowhere the main one
    data = SkeletonSequenceDataset(np.zeros((3, 30, 143)), np.array([2, 2, 3]), np.vstack([samples, [3] * 30]))
    assert torch.allclose(data.shares, torch.tensor([[1.0, 0.0], [0.6, 0.4], [0.0, 1.0]]))
    assert torch.equal(SkeletonSequenceDataset(np.zeros((2, 30, 143)), np.array([2, 3])).shares, torch.eye(2))
    with pytest.raises(ValueError, match="same build"):
        SkeletonSequenceDataset(np.zeros((3, 30, 143)), np.array([3, 2, 3]), np.vstack([samples, [3] * 30]))
