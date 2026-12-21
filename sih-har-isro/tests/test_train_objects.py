"""tools/train_objects.py and tools/label_objects.py / draw_regions.py logic."""
import json
import sys

import cv2
import numpy as np
import pytest

from tests.conftest import REPO, import_tool

train_objects = import_tool("train_objects")
label_objects = import_tool("label_objects")
draw_regions = import_tool("draw_regions")
NAMES = ["cube", "slab"]


def make_dataset(root, n=20, skip=None):
    """Synthetic scenes: a bright square (class 0) and a dark one (class 1)."""
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    rng = np.random.default_rng(0)
    for k in range(n):
        img = np.full((96, 128, 3), 90, np.uint8)
        boxes = []
        for cls, shade in ((0, 240), (1, 20)):
            if skip == cls:
                continue
            x, y = rng.integers(10, 80), rng.integers(10, 50)
            img[y:y + 24, x:x + 24] = shade
            boxes.append(f"{cls} {(x + 12) / 128} {(y + 12) / 96} {24 / 128} {24 / 96}")
        cv2.imwrite(str(root / "images" / f"f{k:03d}.jpg"), img)
        (root / "labels" / f"f{k:03d}.txt").write_text("\n".join(boxes) + "\n")


def test_dataset_checks_name_the_problem(tmp_path):
    make_dataset(tmp_path / "ok")
    items = train_objects.read_dataset(tmp_path / "ok", NAMES)
    train, val = train_objects.split_blocks(items)
    assert len(items) == 20 and len(val) == 5 and {p.name for p, _ in train}.isdisjoint({p.name for p, _ in val})
    train_objects.check_counts(train, val, NAMES)

    (tmp_path / "ok" / "labels" / "f003.txt").unlink()
    with pytest.raises(ValueError, match="f003.jpg has no label file"):
        train_objects.read_dataset(tmp_path / "ok", NAMES)
    (tmp_path / "ok" / "labels" / "f003.txt").write_text("5 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError, match="class < 2"):
        train_objects.read_dataset(tmp_path / "ok", NAMES)
    (tmp_path / "ok" / "labels" / "f003.txt").write_text("0 0.95 0.5 0.2 0.1\n")
    with pytest.raises(ValueError, match="leaves the image"):
        train_objects.read_dataset(tmp_path / "ok", NAMES)

    make_dataset(tmp_path / "tiny", n=10)
    with pytest.raises(ValueError, match="No held-out frames"):
        train_objects.check_counts(*train_objects.split_blocks(train_objects.read_dataset(tmp_path / "tiny", NAMES)), NAMES)

    make_dataset(tmp_path / "one", skip=1)
    items = train_objects.read_dataset(tmp_path / "one", NAMES)
    with pytest.raises(ValueError, match="No training frames show slab"):
        train_objects.check_counts(*train_objects.split_blocks(items), NAMES)


def test_labeller_and_region_tools_keep_exact_boxes(tmp_path):
    assert label_objects.to_yolo((100, 80, 20, 10), (200, 100)) == pytest.approx((0.3, 0.45, 0.4, 0.7))   # any corner order
    assert label_objects.to_yolo((10, 10, 12, 30), (200, 100)) is None                                     # a click, not a box
    lab = label_objects.Labeler(["a", "b"])
    assert lab.key(ord("2")) is None and lab.current == 1
    lab.mouse(cv2.EVENT_LBUTTONDOWN, 10, 10)
    lab.mouse(cv2.EVENT_MOUSEMOVE, 50, 40)
    lab.mouse(cv2.EVENT_LBUTTONUP, 50, 40)
    lab.mouse(cv2.EVENT_LBUTTONDOWN, 5, 5)
    lab.mouse(cv2.EVENT_LBUTTONUP, 6, 6)                                                                   # ignored: no area
    assert lab.boxes == [(1, (10, 10, 50, 40))]
    path = tmp_path / "labels" / "f.txt"
    label_objects.write_labels(path, lab.boxes, (200, 100))
    assert label_objects.read_labels(path, (200, 100))[0][0] == 1
    assert label_objects.read_labels(path, (200, 100))[0][1] == pytest.approx((10, 10, 50, 40))
    assert lab.key(ord("d")) is None and lab.boxes == [] and lab.key(ord("n")) == "next" and lab.key(ord("q")) == "quit"

    d = draw_regions.Drawer()
    d.mouse(cv2.EVENT_LBUTTONDOWN, 20, 10, (200, 100))
    d.mouse(cv2.EVENT_LBUTTONUP, 120, 60, (200, 100))
    for ch in "rack a":
        d.key(ord(ch))
    d.key(13)
    assert d.regions == {"rack a": (0.1, 0.1, 0.6, 0.6)}
    d.mouse(cv2.EVENT_LBUTTONDOWN, 20, 10, (200, 100))
    d.mouse(cv2.EVENT_LBUTTONUP, 120, 60, (200, 100))
    for ch in "rack a":
        d.key(ord(ch))
    d.key(13)                                       # a second region with the same name is not kept
    assert len(d.regions) == 1 and d.pending is not None and d.key(27) is None and d.key(ord("s")) == "save"


def test_training_writes_weights_manifest_and_threshold(tmp_path):
    base = REPO / "models" / "yolo11n.pt"
    if not base.is_file() or base.stat().st_size < 1_000_000:
        pytest.skip("models/yolo11n.pt is missing or a Git LFS pointer")
    make_dataset(tmp_path / "data", n=20)
    from config.procedure import make_carry_procedure
    project = tmp_path / "p.json"
    project.write_text(json.dumps(make_carry_procedure("P", "Pick up the cube", NAMES, {"r": [0, 0, 1, 1]})))
    out = tmp_path / "p.detector.pt"
    manifest = train_objects.train(tmp_path / "data", NAMES, out, project, epochs=1, imgsz=128, device="cpu")
    assert out.stat().st_size > 1_000_000
    assert manifest["frames"] == {"train": 15, "held_out": 5} and set(manifest["frames_per_object"]) == set(NAMES)
    assert any("about 50" in w for w in manifest["warnings"])         # 20 frames is below what was measured reliable
    written = json.loads(out.with_suffix(".manifest.json").read_text())
    assert written["weights_sha256"] == manifest["weights_sha256"]
    assert json.loads(project.read_text())["threshold"] == manifest["threshold"] and project.read_text().endswith("}\n")
    with pytest.raises(FileNotFoundError, match="Base detector missing"):
        train_objects.train(tmp_path / "data", NAMES, out, base=tmp_path / "none.pt")


def test_threshold_only_lands_on_the_projects_own_detector(tmp_path):
    from config.procedure import make_carry_procedure
    make_dataset(tmp_path / "data")
    project = tmp_path / "p.json"
    project.write_text(json.dumps(make_carry_procedure("P", "Pick up the cube", ["cube", "slab"], {"r": [0, 0, 1, 1]})))
    with pytest.raises(ValueError, match="must be the project's detector"):
        train_objects.train(tmp_path / "data", NAMES, tmp_path / "other.pt", project, epochs=1)
    with pytest.raises(ValueError, match="project's objects"):
        train_objects.train(tmp_path / "data", ["cube"], tmp_path / "p.detector.pt", project, epochs=1)
