"""A checkpoint, a cached sequence set and the served detector must provably
belong to one generation before anything is scored, replayed or released.

Pins the 2026-09-30 incident (docs/bas-activity-provenance.md): the shipped
checkpoint was retrained on a re-trained detector's features while the cached
sequences kept the old ones. Every shape matched and nothing refused the pair.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pipeline.provenance import (
    contract_mismatch, detector_contract, require_same_contract, sha256_file,
)
from tests.conftest import import_tool

SHA_A, SHA_B = "a" * 64, "b" * 64
THRESHOLDS = {"red_box": 0.25, "yellow_box": 0.25, "main_box": 0.25}
YOLO_A = {"detector_backend": "YOLOBoxDetector", "detector_weights_sha256": SHA_A,
          "detector_thresholds": THRESHOLDS}
CONTRACT = {"feature_layout": "pose132+obj11", "sample_every": 3, "rack_normalized": True}


def _stamp(path: Path, **fields) -> Path:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt.update(fields)
    torch.save(ckpt, path)
    return path


def _seq_dir(path: Path, meta: dict, dim: int = 143) -> Path:
    path.mkdir(parents=True)
    np.save(path / "X_sequences.npy", np.zeros((6, 30, dim), dtype=np.float32))
    np.save(path / "y_labels.npy", np.array([1, 2, 1, 2, 1, 2]))
    np.save(path / "groups.npy", np.array([0, 0, 0, 1, 1, 1]))
    (path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def _live_yolo() -> dict:
    from config.experiment_config import FRAME_HEIGHT, FRAME_WIDTH
    from pipeline.har_pipeline import _make_box_detector
    live = detector_contract(_make_box_detector(FRAME_WIDTH, FRAME_HEIGHT))
    if live["detector_weights_sha256"] is None:
        pytest.skip("default detector is not a weights-file detector on this checkout")
    return live


# ── the comparison itself ────────────────────────────────────────────────────


def test_same_contract_has_no_findings():
    assert contract_mismatch({**CONTRACT, **YOLO_A}, {**CONTRACT, **YOLO_A}) == ([], [])


def test_retrained_weights_under_the_same_backend_name_conflict():
    conflicts, unrecorded = contract_mismatch(
        {**CONTRACT, **YOLO_A}, {**CONTRACT, **YOLO_A, "detector_weights_sha256": SHA_B})
    assert unrecorded == [] and len(conflicts) == 1
    assert "detector_weights_sha256" in conflicts[0]


def test_changed_class_thresholds_conflict():
    other = {**YOLO_A, "detector_thresholds": {**THRESHOLDS, "main_box": 0.85}}
    conflicts, _ = contract_mismatch({**CONTRACT, **YOLO_A}, {**CONTRACT, **other})
    assert len(conflicts) == 1 and "detector_thresholds" in conflicts[0]


def test_missing_fields_are_unrecorded_not_a_match():
    conflicts, unrecorded = contract_mismatch({**CONTRACT, **YOLO_A}, CONTRACT)
    assert conflicts == []
    assert unrecorded == ["detector_backend", "detector_weights_sha256", "detector_thresholds"]


def test_hsv_has_no_weights_to_record():
    hsv = {**CONTRACT, "detector_backend": "HSVBoxDetector"}
    assert contract_mismatch(hsv, dict(hsv)) == ([], [])


def test_other_backend_conflicts_and_pose_only_models_ignore_the_detector():
    hsv = {**CONTRACT, "detector_backend": "HSVBoxDetector"}
    conflicts, _ = contract_mismatch({**CONTRACT, **YOLO_A}, hsv)
    assert any("detector_backend" in c for c in conflicts)
    # No object slots and no rack frame: no detection reaches the model.
    pose_only = {"feature_layout": "pose132", "sample_every": 1, "rack_normalized": False}
    assert contract_mismatch(pose_only, {**pose_only, **YOLO_A}) == ([], [])


def test_override_accepts_unrecorded_but_never_a_conflict():
    recorded = {**CONTRACT, **YOLO_A}
    with pytest.raises(ValueError, match="unrecorded"):
        require_same_contract("a", recorded, "b", CONTRACT)
    assert require_same_contract("a", recorded, "b", CONTRACT, allow_unrecorded=True)
    with pytest.raises(ValueError, match="different contracts"):
        require_same_contract("a", recorded, "b", {**recorded, "detector_weights_sha256": SHA_B},
                              allow_unrecorded=True)


# ── the incident, on the artifacts actually in this repository ───────────────


@pytest.mark.parametrize("folder", ["seq_blender_core", "seq_blender_core_holdout",
                                    "seq_blender_core_mp10", "seq_blender_core_mp10_holdout"])
def test_archived_blender_core_cache_is_not_paired_with_the_shipped_checkpoint(repo_root, folder):
    """These tensors are the previous detector generation's. Until a rebuilt
    set replaces them they are an archive: usable only by naming them one."""
    ckpt_path = repo_root / "models" / "lstm_blender_core.pt"
    if ckpt_path.stat().st_size < 1024:
        pytest.skip("models/lstm_blender_core.pt is a Git LFS pointer")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = json.loads((repo_root / "dataset" / folder / "metadata.json").read_text("utf-8"))
    with pytest.raises(ValueError, match="feature_layout: 'pose132\\+obj11' != 'case132\\+obj11'"):
        require_same_contract(folder, meta, ckpt_path.name, ckpt)


# ── consumers of a (checkpoint, sequence set) pair ───────────────────────────


def test_score_sequences_refuses_mismatched_and_unrecorded_caches(tmp_path, tiny_lstm_ckpt):
    score = import_tool("score_sequences").score
    ckpt = _stamp(tiny_lstm_ckpt("m.pt"), **YOLO_A)

    matched = _seq_dir(tmp_path / "matched", {**CONTRACT, **YOLO_A})
    report = score(ckpt, matched)
    assert report["contract_unverified"] == []
    assert report["windows"] == 6 and report["takes"] == 2
    assert report["correct"] == sum(t["correct"] for t in report["by_take"].values())

    other = _seq_dir(tmp_path / "other", {**CONTRACT, **YOLO_A, "detector_weights_sha256": SHA_B})
    with pytest.raises(ValueError, match="different contracts"):
        score(ckpt, other, allow_unrecorded=True)

    archive = _seq_dir(tmp_path / "archive", CONTRACT)
    with pytest.raises(ValueError, match="unrecorded"):
        score(ckpt, archive)
    assert score(ckpt, archive, allow_unrecorded=True)["contract_unverified"] == [
        "detector_backend", "detector_weights_sha256", "detector_thresholds"]


def test_error_replay_refuses_an_archive_that_records_no_detector(tmp_path, tiny_lstm_ckpt):
    """read_split used to skip any field the metadata lacked, so the archived
    cache passed straight into head refitting."""
    read_split = import_tool("learn_from_errors").read_split
    ckpt = torch.load(_stamp(tiny_lstm_ckpt("m.pt"), label_to_idx={1: 0, 2: 1}, **YOLO_A),
                      map_location="cpu", weights_only=False)
    archive = _seq_dir(tmp_path / "archive", CONTRACT)
    with pytest.raises(ValueError, match="unrecorded"):
        read_split(archive, ckpt)
    x, y, groups = read_split(archive, ckpt, allow_unrecorded=True)
    assert len(x) == len(y) == 6 and groups == {0, 1}


def _bundle(path: Path, **detector) -> Path:
    np.savez_compressed(path, x=np.zeros((2, 30, 143), dtype=np.float32), step=1, source=path.name,
                        project_id="", layout="pose132+obj11", sample_every=3, rack_normalized=True,
                        **{key: json.dumps(value) for key, value in detector.items()})
    return path


def test_error_replay_refuses_reviewed_clips_from_another_detector(tmp_path, tiny_lstm_ckpt):
    """tools/review_activity_clip.py accepts --detector-weights; its windows
    refit the head, so they are held to the same rule as sequence sets."""
    reviewed = import_tool("learn_from_errors").reviewed
    ckpt = torch.load(_stamp(tiny_lstm_ckpt("m.pt"), label_to_idx={1: 0, 2: 1}, **YOLO_A),
                      map_location="cpu", weights_only=False)

    x, y, sources = reviewed([_bundle(tmp_path / "same.npz", **YOLO_A)], ckpt)
    assert len(x) == len(y) == 2 and sources == {"same.npz"}

    other = _bundle(tmp_path / "other.npz", **{**YOLO_A, "detector_weights_sha256": SHA_B})
    with pytest.raises(ValueError, match="different contracts"):
        reviewed([other], ckpt, allow_unrecorded=True)

    legacy = _bundle(tmp_path / "legacy.npz")       # written before bundles named a detector
    with pytest.raises(ValueError, match="unrecorded"):
        reviewed([legacy], ckpt)
    assert len(reviewed([legacy], ckpt, allow_unrecorded=True)[0]) == 2


class YOLOBoxDetector:
    """Stands in for the real detector where only its identity matters. Named
    for the class the builder expects under DETECTOR_BACKEND='yolo'."""
    thresholds = THRESHOLDS

    def __init__(self, sha):
        self.weights_sha256 = sha

    def detect(self, frame):
        return []


def test_builder_cache_is_keyed_on_detector_identity(make_take, tmp_path, monkeypatch):
    """The real _frame_inputs: a cache written under one weights file must
    not be served after the file changes, for detections or for stats."""
    import pipeline.har_pipeline as har_pipeline

    bs = import_tool("build_sequences")
    monkeypatch.setattr(bs, "DETECTOR_BACKEND", "yolo")
    current = {"sha": SHA_A}
    monkeypatch.setattr(har_pipeline, "_make_box_detector",
                        lambda w, h: YOLOBoxDetector(current["sha"]))
    take = make_take(tmp_path / "ds", index=0, n_frames=3)
    cam = take / "payload_a"

    def run(source):
        return bs._frame_inputs(str(tmp_path / "ds"), take, cam, source, True)[3]

    # ground-truth pose: nothing to reuse, so a new identity is a plain miss
    assert run("groundtruth")["cache"] == "miss"
    hit = run("groundtruth")
    assert hit["cache"] == "hit" and hit["detector_weights_sha256"] == SHA_A
    current["sha"] = SHA_B
    changed = run("groundtruth")
    assert changed["cache"] == "miss" and changed["detector_weights_sha256"] == SHA_B

    # measured pose: the poses carry over, the detector is run again
    current["sha"] = SHA_A
    assert run("mediapipe")["cache"] == "miss"
    current["sha"] = SHA_B
    reused = run("mediapipe")
    assert reused["cache"] == "poses-reused" and reused["detector_weights_sha256"] == SHA_B
    assert reused["backend"].endswith("(poses reused)")


def test_evaluator_refuses_mismatched_and_unrecorded_checkpoints(make_take, tmp_path, tiny_lstm_ckpt,
                                                                 monkeypatch):
    """tools/evaluate_real.py produces the accuracy claims. It exits before
    scoring anything unless the checkpoint provably matches the detector."""
    import pipeline.har_pipeline as har_pipeline

    evaluate_real = import_tool("evaluate_real")
    monkeypatch.setattr(har_pipeline, "_make_box_detector", lambda w, h: YOLOBoxDetector(SHA_A))
    make_take(tmp_path / "ds", index=0, n_frames=3)

    def run(ckpt, *extra):
        monkeypatch.setattr("sys.argv", ["evaluate_real.py", "--dataset", str(tmp_path / "ds"),
                                         "--model", str(ckpt), "--tags", "no-such-tag",
                                         "--out", str(tmp_path / "report.json"), *extra])
        evaluate_real.main()
        return json.loads((tmp_path / "report.json").read_text("utf-8"))

    with pytest.raises(SystemExit, match="different detector"):
        run(_stamp(tiny_lstm_ckpt("stale.pt"), **{**YOLO_A, "detector_weights_sha256": SHA_B}),
            "--allow-unrecorded")
    legacy = tiny_lstm_ckpt("legacy.pt")
    with pytest.raises(SystemExit, match="does not record"):
        run(legacy)
    assert run(legacy, "--allow-unrecorded")["contract_unverified"] == list(YOLO_A)
    assert run(_stamp(tiny_lstm_ckpt("matched.pt"), **YOLO_A))["contract_unverified"] == []


def test_promotion_requires_the_served_detector(tmp_path, tiny_lstm_ckpt):
    promote_model = import_tool("promote_model")
    live = _live_yolo()
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    tiny_lstm_ckpt("lstm_final_rack.pt", feature_dim=132, feature_layout=None,
                   sample_every=None, rack_normalized=None).rename(
        models_dir / "lstm_final_rack.pt")

    unrecorded = tiny_lstm_ckpt("unrecorded.pt")
    with pytest.raises(SystemExit, match="unrecorded"):
        promote_model.promote(unrecorded, models_dir)

    stale = _stamp(tiny_lstm_ckpt("stale.pt"), **{**live, "detector_weights_sha256": SHA_B})
    with pytest.raises(SystemExit, match="different detector"):
        promote_model.promote(stale, models_dir, allow_unrecorded=True)
    assert not list(models_dir.glob("*.onnx"))   # nothing reached the release folder

    promote_model.promote(_stamp(tiny_lstm_ckpt("matched.pt"), **live), models_dir)
    promote_model.promote(unrecorded, models_dir, allow_unrecorded=True)   # legacy path stays open


def test_runtime_refuses_other_detector_weights_unless_chosen_explicitly(tiny_lstm_ckpt):
    from pipeline.har_pipeline import HARPipeline
    from pipeline.yolo_detector import DEFAULT_WEIGHTS

    live = _live_yolo()
    quiet = dict(headless=True, enable_voice=False, enable_recording=False, use_threaded=False)

    matched = HARPipeline(lstm_path=str(_stamp(tiny_lstm_ckpt("matched.pt"), **live)), **quiet)
    try:
        assert "DIFFER" not in matched.model_banner
    finally:
        matched.close()

    stale = str(_stamp(tiny_lstm_ckpt("stale.pt"), **{**live, "detector_weights_sha256": SHA_B}))
    with pytest.raises(RuntimeError, match="different detector weights"):
        HARPipeline(lstm_path=stale, **quiet)

    chosen = HARPipeline(lstm_path=stale, detector_weights=str(DEFAULT_WEIGHTS), **quiet)
    try:
        assert "DETECTOR WEIGHTS DIFFER FROM TRAINING" in chosen.model_banner
    finally:
        chosen.close()


# ── the chain: build -> train -> score ───────────────────────────────────────


def test_build_train_score_chain_carries_the_manifest(make_take, tmp_path, monkeypatch):
    """Perception is faked (no MediaPipe/YOLO pass); everything that records,
    copies and checks provenance is the real code."""
    from train.train_lstm import train_model

    bs = import_tool("build_sequences")
    score = import_tool("score_sequences").score

    def fake_inputs(dataset_dir, take_dir, cam_dir, pose_source, upright, use_cache=True):
        n = len(list((cam_dir / "frames").glob("*.png")))
        poses = np.random.default_rng(int(take_dir.name[-4:])).random((n, 132), dtype=np.float32)
        return poses, [[] for _ in range(n)], (1280, 720), {"frames": n, "cache": "off", **YOLO_A}

    monkeypatch.setattr(bs, "_frame_inputs", fake_inputs)
    root, out = tmp_path / "ds", tmp_path / "seq"
    for index, (tag, step) in enumerate((("a", 1), ("b", 2), ("held", 1))):
        make_take(root, index=index, tag=tag, n_frames=130, sequence=(step,))
    bs.build(str(root), str(out), holdout_tags=["held"], exclude_tags=[], rack_normalize=True)

    meta = json.loads((out / "metadata.json").read_text("utf-8"))
    manifest = meta["provenance"]
    assert {k: meta[k] for k in YOLO_A} == YOLO_A
    assert manifest["manifest_version"] == 1
    assert manifest["x_sha256"] == sha256_file(out / "X_sequences.npy")
    assert [t["tag"] for t in manifest["takes"]] == ["a", "b"]
    assert all(len(t[k]) == 64 for t in manifest["takes"]
               for k in ("meta_sha256", "labels_sha256", "frames_sha256"))

    # An edited frame is a different source take.
    take0 = root / "take_0000"
    before = bs._take_sources(take0, take0 / "payload_a", {})["frames_sha256"]
    assert before == manifest["takes"][0]["frames_sha256"]
    (take0 / "payload_a" / "frames" / "00000.png").write_bytes(b"edited")
    assert bs._take_sources(take0, take0 / "payload_a", {})["frames_sha256"] != before

    candidate = tmp_path / "candidate.pt"
    train_model(data_dir=str(out), output_path=str(candidate), epochs=1, hidden_size=8)
    ckpt = torch.load(candidate, map_location="cpu", weights_only=False)
    assert {k: ckpt[k] for k in YOLO_A} == YOLO_A
    assert ckpt["training_data"]["x_sha256"] == manifest["x_sha256"]
    assert ckpt["training_data"]["manifest"]["takes"] == manifest["takes"]

    holdout = Path(f"{out}_holdout")
    report = score(candidate, holdout)
    assert report["contract_unverified"] == [] and report["windows"] > 0
    assert report["by_take"][2]["tag"] == "held"

    # The same holdout rebuilt after a detector retrain must stop scoring.
    held = json.loads((holdout / "metadata.json").read_text("utf-8"))
    (holdout / "metadata.json").write_text(
        json.dumps({**held, "detector_weights_sha256": SHA_B}), encoding="utf-8")
    with pytest.raises(ValueError, match="different contracts"):
        score(candidate, holdout, allow_unrecorded=True)


def test_stale_tensors_under_new_metadata_and_foreign_project_are_refused(tmp_path, tiny_lstm_ckpt):
    """An interrupted rebuild leaves new arrays beside the previous metadata;
    the manifest hash is what makes that visible."""
    score = import_tool("score_sequences").score
    ckpt = _stamp(tiny_lstm_ckpt("m.pt"), **YOLO_A)
    folder = _seq_dir(tmp_path / "seq", {**CONTRACT, **YOLO_A})
    meta = json.loads((folder / "metadata.json").read_text("utf-8"))
    meta["provenance"] = {"x_sha256": sha256_file(folder / "X_sequences.npy"),
                          "y_sha256": sha256_file(folder / "y_labels.npy")}
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert score(ckpt, folder)["windows"] == 6

    np.save(folder / "X_sequences.npy", np.ones((6, 30, 143), dtype=np.float32))   # rebuilt, metadata not
    with pytest.raises(ValueError, match="metadata.json describes"):
        score(ckpt, folder)

    other = _seq_dir(tmp_path / "other", {**CONTRACT, **YOLO_A, "project_id": "someone-else"})
    with pytest.raises(ValueError, match="project IDs"):
        score(ckpt, other)


def test_legacy_rack_checkpoint_is_gated_by_the_config_rack_default(tmp_path, tiny_lstm_ckpt):
    """Unrecorded rack flag: the runtime applies config's rack frame, which
    reads detector output, so the checkpoint cannot skip the detector gate."""
    from pipeline.provenance import uses_detections
    assert uses_detections({"feature_layout": "pose132"})                       # config default: on
    assert not uses_detections({"feature_layout": "pose132", "rack_normalized": False})


def test_pose_cache_is_keyed_on_frame_content(make_take, tmp_path, monkeypatch):
    """Same frame count and last-frame mtime, different pixels: not a cache hit."""
    import os

    import cv2
    import pipeline.har_pipeline as har_pipeline

    bs = import_tool("build_sequences")
    monkeypatch.setattr(bs, "DETECTOR_BACKEND", "yolo")
    monkeypatch.setattr(har_pipeline, "_make_box_detector", lambda w, h: YOLOBoxDetector(SHA_A))
    take = make_take(tmp_path / "ds", index=0, n_frames=3)
    cam = take / "payload_a"
    run = lambda: bs._frame_inputs(str(tmp_path / "ds"), take, cam, "groundtruth", True)[3]["cache"]
    assert run() == "miss" and run() == "hit"
    last = sorted((cam / "frames").glob("*.png"))[-1]
    mtime = last.stat().st_mtime
    cv2.imwrite(str(last), np.full((32, 48, 3), 200, np.uint8))
    os.utime(last, (mtime, mtime))
    assert run() == "miss"


def test_evaluator_scores_every_take_through_the_detector_it_checked(make_take, tmp_path, tiny_lstm_ckpt, monkeypatch):
    import pipeline.har_pipeline as har_pipeline

    evaluate_real = import_tool("evaluate_real")
    built, used = [], []

    def build(w, h):
        built.append(YOLOBoxDetector(SHA_A))
        return built[-1]

    monkeypatch.setattr(har_pipeline, "_make_box_detector", build)
    monkeypatch.setattr(evaluate_real, "evaluate_take", lambda *a, **k: used.append(k["detector"]))
    for index in range(2):
        make_take(tmp_path / "ds", index=index, n_frames=3)
    monkeypatch.setattr("sys.argv", ["evaluate_real.py", "--dataset", str(tmp_path / "ds"), "--out", str(tmp_path / "r.json"),
                                     "--model", str(_stamp(tiny_lstm_ckpt("m.pt"), **YOLO_A))])
    evaluate_real.main()
    assert len(built) == 1 and used == [built[0], built[0]]


def test_error_replay_records_its_own_lineage(tmp_path, tiny_lstm_ckpt):
    """A refit head was not produced by the parent's training data: the parent
    manifest is kept as the parent's, never as this checkpoint's own."""
    learn = import_tool("learn_from_errors").learn
    parent = _stamp(tiny_lstm_ckpt("parent.pt"), label_to_idx={1: 0, 2: 1}, training_data={"x_sha256": "parent"}, **YOLO_A)
    meta = {**CONTRACT, **YOLO_A}
    training, audit = _seq_dir(tmp_path / "train", meta), _seq_dir(tmp_path / "audit", meta)
    np.save(audit / "groups.npy", np.array([7, 7, 7, 8, 8, 8]))
    learn(parent, training, audit, tmp_path / "child.pt")
    child = torch.load(tmp_path / "child.pt", map_location="cpu", weights_only=False)
    assert child["training_data"] == {"parent_training_data": {"x_sha256": "parent"}, "head_refit_sets": [str(training)]}
    assert {k: child[k] for k in YOLO_A} == YOLO_A
