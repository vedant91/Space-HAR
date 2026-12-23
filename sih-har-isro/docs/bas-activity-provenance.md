# BAS activity model: which data belongs to which checkpoint

> **Correction, 22 December 2026: the renders were wrong.** `blender/bas_har/common.py`
> `join()` dropped the vertex groups that tie the suit to its skeleton, from the first
> Blender commit (`fbfd5e54`) until this date. The rendered astronaut stood rigid with
> its arms hanging while the boxes floated by themselves, and the labels described the
> reaching skeleton nobody could see. Every render-based number on this page was
> measured on such images, and models trained from `blender/` renders almost certainly
> learned from them. The provenance finding itself (which detector built which data) stands. Renders are now refused when suit and skeleton differ by
> more than 1 cm. Re-render, retrain and re-measure before quoting anything here.

Investigation of the discrepancy in `docs/AGENT_HANDOFF.md` §8, 21 December 2026.
Everything below is measured on **synthetic Blender renders**. Nothing here
estimates accuracy on a real camera or a real crew member.

> Both models and the feature layout were replaced on 23 December 2026
> ([bas-perception.md](bas-perception.md), "Naming the step"). "Shipped" below means the
> models of 30 September.

## Finding

The shipped activity model and the cached BAS windows are from two different
detector generations. The 14.13% in the handoff is the shipped model scored on
the previous generation's features. It is a provenance error, and it says
nothing about how well the shipped model recognises activities.

| Artifact | Git commit | Built with |
|---|---|---|
| `dataset/seq_blender_core*` (X `7bff619b…`, holdout X `a309ac3b…`) | `ae96c7e4`, 2026-09-27 | HSV colour detector |
| previous checkpoint `c9a96768…` (only in history, `597d9c46:models/lstm_blender_core.pt`), its ONNX `8d48fa35…` | 2026-09-27 | the windows above |
| shipped `models/lstm_blender_core.pt` `784a5174…` + `models/lstm_classifier.onnx` `e5065a12…` | `08954205`, 2026-09-30 | features from the retrained YOLO `models/yolo_boxes.pt` `9f6d0f9c…`; those windows were never committed |

The retrain replaced the detector and the checkpoint but left the cached
windows in place. Shapes, layout name, sampling and group IDs all still
matched, the metadata recorded no detector, and no tool compared the two.

## Evidence

### 1. Stored tensors, two checkpoint generations

Top-1 over saved windows, before confidence gating. Chance is 12.5%.

| Checkpoint | `seq_blender_core` (3,013 windows, 16 takes) | `seq_blender_core_holdout` (736 windows, 4 takes) |
|---|---:|---:|
| shipped `784a5174…` | 276 (9.2%) | 104 (14.1%) |
| previous `c9a96768…` | 2,724 (90.4%) | 391 (53.1%) |

391/736 = 0.5312 is exactly `step_acc_real` in
`logs/real_eval_blender_core_holdout.json`, and the previous checkpoint records
the same `val_acc` 0.7283 that log names. The archive and the previous
checkpoint are a matched pair. The shipped checkpoint is not part of it.

### 2. Regenerated takes, detector swapped, everything else fixed

The raw `dataset/blender_core` frames are not in the repository, so the four
default held-out takes were re-rendered from the same plan and seeds
(`blender/render_dataset.py --plan core`, 900×506, 16 samples, Blender 5.3.1 on
macOS; the originals were Blender 5.2 on Windows, so pixels can differ). Each
take then went through the builder's own per-take path with one variable
changed: the detector that fills the object slots and the rack frame.

Correct windows / windows, per take:

| Take (tag) | Windows | HSV features: previous / shipped | YOLO `914b6aab…` (2026-09-27): previous / shipped | YOLO `9f6d0f9c…` (shipped): previous / shipped |
|---|---:|---:|---:|---:|
| 4 (`orient_180`) | 192 | 115 / 23 | 27 / 185 | 27 / **192** |
| 6 (`orient_-60`) | 158 | 112 / 5 | 22 / 132 | 22 / **158** |
| 9 (`yaw_90`) | 206 | 91 / 0 | 27 / 56 | 27 / **71** |
| 13 (`pitch_60`) | 180 | 101 / 49 | 24 / 158 | 24 / **180** |
| pooled | 736 | 419 (56.9%) / 77 (10.5%) | 100 (13.6%) / 531 (72.1%) | 100 (13.6%) / **601 (81.7%)** |

Window counts per take and per label are identical to the archived holdout
(192 / 158 / 206 / 180; labels 79, 99, 94, 96, 100, 97, 99, 72), so the
regenerated takes are the same performances with the same label timing.

Reading it:

- Each checkpoint works on its own detector generation and collapses to chance
  on the other. That is the causal diagnosis §8 asked for.
- The shipped checkpoint also loses accuracy on the *earlier YOLO weights*
  (`914b6aab…`, same class, same backend name). A backend-name check accepts
  that pair. This is why the identity recorded now is the weights' content
  hash plus the class thresholds.
- Regenerated HSV features land where the archive does (previous 419 against
  the archived 391, shipped 77 against the archived 104) without matching it
  window for window: the renderer version differs and HSV thresholds are
  colour sensitive.

### 3. Builder and live pipeline produce the same features

`tests/test_sequence_parity.py` is meant to prove that
`tools/build_sequences.py` and `HARPipeline.process_frame()` emit identical
samples. Before this change it ran on `dataset/blender_twin/raw_frames`, on
which the pose stage detects nothing (0 of the 24 frames it used, 0 of 120
further frames checked) and neither detector fires, with the HSV
detector hard-coded on the training side. Both paths emitted all-zero poses and
absent boxes, so the comparison could not fail.

It now runs on 24 frames of a rendered `orient_180` take
(`tests/fixtures/parity_frames`) through the builder's real detector switch,
and asserts that every compared sample carries a detected pose and a detected
box. Result: identical, elementwise, for both layouts. The same comparison over
120 consecutive frames of the regenerated take (40 samples, pose and all three
boxes present in every one) also gave a maximum absolute difference of 0.

So the features the shipped model is served are the features the builder
writes. The discrepancy was never a train/serve skew in code.

## What the shipped model scores on matched features

Shipped checkpoint `784a5174…`, on the four regenerated default held-out takes
with features rebuilt by the shipped detector. Scoring needed
`--allow-unrecorded` because this checkpoint predates the recorded hash: the
match rests on section 2, not on metadata.

| Take | Tag | Windows correct | Steps completed by the state machine | Detector red recall / precision |
|---|---|---:|---|---:|
| 4 | `orient_180` | 192 / 192 | all 8, one false skip (4→5) raised then recovered | 0.99 / 1.00 |
| 6 | `orient_-60` | 158 / 158 | all 8, one false skip (4→5) raised then recovered | 0.99 / 1.00 |
| 9 | `yaw_90` | 71 / 206 | steps 1–2 only, then held | 0.86 / 0.75 |
| 13 | `pitch_60` | 180 / 180 | all 8 | 0.97 / 0.88 |
| pooled | | **601 / 736 (81.7%)**, take mean 83.6% | 3 of 4 procedures completed | |

`tools/score_sequences.py` (saved windows) and `tools/evaluate_real.py` (frames
through perception again, then the real state machine) are separate code paths
and agree on 601 / 736.

Four takes is a small sample and they are not independent of the training
plan. What they do show:

- **The archived 14.1% was never this model's accuracy.** On its own features
  the same checkpoint scores 81.7% on the same four performances.
- **`yaw_90` is the real failure: 34%.** Side-on to the camera the model
  answers "approach" for steps 6–8 (confusions 6→1, 7→1, 8→1) and the red box
  is the least reliably detected. The state machine holds at step 3 rather than
  granting credit, so the failure is a stall, not a false completion. This is
  the handoff's §12 item 3 and is now measured.
- **The model is fitted to MediaPipe's output, not to body pose.** Fed the
  renderer's ground-truth pose with the same detections it scores 195 / 736
  (26.5%). MediaPipe's key-joint error on these takes is about 80 px with
  PCK@5% 0.28, so a better pose estimator would lower accuracy until the model
  is retrained on its output.
- **Both input groups carry the decision.** On the same 736 windows: boxes
  marked absent 159 correct (21.6%), pose zeroed 97 (13.2%), only the two
  wrist-to-box distances removed 245 (33.3%).

## Independent synthetic audit (8 takes, unseen seeds and attitudes)

`blender/render_dataset.py --plan audit`: seeds 800-807 and attitudes (roll 15,
120, -150; yaw 30, -90; pitch 45, -60; dim light at roll 135) that no other
plan contains, so no checkpoint trained from `--plan core` has seen these
performances. Same renderer, same scripted 8-step protocol, same camera.
Scored by the shipped checkpoint through the shipped detector (`--allow-unrecorded`
for the legacy checkpoint, as above).

| Take | Windows correct | Steps completed by the state machine |
|---|---:|---|
| `audit_roll_15` | 135 / 207 (65%) | 4, stalled |
| `audit_roll_120` | 185 / 221 (84%) | all 8 |
| `audit_roll_-150` | 72 / 199 (36%) | 2, stalled |
| `audit_yaw_30` | 154 / 198 (78%) | 2, stalled |
| `audit_yaw_-90` | 77 / 184 (42%) | 2, stalled |
| `audit_pitch_45` | 42 / 186 (23%) | 2, stalled |
| `audit_pitch_-60` | 135 / 172 (78%) | all 8 |
| `audit_dim_135` | 101 / 189 (53%) | 3, stalled |
| pooled | **901 / 1,556 (57.9%)**, take mean 57.4% | **2 of 8 procedures complete** |

Both scoring paths agree (901 / 1,556). Chance is 12.5%. Wilson 95% interval on
the pooled window rate is roughly 55-60%, but windows of one take overlap and
share a performance, so the interval that matters is across takes: per-take
accuracy ranges 23-84% over 8 takes.

Reading it:

- **81.7% on the regenerated default held-out takes was optimistic.** Those
  takes share seeds with the plan the model was trained from, and three of four
  scored 100%. On performances it cannot have seen, the same checkpoint scores
  57.9%, and the state machine stalls (holds rather than granting credit) in 6
  of 8 takes. Quote the audit figure, not the matched-takes figure, as the
  synthetic generalisation number.
- **No failure was a false completion.** Every stalled take held at an early
  step; none reported a step that did not happen. That is the state machine's
  gating working on a weak classifier, not evidence the classifier is adequate.
- **Out-of-plane attitudes are worst** (pitch 45: 23%, yaw -90: 42%), and
  `audit_roll_-150` shows the roll cases are not solved either.
- On ground-truth pose with the same detections the model scores 26.3% (the
  oracle column in `eval_audit.json`): the model is fitted to MediaPipe's
  output and not to body pose, as in the matched-take ablation.

Ablation on these 1,556 windows: full 901; boxes marked absent 247; pose zeroed
216; wrist-to-box distance removed 315.

Not shown: whether more diverse training takes close the gap. Training on a
wider cohort and re-scoring on this audit is the next experiment; the audit
takes must stay out of any training set.

## What changed

| Before | After |
|---|---|
| Detector identity in sequence metadata was `file:size:mtime`, changed by a fresh checkout and never copied into a checkpoint | `detector_weights_sha256` + `detector_thresholds`, part of `contract_of()`, written to `metadata.json` and into every new checkpoint |
| No record of which takes built a sequence set | `metadata.json["provenance"]`: manifest version, code revision, tensor hashes, and per take the seed, Blender version and hashes of `meta.json`, labels and frames. `train_lstm` copies it into the checkpoint as `training_data` |
| `tools/learn_from_errors.py` skipped any contract field the metadata lacked, so the archived windows passed into head refitting | Refused unless `--allow-unrecorded`; a recorded mismatch is refused always |
| No tool for scoring cached windows; the handoff used an inline script with no checks | `tools/score_sequences.py`, same refusal rules, reports what was not verifiable in `contract_unverified` |
| Runtime compared only the detector class name | Refuses a checkpoint trained on other detector weights. `--detector-weights` still runs, flagged on the banner |
| `tools/promote_model.py` released any LSTM checkpoint | Refuses one that does not record the served detector (`--allow-unrecorded` for legacy pairs) |
| `python tools/promote_model.py models/lstm_blender_core.pt` failed: the stale `models/lstm_blender_core.onnx` beside it was the previous generation's graph | That file is now `models/lstm_blender_core_gen0927.onnx`, kept because it is the only model that reproduces the archived numbers. Promotion of the shipped checkpoint to a staging folder succeeds and matches PyTorch |
| `tools/evaluate_real.py` reports carried no model or detector identity | `model_sha256`, `code_revision`, `detector`, `contract_unverified` |
| Rendered takes did not record camera pose or Blender version | `meta.json` has `blender_version` and per camera `matrix_world`, `lens_mm`, `sensor_width_mm` |
| Parity test compared empty measurements | Compares detected poses and boxes, and fails if it ever stops doing so |
| `tools/evaluate_real.py` scored any checkpoint, on `--pose-source hmr` too | One check before the first take, both pose sources: refuses a recorded detector mismatch, refuses unrecorded fields without `--allow-unrecorded`. `tools/retrain_and_evaluate.sh` passes it only for the published baseline |
| Reviewed-clip bundles (`review_activity_clip.py`) carried no detector | They record it; `learn_from_errors.py` holds them to the same rule as sequence sets |
| Runtime compared the ONNX graph to its `.pt` by input size only | Also runs one probe window through both and refuses a pair whose outputs differ |
| `tools/retrain_and_evaluate.sh` for `blender_core` wrote the live `models/lstm_blender_core.pt`, and training exported over the live ONNX before any gate ran | Candidates go to `runs/retrain_<name>/`; promotion stays the only path to `models/` |
| Manifest tensor hashes were never compared with the files | `score_sequences`, `learn_from_errors` and `train_lstm` refuse a set whose arrays differ from its manifest; `metadata.json` is written by temp file and replace. `score_sequences` also refuses mixed project IDs |

Shipped weights are unchanged. No model was retrained or promoted.

## Reproduce

From `sih-har-isro/` with the environment active. Raw takes to matched metrics:

```sh
HOLDOUT=orient_180,orient_-60,yaw_90,pitch_60
blender --background --factory-startup --python blender/render_dataset.py -- \
    --out "$PWD/runs/blender_core_r2" --plan core --width 900 --height 506 --samples 16
python tools/check_dataset.py runs/blender_core_r2 --holdout "$HOLDOUT"
python tools/build_sequences.py --dataset runs/blender_core_r2 --out runs/bas-r2/seq \
    --layout pose132+obj11 --pose-source mediapipe --rack-normalize --sample-every 3 \
    --holdout-tags "$HOLDOUT" --exclude-tags skip,recover,heldout_view --no-cache
python tools/score_sequences.py models/lstm_blender_core.pt runs/bas-r2/seq_holdout \
    --allow-unrecorded --out runs/bas-r2/shipped_on_holdout.json
python tools/evaluate_real.py --dataset runs/blender_core_r2 --model models/lstm_blender_core.pt \
    --rack-normalize --tags "$HOLDOUT" --out runs/bas-r2/eval_holdout.json
```

`--allow-unrecorded` is needed only because the shipped checkpoint predates the
recorded weights hash. A checkpoint trained from a rebuilt sequence set scores
without it. One Blender process at a time: two in parallel rendered slower in
total on the M1 Pro used here (about 8 minutes a take alone).

The archive, knowingly:

```sh
python tools/score_sequences.py models/lstm_blender_core.pt dataset/seq_blender_core_holdout
# refusing: ... detector_backend, detector_weights_sha256, detector_thresholds unrecorded ...
python tools/score_sequences.py models/lstm_blender_core.pt dataset/seq_blender_core_holdout \
    --allow-unrecorded        # 104 / 736, contract_unverified lists the three fields
```

## Not established

- **Real-world accuracy.** No labelled real footage exists in this checkout.
  Every number above is a Blender render of a scripted protocol.
- **What the shipped checkpoint was trained on.** It carries no training
  manifest. Its recorded `val_acc` is exactly 1015/1346. The previous
  checkpoint's is exactly 563/773, and 773 is the window count of takes
  {2, 7, 11, 14}, which is what the trainer's seeded group split selects from
  the 16 training takes with the default holdout applied: that one was trained
  as documented. For the shipped checkpoint no combination of the plan's take
  groups (16 training takes, with or without the 4 default held-out takes, the
  skip/recover takes, the unseen-camera take and the 10 dense-roll takes)
  gives a 1,346-window validation split under the same seed. Its training set
  is therefore not reproducible from this repository, and whether takes 4, 6
  and 13 were training takes cannot be determined. The regenerated
  `orient_180`, `orient_-60`, `yaw_90` and `pitch_60` takes are matched data,
  not proven-independent data. The `audit` plan exists for that reason.
- **The exact windows the shipped checkpoint was trained on.** They exist only
  on the machine that ran the retrain. The reconstruction here matches the
  detector and code path, not the bytes.
- **Two residual gaps, found by review and not fixed here.** The detector
  that is gated and the one each take is scored through are separate
  instances, and the weights are hashed and then re-opened to load, so weights
  replaced mid-run are reported under the old identity
  (`tools/evaluate_real.py`, `pipeline/yolo_detector.py`). The builder's pose
  cache is keyed on frame count and last-frame mtime, not frame content, and
  an error-replay checkpoint inherits its parent's `training_data` manifest
  unchanged.
- **Pose-cache reuse after this change.** Caches built with the HSV detector
  are keyed differently and rebuild once. YOLO caches keep their poses and only
  re-run the detector.
