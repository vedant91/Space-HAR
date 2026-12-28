# Space-HAR | Engineering handoff for the next coding agent

**Reference revision** · [GitHub main at 02d6da19](https://github.com/vedant91/Space-HAR/tree/02d6da193585ee04f4c54bd221628456bb36ebb2/sih-har-isro) · 21 December 2026 · Python application under `sih-har-isro/`

**Reading guide** · For a first run, read §§1–5. For model debugging, read §§6–9. For retraining and release, read §§10–12. If assigned an unrelated change, use the relevant sections and keep the investigation in §8 separate.

## 1. Read this first

Space-HAR means **Human Activity Recognition** for experiments aboard the proposed Bharatiya Antariksh Station (BAS). The product goal is an offline visual assistant that follows an ordered procedure, recognizes astronaut interactions with equipment, explains the next step aloud, catches skipped steps and records what happened. It should remain useful when the astronaut floats sideways or upside down and cannot keep looking at a dashboard.

The immediate engineering problem is **trustworthy verification**. A detector can see a box, a skeleton can show a reach, a classifier can recognize a gesture and a procedure can require a particular outcome. These are different claims. Keep evidence for each separate. This is a research prototype. Its outputs have no demonstrated flight qualification.

If you have time to read only one section after this one, read **§8**. The shipped BAS model and the archived training features appear to be from different generations. The tagged red/white demonstration uses a different classifier entirely.

| User goal | What is implemented | Important limit |
|---|---|---|
| Set up an experiment in words | Offline project editor, controlled phrases, JSON, reusable action mappings, custom checkpoints | No general language or procedure reasoning. New actions need observable criteria or labeled training data. |
| Complete steps automatically | BAS activity recognition, extra evidence for BAS library projects, separate tagged transfer verifier | A green step only means the checks implemented for that mode passed. |
| Guide without looking at a screen | Local speech for startup, next step, reminders, holds, recovery and completion | Some BAS projects explicitly require crew confirmation. They need the monitor page or `--listen`. |
| Handle microgravity | A suited Blender rig, orientation sweeps, animated drift, rotated pose search, relative coordinates, synthetic free-flight examples | Simulated motion and geometric heuristics do not establish a learned physical model of microgravity. |
| See accurate 3D motion | 33-joint skeletons, depth regressors, four rendered perspectives and experimental calibrated multi-camera tracks | Single-camera depth and contact remain ambiguous. No validated full-body mesh, absolute station pose or instrument state. |
| Learn from mistakes | Supervised activity-head adaptation with replay, reviewed labels and independent audit inputs | No autonomous in-flight learning or automatic release of updated weights. |

## 2. Find the right source tree

The upstream repository is [vedant91/Space-HAR](https://github.com/vedant91/Space-HAR). The configured remote on the development Mac was `origin`. GitHub's default branch was `main`. Check again before making changes.

| Location on the development Mac | Meaning at handoff |
|---|---|
| `~/Space-HAR-main/sih-har-isro` | Application in the main worktree. Its local HEAD was `eb9446c2`, four commits behind the verified remote snapshot. This handoff was written here. |
| `~/Space-HAR` | Separate linked worktree on `update-punya` at `bbfb103b`. Contains local recordings, generated data and many tracked cache deletions. Preserve this work. |
| `~/Space-HAR/new video data/` | Four local camera clips useful for debugging. They do not supply calibrated 3D labels or a fully labeled set of all six transfer actions. |
| `runs/` in the application | Ignored scratch space. Local training assets such as `runs/calibrated-take` and `runs/sculta/boxes.glb` may be missing on another machine. |

[PR #1](https://github.com/vedant91/Space-HAR/pull/1) and [PR #2](https://github.com/vedant91/Space-HAR/pull/2) **are merged**. They selectively brought across the offline frame sampler and CNN training/export fixes. The entire historical `update-punya` and `scale-up-training-2026-09-09` branches were not merged. They contain divergent pipelines, generated files and experiments including skin-based wrist labels and a PoseNet replacement. Do not assume a feature from those branches runs on main. The older `The-final` tip was already in main's history.

Start with these checks. Use the main worktree for the current application. If a fast-forward is appropriate after reviewing local changes, use `git merge --ff-only origin/main` there. The remote snapshot was tested separately for this handoff.

```sh
cd "$HOME/Space-HAR-main"
git worktree list
git status -sb
git remote -v
git fetch origin
git log --oneline HEAD..origin/main
git diff --stat HEAD..origin/main
cd sih-har-isro
```

All further paths are relative to `sih-har-isro/`. The repository root has a separate launcher. Use the application directory so relative model, log and dataset paths resolve consistently. For new work, use a focused branch off current main. Keep unrelated data and other people's changes out of commits. The user prefers reviewing branch integrations before merging.

## 3. Boot, reproduce and debug

The development Mac uses zsh. A bare `python` command failed outside a virtual environment. Use `.venv/bin/python` or activate the environment first. A fresh clone needs Git LFS. An apparent 130-byte .npy, .pt, .task or .onnx file may just contain a pointer. Check the files you need before diagnosing corrupt weights.

```sh
# From the repository root on a new clone
git lfs install
git lfs pull
cd sih-har-isro
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
source .venv/bin/activate
python -c 'import cv2, torch, mediapipe, onnxruntime, ultralytics, PyQt6; print(cv2.aruco.ArucoDetector)'
python -m pytest -q
```

The existing environment used Python 3.11.15, NumPy 1.26.4, OpenCV 4.11.0, PyTorch 2.16.0, MediaPipe 1.5.0, Ultralytics 8.4.250, ONNX Runtime 1.32.0 and PyQt6 6.12.1. This is an observed configuration. Requirements are ranges. A fresh installation was not tested here. Put the environment's bin directory on PATH because some helpers run `python` as a subprocess. Blender/bpy, Sculta, FFmpeg, PortAudio on Linux and optional training teachers have separate prerequisites. Runtime inference with local assets requires no cloud API. Setup, optional generators and pretrained weight downloads may require network access.

### Fastest useful checks

```sh
# Activate once per shell, then run one launch command at a time
source .venv/bin/activate
python main.py --help
python main.py --mode status

# Actual recognition on raw demo pixels, with GUI and project voice
python main.py --project projects/microgravity-transfer.json --video examples/tagged-transfer.mp4

# Deterministic offline smoke test without a camera or audible speech
python main.py --project projects/microgravity-transfer.json --video examples/tagged-transfer.mp4 --headless --no-voice

# Project editor, standard BAS camera, and a separate experimental display configuration
python main.py --setup-project
python main.py --camera 0
python main.py --camera 0 --viz-3d refined --detector-weights models/yolo_boxes_basmv.pt

# Produce a side-by-side monitor video from a local source
mkdir -p runs
python tools/render_har_video.py --project projects/microgravity-transfer.json \
  --video examples/tagged-transfer.mp4 --out runs/transfer-monitor.mp4
```

The raw demonstration is `examples/tagged-transfer.mp4`. The existing `examples/tagged-transfer-verified.mp4` contains an overlay and already-rendered checklist. Use the raw file for recognition. GUI is the default. `--headless` suppresses the GUI. `--no-voice` suppresses playback. Voice text can still appear in the log. Camera index 0 needs an available device and OS camera permission. `--start-step ID` applies to video playback, where the recording can begin partway through a procedure.

## 4. Four execution paths

| Launch choice | Recognition | How a step advances |
|---|---|---|
| No project | Default eight-step BAS procedure. Promoted BiLSTM, ONNX preferred, optional CNN ensemble. | Confidence, entropy where supplied, temporal votes and order. Does not instantiate the BAS project evidence verifier. |
| `"library": "bas"` | Explicit BAS PyTorch checkpoint and `pipeline/procedure.py`. | Maps an action ID to a checklist item. Requires matching visual evidence. Manual steps require a dashboard click. |
| `"library": "transfer"` | ArUco IDs, paint samples, timed glove and payload trajectories, dedicated MLP and evidence tests. | Complete observed event matches the required verb and color. No manual confirmation. |
| Project with `checkpoint` and no library | Project-specific PyTorch activity model and label map. | Predicts the project's own step IDs. Generic object descriptions do not create new visual checks. |

**Choose the execution path before debugging accuracy.** The same phrase can follow different evidence rules. A white payload is available in tagged mode. There is no white payload slot in the current BAS activity features.

### Project authoring

`gui/project_setup.py` edits one instruction per line. `config/procedure.py` maps complete phrases. `config/project.py` validates the file. A project has a stable string ID, a name, an ordered nonempty list of steps and optional voice settings. Each step has a unique positive integer ID and a name. Array order determines the spoken ordinal. Relative checkpoint and voice paths resolve from the project file. A library and an explicit checkpoint are mutually exclusive.

The following is a complete small transfer project. Save it to a new file in `projects/` to change the color order or select a subset. The action strings and names must agree.

```json
{
  "id": "white-first",
  "name": "White payload inspection",
  "library": "transfer",
  "voice": {"enabled": true, "reminder_seconds": 20},
  "steps": [
    {"id": 10, "name": "Pick up the white box", "action": "pick_white"},
    {"id": 20, "name": "Check the white box", "action": "check_white"},
    {"id": 30, "name": "Throw the white box", "action": "throw_white"}
  ]
}
```

- **BAS** uses 1 approach main box, 2 open main box, 3 pick red, 4 examine red, 5 place red, 6 pick yellow, 7 examine yellow, 8 place yellow. In `projects/payload-transfer.json`, checklist item 1 references model action 3. The seal, targeted throw and white pickup are manual in that file. Project step IDs and action labels are distinct.
- **Transfer** uses `pick_red`, `check_red`, `throw_red`, `pick_white`, `check_white`, `throw_white`. Inspect and examine are accepted synonyms for check. Unsupported clauses and adjacent identical transfers are rejected. A throw into a specific target would need a target detector and arrival evidence.
- **Custom** starts from `projects/equipment-inspection.example.json`. The template references a checkpoint that must be trained. Match project ID, label meanings, IDs and window length. A classifier may also include idle label 0. An old checkpoint may lack project identity, so verify its labels. Library projects cannot be trained via the custom project trainer.

## 5. Trace one frame

```text
main.py -> HARPipeline.run() or process_frame()
  capture BGR frame + source timestamp -> resize -> RGB copy for pose
  _perceive() -> current detector observations + pose
  _frame_features() -> optional rack normalization -> shared activity feature vector
  _ingest()
    default / custom -> SampleWindow -> LSTM -> optional CNN -> state machine
    BAS library      -> track wrist contact -> LSTM -> ProcedureVerifier -> state machine
    transfer library -> tag histories -> motion classifier + evidence -> verified_transfer()
  state transitions -> logging, GUI events, voice cues and reminders
  display branch -> depth, skeleton stabilization, 3D panel or calibrated track
```

- **Entrypoints.** `main.py` validates options, loads a project and starts the UI or headless loop. Qt owns the main thread. The capture loop runs on a worker when the dashboard is active. In every mode `pipeline/playback.py` reads the source in a thread of its own, so the loop notices when a camera hangs. A bounded GUI queue carries updates. Manual requests flow back to the pipeline. `gui/dashboard.py` and `gui/qt_dashboard.py` own the dashboard. The OpenCV preview fallback cannot replace manual confirmation.
- **Timing.** `pipeline/har_pipeline.py` contains both the live loop and frame API. File playback uses frame index divided by source FPS. Camera processing uses capture time. Supply seconds explicitly to `process_frame` for non-30 FPS input. Model time and wall time differ. `reset_runtime()` clears trial state. Call `close()` on completion. Avoid carrying tracker, vote or smoothing history across clips.
- **Decision policy.** `pipeline/state_machine.py` holds the expected step, step records, recovery flags and callbacks. The standard gate is confidence ≥0.65 and entropy ≤1.4 nats when available. The buffer holds five accepted votes. The integer majority test currently needs three votes out of five. The first stable confirmation starts the step. Subsequent supporting evidence completes it. A future step triggers a hold and correction. It never grants credit for the missing action. Repeated predictions are debounced. Tagged and manual events can perform both transitions at once, so a zero-second log duration is possible.
- **BAS evidence.** `ProcedureVerifier` requires one matching payload. For pickup and examination it tracks wrists 15 and 16 with visibility ≥0.5 near the expanded box. It retains recent contact for up to 0.55 s. Pickup additionally needs center travel ≥15% of the larger box dimension. A missing or ambiguous detection can invalidate contact. A fixed camera is assumed. Seeing the main box plus an opening gesture cannot by itself guarantee lid state.
- **Output.** `pipeline/logger.py` produces text and JSONL in `logs/`. `pipeline/voice_alert.py` speaks in a worker thread. It finishes the sentence being said, then says the newest cue; older ones and the rest of an outdated cue are dropped. A priority cue (the alarm that opens a hold) stops a sentence with more than a second left. A repeat of the cue being said is ignored. The first choice is the bundled voice: `models/voice`, read by `third_party/dizione`, played by sounddevice. Then macOS say or espeak, then pyttsx3, which cannot be stopped within a sentence. A backend that fails is left for good, and its cue goes to the next one. Project options include enabled, reminder_seconds (0 disables reminders) and system_voice, which puts the system voice first. CLI voice options override the project. Fish Audio is not wired in. Network streaming is optional and disabled by default.

## 6. Perception and activity models

### Payloads and 2D pose

`pipeline/yolo_detector.py` uses `models/yolo_boxes.pt` by default with confidence 0.25. The three normalized labels are red_box, yellow_box and main_box. The adapter also maps main_box_open and main_box_closed to main_box, losing lid state at that interface. The default detector factory can fall back to HSV. A checkpoint with recorded YOLO provenance should reject that mismatch. Explicit weights are loaded directly. A sibling `.thresholds.json` file can supply class thresholds. For `yolo_boxes_basmv.pt`, red and yellow use 0.30 and main uses 0.85. Keep the profile with the weights. Alternate YOLO weights can change the activity feature distribution even if detector class names match.

`pipeline/pose_backend.py` wraps MediaPipe Tasks and older Solutions. `pipeline/upright_pose.py` searches rotated image orientations and maps coordinates back. The active classifier uses MediaPipe observations. The bundled lite and full .task files are supplied models. No verified custom fine-tuning of those bundles was established here. The hand index in a skeleton, a detected glove and a hand making physical contact are distinct observations.

### Feature contract

`pipeline/features.py` is the shared implementation for training, evaluation and runtime. `pipeline/rack_frame.py` transforms pose and object locations together. Keep the input order and temporal sampling identical across these paths.

| Slots | Meaning |
|---|---|
| 0–131 | 33 landmarks, each x, y, z, visibility. Legacy `pose132` stops here. |
| 132–140 | Three triples of center x, center y and visibility in red, yellow, main order. |
| 141–142 | Left and right wrist distance to the nearest observed box. |

The deployed `pose132+obj11` input is float32, shaped **batch × 30 × 143**. Absent box xy and unavailable distances use −1, with visibility zero. If rack normalization has no valid transform, object positions are withheld. The pose normalizer uses torso center and smoothed torso length. It tracks rack roll and 180° polarity where a rotated rectangle is available. Current YOLO detections contain axis-aligned boxes, so inspect the torso fallback before assuming that a true rack orientation was measured.

`SampleWindow` emits on a fixed 100 ms grid (sample_every 3 at nominal FPS 30). A full window spans 2.9 seconds from first to last observation. The pose can interpolate between valid detections. Discrete flags, object slots and labels use nearest samples. Backward time or a gap over 0.5 seconds clears the sample window. Model inference operates on sample arrivals. The tracker still observes incoming frames. Avoid replacing this with every third decoded frame.

### Which checkpoint actually runs

| Artifact | Function |
|---|---|
| `models/lstm_blender_core.pt` | Default metadata, label map and PyTorch fallback. Three-layer bidirectional LSTM with hidden size 256, attention and classifier. Eight outputs, 4,109,351 parameter values. |
| `models/lstm_classifier.onnx` | Preferred default activity graph. Its input is 30 × 143 and output has eight logits. |
| `models/lstm_classifier.pt` | Separate historical 132-feature artifact. Matching the ONNX filename by stem would select the wrong model. Explicitly pass the intended path to evaluation scripts. |
| `models/activity_cnn.pt` and `.onnx` | Optional eight-frame stacked RGB classifier. Enable with `--cnn-ensemble` outside projects. When both models are confident and disagree the fusion path logs uncertainty and withholds that vote. |
| `models/transfer.pt` | Independent 2,500-parameter motion MLP used only by the transfer library. |

Read `HARPipeline._load_promoted_lstm`, `_load_explicit_lstm` and `_adopt_contract` before changing paths. Projects and an explicit `--activity-checkpoint` use PyTorch. The model records pose source, feature layout, detector backend, sampling and normalization. Missing old metadata can fall back to legacy behavior. Runtime dimension checks do not prove numerical equivalence. Treat checkpoint files as trusted code inputs because some loads use `weights_only=False`.

## 7. Depth, orientation and real multi-camera reconstruction

**Keep classification and visualization separate.** The normal `HMR_BACKEND` setting is `"none"`, meaning the classifier gets MediaPipe pose features. `--viz-3d` selects a monitor path. Even a better-looking refined skeleton does not automatically change action predictions. Routing another pose source into detection or classification requires rebuilding matching training data and evaluating the change.

| Mode | Data flow |
|---|---|
| `blazepose` | Default MediaPipe world landmarks when supported. `--show-3d-panel` can load the custom RGB fallback. |
| `lift` | Canonicalized 2D xy and visibility → 99 features → hip-relative depths for 33 joints. |
| `hmr` | RGB crop regression combined with the skeleton lifter when usable. |
| `refined` | Additional rotated full-body search, fused pose, residual corrections from camera-relative and body-relative networks, timestamp-aware depth smoothing and rigid-bone display. |
| `--pose-track file.npz` | Calibrated metric reconstruction replay for the matching reference video. Replaces overlay measurements in the display path. |

### Model inventory and coordinates

- **RGB HMR** · `train/hmr3d_model.py`, `pipeline/hmr_backend.py`, `models/hmr3d_net.pt`. A 224×224 tracked RGB crop enters MobileNetV3-Small features plus a regression head. The trainer starts with ImageNet weights. The saved model has approximately **1.109 million** trainable parameters after classifier replacement. The frequently cited 2.5 million describes a different backbone configuration. The model emits 33 × 4 landmarks, with crop-local xy mapped back by the inverse affine, hip-relative depth in camera-width units and a visibility-like value. It estimates joints, without recovering SMPL mesh vertices or body shape.
- **Depth lifter** · `pipeline/depth_lifter.py`, `models/bas_depth_lifter.pt`, 100,385 parameters. Encodes xy in aspect-corrected torso axes and visibility. Centers z on the hips. The shipped fusion weight is 0.5 when both depth sources are available.
- **Residual refinement** · `pipeline/pose_refiner.py`, `models/bas_pose_refiner.pt` (1,561,699 parameters) and `models/bas_body_relative.pt` (518,755 parameters). The current refined view averages the two network outputs when valid RGB evidence is available. Missing RGB can leave the fused estimate unchanged. The renderer in `pipeline/pose_viz.py` stabilizes display joints and can hold a last good pose. Never treat held or imputed positions as new measurements.
- **Coordinate discipline** · Distinguish image pixels, normalized image xy, crop-local xy, torso-relative features, camera-width depth, camera coordinates and world metres. Preserve left/right identity under 90° and 180° rotations. Rendered perspectives of one estimate are correlated. They provide no extra triangulation baseline.

### Calibrated route

`blender/export_multiview.py` generates front, side, top and bottom videos, `rig.json` and `truth_m.npy`. `tools/reconstruct_views.py` expects ≥2 camera files with equal frame counts, known matching frame rates, correct image sizes and a single synchronized subject. Synchronization at frame zero is the operator's responsibility. Calibration contains K in pixels, world-to-camera R, translation t in metres, image size and optional OpenCV distortion. The first video is the reference.

`pipeline/multiview_pose.py` considers landmark correspondences, fits pairs, tests reprojection (default tolerance 6 pixels) and refits supported points. Check `xyz_m`, `supporting_views` and `rms_px`. Unsupported coordinates may be NaN. A SHA-256 check binds a track to its reference file. Low reprojection error alone cannot rule out matched wrong joints. Measure coverage separately from error on supported joints.

```sh
# Requires Blender with the repository's scene dependencies and ffmpeg on PATH
mkdir -p runs
blender --background --python blender/export_multiview.py -- runs/calibrated-take
python tools/reconstruct_views.py runs/calibrated-take/rig.json runs/calibrated-take/track.npz
python main.py --video runs/calibrated-take/front.mp4 --pose-track runs/calibrated-take/track.npz
```

Use a fresh export directory. A previous 12-frame synthetic test reported 34 supported major joints out of 144 and mean station-frame error of 260 mm for supported joints. See `docs/project-setup.md`. This is coverage-limited feasibility evidence.

## 8. Highest-priority engineering finding

**The current activity model performs poorly on the repository's cached BAS windows. Resolve data provenance before tuning thresholds, increasing network size or relying on the historical accuracy claims.**

I ran the shipped `lstm_classifier.onnx` and `lstm_blender_core.pt` on the saved 143-feature tensors from the merged snapshot. The label map converts model indices 0…7 to BAS labels 1…8. Each input is a saved 30-sample window. This measures top-1 classification before confidence gating and procedure logic.

| Cached data | Result observed during this handoff |
|---|---|
| `dataset/seq_blender_core_holdout` | 104/736 correct (14.13%). PyTorch and ONNX agreed on all 736 argmax decisions. Maximum absolute logit difference about 0.0000048. |
| `dataset/seq_blender_core` | 276/3,013 correct (9.16%) on archived training-side windows. No evidence these are the exact tensors used by the shipped weights. |
| Holdout groups from the build report | orient_180 36/192, orient_-60 12/158, yaw_90 1/206, pitch_60 55/180. |
| Per-label correct/total, IDs 1 through 8 | 0/79, 0/99, 8/94, 16/96, 45/100, 14/97, 13/99, 8/72. |

**Interpretation.** The tensors have matching dimensions and group IDs are disjoint across the two folders. The stored metadata lacks detector identity. Their X arrays last changed in `ae96c7e4`. The deployed checkpoint last changed in `08954205`, which describes retraining with a changed detector. Main-box visibility in these cached training tensors averages only about 0.03% of sampled positions, versus 2.33% in the holdout. The historical log `logs/real_eval_blender_core_holdout.json` records validation accuracy 0.7283, whereas the shipped checkpoint records 0.7541. The README's historical ~0.71 result came from a different evaluation context. These numbers are not interchangeable. A preprocessing or dataset mismatch is plausible. A causal diagnosis requires matched raw takes and regeneration. This check does **not** estimate live astronaut accuracy.

### Reproduce the discrepancy

Run from the application in the activated environment. Confirm the .npy files have been materialized with Git LFS first. This read-only check needs no camera or Blender.

```sh
python - <<'PY'
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from tools.promote_model import load_lstm

torch.set_num_threads(2)
net, meta = load_lstm(Path("models/lstm_blender_core.pt"))
net.eval()
session = ort.InferenceSession("models/lstm_classifier.onnx", providers=["CPUExecutionProvider"])
key = session.get_inputs()[0].name
labels = np.array([int(meta["idx_to_label"][i]) for i in range(meta["num_classes"])])
groups = set()
for folder in ("seq_blender_core", "seq_blender_core_holdout"):
    root = Path("dataset") / folder
    x, y, g = [np.load(root / f"{name}.npy") for name in ("X_sequences", "y_labels", "groups")]
    assert x.shape == (len(y), 30, 143) and np.isfinite(x).all()
    assert groups.isdisjoint(g)
    groups.update(g)
    batches = [x[i:i+32] for i in range(0, len(x), 32)]
    logits = np.vstack([session.run(None, {key: batch})[0] for batch in batches])
    pred = labels[logits.argmax(1)]
    print(folder, "correct", int((pred == y).sum()), "of", len(y))
    print("mean visibility red/yellow/main", x[:, :, [134, 137, 140]].mean(axis=(0, 1)))
    if folder.endswith("holdout"):
        with torch.no_grad():
            pt = np.vstack([net(torch.from_numpy(batch)).numpy() for batch in batches])
        print("argmax agreement", (pt.argmax(1) == logits.argmax(1)).mean())
        print("max logit difference", abs(pt-logits).max())
        for k in np.unique(y):
            print("label", k, "correct", int(((pred == y) & (y == k)).sum()), "of", int((y == k).sum()))
PY
```

### What would resolve it

1. Locate the exact raw Blender takes or regenerate a separately named cohort with recorded seeds and camera transforms. The tracked `dataset/blender_twin/` preview is different from the full `dataset/blender_core/` training tree. The latter was absent from this checkout.
2. Pin hashes for source takes, label files, pose task, detector and threshold file. Record resize, pose complexity, rotation policy, normalization, sampling cadence, label map and code revision. Capture hashes alongside checkpoints, cached sequences and reports.
3. Rebuild with the shipped default detector and `--no-cache`. Compare object visibility by color, coordinate distribution, missing-joint rates, motion around step boundaries and label alignment for the same take. Check hand-to-box distances and the rack fallback.
4. Replay a fixed video through `HARPipeline.process_frame` and compare per-timestamp features to the builder. Score the incumbent on freshly matched windows and complete sequences. Separate detector, pose, classifier and state-machine errors. Only then decide whether to rebuild the checkpoint.
5. Add a regression fixture that fails on incompatible detector identity or missing provenance in new releases. Preserve a clear legacy path for archived data. Avoid using the two suspect folders for automatic error replay until the discrepancy is resolved.

## 9. Red and white box transfer library

Source of truth is `pipeline/transfer.py`. Training lives in `train/transfer_twin.py` and `train/train_transfer.py`. Read `docs/tagged-transfer.md` for setup. Print `docs/transfer-markers.svg` on A4 at actual size. `tools/transfer_markers.py` regenerates the sheet.

| Marker | Placement |
|---|---|
| 11 | Red box, 80 mm black square centered on the broad face |
| 12 | White box, 80 mm black square centered on the broad face |
| 13 | Active glove, 60 mm black square on a flat patch |

Use a fixed unmirrored view, visible white margins and paint on both sides of each box tag. Aim for at least 40 pixels per box marker and ≥15 FPS. Keep movement broadly parallel to the image plane. The marker dictionary is OpenCV DICT_4X4_50.

1. Reject duplicate IDs, edges under 20 pixels and severely foreshortened tags. Sample six paint locations and require five color matches. The glove must also be visible and have a plausible relative marker scale.
2. Track each color independently. A missing tag, bad scale ratio or frame gap over 160 ms clears relevant history. Normalize distances in box-tag widths. Interpolate 11 samples over 0.75, 1, 1.4 and 2 seconds. Encode 47 quantities covering distance, motion, rotation and separation.
3. The shared 47 → 48 → 4 network predicts other, pick, check or throw. The verified tag and paint supply color. Require a score ≥0.85 plus independent motion rules. Accept only a single unambiguous candidate, clear histories to prevent duplicates and apply a 0.72-second cooldown.
4. `ExperimentStateMachine.verified_transfer` maps the event to an upcoming step. Future actions hold the current step. An unmatched or missing observation cannot earn completion. Recording order does not supply the predicted gesture.

| Event | Evidence in the camera | Still unverified |
|---|---|---|
| Pick | Glove approaches a nearly stationary box, stays close and box moves | Secure grip, physical force |
| Check | Box near glove turns substantially, pauses and returns | Gaze, label reading, seal integrity, result of inspection |
| Throw | Acceleration followed by glove separation and continued approximately straight box travel | Intent, safe destination, catch, exact 3D velocity |

**Synthetic training.** Sculta supplies the beveled 180 × 130 × 95 mm pair in `blender/payload_pair.sculta`. The generator uses projected silhouettes, four static Blender camera backgrounds, normalized wrist reach profiles and a cabin drag coefficient from `blender/bas_har/protocol.py`. Glove and payload motion are scripted composites. The background astronaut is not physically manipulating the rendered box. This is a low-cost supervised tracking experiment. It is not a fully coupled rigid-body and finger-contact simulation.

```sh
# Requires the calibrated take from §7 and Sculta 0.4.7
mkdir -p runs/sculta
sculta eval --strict --scene --render runs/sculta/boxes.png --out runs/sculta/boxes.glb \
  --view quad --size 640 blender/payload_pair.sculta
python -m train.train_transfer --out runs/candidate-transfer.pt --demo runs/candidate-input.mp4
python -m train.train_transfer --train 0 --out models/transfer.pt --demo runs/replay-input.mp4
```

Use a fresh trial path. Training without an explicit output targets the bundled model. The second command evaluates the shipped classifier and still generates a demonstration file. The repository reports 1,279 usable windows out of 1,280 synthetic training clips (seed 4201). Evaluation on another seed (9313) found 179/180 intended actions and zero confirmations on 140 simulated negatives. The miss was a white throw. Both splits share generator assumptions and assets. Real-world precision, marker-free operation, accidental releases, simultaneous boxes and long-session false alarms remain open questions.

## 10. Training, evaluation and release recipes

Keep trial outputs below a fresh `runs/` folder. Record the commit, dependency versions, weight hashes, source IDs, split tags, camera parameters, seeds and command line. Training with defaults can overwrite live files. Read output arguments before launching a job.

### A. Digital twin and source data

- `blender/build_scene.py` assembles the cabin, payload, camera mounts and rig. `blender/bas_har/astronaut.py`, `module.py`, `materials.py` and `protocol.py` define appearance and motion. The protocol includes hand targets, torso drift, box release and drag. `groundtruth.py` projects landmarks and equipment. `render_dataset.py` builds takes. `export_depth_takes.py` and `export_multiview.py` serve distinct evaluation paths.
- A take is one performance, potentially with several camera views. Preserve `meta.json`, frames, labels, pose arrays, camera data and take identity. Keep the same performance together across cameras and derived data. Ground-truth pose is a supervised target or diagnostic upper bound. A deployable activity model needs measured pose and detections with realistic errors.
- `dataset/bas_depth_samples.zip` and `dataset/bas_pose_refinement_samples.zip` contain cached synthetic observations and truth for depth work. They cannot replace the entire raw video corpus. `dataset/nasa_iss/` contains provenance information. Verify actual downloaded files. Real imagery without labels is useful for visual inspection and cannot establish metric accuracy.
- `simulation/space_sim.py`, `simulation/gates.py` and `end_to_end_loop.py` include simulator and regression workflows. Some use procedural or injected skeletons and simplified colored objects. Report which inputs were injected. Their pass rates do not establish performance on camera footage. The optional datagen path can use external services. Keep offline experiments on the local paths above.

### B. BAS activity model

Example recipe after obtaining a properly labeled take tree. Set SOURCE to the actual folder. Hold out whole takes and exclude scripted faults and the separate unseen camera from ordinary training.

```sh
SOURCE=dataset/blender_core
HOLDOUT=orient_180,orient_-60,yaw_90,pitch_60
mkdir -p runs/bas-trial
python tools/check_dataset.py "$SOURCE" --holdout "$HOLDOUT"
python tools/build_sequences.py --dataset "$SOURCE" --out runs/bas-trial/seq \
  --layout pose132+obj11 --pose-source mediapipe --rack-normalize --sample-every 3 \
  --holdout-tags "$HOLDOUT" --exclude-tags skip,recover,heldout_view --no-cache
python -c 'from train.train_lstm import train_model; train_model(data_dir="runs/bas-trial/seq", output_path="runs/bas-trial/candidate.pt")'
python tools/evaluate_real.py --dataset "$SOURCE" --model runs/bas-trial/candidate.pt \
  --rack-normalize --tags "$HOLDOUT" --out runs/bas-trial/holdout.json
python main.py --activity-checkpoint runs/bas-trial/candidate.pt --video recording.mp4
```

The builder writes X_sequences.npy, y_labels.npy, groups.npy, metadata and a build report. Check data length and label purity (default 0.75). Holdout arrays go into the sibling folder ending in `_holdout`. `train/train_lstm.py` uses GroupShuffleSplit when groups are present. The fallback window split leaks information for overlapping windows. Do not publish it as independent evaluation.

The LSTM CLI lacks an `--output` argument in this revision. The Python call above isolates the candidate. The CLI without a custom project can write to the active BAS path. The convenience script `tools/retrain_and_evaluate.sh` derives paths from the dataset basename, so `blender_core` can collide with tracked artifacts. `tools/evaluate_real.py` defaults to a different historical checkpoint. Always pass the intended model. `main.py --mode status` also lists a historical LSTM filename. Check the live model banner and logs.

After model review, `tools/promote_model.py` can check a PyTorch/ONNX pair, embed external data, preserve a baseline and verify logits. Try a staging folder first.

```sh
mkdir -p runs/bas-trial/staging
cp models/lstm_final_rack.pt runs/bas-trial/staging/
python tools/promote_model.py runs/bas-trial/candidate.pt --models-dir runs/bas-trial/staging
```

The default destination updates deployed files. Save a rollback copy of the current pair and its provenance before any intended promotion. The preserved historical baseline may differ from the previously deployed pair. A numerical parity test alone cannot establish improved recognition.

### C. New procedures and supervised error correction

1. Use the editor's custom model option or create a project from the equipment template. Choose a unique checkpoint. Collect several independent examples per action, including transitions, different operators and hard negatives. `tools/record_take.py` uses Space to start, numerical step keys or brackets to label, Q to save. Review the resulting take metadata.
2. Build `pose132` sequences for generic body actions. If decisions depend on equipment, define observable inputs first. An additional `required_objects` string in a custom JSON file does not add a detector or evidence gate.
3. Keep a complete set of separate audit takes. Verify project ID, class names, all label IDs and sampling metadata. Give each action long enough to fill the model window.
4. For correction, a human reviews the truth of training examples offline. Live automatic step verification remains independent of that annotation workflow.

```sh
# Replace file names and tags with the new project's actual values
python tools/record_take.py --project projects/my-project.json --out dataset/my_project --tag operator01_run01
python tools/build_sequences.py --dataset dataset/my_project --out runs/my-project-seq --layout pose132
python train/train_lstm.py --project projects/my-project.json --data runs/my-project-seq
python main.py --project projects/my-project.json --camera 0

# Example for BAS activity label 3, with distinct reviewed recordings
python tools/review_activity_clip.py train-clip.mp4 3 2 7.8 runs/corrections/train.npz
python tools/review_activity_clip.py audit-clip.mp4 3 1 5 runs/corrections/audit.npz
python tools/learn_from_errors.py models/lstm_blender_core.pt \
  runs/bas-trial/seq runs/bas-trial/seq_holdout runs/corrections/candidate.pt \
  --corrections runs/corrections/train.npz --review-audit runs/corrections/audit.npz
```

The last command assumes §8 has been resolved and the two sequence sets match that checkpoint. `review_activity_clip.py` extracts only complete windows inside a labeled interval and hashes the source. `learn_from_errors.py` updates the final classification layer, upweights mistakes and penalizes drift from incumbent outputs. Check per-label counts and the separate reviewed audit. The tool checks group and source overlap, but different encodings of the same performance can evade file-hash checks. It cannot retrain YOLO, the transfer MLP or depth models. Do not use a model's own green events as independent ground truth.

### D. Detector, RGB pose and depth

- PR #1 added `python tools/extract_real_frames.py --source recording.mp4 --interval-s 1`. Images and frame/time CSVs go under `runs/unlabeled/`. This is sampling only. Label the frames and keep all descendants of a take in the same split. `tools/pseudo_label_boxes.py` optionally uses a separate teacher and color filters. Inspect its QA sheets. `train/train_yolo_boxes.py` mixes real and synthetic labels and supports holding out a whole clip.
- For the twin detector use `blender/export_depth_takes.py --previews`, `tools/cache_depth_observations.py`, `train/train_twin_boxes.py`, `tools/calibrate_payload_boxes.py` and `tools/score_payload_boxes.py`. Calibrate thresholds on validation only. Track per-class precision and recall, especially helmet versus case confusion and occluded red boxes. Re-evaluate the downstream LSTM after changing YOLO.
- `tools/prepare_hmr3d_dataset.py --dataset ... --out ...` prepares tracked RGB crops and transforms synthetic pose truth to crop coordinates. `train/train_hmr3d.py --cache ... --out runs/hmr-trial.pt --workers 0` trains the regressor. Preserve crop policy, angle, visibility, inverse affine and units between training and runtime.
- PR #2 adapted the activity CNN loader for macOS and Windows. Custom `train/train_cnn.py --output runs/trial.pt` exports the sibling ONNX using the compatible opset 17 path. Supplying the annotated `--data` directory is necessary. This CNN is distinct from the RGB HMR model.
- Reproduce the following pose measurements without a GPU or a Blender render. The default command-line evaluator scores one refiner. The code below also evaluates the same two-model average used inside the refined view.

```sh
python -m zipfile -e dataset/bas_depth_samples.zip runs/observations
python -m zipfile -e dataset/bas_pose_refinement_samples.zip runs/observations
python - <<'PY'
from pathlib import Path
import torch
from train.train_pose_refiner import PoseRefiner, DepthLifter, score, load_takes

torch.set_num_threads(3)
a = PoseRefiner.load()
b = PoseRefiner.load(Path("models/bas_body_relative.pt"))
for split in ("refine_test", "motion"):
    takes = list(load_takes(Path("runs/observations"), split, DepthLifter.load()))
    for name, model in (("camera", a), ("body", b), ("mean", lambda x: (a(x) + b(x)) / 2)):
        report = score(model, takes, motion=split == "motion")
        print(split, name, report["joints"], report["mpjpe_mm"], report["depth_mae_cm"])
PY
```

## 11. Evidence and limits at the reference revision

These checks ran against an isolated export of the merged main application with materialized LFS data. The local environment and ignored run folders are not part of a clone.

| Check run for this handoff | Outcome |
|---|---|
| Full test suite | 95 passed, 28 warnings. Tests cover behavior and interfaces. They do not certify accuracy. |
| Tagged replay through headless launcher with speech muted | All six steps completed in order. The replay used generated marker motion. |
| Refined monitor startup, alternate detector, four input frames | MP4 written and expected model banner observed. Four frames cannot fill the BAS activity window. |
| Shipped activity graph versus PyTorch | Same top-1 on all 736 archived holdout windows. Poor agreement with labels, detailed in §8. |
| Physical equipment, live GUI, audible speech, real astronaut motion | Not independently verified during this handoff. |

**Pose re-evaluation on stored synthetic observations** · MPJPE is mean per-joint 3D position error relative to the root. Depth MAE is mean absolute depth error. Lower is better for both. These use known synthetic calibration and hip distance on visible joints, before rigid-bone rendering. The network average here does not include a fresh detection pass or the full live display loop.

| Input to the scorer | Refine test MPJPE | Refine test depth MAE | Motion MPJPE | Motion depth MAE |
|---|---:|---:|---:|---:|
| Original RGB and skeleton fusion | 434.3 mm | 24.55 cm | 375.0 mm | 14.28 cm |
| Camera-relative refiner | 325.6 mm | 19.64 cm | 225.3 mm | 11.12 cm |
| Body-relative refiner | 328.8 mm | 19.43 cm | 229.4 mm | 11.31 cm |
| Equal average | 314.4 mm | 19.14 cm | 212.9 mm | 10.57 cm |

The refine test contains 101 matched frames and 593 visible joint observations. The motion set contains 260 frames and 1,530 visible joint observations. With the average, the refine test's 90th percentile error was 636.4 mm. Filtered error in depth change on the motion set was 3.01 cm per 100 ms versus 2.93 for original fusion. Absolute error improved while temporal behavior still warrants work. Centimetre-level hand contact cannot be inferred from these results.

**Earlier detector evaluation** · `docs/bas-pose-refinement.md` reports 200/218 visible objects detected at IoU ≥0.5 and 34 false positives on a synthetic split with the calibrated BAS multiview weights. Main-box recall fell from 82/87 to 78/87 as false positives fell from 21 to 8. These are historical synthetic observations for that checkpoint. The README's real-clip mAP@50 of 0.63 is a separate detector experiment with a different metric. Never combine either with the tagged transfer recognition rate.

## 12. Next engineering work, in order

1. **Reconcile the BAS activity inputs.** Follow §8. Deliver a versioned manifest and a reproduction command that starts with raw takes and ends with matched metrics. Include an incompatible-cache test. Avoid treating the archived 14.13% or the README's 71% as a live release baseline.
2. **Build an independent evaluation set.** Collect separate operators, camera placements, rolls, lighting, suits, two similar boxes, deliberate wrong order, passive drift, hand occlusion, accidental release and placement. Record event intervals, object identity, visible evidence and unobservable outcomes. Score false confirmations per hour, missed events, wrong-color confirmations, completion order, hold recovery and time to guidance. Report counts and confidence intervals by take.
3. **Improve floating pose reliability.** Start with yaw_90, side-on torsos, inverted starts, lost wrists and left/right swaps. Compare raw measurements with rendered poses. Track per-joint 3D error, reprojection error, coverage, bone length variance, jitter and lag. Make low-confidence or unsupported joints visible as uncertain. Test calibrated views before claiming metric improvements.
4. **Validate tagged transfers on real footage.** Test marker tilt, glare, gloves, temporary loss and two boxes in view. Review the current assumption that each full gesture is visible over 0.75–2 seconds. Compare to a natural-motion baseline. Marker-free operation needs a reliable white-box detector, hand or glove tracking, persistent identity, release evidence and a rejection path for ambiguous motion.
5. **Expand procedure semantics deliberately.** Define each action's object, prerequisites, observable success, required duration, failure evidence, undo/recovery policy and voice cue. For a targeted throw, observe entry into a defined receiving region. For seal integrity, add a separate visual or instrument check. Unsupported claims should remain pending or explicitly crew-reviewed. Keep new action labels independent from checklist order.
6. **Validate offline operation and release.** On target hardware measure median and p95 latency, dropped frames, source-time gaps, memory, speech queue delay and event errors. Test with no internet after provisioning. Keep raw recordings, trial checkpoints and audit results versioned separately from deployed files.

### Change impact and test map

| Change | Start here | Regression checks under tests/ |
|---|---|---|
| Project phrases, GUI confirmation, voice | config/project.py, config/procedure.py, gui/project_setup.py, pipeline/procedure.py, pipeline/voice_alert.py | test_projects.py, test_offline_procedure.py, test_voice_guidance.py |
| Event order or tagged evidence | pipeline/state_machine.py, pipeline/transfer.py, train/transfer_twin.py | test_tagged_transfer.py, test_offline_procedure.py, negative replay clips |
| Sampling, normalization, checkpoint compatibility | pipeline/features.py, pipeline/rack_frame.py, pipeline/har_pipeline.py, tools/build_sequences.py | test_sequence_parity.py, test_sample_rate_regression.py, test_features_edge_cases.py, test_model_loading.py |
| Pose, depth or camera rig | pipeline/upright_pose.py, pipeline/pose_backend.py, pipeline/depth_lifter.py, pipeline/pose_refiner.py, pipeline/multiview_pose.py, pipeline/pose_viz.py | test_depth_lifting.py, test_pose_refiner.py, test_multiview_pose.py, test_annotate_frame_skel.py |
| Training, capture or publishing weights | train/, tools/check_dataset.py, tools/record_take.py, tools/promote_model.py | test_cnn_training.py, test_extract_real_frames.py, test_check_dataset.py, test_record_take.py, test_promote_model.py, test_retrain_and_evaluate.py |

### How to work with the owner

The owner wants an offline product that can be used from the GUI or by voice. Explain observable limitations plainly. Show a reproducible before/after example and say whether evidence came from simulation, an actual camera or stored tensors. Keep camera footage local unless sharing was authorized. Distinguish a pushed branch, a merged PR, a promoted model and a tested deployment. The user has previously asked for focused commits and reviewable PRs. Check the current request before publishing.

### Further reading

Use `docs/project-setup.md` for project and speech workflows, `docs/tagged-transfer.md` for the transfer rig, `docs/bas-perception.md` and `docs/bas-pose-refinement.md` with their results JSONs for synthetic evaluations, and `docs/BLENDER_DIGITAL_TWIN.md` for rendering. The root README, PROJECT_CONTEXT.md, EXPLANATION.md, dataset/README.md and older logs contain historical states. Resolve differences against the selected commit, loaded files, feature metadata and observed runtime behavior.
