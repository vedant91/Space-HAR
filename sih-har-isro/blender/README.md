# BAS Payload-Rack Scene — 3D asset and dataset generator

A procedurally-built Bharatiya Antariksh Station science module, a rigged
crew member in station clothes or a pressure suit, and the 8-step payload
protocol animated in 3D — rendered from fixed payload cameras with **exact
per-frame ground truth**.

> **Renders made before 22 December 2026 are invalid.** The suit did not follow
> its skeleton, boxes inside the closed container were labelled as visible, and
> face points sat on the back of the head. Do not train on them or score with
> them. `render_dataset.py` now refuses a take whose picture and labels differ.

Everything is generated from code. There are no binary `.blend` assets to
drift out of sync with the pipeline: the scene, the rig, the protocol and the
ground-truth exporter all read the same constants out of
`config/experiment_config.py`.

---

## Why this exists

The repository already had a "simulation": `simulation/renderer.py` draws a 2D
OpenCV scene, and `data_generation/synthetic_pose.py` produces pose sequences
by interpolating three wrist waypoints per step. Those two are the training
data, the test data *and* the evaluation harness. Concretely, before this
work:

| Reported metric | What it actually measured |
|---|---|
| `lstm_val_acc 0.998` | Trained on `generate_dataset(seed=7)` |
| `lstm_test_acc 0.984` | Tested on `generate_dataset(seed=99)` — **the same closed-form generator** |
| `oracle_step_acc 1.000` | Ground-truth pose injected straight into the LSTM; MediaPipe bypassed entirely |
| `hsv_red_recall 1.000` | Boxes painted in colours picked to sit inside the detector's own thresholds, drawn last so nothing occludes them |

None of those numbers involve a camera, an image, or a pose estimator. The
first honest measurement — this scene, rendered, run through the real
pipeline — put the shipped LSTM at **0.000** step accuracy.

This generator exists so the project has data whose *labels come from a
different process than the thing being scored*.

---

## Quick start

```bash
# Build the scene and render one preview per payload camera
blender --background --factory-startup --python blender/build_scene.py -- \
    --preview build/preview --seed 3

# Numeric sanity checks (IK reach, solver convergence, framing, visibility)
blender --background --factory-startup --python blender/validate_scene.py -- --stride 6

# Render the dataset (resumable; see the supervisor script below)
blender --background --factory-startup --python blender/render_dataset.py -- \
    --out runs/crew_train --plan crew_train --width 900 --height 506 --samples 8

# On a machine with a flaky GPU driver, run it supervised instead:
tools/render_dataset_resilient.sh runs/crew_train crew_train 900 506 8

# Render a watchable showcase clip of the animated protocol (frames + encode)
blender --background --factory-startup --python blender/render_video.py -- \
    --out build/showcase/protocol.mp4 --frames-per-step 24 --samples 24
python tools/frames_to_video.py build/showcase/protocol_frames build/showcase/protocol.mp4 --fps 30
```

`render_video.py` renders from the cinematic `showcase` camera by default;
pass `--camera payload_a` for the real fixed-payload-camera view, or
`--sequence skip` / `recover` for the protocol-error takes. It writes an image
sequence (this Blender build has no FFMPEG muxer) and prints the exact
`frames_to_video.py` command to run next.

---

## Layout

| File | Role |
|---|---|
| `bas_har/common.py` | Mesh/bmesh helpers, bevel + smooth shading, modifier baking, action-API compatibility |
| `bas_har/materials.py` | PBR library. Owns the payload colour contract (see below) |
| `bas_har/module.py` | Module shell, four rack bays, the experiment rack, payload, lighting |
| `bas_har/astronaut.py` | Armature + arm IK + neutral body posture; the segmented pressure suit |
| `bas_har/crew.py` | Station clothes on the same armature: skin, hair, clothing, gloves or bare hands |
| `bas_har/protocol.py` | The 8 steps, in any order, as 3D hand trajectories; which hand holds which box |
| `bas_har/groundtruth.py` | MediaPipe-33 landmark export, occlusion-aware visibility, true payload boxes |
| `bas_har/render.py` | EEVEE configuration and the fixed payload-camera rig |
| `build_scene.py` | Entry point: assemble scene, preview, save `.blend` |
| `validate_scene.py` | Entry point: numeric checks |
| `render_dataset.py` | Entry point: render takes + ground truth |
| `render_video.py` | Entry point: render the animated protocol to frames for a showcase clip |

---

## Coordinate convention

```
+X   along the module axis (down the tunnel)
+Y   into the experiment rack face
+Z   the rack's own long axis
```

The rack face is the plane `y = 0`. Structure lives behind it (`y > 0`);
everything the crew touches lives in front of it (`y < 0`). The module axis
runs through `(0, -1.03, 1.0065)`, and all four rack bays are the *same* local
build rotated about that axis — so "there is no floor" is true structurally,
not just asserted in a comment.

The crew member's local frame has `+Y` = facing direction and `+X` = their own
**right**. MediaPipe landmark names are anatomical, so `groundtruth.py` maps
`.L` bones (on `-X`) to MediaPipe's *left* indices. Getting this backwards
silently mirrors every exported label and nothing downstream would catch it.

---

## The payload colour contract

`pipeline/hsv_detector.py` thresholds OpenCV HSV. The three payload colours
must land inside those exact bands **after** the render's view transform:

| Object | Rendered OpenCV HSV | Config band |
|---|---|---|
| `red_box` | H 0, S 239, V 219 | H ≤ 10, S ≥ 120, V ≥ 70 |
| `yellow_box` | H 24, S 239, V 240 | H 20–35, S ≥ 100, V ≥ 100 |
| `main_box` | S 3, V 232 | S ≤ 30, V ≥ 200 |

**Dataset frames are rendered with the `Standard` view transform, not
Blender's default AgX.** AgX is a filmic tone map that deliberately
desaturates saturated colour; pure red comes out of it around S≈0.55 and falls
*outside* the detector's S ≥ 120 floor at the highlights. Rendering the
dataset through AgX would have silently halved HSV recall and looked like a
detector bug. `materials.verify_payload_hsv()` asserts the contract and
`render_dataset.py` records the result in every take's `meta.json`.

AgX is still used for showcase stills (`--showcase`), where fidelity to the
detector does not matter and filmic highlight roll-off looks better.

### Distractors

Real ISS handrails are a pale anodised gold that sits very close to
`HSV_YELLOW`. `--distractors` controls this deliberately:

- `none` — nothing in frame near the payload bands. Best case.
- `moderate` *(default)* — realistic warm cable ties and caution placards. A
  detector that only works in an empty world is not evidence of anything.
- `harsh` — ISS-accurate gold handrails. Use this to quantify how much of the
  reported yellow recall is an artifact of a clean scene.

---

## Ground truth

Per camera, per take:

```
take_XXXX/<camera>/pose_2d.npy      (T, 132)   MediaPipe convention, x/y/z/visibility
take_XXXX/<camera>/pose_world.npy   (T, 33, 3) metric world-frame joints
take_XXXX/<camera>/labels.npy       (T,)       step id per frame
take_XXXX/<camera>/payload.json                true pixel bbox + visible fraction
```

`pose_2d` uses MediaPipe's own convention: `x, y` normalised with origin at
top-left, `z` relative to the hip midpoint in roughly `x` units.

`meta.json` adds `held`: per frame, the hands (`L`, `R`) really on the red and on
the yellow box, and `outfit` and `look` for who is in the picture.

**Visibility is ray-cast, not assumed.** A landmark is a joint *centre* inside
the body, so its own limb is always in the way. It counts as visible when the
first thing the camera meets there is that same body part; a box, the rack, the
other arm or the torso in front hides it. A box's `visible_fraction` is the
share of its camera-facing surface the camera really sees, and `visible` means
at least 15% of it. (Until 22 December 2026 anything within 16 cm counted as
visible, so a box inside the closed container was labelled as seen, and a
detector trained on that learned to report it there.)

Verify any take visually:

```bash
python tools/overlay_pose.py --take dataset/blender/take_0000 --frames 10,70,120
```

---

## The crew member

A 1.71 m figure on a 19-bone armature, with one of two surfaces on the same
skeleton and the same motion (`outfit`):

- `suit`: **rigid suit segments**, which is what a pressure garment is: hard
  upper torso, hard helmet, soft limb sections separated by convolute
  (accordion) rings at every joint. Each segment is weighted 100% to one bone.
- `shirt`: station clothes. Skin, hair, clothing, sleeve length and gloves or
  bare hands vary with the seed; separate fingers and thumb.

Arms are driven by two-bone IK, so a protocol step specifies *where the hand
has to be on the payload* and the arm configuration follows: the hand grips a
box from its side, the elbow hangs low and lifts only to spare the wrist, and
past 82% of full stretch the torso floats after the working hand. A take in
which a box moves with no hand on it is refused. `validate_scene.py` confirms
the solver gets there:

```
arm reach 0.538 m   max reach ratio 0.97   reach violations 0
IK convergence error ≤ 0.1 mm   landmarks off-screen: 0
```

The legs use the **neutral body posture** (NASA-STD-3001): hips flexed ~42°,
knees ~38°. A relaxed human in freefall does not hang straight, and legs
hanging vertically would put a gravity pose in every frame of a dataset whose
entire premise is that there is no gravity.

`--roll` rotates the whole crew member about the rack normal. This is the
microgravity attitude axis and the reason `pipeline/rack_frame.py` exists; it
is a first-class argument rather than something a caller has to construct.

---

## Render plans

| Plan | Takes | Purpose |
|---|---|---|
| `smoke` | 1 | 160 frames, one camera — pipeline check |
| `orientation` | 8 | Orientation sweep only |
| `study` | 12 | The plan actually rendered here: 6 orientations, 2 lighting, 2 clutter, 2 protocol-error takes |
| `core` | 18 | Adds a second camera and held-out viewpoints |
| `crew_train` | 36 | Both outfits in 18 attitudes each, three of them in another step order; 4 s steps; 10 fps |
| `crew_test` | 14 | Final measurement only: 7 other attitudes per outfit; 15 fps |

`crew_train` and `crew_test` share no seed, attitude, person or camera mount.
The mount moves a little in every take (12 cm sideways, 5 cm down to 30 cm up,
5° of roll, 8% of zoom): with one fixed mount a detector learns where in the
picture the boxes usually are.

Train/test are split **by take**, so a held-out orientation is genuinely
unseen — which is what the orientation-agnostic requirement is actually about.

### Step duration

The `crew_*` plans give a step 4 s, as in `EXPERIMENT_STEPS[*].duration_hint_sec`,
and end with 2 s of stillness so that the outcome of the last step can be seen.
`study` renders 32 frames a step, about four times too fast: positions are to
scale there, speeds are not.

---

## Performance and stability notes

This was developed on an Intel i7-8665U with **UHD 620 integrated graphics and
no CUDA GPU**, despite the config file targeting an RTX 3050. Consequences:

- **EEVEE, not Cycles.** Cycles on 8 CPU threads at 1.9 GHz is not viable for
  thousands of frames. EEVEE Next at 16 samples gives ~4 s/frame at 900×506.
- **Screen-space raytracing is off for dataset renders** (`quality="dataset"`)
  and on only for showcase stills. It is the heaviest EEVEE feature and the
  most likely to destabilise a weak GPU driver over a long unattended run.
- **The Intel driver crashes.** Sustained EEVEE work reliably produces an
  `EXCEPTION_ACCESS_VIOLATION` inside `ig9icd64.dll` after a few hundred
  frames. This is a driver fault — the same frames render fine on relaunch.
  `render_dataset.py` is therefore resumable at both take and frame
  granularity, and `tools/render_dataset_resilient.sh` restarts it until the
  run completes, aborting if an attempt makes no forward progress so a real
  failure is not hidden by a retry loop.

On a machine with a CUDA GPU, raise `--samples`, enable raytracing, and
consider Cycles for the showcase renders.
