# BAS pose and payload evaluation

The custom view combines measured MediaPipe landmarks with two depth estimates. The original RGB model contains 1,108,644 trainable parameters after removal of the MobileNet classifier. The new 100,385-parameter regressor learns hip-relative joint depths from normalized 2D landmarks and their visibility. It was trained from scratch. The MediaPipe Tasks weights are the supplied bundle. All three stages produce a 33-joint skeleton. Body shape and mesh vertices remain unmeasured.

The Blender rig supplies supervision for roll, pitch, yaw, rack interaction and out-of-plane motion. The old RGB scheduler could hold a pose for one second during a reach at constant torso roll. Each new custom view uses the current skeleton and RGB crop. A weak image joint can borrow a nearby RGB estimate, and capture timestamps control depth smoothing. The step classifier receives its trained feature layout.

## One split for every model

Several networks feed one decision, so a take or clip that one of them trained on
cannot score the others. Agreed on 23 December 2026 for the box detector, the
skeleton, the step classifier and the carry check:

| Use | Twin renders (corrected suit) | Real and generated clips |
|---|---|---|
| Training | `runs/crew_train`, all takes but the six below | the other NASA ISS and generated clips |
| Choosing settings | `runs/crew_train` takes 1, 8, 13, 20, 28, 33 | |
| Scoring, once | `runs/crew_test` | `Crew-9_Science_Highlight.mp4`, `jsc2024m000183_….mp4`, `kling`, `minimax` |

One exception: the body network of `feat/skeleton-hmr` (`models/body_pose.pt`) trained
on all takes finished by 22 December, these six included. Scores of it on `crew_train`
flatter it.

The box finder trains on `cabin`, `gemini`, `pika` and six of the eight NASA clips. All
five generated clips were looked at while the step model and the finder were chosen, so
`kling` and `minimax` are no longer an independent score for either.

## Naming the step, 23 December 2026

The monitor named steps that nobody did: on eight NASA clips without a payload, in 86%
of the samples. The classifier knows eight steps and no "none of them". On the corrected
renders it was right in 25% of the windows and completed no procedure. Changed:

1. **Box finder** (`models/yolo_boxes.pt`, `3a08f07f…`), trained further on corrected
   renders, labelled frames of three generated clips and NASA cabin frames with and
   without a pasted payload; 60% new weights, 40% old.
2. **Step model** (`models/lstm_blender_core.pt`, `9f4404c6…`), positions relative to the
   payload case (`case132+obj11`). It reads arms and boxes only. Training shows the
   takes turned, mirrored and stretched, and with the two colours exchanged. A window
   between two steps is taught as the share of each: left out of training, as before,
   the model was sure of a wrong step there.
3. **One reader for the app and the scoring tools** (`pipeline/step_reader.py`): no step
   unless the case is seen in 5 of the 30 samples, and nothing is put down before it was
   picked up.
4. **Order alarm** (`pipeline/state_machine.py`): it needs 1.5 s of the same other step,
   not 0.5 s. A step in progress is done when the next one is seen. Opening the box
   proves the approach, which a recording that starts at the box never shows. Verified
   pick, move and place events still raise it at once.

**On takes the step model did not train on.** Three trainings, each without six other
takes. The first is the shipped model. Its six takes and those of the second training
were used to set the rules in 4; the third was scored once, with everything fixed.

| | Set 1, shipped | Set 2 | Set 3, untouched | All |
|---|---:|---:|---:|---:|
| Step windows right (chance 12.5%) | 93.9% | 92.8% | 93.5% | 93.4% |
| Eight-step procedures completed | 5 of 5 | 5 of 5 | 5 of 5 | 15 of 15 |
| Takes with a false order alarm | 0 of 6 | 0 of 6 | 0 of 6 | 0 of 18 |
| Wrong or shortened procedures noticed | 1 of 1 | 1 of 1 | **0 of 1** | 2 of 3 |

| The shipped app on all 28 takes (22 trained on) | Before | Now |
|---|---:|---:|
| Step windows right | 25.3% | 98.4% |
| Eight-step procedures completed | 0 of 24 | 24 of 24 |
| Payload boxes found | 89.9% | 96.3% |
| Reported payload boxes that are right | 47.2% | 90.5% |
| Hidden payload reported anyway | 62.0% | 2.7% |
| Picks shown within 1.5 s | 73.2% | 91.1% |

| Footage that is not a render | Before | Now |
|---|---:|---:|
| NASA, no payload: samples with a step named | 1871 of 2184 | 0 of 2184 |
| NASA: steps confirmed by mistake | 11 | 0 |
| Generated clips: right step named | 68 of 235 | 55 of 235 |
| Generated clips: wrong step named | not counted | 33 of 235 |

**Limits.**

- **A step left out can go unnoticed.** Take 17 goes from picking to placing without
  examining. The model that had not seen it read "examine" for 1.4 s in between and
  called the procedure complete. A real step can be read as briefly, so no waiting time
  separates the two. It is the only take of its kind; this needs more of them.
- On generated clips the app mostly names nothing, and a third of the names are wrong. In
  `cabin` the hand reaches for red between two boxes close together and the model says
  yellow (30 of 48 samples).
- The box finder trained on the takes of sets 2 and 3. `runs/crew_test` is not rendered.
- The case rule was set on the NASA clips it is reported on. No footage shows an
  astronaut idle next to the case, so nobody knows what is named then.
- Putting a box down is seldom seen by the carry check (2 of 20).
- The old 68 were partly luck: the finder of that day took a server rack for the case.

To repeat it, from `sih-har-isro`:

```sh
python tools/export_yolo_labels.py --help      # labels for the renders
python tools/export_clip_boxes.py --clips runs/body_benchmark --cabin <NASA frames> --out runs/crew_boxes/real
python train/train_twin_boxes.py <data.yaml> <work> --epochs 10 --imgsz 640 --mix 0.6
python tools/build_sequences.py --dataset runs/crew_train --out runs/crew_steps/seq50 --rack-normalize --open-case-views --purity 0.5
python train/train_lstm.py --data runs/crew_steps/seq50 --out runs/crew_steps/steps.pt --val-takes 1,8,13,20,28,33
python tools/promote_model.py runs/crew_steps/steps.pt
python tools/evaluate_system.py runs/crew_train --out runs/crew_steps/score_all.json --no-speed
```

Sets 2 and 3: `--val-takes 3,6,12,16,24,29` and `2,5,14,17,25,31`.

## How many readings a second, 26 December 2026

The step model learned at ten pictures a second. A slow or busy computer reads fewer. To see
what that does, the stored poses and boxes of all 28 `runs/crew_train` takes were replayed
with readings left out, up to 30% uneven, six times at each rate:

| Readings a second | Runs in order followed to the end | Runs in order with a false alarm | Alarm in runs that leave steps out |
|---|---:|---:|---:|
| 1.5 | 0 of 144 | 0 | 0 of 24 |
| 2 | 0 of 144 | 16 | 0 of 24 |
| 2.5 | 114 of 144 | 29 | 20 of 24 |
| 3, 3.5, 4 and 6 | 144 of 144 | 1 at each | 24 of 24 |
| 8 and 10 | 144 of 144 | 0 | 24 of 24 |

No step was confirmed before it began, at any rate. The object check found 83% of the picks at 3
readings a second, 88% at 5, 91% at 10 and 11% at 2. The marker check, on its sample video, knew all
6 movements from 9 a second on, 5.2 at 8, 1.6 at 7 and none at 5.

So the program stops judging steps below 4 readings a second (`MIN_READINGS_PER_S`), below 8 with
markers, counted over the last three seconds. It goes on at a quarter more. Meanwhile it confirms
nothing, raises no alarm, and says so on the console, by voice and in the log. In 420 replays at 1.5
to 3.5 a second the finished program confirmed nothing wrongly and raised no alarm. In 364 replays at
4.5 to 10 it never stopped, followed every run in order to the end, and raised the alarm in every run
that leaves steps out.

**The sample with step 3 left out is harder than a real mistake.** It is cut together from one complete
run. Right after the cut the red box lies where only the steps left out could have put it; when the
crew really leaves them out, it is still in the main box. The sample was played at full speed as it is
and with 23 slight changes: light up to 10%, position up to 1%, compressed again. The program confirmed
step 3 wrongly in 18 of the 24. In the same 24 versions of `take_0033`, whose crew really does steps 6
to 8 before 3 to 5, it did so in 0 and raised the alarm in all. The step model trained on neither.

Weak spots: renders only; 22 of the 28 takes were in the step model's training; the poses were
found on every picture and only then thinned out.

## Which skeleton the decisions should read, 23 December 2026

**Synthetic renders only (corrected suit), development takes.** The live pose stage
(`pipeline/upright_pose.py`) ran on every frame of the 28 finished `runs/crew_train`
takes, once with MediaPipe as shipped, once with a stock `yolo26s-pose` network in its
place. Neither has trained on these renders. `yolo26s-pose` has no finger points; they
continue the forearm past the wrist.

| Shoulders, elbows and wrists within 1/4 torso length | MediaPipe | yolo26s-pose |
|---|---:|---:|
| Station clothes, body rolled up to 50 degrees (7 takes) | 70% | 90% |
| Station clothes, 60 to 95 degrees (4) | 16% | 27% |
| Station clothes, more than 95 degrees (4) | 50% | 77% |
| Spacesuit, up to 50 degrees (8) | 40% | 70% |
| Spacesuit, 60 to 95 degrees (3) | 5% | 14% |
| Spacesuit, more than 95 degrees (2) | 18% | 21% |

**What the step classifier makes of it.** The first version of this part was wrong: it gave
every box an upright frame, which the live detector never does (`Detection.rect` is always
`None`), and concluded that MediaPipe's skeleton adds nothing. Measured again with features
as the live system builds them: 22 training takes, six scored, exact visible boxes, 14
epochs, last weights, mean and range over three random starts.

| Features relative to | Skeleton | Station clothes (3 takes) | Spacesuit (3 takes) |
|---|---|---:|---:|
| the picture | none, boxes only | 71% (70-72) | 68% (68-69) |
| the body, shipped until then (`pose132+obj11`) | MediaPipe | 75% (68-80) | 75% (70-78) |
| | yolo26s-pose | 93% (92-95) | 67% (64-70) |
| | true skeleton | 96% (93-100) | 76% (72-80) |
| the payload case, new (`case132+obj11`) | MediaPipe | 91% (88-93) | 81% (81-82) |
| | yolo26s-pose | 93% (92-95) | 71% (69-73) |
| | true skeleton | 99% (99-100) | 98% (98-99) |

Six takes are few, so all 28 were scored in five rounds, each take by a network that did
not train on it. One random start per round, mean over takes:

| Features relative to | Skeleton | Station clothes (15 takes) | Spacesuit (13 takes) |
|---|---|---:|---:|
| the picture | none, boxes only | 68% | 71% |
| the body, shipped until then | MediaPipe | 72% | 74% |
| | yolo26s-pose | 75% | 73% |
| the payload case, new | none, boxes only | 79% | 83% |
| | MediaPipe | 84% | 87% |
| | yolo26s-pose | 90% | 84% |
| | true skeleton | 98% | 95% |

The new layout gives MediaPipe 12 points more (95% range 8 to 16) and yolo26s-pose 13
(7 to 20). In that layout yolo26s-pose leads by 6 points in station clothes (1 to 11); in
the suit the two are not told apart (-9 to 4). MediaPipe adds 4 points to the boxes alone
(-1 to 8), which is not certain. A perfect skeleton would add about 10 to 12 more.

YOLO boxes have no angle, so `pipeline/rack_frame.py` takes its frame from the torso. When
nobody is found, or the body points at the camera, every feature becomes zero, the boxes'
too: in 16% of suit frames with yolo26s-pose, 0.2% with MediaPipe. The new layout hangs the
same 143 numbers on the main box. The shipped model uses it since 23 December.

Limits: synthetic development takes, exact boxes, one viewpoint. A wrong case detection
shifts everything; "Naming the step" above has the scores with the real detector.

On 143 frames of real NASA ISS video with hand boxes drawn by an AI model (Claude) before
any network was run, MediaPipe finds 72 of 154 hands and reports a hand on 43 of 56
frames that show none; yolo26s-pose finds 111 of 154 and reports 9 of 56. MediaPipe had
its picture turning here, yolo26s-pose one look at the frame as it is.

`BodyView`, the tracker behind the 3D body on `feat/skeleton-hmr`, is made for drawing:
it shows somebody only when two networks agree. On take 20 (suit lying on its side) that
is never, on take 28 (suit leaning towards the camera) in a third of the frames. The
decisions therefore need a per-frame source, not that tracker.

## Running the models

From `sih-har-isro`, with model weights materialized by Git LFS, run the fused view with the twin-trained detector.

```sh
python main.py --mode pipeline --camera 0 --viz-3d hmr --detector-weights models/yolo_boxes_twin.pt
python tools/render_har_video.py --video clip.mp4 --out monitor.mp4 --viz-3d hmr --detector-weights models/yolo_boxes_twin.pt
```

Use `--viz-3d lift` for the skeleton-only depth model or `--viz-3d blazepose` for the MediaPipe world view. Without the option the monitor shows the [3D body](body-3d.md). The original payload detector remains the default for existing callers. The new YOLO checkpoint was fine-tuned for 24 epochs using the visible payloads in the rendered views.

## Results

> **Correction, 23 December 2026.** Everything below was measured on renders in which the
> suit did not follow its skeleton ([object-carry.md](object-carry.md), first note), and
> the twin-trained models almost certainly learned from them. Do not quote it.

Training used 42 animations with 2,724 labelled poses and 357 corresponding RGB observations. Nine separate validation animations supplied 76 RGB observations for checkpoint selection. Epoch 3 of 100 gave the best skeleton-only validation depth. Validation selected an equal blend of skeleton and RGB depth. A 12-take audit used new animation seeds, mixed attitudes, three lighting conditions and four camera mounts. Both depth estimators produced usable inputs on 99 of its 100 RGB frames.

| Audit measure | Existing RGB depth and MediaPipe xy | Fused BAS pose |
|---|---:|---:|
| Mean absolute depth error | 21.34 cm | 20.74 cm |
| Root-relative mean per-joint position error | 439.5 mm | 408.7 mm |
| Visible body joints within half a projected torso length | 25.2% | 35.2% |

The pose comparisons use the same 497 visible joint observations from shoulders through ankles. PCK also requires predicted visibility of at least 0.15. The metric reconstruction uses the known Blender hip distance and camera calibration to unproject each prediction. Live display uses an estimated torso scale. The skeleton-only model reached 22.30 cm depth error. Across individual audit takes, fused depth error ranged from 8.5 to 38.1 cm. Left and right wrist depth errors averaged 29.4 and 30.1 cm.

Four additional motion takes supplied 260 frames 100 ms apart. Smoothing reduced the fused model’s mean error in frame-to-frame depth change from 5.72 to 2.93 cm per interval. With the same filter the RGB depth baseline reached 2.78 cm. Filtered fused depth error was 14.04 cm against 11.12 cm for filtered RGB, while fused 3D joint error was 373 mm against 410 mm for RGB. These measurements precede the final rigid-bone display pass. The audit table uses individual unfiltered frames.

| Payload at IoU ≥ 0.5 and confidence ≥ 0.25 | Existing correct / visible | Twin model correct / visible | False positives, existing → twin |
|---|---:|---:|---:|
| Red box | 43 / 66 | 45 / 66 | 2 → 14 |
| Yellow box | 38 / 92 | 77 / 92 | 24 → 23 |
| Main box | 83 / 100 | 100 / 100 | 4 → 0 |
| All classes | 164 / 258 | 222 / 258 | 30 → 37 |

All-class precision increased from 84.5% to 85.7%. The red-box precision regression matters for applications that act on a single detection. The audit measures synthetic performance on one astronaut rig. A NASA clip exercised the file capture path and a generated astronaut clip exercised video export. Neither clip supplies metric 3D ground truth. [Per-take results and joint errors](bas-perception-results.json)

## Reproducing the measurements

The archive contains exact per-take poses, camera scales, measured landmarks and RGB HMR outputs for training, validation, audit and motion evaluation. Unpacking it is sufficient to train or score the depth model without Blender.

```sh
python -m zipfile -e dataset/bas_depth_samples.zip /tmp/bas-depth
python train/train_depth_lifter.py /tmp/bas-depth --evaluate --split audit
python train/train_depth_lifter.py /tmp/bas-depth --evaluate --split motion
python train/train_depth_lifter.py /tmp/bas-depth --out /tmp/bas-depth-fit.pt
```

To regenerate the images and detections, use the repository’s Blender scene builder. These runs used Blender 4.3, Python 3.11, MediaPipe 0.10.21 and Ultralytics 8.4.215. The detector evaluator matches predictions one-to-one with ray-tested visible objects. Boxes projected behind opaque objects do not enter its recall denominator.

```sh
blender --background --python blender/export_depth_takes.py -- --out /tmp/bas-rendered --previews
python tools/cache_depth_observations.py /tmp/bas-rendered
python train/train_twin_boxes.py /tmp/bas-rendered /tmp/bas-yolo
python tools/score_payload_boxes.py --dataset /tmp/bas-rendered/audit --weights models/yolo_boxes_twin.pt
```
