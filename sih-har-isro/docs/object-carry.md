# Object carry: pick, move and place for any named object

> **Correction, 22 December 2026: the renders were wrong.** `blender/bas_har/common.py`
> `join()` dropped the vertex groups that tie the suit to its skeleton, from the first
> Blender commit (`fbfd5e54`) until this date. The rendered astronaut stood rigid with
> its arms hanging while the boxes floated by themselves, and the labels described the
> reaching skeleton nobody could see. Every render-based number on this page, except in
> the two sections on corrected renders, was measured on such images, and models trained
> from `blender/` renders almost certainly learned from them. In particular "hand
> tracking finds 38% of wrists" compared the tracker with hands that were not in the
> picture. Renders are now refused when suit and skeleton differ by more than 1 cm.
> Re-render, retrain and re-measure before quoting anything here.

`pipeline/carry.py` verifies a carry without a per-procedure classifier. It
follows one named object and the crew member's forearms, and confirms:

| Event | Evidence in the camera |
|---|---|
| pick | a forearm or hand point within 0.5 object sizes of the object's box, and the object leaves the place it rested. Taken out of something closed: it was not seen anywhere for 1 s, then appeared inside its source region and moved half its size away from there, with a hand on it |
| move | the held object has travelled one object size from where it was picked |
| place | the last touch was inside the target region, every hand that was on or near the object was then seen clear of it for 0.2 s without a break, and it rests there for 1 s |

Which hand does it, which object it is and which regions are involved are
parameters. Nothing is learned: the verifier has no weights. A new procedure
needs object names and regions, not new training video. A lost or ambiguous
detection never advances an event.

An object inside a closed container cannot be seen resting, so until 22 December
2026 a pick from one was confirmed only because the shipped detector reports
boxes inside the closed container (79% of the frames in which one is completely
hidden). The second pick rule needs no such luck. It is not met by a lid opening
over the object, by an object put back, by one that drifts out with no hand on
it, or by a gap in the video (`tests/test_carry_project.py`).

Status: wired into project setup as the `carry` library (docs/project-setup.md,
"Name your own objects"); measured below on renders only, not on a real camera. The detector it was measured with is the shipped payload YOLO
(red, yellow, main box). Open-vocabulary detection is measured below and is
not good enough yet to replace it.

## On the corrected renders, 23 December 2026: when a hand has let go

**Synthetic only.** The 28 finished takes of `runs/crew_train` (15 in station clothes,
13 in the spacesuit, two boxes each). The boxes are the exact visible ones with 1 px of
noise, so this tests the hands and the rules, not the detector. Development data: the
rule was changed while looking at it. `runs/crew_test` is untouched.

Any clearly visible wrist away from the box used to count as the release, the other
hand's too. With the holding hand hidden behind the box, the free hand in plain view was
enough to confirm a place. Now the hand that may hold it must itself be seen clear.

| Before → after, hands from | Picks | Moves | Places in time | Places reported before the release can be seen | False events |
|---|---:|---:|---:|---:|---:|
| the renderer (true hands) | 56 → 56 of 56 | 56 → 56 of 56 | 18 → 18 of 20 | 0 → 0 | 1 → 1 of 416 |
| MediaPipe, as deployed | 53 → 53 | 54 → 54 | 1 → 2 | 19 → 9 | 3 → 3 |
| yolo26s-pose in the same pose stage | 55 → 55 | 55 → 55 | 7 → 8 | 9 → 6 | 4 → 3 |

- 20 of the 56 places can be seen at all: in the others a glove stays at the box, or the
  video ends first.
- A place "before the release can be seen" is true by luck. The hand was reported clear
  of the box while it was still there. It counts as neither confirmed nor false.
- A false event is a place while the box moves or a hand still holds it, a pick before
  the box moves, a place in the other region, any event for a box carried back, or one
  with the hands taken out of the evidence.
- The twin cannot show the failure that was fixed: its crew always lets go as the box
  comes to rest. `test_the_other_hand_seen_away_is_not_a_release` reproduces it.
- **The price.** A hand that is reported at the box once and never seen again blocks the
  place, and the crew has to confirm the step. With MediaPipe 15 places are reported
  instead of 25; the ten lost ones were true, but came before the release could be seen.
- **Still open.** A wrist confidently reported in the wrong place for 0.2 s (MediaPipe,
  take 24: "placed" 6.7 s before the hand let go), a hand-over to a hand that was never
  seen at the box, and a small object held at the fingertips.

Three more faults of the same check, found by attacking the new rule with made-up
sequences, each now with a test:

- The release was counted in frames. At 30 FPS a wrist wrong for 0.1 s was enough, and
  single wrong frames added up over the whole hold.
- A box touched once by a hand the tracker then lost, which drifted off by itself and
  settled elsewhere, was "picked" and "moved" by the next hand that touched it.
- A move that came too early was discarded with the box still in the hand, for example
  when a crew check stands between pick and move. The next frame ended in an error that
  stopped the live loop and left the window frozen.

So the hands are the limit, not the rules: [which skeleton they should come from](bas-perception.md#which-skeleton-the-decisions-should-read-23-december-2026).

## MediaPipe Hand Landmarker, 22 December 2026

`hand_landmarker.task` (7.8 MB, sha256 `fbc2a300...`, 14 ms a crop on CPU), kept out of
git in `runs/weights/`. Measured on 175 frames of the 8 audit attitudes rendered with
the corrected suit (192 visible wrists), then by eye on unlabelled footage.

| Corrected renders, bulky glove | Within half a torso | Within a quarter |
|---|---:|---:|
| Body tracker wrist (deployed, pose lite) | 58% | 31% |
| Body tracker wrist, pose full | 55% | 28% |
| Hand model, whole frame | 1% | 0% |
| Hand model, zoomed on the body tracker's wrist | 3% | 1% |
| Hand model, zoomed on the true wrist | 7% | 5% |

| Unlabelled footage | Frames where it reports a hand |
|---|---:|
| 5 AI clips, spacesuit gloves | 0-6% |
| 8 real NASA ISS clips, bare hands or thin gloves (320 x 180) | 113/222 in the best, 7/510 in the worst |

It cannot see bulky pressure-suit gloves, even perfectly cropped. It does work on real
station crew with bare hands and thin blue gloves, so the code is not the cause; the
NASA rates are not recall, many of those frames show no hand and a few hits are wrong.

## Correction, 22 December 2026: hand evidence

**The carry results further down this page were too generous.** They counted a
move or place confirmed from the box alone. With the recorded boxes unchanged
and the hand evidence removed after the pick, that verifier still confirmed a
move or place in 15 of 15 audit carries, and again in 15 of 15 with a hand seen
in a far corner. Its "0 / 16 false places" only tested the wrong tray.

Now travel counts only while a hand is associated with the object, a place needs
the last touch inside the region and the hand then *seen* clear of it, and an
event that comes before its step is discarded and must be performed again.
Same 8 audit takes; settings chosen on the core takes:

| Audit takes | Before | Now | Now, with the renders' true hand positions |
|---|---:|---:|---:|
| Picks within 1.5 s | 8 / 16 | 8 / 16 | 13 / 16 |
| Moves | 15 / 16 | 13 / 16 | 14 / 16 |
| Observable places | 5 / 6 | 2 / 6 | 5 / 6 |
| False move or place, hand lost after the pick | 15 / 15 | 0 / 13 | 0 / 14 |
| False move or place, hand seen elsewhere (free drift) | 15 / 15 | 0 / 13 | 0 / 14 |
| False place in the other tray | 0 / 16 | 0 / 16 | 1 / 16 |

- The lost recall is mostly hand tracking: with true hands the same rules reach
  5 / 6 places and 13 / 16 picks. Wrists are the next thing to improve, not these thresholds.
- The one false place with true hands is open: a box held still for examination
  while every hand point projects clear of it. One camera cannot rule that out.
- The place clock now starts when the true hand is first clear of the box. The
  gloves hover for about 3 s after letting go, and no camera sees a release
  sooner. Two places became unobservable (6, not 8). This scoring change was made
  after seeing results; both columns use it. The release margin was also added
  after an audit case showed the hole, so the audit is no longer fully untouched.

- Reaching for the next object while a glove still hovers over the last one is
  correct work, so an event waits up to 5 s for the place before it to finish
  verifying instead of raising an out-of-order hold.

### Baseline for every layer

`python tools/evaluate_system.py runs/blender_audit_r1 --out runs/system_eval/today.json`
(about 20 s once perception is cached; `--compare` prints an earlier run beside it).
Ranges are 95% bootstrap over takes.

| 8 audit takes | Now | Range | MVP target |
|---|---:|---:|---:|
| Payload found | 97.2% | 94-99% | 95% |
| Payload boxes that are right | 97.5% | 95-99% | 95% |
| Visible wrists reported visible | 50.2% | 40-61% | 90% |
| Visible wrists within half a torso | 38.3% | 21-59% | 90% |
| Activity windows right | 57.9% | 44-72% | 90% |
| Eight-step procedures completed | 2 / 8 | 0-62% | 90% |
| Unsupported carry events | 0 / 90 | 0-3.3% | 1% |
| Live speed on this Mac | 18 FPS, p95 56 ms | | 20 FPS, 150 ms |

## Open-vocabulary detection (YOLOE-26s)

Files, kept out of git under `runs/weights/` (Ultralytics assets v8.4.0):
`yoloe-26s-seg.pt` (31 MB, sha256 `48f24206…`) and its text encoder
`mobileclip2_b.ts` (254 MB, sha256 `35d7f213…`).

- **Offline, and the encoder stays on the ground.** Object names are encoded
  once when a procedure is written (1.2 s for three names on this Mac), then
  `set_classes` + `save` give a 31 MB model that reloads and runs with no
  encoder present. The station needs only that file.
- **Footprint.** About 125–150 MB of GPU memory and 18 ms a frame at 640 px
  on an Apple M1 Pro GPU (Metal); the shipped payload YOLO uses about 10 MB.
  An NVIDIA card adds its own CUDA context, not measured here.
- **Accuracy on the renders is far below the trained detector.** Red box,
  recall at IoU ≥ 0.5 on the core takes:

  | Detector | Red box recall |
  |---|---:|
  | shipped payload YOLO (trained on these renders), conf 0.25 | 186 / 192 (97%) |
  | YOLOE, text "red box", 640 px, conf 0.25 | 8 / 192 (4%) |
  | YOLOE, best of 4 wordings × 2 sizes × 2 thresholds | 23 / 64 (36%) |
  | YOLOE, one example box drawn on another take, best setting | 17 / 46 (37%) |

  On four frames of the AI-generated clips (by eye, no labels) it found the
  red and yellow boxes in one, missed a held red box in another, missed the
  large white cooler entirely and labelled mission patches "astronaut".

So naming an object is not enough for reliable confirmations yet.

### Few labelled examples (`train/experiments/fewshot_objects.py`)

YOLOE-26s adapted with N labelled frames per box, taken only from the core
takes; scored on every 15th frame of the 8 audit takes (353 frames with the
red box visible, 529 with the yellow). Recall at IoU >= 0.5; false boxes are
detections matching no true box. One random draw (seed 0) per size.

| Detector | Training frames | Red recall | Yellow recall | False boxes (red / yellow) |
|---|---:|---:|---:|---:|
| shipped payload YOLO (thousands of rendered frames) | — | 0.938 | 0.987 | 48 / 8 |
| YOLOE, names only | 0 | 0.187 | 0.176 | 1 / 26 |
| YOLOE linear probe, 5 per box | 7 | 0.204 | 0.189 | 2 / 10 |
| YOLOE linear probe, 10 per box | 15 | 0.275 | 0.221 | 8 / 22 |
| YOLOE linear probe, 20 per box | 31 | 0.317 | 0.236 | 29 / 93 |
| YOLOE linear probe, 50 per box | 67 | 0.320 | 0.248 | 45 / 168 |
| YOLOE full fine-tune, 5 per box | 7 | 0.122 | 0.144 | 0 / 4 |

- Linear probing (only the class-scoring layers train) plateaus near 32% / 25%
  and adds false boxes as examples grow. It re-scores the boxes YOLOE already
  proposes; it cannot add the small boxes YOLOE never proposes.
- Full fine-tuning did not fit on this Mac: the 10-example run reached epoch
  18 of 60 after 90 minutes with a validation mAP of about 0.001, and was
  stopped. 20 and 50 were not attempted.
- So on these renders, 50 labelled frames through YOLOE are not a substitute
  for the trained detector. The trained detector's 94% came from far more
  examples, at a tenth of YOLOE's size.

### A small plain detector from general weights (YOLO11n)

YOLO11n (2.6 M parameters, `yolo11n.pt` v8.4.0, sha256 `0ebbc80d…`, general
COCO pretraining, no payload classes), every layer trained for 60 epochs on the
same frames; about 3 minutes per run on this Mac's GPU. Each model's confidence
threshold was chosen on 40 core-take validation frames (best F1), then scored
once on the audit takes. One random draw per size.

| Training frames per box | Threshold | Red recall | Yellow recall | False boxes (red / yellow) |
|---:|---:|---:|---:|---:|
| 5 | 0.4 | 0.085 | 0.771 | 151 / 280 |
| 10 | 0.6 | 0.586 | 0.664 | 64 / 135 |
| 20 | 0.7 | 0.544 | 0.843 | 0 / 21 |
| 50 | 0.6 | **0.722** | **0.907** | 18 / 8 |
| shipped detector (thousands of frames) | 0.25 | 0.938 | 0.987 | 48 / 8 |

This is what matters downstream: the 50-per-box model run through the carry
verifier on the same 8 audit takes gives pick 7 / 16 (shipped detector 8 / 16),
move 14 / 16 (15 / 16), place 6 / 8 (6 / 8) and 0 / 16 false places on decoy
regions (0 / 16). The verifier was tuned with the shipped detector and not
re-tuned for this one.

So a new object needs on the order of 50 labelled frames, not thousands, for
the carry checker to work about as it does with the fully trained detector, on
renders. 5 to 20 frames is not enough and is unstable (thresholds drift from
0.4 to 0.7 between sizes). Labels here are the renders' exact boxes; hand-drawn
boxes will be noisier. Real photographs of real objects are untested.

Reproduce: `train/experiments/fewshot_objects.py --shots 5 10 20 50 --modes yolo`,
then `fewshot_threshold.py 5 10 20 50` and `fewshot_carry.py 50 0.6`.

Not tried: more than one random draw per size; CUDA hardware; hand-labelled
frames; a larger input size.

## Measured

Everything below is **synthetic Blender renders**, through the live perception
(shipped detector and MediaPipe, upright search on). Regions are each box's
resting place at the start and end of the take, grown by one box size, as an
operator would draw them. A decoy run gives the same box the *other* box's
destination; a place there is a false confirmation.

Settings were chosen on the 5 `runs/blender_core_r2` takes (seeds shared with
the `core` plan) and scored once on the 8 `runs/blender_audit_r1` takes
(unseen seeds and attitudes). Reproduce:

```sh
python tools/evaluate_carry.py runs/blender_core_r2 runs/blender_audit_r1 --out runs/carry_eval.json
```

Audit takes, 16 carries, before and after on the same takes:

| | BAS classifier + state machine | Carry verifier |
|---|---:|---:|
| Red pick confirmed | 4 / 8 | 7 / 8 before the true place; 3 / 8 within 1.5 s of first movement |
| Red place confirmed | 2 / 8 | 6 / 8 |
| Yellow pick confirmed | 2 / 8 | 8 / 8; 5 / 8 within 1.5 s |
| Yellow place | 2 / 8 | not scorable: every video ends 0.1–0.2 s after it |
| False place on a decoy region | not measured | 0 / 16 |

Pick latency on the audit: median 1.37 s after the box first moves (one pick
0.66 s early, two 3.8–4.5 s late). The box sits inside its container until it
is lifted out, so it is first detected after it has started moving. The 1.5 s
window was set before any result; it is reported unchanged.

The BAS column requires its steps in order, so one early stall blocks every
later step; its confirmations are not checked for timing.

## What limited it

- **Hand position on a bulky suit.** On these renders MediaPipe reports the
  wrists visible in 21% of frames, with a median error of 0.16 image widths.
  Contact therefore uses the whole forearm chain (elbows to fingertips) at any
  visibility. Wider contact zones were worse: a hand hovering near the box
  counted as holding it, so the box never registered a resting position
  (sweep on the core takes: pick 8 / 10 at 0.5 sizes, 1 / 10 at 3 sizes).
- **Objects the detector loses in the tray.** On `yaw_90` and `pitch_60` the
  red box is not detected once seated, so its place cannot be confirmed.
- **A hand that stays beside the placed object** delays the place
  confirmation (3.4 s on `orient_0`).
- **Out-of-plane attitudes.** Audit `pitch_45` produced no red events at all.

## Not established

- Real footage: none labelled exists here. The 6 AI-generated clips cover only
  the first steps and carry no labels.
- Objects other than the three payload boxes: needs the open-vocabulary
  detector above.
- Long-session false alarms, two people, objects passed between hands.

## A project end to end (`train/experiments/carry_project_demo.py`)

The whole flow through the real code paths, on renders: 50 labelled frames per
red and yellow box from the core takes (70 frames, exact render boxes standing
in for hand drawing), `tools/train_objects.py` (55 training frames, 15 held out,
threshold 0.2 chosen on them: held-out recall 0.96, precision 0.93), a project
written by `make_carry_procedure` with regions taken from a still of one audit
camera, then `HARPipeline` frame by frame on the 8 audit takes (seeds and
attitudes the detector never saw). Steps: pick, move, place the red box; pick,
move, place the yellow box; one crew-confirmed check.

| Audit take | Steps confirmed by the camera |
|---|---|
| roll 15, roll 120, roll -150, yaw 30, pitch -60, dim at roll 135 | 1-5 (all observable steps) |
| pitch 45 | 1-2 |
| yaw -90 | 1 |

Step 6 (yellow place) cannot be confirmed on any take: every video ends 0.1-0.2 s
after it, before the object has rested for 1 s. Step 7 is crew-confirmed by design.
No take confirmed a step that did not happen; the two failing takes held. Regions
came from one take's still and held across the others because the camera is fixed.
Real footage, hand-drawn boxes and a second camera position are untested.
