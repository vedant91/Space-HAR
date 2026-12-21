# Object carry: pick, move and place for any named object

`pipeline/carry.py` verifies a carry without a per-procedure classifier. It
follows one named object and the crew member's forearms, and confirms:

| Event | Evidence in the camera |
|---|---|
| pick | a forearm or hand point within 0.5 object sizes of the object's box, and the object leaves the place it rested |
| move | the held object has travelled one object size from where it was picked |
| place | the object rests inside the target region, untouched, for 1 s |

Which hand does it, which object it is and which regions are involved are
parameters. Nothing is learned: the verifier has no weights. A new procedure
needs object names and regions, not new training video. A lost or ambiguous
detection never advances an event.

Status: a measured prototype, not yet wired into project setup or the live
dashboard. The detector it was measured with is the shipped payload YOLO
(red, yellow, main box). Open-vocabulary detection is measured below and is
not good enough yet to replace it.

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

So naming an object is not enough for reliable confirmations yet. What these
numbers support: steps need no training, but each *object* needs a handful of
labelled example images (the shipped detector reached 97% from rendered
examples). Measuring how few examples are enough is the next experiment.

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
