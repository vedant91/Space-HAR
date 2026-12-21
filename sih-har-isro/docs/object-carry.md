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
(red, yellow, main box). Open-vocabulary detection (`YOLOE`) needs either a
254 MB text encoder at setup time or a drawn example box per object; neither
is integrated yet.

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
