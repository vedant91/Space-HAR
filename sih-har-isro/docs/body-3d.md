# Live 3D body

The monitor finds up to four people in the frame, turns each 2D skeleton into a posed 3D human mesh
(crew clothes or spacesuit), lays the mesh over the video, and shows the same bodies in a 3D room next
to the detected boxes. It is a display: the step classifier still gets exactly the MediaPipe
features it was trained on, and a test holds that.

```sh
python main.py --camera 0                              # the monitor; --viz-3d body is the default
python main.py --pick-video                            # any video file
python tools/render_har_video.py --video clip.mp4 --out monitor.mp4
python tools/body3d_video.py clip.mp4 out.mp4          # bodies only, no activity recognition
```

`--viz-3d blazepose`, `lift`, `hmr` and `refined` still give the older skeleton views.

## How it works

| Stage | File | What it does |
|---|---|---|
| Find | `pipeline/vision_pose.py`, `pipeline/crop_pose.py` | 17 joints per person. On a Mac, Apple Vision looks first. When someone is weak or missing, it also searches shrunk and turned copies of the frame, our own joint network (`models/body_pose.pt`) adds its vote, and the answers are fused. On other machines our network works alone. It looks at the people `models/yolo11n.pt` finds, and where somebody just was. |
| Believe | `pipeline/body_view.py` | Solar panels, coastlines and large hands can pass for bodies. So our network looks at every newcomer again, and must put them where Apple Vision did. Its word alone counts if it saw a head both times. Two such confirmations are needed before anybody is drawn, then a new one every second; after three seconds without one the body goes. |
| Follow | `pipeline/body_view.py` | Keeps identities, bridges gaps of up to 0.4 s, starts afresh after a cut to another shot, steadies the joints, reads hands, votes suit or crew clothes from sleeve colour and thickness. |
| Lift | `pipeline/body3d.py`, `models/body_lifter.npz` | A small network adds depth and fills in joints nobody can see. Joints that were seen keep their image position. |
| Pose | `pipeline/body3d.py`, `models/body_mesh.npz` | Bends our own mesh along 16 bones. No SMPL or other licensed body model. |
| Draw | `pipeline/body3d.py`, `pipeline/pose_viz.py` | Shaded triangles with a depth buffer, numpy and OpenCV only. |

Parts nobody can see are left out of the overlay and darkened in the 3D room.

The search runs beside the monitor's own perception. For a video file each frame waits for its body.
A live camera waits for nothing: when a search takes longer than a frame, the monitor shows the last
finished body, but none older than a second. So the evidence for the step classifier and the carry
check keeps its rhythm. A machine that needs longer than a second per search shows no bodies and logs
a warning; `--viz-3d blazepose` is lighter. If the search ever fails, the error is logged and the
monitor goes on with the MediaPipe skeleton.

Sculta, which this repo uses for equipment meshes, has no skeleton or skinning, so it cannot make a
body that follows a person. The body is built by `tools/build_body_mesh.py` instead.

## How good it is

Measured on 118 labelled frames of 13 clips: 40 suit frames from five AI-made clips, 49 of crew aboard
the ISS, 8 where only hands are in view and 21 with nobody. Every frame is reached by playing the 12
frames before it. A joint is right when it lies within a tenth of the person's size.

| | Suit, before | Suit | Suit, no Apple Vision | Crew, before | Crew | Crew, no Apple Vision |
|---|---|---|---|---|---|---|
| People found | 36 of 40 | **40 of 40** | 40 of 40 | 46 of 55 | **52 of 55** | 53 of 55 |
| Bodies too many | | 0 | 0 | | 0 | 1 |
| Visible joints right | 44% | **91%** | 80% | 60% | **89%** | 86% |
| Visible wrists right | 38% | **96%** | 94% | 61% | **86%** | 86% |
| Drawn joints that are wrong | 41% | **5%** | 13% | 19% | **5%** | 9% |
| Drawn joints nobody can see | 25% | **4%** | 1% | 34% | **14%** | 16% |
| Hands found | 0% | **99%** | 96% | 33% | **79%** | 77% |
| Hand circles that are right | | **96%** | 94% | 89% | **82%** | 77% |
| Suit or crew clothes right | | 37 of 40 | 38 of 40 | | 46 of 46 | 46 of 47 |

On the 21 frames with nobody, the old view drew a body on 17 and this one on none, with or without
Apple Vision. After 100 frames of following instead of 12 it is still none, all 40 suits are found with
the right clothes, and one crew body is too many.

"Before" is the MediaPipe skeleton of `--viz-3d blazepose`. The table leaves out the 8 frames where only
hands are in view: no body is wanted there, none was drawn, and so their hands got no circle.

What these numbers do not say:

- An AI model (Claude) placed the labels by eye, not a person. A second, blind pass over 16 of the
  frames agreed on 96.9% of 131 joints.
- The rules were tuned on these same frames. Expect somewhat less on new footage.
- On the four clips the joint network never trained on (see "Train again"), suits score 100% of joints
  and wrists. Crew score 81% and 77% there, with 18 of 23 people found (hands-only frames included).
- The clips differ a lot. The worst suit clip is `cabin` (67% of joints, 88% of wrists), where the body
  fills the frame. The people missed are mostly a pair of arms, a head from behind, or a cut that falls
  on the labelled frame.

Live speed on an M1 Pro, with a clip played like a camera at 24 frames a second: the monitor shows 9 to
12 frames a second and finds the bodies 6 to 8 times a second. Without the 3D body it shows 15; most
of the time goes to MediaPipe and the box detector. The body by itself runs at 8 to 12 frames a second,
or 16 to 18 without Apple Vision. No other machine has been measured.

```sh
python tools/score_body.py --clips runs/body_benchmark             # with Apple Vision, on a Mac
python tools/score_body.py --clips runs/body_benchmark --network   # our network alone
```

The labels are in `dataset/body_benchmark.json`. The NASA clips belong in `dataset/nasa_iss/`; the five
AI-made clips are not in the repository, and clips that are missing are skipped.

## Limits

- Depth comes from one camera. It is an estimate, not a measurement.
- Someone new appears after three frames at best. An empty room is searched thoroughly only every
  fifth frame. Someone lying sideways may be missed for as long as others are in view.
- Without a shoulder in view nobody is drawn. Hands alone get no body. Empty clothes hanging in view can get one.
- A body that fills the frame is the hardest case: see the cabin clip above.
- Two people who overlap closely can swap or merge for a few frames.
  Without Apple Vision, someone wholly in front of or behind another person is missed.
- The mesh has one adult build; it is scaled to the person, not fitted to their shape.

## Tried and not adopted

**`yolo26s-pose.pt` without Apple Vision** (Ultralytics release v8.4.0, 24 MB, AGPL-3.0). It looked for the
people and our network confirmed them, as it does for Apple Vision. Same labelled frames, each reached
by following the clip for 72 frames:

| | Suit, our network | Suit, with YOLO26 | Crew, our network | Crew, with YOLO26 |
|---|---|---|---|---|
| People found | 40 of 40 | 39 of 40 | 53 of 55 | 53 of 55 |
| Bodies too many | 0 | 0 | **1** | 10 |
| Visible joints right | 79% | **90%** | 86% | **91%** |
| Visible wrists right | 92% | **95%** | 86% | **93%** |
| Empty frames with a body | **0 of 21** | 1 of 21 | | |

On the two suit clips our network never trained on, joints went from 81% to 98%. But both networks take the
same wall panel for a person (7 of the 10 surplus bodies), so one does not catch the other's mistake.
Following such a panel also slows the search to 3 a second on an M1 Pro. Dropping the rule that lets our
network confirm somebody alone did not help. YOLO26 alone drew bodies in 3 of 21 empty frames after 12 frames.

## Train again

```sh
python tools/build_body_mesh.py                         # models/body_mesh.npz, seconds
python train/train_body_lifter.py --steps 24000         # models/body_lifter.npz, about 15 minutes on a CPU
python train/build_pose_dataset.py --out runs/pose_data --holdout clip_b --video clip_a.mp4:3 --video clip_b.mp4:3 \
    --renders runs/crew_train:9 --synthetic 7000
python train/train_pose.py --data runs/pose_data        # models/body_pose.pt
```

The dataset step needs a Mac: Apple Vision, looking at every frame 13 ways, is the teacher for
real footage. Takes of `blender/render_dataset.py` and our own mesh in sampled poses add bodies whose
joints are known exactly. The takes must come from the generator with the corrected face and the
`crew_train` plan (branch `feat/two-outfit-twin`); older ones are refused. Training goes on from the
shipped weights; those began with the trunk of Ultralytics' `yoloe-26s-seg.pt` (AGPL-3.0, like the
`ultralytics` package itself).

The shipped weights saw 471 more people in four clips only for validation: `kling`, `minimax`,
`Crew-9_Science_Highlight.mp4` and `jsc2024m000183_….mp4`. The other clips of the benchmark are in the
training set, with labels by Apple Vision; the benchmark's own labels never are.
