# Live 3D body

The monitor finds up to four people in the frame, draws their skeletons over the camera picture, and shows
each of them as a posed 3D body beside it ([the monitor](monitor.md)). The body is a plain figure, whatever
the person wears, and never covers the picture. It is a display: the step classifier still gets exactly the MediaPipe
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
| Find | `pipeline/yolo_pose.py`, `models/yolo26s_crew_pose.pt` | One network, our further trained YOLO26, gives people and 17 joints each in one pass. When someone is weak or missing it also searches shrunk and turned copies of the frame, and the answers are fused. On a Mac, Apple Vision (`pipeline/vision_pose.py`) adds fingers; if our weights do not load it finds the bodies too. |
| Believe | `pipeline/body_view.py` | Solar panels, coastlines and large hands can pass for bodies. So every newcomer is looked at a second time, turned the right way up: it must be in the same place, with a head both times. Two such confirmations are needed before anybody is drawn, then a new one every second; after three seconds without one the body goes. |
| Follow | `pipeline/body_view.py` | Keeps identities, bridges gaps of up to 0.4 s, starts afresh after a cut to another shot, steadies the joints, reads hands. |
| Lift | `pipeline/body3d.py`, `models/body_lifter.npz` | A small network adds depth and fills in joints nobody can see. Joints that were seen keep their image position. |
| Pose | `pipeline/body3d.py`, `models/body_mesh.npz` | Bends our own mesh along 16 bones. No SMPL or other licensed body model. |
| Draw | `pipeline/body3d.py`, `pipeline/pose_viz.py` | Shaded triangles with a depth buffer, numpy and OpenCV only. |

Joints nobody can see are left out of the picture. Their parts of the 3D body are translucent.

The search runs beside the monitor's own perception. For a video file each frame waits for its body.
A live camera waits for nothing: when a search takes longer than a frame, the monitor shows the last
finished body, but none older than a second. So the evidence for the step classifier and the carry
check keeps its rhythm. A machine that needs longer than a second per search shows no bodies and logs
a warning; `--viz-3d blazepose` is lighter. If the search ever fails, the error is logged and the
monitor goes on with the MediaPipe skeleton.

Sculta, which this repo uses for equipment meshes, has no skeleton or skinning, so it cannot make a
body that follows a person. The body is built by `tools/build_body_mesh.py` instead.

## How good it is

### Real and AI-made footage

118 labelled frames of 13 clips: 40 suit frames from five AI-made clips, 49 of crew aboard the ISS,
8 where only hands are in view and 21 with nobody. A joint is right when it lies within a tenth of the
person's size. "Old" is the setup before 23 December 2026: Apple Vision with a small joint network of
our own, or that network alone where there is no Apple Vision.

At 8 searches a second, about what the live monitor manages:

| | Suit, old | Suit, old, no Apple | **Suit** | Crew, old | Crew, old, no Apple | **Crew** |
|---|---|---|---|---|---|---|
| People found | 35 of 40 | 35 of 40 | 35 of 40 | 50 of 55 | 53 of 55 | **53 of 55** |
| Bodies too many | 0 | 0 | 0 | 1 | 1 | **0** |
| Visible joints right | **78%** | 69% | 77% | 87% | 87% | **91%** |
| Visible wrists right | 83% | 82% | **86%** | 86% | 88% | **89%** |
| Drawn joints that are wrong | **7%** | 13% | 10% | **5%** | 8% | 6% |
| Empty frames with a body | **0 of 21** | **0 of 21** | 1 of 21 | | | |

The five suits not found are the first labelled frame of each clip, a sixth of a second after it starts:
nobody can be confirmed that fast. When every frame is searched, as for a rendered video, suits reach
40 of 40 found, 90% of joints and 97% of wrists; crew 53 of 55, 91% and 90%. The joints are the same
with and without Apple Vision, because the new network works alone; only fingers need a Mac.

The body in an empty frame is a NASA logo over shelves in a laboratory.

### Bodies at any angle

Six rendered takes that no training saw, three of crew and three of suits, turned by up to 155 degrees,
with joints known exactly, 10 searches a second:

| | Old | Old, no Apple | **Now** |
|---|---|---|---|
| People found | 76% | 75% | **390 of 391** |
| Visible joints right | 65% | 63% | **93% suit, 94% crew** |
| Visible wrists right | 78% | 77% | **99% suit, 96% crew** |

The weakest are the suit lying on its side (78% of joints; the old setup had 3 to 6%) and the crew
member upside down (80%).

### What these numbers do not say

- An AI model (Claude) placed the labels of the first table by eye, not a person. A second, blind pass
  over 16 of the frames agreed on 96.9% of 131 joints.
- The rules were tuned, and the weights chosen among several, on these same frames and takes. Expect
  somewhat less on new footage.
- The renders come from the same generator as the training pictures. Real tilted crews are not measured.
- Four clips were never trained on. With every frame searched, the suits there (`kling`, `minimax`) score
  100% of joints; the crews 87% (`Crew-9_Science_Highlight.mp4`) and 72% (`jsc2024m000183_….mp4`).
- The clips differ a lot. The worst suit clip is `cabin` (65% of joints, 88% of wrists), where the body
  fills the frame.

Live speed on an M1 Pro, with a clip played like a camera at 24 frames a second: 15 to 22 readings a
second, 8 to 10 body searches a second, and the body 0.07 to 0.08 seconds behind the picture. No other
machine has been measured, the RTX 3050 laptop included.

```sh
python tools/score_body.py --clips runs/body_benchmark             # every frame searched
python tools/score_body.py --clips runs/body_benchmark --rate 8    # as in the first table
python tools/score_body.py --renders runs/crew_train --takes 1 8 13 20 28 33
```

`--no-apple` leaves Apple Vision out, `--weights` scores another YOLO26 pose model. The labels are in
`dataset/body_benchmark.json`. The NASA clips belong in `dataset/nasa_iss/`; the five AI-made clips and
the renders are not in the repository, and clips that are missing are skipped.

## Limits

- Depth comes from one camera. It is an estimate, not a measurement.
- Someone new appears after three frames at best. An empty room is searched thoroughly only every
  fifth frame.
- Nobody is drawn whose head is not recognised as one, for example from straight behind.
- Without a shoulder in view nobody is drawn. Hands alone get no body. Empty clothes hanging in view can get one.
- Head and shoulders alone, as at a desk webcam, are accepted only when the person is close (a clear face and
  shoulders more than a fifth of the picture wide). The rest of the body is then the rest pose, shown as
  estimated.
- A body that fills the frame is the hardest case: see the cabin clip above.
- Two people who overlap closely can swap or merge for a few frames.
- The mesh has one adult build; it is scaled to the person, not fitted to their shape.

## Tried and not adopted

All at 8 searches a second, on the clips and takes above:

| Weights | Suit joints | Crew joints | Crew bodies too many | Empty frames with a body | Tilted takes: suit, crew joints |
|---|---|---|---|---|---|
| Ultralytics' `yolo26s-pose.pt` as it comes | 79% | 88% | 7 | 2 of 21 | half of all joints |
| After the first training, 7 passes | 70% | 84% | 1 | 2 of 21 | not measured |
| One quarter of the first training | 78% | 91% | 0 | 0 of 21 | 81%, 83% |
| One half of the first training | 73% | 89% | 0 | 2 of 21 | 93%, 95% |
| After the second training, unmixed | 76% | 88% | 0 | 1 of 21 | 83%, 91% |
| **55% of the second training (shipped)** | 77% | 91% | 0 | 1 of 21 | 93%, 94% |

Training alone makes bodies at any angle easy and upright ones worse; mixing the weights keeps most of
both. Letting Apple Vision find people as well, or confirm them, gave no better result.

## Train again

```sh
python tools/build_body_mesh.py                         # models/body_mesh.npz, seconds
python train/train_body_lifter.py --steps 24000         # models/body_lifter.npz, about 15 minutes on a CPU
python train/build_pose_dataset.py --out runs/pose_data --synthetic 7000 --holdout clip_b --video clip_a.mp4:3 --video clip_b.mp4:3 \
    --renders runs/crew_train:9 --hold-takes 1 8 13 20 28 33
python train/train_yolo_pose.py --data runs/pose_data --start yolo26s-pose.pt --out runs/yolo_pose
python train/train_yolo_pose.py --blend yolo26s-pose.pt runs/yolo_pose/run/weights/last.pt .5 runs/half.pt
python train/train_yolo_pose.py --data runs/pose_data --start runs/half.pt --out runs/yolo_pose_2 --epochs 6 --lr 1.5e-4
python train/train_yolo_pose.py --blend yolo26s-pose.pt runs/yolo_pose_2/run/weights/last.pt .55 models/yolo26s_crew_pose.pt
```

`yolo26s-pose.pt` is Ultralytics' (release v8.4.0, 24 MB, AGPL-3.0, like the `ultralytics` package itself),
and so the shipped weights fall under the AGPL-3.0 too. The two trainings took about two hours on an M1 Pro.
Always score the result: Ultralytics' own validation numbers rate it against Apple Vision's labels and
said little here. For the shipped weights the half that started the second training came from the ninth of
the twelve passes, and the labels of the real footage were settled anew before it, with the quarter blend as
second opinion.

The dataset step needs a Mac: Apple Vision, looking at every frame 13 ways, is the teacher for real
footage, and our own weights so far have a say in where the joints are. Takes of
`blender/render_dataset.py` and our own mesh in sampled poses add bodies whose joints are known exactly.
The takes must come from the generator with the corrected face and the `crew_train` plan;
older ones are refused.

6,215 pictures taught it, 4,261 of them synthetic. 769 were kept for validation: the takes above and four
clips, `kling`, `minimax`, `Crew-9_Science_Highlight.mp4` and `jsc2024m000183_….mp4`. The other clips of the
benchmark are in the training set, with labels by Apple Vision; the benchmark's own labels never are.
