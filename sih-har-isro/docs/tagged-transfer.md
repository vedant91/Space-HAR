# Offline red and white box transfers

[Watch the annotated replay with all six steps confirmed](../examples/tagged-transfer-verified.mp4). Use the original recording below to run recognition again.

From the sih-har-isro folder with the project environment installed and Git LFS files present, try the camera pipeline on a synthetic recording.

```sh
.venv/bin/python main.py --project projects/microgravity-transfer.json --video examples/tagged-transfer.mp4
```

Use `--no-voice` for silent playback. For a camera, replace the video option and path with `--camera 0`. The system also runs with `--headless`. No API key or manual step approval is needed.

## Write a procedure

Run `.venv/bin/python main.py --setup-project`, select **Automatic red and white transfers**, edit the lines, choose voice guidance and save. The [sample project](../projects/microgravity-transfer.json) is also editable. Select a subset or change the order to match the procedure. Use one of these instructions per line with either color.

| Example | What green means | What remains unknown |
| --- | --- | --- |
| Pick up the red box | Glove approached a resting box and stayed close as the box moved | Grip force or secure grasp |
| Check the white box | Nearby glove and box turn of roughly 55–90 degrees in the image, pause and return | Whether anyone read a label or verified a seal |
| Throw the red box | Box accelerated near the glove and continued travelling as the glove stopped and separated | Intent, 3D speed, destination or catch |

The parser also accepts inspect and examine for check. Extra conditions and consecutive identical actions are rejected. A recognized future action holds the checklist at the missing step. Perform that step and then repeat the future action. Other unknown movements leave the checklist unchanged. A project defines the order only. Changing the order does not train new gestures.

## Camera setup for a controlled test

1. Print the [marker sheet](transfer-markers.svg) on A4 at 100% and measure the squares. Cut on the dotted lines, preserving white margins.
2. Center 11 on the red face and 12 on the white face of separate 180 × 130 mm boxes. Align each tag's horizontal edge with the long side. Leave the paint exposed beside each tag. Put 13 on a flat patch on the active glove. Use one of each ID.
3. Use a fixed, unmirrored camera with the markers facing it. Aim for at least 40 pixels across each box marker and 15 or more frames per second. Keep the glove marker roughly 14–16 cm from the box marker while holding. Keep motion mostly parallel to the image plane. A missing marker or frame gap above 160 ms clears the affected history. Below 8 frames per second the monitor stops checking and says so, until 10 arrive.
4. Aim for about a second per gesture. For the check, turn about the camera axis while keeping the box center steady. For a simulated release, the box must continue moving away from the stopped glove. Use the supplied replay for the free-flight test.

## Training and validation

The transfer library uses a shared four-class motion network (other, pick, check, throw) plus marker ID and paint checks. A 47-value vector captures marker separation, motion and rotation over 0.75, 1, 1.4 or 2 seconds. The network scores each window. A score of at least 0.85 and separate motion checks are required. Scores are uncalibrated. The pose overlay is independent of verification. The demo composites a glove marker and box silhouette onto a still twin view, so the background astronaut does not drive the tags.

Rebuild with the repository's Blender Python environment (bpy 4.5.3), FFmpeg, Sculta 0.4.7 and the normal project Python environment. Use a fresh output directory for the Blender export. Existing twin exports can be reused.

```sh
mkdir -p runs/sculta
sculta eval --strict --scene --render runs/sculta/boxes.png --out runs/sculta/boxes.glb --view quad --size 640 blender/payload_pair.sculta
"$BLENDER_PYTHON" blender/export_multiview.py runs/calibrated-take --frames 12 --stride 8
.venv/bin/python -m train.train_transfer --out runs/candidate.pt
.venv/bin/python -m train.train_transfer --train 0
.venv/bin/python -m pytest -q tests/test_tagged_transfer.py
```

The generator uses the twin's left and right wrist reach profiles, cabin drag and four background plates, with Sculta mesh outlines and scripted rotation and release trajectories. It varies roll, scale, timing and tracking noise. The camera detector extracts tracks from the pixels. Of 1,280 generated training clips (seed 4201), 1,279 yielded full windows. Evaluation uses a different seed (9313), retaining misses. The same generator, wrist profiles and scene assets are shared across splits.

| Held-out action | Red | White |
| --- | --- | --- |
| Pick | 30/30 | 30/30 |
| Check | 30/30 | 30/30 |
| Throw | 30/30 | 29/30 |

There were zero confirmations across 140 simulated negatives covering placement, drift, holding, reaching, partial turns, carrying and release without a push. These tests measure controlled 2D motions. They do not establish real-world accuracy, reliable 3D contact or flight readiness. A coincident movement or an accidental release with similar motion could satisfy the checks. Validate on independently labeled physical recordings with varied people, camera angles, lighting, occlusions and unsuccessful attempts before operational use.
