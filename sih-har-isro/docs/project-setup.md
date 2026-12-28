# Set up an activity recognition project

From the application directory, run the offline editor.

```sh
.venv/bin/python main.py --setup-project
```

Type one action per line. The preview shows the confirmation method before saving.
**Save and start** opens the [monitor](monitor.md). **Save project** creates a reusable JSON file.
Use the included transfer example with a camera or replace `--camera 0` with `--video recording.mp4`.

```sh
.venv/bin/python main.py --project projects/payload-transfer.json --camera 0 --voice --detector-weights models/yolo_boxes_basmv.pt --viz-3d refined
```

### Analyse any video

```sh
.venv/bin/python main.py --pick-video              # file dialog, then the monitor with the 3D body
.venv/bin/python main.py --pick-video --project projects/my-project.json
```

The monitor turns each person's skeleton into a posed 3D body, over the video and large
beside it ([how it works and how well](body-3d.md)). It is an estimate from one camera, not a
measured 3D model. `--viz-3d refined` still shows the older skeleton in four views.

### Reuse the trained BAS actions

The editor matches whole phrases locally. It recognizes “Approach main box”, “Open main box”,
and “Pick up”, “Examine” or “Place” followed by “the red box” or “the yellow box”.
“Inspect” and “Check” are aliases for the examination gesture. Each step has its own
checklist position and a separate model label, so a project can start at pickup.
Adjacent repetitions require crew review.

A green step means the configured check passed. Grey means pending, amber means
in progress, and a red hold means a later action appeared first. A model check needs
stable action predictions and one matching payload detection. Examination and pickup
also need a visible wrist near the box. With a fixed camera, pickup requires movement
of at least 15% of the larger box dimension in any direction. Hand contact can be
retained for 0.55 seconds during occlusion. These are visual heuristics. Camera motion,
similar objects, or occlusion may affect results.

For an instruction such as “Verify the seal is intact”, “Pick up the white box” or
“Throw the red box into the designated net”, the monitor waits for **Confirm the crew
did this**, or for the crew to [say so](monitor.md#talk-to-it). The session log distinguishes
crew and model completion. With `--headless` these steps need `--listen`. The classification
of an examination gesture alone cannot establish the result of a check. Write the result as a
separate line.

### Name your own objects (pick, move, place anything)

For objects the BAS and transfer libraries do not know (a laptop, a cable bag, a sample
tray), select **Named objects and regions**. Nothing about the procedure needs training;
only the objects do.

1. In the editor list the objects, one per line, and the regions, one per line as
   `rack a: x0 y0 x1 y1` (fractions of the fixed camera image). **Draw regions on an image…**
   opens `tools/draw_regions.py` on a still from the camera and fills them in. Regions are
   areas of the station, so they hold only while the camera stays where the still was taken.
2. Write the steps in plain English, one per line:

   | Sentence | The camera must show |
   |---|---|
   | Pick up the laptop [from rack a] | a hand or forearm on the laptop once it has left where it rested |
   | Move the laptop | the laptop travelled one object size while a hand stayed on it |
   | Place the laptop in rack b | last touched inside rack b, the hand then seen moving clear, the laptop at rest there for 1 s |
   | anything else ("Check the laptop powers on") | nothing: **Confirm the crew did this** |

   Either hand counts. A sentence that only *sounds* like an action ("Take a photo of the
   laptop", "Set the timer to 10 minutes") is refused with a hint; start the line with
   `Crew:` to make it a crew-confirmed step. A sentence of the first three kinds that names an unknown object or
   region is refused, never silently made manual; `Move the laptop to rack b` is refused
   because arrival is only verified by a place step. Each object goes pick, move, place,
   each at most once.
3. Save, then label about 50 frames per object and train its detector, entirely offline
   (base weights `models/yolo11n.pt`):

   ```sh
   .venv/bin/python tools/label_objects.py recording.mp4 --names laptop "cable bag" --out dataset/my-project
   .venv/bin/python tools/train_objects.py dataset/my-project --names laptop "cable bag" \
       --out projects/my-project.detector.pt --project projects/my-project.json
   .venv/bin/python main.py --project projects/my-project.json --video recording.mp4
   ```

   Training takes minutes on a laptop GPU. It holds out blocks of frames, picks the
   confidence threshold on them, writes it into the project, and warns when an object has
   fewer than 50 labelled frames. Measured on rendered boxes (`docs/object-carry.md`): about
   50 frames per object gave carry results close to a detector trained on thousands; 5 to 20
   were unstable. Label frames spread over the whole video, with the object partly hidden by
   a hand in some of them.

A hand the tracker loses is unknown, not absent: drift is never a move, and a place waits
until the hand is actually seen clear. A pick, move or place performed before its step is due
holds the run, is not counted later, and has to be performed again when its step comes up.

Limits: one camera cannot separate touching from passing in front; an object the detector
loses is not tracked; a hand beside a placed object delays the place confirmation. Each
object is carried once per run. Real footage has not been tested.

### Define a new model

Select **Train a new activity model from labelled recordings** to save a project with its own
checkpoint destination. Record several independent takes with varied crew orientations.
Include idle, aborted, wrong-object and incorrect-order examples when evaluating.
To distinguish a throw from placement, label the release and subsequent unsupported motion.
A body-only model can learn the throwing gesture. Verifying a white payload or its arrival
at a target also requires suitable detector classes and trajectory evidence. Keep those
outcomes crew-confirmed while collecting data.

A project JSON file defines the order of the procedure, the activity classifier to load, and the spoken instructions. The launcher reads it at startup. The built-in BAS procedure is used when the launcher has no project file.

1. Copy [the equipment inspection example](../projects/equipment-inspection.example.json) to a new JSON file. Set its unique project `id`, display `name`, and ordered `steps`. Each step needs a positive integer model label `id` and a `name`. Use an action phrase for the name so the generated speech reads naturally. Set `voice_cue` on a step to use exact wording. Set `help` on a step to what the crew shall hear when it [asks for help](monitor.md#talk-to-it).
2. Set `checkpoint` to the trained activity classifier's `.pt` file. Relative paths start at the project file. The checkpoint's `idx_to_label` mapping must cover every step ID. Label `0` can represent idle activity. The file's step order determines the procedure and the numbers spoken aloud.
3. Launch using that project.

```sh
.venv/bin/python main.py --project projects/my-project.json --camera 0 --headless
```

Without the page, the voice warns the crew just the same when the camera hangs, is lost or cannot be opened: [what it says](monitor.md#monitor). The GUI uses the same procedure when you omit `--headless`. Use `--video recording.mp4` to run the project on a saved recording. `--voice` and `--no-voice` override the project's voice setting for a run.

## Train for new actions

Voice prompts are generated from the procedure. The activity classifier must first learn the actions from labelled recordings. For pose-based projects, collect multiple takes with representative operators, camera viewpoints, and lighting. Record each action long enough to fill the classifier's sample window. Reserve complete takes to check recognition before using voice guidance in the real procedure.

From `sih-har-isro`, run the recorder once per take, build pose sequences, then train the project checkpoint.

```sh
.venv/bin/python tools/record_take.py --project projects/my-project.json --out dataset/my_project
.venv/bin/python tools/build_sequences.py --dataset dataset/my_project --out dataset/my_project_sequences --layout pose132
.venv/bin/python train/train_lstm.py --project projects/my-project.json --data dataset/my_project_sequences
```

Record with Space. Use the number keys to label the first nine steps or the bracket keys to move through the list. Save with Q. The trainer writes the configured checkpoint and records the project ID. The runner also accepts an existing compatible checkpoint that records matching class IDs. Check that the labels in an older checkpoint refer to the same actions. Changing the cue text requires only a restart. Changing which action a label represents requires matching training data and weights.

The pose classifier tracks camera-visible actions represented in its training data. `pose132` is the general pose input. The `pose132+obj11` layout adds the BAS payload channels. The built-in procedure uses `case132+obj11`, which measures from the payload case and needs it in view. A procedure that depends on new objects or signals invisible to the camera may require additional perception features and training.

## Choose the voice

- `voice.enabled` turns spoken guidance on or off for the project. It defaults to on.
- `voice.reminder_seconds` sets the interval for a step that has not been confirmed. It defaults to 10. Set it to 0 to disable reminders.
- `voice.system_voice` uses a voice installed on the computer instead of the bundled one, for another language or accent. On macOS, list the installed names with `say -v '?'`.

Without `system_voice` the program speaks with its own [bundled voice](../models/voice), in American English. It needs nothing else installed, except on Linux: `sudo apt install libportaudio2`. `VOICE_NUMBER` in `config/experiment_config.py` picks one of its eight speakers. It reads laboratory units in full, such as 5 µL, 10 mM, 37 °C and mg/mL.

It knows only the Latin alphabet. For a sentence with other letters it says "Please read the screen", rather than leave a word out. Write Greek letters as words in the step's `voice_cue`: beta, not β. For cues in Hindi, name a Hindi voice, such as `Lekha` on macOS.

Speech is made offline from the configured text. Every message about a step ends with what to do now, so `voice_cue` holds only the instruction. A leading "Step 3:" is left out, because the message has just named the number.

The voice finishes its sentence and then says the newest message. What is out of date by then is not said any more. Only an alarm stops a sentence, and only one that would take longer than another second. The Windows system voice cannot be stopped, so there an alarm waits for the end of the sentence.

### Learn from reviewed activity mistakes

For recordings that begin partway through a procedure, pass the first expected step
ID with `--video clip.mp4 --start-step 3`. This limits the checklist and spoken
guidance to the recorded part of the procedure. Camera sessions use the full protocol.

Review an interval in which the same action is visible throughout. In the example
below, 3 is the confirmed action ID and 2 and 7.8 are seconds from the start. The
tool runs the project's actual perception pipeline and exports complete feature windows.
Repeat on a different recording for evaluation. Use the same detector weights for
both recordings and playback. For custom projects pass `--project` during extraction.

```sh
.venv/bin/python tools/review_activity_clip.py train-clip.mp4 3 2 7.8 corrections/train.npz
.venv/bin/python tools/review_activity_clip.py audit-clip.mp4 3 1 5 corrections/audit.npz
.venv/bin/python tools/learn_from_errors.py models/lstm_blender_core.pt \
  dataset/seq_blender_core dataset/seq_blender_core_holdout runs/activity-learning/new.pt \
  --corrections corrections/train.npz --review-audit corrections/audit.npz
```

The learner updates the final activity layer, automatically giving extra weight to
mislabeled-by-the-model windows on each pass. The reference labels come from the
digital twin or reviewed clips. Training and audit take IDs must be disjoint. Use
the same take-ID namespace and preprocessing for both sequence sets. Older sequence
sets may omit detector provenance. The output reports baseline correct, candidate
correct and total windows per action, plus the separate reviewed-video result.
Overlapping windows from one video describe that recording only. Preview a candidate
with `--activity-checkpoint runs/activity-learning/new.pt` or a copy of the project's
JSON pointing to that file. The default classifier is updated separately after review.

### Four views and calibrated video

The refined monitor uses front, side, top and bottom projections of one estimated
skeleton. Its model combines body-relative and camera-relative estimates. The 2D
overlay selects a consistent full-body detection across four image rotations. These
views are for inspection. The activity model keeps its trained input format.

For experimental metric reconstruction, start with files synchronized at frame zero,
with the same frame rate, one subject, and known OpenCV intrinsics and extrinsics.
The Blender exporter creates a matching four-camera manifest and rig ground truth.

```sh
blender --background --python blender/export_multiview.py -- runs/take
.venv/bin/python tools/reconstruct_views.py runs/take/rig.json runs/take/track.npz
.venv/bin/python main.py --video runs/take/front.mp4 --pose-track runs/take/track.npz
```

Each view has a relative video path, K in pixels, world-to-camera R and t in metres,
size [width, height], and optional OpenCV distortion coefficients. The first file
is the playback reference. Unsupported coordinates are NaN in xyz_m. Check
supporting_views and rms_px before using a trajectory. Two views can agree on an
incorrect correspondence. On the 12-frame floating test, 34 of 144 major body joints
had support and their average station-frame error was 260 mm.

### Lightweight equipment geometry

With Sculta 0.4.7 installed, create a red and white pair with a local command.

```sh
sculta eval --strict --scene --render boxes.png --out boxes.glb --view quad blender/payload_pair.sculta
```

These are equipment meshes for digital twin scenes. Training the detector still requires
labelled images with the relevant lighting, occlusions and camera angles.
