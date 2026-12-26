# Space-HAR

**One fixed camera watches an astronaut carry out an experiment. The program recognises each step, says what comes next, and raises the alarm when a step is left out. It runs offline on a laptop.**

<p align="center">
  <img src="sih-har-isro/docs/readme/console.gif" alt="The console during a run: step 3 is left out, a red Hold names it, the crew goes back, and all eight steps are confirmed" width="100%">
  <br><sub>The crew leaves out step 3. The console holds, names the missing step, sees it corrected, and carries on to 8 of 8. Double speed. The footage is from our digital twin, cut together from one run.</sub>
</p>

| Smart India Hackathon 2026 | Team Traviators |
|---|---|
| **Problem statement** | 26174, AI Human Activity Recognition for On-board BAS Experiments |
| **Organisation** | Indian Space Research Organisation (ISRO) |
| **Needs** | One camera, one laptop, no network |

[See it](#see-it) · [How it works](#how-it-works) · [Results](#results) · [Try it](#try-it) · [What was asked for](#what-was-asked-for) · [Limits](#limits) · [Where everything is](#where-everything-is)

## See it

The camera picture stays as it is, with thin skeleton lines over it. Beside it stands a plain 3D body in the same pose, with its skeleton and the payload boxes. Parts of the body that the camera cannot see are translucent, because they are estimates.

**Upside down.** There is no floor in orbit. The step model did not train on this run (it did help choose settings), and all eight steps were confirmed.

<img src="sih-har-isro/docs/readme/console-upside-down.png" alt="Console: a crew member hanging upside down at the payload rack; the 3D body beside it is upside down too, and seven steps are already confirmed" width="100%">

**In a spacesuit, floating at an angle.** Seven of eight steps are confirmed.

<img src="sih-har-isro/docs/readme/console-render.png" alt="Console: a suited astronaut leaning at the payload rack holds the yellow box; the 3D body beside it leans the same way" width="100%">

**Aboard the International Space Station.** Real NASA footage. No payload is in view, so no step is claimed.

<img src="sih-har-isro/docs/readme/console-nasa-crew.webp" alt="Console: a real crew member in a blue shirt aboard the station, with skeleton lines, and a 3D body with the same arm positions" width="100%">

**A spacesuit clip made by a video AI,** to test a scene that our own renderer did not make.

<img src="sih-har-isro/docs/readme/console-spacesuit-clip.webp" alt="Console: a suited astronaut bends over an open case with a red and a yellow box; the 3D body and the boxes stand in the same places" width="100%">

**The 3D body can be turned.** One moment, from four sides. "Up" is the payload camera's, not a floor's.

<img src="sih-har-isro/docs/readme/body-four-sides.png" alt="The same 3D body holding a yellow box, seen from the camera, the left, the right and above" width="100%">

**Set up experiments, look back at past runs.**

| Write a new experiment | Every run with its outcome, log and recording |
|---|---|
| <img src="sih-har-isro/docs/readme/new-experiment.png" alt="Experiment editor: one action per step, with a note whether the camera or the crew confirms it"> | <img src="sih-har-isro/docs/readme/past-runs.png" alt="List of past runs with steps, holds, length and outcome, and the events of the selected run"> |

Videos to download: [a step left out and corrected, with the voice](sih-har-isro/docs/videos/step_left_out_and_corrected.mp4?raw=true) · [a complete run in a spacesuit](sih-har-isro/docs/videos/complete_run_spacesuit.mp4?raw=true) · [NASA crew without a payload](sih-har-isro/docs/videos/nasa_crew_without_payload.mp4?raw=true) · [the AI-made clip](sih-har-isro/docs/videos/ai_made_spacesuit_clip.mp4?raw=true)

## How it works

```mermaid
flowchart LR
  camera["Payload camera<br>or video file"] --> boxes["Box finder<br>YOLOv8n, trained by us"]
  camera --> pose["Body landmarks<br>MediaPipe"]
  camera --> body["Skeleton for the 3D body<br>YOLO26s-pose, trained further by us"]
  boxes --> frame["Positions measured<br>from the payload case"]
  pose --> frame
  frame --> steps["Step model, trained by us<br>last 3 seconds, 8 steps"]
  steps --> order["Order check<br>confirm, hold, recover"]
  order --> console["Console"]
  order --> voice["Voice"]
  order --> log["Log with times"]
  body --> console
  camera --> record["Recording and<br>stream to an IP address"]
```

1. **Look.** Ten times a second it takes the positions of the arms and of the three boxes: red, yellow and the main case.
2. **Forget the floor.** Weightless crew have no "up". Positions are measured from the payload case.
3. **Name the step.** A network with memory (a bidirectional LSTM with attention, 4.1 million weights) reads the last three seconds. When it is not sure, or the case is not in view, it names nothing.
4. **Check the order.** Five sure readings start the expected step, five more confirm it. If a later step is seen for 1.5 seconds instead, the program holds, says which step is missing, and waits until it is done.

The eight steps: approach the main box, open it, pick, examine and place the red box, then pick, examine and place the yellow box.

**Training data.** There is no public footage of this experiment, so we built the rack, the boxes and the crew in Blender. Each picture comes with exact joints, boxes and steps. The crew leans, lies sideways and hangs upside down.

<p align="center"><img src="sih-har-isro/docs/sih-architecture/assets/twin_frame.jpg" alt="A rendered picture: a suited astronaut holds the yellow box at the payload rack" width="46%"></p>

## Results

**Following the procedure.** Rendered runs that the step model did not learn from. To test on more of them, it was trained three times, each time without six other runs.

| 18 runs, measured on 24 December 2026 | |
|---|---:|
| Three-second windows with the right step (guessing gives 12.5%) | **93.4%** (93.9, 92.8, 93.5 in the three trainings) |
| Complete runs followed to the end, 8 of 8 steps | **15 of 15** |
| Runs with a false alarm | **0 of 18** |
| Runs with a wrong or missing step that were noticed | 2 of 3 |
| Boxes in view that were found (the box finder had trained on 12 of these 18 runs) | 96.1% |

**Not naming steps that nobody does.** On eight NASA clips without a payload: 0 of 2,184 readings name a step.

**The 3D body.**

| | People found | Visible joints right |
|---|---:|---:|
| Rendered, turned by up to 155° | 390 of 391 | 93% in a suit, 94% in station clothes |
| Real crew aboard the ISS | 53 of 55 | 91% |
| Spacesuits in AI-made clips | 35 of 40 | 77% |

**Speed.** 15 to 22 readings a second on a MacBook with M1 Pro, everything included. An alarm is heard 0.1 seconds after it is raised, or 1.2 at most when the voice is in the middle of a sentence. Not yet measured on other machines.

How each number was measured, with its weak spots: [steps and boxes](sih-har-isro/docs/bas-perception.md), [3D body](sih-har-isro/docs/body-3d.md), [models and score files](sih-har-isro/models/cross_check).

## Try it

You need [Git LFS](https://git-lfs.com), Python 3.11 and a current browser. This gets the models and leaves the training data out.

```sh
git lfs install
git clone -c lfs.fetchinclude="sih-har-isro/models" https://github.com/vedant91/Space-HAR.git
cd Space-HAR/sih-har-isro
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
sudo apt install libportaudio2       # only on Linux, for the voice
```

Then start it. The console opens in the browser.

```sh
python main.py --deviation     # a step is left out, the alarm, the correction
```

**With your own video or camera:** start `python main.py` and use **Open video** or **Use camera** at the top of the page. For the 3D body, sit far enough back that your shoulders are in the picture; with your arms in view too, it follows them.

| To do this | Run |
|---|---|
| Watch the camera | `python main.py --camera 0` |
| Watch a complete run | `python main.py --demo` |
| Watch a video file | `python main.py --video <file>` |
| Let others in the network watch | `python main.py --camera 0 --share` |
| Send the video to an IP address | on the Settings page, or `--stream --stream-host <address>` |
| Check that everything is there | `python main.py --mode status` |
| Run the tests | `python -m pytest` |

The stream needs [ffmpeg](https://ffmpeg.org). [Everything the console can do](sih-har-isro/docs/monitor.md)

## What was asked for

| The problem statement asks for | Here |
|---|---|
| A trained model that recognises and validates a set sequence | [`models/`](sih-har-isro/models), [`train/`](sih-har-isro/train), [`pipeline/step_reader.py`](sih-har-isro/pipeline/step_reader.py) |
| Offline processing beside a fixed payload camera | [`pipeline/har_pipeline.py`](sih-har-isro/pipeline/har_pipeline.py); video leaves the machine only when you switch on the stream or `--share` |
| Data and models for objects, pose and hand-object interaction | [`blender/`](sih-har-isro/blender), [`pipeline/yolo_detector.py`](sih-har-isro/pipeline/yolo_detector.py), [`pipeline/carry.py`](sih-har-isro/pipeline/carry.py) |
| The next step, at the start and after each step | [`pipeline/state_machine.py`](sih-har-isro/pipeline/state_machine.py) |
| A voice alarm when a step is skipped or out of order | [`pipeline/voice_alert.py`](sih-har-isro/pipeline/voice_alert.py), with [its own offline voice](sih-har-isro/models/voice) |
| A light, structured text file with times and outcomes | [`pipeline/logger.py`](sih-har-isro/pipeline/logger.py): text and JSON lines |
| Video to a given IP address, and stored locally | [`pipeline/stream_sender.py`](sih-har-isro/pipeline/stream_sender.py), Past runs page |
| A graphical interface | [`gui/`](sih-har-isro/gui) |
| *Optional:* 3D body, tracked from the rack and not the floor | [`pipeline/body3d.py`](sih-har-isro/pipeline/body3d.py), [`pipeline/rack_frame.py`](sih-har-isro/pipeline/rack_frame.py) |

## Limits

- **No real recording of the whole experiment exists yet.** The step scores come from renders. On AI-made clips the program mostly stays silent: it named the right step in 55 of 235 readings and a wrong one in 33.
- **A short step that is left out can go unnoticed.** One of three such runs was missed: "examine" was skipped, and the model believed it had seen it.
- **Below 4 readings a second it stops checking** (below 8 in experiments with markers), because its answers get unreliable there. The console turns red and the voice says so. It goes on by itself at 5 (10 with markers). [How the limit was measured](sih-har-isro/docs/bas-perception.md#how-many-readings-a-second-26-december-2026).
- **Depth comes from one camera.** The 3D body is an estimate, and it is for display. It does not decide about steps.
- **An AI model placed the joint labels for the real and AI-made clips,** not a person.
- Figures from before 22 December 2026, in older documents and slides, are withdrawn. The renderer had a fault then: [what went wrong](sih-har-isro/docs/object-carry.md).

Next: film real runs, with steps left out on purpose, and train on them.

## Where everything is

```
sih-har-isro/
├── main.py        start here
├── pipeline/      looking, naming the step, checking the order, voice, log, stream
├── gui/           the console
├── models/        every model the program uses
├── samples/       videos to try it with
├── blender/       the digital twin that makes the training data
├── train/ tools/  training and measuring
├── third_party/   code of others: the text reader of the voice
├── tests/         nearly 300 tests
└── docs/          how it works and how well
```

The training renders, all checkpoints and the logs (14 GB) are on the [Releases page](https://github.com/vedant91/Space-HAR/releases/tag/data-2026-12-24). [What is in which file](sih-har-isro/docs/data.md)

More: [the console](sih-har-isro/docs/monitor.md) · [steps and boxes](sih-har-isro/docs/bas-perception.md) · [3D body](sih-har-isro/docs/body-3d.md) · [picking, moving and placing](sih-har-isro/docs/object-carry.md) · [your own experiment](sih-har-isro/docs/project-setup.md) · [red and white box transfers](sih-har-isro/docs/tagged-transfer.md) · [the digital twin](sih-har-isro/docs/BLENDER_DIGITAL_TWIN.md)

NASA footage is public domain and implies no endorsement. Its sources are in [`dataset/nasa_iss/manifest.json`](sih-har-isro/dataset/nasa_iss/manifest.json).
