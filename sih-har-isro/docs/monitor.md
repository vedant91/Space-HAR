# The monitor

![The Monitor page during a hold and its correction](readme/console.gif)

```sh
python main.py                               # the camera set on the Settings page
python main.py --video clip.mp4
python main.py --demo                        # the sample with all eight steps
python main.py --deviation                   # the sample with a step left out, then corrected
python main.py --project projects/my-project.json --camera 1
```

opens an operations console in your browser. Any current browser with WebGL 2 will do. Everything comes
from this machine, so it works offline.

## Monitor

**Open video** and **Use camera**, at the top of the page, run the same experiment from a video file or from
the camera set on the Settings page.

The bar at the top answers one question: is the experiment going right?

| It says | When |
|---|---|
| **Nominal** (green) | Steps are confirmed in the planned order |
| **Out of order** (amber) | A finished step was done again |
| **No crew in view** (amber) | The camera has seen nobody for three seconds |
| **Hold** (red) | A step was left out. It says which one to go back to, and stays until that step is done |
| **Not checking** (red) | Fewer than 4 pictures a second are analysed (8 with markers), or none for three seconds |
| **Camera lost** (red) | The camera has stopped sending pictures, and the run has ended. Check the cable, then press **Use camera** |
| **Fault** (red) | The program itself has failed, and the run has ended. It says why. Press **Restart** to begin again |
| **Complete** (green) | All steps are confirmed, with the number of holds that had to be corrected |

While it says **Not checking**, **Camera lost** or **Fault**, no step is confirmed and no alarm raised. The voice
and the log say so too, unless the analysis hangs or cannot be loaded: then only this page can. **Not checking**
goes on by itself at 5 pictures a second (10 with markers), and a step done in the meantime has to be shown
again. Close other programs, or check the camera. After **Camera lost** or **Fault** the experiment starts again
from the first step.

Beside it: running time, recording, network stream, voice, and how many pictures a second were analysed
over the last three seconds.

- **Camera** is the untouched picture. Skeleton and object outlines are drawn over it and can be switched off.
  A caption shows what the voice is saying, or its last message when the voice is off.
- **Crew body, 3D** shows a plain body, its skeleton and the payload boxes, always upright to the payload
  camera and not to a floor. Parts the camera cannot see are translucent: they are estimates. Drag to turn,
  scroll to zoom, double-click to reset, or look from the camera, the left, the right or above.
- **Current step** gives the instruction, what the camera recognises now and how sure it is, whether hands
  are in view and what they hold, and how far the trunk is tilted against the payload camera. A step the
  camera cannot check waits for **Confirm step done**.
- **Procedure** and **Event log** list the steps and what happened, with times since the start. The line under a
  step is how sure the camera is of seeing it right now: blue for the step that is due, amber for another one.
- **Timeline** compares both: the upper lane is the procedure as done and as planned, the lower lane is what
  the camera was sure to see. Amber there does not fit the plan. A red mark is an alarm.

The voice says the same:

| It says | When |
|---|---|
| "Step 3 confirmed. Examine the red box." | A step is confirmed, also one that was corrected |
| "Stop. Step 4 is not confirmed. Examine the red box." | The crew went on without a step |
| "Step 6 is too early. Examine the red box." | The crew still goes on without it |
| "Step 2 is already confirmed. Examine the red box." | A finished step is done again |
| "Step 4 is still not confirmed. Examine the red box." | There was nothing new to say for 10 seconds (see Settings) |
| "Attention. Steps are not being checked. Too few pictures arrive." | The camera hangs, or the computer is too slow: see **Not checking** above |
| "Attention. The camera has stopped. Steps are no longer checked." | See **Camera lost** above |
| "Attention. Monitoring has stopped. Steps are no longer checked." | The program itself has failed: see **Fault** above |
| "Attention. Monitoring could not start. Steps are not being checked." | The camera or the video cannot be opened |

It finishes its sentences. Only an alarm may stop a long one: [the rules](project-setup.md#choose-the-voice).

Closing the page does not stop the monitoring or the recording. **Stop** does, and so does Ctrl-C in the
terminal.

## Experiments

Choose an experiment and start it with the camera or with a video file. A video opened this way is copied
to a temporary folder, which is deleted when the program ends.

**New experiment** takes one action per step. While you type, the page says who confirms the step: the
camera, for actions the shipped model knows, or the crew. Experiments are files in `projects/`; saving under
another name makes a copy. Projects with their own trained model are listed and can be started, but are
made with the tools for them.

## Past runs

Every run of the monitor with its outcome, its steps, its holds and its length. The log can be downloaded as
text or as JSON lines, the recording as MP4. The files are in `logs/` and `recordings/`. A run that ends
before its last step is marked as not completed.

## Settings

Voice guidance and how often an open step is repeated, recording, the network stream and its receiver, and
the camera number. Changes apply at once, also during a run; the camera changes with the next start. They are
kept in `console_settings.json`. A command-line option such as `--no-voice` or `--stream-host` goes before the
file until somebody changes that setting on the page.

The stream is MPEG-TS over UDP to one IPv4 address. The receiver opens it with `ffplay udp://@:8554`. It needs
ffmpeg on this machine. It is not encrypted.

## Watching from another machine

```sh
python main.py --camera 0 --share
```

prints an address that others in the same network can open. They see the Monitor page and nothing else, and
cannot control anything; only a browser on the machine itself can. The picture is not encrypted and there is
no password, so share only in a network you trust.

## Real time

Video plays at its own speed. Every frame is recorded and shown; the analysis takes the newest frame
whenever it is ready for one, as with a camera. The page shows the picture up to half a second late, so
that each picture meets its own body, and moves the body smoothly between two searches.

`--every-frame` analyses every single frame of a video instead. It then plays slower than it was filmed.
`--headless` always does that.

`--gui qt` opens the older PyQt6 window.

## Files

| File | What it does |
|---|---|
| `gui/monitor.py` | The server (Python's own, no new package), who may do what, and the message format |
| `gui/console.py` | Settings, experiments and past runs: what is allowed, and the files they are kept in |
| `gui/web/monitor.js` | Receives the stream, keeps picture and body in step, judges how it goes, fills in the text |
| `gui/web/scene.js` | The 3D view, on the graphics card |
| `gui/web/timeline.js` | The timeline |
| `gui/web/setup.js` | The pages Experiments, Past runs and Settings |
| `pipeline/playback.py` | Plays the source at its own speed beside the analysis |
| `models/body_mesh_fine.npz` | A finer version of the body mesh, for the graphics card. `tools/build_body_mesh.py` makes both |
