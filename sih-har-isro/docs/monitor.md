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

## Talk to it

The crew can ask the program something with both hands busy and from across the room. This is optional and needs
160 MB once:

```sh
pip install moonshine-voice==0.1.6
python tools/fetch_speech_model.py
```

It runs on a Mac with an Apple chip and macOS 15, on Linux and on Windows. Press **Turn on microphone**, or start with
`--listen`, which also works with `--headless` and `--gui qt`. The microphone is off after every start until then. A
Mac asks once whether the terminal may use it.

A sentence for the program begins with "Monitor":

| Say | It answers with |
|---|---|
| "Monitor, help." | The step that is due and its help text |
| "Monitor, what is next?" | That step and the one after it |
| "Monitor, what is wrong?" | The step that was left out |
| "Monitor, how far are we?" | How many steps are confirmed, and the time |
| "Monitor, step 5 is done." | The step is confirmed, but only one that the camera cannot check |

It understands other words for the same, such as "Monitor, did I miss a step?". After "Monitor" alone it waits eight
seconds for the question. The answers come from the experiment and from the state of the run, so nothing is made up.
Nobody can stop a run or skip a step by voice.

- **It does not listen while it speaks**, or it would hear itself. Wait for the end of its sentence. If it begins just
  when you do, say yours again.
- **Nothing is stored or sent.** The sound is turned into words on this machine. A question and its answer are shown on
  the page and kept in the log of the run. What the crew says to each other is forgotten at once.
- **English only.** Say it as one sentence, without a pause after "Monitor".
- **Use a headset or a microphone close to the crew.** With computer voices, half of them Indian English, it understood
  95 of 100 questions spoken close to the microphone, 87 from across a room, and 73 when a loud fan ran there. It has
  not been measured with real voices yet, so try yours before you rely on it.

When the microphone fails during a run, the voice, the page and the log say so, and it is tried again every three seconds.
After plugging in another microphone, turn it off and on again.

Closing the page does not stop the monitoring or the recording. **Stop** does, and so does Ctrl-C in the
terminal.

## Experiments

Choose an experiment and start it with the camera or with a video file. A video opened this way is copied
to a temporary folder, which is deleted when the program ends.

**New experiment** takes one action per step. While you type, the page says who confirms the step: the
camera, for actions the shipped model knows, or the crew. Experiments are files in `projects/`; saving under
another name makes a copy. Projects with their own trained model are listed and can be started, but are
made with the tools for them.

**Speak the steps** fills in the form by voice; the microphone is on until you save or press **Stop listening**. Every
sentence becomes a step, unless it is one of these:

| Say | It does |
|---|---|
| "The name is fluid sample." | Names the experiment |
| "Help for step 2, turn it slowly." | What the crew hears when it asks for help |
| "Change step 2 to close the lid." | Another text for a step |
| "Remove step 3." | Takes a step out |
| "That was wrong." | Takes the last change back |
| "That is all." or "Save." | Saves the experiment and stops listening |

The program repeats what it understood, so a mistake is heard at once. Speaking an experiment stops the one that runs.

## Past runs

Every run of the monitor with its outcome, its steps, its holds, what the crew asked and its length. The log can be downloaded as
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
| `gui/dictation.py` | An experiment that somebody speaks: what each sentence does to it |
| `pipeline/voice_input.py` | The microphone and the speech recognition, in a process of their own |
| `pipeline/voice_questions.py` | Which sentences are for the program, what they mean, and the answers |
| `pipeline/playback.py` | Plays the source at its own speed beside the analysis |
| `models/body_mesh_fine.npz` | A finer version of the body mesh, for the graphics card. `tools/build_body_mesh.py` makes both |
