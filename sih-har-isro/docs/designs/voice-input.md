# Design: talk to the monitor

Status: approved on 2026-12-28. Small design; the build decides what is not written here.

## Why

The crew has both hands in the experiment and stands too far from the laptop to press a button, because the camera
has to see the whole body. So far the program speaks to the crew, but the crew cannot ask it anything. NASA tried a
procedure reader controlled by voice on the station (Clarissa) for the same reason.

## What was agreed

**During a run** a sentence that starts with "Monitor" is for the program:

| Said | Answer |
|---|---|
| "Monitor, help" | The step that is due, then the help text of that step |
| "Monitor, what is next?" | The step that is due and the one after it |
| "Monitor, what is wrong?" | Which step was left out |
| "Monitor, how far are we?" | Steps confirmed, and the time |
| "Monitor, step 5 is done" | Confirms it, but only when the camera cannot check that step |

**To set up an experiment** the operator presses a button and speaks. Every sentence becomes a step. "Name …",
"Remove step 3", "Help for step 2 …" and "Save" do what they say. The program repeats what it understood.

**Rules**

- The microphone is off until somebody turns it on. Sound is never stored and never sent anywhere.
- It does not listen while it speaks, so it cannot hear itself.
- Alarms come first.
- A voice cannot stop a run or skip a step.
- Help comes only from the text of the experiment. Nothing is made up.
- English only.

## Ways to build it

| Way | For | Against |
|---|---|---|
| **Moonshine on this machine, fixed questions (chosen)** | Offline, MIT licence, 45 or 142 MB, answers in a fraction of a second, can be given the words of the experiment | A new package |
| Speech recognition of the browser | Nothing to install | Normally sends the sound to a server, and there is no page with `--headless` |
| A language model that answers any question | Free questions | Can invent a wrong instruction; needs gigabytes beside the camera analysis |

## Decided while building

- The microphone is read and understood in a **process of its own**. The voice restarts the sound system before each
  sentence, so that it follows a headset plugged in since; that would cut off a microphone in the same process. And
  whatever goes wrong there cannot end the monitoring.
- What the crew says to each other is forgotten at once. Only a sentence for the program is shown and logged.
- While somebody speaks, a normal message of the voice waits a moment. An alarm does not.
- A new experiment can be spoken only while no run is live: one microphone, one conversation.
- The smaller model is used if it understands our own sentences as well as the larger one.

## Not part of this

Starting, stopping or restarting a run by voice; other languages; a voice that sounds like the user.
