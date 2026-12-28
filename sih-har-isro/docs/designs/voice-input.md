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
  whatever goes wrong there cannot end the monitoring: the process ends, and the program starts another one.
- Moonshine is optional. Without it everything else works as before, because there is no version for older Macs.
- What the crew says to each other is forgotten at once. Only a sentence for the program is shown and logged.
- While somebody speaks, a normal message of the voice waits a moment. An alarm does not.
- An answer never takes the place of a warning. It is said after it, and dropped when there is newer news by then.
- To "what is wrong?" and "we have a problem" the program says that no step was left out, never that nothing is wrong:
  more it does not know.
- With a working microphone a reminder is short, and its time counts from the last word of the program. Otherwise the
  program would talk for eight of every ten seconds, and nobody could answer it.
- A new experiment can be spoken only while no run is live: one microphone, one conversation.
- The larger model (142 MB), because the smaller one understands our sentences less well: see below.

## Measured

All with computer voices: six voices, three of them Indian English. No real person has been recorded.

| 174 questions of a run | Understood, 142 MB model | 45 MB model |
|---|---|---|
| Close to the microphone | 95 % | 89 % |
| Two to three metres away in a room | 87 % | 65 % |
| The same with a loud fan | 73 % | 52 % |

- 138 sentences of a new experiment were taken as they were meant in 91 % close to the microphone, but only 65 % from
  across the room. Every step is repeated, so a mistake is noticed; still, speak an experiment close to the microphone.
- Of 72 sentences that were not for the program it answered one.
- "Monitor, step 5 is done" does as well as other ways to say it (82 % over all three places; the best of three others
  had 84 %). Of 720 confirmations 3 were heard with another number, and only the step that is due can be confirmed.
- It notices after 0.8 seconds that somebody speaks, and 0.4 seconds after the last word that the sentence is over.
- It takes less than a tenth of one processor core (Apple M1 Pro) and 0.6 GB of memory, which did not grow in 20 minutes.
- The program never took its own voice for the crew, although that was louder at the microphone.

## Not part of this

Starting, stopping or restarting a run by voice; other languages; a voice that sounds like the user.
