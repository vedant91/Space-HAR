# Where everything is

| What | Where |
|---|---|
| Code, tests, documents | this repository |
| Every model the program uses | [`models/`](../models), Git LFS |
| Models that prove the score | [`models/cross_check/`](../models/cross_check) |
| The voice, made by others, with its licences | [`models/voice/`](../models/voice) |
| Videos to try the program with | [`samples/`](../samples) |
| Recordings of the console | [`docs/videos/`](videos) |
| NASA clips, with their source | [`dataset/nasa_iss/`](../dataset/nasa_iss) |
| Training renders, training sets, every checkpoint, logs, all test videos | [Release `data-2026-12-24`](https://github.com/vedant91/Space-HAR/releases/tag/data-2026-12-24) |

The last row is 14 GB. Git LFS on a free account stops all downloads of a repository beyond 10 GB, so it is a
release instead, which has no such limit.

## Files of the release

Unpack them in `sih-har-isro`; every file lands in the folder the tools expect:

```sh
tar -xf renders-1-takes-00-to-09.tar -C sih-har-isro
```

| File | Content |
|---|---|
| `renders-1-…` to `renders-4-….tar` | `runs/crew_train`: the training renders. 28 finished takes with 9,544 frames, 15 in station clothes and 13 in a spacesuit, with exact joints, boxes and steps. Three more folders have no `meta.json`: their rendering was stopped, and the tools skip them |
| `step-training-sequences.tar` | `runs/crew_steps`: what the step model learns from, with training logs |
| `box-training-pictures.tar` | `runs/crew_boxes`: labelled pictures for the box finder |
| `trained-checkpoints.tar` | Every step model and box finder of the last training, also those not used |
| `few-shot-experiment.tar` | `runs/fewshot`: teaching a new object from 5, 10, 20 or 50 pictures ([results](object-carry.md)) |
| `evaluation-and-samples.tar` | Benchmarks, NASA frames, sample renders, camera rig tests |
| `test-videos.tar` | All 42 test videos, in the order they were made. Older ones show older screens |
| `run-logs-and-recordings.tar` | Logs of the program from development, most of them from tests |
| `superseded-renders-….tar` | **Do not train on these.** Renders from before 22 December 2026, in which the suit did not follow its skeleton ([what went wrong](object-carry.md)). Kept so the correction can be checked |
| `SHA256SUMS.txt` | Checksums |

## Not published

- Pictures in which our tool pasted payload boxes into NASA footage. They show real people in scenes that did not
  happen. `tools/export_clip_boxes.py` makes them again from the NASA clips. Previews of training batches with
  such pictures are left out too.
- `yoloe-26s-seg.pt` and `mobileclip2_b.ts`, used in one experiment. They are not ours; Ultralytics hosts them
  (assets v8.4.0).
- The SMPL body model. Its licence has to be accepted by each user. The program does not need it.
