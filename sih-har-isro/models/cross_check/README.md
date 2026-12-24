# Evidence for the step model's score

A model must not be scored on videos it learned from. So it was trained three times, each time without six
other rendered takes, and scored on those six. Scored on 24 December 2026 with the code of that day.

| Model | Takes left out of the training | Score |
|---|---|---|
| `../lstm_blender_core.pt`, the one the program uses | 1, 8, 13, 20, 28, 33 | `set1.json` |
| `set2.pt` | 3, 6, 12, 16, 24, 29 | `set2.json` |
| `set3.pt` | 2, 5, 14, 17, 25, 31 | `set3.json` |

The rules around the model were chosen on sets 1 and 2. Set 3 was scored once, with everything fixed. The box
finder learned from the takes of sets 2 and 3.

To repeat it, unpack the renders ([data.md](../../docs/data.md)) and run, from `sih-har-isro`:

```sh
python tools/evaluate_system.py runs/crew_train --model models/cross_check/set3.pt --takes 2,5,14,17,25,31 --out set3.json --no-speed
```
