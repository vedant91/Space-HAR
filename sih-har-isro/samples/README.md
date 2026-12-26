# Videos to try the program with

```sh
python main.py --video samples/complete_run_spacesuit.mp4
```

| File | What happens |
|---|---|
| `complete_run_spacesuit.mp4` | All eight steps in order, in a spacesuit |
| `complete_run_station_clothes.mp4` | All eight steps in order, in station clothes |
| `complete_run_upside_down.mp4` | All eight steps in order, by crew hanging upside down |
| `step_3_left_out_then_corrected.mp4` | Steps 3 to 5 come too late: an alarm, the correction, then all eight steps |

All are renders of our digital twin. The step model did not train on these takes; they were used to choose
settings.

`step_3_…` is cut together from `complete_run_station_clothes`. After the first cut the red box suddenly
lies outside the main box, which no real run would show, so the program can take step 3 for done. It is a
demonstration, not a test: [measured](../docs/bas-perception.md#how-many-readings-a-second-26-december-2026).
