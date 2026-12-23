# The monitor page

```sh
python main.py --camera 0                    # opens the monitor in your browser
python main.py --video clip.mp4
python main.py --project projects/my-project.json --camera 0
```

The page shows the camera picture with body, skeleton and boxes, the step being done, what the camera
sees, a list of what happened, the procedure along Earth's horizon, and a large 3D body. Finished steps
lie in daylight, the sun stands at the current step, and a step that was left out turns red.

- Drag the body to turn it, scroll to zoom, double-click to reset. Limbs nobody can see are blue glass:
  they are guesses.
- **Body and skeleton**, **Body** and **Skeleton** change both views.
- **Open video**, **Use camera** and **Play again** start another run without a restart. A video opened
  this way is copied to a temporary folder, which is deleted when the program ends.
- A step the camera cannot check waits for **Confirm the crew did this**.
- Closing the page does not stop the monitoring or the recording. Ctrl-C in the terminal does.

Any current browser with WebGL 2 will do. Everything comes from this machine, so it works offline.

## Watching from another machine

```sh
python main.py --camera 0 --share
```

prints an address that others in the same network can open. They can watch. They cannot confirm steps,
open videos or stop the run; only a browser on the machine itself can. The picture is not encrypted and
there is no password, so share only in a network you trust.

`--stream` still sends the raw video to one receiver.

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
| `gui/web/space.js` | All drawing on the graphics card: sky, horizon, picture, bodies |
| `gui/web/monitor.js` | Receives the stream, keeps picture and body in step, fills in the text |
| `pipeline/playback.py` | Plays the source at its own speed beside the analysis |
| `models/body_mesh_fine.npz` | A finer version of the body mesh, for the graphics card. `tools/build_body_mesh.py` makes both |
