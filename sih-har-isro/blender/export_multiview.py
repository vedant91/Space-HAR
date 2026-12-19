"""Export synchronized views, camera geometry and rig joints for a floating BAS take."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import build
from bas_har.common import look_at
from bas_har.groundtruth import GroundTruthSampler


def export(out, frames, stride):
    out.mkdir(parents=True, exist_ok=False)
    w, h = 640, 360
    built = build(seed=9721, body_roll_deg=75, body_pitch_deg=35,
                  frames_per_step=24, resolution=(w, h), samples=4)
    scene = built["scene"]
    mounts = {"front": (-.35, -1.95, 1.45), "side": (1.45, -.85, 1.7),
              "top": (-.4, -1.05, 2.16), "bottom": (-.45, -.85, .22)}
    views = []
    truth = []
    for index, ((name, location), cam) in enumerate(zip(mounts.items(), built["cameras"].values())):
        scene.camera = cam
        cam.location = location
        look_at(cam, (-.36, -.36, 1.3))
        cam.data.lens = 15
        bpy.context.view_layer.update()
        sampler = GroundTruthSampler(scene, cam, built["crew"]["rig"], built["payload"])
        view = np.diag([1, -1, -1, 1]) @ np.array(cam.matrix_world.inverted())
        focal = w * cam.data.lens / cam.data.sensor_width
        calibration = dict(K=[[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]],
                           R=view[:3, :3].tolist(), t=view[:3, 3].tolist(), size=[w, h])
        views.append(dict(video=name + ".mp4", calibration=calibration))
        folder = out / name
        folder.mkdir()
        for i, frame in enumerate(range(scene.frame_start, scene.frame_end + 1, stride)):
            if i == frames:
                break
            scene.frame_set(frame)
            if index == 0:
                _, world = sampler.sample_pose(bpy.context.evaluated_depsgraph_get())
                truth.append(world)
            scene.render.filepath = str((folder / f"{i:04}.png").resolve())
            bpy.ops.render.render(write_still=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-framerate", f"{scene.render.fps}/{stride}",
                        "-i", str(folder / "%04d.png"), "-pix_fmt", "yuv420p", str(out / (name + ".mp4"))],
                       check=True)
    (out / "rig.json").write_text(json.dumps({"views": views}, indent=2))
    np.save(out / "truth_m.npy", truth)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--stride", type=int, default=8)
    args = ap.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    if min(args.frames, args.stride) <= 0:
        ap.error("frames and stride must be positive")
    export(args.out, args.frames, args.stride)
