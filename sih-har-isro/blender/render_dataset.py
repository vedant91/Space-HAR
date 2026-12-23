"""
Render the BAS HAR dataset: photoreal frames plus exact per-frame ground truth.

Each "take" is one performance of the protocol under one set of conditions
(crew orientation, lighting, clutter, sequence), rendered from one or more
fixed payload cameras. Written per take/camera:

    take_XXXX/meta.json
    take_XXXX/<camera>/frames/00000.png ...
    take_XXXX/<camera>/pose_2d.npy      (T, 132)  MediaPipe convention
    take_XXXX/<camera>/pose_world.npy   (T, 33, 3) metric, world frame
    take_XXXX/<camera>/labels.npy       (T,)      step id per frame
    take_XXXX/<camera>/payload.json     per-frame true boxes + visibility

The variation axes are chosen to attack the specific weaknesses of the
existing pipeline rather than to add generic diversity:

  body_roll   The whole point of the "orientation-agnostic" requirement. A
              crew member at 0, 45, 90 and 180 degrees relative to the rack
              is the case a floor-referenced pose model cannot handle, and
              the case `pipeline/rack_frame.py` was written for but has never
              had data to be validated against.
  lighting    Nominal / dim / one-luminaire-failed. A model trained under a
              single fixed light rig learns the rig.
  distractors Whether anything else in frame sits near the payload HSV bands.
              "harsh" uses ISS-accurate pale-gold handrails, which genuinely
              do fall close to HSV_YELLOW - that measures how much of the
              detector's reported recall is an artifact of a clean scene.
  sequence    Nominal 1..8, a skip, and a skip-then-correct. The state
              machine's hold/recovery path currently only ever sees
              hand-written perfect predictions.

Resumable: a take whose meta.json already exists is skipped, so a long run
can be interrupted and restarted without losing work.

Run:
    blender --background --factory-startup --python blender/render_dataset.py -- \
        --out dataset/blender --plan smoke
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_scene                                   # noqa: E402
from bas_har import astronaut as ASTRO               # noqa: E402
from bas_har import common as C                      # noqa: E402
from bas_har import groundtruth as GT                # noqa: E402
from bas_har import materials as M                   # noqa: E402
from bas_har import render as R                      # noqa: E402

NOMINAL = list(range(1, 9))
SKIP_STEP2 = [1, 3, 4, 5, 6, 7, 8]
RECOVER_STEP2 = [1, 3, 2, 3, 4, 5, 6, 7, 8]
YELLOW_FIRST = [1, 2, 6, 7, 8, 3, 4, 5]
NO_LOOK = [1, 2, 3, 5, 6, 8]


def remount(camera, name: str, seed: int) -> None:
    """Put the camera up a little differently, as every real installation is.
    With one fixed mount the box detector learned where in the picture the
    boxes usually are, and reported them inside the closed container.

    Height runs from 5 cm below the preset to 30 above: at the preset the
    container hides most of the left tray, about 20 cm higher both trays show,
    and past 2.04 m the overhead structure is in the way."""
    rng = random.Random(seed * 31 + 7)

    def off(metres):
        return Vector([rng.uniform(-metres, metres) for _ in range(3)])
    location, target, lens, roll = R.CAMERA_PRESETS[name]
    camera.location = Vector(location) + off(0.12)
    camera.location.z = location[2] + rng.uniform(-0.05, 0.30)
    camera.data.lens = lens * rng.uniform(0.92, 1.08)
    C.look_at(camera, Vector(target) + off(0.08), roll=math.radians(roll + rng.uniform(-5.0, 5.0)))


def build_plan(name: str) -> list:
    """Return a list of take specifications."""
    if name == "smoke":
        return [
            dict(seed=11, roll=0.0, lighting="nominal", distractors="moderate",
                 sequence=NOMINAL, cameras=["payload_a"], frames_per_step=20),
        ]

    if name == "orientation":
        # One axis at a time, so an accuracy drop is attributable.
        return [
            dict(seed=100 + i, roll=r, lighting="nominal", distractors="moderate",
                 sequence=NOMINAL, cameras=["payload_a"], frames_per_step=45)
            for i, r in enumerate((0.0, 25.0, 45.0, 90.0, 135.0, 180.0, -45.0, -90.0))
        ]

    if name == "study":
        # The plan actually rendered for this project, sized to the available
        # hardware (no CUDA GPU here, so EEVEE on an 8-thread CPU at ~4 s a
        # frame). Every take earns its render time by isolating one variable:
        #
        #   0-5   crew orientation sweep. Train/test are split BY TAKE, so a
        #         held-out orientation is genuinely unseen - the thing the
        #         orientation-agnostic requirement is actually about.
        #   6-7   lighting degradation.
        #   8-9   colour clutter, for honest HSV recall.
        #  10-11  protocol errors, for the state machine's hold/recovery path.
        plan = []
        for i, roll in enumerate((0.0, 45.0, 90.0, 135.0, 180.0, -45.0)):
            plan.append(dict(seed=200 + i, roll=roll, lighting="nominal",
                             distractors="moderate", sequence=NOMINAL,
                             cameras=["payload_a"], frames_per_step=32,
                             tag=f"orient_{int(roll)}"))
        for i, (light, roll) in enumerate((("dim", 0.0), ("single_fail", 90.0))):
            plan.append(dict(seed=300 + i, roll=roll, lighting=light,
                             distractors="moderate", sequence=NOMINAL,
                             cameras=["payload_a"], frames_per_step=32,
                             tag=f"light_{light}"))
        for i, dis in enumerate(("none", "harsh")):
            plan.append(dict(seed=400 + i, roll=0.0, lighting="nominal",
                             distractors=dis, sequence=NOMINAL,
                             cameras=["payload_a"], frames_per_step=32,
                             tag=f"clutter_{dis}"))
        for i, (seq, tag) in enumerate(((SKIP_STEP2, "skip"),
                                        (RECOVER_STEP2, "recover"))):
            plan.append(dict(seed=500 + i, roll=0.0, lighting="nominal",
                             distractors="moderate", sequence=seq, tag=tag,
                             cameras=["payload_a"], frames_per_step=32))
        return plan

    if name == "core":
        # 120 frames/step: after speed jitter (0.88-1.14 x 0.94-1.06) the
        # shortest step is ~99 frames, still longer than the 90-frame
        # (3 s at 30 fps) window, so the 0.75 purity filter keeps windows.
        # Every attitude take is tagged so any one can be held out.
        # Default holdout: orient_180, orient_-60, yaw_90, pitch_60.
        fps = 120
        base = dict(lighting="nominal", distractors="moderate",
                    sequence=NOMINAL, cameras=["payload_a"], frames_per_step=fps)
        plan = []
        # Roll: in-plane, the axis upright_pose cancels.
        for i, roll in enumerate((0.0, 30.0, 60.0, 90.0, 180.0, -30.0, -60.0, -90.0)):
            plan.append(dict(base, seed=200 + i, roll=roll, tag=f"orient_{int(roll)}"))
        # Yaw and pitch: out-of-plane, the axes image rotation cannot undo.
        for i, yaw in enumerate((45.0, 90.0, -45.0)):
            plan.append(dict(base, seed=250 + i, roll=0.0, yaw=yaw, tag=f"yaw_{int(yaw)}"))
        for i, pitch in enumerate((30.0, -30.0, 60.0)):
            plan.append(dict(base, seed=270 + i, roll=0.0, pitch=pitch,
                             tag=f"pitch_{int(pitch)}"))
        # Lighting stress, upright and inverted.
        for i, (light, roll) in enumerate((("dim", 0.0), ("dim", 90.0),
                                           ("single_fail", 0.0), ("single_fail", 180.0))):
            plan.append(dict(base, seed=300 + i, roll=roll, lighting=light,
                             tag=f"light_{light}_{int(roll)}"))
        # Colour-distractor stress for the HSV detector.
        for i, dis in enumerate(("none", "harsh")):
            plan.append(dict(base, seed=400 + i, roll=0.0, distractors=dis,
                             tag=f"clutter_{dis}"))
        # Protocol error cases for the state machine (excluded from training).
        for i, (seq, tag) in enumerate(((SKIP_STEP2, "skip"),
                                        (RECOVER_STEP2, "recover"))):
            plan.append(dict(base, seed=500 + i, roll=0.0, sequence=seq, tag=tag))
        # Unseen camera geometry, evaluation only (excluded from training).
        plan.append(dict(base, seed=600, roll=0.0, cameras=["payload_wide"],
                         tag="heldout_view"))
        # Dense roll ladder, 40-85 deg both directions: the original sweep
        # jumps 30 -> 60 -> 90 with exactly one take per angle, and the
        # custom HMR model (train/hmr3d_model.py) goes from 0.80 tracked at
        # 30 deg to 0.00 at 60 - too sharp a cliff across 30 deg to be pure
        # self-occlusion, which should degrade gradually. Filling the gap
        # tests whether that cliff is sparse-data or a real information
        # limit. APPENDED, never inserted: indices are assigned by list
        # position (see main()), so anything added here must come after
        # every existing entry or it silently renumbers takes 0-22 that
        # dataset/hmr3d_cache, dataset/seq_blender_core*, and every reported
        # number in docs/ already key by that exact index.
        for i, roll in enumerate((40.0, 50.0, 65.0, 75.0, 85.0,
                                  -40.0, -50.0, -65.0, -75.0, -85.0)):
            plan.append(dict(base, seed=700 + i, roll=roll, tag=f"orient_{int(roll)}"))
        return plan

    if name == "audit":
        # Independent synthetic audit. Seeds and attitudes that appear in no
        # other plan, so no checkpoint trained from `core` has seen these
        # performances, whichever takes it held out. Evaluation only: a take
        # from this plan that reaches a training set stops being an audit.
        base = dict(lighting="nominal", distractors="moderate", sequence=NOMINAL,
                    cameras=["payload_a"], frames_per_step=120, roll=0.0)
        return [
            dict(base, seed=800, roll=15.0, tag="audit_roll_15"),
            dict(base, seed=801, roll=120.0, tag="audit_roll_120"),
            dict(base, seed=802, roll=-150.0, tag="audit_roll_-150"),
            dict(base, seed=803, yaw=30.0, tag="audit_yaw_30"),
            dict(base, seed=804, yaw=-90.0, tag="audit_yaw_-90"),
            dict(base, seed=805, pitch=45.0, tag="audit_pitch_45"),
            dict(base, seed=806, pitch=-60.0, tag="audit_pitch_-60"),
            dict(base, seed=807, roll=135.0, lighting="dim", tag="audit_dim_135"),
        ]

    if name in ("crew_train", "crew_test"):
        # Station clothes and the pressure suit, each in every row. The first
        # sets rendered after the rigid suit was fixed (22 December 2026).
        # Train and test share no seed, attitude, person or camera mount;
        # crew_test is for the final measurement only.
        rows = {"crew_train": [   # roll, yaw, pitch, lighting, distractors, sequence
            (0, 0, 0, "nominal", "moderate", NOMINAL), (40, 0, 0, "nominal", "harsh", NOMINAL),
            (85, 0, 0, "dim", "moderate", NOMINAL), (130, 0, 0, "nominal", "none", NOMINAL),
            (180, 0, 0, "nominal", "moderate", NOMINAL), (-50, 0, 0, "single_fail", "moderate", NOMINAL),
            (-95, 0, 0, "nominal", "harsh", NOMINAL), (-140, 0, 0, "dim", "none", NOMINAL),
            (0, 45, 0, "nominal", "moderate", NOMINAL), (0, -45, 0, "single_fail", "harsh", NOMINAL),
            (0, 0, 35, "nominal", "none", NOMINAL), (0, 0, -35, "dim", "moderate", NOMINAL),
            (60, 0, 0, "dim", "harsh", NOMINAL), (155, 0, 0, "single_fail", "none", NOMINAL),
            (0, 30, -20, "nominal", "moderate", NOMINAL), (25, 20, 0, "nominal", "moderate", YELLOW_FIRST),
            (-20, 0, 0, "nominal", "none", YELLOW_FIRST), (-70, 0, 0, "nominal", "moderate", NO_LOOK)],
            "crew_test": [
            (15, 0, 0, "nominal", "moderate", NOMINAL), (110, 0, 0, "nominal", "harsh", NOMINAL),
            (-160, 0, 0, "dim", "moderate", NOMINAL), (0, 65, 0, "nominal", "none", NOMINAL),
            (0, -20, 50, "single_fail", "moderate", NOMINAL), (0, 0, -55, "nominal", "harsh", NOMINAL),
            (-30, 0, 0, "nominal", "moderate", YELLOW_FIRST)]}[name]
        # Training frames land on the activity model's 100 ms grid; test takes
        # run at 15 fps, near the live rate.
        first, stride = (1000, 3) if name == "crew_train" else (2000, 2)
        return [dict(seed=first + 100 * o + i, roll=float(r), yaw=float(y), pitch=float(p), lighting=light, distractors=dis,
                     sequence=seq, cameras=["payload_a"], frames_per_step=120, outfit=outfit, stride=stride, remount=True,
                     tag=f"{outfit}_r{r}_y{y}_p{p}" + ("" if seq is NOMINAL else "_order"))
                for o, outfit in enumerate(("shirt", "suit")) for i, (r, y, p, light, dis, seq) in enumerate(rows)]

    raise SystemExit(f"unknown plan '{name}'")


def render_take(spec: dict, out_root: Path, resolution, samples: int,
                write_frames: bool = True, gt_only: bool = False) -> dict:
    take_dir = out_root / f"take_{spec['index']:04d}"
    meta_path = take_dir / "meta.json"
    if meta_path.exists():
        print(f"SKIP take_{spec['index']:04d} (already done)", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    built = build_scene.build(
        seed=spec["seed"],
        body_roll_deg=spec["roll"],
        facing_deg=spec.get("yaw", 0.0),
        body_pitch_deg=spec.get("pitch", 0.0),
        lighting=spec["lighting"],
        distractors=spec["distractors"],
        sequence=spec["sequence"],
        frames_per_step=spec["frames_per_step"],
        resolution=resolution,
        samples=samples,
        outfit=spec.get("outfit", "suit"),
    )
    stride = spec.get("stride", 1)     # render every Nth frame of the 30 fps motion
    scene = built["scene"]
    meta = built["meta"]
    rig = built["crew"]["rig"]
    payload = built["payload"]

    # The labels come from the skeleton, the picture from the suit: refuse a
    # take in which they are not the same pose.
    for frame in (scene.frame_start, (scene.frame_start + scene.frame_end) // 2, scene.frame_end):
        scene.frame_set(frame)
        error = ASTRO.skin_error(built["crew"])
        if error > 0.01:
            raise RuntimeError(f"take {spec['index']}: the rendered suit is {error:.3f} m from its skeleton at "
                               f"frame {frame}. The labels would not describe the images.")

    # And the same for the hands: where "held" says a hand is on a box, it is.
    held = meta["held"][::stride]
    for offset in range(0, len(held), 5):
        scene.frame_set(scene.frame_start + offset * stride)
        error = ASTRO.grip_error(built["crew"], "".join(held[offset]))
        if error > 0.01:
            raise RuntimeError(f"take {spec['index']}: a hand labelled as holding a box is {error:.2f} m from it")

    take_dir.mkdir(parents=True, exist_ok=True)
    per_camera = {}

    for cam_name in spec["cameras"]:
        cam = built["cameras"][cam_name]
        if spec.get("remount"):
            remount(cam, cam_name, spec["seed"])
        scene.camera = cam
        cam_dir = take_dir / cam_name
        frame_dir = cam_dir / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)

        # Ground truth first, in one pass over the timeline. Doing it before
        # rendering means a run interrupted mid-render still leaves usable
        # labels, and it keeps the (cheap) sampling out of the (expensive)
        # render loop's timing.
        gt = GT.collect_take(scene, cam, rig, payload, meta["labels"],
                             scene.frame_start, scene.frame_end,
                             progress_every=0, stride=stride)
        np.save(cam_dir / "pose_2d.npy", gt["pose_2d"])
        np.save(cam_dir / "pose_world.npy", gt["pose_world"])
        np.save(cam_dir / "labels.npy", gt["labels"])
        (cam_dir / "payload.json").write_text(
            json.dumps(gt["payload"]), encoding="utf-8")

        if write_frames and not gt_only:
            # Frame-level resume. Sustained EEVEE work on an integrated GPU
            # can take the OpenGL driver down mid-run (observed here as an
            # EXCEPTION_ACCESS_VIOLATION inside ig9icd64.dll after a few
            # hundred frames). Skipping frames that already exist means the
            # supervising loop in tools/render_dataset_resilient.sh can just
            # relaunch Blender and continue, instead of losing the take.
            done = 0
            for offset, frame in enumerate(range(scene.frame_start, scene.frame_end + 1, stride)):
                target = frame_dir / f"{offset:05d}.png"
                if target.exists() and target.stat().st_size > 0:
                    done += 1
                    continue
                scene.frame_set(frame)
                scene.render.filepath = str((frame_dir / f"{offset:05d}").resolve())
                bpy.ops.render.render(write_still=True)
                done += 1
                if done % 25 == 0:
                    print(f"  {cam_name} {done}/{len(held)} "
                          f"({time.time() - t0:.0f}s)", flush=True)

        per_camera[cam_name] = {
            "frames": len(held),
            "pose_2d": "pose_2d.npy",
            "labels": "labels.npy",
            # Fixed mount: one transform describes the whole take. Recorded so
            # a regenerated cohort can be proven to share the camera geometry.
            "matrix_world": [[round(v, 6) for v in row] for row in cam.matrix_world],
            "lens_mm": cam.data.lens,
            "sensor_width_mm": cam.data.sensor_width,
        }

    payload_hsv = M.verify_payload_hsv()
    take_meta = {
        "index": spec["index"],
        "seed": spec["seed"],
        "body_roll_deg": spec["roll"],
        "facing_deg": spec.get("yaw", 0.0),
        "body_pitch_deg": spec.get("pitch", 0.0),
        "lighting": spec["lighting"],
        "distractors": spec["distractors"],
        "sequence": spec["sequence"],
        "tag": spec.get("tag", "nominal"),
        "cameras": list(spec["cameras"]),
        "frames_per_step": spec["frames_per_step"],
        "n_frames": len(held),
        "fps": meta["fps"] / stride,
        "outfit": built["outfit"],
        "look": built["look"],
        "held": held,                  # per frame: hands on [red, yellow]
        # First and last rendered frame of each step, counted from 1.
        "spans": [{**span, "start_frame": -((1 - span["start_frame"]) // stride) + 1,
                   "end_frame": (span["end_frame"] - 1) // stride + 1} for span in meta["spans"]],
        "style": meta.get("style"),
        "resolution": list(resolution),
        "samples": samples,
        "view_transform": scene.view_settings.view_transform,
        "blender_version": bpy.app.version_string,
        "payload_hsv_check": payload_hsv,
        "per_camera": per_camera,
        "frames_written": bool(write_frames and not gt_only),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(take_meta, indent=2), encoding="utf-8")
    print(f"TAKE {spec['index']:04d} done in {take_meta['elapsed_sec']}s "
          f"({len(held)} frames x {len(spec['cameras'])} cam)", flush=True)
    return take_meta


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset/blender")
    ap.add_argument("--plan", default="smoke",
                    choices=["smoke", "orientation", "study", "core", "audit", "crew_train", "crew_test"])
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="Render at most N takes")
    ap.add_argument("--start", type=int, default=0, help="First take index")
    ap.add_argument("--gt-only", action="store_true",
                    help="Write ground truth but skip image rendering")
    args = ap.parse_args(argv)

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    plan = build_plan(args.plan)
    for i, spec in enumerate(plan):
        spec["index"] = i

    selected = plan[args.start:]
    if args.limit:
        selected = selected[:args.limit]

    print(f"PLAN {args.plan}: {len(plan)} takes, running {len(selected)}", flush=True)
    index = []
    t0 = time.time()
    for spec in selected:
        index.append(render_take(spec, out_root, (args.width, args.height),
                                 args.samples, gt_only=args.gt_only))

    (out_root / "index.json").write_text(json.dumps({
        "plan": args.plan,
        "resolution": [args.width, args.height],
        "samples": args.samples,
        "takes": index,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"DATASET_OK {len(index)} takes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
