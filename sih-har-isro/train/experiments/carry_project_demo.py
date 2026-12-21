"""
A named-object project, start to finish, on rendered footage.

    YOLO_AUTOINSTALL=False YOLO_OFFLINE=True python train/experiments/carry_project_demo.py runs/carry-demo

1. labels 50 frames per object from the core takes (the renders' exact boxes
   stand in for hand-drawn ones) and writes a YOLO dataset;
2. trains the detector with tools/train_objects.py (threshold from held-out frames);
3. writes a project through config.procedure.make_carry_procedure, with the
   regions an operator would draw on a still of the audit camera;
4. runs the project through HARPipeline, frame by frame, on every audit take
   (seeds and attitudes the detector never saw) and reports which steps the
   state machine confirmed.

Synthetic Blender renders; nothing here measures a real camera.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(APP), str(APP / "tools"), str(APP / "train/experiments")]

import fewshot_objects as fs  # noqa: E402
import train_objects  # noqa: E402
from config.procedure import make_carry_procedure  # noqa: E402
from config.project import load_project  # noqa: E402

NAMES = ["red box", "yellow box"]
SHOTS = 50


def build_dataset(out: Path):
    """SHOTS frames per object from the core takes, in time order."""
    dev = sorted(t for t in (APP / "runs/blender_core_r2").glob("take_*") if (t / "meta.json").exists())
    pool = [f for f in fs.frames(dev, step=5) if f[1]]
    chosen = fs.pick(pool, SHOTS, random.Random(0))
    chosen.sort(key=lambda f: (f[0].parents[2].name, f[0].name))
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    for k, (png, boxes) in enumerate(chosen):
        stem = f"{k:04d}"
        cv2.imwrite(str(out / "images" / f"{stem}.jpg"), cv2.imread(str(png)))
        lines = []
        for cls, key in enumerate(("red_box", "yellow_box")):
            if key in boxes:
                x0, y0, x1, y1 = boxes[key]
                lines.append(f"{cls} {(x0 + x1) / 2} {(y0 + y1) / 2} {x1 - x0} {y1 - y0}")
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return len(chosen)


def regions_from(take: Path) -> dict:
    """What an operator would draw on a still: each box's start and end, grown by one box size."""
    import evaluate_carry as ec
    meta = json.loads((take / "meta.json").read_text())
    gt = ec.truth(take / meta["cameras"][0], meta["resolution"])
    out = {}
    for key, label in (("red_box", "red"), ("yellow_box", "yellow")):
        out[f"{label} start"] = ec.grown("s", gt[key]["boxes"][0]).box
        out[f"{label} tray"] = ec.grown("t", gt[key]["boxes"][-1]).box
    return {k: [round(v, 4) for v in box] for k, box in out.items()}


def main():
    out = (Path(sys.argv[1]) if len(sys.argv) > 1 else APP / "runs/carry-demo").resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit = sorted(t for t in (APP / "runs/blender_audit_r1").glob("take_*") if (t / "meta.json").exists())
    n = build_dataset(out / "data")
    print(f"labelled {n} frames", flush=True)

    steps = ("Pick up the red box from red start\nMove the red box\nPlace the red box in red tray\n"
             "Pick up the yellow box from yellow start\nMove the yellow box\nPlace the yellow box in yellow tray\n"
             "Check that both boxes are secure")
    project = make_carry_procedure("Carry demo", steps, NAMES, regions_from(audit[0]), voice=False)
    path = out / "carry-demo.json"
    path.write_text(json.dumps(project, indent=2) + "\n")
    manifest = train_objects.train(out / "data", NAMES, out / project["detector"], path)
    print("trained", json.dumps({k: manifest[k] for k in ("threshold", "frames", "held_out")}), flush=True)

    from pipeline.har_pipeline import HARPipeline
    results = {}
    for take in audit:
        meta = json.loads((take / "meta.json").read_text())
        frames = sorted((take / meta["cameras"][0] / "frames").glob("*.png"))
        p = HARPipeline(project=load_project(path), headless=True, enable_voice=False, enable_recording=False, use_threaded=False)
        try:
            for i, png in enumerate(frames):
                p.process_frame(cv2.imread(str(png)), timestamp=i / float(meta["fps"]))
            summary = p.state_machine.get_status_summary()
            results[take.name] = {"tag": meta["tag"], "completed": [s["id"] for s in summary["steps"] if s["status"] == "COMPLETED"],
                                  "events": {o: v.events for o, v in p.carry.verifiers.items()}}
        finally:
            p.close()
        print(take.name, meta["tag"], "confirmed steps", results[take.name]["completed"], flush=True)
    (out / "result.json").write_text(json.dumps({"manifest": manifest, "takes": results}, indent=2))


if __name__ == "__main__":
    main()
