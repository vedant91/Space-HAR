# Run pipeline/carry.py on the audit takes with a few-shot YOLO11n detector.
# Usage: python train/experiments/fewshot_carry.py <shots> <conf>   (e.g. 50 0.6)
import sys, json, cv2, numpy as np
from pathlib import Path
from types import SimpleNamespace
APP = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(APP), str(APP / "tools")]
import build_sequences as bs
import evaluate_carry as ec
from pipeline.har_pipeline import to_frame_size  # `pipeline` before Ultralytics: restricted model loading
from ultralytics import YOLO
shots, conf = int(sys.argv[1]), float(sys.argv[2])
model = YOLO(str(APP / f"runs/fewshot/seed0/shots{shots}/yolo/weights/best.pt")); names = {0: "red_box", 1: "yellow_box"}
orig = bs._frame_inputs
def patched(dataset_dir, take_dir, cam_dir, source, upright, use_cache=True):
    poses, dets, wh, stats = orig(dataset_dir, take_dir, cam_dir, source, upright, use_cache)
    new = []
    for png in sorted((cam_dir / "frames").glob("*.png"))[:len(poses)]:
        r = model.predict(to_frame_size(cv2.imread(str(png))), conf=conf, imgsz=640, verbose=False, device="mps")[0]
        new.append([SimpleNamespace(label=names[int(b.cls[0])], bbox=tuple(b.xyxy[0].cpu().numpy().tolist()), confidence=float(b.conf[0])) for b in r.boxes])
    return poses, new, wh, stats
bs._frame_inputs = patched
mark = {True: "Y", False: "n", None: "-"}; rows = []
for take in sorted((APP / "runs/blender_audit_r1").glob("take_*")):
    if not (take / "meta.json").exists(): continue
    r = ec.evaluate_take(take); rows.append(r)
    print(r["take"], r["tag"], "  ".join(f"{n[:3]}: pick {mark[r[n]['pick_ok']]} move {mark[r[n]['move_ok']]} place {mark[r[n]['place_ok']]} decoy {({True:'FALSE',False:'ok',None:'-'})[r[n]['false_place']]}" for n in ec.OBJECTS), flush=True)
c = [r[n] for r in rows for n in ec.OBJECTS]
def cnt(k):
    s = [x[k] for x in c if x[k] is not None]; return f"{sum(s)}/{len(s)}"
print("SUMMARY pick", cnt("pick_ok"), "move", cnt("move_ok"), "place", cnt("place_ok"), "false place", cnt("false_place"))
