"""
How many labelled example frames does a new object need?

Fine-tunes YOLOE-26s on N labelled frames per object (red box, yellow box),
taken only from the rendered core takes, and scores every model on the
rendered audit takes (unseen seeds and attitudes) against their true boxes.

    YOLO_AUTOINSTALL=False YOLO_OFFLINE=True \
    python train/experiments/fewshot_objects.py --shots 5 10 20 50 --out runs/fewshot

Ways to adapt:
  probe  YOLOE-26s, linear probing: only the class-scoring layers train
         (YOLOE's own recipe for few-shot); everything else stays pretrained
  full   YOLOE-26s, every layer trains
  yolo   YOLO11n (2.6 M parameters, general COCO pretraining, no payload
         classes), every layer trains as an ordinary detector

Synthetic renders only. Labels are the renders' exact boxes, cleaner than a
person drawing them.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP))
# Restricted model loading: `pipeline` sets it, and has to come before Ultralytics.
import pipeline  # noqa: E402,F401

CLASSES = ("red_box", "yellow_box")
PROMPTS = ("red box", "yellow box")
BASE = APP / "runs/weights/yoloe-26s-seg.pt"


def frames(take_dirs, step=1):
    """(png path, {class: normalised box}) for every `step`-th frame, visible boxes only."""
    for take in take_dirs:
        meta = json.loads((take / "meta.json").read_text(encoding="utf-8"))
        cam = take / meta["cameras"][0]
        pay = json.loads((cam / "payload.json").read_text(encoding="utf-8"))
        pngs = sorted((cam / "frames").glob("*.png"))
        w, h = meta["resolution"]
        for i in range(0, min(len(pngs), len(pay)), step):
            yield pngs[i], {c: [v / s for v, s in zip(pay[i][c]["bbox"], (w, h, w, h))]
                            for c in CLASSES if pay[i][c]["visible"]}


def write_split(items, root: Path):
    """YOLO segmentation layout; a box is its own rectangle polygon."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    for k, (png, boxes) in enumerate(items):
        stem = f"{png.parents[2].name}_{png.stem}_{k}"
        cv2.imwrite(str(root / "images" / f"{stem}.jpg"), cv2.imread(str(png)))
        lines = []
        for c, (x0, y0, x1, y1) in boxes.items():
            lines.append(f"{CLASSES.index(c)} {x0} {y0} {x1} {y0} {x1} {y1} {x0} {y1}")
        (root / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def pick(pool, shots, rng):
    """`shots` frames per class (a frame showing both counts for both)."""
    chosen, count = [], {c: 0 for c in CLASSES}
    for png, boxes in rng.sample(pool, len(pool)):
        if any(count[c] < shots for c in boxes):
            chosen.append((png, boxes))
            for c in boxes:
                count[c] += 1
        if all(v >= shots for v in count.values()):
            break
    return chosen


def train(mode, data_yaml, out: Path, epochs):
    from ultralytics import YOLO, YOLOE
    if mode == "yolo":
        YOLO(str(BASE.with_name("yolo11n.pt"))).train(
            data=str(data_yaml), epochs=epochs, imgsz=640, batch=8, workers=0, device="mps",
            project=str(out.parent), name=out.name, exist_ok=True, plots=False, verbose=False,
            close_mosaic=0, patience=epochs, seed=0)
        return out / "weights" / "best.pt"
    from ultralytics.models.yolo.yoloe import YOLOEPESegTrainer, YOLOESegTrainer

    model = YOLOE(str(BASE))
    model.set_classes(list(PROMPTS), model.get_text_pe(list(PROMPTS)))   # start from the names
    kwargs = dict(data=str(data_yaml), epochs=epochs, imgsz=640, batch=8, workers=0, device="mps",
                  project=str(out.parent), name=out.name, exist_ok=True, plots=False, verbose=False,
                  close_mosaic=0, patience=epochs, seed=0)
    if mode == "probe":
        head = len(model.model.model) - 1
        freeze = [str(f) for f in range(head)]
        freeze += [f"{head}.{n}" for n, _ in model.model.model[-1].named_children() if "cv3" not in n]
        freeze += [f"{head}.cv3.{i}.{j}" for i in range(3) for j in range(2)]
        model.train(trainer=YOLOEPESegTrainer, freeze=freeze, lr0=1e-3, **kwargs)
    else:
        model.train(trainer=YOLOESegTrainer, lr0=1e-3, **kwargs)
    return out / "weights" / "best.pt"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def score(weights, names, test, conf, imgsz=640) -> dict:
    """Recall and false boxes per class at IoU >= 0.5. `names` maps the model's
    class ids to CLASSES."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    tally = {c: [0, 0, 0] for c in CLASSES}   # found, visible, false
    for png, truth in test:
        img = cv2.imread(str(png))
        h, w = img.shape[:2]
        r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False, device="mps")[0]
        dets = [(names.get(int(b.cls[0])), (b.xyxy[0].cpu().numpy() / [w, h, w, h]).tolist()) for b in r.boxes]
        for c in CLASSES:
            mine = [box for lab, box in dets if lab == c]
            hit = c in truth and any(iou(box, truth[c]) >= 0.5 for box in mine)
            tally[c][0] += hit
            tally[c][1] += c in truth
            tally[c][2] += sum(1 for box in mine if not (c in truth and iou(box, truth[c]) >= 0.5))
    return {c: {"recall": round(f / max(v, 1), 3), "found": f, "visible": v, "false_boxes": fp}
            for c, (f, v, fp) in tally.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shots", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--modes", nargs="+", default=["probe", "full"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=APP / "runs/fewshot")
    args = ap.parse_args()
    args.out = args.out.resolve()

    dev = sorted(t for t in (APP / "runs/blender_core_r2").glob("take_*") if (t / "meta.json").exists())
    audit = sorted(t for t in (APP / "runs/blender_audit_r1").glob("take_*") if (t / "meta.json").exists())
    pool = [f for f in frames(dev, step=5) if f[1]]
    test = list(frames(audit, step=15))
    rng = random.Random(args.seed)
    val = rng.sample(pool, 40)
    pool = [f for f in pool if f not in val]
    report_path = args.out / f"report_seed{args.seed}.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}

    def record(key, value):
        report[key] = value
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(key, json.dumps(value), flush=True)

    ids = dict(enumerate(CLASSES))
    if "shipped_yolo" not in report:
        from ultralytics import YOLO
        shipped = YOLO(str(APP / "models/yolo_boxes.pt"))
        record("shipped_yolo", score(APP / "models/yolo_boxes.pt",
                                     {i: n for i, n in shipped.names.items()}, test, 0.25))
    if "zero_shot" not in report:
        from ultralytics import YOLOE
        zs = YOLOE(str(BASE))
        zs.set_classes(list(PROMPTS), zs.get_text_pe(list(PROMPTS)))
        zs_path = args.out / "zero_shot.pt"
        zs_path.parent.mkdir(parents=True, exist_ok=True)
        zs.save(str(zs_path))
        record("zero_shot", score(zs_path, ids, test, 0.15))

    write_split(val, args.out / f"seed{args.seed}" / "val")
    for shots in args.shots:
        chosen = pick(pool, shots, random.Random(args.seed * 1000 + shots))
        root = args.out / f"seed{args.seed}" / f"shots{shots}"
        write_split(chosen, root / "train")
        data = root / "data.yaml"
        data.write_text(f"path: {root.parent}\ntrain: {root / 'train' / 'images'}\n"
                        f"val: {root.parent / 'val' / 'images'}\nnames:\n"
                        + "".join(f"  {i}: {p}\n" for i, p in enumerate(PROMPTS)), encoding="utf-8")
        for mode in args.modes:
            key = f"{mode}_{shots}"
            if key in report:
                continue
            best = train(mode, data, root / mode, args.epochs)
            record(key, {"train_frames": len(chosen), **score(best, ids, test, 0.25)})


if __name__ == "__main__":
    main()
