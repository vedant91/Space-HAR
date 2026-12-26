"""
Train the detector for a project's own objects from a few labelled frames.

    python tools/train_objects.py DATASET --names laptop "cable bag" \
        --out projects/move-laptop.detector.pt --project projects/move-laptop.json

DATASET holds images/ and labels/ (YOLO detection format, one `class cx cy w h`
line per box, normalised; any labelling tool, or tools/label_objects.py). The
class numbers follow --names. Training starts from models/yolo11n.pt, a small
general-purpose detector (2.6 M parameters, one-time download), entirely offline.

What it measured, on rendered payload boxes (docs/object-carry.md): about 50
labelled frames per object reach recall near the fully trained detector; 5 to
20 are unreliable. Frames are held out in blocks of 5 consecutive frames, so a
validation frame is never a neighbour of a training frame, and the confidence
threshold is chosen on those held-out frames and written into the project.
The held-out score comes from a model that never saw them; it is still the same
scene and the same camera, not a second site.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
# Restricted model loading: `pipeline` sets it, and has to come before Ultralytics.
import pipeline  # noqa: E402,F401

BASE = REPO / "models" / "yolo11n.pt"
RECOMMENDED = 50
BLOCK = 5
EXTENSIONS = (".jpg", ".jpeg", ".png")


def read_dataset(root: Path, names):
    """-> sorted [(image path, [(class, cx, cy, w, h)])]. Refuses a dataset the
    training could not learn from, naming the problem."""
    images = sorted(p for p in (root / "images").glob("*") if p.suffix.lower() in EXTENSIONS)
    if not images:
        raise ValueError(f"No images under {root / 'images'}")
    items = []
    for image in images:
        label = root / "labels" / (image.stem + ".txt")
        if not label.is_file():
            raise ValueError(f"{image.name} has no label file {label.name}. Delete the image or label it (an empty file means 'none visible').")
        boxes = []
        for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            try:
                cls, values = int(parts[0]), [float(v) for v in parts[1:]]
            except ValueError:
                raise ValueError(f"{label.name}:{number}: expected 'class cx cy w h'") from None
            if len(values) != 4 or not 0 <= cls < len(names):
                raise ValueError(f"{label.name}:{number}: expected 'class cx cy w h' with class < {len(names)}")
            cx, cy, w, h = values
            if not (0 < w <= 1 and 0 < h <= 1 and 0 <= cx - w / 2 and cx + w / 2 <= 1 and 0 <= cy - h / 2 and cy + h / 2 <= 1):
                raise ValueError(f"{label.name}:{number}: box leaves the image or has no size")
            boxes.append((cls, cx, cy, w, h))
        items.append((image, boxes))
    return items


def split_blocks(items):
    """The 3rd of every 5 blocks of 5 consecutive frames is held out for validation
    (so 15 frames are the least that leave any)."""
    train, val = [], []
    for k, item in enumerate(items):
        (val if (k // BLOCK) % 5 == 2 else train).append(item)
    return train, val


def counts(items, names):
    return {n: sum(1 for _, boxes in items if any(b[0] == i for b in boxes)) for i, n in enumerate(names)}


def check_counts(train, val, names):
    for label, part in (("training", train), ("held-out", val)):
        empty = [n for n, c in counts(part, names).items() if c == 0]
        if empty:
            raise ValueError(f"No {label} frames show {', '.join(empty)}. Label frames spread across the whole video, with every object visible in several.")


def stage(items, root: Path):
    for part, rows in items.items():
        (root / part / "images").mkdir(parents=True)
        (root / part / "labels").mkdir(parents=True)
        for image, boxes in rows:
            shutil.copy2(image, root / part / "images" / image.name)
            (root / part / "labels" / (image.stem + ".txt")).write_text(
                "".join(f"{c} {x} {y} {w} {h}\n" for c, x, y, w, h in boxes), encoding="utf-8")


def iou(a, b):
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def choose_threshold(weights, val, names, device):
    """Best F1 over the held-out frames (IoU >= 0.5). -> (threshold, metrics)."""
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(weights))
    cache = []
    for image, boxes in val:
        frame = cv2.imread(str(image))
        h, w = frame.shape[:2]
        r = model.predict(frame, conf=0.05, verbose=False, device=device)[0]
        dets = [(int(b.cls[0]), float(b.conf[0]), (b.xyxy[0].cpu().numpy() / [w, h, w, h]).tolist()) for b in r.boxes]
        truth = [(c, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]) for c, cx, cy, bw, bh in boxes]
        cache.append((dets, truth))
    best = None
    for conf in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        tp = fn = fp = 0
        for dets, truth in cache:
            kept = [d for d in dets if d[1] >= conf]
            for c, box in truth:
                hit = any(d[0] == c and iou(d[2], box) >= 0.5 for d in kept)
                tp += hit
                fn += not hit
            fp += sum(1 for c, _, box in kept if not any(t[0] == c and iou(box, t[1]) >= 0.5 for t in truth))
        f1 = 2 * tp / (2 * tp + fn + fp) if tp else 0.0
        if best is None or f1 > best[0]:
            best = (f1, conf, tp, fn, fp)
    f1, conf, tp, fn, fp = best
    return conf, {"f1": round(f1, 3), "recall": round(tp / max(tp + fn, 1), 3),
                  "precision": round(tp / max(tp + fp, 1), 3), "boxes": tp + fn, "false_boxes": fp}


def train(dataset: Path, names, out: Path, project: Path | None = None, epochs=60, imgsz=640,
          base: Path = BASE, device=None) -> dict:
    import os
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # offline: never fetch or install anything
    os.environ.setdefault("YOLO_OFFLINE", "True")
    if not base.is_file():
        raise FileNotFoundError(f"Base detector missing: {base}. One-time download: yolo11n.pt from the Ultralytics assets release.")
    if project is not None:
        from config.procedure import _name
        data = json.loads(project.read_text(encoding="utf-8"))
        if data.get("library") != "carry" or out.resolve() != (project.resolve().parent / str(data.get("detector"))).resolve():
            raise ValueError(f"--out must be the project's detector ({data.get('detector')!r}), so the threshold lands on these weights.")
        if {_name(n) for n in names} != {_name(o) for o in data.get("objects", [])}:
            raise ValueError(f"--names must be the project's objects: {', '.join(data.get('objects', []))}.")
    items = read_dataset(dataset, names)
    train_rows, val_rows = split_blocks(items)
    check_counts(train_rows, val_rows, names)
    per_object = counts(items, names)
    warnings = [f"{n}: {c} labelled frames; about {RECOMMENDED} measured reliable" for n, c in per_object.items() if c < RECOMMENDED]
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    from ultralytics import YOLO
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage({"train": train_rows, "val": val_rows}, root)
        (root / "data.yaml").write_text(f"path: {root}\ntrain: train/images\nval: val/images\nnames:\n"
                                        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")
        YOLO(str(base)).train(data=str(root / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=8, workers=0, device=device,
                              project=str(root / "run"), name="fit", exist_ok=True, plots=False, verbose=False,
                              close_mosaic=0, patience=epochs, seed=0)
        best = root / "run" / "fit" / "weights" / "best.pt"
        threshold, metrics = choose_threshold(best, val_rows, names, device)
        out.parent.mkdir(parents=True, exist_ok=True)
        staged = out.with_name(out.name + ".new")
        shutil.copy2(best, staged)
        staged.replace(out)          # the old detector stays whole until the new one is complete

    manifest = {"names": list(names), "threshold": threshold, "frames": {"train": len(train_rows), "held_out": len(val_rows)},
                "frames_per_object": per_object, "held_out": metrics, "warnings": warnings, "epochs": epochs, "imgsz": imgsz,
                "base_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
                "weights_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "evidence": "the same held-out frames choose the epoch, the threshold and report these scores, so they are "
                            "optimistic; same videos and camera, not a second site"}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if project is not None:
        data = json.loads(project.read_text(encoding="utf-8"))
        data["threshold"] = threshold
        tmp_path = project.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(project)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--names", nargs="+", required=True, help="Object names, in class-number order")
    ap.add_argument("--out", type=Path, required=True, help="Detector weights to write (.pt)")
    ap.add_argument("--project", type=Path, help="Project JSON to receive the chosen threshold")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base", type=Path, default=BASE)
    args = ap.parse_args()
    try:
        manifest = train(args.dataset, args.names, args.out, args.project, args.epochs, args.imgsz, args.base)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"refusing: {exc}")
    for warning in manifest["warnings"]:
        print(f"[!] {warning}")
    print(json.dumps({k: manifest[k] for k in ("threshold", "frames", "held_out")}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
