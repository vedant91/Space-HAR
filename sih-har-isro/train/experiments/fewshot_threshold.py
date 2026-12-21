# Pick each YOLO11n few-shot model's threshold on validation frames, then score the audit takes once.
# Run after fewshot_objects.py --modes yolo. Usage: python train/experiments/fewshot_threshold.py 5 10 20 50
"""Pick each YOLO11n model's threshold on the core-take validation frames, then score the audit once."""
import json, random, sys
from pathlib import Path
APP = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(APP), str(APP / "train/experiments")]
import fewshot_objects as fs
dev = sorted(t for t in (APP / "runs/blender_core_r2").glob("take_*") if (t / "meta.json").exists())
audit = sorted(t for t in (APP / "runs/blender_audit_r1").glob("take_*") if (t / "meta.json").exists())
pool = [f for f in fs.frames(dev, step=5) if f[1]]
val = random.Random(0).sample(pool, 40)          # the same 40 frames the training run validated on
test = list(fs.frames(audit, step=15))
ids = dict(enumerate(fs.CLASSES)); out = {}
for shots in map(int, sys.argv[1:]):
    w = APP / f"runs/fewshot/seed0/shots{shots}/yolo/weights/best.pt"
    best = None
    for conf in (0.25, 0.4, 0.5, 0.6, 0.7, 0.8):
        r = fs.score(w, ids, val, conf)
        found = sum(r[c]["found"] for c in fs.CLASSES); vis = sum(r[c]["visible"] for c in fs.CLASSES)
        false = sum(r[c]["false_boxes"] for c in fs.CLASSES)
        f1 = 2 * found / (2 * found + (vis - found) + false)
        if best is None or f1 > best[0]: best = (f1, conf)
    res = fs.score(w, ids, test, best[1])
    out[f"yolo_{shots}"] = {"conf_from_val": best[1], **res}
    print(f"yolo_{shots} conf {best[1]} (val F1 {best[0]:.2f}) | audit red {res['red_box']['recall']:.3f} ({res['red_box']['false_boxes']} false)  yellow {res['yellow_box']['recall']:.3f} ({res['yellow_box']['false_boxes']} false)", flush=True)
(APP / "runs/fewshot/yolo_val_threshold.json").write_text(json.dumps(out, indent=2))
