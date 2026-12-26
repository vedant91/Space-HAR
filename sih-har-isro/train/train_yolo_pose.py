"""
Fine-tune YOLO26 pose (people and joints in one pass) for floating and spacesuited crews.

    python train/build_pose_dataset.py ...                  # first: images and labels
    python train/train_yolo_pose.py --data runs/pose_data --start yolo26s-pose.pt --out runs/yolo_pose

What differs from Ultralytics' own pose training:

  - a joint marked unsure (3) teaches nothing, and one the camera cannot see (1) teaches its place but is
    reported as not seen. Ultralytics would count both as plainly visible.
  - four pictures in ten are turned by any angle, the others by up to 20 degrees, and the box is drawn anew
    around the turned person instead of around the corners of the old box.
  - real footage, renders and synthetic bodies each have a fixed share of an epoch.

blend() then mixes the result with the weights it started from. Training teaches bodies at any angle, but loses some of
the precision the start had on people who are upright; a mixture keeps most of both.

    python train/train_yolo_pose.py --blend yolo26s-pose.pt runs/yolo_pose/run/weights/last.pt .5 runs/half.pt
"""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# `pipeline` comes before Ultralytics, for its restricted model loading.
from pipeline.checkpoint import load_yolo_checkpoint  # noqa: E402
from ultralytics.data import augment  # noqa: E402
from ultralytics.models.yolo.pose import PoseTrainer  # noqa: E402
from ultralytics.nn import tasks  # noqa: E402
from ultralytics.utils.loss import PoseLoss26  # noqa: E402
from ultralytics.utils.ops import xyxy2xywh  # noqa: E402

FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SHARE = {"render": .27, "synthetic": .25, "empty": .08}     # of an epoch; real footage is the rest


class JointLoss(PoseLoss26):
    def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, stride_tensor, target_bboxes, pred_kpts):
        target_bboxes /= stride_tensor
        truth = keypoints[masks.nonzero(as_tuple=True)[0], target_gt_idx[masks]]
        truth[..., :2].div_(stride_tensor.view(1, -1).expand(masks.shape[0], -1)[masks][:, None, None])
        area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
        found, flag = pred_kpts[masks], truth[..., 2].round()
        placed = (flag == 1) | (flag == 2)
        place = self.keypoint_loss(found, truth, placed, area)
        spread = self.calculate_rle_loss(found, truth, placed).clamp(min=0) if self.rle_loss is not None else 0
        known = (flag != 3).float()
        seen = F.binary_cross_entropy_with_logits(found[..., 2], (flag == 2).float(), weight=known, reduction="sum") / known.sum().clamp(1)
        return place, seen, spread


class Roll(augment.RandomPerspective):
    def _compute_affine_matrix(self, img, size):
        self.degrees = 180 if random.random() < .4 else 20
        return super()._compute_affine_matrix(img, size)

    def apply_instances(self, labels, params=None):
        labels = super().apply_instances(labels, params)
        people, (w, h) = labels["instances"], params["size"]
        for i, joints in enumerate(people.keypoints if people.keypoints is not None else ()):
            on = joints[(joints[:, 2] == 1) | (joints[:, 2] == 2), :2]
            if len(on) >= 3:                               # the box build_pose_dataset.write() would give them
                pad = .12 * max(*np.ptp(on, axis=0), 1)
                people.bboxes[i] = *np.maximum(on.min(0) - pad, 0), *np.minimum(on.max(0) + pad, (w, h))
        return labels


def epoch_list(data, size, seed=0):
    """`size` training pictures with each source at its share; long clips count more than short ones, not in proportion."""
    rng, groups = np.random.default_rng(seed), {}
    for f in sorted((data / "images" / "train").glob("*.jpg")):
        kind = next((k for k in SHARE if f.name.startswith(k)), "real")
        groups.setdefault(kind, {}).setdefault("all" if kind != "real" else f.stem.rsplit("_", 1)[0], []).append(f)
    groups["empty"] = {"all": sorted((data / "empty").glob("*.jpg"))}
    share, out = {**SHARE, "real": 1 - sum(SHARE.values())}, []
    for kind, clips in groups.items():
        weight = {c: len(f) ** .5 for c, f in clips.items()}
        for c, files in clips.items():
            n = round(size * share[kind] * weight[c] / sum(weight.values()))
            out += [files[i] for k in range(-(-n // len(files))) for i in rng.permutation(len(files))][:n]
        print(f"{kind}: {sum(map(len, clips.values()))} pictures of {len(clips)} sources", flush=True)
    return out


def blend(start, trained, share, out):
    """Every weight `share` of the way from `start` to `trained`, saved at half precision."""
    a, b = (load_yolo_checkpoint(f) for f in (start, trained))
    model, goal = ((c.get("ema") or c["model"]).float() for c in (a, b))
    goal = goal.state_dict()
    model.load_state_dict({k: torch.lerp(v, goal[k], share) if v.is_floating_point() else v for k, v in model.state_dict().items()})
    torch.save({"model": model.half(), "train_args": {"task": "pose", "imgsz": 640}, "epoch": -1}, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--start", type=Path, help="yolo26s-pose.pt or an earlier result")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--blend", nargs=4, metavar=("START", "TRAINED", "SHARE", "OUT"), help="only mix two sets of weights")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--pictures", type=int, default=5000, help="per epoch")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--freeze", type=int, default=5, help="first layers that keep their weights")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    if a.blend:
        blend(*a.blend[:2], float(a.blend[2]), a.blend[3])
        raise SystemExit
    if not (a.data and a.start and a.out):
        ap.error("training needs --data, --start and --out")
    a.out, a.data = a.out.resolve(), a.data.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train.txt").write_text("\n".join(map(str, epoch_list(a.data, a.pictures))))
    (a.out / "data.yaml").write_text(json.dumps({"path": str(a.data), "train": str(a.out / "train.txt"), "val": "images/val",
                                                     "kpt_shape": [17, 3], "flip_idx": FLIP, "names": {0: "person"}}))
    tasks.PoseLoss26, augment.RandomPerspective = JointLoss, Roll
    PoseTrainer(overrides=dict(
        model=str(a.start.resolve()), data=str(a.out / "data.yaml"), project=str(a.out), name="run", exist_ok=True, epochs=a.epochs,
        batch=a.batch, imgsz=640, device=a.device, freeze=a.freeze, optimizer="AdamW", lr0=a.lr, lrf=.05, warmup_epochs=.5, warmup_bias_lr=a.lr,
        mosaic=.4, close_mosaic=2, scale=.5, translate=.15, hsv_h=.02, hsv_s=.7, hsv_v=.45, fliplr=.5, workers=3, save_period=1, plots=False,
        amp=a.device == "cuda")).train()
