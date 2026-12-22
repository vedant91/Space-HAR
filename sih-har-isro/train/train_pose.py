"""
Train the joint network behind pipeline/crop_pose.py (models/body_pose.pt).

    python train/build_pose_dataset.py ...                  # first: images and labels
    python train/train_pose.py --data runs/pose_data        # scores the held-out clips while it trains

It goes on from the shipped weights. Those began with the trunk of Ultralytics' yoloe-26s-seg.pt (--start).

Crews float, so crops are turned up to 45 degrees (one in five by any angle),
rescaled, shifted, mirrored, recoloured and partly covered. Real footage, renders
and synthetic bodies each have a fixed share. Every tensor keeps one shape,
because Apple GPUs recompile for each new one.
"""
import argparse
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.body_view import trusted  # noqa: E402
from pipeline.crop_pose import CROP, HEAT, MARGIN, PoseNet, peaks  # noqa: E402
from pipeline.vision_pose import cut  # noqa: E402

STORE, ROOM = 240, 1.6           # stored crop in pixels, its side in units of the person box
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SIGMA = 1.8                      # heatmap blob, in cells
GREY = 114 / 255                                           # around the frame, as vision_pose.cut paints it
SHARE = {"render": .2, "synthetic": .3, "empty": .05}      # of every batch; real footage is the rest


def load(data, split):
    """Every labelled person as (crop, 17x3 joints in crop units -1..1, clip name), and for training some squares
    that show nobody. The crops stay in a file, so they cost no memory the rest of the machine might need."""
    joints, clips, crops = [], [], tempfile.TemporaryFile(dir=data)

    def add(bgr, middle, side, p, clip):
        k, corner = STORE / side, middle - side / 2
        crops.write(cut(bgr, np.array([[k, 0, -k * corner[0]], [0, k, -k * corner[1]]]), STORE).tobytes())
        p[:, :2] = (p[:, :2] * bgr.shape[1::-1] - corner) / side * 2 - 1
        joints.append(p)
        clips.append(clip)

    for f in sorted((data / "images" / split).glob("*.jpg")):
        bgr = cv2.imread(str(f))
        for row in (data / "labels" / split / f"{f.stem}.txt").read_text().split("\n"):
            v = np.array(row.split(), np.float32)
            add(bgr, v[1:3] * bgr.shape[1::-1], ROOM * (v[3:5] * bgr.shape[1::-1]).max(), v[5:].reshape(17, 3).copy(), f.stem.rsplit("_", 1)[0])
    rng = np.random.default_rng(3)
    for f in sorted((data / "empty").glob("*.jpg")) if split == "train" else ():
        bgr = cv2.imread(str(f))
        for _ in range(3):
            add(bgr, rng.random(2) * bgr.shape[1::-1], ROOM * rng.uniform(.2, 1) * bgr.shape[0], np.zeros((17, 3), np.float32), "empty")
    if not clips:
        return None
    crops.flush()
    return np.memmap(crops, np.uint8, "r", shape=(len(clips), STORE, STORE, 3)), torch.from_numpy(np.stack(joints)), np.array(clips)


def batch(crops, joints, dev, gen=None):
    """uint8 crops and joints -> network input and joints in heatmap cells; `gen` turns augmentation on."""
    n = len(crops)
    x = torch.from_numpy(np.ascontiguousarray(crops[..., ::-1])).to(dev).permute(0, 3, 1, 2).float() / 255
    p = joints.to(dev)
    zoom, turn, move = torch.full((n,), MARGIN / ROOM, device=dev), torch.zeros(n, device=dev), torch.zeros(n, 2, device=dev)
    if gen is not None:
        U = lambda *s: torch.rand(*s, generator=gen).to(dev)
        zoom = zoom * torch.exp((U(n) - .45) * .75)
        turn = torch.where(U(n) < .8, (U(n) - .5) * np.pi / 2, U(n) * 2 * np.pi)
        move = (U(n, 2) - .5) * .3
    c, s = torch.cos(turn) * zoom, torch.sin(turn) * zoom
    A = torch.stack([torch.stack([c, -s, move[:, 0]], 1), torch.stack([s, c, move[:, 1]], 1)], 1)      # output -> input
    mirror = torch.zeros(n, dtype=torch.bool, device=dev) if gen is None else torch.rand(n, generator=gen).to(dev) < .5
    A = torch.where(mirror[:, None, None], A * torch.tensor([-1., 1, 1], device=dev), A)
    x = F.grid_sample(x - GREY, F.affine_grid(A, (n, 3, CROP, CROP), align_corners=False), align_corners=False) + GREY
    L, shift = A[:, :, :2], A[:, :, 2]
    det = L[:, 0, 0] * L[:, 1, 1] - L[:, 0, 1] * L[:, 1, 0]
    inv = torch.stack([torch.stack([L[:, 1, 1], -L[:, 0, 1]], 1), torch.stack([-L[:, 1, 0], L[:, 0, 0]], 1)], 1) / det[:, None, None]
    xy = ((p[..., :2] - shift[:, None]) @ inv.transpose(1, 2) + 1) / 2 * HEAT
    p = torch.cat([xy, p[..., 2:]], -1)
    p = torch.where(mirror[:, None, None], p[:, FLIP], p)
    if gen is not None:
        gray = x.mean(1, keepdim=True)
        x = gray + (x - gray) * (U(n, 1, 1, 1) * 1.5)                                  # washed out to vivid
        x = (x - .5) * (.6 + .8 * U(n, 1, 1, 1)) + .5 + (U(n, 3, 1, 1) - .5) * .25
        x = x + torch.randn_like(x) * (.05 * U(n, 1, 1, 1))
        ax = (torch.arange(CROP, device=dev) + .5) / CROP
        for _ in range(2):                                                            # something in the way
            at, size = U(n, 2), U(n, 2) * .16 * (U(n, 1) < .5)
            box = ((ax[None] - at[:, :1]).abs() < size[:, :1])[:, None, None] & ((ax[None] - at[:, 1:]).abs() < size[:, 1:])[:, None, :, None]
            x = torch.where(box, U(n, 3, 1, 1), x)
            under = ((p[..., :2] / HEAT - at[:, None]).abs() < size[:, None] - .03).all(-1) & (p[..., 2] > 0)
            p[..., 2] = torch.where(under, 1., p[..., 2])
        x = x.clamp(0, 1)
    return x, p


def target(p):
    ax = torch.arange(HEAT, device=p.device) + .5
    g = torch.exp(-((ax[None, None, None] - p[..., 0, None, None]) ** 2 + (ax[None, None, :, None] - p[..., 1, None, None]) ** 2) / (2 * SIGMA ** 2))
    return g * (p[..., 2, None, None] == 2)                                            # nothing to see, nothing to report


def score(net, crops, joints, clips, dev):
    """Per clip: how many labelled body joints are reported within 10% of the person's size, and how many of the
    reported ones nobody can see. Crops come from the labels here; tools/score_body.py --network runs the real path."""
    net.eval()
    out = {}
    with torch.no_grad():
        for i in range(0, len(crops), 32):
            x, p = batch(crops[i:i + 32], joints[i:i + 32], dev)
            q, p = peaks(net(x).float().cpu().numpy()), p.cpu().numpy()
            near = np.linalg.norm(q[..., :2] / (CROP / HEAT) - p[..., :2], axis=-1) < .1 * HEAT / MARGIN
            for c, found, ok, flag in zip(clips[i:i + 32], q, near[:, 5:], p[:, 5:, 2]):
                said, label = trusted(found)[5:], flag == 2
                out[c] = out.get(c, 0) + np.array([(said & ok & label).sum(), label.sum(), (said & (flag < 2)).sum(), said.sum()])
    net.train()
    return ", ".join(f"{c} {100 * a / max(b, 1):.0f}% right, {100 * d / max(e, 1):.0f}% made up" for c, (a, b, d, e) in out.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "body_pose.pt")
    ap.add_argument("--start", type=Path, default=ROOT / "models" / "body_pose.pt",
                    help="an earlier body_pose.pt (hold out the same clips again, or their score means nothing), or YOLO26-small weights for the trunk")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(7)
    gen, rng = torch.Generator().manual_seed(7), np.random.default_rng(7)
    net, old = PoseNet(), torch.load(a.start, map_location="cpu", weights_only=False)
    if "model" in old:
        net.trunk.load_state_dict({k[6:]: v for k, v in old["model"].float().state_dict().items() if int(k.split(".")[1]) < 17})
    else:
        net.load_state_dict(old)
    net.to(a.device).train()
    held = load(a.data, "val")
    crops, joints, clips = load(a.data, "train") or ap.error(f"{a.data} holds no training pictures")
    weight, real = np.zeros(len(clips)), np.ones(len(clips), bool)
    for kind, share in SHARE.items():
        made = np.char.startswith(clips, kind)
        weight[made], real[made] = share / max(made.sum(), 1), False
    for c in np.unique(clips[real]):                       # long clips count more than short ones, but not in proportion
        weight[clips == c] = np.sqrt((clips == c).sum()) / (clips == c).sum()
    weight[real] *= (1 - sum(SHARE.values())) / weight[real].sum()
    print(f"{real.sum()} people from {len(np.unique(clips[real]))} clips, {(~real).sum()} rendered, synthetic or empty; "
          f"{len(held[0]) if held else 'nobody'} held out", flush=True)
    trunk = list(net.trunk.parameters())
    rest = [p for n, p in net.named_parameters() if not n.startswith("trunk.")]
    opt = torch.optim.AdamW([{"params": trunk, "lr": a.lr * .4}, {"params": rest, "lr": a.lr}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr * .4, a.lr], total_steps=a.steps, pct_start=.08)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    start = time.time()
    for step in range(1, a.steps + 1):
        pick = np.sort(rng.choice(len(clips), a.batch, p=weight / weight.sum()))
        x, p = batch(crops[pick], joints[pick], a.device, gen)
        goal = target(p)
        loss = ((net(x) - goal) ** 2 * (1 + 20 * goal) * (p[..., 2, None, None] != 3)).mean() * 100
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, .003 if step > 300 else 1.0) if v.is_floating_point() else ema[k].copy_(v)
        if step % 50 == 0:
            print(f"step {step}/{a.steps} loss {loss.item():.3f} {time.time() - start:.0f}s", flush=True)
        if step % 1000 == 0 or step == a.steps:
            torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.items()}, a.out)
            if held:
                test = PoseNet().to(a.device)
                test.load_state_dict(ema)
                print("  held out:", score(test, *held, a.device), flush=True)
