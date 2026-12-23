"""
Train the 2D -> 3D joint lifter behind pipeline/body3d.py.

    python train/train_body_lifter.py --steps 24000
    python train/train_body_lifter.py --score-only

There is no motion-capture data in this project, so poses are sampled from an
anatomical model: a torso that bends and twists, arms that either reach for a
target in front of the chest or move freely inside joint limits, and legs that
stand, sit, crouch, step or float. Every pose is seen by a random camera (any
yaw, any roll, close or far) and then degraded the way a real 2D detector is:
noise, joints missing, and legs or a side cut off by the frame edge.

Scoring uses dataset/bas_depth_samples.zip: Blender ground truth from another
animation system, never used for training here. Only its trunk and arms count:
that rig was exported with the face on the back of the head and with knees that
fold backwards, so those joints are hidden from the network and not scored.
"""
import argparse
import io
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.body3d import (L_AN, L_EAR, L_EL, L_HIP, L_KN, L_SH, L_TOE, L_WR, NJ, NOSE, REST, WEIGHTS,  # noqa: E402
                             Lifter, encode)

NECK = torch.tensor([0, -.53, .01])
MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def rot(axis, deg):
    a = torch.deg2rad(deg)
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    m = {"x": (o, z, z, z, c, -s, z, s, c), "y": (c, z, s, z, o, z, -s, z, c), "z": (c, -s, z, s, c, z, z, z, o)}[axis]
    return torch.stack(m, -1).reshape(a.shape + (3, 3))


def apply(R, v):
    return (R @ v[..., None])[..., 0]


def sample_poses(n, gen, dev):
    """n random poses in metres, body frame: x to the person's left, y down, facing -z."""
    N = lambda m, s: m + s * torch.randn(n, generator=gen, device=dev)
    U = lambda a, b: a + (b - a) * torch.rand(n, generator=gen, device=dev)
    pick = lambda p: torch.rand(n, generator=gen, device=dev) < p
    vec = lambda x, y, z: torch.stack([v if torch.is_tensor(v) else torch.full((n,), float(v), device=dev) for v in (x, y, z)], -1)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rest, neck = torch.tensor(REST, dtype=torch.float32, device=dev), NECK.to(dev)
    out = torch.zeros(n, NJ, 3, device=dev)
    size = N(1, .06)                                       # body proportions vary, suits more than people
    wide, arm, leg, headsize = N(1, .10) * size, N(1, .07) * size, N(1, .07) * size, N(1.05, .14) * size
    # trunk
    flex, side, twist = N(14, 20).clamp(-20, 80), N(0, 9), N(0, 14)
    half, chest = (rot("y", twist * k) @ rot("z", side * k) @ rot("x", flex * k) for k in (.45, 1))
    mid = apply(half, vec(0, -.20 * size, 0)) + apply(chest, vec(0, -.27 * size, .01))
    for s, sx in ((0, 1.), (1, -1.)):
        out[:, L_SH + s] = mid + apply(chest, vec(sx * rest[L_SH, 0] * wide, N(-.0, .02), N(0, .025)))
        out[:, L_HIP + s] = vec(sx * rest[L_HIP, 0] * wide, .02, 0)
    head = chest @ rot("y", N(0, 28).clamp(-80, 80)) @ rot("z", N(0, 9)) @ rot("x", N(10, 18).clamp(-45, 60))
    pivot = mid + apply(chest, vec(0, -.06 * size, 0))
    for j in range(NOSE, L_EAR + 2):
        out[:, j] = pivot + apply(head, (rest[j] - neck) * headsize[:, None])
    # arms
    upper, fore = arm * (REST_LEN[(L_SH, L_EL)]), arm * REST_LEN[(L_EL, L_WR)]
    together, centre = pick(.5), vec(N(0, .16), N(.22, .20), -U(.12, .55))   # both hands near one object
    apart = U(.06, .28)
    for s, sx in ((0, 1.), (1, -1.)):
        shoulder = out[:, L_SH + s]
        alone = vec(sx * N(.16, .20), N(.20, .26), -U(-.05, .62))
        held = centre + vec(sx * apart, N(0, .05), N(0, .05))
        want = mid + apply(chest, torch.where(together[:, None], held, alone)) - shoulder
        dist = want.norm(dim=-1).clamp_min(1e-3)
        reach = torch.minimum(torch.maximum(dist, (upper - fore).abs() + .06), .995 * (upper + fore))
        axis = want / dist[:, None]
        pole = apply(chest, vec(sx * N(.7, .5), N(1, .5), N(.25, .5)))       # elbows hang down and out
        pole = unit(pole - (pole * axis).sum(-1, keepdim=True) * axis)
        along = (upper ** 2 - fore ** 2 + reach ** 2) / (2 * reach)
        off = (upper ** 2 - along ** 2).clamp_min(0).sqrt()
        elbow = shoulder + along[:, None] * axis + off[:, None] * pole
        wrist = shoulder + reach[:, None] * axis
        # free arm: raise, spread, then bend the elbow about a turned upper arm
        R = chest @ rot("z", -sx * U(-8, 110)) @ rot("x", -U(-45, 165)) @ rot("y", sx * N(-10, 45))
        e2 = shoulder + apply(R, vec(0, 1, 0)) * upper[:, None]
        w2 = e2 + apply(R @ rot("x", -U(0, 145)), vec(0, 1, 0)) * fore[:, None]
        free = pick(.35)[:, None]
        out[:, L_EL + s], out[:, L_WR + s] = torch.where(free, e2, elbow), torch.where(free, w2, wrist)
    # legs: stand, sit, float (neutral body posture), step, crouch
    kind = torch.multinomial(torch.tensor([.30, .15, .28, .17, .10], device=dev), n, replacement=True, generator=gen)
    hip_m, hip_s = torch.tensor([5., 85, 38, 12, 105], device=dev)[kind], torch.tensor([9., 14, 16, 26, 15], device=dev)[kind]
    kn_m, kn_s = torch.tensor([7., 80, 50, 40, 115], device=dev)[kind], torch.tensor([9., 20, 20, 32, 20], device=dev)[kind]
    hf, kf, step = N(0, 1), N(0, 1), kind == 3
    for s, sx in ((0, 1.), (1, -1.)):
        own_h, own_k = N(0, 1), N(0, 1)
        h = hip_m + hip_s * torch.where(step, (1 if s else -1) * hf + .3 * own_h, .8 * hf + .6 * own_h)
        k = (kn_m + kn_s * torch.where(step, own_k, .8 * kf + .6 * own_k)).clamp(0, 150)
        R = rot("z", -sx * N(7, 8)) @ rot("x", -h.clamp(-35, 130)) @ rot("y", N(0, 14))
        knee = out[:, L_HIP + s] + apply(R, vec(0, 1, 0)) * (leg * REST_LEN[(L_HIP, L_KN)])[:, None]
        R = R @ rot("x", k)
        ankle = knee + apply(R, vec(0, 1, 0)) * (leg * REST_LEN[(L_KN, L_AN)])[:, None]
        toe = ankle + apply(R @ rot("x", N(12, 14)), vec(sx * .015, .06, -.175)) * leg[:, None]
        out[:, L_KN + s], out[:, L_AN + s], out[:, L_TOE + s] = knee, ankle, toe
    return out


REST_LEN = {b: float(np.linalg.norm(REST[b[0]] - REST[b[1]])) for b in ((L_SH, L_EL), (L_EL, L_WR), (L_HIP, L_KN), (L_KN, L_AN))}


def sample_batch(n, gen, dev):
    """(noisy 2D, visible) in, (image-plane x, y and depth) out; metres at the body's distance."""
    N = lambda s, *shape: s * torch.randn(n, *shape, generator=gen, device=dev)
    rand = lambda *shape: torch.rand(n, *shape, generator=gen, device=dev)
    pose = sample_poses(n, gen, dev)
    pitch = torch.where(rand() < .85, N(22).clamp(-75, 75), 180 * rand() - 90)
    roll = torch.where(rand() < .7, N(22), 360 * rand())
    cam = rot("z", roll) @ rot("x", pitch) @ rot("y", 360 * rand())
    p = (cam[:, None] @ (pose - pose[:, [L_SH, L_SH + 1]].mean(1, keepdim=True))[..., None])[..., 0]
    dist = 1.1 * torch.exp(rand() * math.log(6))
    depth = p[..., 2]
    xy = p[..., :2] * (dist[:, None] / (dist[:, None] + depth).clamp_min(.35))[..., None]
    target = torch.cat([xy, depth[..., None]], -1)
    obs = xy[:, :17] + N(1, 17, 2) * (.006 + .022 * rand(1, 1)) + (rand(17, 1) < .02) * N(.15, 17, 2)
    seen = rand(17) > .04
    gone = lambda p_, joints: seen.__setitem__((slice(None), joints), seen[:, joints] & (rand(1) > p_))
    gone(.18, [0, 1, 2, 3, 4]); gone(.10, [1, 3]); gone(.10, [2, 4])                     # helmet; face in profile
    gone(.35, [15, 16]); gone(.25, [13, 14, 15, 16]); gone(.15, [11, 12, 13, 14, 15, 16])
    gone(.06, [7, 9]); gone(.06, [8, 10]); gone(.05, [9]); gone(.05, [10]); gone(.04, [5]); gone(.04, [6])
    # the frame edge: everything beyond a random line is out of view
    a = 2 * math.pi * rand()
    line = obs[..., 0] * torch.cos(a)[:, None] + obs[..., 1] * torch.sin(a)[:, None]
    seen &= (line < (.12 + .5 * rand())[:, None]) | (rand(1) > .35)
    few = ~seen[:, 5:7].any(1) | (seen[:, 5:].sum(1) < 4)                                 # too little to learn from
    seen[few, 5:11] = True
    return obs, seen, target


class Net(nn.Module):
    def __init__(self, width=640, blocks=3):
        super().__init__()
        self.first, self.last = nn.Linear(51, width), nn.Linear(width, NJ * 3)
        self.blocks = nn.ModuleList(nn.ModuleList([nn.Linear(width, width), nn.Linear(width, width)]) for _ in range(blocks))

    def forward(self, x):
        h = torch.relu(self.first(x))
        for a, b in self.blocks:
            h = h + torch.relu(b(torch.relu(a(h))))
        return self.last(h).reshape(-1, NJ, 3)


def train(steps, batch, dev, out):
    gen = torch.Generator(device=dev).manual_seed(7)
    torch.manual_seed(7)
    net = Net().to(dev)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps, pct_start=.05)
    weight = torch.ones(NJ, 1, device=dev)
    weight[[L_EL, L_EL + 1, L_WR, L_WR + 1]] = 1.5
    start = time.time()
    for i in range(1, steps + 1):
        part = (i - 1) % 4
        if part == 0:                                  # draw four batches at once: sampling is many tiny GPU calls
            with torch.no_grad():
                obs, seen, target = sample_batch(4 * batch, gen, dev)
                x, root, scale = encode(obs, seen, torch)
                scale = scale.clip(.08)
                goal = torch.cat([target[..., :2] - root[:, None], target[..., 2:]], -1) / scale[:, None, None]
        cut = slice(part * batch, (part + 1) * batch)
        loss = ((net(x[cut]) - goal[cut]).abs() * weight).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, .002 if i > 500 else 1.0)
        if i % 500 == 0 or i == steps:
            print(f"step {i}/{steps} loss {loss.item():.4f} {time.time() - start:.0f}s", flush=True)
            np.savez_compressed(out, **{k: v.cpu().numpy().astype(np.float16) for k, v in ema.items()})


def score(lifter, split):
    """Mean error in mm of shoulders, elbows, wrists and hips against Blender ground truth, hips centred."""
    err = {"lift": [], "flat (no depth)": []}
    trusted = np.isin(np.arange(17), (3, 4, *range(5, 13)))               # ears, arms, hips
    with zipfile.ZipFile(ROOT / "dataset" / "bas_depth_samples.zip") as z:
        names = [n for n in z.namelist() if n.startswith(split + "/") and n.endswith("pose.npz")]
        for name in names:
            d = np.load(io.BytesIO(z.read(name)))
            p, (w, h) = d["pose"].reshape(-1, 33, 4)[:, MP_TO_COCO], d["size"]
            mm = np.broadcast_to(d["metres_per_width"], len(p)) * 1000
            for f in range(0, len(p), 5):
                xy = p[f, :, :2] * (1, h / w)
                gt = np.c_[xy, p[f, :, 2]]
                est = lifter(xy, trusted & (p[f, :, 3] >= .15))
                if est is None:
                    continue
                for k, e in (("lift", est[:17]), ("flat (no depth)", np.c_[xy, 0 * xy[:, 0]])):
                    a, b = (q[5:13] - q[[11, 12]].mean(0) for q in (e, gt))
                    err[k].append(np.linalg.norm(a - b, axis=1).mean() * mm[f])
    return {k: round(float(np.mean(v)), 1) for k, v in err.items()}, len(err["lift"]), len(names)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=WEIGHTS)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    if not a.score_only:
        train(a.steps, a.batch, a.device, a.out)
    for split in ("audit", "motion"):
        print(split, *score(Lifter(a.out), split))
