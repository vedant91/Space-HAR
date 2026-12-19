"""Run from the project root with python -m train.train_transfer."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.transfer import Tags, Transfer, LABELS, features
from train.transfer_twin import Twin, NEGATIVES


def clips(twin, seed, repeats):
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        for color in ("red","white"):
            for kind in LABELS[1:]*3 + NEGATIVES:
                pose = twin.trajectory(kind,rng)
                roll = rng.uniform(-np.pi,np.pi)
                scale = rng.uniform(32,38)
                plate = rng.integers(4)
                yield color, kind, [twin.frame(color,p,roll,scale,plate,rng) for p in pose]


def train(twin, out, repeats):
    tags = Tags()
    X, Y = [], []
    for color, kind, frames in clips(twin, 4201, repeats):
        rows = []
        for i, frame in enumerate(frames):
            tags.detect(frame)
            tr = tags.tracks
            if color not in tr or "glove" not in tr:
                break
            rows.append((i/10,*tr[color],*tr["glove"][:2]))
        if len(rows)==11:
            X.append(features(rows))
            Y.append(LABELS.index(kind) if kind in LABELS else 0)
    print("Usable windows",Counter(Y),flush=True)
    if len(set(Y)) != 4:
        raise RuntimeError("Missing training classes")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    net = torch.nn.Sequential(torch.nn.Linear(len(X[0]),48),torch.nn.ReLU(),torch.nn.Linear(48,4))
    opt = torch.optim.Adam(net.parameters(),lr=.008)
    x, y = torch.tensor(np.stack(X)),torch.tensor(Y)
    for _ in range(400):
        loss = torch.nn.functional.cross_entropy(net(x),y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(dict(schema="tags-v1",labels=LABELS,weights=[p.detach() for p in net.parameters()]),out)


def evaluate(twin, path, repeats):
    model = Transfer(path)
    counts = Counter()
    for color, kind, frames in clips(twin, 9313, repeats):
        model.reset()
        events = []
        for i, frame in enumerate(frames):
            model.tags.detect(frame)
            event = model.observe(i/10)
            if event:
                events.append(event[0])
        counts[color,kind,",".join(events) or "none"] += 1
    for key,n in sorted(counts.items()):
        print(*key,n)


def demo(twin, path):
    rng = np.random.default_rng(150)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280,720))
    if not video.isOpened():
        raise RuntimeError(path)
    for color in ("red","white"):
        offset = 0
        for kind in LABELS[1:]:
            rows = twin.trajectory(kind,rng,True)
            rows[:,0] += offset
            offset = rows[-1,0]
            for i in np.clip(np.arange(-6,27)/2,0,10):
                pose = [np.interp(i,np.arange(11),col) for col in rows.T]
                pose[0] -= 1.1
                img = twin.frame(color,pose,0,39,0,rng,False)
                img = cv2.copyMakeBorder(img,0,0,44,44,cv2.BORDER_CONSTANT)
                video.write(cv2.resize(img,(1280,720)))
    video.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--take",type=Path,default=Path("runs/calibrated-take"))
    ap.add_argument("--glb",type=Path,default=Path("runs/sculta/boxes.glb"))
    ap.add_argument("--out",type=Path,default=Path("models/transfer.pt"))
    ap.add_argument("--train",type=int,default=40)
    ap.add_argument("--test",type=int,default=10)
    ap.add_argument("--demo",type=Path,default=Path("runs/transfer.mp4"))
    args = ap.parse_args()
    cv2.setNumThreads(1)
    twin = Twin(args.take,args.glb)
    demo(twin,args.demo)
    if args.train:
        train(twin,args.out,args.train)
    evaluate(twin,args.out,args.test)
