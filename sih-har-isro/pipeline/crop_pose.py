"""
Joints from our own network: a helper for Apple Vision in hard frames, and its
replacement on machines that do not have it.

The stock COCO detector (models/yolo11n.pt) finds people in spacesuits well
enough; what no off-the-shelf model did was place their joints. PoseNet
(models/body_pose.pt, trained by train/train_pose.py) does that on a square
crop around each person.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.vision_pose import Eyes, cut, same_person

MODELS = Path(__file__).resolve().parents[1] / "models"
WEIGHTS = MODELS / "body_pose.pt"

CROP, HEAT = 256, 64             # input pixels, heatmap cells
MARGIN = 1.25                    # crop side in units of the person box's longer side
PERSON_CONF = 0.2


class PoseNet(nn.Module):
    """RGB crop 0..1 -> 17 heatmaps. The trunk is YOLO26-small up to its stride-8 output."""

    def __init__(self):
        super().__init__()
        from ultralytics.nn.tasks import DetectionModel
        self.trunk = DetectionModel("yolo26s.yaml", verbose=False).model[:17]
        fine, deep = 128, 128                              # channels of layer 2 (stride 4) and layer 16 (stride 8)
        self.up = nn.Sequential(nn.ConvTranspose2d(deep, 96, 4, 2, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(True))
        self.skip = nn.Sequential(nn.Conv2d(fine, 96, 1, bias=False), nn.BatchNorm2d(96))
        self.head = nn.Sequential(nn.Conv2d(96, 96, 3, 1, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(True), nn.Conv2d(96, 17, 1))

    def forward(self, x):
        kept = []
        for layer in self.trunk:
            if layer.f != -1:
                x = kept[layer.f] if isinstance(layer.f, int) else [x if j == -1 else kept[j] for j in layer.f]
            x = layer(x)
            kept.append(x)
        return self.head(torch.relu(self.up(x) + self.skip(kept[2])))


def peaks(heat):
    """n x 17 x HEAT x HEAT array -> n x 17 x (x, y, confidence), x and y in crop pixels."""
    n = len(heat)
    best = heat.reshape(n, 17, -1).argmax(-1)
    row, col = np.divmod(best, HEAT)
    pad = np.pad(np.maximum(heat, 0), ((0, 0), (0, 0), (2, 2), (2, 2)))
    a, b = np.ogrid[:n, :17]
    out = np.zeros((n, 17, 3), np.float32)
    total = 1e-9
    for dy in range(-2, 3):                                # centre of mass of the 5x5 cells around the peak
        for dx in range(-2, 3):
            w = pad[a, b, row + 2 + dy, col + 2 + dx]
            total = total + w
            out[..., 0] += w * dx
            out[..., 1] += w * dy
    out[..., 0] = (out[..., 0] / total + col + .5) * CROP / HEAT
    out[..., 1] = (out[..., 1] / total + row + .5) * CROP / HEAT
    out[..., 2] = np.clip(heat[a, b, row, col], 0, 1)
    return out


class PersonFinder:
    """The stock COCO detector, asked for people only."""

    def __init__(self, device):
        from ultralytics import YOLO
        weights = MODELS / "yolo11n.pt"
        if not weights.is_file():                          # Ultralytics would try to download it
            raise FileNotFoundError(weights)
        self.model, self.device = YOLO(str(weights)), device

    def __call__(self, bgr, conf):
        """n x 4 boxes (x0, y0, x1, y1)."""
        return self.model.predict(bgr, classes=[0], conf=conf, verbose=False, device=self.device)[0].boxes.xyxy.cpu().numpy()


class CropPose(Eyes):
    def __init__(self, weights=WEIGHTS):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.finder, self.net = PersonFinder(self.device), PoseNet()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval().to(self.device)
        blank = np.zeros((720, 1280, 3), np.uint8)
        self.finder(blank, .5), self.joints(blank, [(0, 0, 720, 720)])       # the first call takes far longer than the rest

    def joints(self, bgr, boxes):
        """n person boxes (x0, y0, x1, y1) -> n x 17 x 3 joints in image pixels."""
        crops, back = [], []
        for x0, y0, x1, y1 in boxes:
            k = CROP / (MARGIN * max(x1 - x0, y1 - y0, 8))
            move = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - CROP / 2 / k
            crops.append(cut(bgr, np.array([[k, 0, -k * move[0]], [0, k, -k * move[1]]]), CROP))
            back.append((k, move))
        x = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode():
            found = peaks(self.net(x).float().cpu().numpy())
        for p, (k, move) in zip(found, back):
            p[:, :2] = p[:, :2] / k + move
        return found

    def _detect(self, bgr, known=()):
        """The finder often loses people who fill the frame, so the boxes in `known` count as found."""
        boxes, people = [], []
        for b in sorted([*self.finder(bgr, PERSON_CONF), *known], key=lambda b: -(b[2:] - b[:2]).prod()):
            shared = [np.clip(np.minimum(b[2:], k[2:]) - np.maximum(b[:2], k[:2]), 0, None).prod() for k in boxes]
            # A box inside a larger one is mostly a piece of the same person. Someone wholly in front of or behind
            # another is lost that way, but keeping such boxes drew 5 people too many on the benchmark instead of 1.
            if max(shared, default=0) < .7 * (b[2:] - b[:2]).prod():
                boxes.append(b)
        for p in self.joints(bgr, boxes) if boxes else ():
            if not any(same_person(p, q, reach=.1) for q in people):       # else two boxes led to the same person
                people.append(p.astype(float))
        return people
