"""
People and their joints in one pass of our YOLO26. On a Mac, Apple Vision adds
fingers and the outline of people.

models/yolo26s_crew_pose.pt is Ultralytics' yolo26s-pose.pt, trained further for
spacesuits and for bodies at any angle (train/train_yolo_pose.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline import vision_pose

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "yolo26s_crew_pose.pt"
PERSON_CONF = 0.2


class YoloPose(vision_pose.Eyes):
    def __init__(self, weights=WEIGHTS):
        from ultralytics import YOLO
        if not Path(weights).is_file():                    # Ultralytics would try to download it
            raise FileNotFoundError(weights)
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = YOLO(str(weights))
        if vision_pose.AVAILABLE:
            apple = vision_pose.VisionPose()
            self.hand, self.mask = apple.hand, apple.mask
        self._detect(np.zeros((720, 1280, 3), np.uint8))   # the first call takes far longer than the rest

    def _detect(self, bgr):
        found = self.model.predict(bgr, conf=PERSON_CONF, imgsz=640, verbose=False, device=self.device)[0]
        return [p.astype(float) for p in found.keypoints.data.cpu().numpy() if len(p) == 17]      # an empty picture gives one without joints
