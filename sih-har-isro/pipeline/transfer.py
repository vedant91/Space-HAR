"""Offline tagged payload verification. Distances are in 80 mm tag widths."""
from collections import deque

import cv2
import numpy as np

from pipeline.hsv_detector import Detection

CODES = {11: "red", 12: "white", 13: "glove"}
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
LABELS = ("other", "pick", "check", "throw")
GRID = np.linspace(-1, 0, 11)


class Tags:
    def __init__(self):
        self.reader = cv2.aruco.ArucoDetector(DICT)
        self.tracks = {}

    def detect(self, frame):
        corners, ids, _ = self.reader.detectMarkers(frame)
        self.tracks = {}
        detections = []
        if ids is None:
            return detections
        for marker, pts in zip(ids.flat, corners):
            if marker not in CODES or np.count_nonzero(ids == marker) != 1:
                continue
            p = pts[0]
            center = p.mean(0)
            edges = np.roll(p, -1, axis=0) - p
            widths = np.linalg.norm(edges, axis=1)
            if widths.min() < 20 or widths.min() < .72 * widths.max():
                continue
            size = widths.mean()
            label = CODES[marker]
            if label != "glove":
                # Check paint on both sides, outside the printed white border.
                u, v = (edges[:2] - edges[2:]) / 2
                samples = np.array([center + x*u + y*v for x in (-.86, .86)
                                    for y in (-.32, 0, .32)]).round().astype(int)
                if (samples < 0).any() or (samples >= frame.shape[1::-1]).any():
                    continue
                b, g, r = frame[samples[:, 1], samples[:, 0]].astype(float).T
                valid = ((r > 85) & (r > 1.6*g) & (r > 1.6*b) if label == "red"
                         else (np.minimum(np.minimum(b, g), r) > 135) &
                         (np.ptp([b,g,r], axis=0) < 38))
                if valid.sum() < 5:
                    continue
                x, y = center
                d = int(size)
                detections.append(Detection(label+"_box", (int(x-d), int(y-d), int(x+d), int(y+d)),
                                            1., tuple(center.astype(int)), int(size**2)))
            self.tracks[label] = (*center, size, np.arctan2(*edges[0, ::-1]))
        return detections


def features(rows, duration=1.):
    """Resample a continuous track, independent of camera roll and pixel scale."""
    rows = np.asarray(rows)
    first = max(0, np.searchsorted(rows[:, 0], rows[-1,0]-duration, side="right") - 1)
    t, x, y, w, angle, hx, hy = rows[first:].T
    if t[-1] - t[0] < duration-.001 or np.ptp(w) > .28 * np.mean(w):
        return None
    def sample(z):
        return np.interp(GRID*duration, t-t[-1], z)
    box = (sample(x) + 1j*sample(y)) / np.median(w)
    hand = (sample(hx) + 1j*sample(hy)) / np.median(w)
    gap = abs(hand-box)
    a = sample(np.unwrap(angle))
    return np.r_[gap, abs(np.diff(box)), abs(np.diff(hand)), abs(a-a[0]),
                 abs(box[-1]-box[0]), abs(box[3]-box[0]), abs(box[-1]-box[6]),
                 abs(hand[-1]-hand[6]), abs(box[6]-box[2])].astype('f')


def evidence(label, f):
    gap, speed, turn = f[:11], f[11:21], f[31:42]
    travel, early, flight, follow, push = f[-5:]
    if speed.max() > 1.1 or gap.min() < 1.15:
        return False
    if label == "pick":
        return (gap[0] > 2.55 and gap[4:].max() < 2.2 and early < .32
                and travel > .88 and turn.max() < .55)
    if label == "check":
        return (gap.max() < 2.25 and travel < .6 and (turn > .78).sum() >= 3
                and turn[-1] < .35 and speed.sum() < 1.4)
    if label == "throw":
        return (gap[:6].max() < 2.2 and gap[-1] > 3 and early < .52
                and push > .8 and flight > 1.25 and follow < .45
                and speed[-4:].min() > .2 and flight > .9*speed[-4:].sum())
    return False


class Transfer:
    MIN_READINGS_PER_S = 8                                # with fewer, gaps over .16 s forget most movements

    def __init__(self, path):
        import torch
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["schema"] != "tags-v1" or tuple(data["labels"]) != LABELS:
            raise ValueError("Incompatible transfer checkpoint")
        self.weights = [v.numpy() for v in data["weights"]]
        self.tags = Tags()
        self.reset()

    def reset(self):
        self.history = {color: deque(maxlen=240) for color in ("red", "white")}
        self.tags.tracks.clear()
        self.last_event = -np.inf

    def observe(self, t):
        tracks = self.tags.tracks
        candidates = {}
        for color, rows in self.history.items():
            if rows and not 0 < t-rows[-1][0] <= .16:
                rows.clear()
            if color not in tracks or "glove" not in tracks:
                rows.clear()
                continue
            x, y, w, angle = tracks[color]
            hx, hy, hw, _ = tracks["glove"]
            if not .55 < hw/w < .96:
                rows.clear()
                continue
            rows.append((t,x,y,w,angle,hx,hy))
            while len(rows)>1 and rows[1][0] <= t-2:
                rows.popleft()
            if t-self.last_event < .72:
                continue
            for duration in (.75, 1., 1.4, 2.):
                f = features(rows, duration)
                if f is None:
                    continue
                a, b, c, d = self.weights
                logits = np.maximum(f @ a.T + b, 0) @ c.T + d
                probs = np.exp(logits-logits.max())
                confidence = float(probs.max()/probs.sum())
                label = LABELS[logits.argmax()]
                if confidence >= .85 and evidence(label, f):
                    key = label+"_"+color
                    candidates[key] = max(confidence, candidates.get(key, 0))
        if len(candidates) == 1:
            self.last_event = t
            # Never reuse frames from a confirmed movement at a longer time scale.
            for history in self.history.values():
                history.clear()
            return next(iter(candidates.items()))
        return None
