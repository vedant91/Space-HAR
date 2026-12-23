"""
Object-agnostic pick -> move -> place verification.

The BAS classifier answers "which of 8 fixed actions is this?", so every new
procedure would need new labelled video. This module asks what happened to one
named object instead, from measurements any procedure shares:

    contact  a visible hand point (wrist or index fingertip) inside the
             object's box, expanded by CONTACT_MARGIN object sizes
    pick     contact, then the object leaves the position it rested at
    move     the held object has travelled MOVE_SIZES object sizes from there
    place    the object rests inside the target region, untouched, for REST_S

Which hand, which object and which regions are parameters. A missing or
ambiguous observation never advances a phase: an object the detector loses
keeps its phase until it is seen again. Coordinates are normalised image
coordinates (0..1), so the camera must be fixed to the station, as for the
rest of the pipeline; "rest" is measured against the image, i.e. the rack.

Limits: one camera cannot separate touching from passing in front, and a box
that drifts while released is not at rest. Nothing here reads intent, grip or
an instrument state.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Elbows, wrists and the pinky, index and thumb tips. MediaPipe's wrists on a
# bulky suit are often wrong or flagged invisible exactly while the hand is on
# the object (21% of frames visible, median error 0.16 image widths on the
# blender_core takes), so the whole forearm chain counts, at any visibility.
# Chosen on the core takes, scored on the audit takes: docs/object-carry.md.
HAND_LANDMARKS = tuple(range(13, 23))
VISIBILITY_MIN = 0.0
CONTACT_MARGIN = 0.5    # object sizes added around the box for "touching"
CONTACT_MEMORY_S = 0.55  # a hand occluded by the object it holds still holds it
PICK_SIZES = 0.15       # displacement from rest, while touched, that counts as picked
MOVE_SIZES = 1.0        # displacement from the pick point that counts as moved
REST_SIZES = 0.15       # spread of positions over REST_S that counts as still
REST_S = 1.0
LOST_S = 0.5            # longer without a detection: identity is not carried over

GAP_S = 0.12            # a detection gap longer than this must reappear overlapping its last box

Box = Tuple[float, float, float, float]


def _iou(a, b) -> float:
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9))


def _shift(box, ref) -> float:
    """Translation of a box from a reference box. Per axis, an edge pair counts
    only when both edges moved the same way: a hand covering the object shrinks
    its box (edges move toward each other) without the object moving."""
    out = []
    for lo, hi in ((0, 2), (1, 3)):
        a, b = box[lo] - ref[lo], box[hi] - ref[hi]
        out.append(0.0 if a * b <= 0 else (min(a, b) if a > 0 else max(a, b)))
    return float(np.hypot(*out))


@dataclass(frozen=True)
class Region:
    """An operator-drawn area of the fixed camera image, normalised x0, y0, x1, y1."""
    name: str
    box: Box

    def __post_init__(self):
        x0, y0, x1, y1 = self.box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"region {self.name!r} must be 0 <= x0 < x1 <= 1, 0 <= y0 < y1 <= 1")

    def contains(self, point) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 <= point[0] <= x1 and y0 <= point[1] <= y1


def hand_points(pose: Optional[np.ndarray]) -> np.ndarray:
    """Forearm and hand points from a 132-vector (33 x [x, y, z, visibility])."""
    if pose is None or not np.any(pose):
        return np.zeros((0, 2), dtype=np.float32)
    lm = np.asarray(pose, dtype=np.float32).reshape(33, 4)[list(HAND_LANDMARKS)]
    return lm[lm[:, 3] >= VISIBILITY_MIN, :2]


class CarryVerifier:
    """Follows one object through pick, move and place.

    `update(t, detections, hands)` takes the frame time in seconds, this
    frame's detections as (label, normalised box) pairs, and hand points from
    `hand_points()`. It returns the events completed on this frame, in order;
    `events` keeps every (name, time) so far. Each event fires once.
    """

    PHASES = ("pick", "move", "place")

    def __init__(self, label: str, target: Region, source: Optional[Region] = None):
        self.label, self.target, self.source = label, target, source
        self.events: List[Tuple[str, float]] = []
        self._pos = self._size = self._seen = self._box = None
        self._rest_box = None         # where it last rested untouched
        self._pick_box = None
        self._touch_t = None
        self._window: Deque[Tuple[float, np.ndarray, bool]] = deque()

    @property
    def done(self) -> bool:
        return len(self.events) == len(self.PHASES)

    def _track(self, t: float, detections: Iterable) -> Optional[Box]:
        """The detection of this label nearest the last position. Before the
        first lock, the one inside the source region (if any)."""
        cands = [np.asarray(b, dtype=np.float32) for lab, b in detections if lab == self.label]
        if self._seen is not None and not 0 <= t - self._seen <= LOST_S:
            self._pos = None          # identity lost (or time went backwards): lock again like at the start
            if t < self._seen:
                self._window.clear()
                self._touch_t = None
        if self._pos is None:
            if self.source is not None and not self.events:   # after the pick the object may be anywhere
                cands = [b for b in cands if self.source.contains(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))]
            if len(cands) != 1:       # none, or ambiguous: wait for a single candidate
                return None
            return tuple(cands[0])
        if not cands:
            return None
        centers = [np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for b in cands]
        i = int(np.argmin([np.linalg.norm(c - self._pos) for c in centers]))
        if np.linalg.norm(centers[i] - self._pos) > 3 * self._size:   # a jump: another object
            return None
        if t - self._seen > GAP_S and _iou(cands[i], self._box) < 0.1:
            return None   # missing for a few frames, then a box elsewhere: not proof it is the same object
        return tuple(cands[i])

    def update(self, t: float, detections: Sequence, hands: np.ndarray) -> List[str]:
        if self.done:
            return []
        box = self._track(t, detections)
        if box is None:
            return []
        x0, y0, x1, y1 = box
        pos = np.array([(x0 + x1) / 2, (y0 + y1) / 2], dtype=np.float32)
        size = max(x1 - x0, y1 - y0)
        self._size = size if self._size is None else 0.8 * self._size + 0.2 * size
        self._pos, self._seen, self._box = pos, t, np.array(box, dtype=np.float32)

        m = CONTACT_MARGIN * self._size
        touching = bool(len(hands)) and bool(np.any(
            (hands[:, 0] >= x0 - m) & (hands[:, 0] <= x1 + m) & (hands[:, 1] >= y0 - m) & (hands[:, 1] <= y1 + m)))
        if touching:
            self._touch_t = t
        held = self._touch_t is not None and t - self._touch_t <= CONTACT_MEMORY_S

        self._window.append((t, pos, touching))
        while self._window and t - self._window[0][0] > REST_S:
            self._window.popleft()
        pts = np.array([p for _, p, _ in self._window])
        still = float(np.max(np.linalg.norm(pts - pts.mean(0), axis=1))) <= REST_SIZES * self._size
        untouched = not any(tc for _, _, tc in self._window)
        rested = still and untouched and self._window[-1][0] - self._window[0][0] >= REST_S * 0.9

        new = []
        phase = len(self.events)
        if phase == 0:
            if not held:
                if rested or self._rest_box is None:
                    self._rest_box = self._box
            elif self._rest_box is not None and _shift(self._box, self._rest_box) >= PICK_SIZES * self._size:
                self._pick_box = self._rest_box
                new.append("pick")
        elif phase == 1 and _shift(self._box, self._pick_box) >= MOVE_SIZES * self._size:
            new.append("move")
        elif phase == 2 and rested and self.target.contains(pos):
            new.append("place")
        self.events += [(name, t) for name in new]
        return new


class CarryRun:
    """One CarryVerifier per object of a project, fed from its steps.

    The pick step's `from` region (when given) is where the object is first
    locked, the place step's `to` region is where it must come to rest.
    `observe()` returns the events of this frame as step actions
    ("pick:laptop", "place:laptop") for the state machine.
    """

    def __init__(self, steps: Sequence[dict], regions: dict):
        self.regions = {name: Region(name, tuple(box)) for name, box in regions.items()}
        per = {}
        for step in steps:
            if step.get("action") in (None, "manual"):
                continue
            slot = per.setdefault(step["object"], {"source": None, "target": Region("image", (0.0, 0.0, 1.0, 1.0))})
            if "from" in step:
                slot["source"] = self.regions[step["from"]]
            if "to" in step:
                slot["target"] = self.regions[step["to"]]
        self._per = per
        self.reset()

    def reset(self) -> None:
        self.verifiers = {obj: CarryVerifier(obj, slot["target"], slot["source"]) for obj, slot in self._per.items()}
        self.pending: List[str] = []

    def deliver(self, new: Sequence[str], machine) -> int:
        """Give the state machine the events seen so far, in order. An event is
        one-shot (the verifier cannot repeat it), so one that arrives while an
        earlier step is still expected, a crew-confirmed step for instance, is
        kept and offered again each frame: the machine raises its out-of-order
        hold once, and confirms the step when it becomes the expected one.
        Returns the step ID of the last event offered, or 0."""
        self.pending.extend(new)
        last, keep = 0, []
        for action in self.pending:
            if not any(s.get("action") == action for s in machine.steps[machine.current_step_idx:]):
                continue                          # no step left for it
            last = machine.verified_transfer(action, 1.0) or last
            if any(s.get("action") == action for s in machine.steps[machine.current_step_idx:]):
                keep.append(action)
        self.pending = keep
        return last

    def observe(self, t: float, detections: Iterable, pose, frame_wh: Tuple[int, int]) -> List[str]:
        w, h = frame_wh
        seen = [(d.label, (d.bbox[0] / w, d.bbox[1] / h, d.bbox[2] / w, d.bbox[3] / h)) for d in detections or []]
        hands = hand_points(pose)
        return [f"{name}:{obj}" for obj, v in self.verifiers.items() for name in v.update(t, seen, hands)]


class ObjectDetector:
    """pipeline/yolo_detector's Detection interface for a project's own objects.

    The weights are a YOLO model trained by tools/train_objects.py whose class
    names are the project's object names; every project object must be one of
    them. Labels are returned as the project spells them.
    """

    def __init__(self, weights, threshold: float, objects: Sequence[str]):
        import hashlib
        import os
        from pathlib import Path

        from config.procedure import _name
        from pipeline.yolo_detector import Detection

        self._detection = Detection
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Object detector missing: {weights}. Train it with tools/train_objects.py.")
        self.weights_sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.threshold = float(threshold)
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # offline system: never fetch anything
        os.environ.setdefault("YOLO_OFFLINE", "True")
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        wanted = {_name(o): o for o in objects}
        self.labels = {i: wanted[_name(n)] for i, n in self.model.names.items() if _name(n) in wanted}
        missing = sorted(set(wanted.values()) - set(self.labels.values()))
        if missing:
            raise ValueError(f"{weights.name} was not trained for: {', '.join(missing)}. It knows: {', '.join(self.model.names.values())}.")
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    def detect(self, frame_bgr) -> list:
        result = self.model.predict(frame_bgr, conf=self.threshold, verbose=False, device=self.device)[0]
        out = []
        for box in result.boxes:
            label = self.labels.get(int(box.cls[0]))
            if label is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            out.append(self._detection(label=label, bbox=(x1, y1, x2, y2), confidence=float(box.conf[0]),
                                       centroid=((x1 + x2) // 2, (y1 + y2) // 2), area=max(0, x2 - x1) * max(0, y2 - y1)))
        return out


def _selftest() -> None:
    target = Region("tray", (0.6, 0.4, 0.9, 0.7))
    v = CarryVerifier("box", target, Region("rack", (0.1, 0.4, 0.4, 0.7)))
    hand_far = np.array([[0.05, 0.05]], dtype=np.float32)

    def box_at(x, y, s=0.06):
        return [("box", (x - s / 2, y - s / 2, x + s / 2, y + s / 2)), ("other", (x, y, x + s, y + s))]

    t = 0.0
    for _ in range(40):                       # resting at the source, nobody near it
        assert v.update(t, box_at(0.25, 0.55), hand_far) == []
        t += 0.1
    path = np.linspace([0.25, 0.55], [0.75, 0.55], 30)
    for x, y in path:                         # carried, hand on it
        v.update(t, box_at(x, y), np.array([[x, y]], dtype=np.float32))
        t += 0.1
    assert [e for e, _ in v.events] == ["pick", "move"], v.events
    for _ in range(5):                        # released, hand still near: not placed yet
        v.update(t, box_at(0.75, 0.55), np.array([[0.75, 0.55]], dtype=np.float32))
        t += 0.1
    assert len(v.events) == 2
    for _ in range(15):                       # hand gone, box still in the tray
        v.update(t, box_at(0.75, 0.55), hand_far)
        t += 0.1
    assert [e for e, _ in v.events] == ["pick", "move", "place"], v.events

    # Moved with no hand on it (drift, a knock): never a pick.
    drift = CarryVerifier("box", target)
    t = 0.0
    for x, y in np.linspace([0.25, 0.55], [0.75, 0.55], 60):
        drift.update(t, box_at(x, y), hand_far)
        t += 0.1
    assert drift.events == []

    # Carried somewhere other than the target: picked and moved, never placed.
    wrong = CarryVerifier("box", target)
    t = 0.0
    for _ in range(15):
        wrong.update(t, box_at(0.25, 0.55), hand_far); t += 0.1
    for x, y in np.linspace([0.25, 0.55], [0.25, 0.15], 20):
        wrong.update(t, box_at(x, y), np.array([[x, y]], dtype=np.float32)); t += 0.1
    for _ in range(20):
        wrong.update(t, box_at(0.25, 0.15), hand_far); t += 0.1
    assert [e for e, _ in wrong.events] == ["pick", "move"], wrong.events

    # Two candidates and no source region: ambiguous, nothing is locked.
    amb = CarryVerifier("box", target)
    assert amb.update(0.0, box_at(0.2, 0.5) + box_at(0.7, 0.5), hand_far) == [] and amb._pos is None
    print("carry selftest passed: pick/move/place, drift, wrong target, ambiguity")


if __name__ == "__main__":
    _selftest()
