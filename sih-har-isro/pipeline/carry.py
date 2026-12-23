"""
Object-agnostic pick -> move -> place verification.

The BAS classifier answers "which of 8 fixed actions is this?", so every new
procedure would need new labelled video. This module asks what happened to one
named object instead, from measurements any procedure shares:

    contact  a forearm or hand point inside the object's box, expanded by
             CONTACT_MARGIN object sizes
    pick     the object, at rest before, has left that place and a hand is on
             it in the frame that shows it. Or, taken out of something closed:
             it was not seen anywhere for HIDDEN_S, then appeared inside its
             source region and moved away from there with a hand on it
    move     the object travelled MOVE_SIZES object sizes while associated with
             a hand, and a hand is on it in the frame that completes it
    place    the last touch was inside the target region, every hand that was
             on or near it was then SEEN clear of it, and the object rests
             there for REST_S

A hand the tracker lost is unknown, never "not touching", also while the other
hand is in plain view. Released objects keep travelling in microgravity, so
displacement alone proves nothing: travel counts only while a hand is
associated with the object, and a place needs an observed release. When the
evidence never comes, the step stays unconfirmed.

Which hand, which object and which regions are parameters. A missing or
ambiguous observation never advances a phase. Coordinates are normalised image
coordinates (0..1), so the camera must be fixed to the station, as for the
rest of the pipeline; "rest" is measured against the image, i.e. the rack.

Limits: one camera cannot separate touching from passing in front. Nothing
here reads intent, grip or an instrument state.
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
WRISTS = (15, 16)
CONTACT_MARGIN = 0.5    # object sizes added around the box for "touching"
CONTACT_MEMORY_S = 0.55  # a hand occluded by the object it holds still holds it
CLEAR_VISIBILITY = 0.5  # a wrist this visible, with no point of its arm near the object, is seen clear of it
CLEAR_MARGIN = 1.0      # "near" for a release: wider than contact, because a hand holding an object still
                        # can project just outside the contact zone and would read as let go
CLEAR_S = 0.18          # seen clear this long without a break, at any frame rate: one frame is wrong too often
SETTLE_S = 5.0          # an event may wait this long for the place before it to finish verifying
PICK_SIZES = 0.15       # displacement from rest, while touched, that counts as picked
LEAVE_SIZES = 0.5       # displacement from where it was put down that counts as gone again
MOVE_SIZES = 1.0        # displacement from the pick point that counts as moved
REST_SIZES = 0.15       # spread of positions over REST_S that counts as still
REST_S = 1.0
HIDDEN_S = 1.0          # watched this long without one sighting: the object was out of view, not missed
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
    """Forearm and hand points of a 132-vector (33 x [x, y, z, visibility]) as
    rows of x, y, visibility, landmark index. No detected body: no rows."""
    if pose is None or not np.any(pose):
        return np.zeros((0, 4), dtype=np.float32)
    lm = np.asarray(pose, dtype=np.float32).reshape(33, 4)[list(HAND_LANDMARKS)]
    return np.column_stack([lm[:, :2], lm[:, 3], HAND_LANDMARKS]).astype(np.float32)


def hand_near(hands: np.ndarray, box, margin: float) -> set:
    """The hands (1 left, 0 right: left landmarks are odd) with a point inside
    `box` grown by `margin` on every side. Empty: none."""
    x, y = hands[:, 0], hands[:, 1]
    inside = (x >= box[0] - margin) & (x <= box[2] + margin) & (y >= box[1] - margin) & (y <= box[3] + margin)
    return set((hands[inside, 3] % 2).tolist())


class CarryVerifier:
    """Follows one object through pick, move and place.

    `update(t, detections, hands)` takes the frame time in seconds, this
    frame's detections as (label, normalised box) pairs, and hand points from
    `hand_points()`. It returns the events completed on this frame, in order;
    `events` keeps every (name, time) so far. Each event fires once, until
    `rearm()` asks for it to be shown again.
    """

    PHASES = ("pick", "move", "place")

    def __init__(self, label: str, target: Region, source: Optional[Region] = None):
        self.label, self.target, self.source = label, target, source
        self.events: List[Tuple[str, float]] = []
        self._pos = self._size = self._seen = self._box = None
        self._down_box = None         # where it came to rest in the target, until it is seen to leave
        self._rest_box = None         # where it last rested, not held
        self._out_box = None          # where it came into view in the source region, after being hidden
        self._sighted = None          # last frame with any object of this label, wherever it was
        self._watched = None          # last frame, whatever it showed
        self._carry_box = None        # where the current unbroken association with a hand began
        self._window: Deque[Tuple[float, np.ndarray]] = deque()
        self._forget_hand()

    def _forget_hand(self) -> None:
        self._touch_t = None          # last frame with a hand on the object
        self._touch_pos = None        # where the object was in that frame
        self._holding = {}            # hands that may still hold it: since when each is seen clear, None while not

    @property
    def settling(self) -> bool:
        """Down in the target, and only the release is left to see."""
        return len(self.events) == 2 and self._down_box is not None

    @property
    def done(self) -> bool:
        return len(self.events) == len(self.PHASES)

    def rearm(self, phase: str) -> None:
        """Forget `phase` and everything after it: only a fresh performance,
        observed from here on, can confirm it again."""
        self.events = self.events[:self.PHASES.index(phase)]
        self._rest_box = self._carry_box = self._out_box = None
        self._window.clear()
        self._down_box = None
        if phase == "place":
            self._forget_hand()   # a fresh touch and release; otherwise it may still be in the hand

    def _track(self, t: float, detections: Iterable) -> Optional[Box]:
        """The detection of this label nearest the last position. Before the
        first lock, the one inside the source region (if any)."""
        cands = [np.asarray(b, dtype=np.float32) for lab, b in detections if lab == self.label]
        if self._seen is not None and not 0 <= t - self._seen <= LOST_S:
            self._pos = None          # identity lost (or time went backwards): lock again like at the start
            if t < self._seen:
                self._window.clear()
                self._forget_hand()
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

    def _outward(self) -> float:
        """How far the object has moved away from its source region's middle
        since it came into view. 0 when it was only uncovered (its box grew) or
        is being put back."""
        x0, y0, x1, y1 = self.source.box
        middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        was, now = (np.linalg.norm((b[:2] + b[2:]) / 2 - middle) for b in (self._out_box, self._box))
        return min(_shift(self._box, self._out_box), float(now - was))

    def update(self, t: float, detections: Sequence, hands: np.ndarray) -> List[str]:
        if self.done:
            return []
        if self._watched is None or not 0 <= t - self._watched <= LOST_S:
            self._sighted = t         # a gap in the video hides nothing: start watching anew
        self._watched = t
        hidden = t - self._sighted >= HIDDEN_S
        if any(label == self.label for label, _ in detections):
            self._sighted = t
        box = self._track(t, detections)
        if box is None:
            self._holding = dict.fromkeys(self._holding)      # nor was any hand seen clear of it
            return []
        if self._pos is None:         # a fresh lock
            self._out_box = np.array(box, dtype=np.float32) if hidden and self.source is not None else None
        x0, y0, x1, y1 = box
        pos = np.array([(x0 + x1) / 2, (y0 + y1) / 2], dtype=np.float32)
        size = max(x1 - x0, y1 - y0)
        self._size = size if self._size is None else 0.8 * self._size + 0.2 * size
        self._pos, self._seen, self._box = pos, t, np.array(box, dtype=np.float32)

        touching, near = (hand_near(hands, box, margin * self._size) for margin in (CONTACT_MARGIN, CLEAR_MARGIN))
        if touching:
            if not self._holding or self._carry_box is None or t - self._touch_t > CONTACT_MEMORY_S:
                self._carry_box = self._box       # a new association: earlier travel was not carried
            self._touch_t, self._touch_pos = t, pos
        if self._touch_t is not None:
            # Any hand on or near it may be the one that holds it, until that same hand is seen clear:
            # the other one in plain view says nothing about it.
            wrists = hands[np.isin(hands[:, 3], WRISTS) & (hands[:, 2] >= CLEAR_VISIBILITY), 3]
            clear = set((wrists % 2).tolist()) - near
            for hand in near | self._holding.keys():
                since = self._holding.get(hand)
                if hand not in clear or since is None:
                    self._holding[hand] = t if hand in clear else None
                elif t - since >= CLEAR_S:
                    del self._holding[hand]

        self._window.append((t, pos))
        while t - self._window[0][0] > REST_S:
            self._window.popleft()
        pts = np.array([p for _, p in self._window])
        still = (t - self._window[0][0] >= REST_S * 0.9
                 and float(np.max(np.linalg.norm(pts - pts.mean(0), axis=1))) <= REST_SIZES * self._size)

        in_target = (self._touch_pos is not None and self.target.contains(self._touch_pos)
                     and self.target.contains(pos))
        phase, name = len(self.events), None
        if phase == 2:
            if self._down_box is None:
                self._down_box = self._box if still and in_target else None
            elif _shift(self._box, self._down_box) >= LEAVE_SIZES * self._size:
                self._down_box = None    # an object passing in front shifts the detection by less than this
        if phase == 0:
            # Once touched, still is not enough: a hand the tracker lost may be holding it.
            if still and not self._holding:
                self._rest_box, self._out_box = self._box, None
            elif touching and self._rest_box is not None and _shift(self._box, self._rest_box) >= PICK_SIZES * self._size:
                self._carry_box, name = self._rest_box, "pick"
            elif touching and self._out_box is not None and self._outward() >= LEAVE_SIZES * self._size:
                self._carry_box, name = self._out_box, "pick"
            elif still and not touching and any(b is not None and _shift(self._box, b) >= PICK_SIZES * self._size
                                                for b in (self._rest_box, self._out_box)):
                self._rest_box = self._out_box = None    # it came to rest elsewhere, no hand was seen taking it there
        elif phase == 1:
            if touching and _shift(self._box, self._carry_box) >= MOVE_SIZES * self._size:
                name = "move"
        elif still and in_target and not self._holding and t - self._touch_t >= REST_S * 0.9:
            name = "place"
        if name is None:
            return []
        self.events.append((name, t))
        return [name]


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
        self._waiting: List[Tuple[str, float]] = []

    def deliver(self, new: Sequence[str], machine, t: float) -> int:
        """Give the state machine this frame's events. An event confirms a step
        only if that step is expected when it happens. One that comes early
        raises the machine's out-of-order hold and is then discarded, and its
        object is re-armed: the action has to be performed again when its step
        is due, because by then the old observation is no longer evidence.

        One case is not early. Verifying a place takes a second or more after
        the object is down, and a glove may hover over it; reaching for the next
        object meanwhile is correct work. While the expected place is settling,
        such an event waits, up to SETTLE_S, for that place to be confirmed
        first. If it is not, the event was early after all.
        Returns the step ID of the last event that matched a step, or 0."""
        def due():
            return (machine.current_step or {}).get("action") or ""

        queue, last = self._waiting + [(action, t) for action in new], 0
        while (item := next((e for e in queue if e[0] == due()), None)):   # what is due now, in step order
            queue.remove(item)
            last = machine.verified_transfer(item[0], 1.0) or last
        phase, _, settling = due().partition(":")
        may_wait = phase == "place" and self.verifiers[settling].settling
        self._waiting, discarded = [], set()
        for action, seen in queue:
            obj = action.split(":", 1)[1]
            if obj in discarded or not any(s.get("action") == action for s in machine.steps[machine.current_step_idx:]):
                continue                                                   # no step left for it
            if may_wait and t - seen <= SETTLE_S:
                self._waiting.append((action, seen))
                continue
            last = machine.verified_transfer(action, 1.0) or last          # early: raises the hold
            self.verifiers[obj].rearm(action.split(":", 1)[0])
            discarded.add(obj)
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
    def hand(x, y):
        return np.array([[x, y, 1.0, 16]], dtype=np.float32)

    hand_far, lost = hand(0.05, 0.05), np.zeros((0, 4), dtype=np.float32)

    def box_at(x, y, s=0.06):
        return [("box", (x - s / 2, y - s / 2, x + s / 2, y + s / 2)), ("other", (x, y, x + s, y + s))]

    t = 0.0
    for _ in range(40):                       # resting at the source, nobody near it
        assert v.update(t, box_at(0.25, 0.55), hand_far) == []
        t += 0.1
    path = np.linspace([0.25, 0.55], [0.75, 0.55], 30)
    for x, y in path:                         # carried, hand on it
        v.update(t, box_at(x, y), hand(x, y))
        t += 0.1
    assert [e for e, _ in v.events] == ["pick", "move"], v.events
    for _ in range(5):                        # released, hand still near: not placed yet
        v.update(t, box_at(0.75, 0.55), hand(0.75, 0.55))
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
        wrong.update(t, box_at(x, y), hand(x, y)); t += 0.1
    for _ in range(20):
        wrong.update(t, box_at(0.25, 0.15), hand_far); t += 0.1
    assert [e for e, _ in wrong.events] == ["pick", "move"], wrong.events

    # Two candidates and no source region: ambiguous, nothing is locked.
    amb = CarryVerifier("box", target)
    assert amb.update(0.0, box_at(0.2, 0.5) + box_at(0.7, 0.5), hand_far) == [] and amb._pos is None
    print("carry selftest passed: pick/move/place, drift, wrong target, ambiguity")


if __name__ == "__main__":
    _selftest()
