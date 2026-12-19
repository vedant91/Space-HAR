"""Verify BAS actions using the activity window and evidence from a fixed camera."""
import numpy as np

from config.experiment_config import STEP_CONFIDENCE_THRESHOLD, STEP_ENTROPY_MAX
from config.procedure import ACTIONS


def wrist_near(box, pose, size):
    if pose is None:
        return False
    left, top, right, bottom = box
    margin = .25 * max(right - left, bottom - top)
    for x, y, _, visibility in np.asarray(pose).reshape(33, 4)[[15, 16]]:
        if visibility < .5 or not np.isfinite([x, y, visibility]).all():
            continue
        if (left - margin <= x * size[0] <= right + margin
                and top - margin <= y * size[1] <= bottom + margin):
            return True
    return False


class ProcedureVerifier:
    def __init__(self, machine):
        self.machine = machine
        self.last_time = None
        self.last_vote = None
        self.blocked_action = None
        self.contacts = {}
        self.last_boxes = {}

    def track(self, timestamp, detections, pose, size):
        """Track contact from the first frame, including the LSTM warmup."""
        if self.last_time is not None and not 0 <= timestamp - self.last_time <= .45:
            self.machine.clear_evidence()
            self.contacts.clear()
            self.last_boxes.clear()
        self.last_time = timestamp
        for label in (3, 6):
            color = ACTIONS[label]["required_objects"][0]
            matches = [d.bbox for d in detections if d.label == color]
            if len(matches) != 1:
                self.contacts.pop(color, None)
                self.last_boxes.pop(color, None)
                continue
            box = np.asarray(matches[0], dtype=float)
            center = (box[:2] + box[2:]) / 2
            span = max(box[2:] - box[:2])
            previous = self.last_boxes.get(color)
            if previous is not None and np.linalg.norm(center - previous) > span:
                self.contacts.pop(color, None)
            self.last_boxes[color] = center
            contact = self.contacts.get(color)
            if contact and timestamp - contact[0] > .55:
                self.contacts.pop(color)
                contact = None
            if wrist_near(box, pose, size):
                self.contacts[color] = (timestamp, contact[1] if contact else center)

    def evidence(self, label, detections, require_motion=False):
        required = ACTIONS[label]["required_objects"]
        color = required[0]
        boxes = [d.bbox for d in detections if d.label == color]
        if len(boxes) != 1:
            return False
        box = np.asarray(boxes[0], dtype=float)
        if not np.isfinite(box).all() or min(box[2:] - box[:2]) <= 0:
            return False
        if "hand" not in required:
            return True
        if color not in self.contacts:
            return False
        # A pickup needs displacement in any direction, including sideways drift.
        if require_motion and label in (3, 6):
            span = max(box[2:] - box[:2])
            return np.linalg.norm(self.last_boxes[color] - self.contacts[color][1]) >= .15 * span
        return True

    def observe(self, label, confidence, entropy, timestamp, detections):
        sm = self.machine
        current = sm.current_step
        if not current or current.get("manual") or timestamp == self.last_vote:
            return 0
        self.last_vote = timestamp
        if label not in ACTIONS or not np.isfinite([confidence, entropy]).all():
            sm.clear_evidence()
            return 0
        # Confirming a pickup is two independent tests. The gesture must persist,
        # then the tracked box must move away from the contact point.
        pickup = label in (3, 6)
        valid = self.evidence(label, detections, require_motion=label != current.get("action"))
        if confidence < STEP_CONFIDENCE_THRESHOLD or entropy > STEP_ENTROPY_MAX or not valid:
            sm.clear_evidence()
            return 0
        if self.blocked_action == label:
            return 0
        self.blocked_action = None
        candidates = sm.steps[sm.current_step_idx:]
        target = next((s for s in candidates if s.get("action") == label), None)
        if target is None:
            sm.clear_evidence()
            return 0
        if pickup and current["id"] == target["id"] and sm.awaiting_motion:
            if self.evidence(label, detections, require_motion=True):
                sm.confirm_pickup_motion(target["id"], confidence)
        else:
            sm.feed_prediction(target["id"], confidence, entropy)
        if sm.current_step is not current:
            self.contacts.clear()
            self.blocked_action = label
        return target["id"]
