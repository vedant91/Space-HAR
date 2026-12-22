"""
Eyes: who is in the frame and where their joints are.

VisionPose uses Apple Vision, the body detector built into macOS.

Offline, nothing to download, and unlike MediaPipe it holds on to a suited,
helmeted body. Its one weakness is a body that fills the frame or lies
sideways, so a frame can also be shown to it shrunk and turned; the answers are
mapped back and fused joint by joint, keeping the spot most views agree on.

Joints are COCO-17 rows of (x, y, confidence) in pixels of the given image.
`AVAILABLE` is False off macOS; pipeline/crop_pose.py takes over there.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

try:
    import objc
    import Quartz
    import Vision
    from Foundation import NSData
    AVAILABLE = True
except ImportError:
    AVAILABLE = False

BODY_KEYS = ("head_joint", "left_eye_joint", "right_eye_joint", "left_ear_joint", "right_ear_joint",
             "left_shoulder_1_joint", "right_shoulder_1_joint", "left_forearm_joint", "right_forearm_joint",
             "left_hand_joint", "right_hand_joint", "left_upLeg_joint", "right_upLeg_joint",
             "left_leg_joint", "right_leg_joint", "left_foot_joint", "right_foot_joint")
# Wrist, then thumb, index, middle, ring, little finger from base to tip (MediaPipe's hand order).
HAND_KEYS = ("VNHLKWRI",) + tuple(f"VNHLK{f}{j}" for f in "TIMRP" for j in
                                  (("CMC", "MP", "IP", "TIP") if f == "T" else ("MCP", "PIP", "DIP", "TIP")))

SIDEWAYS_VIEWS = ((1.4, -90), (1.4, 90), (1.4, 180), (1.8, 0), (1.4, -60), (1.4, 60))      # (shrink, degrees)
VIEW_SIZE = 960
MIN_CONF = 0.05


def body_size(p):
    """Longer side of the box around the joints that were found."""
    v = p[:, 2] > 0
    return max(np.ptp(p[v, 0]), np.ptp(p[v, 1]), 1.0) if v.any() else 1.0


def cut(bgr, M, size):
    """The affine view M as a size x size picture on grey. warpAffine alone skips pixels when it shrinks a lot."""
    while abs(np.linalg.det(M[:, :2])) < .25:
        bgr = cv2.resize(bgr, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        M = M @ np.array([[2, 0, .5], [0, 2, .5], [0, 0, 1]])
    return cv2.warpAffine(bgr, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))


def same_person(a, b, reach=0.25, conf=0.1):
    """Most joints seen in both lie within `reach` of the larger body's size."""
    both = (a[:, 2] > conf) & (b[:, 2] > conf)
    return both.sum() >= 2 and np.median(np.linalg.norm(a[both, :2] - b[both, :2], axis=1)) < reach * max(body_size(a), body_size(b))


def fuse(views, spread=0.06):
    """Detections per view -> [(17x3 joints, number of views that saw the person)].

    A joint is placed where the confidence-weighted agreement between views is
    densest, so one view putting a wrist on a cable is outvoted, not averaged in.
    Its confidence is that support shared among all views that saw the person:
    a spot only one view believes in stays weak."""
    groups = []
    for people in views:
        taken = set()
        for p in sorted(people, key=lambda q: -q[5:, 2].sum()):
            home = next((i for i, g in enumerate(groups) if i not in taken and any(same_person(p, q) for q in g)), None)
            if home is None:
                groups.append([])
                home = len(groups) - 1
            groups[home].append(p)
            taken.add(home)
    out = []
    for g in groups:
        stack, sigma = np.stack(g), spread * np.median([body_size(p) for p in g])
        joints = np.zeros((17, 3))
        for j in range(17):
            c = stack[:, j][stack[:, j, 2] > MIN_CONF]
            if len(c):
                w = np.exp(-((c[:, None, :2] - c[None, :, :2]) ** 2).sum(-1) / (2 * sigma ** 2)) * c[None, :, 2]
                best = w.sum(1).argmax()
                joints[j] = *(c[:, :2] * w[best, :, None]).sum(0) / w[best].sum(), w[best].sum() / len(g)
        out.append((joints, len(g)))
    return out


class Eyes:
    """Something that finds people. Subclasses give `_detect(bgr, known)` -> [17x3 joints]."""

    def look(self, bgr, shrink=None, degrees=0, known=()):
        """People in the frame as it is, or shown to the detector shrunk and turned. Joints in frame pixels.
        known: boxes (x0, y0, x1, y1) where somebody was a moment ago; only the frame as it is makes use of them."""
        h, w = bgr.shape[:2]
        if shrink is None:
            people = self._detect(bgr, known)
        else:
            k = VIEW_SIZE / (max(h, w) * shrink)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, k)
            M[:, 2] += VIEW_SIZE / 2 - w / 2, VIEW_SIZE / 2 - h / 2
            back = cv2.invertAffineTransform(M)
            people = self._detect(cut(bgr, M, VIEW_SIZE))
            for p in people:
                p[:, :2] = p[:, :2] @ back[:, :2].T + back[:, 2]
        for p in people:                                  # a joint outside the picture is a guess
            p[(p[:, 2] <= 0) | ((p[:, :2] < 0) | (p[:, :2] >= (w, h))).any(1)] = 0
        return people

    def looks(self, bgr, views):
        """look() through each of several shrunk or turned views."""
        return [self.look(bgr, *v) for v in views]

    def hand(self, bgr, elbow, wrist, other_wrist, size):
        """21x3 hand joints next to `wrist`, or None."""

    def mask(self, bgr):
        """Person mask as uint8 0..255, or None."""


class VisionPose(Eyes):
    def __init__(self):
        if not AVAILABLE:
            raise RuntimeError("Apple Vision needs macOS and pyobjc-framework-Vision")
        self._pool = ThreadPoolExecutor(3)
        self._hand = Vision.VNDetectHumanHandPoseRequest.alloc().initWithCompletionHandler_(None)
        self._hand.setMaximumHandCount_(2)
        self._mask = Vision.VNGeneratePersonSegmentationRequest.alloc().initWithCompletionHandler_(None)
        self._mask.setQualityLevel_(1)                    # balanced

    @staticmethod
    def _run(request, bgr):
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        h, w = rgba.shape[:2]
        data = NSData.dataWithBytes_length_(rgba.tobytes(), rgba.nbytes)
        image = Quartz.CGImageCreate(w, h, 8, 32, 4 * w, Quartz.CGColorSpaceCreateDeviceRGB(),
                                     Quartz.kCGImageAlphaNoneSkipLast, Quartz.CGDataProviderCreateWithCFData(data),
                                     None, False, Quartz.kCGRenderingIntentDefault)
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, None)
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Apple Vision failed: {error}")
        return request.results() or []

    def _points(self, request, group, keys, bgr):
        h, w = bgr.shape[:2]
        found = []
        with objc.autorelease_pool():
            for observation in self._run(request, bgr):
                points, _ = observation.recognizedPointsForJointsGroupName_error_(group, None)
                k = np.zeros((len(keys), 3))
                for i, name in enumerate(keys):
                    p = points.objectForKey_(name)
                    if p is not None and p.confidence() > 0:
                        k[i] = p.location().x * w, (1 - p.location().y) * h, p.confidence()
                found.append(k)
        return found

    def _detect(self, bgr, known=()):
        request = Vision.VNDetectHumanBodyPoseRequest.alloc().init()       # one per call, for looks()
        return self._points(request, Vision.VNHumanBodyPoseObservationJointsGroupNameAll, BODY_KEYS, bgr)

    def looks(self, bgr, views):
        """Side by side. The pictures must have one shape, as all shrunk views do: when a plain frame is searched
        at the same moment, Apple Vision silently misses the people in it."""
        return list(self._pool.map(lambda v: self.look(bgr, *v), views))

    def hand(self, bgr, elbow, wrist, other_wrist, size):
        """21x3 hand joints next to `wrist`, or None. The crop follows the forearm, so gloves are found
        that are far too small or too blank in the full frame. A hand nearer the other wrist is not ours."""
        along = (wrist[:2] - elbow[:2]) if elbow[2] > 0.3 else np.zeros(2)
        reach = max(float(np.linalg.norm(along)), 0.12 * size)
        centre, group = wrist[:2] + 0.35 * along, Vision.VNHumanHandPoseObservationJointsGroupNameAll
        for zoom in (1.0, 1.6):
            r = max(int(reach * zoom), 48)
            origin = np.floor(centre - r)
            M = np.array([[1, 0, -origin[0]], [0, 1, -origin[1]]]) * (448 / (2 * r))
            crop = cv2.warpAffine(bgr, M, (448, 448), flags=cv2.INTER_CUBIC, borderValue=(114, 114, 114))
            best, best_score = None, -np.inf
            for h in self._points(self._hand, group, HAND_KEYS, crop):
                seen = h[:, 2] > 0.15
                if seen.sum() < 5:
                    continue
                h[:, :2] = h[:, :2] * (2 * r / 448) + origin
                root = h[0, :2] if seen[0] else h[seen, :2].mean(0)
                off = np.linalg.norm(root - wrist[:2]) / reach
                score = h[:, 2].mean() - 0.3 * off
                stolen = other_wrist[2] > 0.3 and np.linalg.norm(root - other_wrist[:2]) < off * reach
                if off < 0.9 and not stolen and score > best_score:
                    best, best_score = h, score
            if best is not None:
                return best
        return None

    def mask(self, bgr):
        """Person mask as uint8 0..255 at Vision's own resolution, or None."""
        with objc.autorelease_pool():
            found = self._run(self._mask, bgr)
            if not found:
                return None
            buffer = found[0].pixelBuffer()
            Quartz.CVPixelBufferLockBaseAddress(buffer, 1)
            try:
                w, h, row = (f(buffer) for f in (Quartz.CVPixelBufferGetWidth, Quartz.CVPixelBufferGetHeight,
                                                 Quartz.CVPixelBufferGetBytesPerRow))
                raw = Quartz.CVPixelBufferGetBaseAddress(buffer).as_buffer(row * h)
                return np.frombuffer(raw, np.uint8).reshape(h, row)[:, :w].copy()
            finally:
                Quartz.CVPixelBufferUnlockBaseAddress(buffer, 1)
