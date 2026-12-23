"""
Everyone in the frame as a live 3D body: find, follow, lift, draw.

    view = BodyView()
    view.update(frame_bgr, t)              # t: capture time in seconds
    view.draw(frame_bgr)                   # bodies and skeletons over the video
    view.scene(canvas, (w, h))             # the same bodies from another angle

feed() and finish() do the work of update() in the background. The search keeps its own state and hands
over finished bodies, so drawing never sees one half done.

Display only. Nothing here reaches the step classifier.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count
import logging
import math

import cv2
import numpy as np

from pipeline import vision_pose
from pipeline.body3d import (L_EL, L_HIP, L_KN, L_SH, L_TOE, L_WR, NJ, R_EL, R_HIP, R_SH, R_WR, BodyMesh, Lifter, body_unit, firm, mesh,
                             render_mesh)
from pipeline.pose_viz import C_LEFT, C_MID, C_RIGHT, Camera3D, OneEuro, render_scene_3d

logger = logging.getLogger(__name__)

SEEN = 0.2                       # joint confidence that counts as observed
HOLD_S = 0.4                     # a joint or person that drops out is kept this long,
HOLD_LOOKS = 2.5                 # but on a slow machine for at least this many searches: two may miss them
CHECK_S, DOUBT_S = 1.0, 3.0      # whether a followed person is really there is checked again after, and doubted without success for
STALE_S = 1.0                    # bodies of a search that took longer than this are not drawn any more
CUT = 25                         # mean change of a thumbnail (0-255) that means another shot; motion stays below
FOCAL = 1.1                      # assumed focal length in frame widths (places people in the 3D scene)
MAX_PEOPLE = 4
OPACITY = 0.75                   # of the bodies over the video

LINKS = ((5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))
FINGERS = tuple((a, b) for f in range(5) for a, b in zip((0, 4 * f + 1, 4 * f + 2, 4 * f + 3), range(4 * f + 1, 4 * f + 5)))
MP33 = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32)      # our 19 joints in MediaPipe's 33


def trusted(p):
    """Which of 17x3 joints to believe: the confident ones, less two habits of the detector. It puts a leg or hip
    nobody can see onto a hand, and it reports ankles without a knee."""
    seen = p[:, 2] >= SEEN
    hands = np.array([p[w, :2] + f * (p[w, :2] - p[e, :2]) for e, w in ((L_EL, L_WR), (R_EL, R_WR)) if seen[e] and seen[w] for f in (0, .3)])
    if len(hands):
        to_hand = np.linalg.norm(p[:, None, :2] - hands, axis=2).min(1)
        seen[L_KN:L_TOE] &= to_hand[L_KN:L_TOE] > .18 * vision_pose.body_size(p)
        if seen[[L_SH, R_SH, L_HIP, R_HIP]].all():
            shoulders, hips = p[[L_SH, R_SH], :2], p[[L_HIP, R_HIP], :2]
            width = np.linalg.norm(hips[0] - hips[1])
            if width > 1.2 * np.linalg.norm(shoulders[0] - shoulders[1]) and width > .5 * np.linalg.norm(shoulders.mean(0) - hips.mean(0)):
                seen[min(L_HIP, R_HIP, key=lambda j: to_hand[j])] = False  # hips are never wider than the shoulders
    for j in range(L_KN, L_TOE):
        seen[j] &= seen[j - 2]                                             # a knee needs its hip, an ankle its knee
    return seen


def lean(p):
    """Degrees to turn the picture by so that this person stands upright; 0 when shoulders or hips are not seen."""
    shoulders, hips = (p[ix][p[ix, 2] >= SEEN, :2] for ix in ([L_SH, R_SH], [L_HIP, R_HIP]))
    if not len(shoulders) or not len(hips):
        return 0.0
    down = hips.mean(0) - shoulders.mean(0)
    return math.degrees(math.atan2(-down[0], down[1]))


@dataclass(frozen=True)
class Shown:
    """One finished body, as the drawing side gets it. Coordinates are pixels of the frame, depth included."""
    t: float                                              # time of the frame it was found in
    joints: np.ndarray                                    # 19x3
    visible: np.ndarray                                   # 17 flags: seen, not guessed
    unit: float                                           # pixels per metre
    hands: tuple                                          # left and right, 21x3 or None
    outfit: str
    vertices: np.ndarray
    normals: np.ndarray
    solid: np.ndarray                                     # per vertex 0..1: hangs on joints that were seen
    mesh: BodyMesh
    id: int                                               # stays with the person while they are followed
    turn: list                                            # which way the hands point, for BodyMesh.bones()

    def hand_centre(self, side):
        """Middle of the hand: just past the wrist along the forearm. (On 40 labelled spacesuit frames this
        found 96% of gloves; a hand detector alone found 35%.)"""
        e, w = ((L_EL, L_WR), (R_EL, R_WR))[side]
        return self.joints[w, :2] + .30 * (self.joints[w, :2] - self.joints[e, :2])


class Person:
    """One followed body, in pixels of the frame."""
    numbers = count(1)
    hold = HOLD_S

    def __init__(self, width):
        self.width, self.id = width, next(self.numbers)
        self.xy, self.seen_at = np.zeros((17, 2)), np.full(17, -1e9)
        self.flat, self.solid = OneEuro(1.5, 8.0), OneEuro(0.7, 3.0)
        self.last, self.hits = None, 0
        self.sure, self.sure_at = 0, None                 # how often and when last two witnesses agreed on them
        self.joints = None                                # 19x3
        self.hands, self.hand_at = [None, None], [-1e9, -1e9]
        self.outfit_votes = deque(maxlen=25)
        self.unit = None                                  # pixels per metre

    def observe(self, p, t):
        seen = trusted(p)
        back = seen & ~self.visible(t)                    # new or returning: start there, do not glide in
        if self.flat.x is not None:
            self.flat.x[back], self.flat.dx[back] = p[back, :2] / self.width, 0
        self.xy[seen], self.seen_at[seen] = p[seen, :2], t
        self.last, self.hits = t, self.hits + 1

    def visible(self, t):
        return t - self.seen_at <= self.hold

    def last_seen(self):
        """17x3 joints as of the last sighting, however long ago that was."""
        return np.c_[self.xy, self.visible(self.last)]

    def box(self):
        """x0, y0, x1, y1 around those joints, with the margin train/build_pose_dataset.py gives a person."""
        q = self.xy[self.visible(self.last)]
        lo, hi = q.min(0), q.max(0)
        return np.r_[lo, hi] + .12 * (hi - lo).max() * np.array([-1, -1, 1, 1])

    def solve(self, lifter, t):
        """Steady the image joints, then rebuild the 3D body from them."""
        xy, seen = self.flat(self.xy / self.width, t) * self.width, self.visible(t)
        joints = lifter(xy, seen)
        if joints is None:                                # no shoulder: nothing to show until one is back
            self.joints, self.hands = None, [None, None]
            return
        root = joints[[L_SH, R_SH], :2].mean(0)
        joints[:, :2] -= root
        smooth = self.solid(joints / self.width, t) * self.width
        smooth[:17][seen, :2] = joints[:17][seen, :2]     # observed joints stay on the image
        smooth[:, :2] += root
        if self.joints is not None:                       # hands are read in turns: until the next one they go with the wrist
            moved = smooth[[L_WR, R_WR]] - self.joints[[L_WR, R_WR]]
            self.hands = [h if h is None else h + (*d[:2], 0) for h, d in zip(self.hands, moved)]
        unit = body_unit(smooth)
        self.joints, self.unit = smooth, unit if self.unit is None else .9 * self.unit + .1 * unit

    def outfit(self):
        return "suit" if sum(self.outfit_votes) > 0 else "crew"

    def show(self, t):
        """Pose the mesh and freeze the result."""
        m, visible, turn = mesh(self.outfit()), self.visible(t), []
        for k, (e, w) in enumerate(((L_EL, L_WR), (R_EL, R_WR))):
            h = self.hands[k]
            knuckles = None if h is None else h[[5, 9, 13, 17]][h[[5, 9, 13, 17], 2] > .15, :2]
            if knuckles is None or not len(knuckles):
                turn.append(None)
                continue
            flat, arm = knuckles.mean(0) - self.joints[w, :2], self.joints[w] - self.joints[e]
            turn.append(np.r_[flat, arm[2] / max(np.linalg.norm(arm[:2]), 1e-6) * np.linalg.norm(flat)])
        return Shown(t, self.joints, visible, self.unit, tuple(self.hands), self.outfit(), *m.pose(self.joints, turn), m.seen(visible), m,
                     self.id, turn)


class BodyView:
    def __init__(self, outfit: str = "auto", eyes=None):
        """eyes: a vision_pose.Eyes. By default Apple Vision helped by our own network; one works without the other."""
        if outfit not in ("auto", "crew", "suit"):
            raise ValueError(f"unknown outfit {outfit!r}")
        self.wanted, self.helper = outfit, None
        if eyes is None:
            try:
                from pipeline.crop_pose import CropPose
                eyes = CropPose()
            except Exception as exc:                      # missing or unreadable weights
                if not vision_pose.AVAILABLE:
                    raise
                logger.warning("Apple Vision finds the bodies alone, our joint network did not load (%s: %s).", type(exc).__name__, exc)
            if vision_pose.AVAILABLE:
                self.helper, eyes = eyes, vision_pose.VisionPose()
        self.eyes, self.lifter = eyes, Lifter()
        self._pool, self._job, self._slow = ThreadPoolExecutor(3), None, False       # the search, its helper, the painting
        self.reset()

    def reset(self):
        self.finish()
        self._shown, self.now, self._cam, self._last = (), 0.0, None, None
        self.searched = None                              # time of the newest frame whose search has finished
        self._forget()

    def _forget(self):
        self.people, self.t, self.frame, self.turn = [], None, 0, 0

    def close(self):
        self._pool.shutdown()

    # ── hand-over ────────────────────────────────────────────────────────

    def update(self, bgr, t):
        """Advance to this frame."""
        self.feed(bgr, t)
        self.finish()

    def feed(self, bgr, t):
        """The same in the background: finish() brings the result. Leave the image alone until then."""
        self.finish()
        self.now = t
        self._job = self._pool.submit(self._advance, bgr, t)

    def busy(self):
        return self._job is not None and not self._job.done()

    def finish(self):
        """Wait for feed(). What went wrong there is raised here."""
        job, self._job = self._job, None
        if job is None:
            return
        self._shown = job.result()
        self.searched = self.t
        if self._shown and not self.shown() and not self._slow:
            self._slow = True
            logger.warning("Finding the bodies takes longer than %g s here, so they are not drawn. --viz-3d blazepose is lighter.", STALE_S)

    def shown(self):
        """The bodies to draw, largest first. Whoever leaves out frames sets `now`, so that old bodies go."""
        return tuple(p for p in self._shown if self.now - p.t <= STALE_S)

    def paint(self, view, boxes=()):
        """draw() in the background. Ask the returned future for its result before using the image."""
        return self._pool.submit(self.draw, view, boxes)

    # ── find and follow ──────────────────────────────────────────────────

    def _look(self, bgr):
        """Everyone in this frame. The plain frame is mostly enough. Shrunk and turned copies are searched too, and
        our own network gets a vote, when someone we follow is weak or missing, now and then in an empty room, and
        every tenth frame for newcomers. Returns the people, what the eyes themselves saw in each view, and what our
        network saw if it was asked."""
        good = lambda views: [p for p, votes in vision_pose.fuse(views)
                              if trusted(p)[5:].sum() >= 4 and (votes > 1 or p[5:, 2].sum() >= 3)]
        known = [q.box() for q in self.people]
        plain = self.eyes.look(bgr, known=known)
        found = good([plain])
        strong = [p for p in found if (p[5:13, 2] >= .5).sum() >= 5]
        near = [[vision_pose.same_person(q.last_seen(), p, reach=.35) for p in strong] for q in self.people]
        held = min(sum(map(any, near)), sum(map(any, zip(*near))))         # one person seen twice does not make two
        if held >= len(self.people) and self.frame % (10 if strong else 5):
            return found, [plain], []
        ours = self._pool.submit(self.helper.look, bgr, known=known) if self.helper else None
        views = [plain] + self.eyes.looks(bgr, [(1.4, self.turn + a) for a in (0, -30, 30)])
        ours = [ours.result()] if ours else []
        if not good(views):
            views = self.eyes.looks(bgr, vision_pose.SIDEWAYS_VIEWS)
        return good(views + ours), views, sum(ours, [])

    def _witnessed(self, bgr, p, views, ours):
        """Turned views find people in solar panels and coastlines. So our own network looks again, and must put this
        person where Apple Vision has just seen them: on labelled frames the two were within a tenth of the body's size
        for 82 of 89 real people and for none of 57 made-up ones. Its word alone counts too if it saw a head both times:
        it did for 89 of 91 people, and for none of the large hands it also takes for bodies. Its person finder knows
        people the right way up, so for others the frame is turned."""
        again = (self.helper or self.eyes).look(bgr, 1.2, 90 * round(lean(p) / 90))
        if self.helper is None:
            views, ours = [], sum(views, [])
        apple, head = [q for q, _ in vision_pose.fuse(views)], lambda q: q[:5, 2].max() >= .7
        return any(vision_pose.same_person(p, a) and vision_pose.same_person(a, b, reach=.1)
                   for b in again for a in apple + [q for q in ours if head(q) and head(b)])

    def _advance(self, bgr, t):
        last, self._last = self._last, cv2.resize(bgr, (32, 18), interpolation=cv2.INTER_AREA)
        cut = last is not None and cv2.absdiff(last, self._last).mean() > CUT
        if cut or (self.t is not None and t <= self.t):
            self._forget()                                # another shot, or the video was restarted
        hold = HOLD_S if self.t is None else max(HOLD_S, min(HOLD_LOOKS * (t - self.t), .9 * STALE_S))
        for person in self.people:
            person.hold = hold
        found, views, ours = self._look(bgr)
        pairs = []
        for i, person in enumerate(self.people):
            ref = person.last_seen()
            for j, p in enumerate(found):
                if vision_pose.same_person(ref, p, reach=.35):
                    both = (ref[:, 2] > 0) & (p[:, 2] >= .1)
                    pairs.append((np.linalg.norm(ref[both, :2] - p[both, :2], axis=1).mean(), i, j))
        used, taken = set(), set()
        for _, i, j in sorted(pairs):
            if i not in used and j not in taken:
                person = self.people[i]
                person.observe(found[j], t)
                used.add(i), taken.add(j)
                if (person.sure < 2 or t - person.sure_at > CHECK_S) and self._witnessed(bgr, found[j], views, ours):
                    person.sure, person.sure_at = person.sure + 1, t
        for p in (p for j, p in enumerate(found) if j not in taken):
            twin = any(vision_pose.same_person(q.last_seen(), p) for q in self.people)     # a second skeleton on someone we have
            if len(self.people) < MAX_PEOPLE and not twin and self._witnessed(bgr, p, views, ours):
                self.people.append(Person(bgr.shape[1]))
                self.people[-1].observe(p, t)
                self.people[-1].sure, self.people[-1].sure_at = 1, t
        lead = self.people[0] if self.people else None    # stays in the lead until someone is clearly larger
        self.people = [p for p in self.people if t - p.last <= hold and t - p.sure_at <= DOUBT_S]
        self.people.sort(key=lambda p: -np.ptp(p.xy[p.visible(t)], axis=0).max() * (1.2 if p is lead else 1))
        self.t, self.frame = t, self.frame + 1
        for person in self.people:
            person.solve(self.lifter, t)
        ready = [p for p in self.people if p.hits >= 3 and p.sure >= 2 and p.joints is not None]       # seen often enough to draw
        self._dress(bgr, ready)
        self._hands(bgr, ready)
        if ready:                                         # next search starts with the lead body upright
            self.turn = 30 * round(lean(np.insert(ready[0].joints[:, :2], 2, 1, axis=1)) / 30)
        return tuple(p.show(t) for p in ready)

    def _hands(self, bgr, people):
        """Finger joints of the two largest people."""
        for person in people[2:]:
            person.hands = [None, None]
        for person in people[:2]:
            seen = person.visible(self.t)
            for k, (e, w) in enumerate(((L_EL, L_WR), (R_EL, R_WR))):
                if self.frame % 2 != k:
                    continue                              # one hand per frame
                hand = None
                if seen[w]:
                    row = lambda j: np.r_[person.joints[j, :2], float(seen[j])]
                    hand = self.eyes.hand(bgr, row(e), row(w), row((R_WR, L_WR)[k]), person.unit * 1.7)
                if hand is not None:
                    person.hands[k], person.hand_at[k] = hand, self.t
                elif self.t - person.hand_at[k] > .15:
                    person.hands[k] = None

    def _dress(self, bgr, people):
        """Vote spacesuit or crew clothes: suit sleeves are white to grey all along, and thick."""
        if self.wanted != "auto":
            for p in people:
                p.outfit_votes = deque([1 if self.wanted == "suit" else -1])
            return
        arms = ((L_SH, L_EL), (R_SH, R_EL), (L_EL, L_WR), (R_EL, R_WR))
        due = [p for p in people if (len(p.outfit_votes) < 9 or self.frame % 30 == 0) and any(p.visible(self.t)[list(arm)].all() for arm in arms)]
        if not due or (self.frame % 3 and all(p.outfit_votes for p in due)):
            return
        h, w = bgr.shape[:2]
        small = cv2.cvtColor(cv2.resize(bgr, (w // 4, h // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        mask = self.eyes.mask(bgr)
        if mask is not None:
            mask = cv2.resize(mask, (mask.shape[1], round(mask.shape[1] * h / w)))          # to the shape of the frame
            mask = cv2.distanceTransform(np.pad((mask > 127).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * (w / mask.shape[1])
        look = lambda img, q: img[int(np.clip(q[1] * img.shape[0] / h, 0, img.shape[0] - 1)), int(np.clip(q[0] * img.shape[1] / w, 0, img.shape[1] - 1))]
        for p in due:
            seen, white, radius = p.visible(self.t), [], []
            for a, b in arms:
                if seen[a] and seen[b]:
                    for f in (.3, .5, .7):
                        q = p.joints[a, :2] * (1 - f) + p.joints[b, :2] * f
                        _, saturation, value = look(small, q)
                        white.append(saturation < 40 and value > 60)
                        if mask is not None:
                            radius.append(look(mask, q) / p.unit)
            share, thick = np.mean(white), np.median(radius) if radius else 0
            vote = (share >= .6) * 1.0 - (share <= .35) * 1.0
            if thick > .015:                              # below that the mask missed this person
                vote += (thick > .09) * .5 - (thick < .05) * .5
            p.outfit_votes.append(vote)

    # ── draw ─────────────────────────────────────────────────────────────

    def draw(self, view, boxes=()):
        """Bodies over the video, in place. Parts nobody can see are left out. A box (x0, y0, x1, y1) the camera
        does see is in front of the body, so only arms and hands are drawn over `boxes`."""
        h, w = view.shape[:2]
        boxes = [np.clip(np.rint(b).astype(int), 0, (w, h, w, h)) for b in boxes]
        for p in reversed(self.shown()):                  # largest (nearest) last
            clear = p.mesh.cover * np.clip(p.solid * 1.6 - .5, 0, 1)
            for b in boxes:
                clear[~p.mesh.holds & (p.vertices[:, :2] > b[:2]).all(1) & (p.vertices[:, :2] < b[2:]).all(1)] = 0
            color = np.c_[p.mesh.color, OPACITY * clear]
            image, alpha = render_mesh(p.vertices[:, :2] / 2, p.vertices[:, 2] / 2, p.normals, color, p.mesh.faces, ((w + 1) // 2, (h + 1) // 2))
            ys, xs = np.nonzero(alpha)
            if not len(ys):
                continue
            y0, y1, x0, x1 = max(ys.min() - 1, 0), ys.max() + 2, max(xs.min() - 1, 0), xs.max() + 2
            alpha, image = alpha[y0:y1, x0:x1], cv2.convertScaleAbs(image[y0:y1, x0:x1])
            full = cv2.dilate(image, np.ones((3, 3)))
            cv2.copyTo(image, (alpha > 0).astype(np.uint8), full)                          # no dark fringe
            roi = view[2 * y0:2 * y1, 2 * x0:2 * x1]
            big = lambda img: cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)[:roi.shape[0], :roi.shape[1]]
            a = big(cv2.GaussianBlur(alpha, (3, 3), 0))
            roi[:] = cv2.blendLinear(roi, big(full), 1 - a, a)
        for p in self.shown():
            self._bones(view, p, boxes)

    def _bones(self, view, p, boxes):
        seen, q = p.visible, np.rint(p.joints[:, :2]).astype(int)
        thick = max(2, round(p.unit * .008))
        side = lambda a, b: C_MID if a % 2 != b % 2 else C_LEFT if a % 2 else C_RIGHT
        free = [(np.s_[b[1]:b[3], b[0]:b[2]], view[b[1]:b[3], b[0]:b[2]].copy()) for b in boxes]
        for links, dots in ((LINKS[:4] + LINKS[8:], range(L_HIP, L_TOE)), (LINKS[4:8], range(L_SH, L_HIP))):      # arms on top
            for a, b in links:
                if seen[a] and seen[b]:
                    cv2.line(view, tuple(q[a]), tuple(q[b]), (20, 20, 20), thick + 3, cv2.LINE_AA)
                    cv2.line(view, tuple(q[a]), tuple(q[b]), side(a, b), thick, cv2.LINE_AA)
            for j in dots:
                if seen[j]:
                    cv2.circle(view, tuple(q[j]), thick + 2, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(view, tuple(q[j]), thick, (255, 255, 255), -1, cv2.LINE_AA)
            while free:
                where, before = free.pop()
                view[where] = before                      # trunk and legs pass behind the box
        for k, hand in enumerate(p.hands):
            colour = (C_LEFT, C_RIGHT)[k]
            if hand is not None:
                for a, b in FINGERS:
                    if hand[a, 2] > .15 and hand[b, 2] > .15:
                        cv2.line(view, tuple(np.rint(hand[a, :2]).astype(int)), tuple(np.rint(hand[b, :2]).astype(int)), colour, 2, cv2.LINE_AA)
            elif seen[(L_WR, R_WR)[k]]:
                cv2.circle(view, tuple(np.rint(p.hand_centre(k)).astype(int)), max(6, round(p.unit * .05)), colour, 2, cv2.LINE_AA)

    def _to_scene(self, p, pts, size):
        """Pixels with depth -> metres, y up, z toward the viewer. The lead person stands at z = 0, where the
        monitor also puts boxes nobody holds; someone who looks larger stands nearer."""
        w, h = size
        x = (np.asarray(pts, float) - (w / 2, h / 2, 0)) / p.unit
        return np.c_[x[:, 0], -x[:, 1], -x[:, 2] - FOCAL * w * (1 / p.unit - 1 / self.shown()[0].unit)]

    def landmarks(self, size):
        """Lead person in MediaPipe's 33-point layout for the monitor: (33x4 image-normalised, 33x4 metres y-up)."""
        lead = self.shown()[:1]
        if not lead:
            return None, None
        p, (w, h) = lead[0], size
        conf = np.r_[p.visible, np.zeros(2)] * .99 + .01
        flat, solid = np.zeros((33, 4)), np.zeros((33, 4))
        flat[list(MP33)] = np.c_[p.joints[:, 0] / w, p.joints[:, 1] / h, p.joints[:, 2] / w, conf]
        solid[list(MP33)] = np.c_[self._to_scene(p, p.joints, size), conf]
        for k, i in enumerate((19, 20)):
            c = p.hand_centre(k)
            flat[i] = c[0] / w, c[1] / h, flat[(15, 16)[k], 2], conf[(L_WR, R_WR)[k]]
            solid[i] = *self._to_scene(p, [[*c, p.joints[(L_WR, R_WR)[k], 2]]], size)[0], conf[(L_WR, R_WR)[k]]
        return flat, solid

    def export(self, size):
        """The bodies as plain lists for the monitor page (gui/web), which poses its own finer mesh with them.
        `bones` and `joints` are in the metres of _to_scene; a picture point is x * unit + w / 2, h / 2 - y * unit."""
        out, flip = [], np.array([1, -1, -1])
        for p in self.shown():
            M, R = p.mesh.bones(p.joints, p.turn)
            M[:, :, 3] = self._to_scene(p, M[:, :, 3], size)
            M[:, :, :3] *= flip[:, None] / p.unit
            out.append({"id": p.id, "outfit": p.outfit, "unit": round(p.unit, 3), "bones": M.ravel().round(5).tolist(),
                        "turns": (R * flip[:, None]).ravel().round(4).tolist(), "firm": firm(p.visible).tolist(),
                        "joints": self._to_scene(p, p.joints, size).round(4).tolist(), "seen": p.visible.tolist(),
                        "hands": [None if h is None else h.round(3).tolist() for h in p.hands]})
        return out

    def scene(self, canvas, size, objects=(), task=(), yaw=-32.0, caption=""):
        """The same bodies in a 3D room seen from `yaw` degrees to the side. size: video frame (w, h)."""
        people = self.shown()
        if self._cam is None or (self._cam.w, self._cam.h) != (canvas.shape[1], canvas.shape[0]):
            self._cam = Camera3D(canvas.shape[1], canvas.shape[0], yaw)
        self._cam.aim(yaw)
        if not people:
            render_scene_3d(canvas, None, [], self._cam, task, caption)
            return
        V, N, C, F, base = [], [], [], [], 0
        for p in people:
            V.append(self._to_scene(p, p.vertices, size)), N.append(p.normals * (1, -1, -1)), F.append(p.mesh.faces + base)
            C.append(p.mesh.color * (.45 + .55 * p.solid[:, None]))  # guessed limbs are darker
            base += len(p.vertices)
        render_scene_3d(canvas, self.landmarks(size)[1], objects, self._cam, task, caption,
                        body=(np.concatenate(V), np.concatenate(N), np.concatenate(C), np.concatenate(F)))


assert NJ == len(MP33) and L_TOE == 17
