"""The skeleton-driven 3D body: renderer, lift, view fusion, and its place in the monitor.

What must hold: a joint that was seen stays where it was seen, a guessed joint is
marked as guessed, and nothing here ever reaches the step classifier.
"""
import json
import pickle
import queue
import threading
import time

import cv2
import numpy as np
import pytest

from pipeline import vision_pose
from pipeline.body3d import (L_AN, L_EL, L_HIP, L_KN, L_SH, L_WR, NOSE, R_AN, R_EL, R_HIP, R_KN, R_SH, R_WR, REST, Lifter, body_unit,
                             mesh, render_mesh)
from pipeline import body_view
from pipeline.body_view import HOLD_S, BodyView, trusted
from pipeline.vision_pose import Eyes, body_size, fuse

SIZE = (1280, 720)
BLANK = np.zeros((720, 1280, 3), np.uint8)


def person(x=640, y=330, k=300, yaw=0.0):
    """The rest pose turned by `yaw` degrees, as (17x3 image joints, 19x3 truth), all in pixels."""
    a = np.radians(yaw)
    p = REST @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T * k + (x, y, 0)
    return np.c_[p[:17, :2], np.full(17, .9)], p


class FakeEyes(Eyes):
    """Sees the people in `now`, the way they are or only while they stand upright in the picture it is shown."""
    upright_only = False

    def __init__(self, *people):
        self.now = list(people)

    def look(self, bgr, shrink=None, degrees=0, known=()):
        turn = cv2.getRotationMatrix2D((0, 0), degrees, 1)[:, :2]
        x, y = np.array([turn @ (p[[L_HIP, R_HIP], :2] - p[[L_SH, R_SH], :2]).mean(0) for p in self.now]).reshape(-1, 2).T
        return [p.copy() for p, upright in zip(self.now, y > abs(x)) if upright or not self.upright_only]


def view_of(*people, frames=3, fps=25):
    v = BodyView("crew", eyes=FakeEyes(*people))
    for i in range(frames):
        v.update(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), i / fps)
    return v


# ── renderer ─────────────────────────────────────────────────────────────

def test_renderer_matches_a_brute_force_one():
    rng, (w, h) = np.random.default_rng(3), (48, 32)
    uv = rng.uniform(-8, 56, (90, 2)).astype(np.float32)
    depth, faces = rng.uniform(1, 5, 90), np.arange(90).reshape(30, 3)
    color = np.repeat(rng.uniform(20, 200, (30, 3)), 3, 0)
    normals = np.tile((0., 0., -1.), (90, 1))
    image, alpha = render_mesh(uv, depth, normals, color, faces, (w, h))
    flat = render_mesh(np.array([(0, 0), (99, 0), (0, 99)]), np.ones(3), normals[:3], np.array([(0, 0, 0)] * 3), np.array([[0, 1, 2]]), (4, 4))[0][0, 0]
    unit = render_mesh(np.array([(0, 0), (99, 0), (0, 99)]), np.ones(3), normals[:3], np.array([(1, 1, 1)] * 3), np.array([[0, 1, 2]]), (4, 4))[0][0, 0] - flat
    for y in range(h):
        for x in range(w):
            best, want = np.inf, None
            for f in faces:
                a, b, c = uv[f].astype(float)
                area = np.cross(b - a, c - a)
                if area <= 1e-4:
                    continue
                q = np.array([x + .5, y + .5])
                l1, l2 = np.cross(q - a, c - a) / area, np.cross(b - a, q - a) / area
                if min(l1, l2, 1 - l1 - l2) >= 0:
                    z = depth[f] @ (1 - l1 - l2, l1, l2)
                    if z < best:
                        best, want = z, color[f[0]]
            assert (alpha[y, x] > 0) == (want is not None)
            if want is not None:
                np.testing.assert_allclose(image[y, x], want * unit + flat, atol=.6)


@pytest.mark.parametrize("outfit", ["crew", "suit"])
def test_body_mesh_has_no_holes(outfit):
    f = mesh(outfit).faces
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] % 2 == 0).all()       # an open edge belongs to one face


def test_the_head_turns_with_the_face():
    m = mesh("crew")
    j, a = REST.copy(), np.radians(60)
    ear = REST[[3, 4]].mean(0)
    j[:5] = (REST[:5] - ear) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T + ear
    tip = np.linalg.norm(m.v - REST[NOSE], axis=1).argmin()
    assert np.linalg.norm(m.pose(j)[0][tip] - j[NOSE]) < .03


def test_a_raised_arm_keeps_its_shoulder():
    m, up = mesh("crew"), REST.copy()
    up[L_EL], up[L_WR] = REST[L_SH] + (.02, -.277, 0), REST[L_SH] + (.02, -.525, 0)
    near = np.linalg.norm(m.v - REST[L_SH], axis=1) < .09
    away = lambda v, j: np.linalg.norm(v[near] - j[L_SH], axis=1)
    assert (away(m.pose(up)[0], up) > .5 * away(m.v, REST)).all()


def test_what_is_fully_clear_hides_nothing():
    uv, faces = np.array([(0, 0), (9, 0), (0, 9)] * 2, float), np.arange(6).reshape(2, 3)
    color = np.array([(9, 9, 200, 0)] * 3 + [(9, 200, 9, 1)] * 3, float)
    image, alpha = render_mesh(uv, np.repeat([1., 2.], 3), np.tile((0., 0., -1.), (6, 1)), color, faces, (8, 8))
    assert alpha[2, 2] == 1 and image[2, 2, 1] > image[2, 2, 2]


# ── lift ─────────────────────────────────────────────────────────────────

def test_seen_joints_pass_through_the_lift_and_the_rest_is_filled_in():
    seen, _ = person()
    seen[[L_KN, L_AN, L_WR], 2] = 0
    out = Lifter()(seen[:, :2], seen[:, 2])
    there = seen[:, 2] > 0
    np.testing.assert_allclose(out[:17][there, :2], seen[there, :2], atol=1e-3)
    assert np.isfinite(out).all() and out.shape == (19, 3)
    assert .1 < np.linalg.norm(out[L_WR] - out[L_EL]) / body_unit(out) < .45        # a forearm, not a stretched one
    assert Lifter()(seen[:, :2], np.zeros(17)) is None


@pytest.mark.parametrize("yaw", [-55, 55])
def test_lift_puts_the_turned_away_shoulder_behind(yaw):
    seen, truth = person(yaw=yaw)
    out = Lifter()(seen[:, :2], seen[:, 2])
    assert np.sign(out[L_SH, 2] - out[R_SH, 2]) == np.sign(truth[L_SH, 2] - truth[R_SH, 2])


# ── find and follow ──────────────────────────────────────────────────────

def test_fuse_keeps_what_views_agree_on_and_doubts_the_rest():
    a, _ = person()
    b, c = a.copy(), a.copy()
    c[L_WR, :2] += 200                                    # one view puts the wrist on a cable
    b[L_AN, 2] = c[L_AN, 2] = 0                           # only one view believes in this ankle
    (joints, votes), = fuse([[a], [b], [c]])
    assert votes == 3
    np.testing.assert_allclose(joints[L_WR, :2], a[L_WR, :2], atol=1)
    assert joints[L_AN, 2] < .35 < joints[L_WR, 2] < joints[R_WR, 2]
    joints[L_KN, 2], joints[L_AN, 2] = 0, .9
    assert not trusted(joints)[L_AN]                      # an ankle without a knee is not believed


def test_body_view_follows_a_person_and_lets_go():
    p, _ = person()
    v = view_of(p, frames=2)
    assert not v.shown()                                  # two sightings are not enough to draw someone
    v.update(np.zeros((720, 1280, 3), np.uint8), .08)
    flat, solid = v.landmarks(SIZE)
    np.testing.assert_allclose(flat[11, :2] * SIZE, p[L_SH, :2], atol=2)       # MediaPipe's left shoulder
    assert solid[11, 1] > solid[27, 1]                    # y up: shoulder above ankle
    assert abs(solid[[23, 24], 2].mean()) < .3            # the lead stands where the monitor puts loose boxes
    frame, room = np.zeros((720, 1280, 3), np.uint8), np.zeros((300, 400, 3), np.uint8)
    v.draw(frame)
    v.scene(room, SIZE)
    x, y = p[[L_SH, R_SH, L_HIP], :2].mean(0).astype(int)
    assert frame[y, x].any() and not frame[:, :200].any() and room.std() > 5
    v.eyes.now = []
    v.update(frame, .08 + HOLD_S / 2)
    assert v.shown()                                      # a short gap is bridged
    for ms in range(320, 540, 40):                        # searched 25 times a second and gone for longer than HOLD_S
        v.update(frame, ms / 1000)
    assert not v.shown() and v.landmarks(SIZE) == (None, None)


def test_joints_stay_where_they_are_seen_while_they_move():
    p, _ = person()
    v = view_of(p)
    for i in range(3, 15):
        v.eyes.now[0][:, 0] += 12                          # everybody drifts, and the left hand goes up as well
        v.eyes.now[0][L_WR, 1] -= 14
        v.update(BLANK, i / 25)
    who = v.people[0]
    np.testing.assert_allclose(v.shown()[0].joints[:17, :2], who.flat.x * who.width, atol=.01)              # the 3D smoothing moves none
    assert np.linalg.norm(who.flat.x * who.width - v.eyes.now[0][:, :2], axis=1).max() < 19                 # under one frame behind


@pytest.mark.parametrize("network_too", [True, False])
@pytest.mark.parametrize("degrees", [90, 180, -90])
def test_someone_sideways_or_upside_down_is_found(degrees, network_too, monkeypatch):
    """A detector that knows upright people only has to get the frame turned the right way."""
    p, a = person()[0], np.radians(degrees)
    p[:, :2] = (p[:, :2] - (640, 360)) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) * .8 + (640, 360)
    v = view_of()
    v.eyes.now, v.helper = [p], FakeEyes(p)
    v.eyes.upright_only, v.helper.upright_only = True, network_too
    for i in range(3, 12):
        v.update(BLANK, i / 25)
    np.testing.assert_allclose(v.shown()[0].joints[5:17, :2], p[5:, :2], atol=2)
    v.helper.now = []
    monkeypatch.setattr(vision_pose, "SIDEWAYS_VIEWS", ())                 # from now on the views follow the body
    for i in range(12, 30):
        v.update(BLANK, i / 25)
    assert v.shown()


def test_nobody_gets_two_bodies():
    p, _ = person()
    v = view_of(p)
    v.eyes.now = [p, p + (.1 * body_size(p), 0, 0)]
    for i in range(3, 20):
        v.update(BLANK, i / 25)
    assert len(v.shown()) == 1


def test_a_weak_neighbour_is_searched_for():
    """The plain view shows one of two people who are close together. The other needs the shrunk views in every frame."""
    a, b = person(x=580)[0], person(x=700)[0]
    v = view_of(a, b)
    v.eyes.look = lambda bgr, shrink=None, degrees=0, known=(): [a.copy()] + [b.copy()] * (shrink is not None)
    for i in range(3, 60):
        v.update(BLANK, i / 8)                             # as slow as a busy machine
        assert len(v.shown()) == 2


def test_the_search_is_told_where_somebody_was():
    p, _ = person()
    v = view_of(p)
    v.eyes.look = lambda bgr, shrink=None, degrees=0, known=(): [p.copy() for b in known if (b[:2] < p[5:, :2]).all() and (b[2:] > p[5:, :2]).all()]
    for i in range(3, 40):
        v.update(BLANK, i / 25)
    assert v.shown()


def test_whoever_looks_alone_looks_twice():
    p, _ = person()
    for again in (True, False):
        v = view_of()
        v.eyes.look = lambda bgr, shrink=None, degrees=0, known=(): [p.copy()] * (again or shrink is None)
        for i in range(3, 25):
            v.update(BLANK, i / 25)
        assert bool(v.shown()) == again


def test_a_new_body_needs_our_networks_consent_but_a_followed_one_does_not():
    p, _ = person()
    for apple, ours, before, shown in ((1, 1, 0, 1), (1, 0, 0, 0), (0, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1), (0, 0, 1, 0)):
        v = view_of(*[p] * before)
        v.eyes.now, v.helper = [p] * apple, FakeEyes(*[p] * ours)
        for i in range(3, 25):
            v.update(BLANK, i / 25)
        assert len(v.shown()) == shown, (apple, ours, before)
    headless = np.r_[np.zeros((5, 3)), p[5:]]             # what our network makes of large hands
    for apple, helper in (((), FakeEyes(headless)), ((headless,), None), ((headless,), FakeEyes(headless))):
        v = view_of()
        v.eyes.now, v.helper = list(apple), helper
        for i in range(3, 25):
            v.update(BLANK, i / 25)
        assert bool(v.shown()) == bool(apple and helper)                  # both together are believed
    near = p + (.12 * body_size(p), 0, 0)
    for apple, first, second in (((p,), [], [near]), ((), [p], [headless]), ((), [headless], [p])):         # not the same place; a head only once
        v = view_of()
        v.eyes.now, v.helper = list(apple), FakeEyes()
        v.helper.look = lambda bgr, shrink=None, degrees=0, known=(): [q.copy() for q in (first if shrink is None else second)]
        for i in range(3, 25):
            v.update(BLANK, i / 25)
        assert not v.shown()


def test_an_accidental_agreement_is_not_enough():
    p, _ = person()
    v = view_of()
    v.eyes.now, v.helper = [p], FakeEyes(p)
    for i in range(3, 25):
        v.update(BLANK, i / 25)
        v.helper.now = []                                 # they agreed in one frame, and never again
        assert not v.shown()
    v = view_of(p)
    v.helper = FakeEyes(p)
    for i in range(3, 40):
        v.update(BLANK, i / 5)
        assert v.shown()                                  # confirmed again every second
    v.helper.now = []
    for i in range(40, 40 + int(5 * (body_view.CHECK_S + body_view.DOUBT_S))):
        v.update(BLANK, i / 5)
    assert not v.shown()                                  # Apple Vision alone goes on seeing a ghost


def test_one_person_seen_twice_does_not_hide_a_loss():
    a, b = person(x=300)[0], person(x=900)[0]
    v = view_of(a, b)
    v.eyes.now, looked = [a, a + (.12 * body_size(a), 0, 0)], []
    v.eyes.looks = lambda bgr, views: looked.append(views) or [[a]]
    v.update(BLANK, 4 / 25)
    assert looked


def test_a_search_too_slow_to_be_shown_is_reported(caplog):
    v = view_of(person()[0])
    v.feed(BLANK, 1.0)
    v.now = 1.0 + 2 * body_view.STALE_S                   # a camera went on meanwhile
    v.finish()
    assert not v.shown() and "longer than" in caplog.text


def test_a_missing_person_finder_is_not_downloaded(monkeypatch, tmp_path):
    from pipeline import crop_pose
    monkeypatch.setattr(crop_pose, "MODELS", tmp_path)
    with pytest.raises(FileNotFoundError):
        crop_pose.PersonFinder("cpu")


def test_the_body_is_gone_while_no_shoulder_is_seen():
    v = view_of(person()[0])
    v.eyes.now[0][:L_HIP, 2], v.eyes.hand = 0, lambda *a: np.ones((21, 3))
    for i in range(3, 20):
        v.eyes.now[0][:, 0] += 5
        v.update(BLANK, i / 25)
    assert not v.shown() and v.people                     # hips and legs are still followed
    assert v.people[0].hands == [None, None]              # so no old fingers when a shoulder comes back


def test_a_joint_outside_the_picture_is_not_seen():
    p, _ = person(y=600)
    assert (p[[L_KN, R_KN], 1] > 720).all()
    eyes = Eyes()
    eyes._detect = lambda bgr, known: [p.copy()]
    out = eyes.look(BLANK)[0]
    assert not out[[L_KN, R_KN]].any() and out[L_SH, 2] > 0


def test_two_people_keep_their_places_hands_and_clothes():
    """They come in changing order and are the same size within a pixel. One wears white, the other blue."""
    (a, _), (b, _), rng = person(x=400), person(x=900), np.random.default_rng(0)
    frame = np.full((720, 1280, 3), 90, np.uint8)
    for p, sleeve in ((a, (225, 225, 225)), (b, (200, 60, 30))):
        for s, e, w in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)):
            cv2.polylines(frame, [p[[s, e, w], :2].astype(np.int32)], False, sleeve, 40)
    v = BodyView(eyes=FakeEyes())
    v.eyes.hand = lambda bgr, elbow, wrist, other, size: np.r_[[wrist], np.c_[wrist[:2] + rng.normal(0, 9, (20, 2)), np.ones(20)]]
    lead = []
    for i in range(40):
        people = [p + rng.normal(0, 1, (17, 1)) * (1, 1, 0) for p in (a, b)]
        v.eyes.now = people[::1 if i % 2 else -1]
        v.update(frame, i / 25)
        lead += [round(s.joints[L_SH, 0] / 500) for s in v.shown()[:1]]
    assert len(v.shown()) == 2 and len(set(lead)) == 1
    for s in v.shown():
        p, clothes = (a, "suit") if s.joints[L_SH, 0] < 650 else (b, "crew")
        assert s.outfit == clothes
        for hand, wrist in zip(s.hands, (L_WR, R_WR)):
            assert np.linalg.norm(hand[0, :2] - p[wrist, :2]) < 8


def test_neighbours_are_not_mixed_up():
    v = view_of(person(x=560)[0], person(x=700)[0])
    first = {id(q): q.xy[L_SH, 0] for q in v.people}
    for i in range(3, 9):
        v.eyes.now.reverse()
        v.update(BLANK, i / 25)
        assert len(first) == 2 and {id(q): q.xy[L_SH, 0] for q in v.people} == first


def test_a_hand_goes_with_its_wrist_until_it_is_read_again():
    v = view_of(person()[0])
    v.eyes.hand = lambda bgr, elbow, wrist, other, size: np.r_[[wrist], np.c_[np.full((20, 2), wrist[:2] + 20), np.ones(20)]]
    for i in range(3, 12):
        v.eyes.now[0][:, 0] += 12
        v.update(BLANK, i / 25)
        for hand, wrist in zip(v.shown()[0].hands if i > 5 else (), (L_WR, R_WR)):
            np.testing.assert_allclose(hand[0, :2], v.shown()[0].joints[wrist, :2], atol=.5)


def test_a_slow_video_shows_bodies_too():
    p, _ = person()
    v = view_of(p, frames=4, fps=1)
    assert v.shown()[0].visible[5:].all()
    v.eyes.now[0][L_WR, 2] = 0
    v.update(np.zeros((720, 1280, 3), np.uint8), 4)
    assert not v.shown()[0].visible[L_WR]                 # a second old is not "seen"


def test_a_body_from_long_ago_is_not_drawn():
    v = view_of(person()[0])
    v.now += .5
    assert v.shown()
    v.now += 1
    assert not v.shown() and v.landmarks(SIZE) == (None, None)


def test_legs_alone_are_nobody():
    p, _ = person()
    p[:L_KN, 2] = 0
    assert not view_of(p).people


def test_guessed_joints_are_marked_and_not_drawn():
    p, _ = person()
    p[L_WR, 2] = 0
    p[R_AN, :2] = p[R_WR, :2] + 3                         # a hidden leg "found" on the hand
    p[R_HIP, :2] = p[R_WR, :2] + (40, 40)                 # and a hip dragged toward it
    v = view_of(p)
    flat, _ = v.landmarks(SIZE)
    assert flat[15, 3] < .1 and flat[28, 3] < .1 and flat[24, 3] < .1 and flat[[16, 23], 3].min() > .9
    np.testing.assert_allclose(flat[16, :2] * SIZE, p[R_WR, :2], atol=2)
    drawn = painted(v)
    assert drawn(R_WR) and not drawn(L_WR)

    v = view_of(person()[0])
    v.eyes.now[0][np.r_[:5, L_HIP:17], 2] = 0            # only shoulders and arms are left in view: no face, nothing below the chest
    for i in range(3, 20):
        v.update(BLANK, i / 25)
    drawn = painted(v)
    assert drawn(L_WR) and drawn(R_SH) and not (drawn(NOSE) or drawn(L_HIP) or drawn(R_HIP))


def test_guessed_limbs_are_dark_in_the_room(monkeypatch):
    p, got = person()[0], []
    p[L_WR, 2] = 0
    v = view_of(p)
    monkeypatch.setattr(body_view, "render_scene_3d", lambda *a, body: got.append(body[2]))
    v.scene(np.zeros((300, 400, 3), np.uint8), SIZE)
    shown = v.shown()[0]
    share = lambda j: (got[0] / shown.mesh.color).mean(1)[np.linalg.norm(shown.vertices - shown.joints[j], axis=1) < .06 * shown.unit]
    assert share(L_WR).max() < .5 and share(R_WR).min() > .95


def test_a_box_in_the_hands_stays_in_view():
    """The detector sees it, so the trunk cannot be in front of it. The hand that holds it can."""
    p, _ = person()
    v = view_of(p)
    x, y = v.shown()[0].joints[[L_SH, R_SH, L_HIP, R_HIP], :2].mean(0)
    wrist = v.shown()[0].joints[R_WR, :2]
    chest, hand = (x - 40, y - 40, x + 40, y + 40), (*wrist - 40, *wrist + 40)
    video = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    bare, held = video.copy(), video.copy()
    v.draw(bare)
    v.draw(held, [chest, hand])
    inside = np.s_[int(y) - 28:int(y) + 28, int(x) - 28:int(x) + 28]
    assert (bare[inside] != video[inside]).any(-1).mean() > .9
    np.testing.assert_array_equal(held[inside], video[inside])
    at = np.s_[int(wrist[1]) - 6:int(wrist[1]) + 6, int(wrist[0]) - 6:int(wrist[0]) + 6]
    assert (held[at] != video[at]).any(-1).mean() > .9


def painted(v):
    """Is there body where a joint of the lead person is drawn? (A guessed joint is not where its label was.)"""
    frame, q = np.zeros((720, 1280, 3), np.uint8), v.shown()[0].joints[:, :2].astype(int)
    v.draw(frame)
    return lambda j: frame[q[j, 1] - 8:q[j, 1] + 8, q[j, 0] - 8:q[j, 0] + 8].any()


def test_a_wrist_nobody_saw_holds_no_box():
    from pipeline.pose_viz import place_objects
    p, _ = person()
    x, y = p[L_WR, :2]
    box = {"label": "red_box", "box": (x - 30, y - 30, x + 30, y + 30)}
    held = lambda v: place_objects(*v.landmarks(SIZE), [box], SIZE)[0]["hand"]
    assert held(view_of(p)) == 15
    p[L_WR, 2] = 0
    assert held(view_of(p)) is None


def test_the_room_stays_upright_with_someone_far_away():
    v = view_of(person(x=500)[0], person(x=1100, k=90)[0])
    assert len(v.shown()) == 2
    room = np.zeros((300, 400, 3), np.uint8)
    for _ in range(3):
        v.scene(room, SIZE)
    (head, foot), depth = v._cam.project(v.landmarks(SIZE)[1][[0, 27], :3])
    assert head[1] < foot[1] and depth.min() > 1


def test_a_scene_cut_forgets_everyone():
    v = view_of(person()[0], frames=6)
    v.helper = FakeEyes()                                 # Vision sees the same body in a wall of the new shot, our network does not
    v.update(np.full((720, 1280, 3), 90, np.uint8), .24)
    assert not v.people


def test_restarted_video_starts_over():
    p, _ = person()
    v = view_of(p, frames=6)
    v.update(np.zeros((720, 1280, 3), np.uint8), 0.0)
    assert not v.shown() and v.people[0].hits == 1


def rendered():
    """A picture of our own body in the pose of person()."""
    m = mesh("crew")
    v, n = m.pose(person()[1])
    image, alpha = render_mesh(v[:, :2], v[:, 2], n, m.color, m.faces, SIZE)
    return np.where(alpha[..., None] > 0, image, 120).clip(0, 255).astype(np.uint8)


@pytest.mark.skipif(not vision_pose.AVAILABLE, reason="needs Apple Vision")
def test_apple_vision_finds_our_own_rendered_body():
    (p, _), frame, eyes = person(), rendered(), vision_pose.VisionPose()
    (joints, votes), = vision_pose.fuse([eyes.look(frame)] + eyes.looks(frame, [(1.4, 0), (1.4, -30), (1.4, 30)]))
    assert votes == 4
    mirrored = p[[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]       # a doll without a face may be read as facing away
    off = min((np.linalg.norm(joints[5:, :2] - q[5:, :2], axis=1) for q in (p, mirrored)), key=np.median)
    assert (off < .1 * vision_pose.body_size(p)).sum() >= 10


def test_crop_network_reads_a_peak_to_sub_cell_precision():
    from pipeline.crop_pose import CROP, HEAT, PoseNet, peaks
    import torch
    heat, (yy, xx) = np.zeros((1, 17, HEAT, HEAT), np.float32), np.mgrid[:HEAT, :HEAT]
    heat[0, 3] = np.exp(-((xx + .5 - 20.9) ** 2 + (yy + .5 - 41.1) ** 2) / 6.5)
    np.testing.assert_allclose(peaks(heat)[0, 3, :2], np.array([20.9, 41.1]) * CROP / HEAT, atol=1)
    assert PoseNet().eval()(torch.zeros(1, 3, CROP, CROP)).shape == (1, 17, HEAT, HEAT)


def test_crop_network_gets_rgb_and_answers_in_frame_pixels():
    from pipeline.crop_pose import CropPose
    import torch
    eyes, frame = CropPose.__new__(CropPose), BLANK.copy()
    cv2.circle(frame, (700, 300), 12, (0, 0, 255), -1)
    cv2.circle(frame, (600, 500), 12, (255, 0, 0), -1)
    eyes.device, eyes.net = "cpu", lambda x: torch.nn.functional.avg_pool2d(x, 4)[:, [0] * 9 + [2] * 8]             # joints on the red and on the blue spot
    a, head, b = (500, 200, 800, 700), (620, 210, 760, 330), (580, 270, 900, 800)
    for found, known in (((a, head), ()), ((), (a,)), ((a, b), ()), ((a,), (b,))):         # their head again; lost; two boxes on one person
        eyes.finder = lambda bgr, conf: np.array(found, np.float32).reshape(-1, 4)
        joints, = eyes.look(frame, known=[np.array(k, float) for k in known])
        np.testing.assert_allclose(joints[:, :2], [(700, 300)] * 9 + [(600, 500)] * 8, atol=3)


def test_the_scorer_counts_misses_errors_and_surplus():
    from tools.score_body import compare
    s, = view_of(person()[0]).shown()
    p = np.c_[s.joints[:17, :2], np.full(17, 2.)]
    label = {"kind": s.outfit, "persons": [{"box": [*p[:, :2].min(0), *p[:, :2].max(0)], "joints": p.tolist()}],
             "hands": [{"centre": s.hand_centre(k), "size": 60} for k in (0, 1)]}
    count = lambda *bodies: [compare(bodies, label)[k] for k in ("found", "extra", "right", "wrong", "hands_found", "hands_right", "dressed_right")]
    assert count(s) == [1, 0, 12, 0, 2, 2, 1]
    assert count(s, s)[:2] == [1, 1]
    assert count()[:5] == [0, 0, 0, 0, 0] and compare((), label)["joints"] == 12
    p[L_WR, 0] += .11 * np.ptp(p[:, 1])                    # the label moves away from one wrist
    label["persons"][0]["joints"] = p.tolist()
    assert count(s)[2:4] == [11, 1]
    assert compare((s,), {"kind": "none", "persons": []}) == {"empty": 1, "ghost_frames": 1}
    assert "dressed" not in compare((s,), {**label, "kind": "hands"})


def test_training_never_shows_a_guess_as_seen():
    from train.build_pose_dataset import covered, flags
    from train.train_pose import target
    import torch
    skin, depth = np.array([[0., 0], [900, 0], [0, 900]]), np.array([1., 1, 2])           # one large triangle, sloping away
    for faces in ([[0, 1, 2]], [[0, 2, 1]]):
        behind, under, before, beside, deep = covered(skin, depth, np.array(faces), np.array([[300., 10], [300, 10], [300, 10], [800, 800], [10, 800]]),
                                                      np.array([1.5, 1.1, .5, 1.5, 2.]))
        assert behind and not (under or before or beside or deep)
    p = torch.tensor([[[5., 5, 2], [5, 5, 1], [5, 5, 0]]])
    assert (target(p).amax((-1, -2)) > .5).tolist() == [[True, False, False]]
    one_view, two_views, none = .95 / 5, 1.8 / 5, .01      # vision_pose.fuse shares support among the views, here five
    assert flags(np.c_[np.zeros((3, 2)), [one_view, two_views, none]], 5).tolist() == [3, 2, 0]
    assert flags(np.array([[0, 0, .95]]), 1) == 3


def test_a_slow_machine_keeps_a_person_through_two_missed_searches():
    """Four searches a second, as beside other work: one blind search must not make the body vanish."""
    p = person()[0]
    v = view_of(p, frames=4, fps=4)
    v.eyes.now = []
    frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    for i, there in ((4, True), (5, True), (6, False)):
        v.update(frame, i / 4)
        assert bool(v.shown()) == there


# ── in the monitor ───────────────────────────────────────────────────────

@pytest.fixture
def monitor(tiny_lstm_ckpt, monkeypatch):
    from pipeline.har_pipeline import HARPipeline
    ckpt, made = tiny_lstm_ckpt("body.pt", feature_dim=143, feature_layout="pose132+obj11", sample_every=3, rack_normalized=True), []

    def make(viz_3d, eyes=None):
        monkeypatch.setattr("pipeline.crop_pose.CropPose", lambda: eyes)
        monkeypatch.setattr(vision_pose, "VisionPose", lambda: eyes)
        monkeypatch.setattr(vision_pose, "AVAILABLE", True)
        made.append(HARPipeline(lstm_path=str(ckpt), headless=True, enable_voice=False, enable_recording=False, use_threaded=False, viz_3d=viz_3d))
        return made[-1]
    yield make
    for p in made:
        p.close()


def frames(n):
    rng = np.random.default_rng(1)
    return [rng.integers(0, 255, (SIZE[1], SIZE[0], 3), np.uint8) for _ in range(n)]


def test_the_body_never_changes_what_the_classifier_sees(monitor):
    """Same frames, same features, and the same pose for carry verification, with and without the 3D body."""
    seen, shot = [], rendered()
    for mode in ("blazepose", "body"):
        p, rows = monitor(mode, FakeEyes(person()[0])), []
        ingest = p._ingest
        p._ingest = lambda feats, *a: rows.append(np.r_[feats, np.ravel(p._observed_pose)]) or ingest(feats, *a)
        for i in range(4):
            p.process_frame(shot.copy(), annotate=True, timestamp=i / 25)
        assert (p.body_view is not None) == (mode == "body")
        seen.append(rows)
    assert len(seen[0]) == 4 and np.any(p._observed_pose)  # MediaPipe did find the body in the picture
    np.testing.assert_array_equal(seen[0], seen[1])


@pytest.mark.parametrize("part", ["__init__", "_advance", "draw", "scene"])
def test_monitor_survives_a_failing_3d_body(monitor, caplog, monkeypatch, part):
    def broken(*args):
        raise pickle.UnpicklingError("camera model gone")  # what torch says to a Git LFS pointer file
    monkeypatch.setattr(BodyView, part, broken)
    p = monitor("body", FakeEyes(person()[0]))
    for i, f in enumerate(frames(2)):
        vis = p.process_frame(f, annotate=True, timestamp=i / 25)["vis"]
    assert vis.shape[0] == SIZE[1] and p.body_view is None and "camera model gone" in caplog.text


def test_a_live_camera_never_waits_for_the_body(monitor, monkeypatch):
    """A search that hangs must not hold up the frames the evidence is made of."""
    p, search_may_end, shots = monitor("body", FakeEyes()), threading.Event(), frames(6)
    monkeypatch.setattr(BodyView, "_advance", lambda *a: search_may_end.wait(60) and ())
    ended_early = []

    class Camera:
        isOpened, set, release = lambda self: True, lambda self, *a: True, lambda self: None

        def read(self):
            if shots:
                return True, shots.pop()
            ended_early.append(search_may_end.is_set())
            search_may_end.set()
            return False, None
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: Camera())
    p.source, p.gui_queue = 0, queue.Queue()
    start = time.monotonic()
    p.run()
    assert ended_early == [False] and time.monotonic() - start < 50
    assert sum(kind == "frame" for kind, _ in p.gui_queue.queue) == 6


def test_the_web_monitor_records_every_frame_and_shows_the_body(monitor, monkeypatch):
    """The page's picture comes from the player, the body from the analysis; neither waits for the other."""
    from gui.monitor import Monitor
    p, shot, sent, recorded = monitor("body", FakeEyes(person()[0])), rendered(), [], []

    class Film:
        i = 0
        isOpened, release, set, get = lambda self: True, lambda self: None, lambda self, *a: True, lambda self, what: 25.0

        def read(self):
            self.i += 1
            return self.i <= 30, shot.copy()

    class Recorder:
        write, release = lambda self, f: recorded.append(f.shape), lambda self: recorded.append("closed")
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: Film())
    page = Monitor(port=0)
    monkeypatch.setattr(page, "_send", lambda kind, payload: sent.append((kind, payload)))
    p.source, p.monitor, p.gui_queue, p.video_writer = "clip.mp4", page, page, Recorder()
    try:
        p.run()
    finally:
        page.close()
    assert recorded == [(SIZE[1], SIZE[0], 3)] * 30 + ["closed"]
    states = [json.loads(payload) for kind, payload in sent if kind == 2]
    assert sum(kind == 1 for kind, _ in sent) == 30 and 0 < len(states)
    body = next(s["people"][0] for s in reversed(states) if s.get("people"))
    assert len(body["bones"]) == 24 * 12 and len(body["turns"]) == 24 * 9 and len(body["firm"]) == 24 and len(body["joints"]) == 19
