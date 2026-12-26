"""
Images and joint labels to train our YOLO26 for people and joints (train/train_yolo_pose.py).

    python train/build_pose_dataset.py --out runs/pose_data --holdout wa_1 wa_4 \\
        --video clip.mp4:3 --video dataset/nasa_iss/talk.mp4:8 --renders runs/crew_train:12 --synthetic 3000

Nobody has labelled footage of floating or spacesuited crews, so there are three
teachers:

  video       every n-th frame, labelled by Apple Vision looking at it 13 ways
              (shrunk, turned) and keeping only joints that several views agree
              on. Our YOLO26 so far has a say in where they are. A joint with
              little support is marked unsure, a frame with a doubtful person
              is dropped. macOS only.
  renders     takes of blender/render_dataset.py, every n-th frame. Joints are exact.
  synthetic   our own 3D body (pipeline/body3d.py) in sampled poses, any roll,
              often cut off by the frame, over training frames that show
              nobody. Its joints are exact. Four in ten stand at a payload rack:
              seen from above, facing the camera, a case before the legs or a
              box in the hands. Three in ten fill the frame, from any side.

Clips named in --holdout and takes named in --hold-takes go to the `val` split. Labels are one line per person: 0, box centre and
size, then the 17 COCO joints as x, y (relative to the image) and 0 absent, 1 hidden, 2 visible or
3 unsure, which training leaves out: silence there would teach the network the teacher's blind spots.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import vision_pose  # noqa: E402
from pipeline.body3d import BONES, mesh, render_mesh  # noqa: E402
from pipeline.body_view import MP33  # noqa: E402
from pipeline.takes import camera_dir  # noqa: E402
from pipeline.yolo_pose import YoloPose  # noqa: E402
from train.train_body_lifter import rot, sample_poses  # noqa: E402

VIEWS = ((1.4, 0), (1.4, -30), (1.4, 30), *vision_pose.SIDEWAYS_VIEWS, (2.4, 0), (1.4, -135), (1.4, 135))      # and the plain frame


def flags(p, votes):
    """0 absent, 2 visible or 3 unsure for joints fused from `votes` views (vision_pose.fuse). The limits come from the
    frames of dataset/body_benchmark.json. Of the joints with a third of the possible support 97% were right for arms and
    18 of 19 for spacesuit hips; with a fifth it was 33 of 43 hips. Nearly unsupported joints were out of sight, 219 to 10."""
    support = p[:, 2] * votes
    return np.where((p[:, 2] >= .35) & (support >= 1.5), 2, np.where(support >= .25, 3, 0))


def settle(p, second):
    """Apple's joints p (17x3 with flags) after a second opinion: `second` are the people our YOLO26 fused from its views.
    Its places are the more exact ones and count where the two agree; where they do not, the joint is unsure. On the
    suits of dataset/body_benchmark.json that taught 241 joints instead of 207, as many of them right (86%, before 85%)."""
    q = next((q for q, _ in second if vision_pose.same_person(p, q)), None)
    if q is None:
        return p
    near = np.linalg.norm(p[:, :2] - q[:, :2], axis=1) < .08 * vision_pose.body_size(p)
    seen = np.where(p[:, 2] == 2, near & (q[:, 2] >= .25), q[:, 2] >= .6)
    absent = (p[:, 2] == 0) & (q[:, 2] < .25)
    return np.c_[np.where(seen[:, None], q[:, :2], p[:, :2]), np.where(seen, 2, np.where(absent, 0, 3))] * ~absent[:, None]


def write(out, split, name, bgr, people):
    """One image and its label file. people: 17x3 rows of pixel x, y and 0 to 3 (see above)."""
    h, w = bgr.shape[:2]
    rows = []
    for p in people:
        p = p.copy()
        p[(p[:, 0] < 0) | (p[:, 1] < 0) | (p[:, 0] >= w) | (p[:, 1] >= h)] = 0
        on = (p[:, 2] == 1) | (p[:, 2] == 2)
        lo, hi = p[on, :2].min(0), p[on, :2].max(0)
        pad = .12 * max(*(hi - lo), 1)                     # joints lie inside the body: grow to its outline
        lo, hi = np.maximum(lo - pad, 0), np.minimum(hi + pad, (w, h))
        box = [*((lo + hi) / 2 / (w, h)), *((hi - lo) / (w, h))]
        rows.append(" ".join(["0"] + [f"{v:.5f}" for v in box] + [f"{x / w:.5f} {y / h:.5f} {int(v)}" for x, y, v in p]))
    for kind in ("images", "labels"):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(rows))


def from_video(path, stride, out, split):
    eyes, own, cap = vision_pose.VisionPose(), YoloPose(), cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    kept = empty = doubtful = i = 0
    name = path.stem.replace(" ", "_")
    while cap.grab():
        i += 1
        if i % stride:
            continue
        bgr = cap.retrieve()[1]
        k = 960 / max(bgr.shape[:2])
        if k < 1:
            bgr = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        people = []
        found = vision_pose.fuse([eyes.look(bgr)] + eyes.looks(bgr, VIEWS))
        for p, votes in found:
            flag = flags(p, votes)
            if votes >= 4 and (flag[5:] == 2).sum() >= 4:
                people.append(np.where(flag[:, None], np.c_[p[:, :2], flag], 0))
        weak = sum(votes >= 2 for _, votes in found) - len(people)
        if weak > 0:
            doubtful += 1
        elif people:
            second = vision_pose.fuse([own.look(bgr)] + own.looks(bgr, VIEWS[:3]))
            write(out, split, f"{name}_{i:05d}", bgr, [settle(p, second) for p in people])
            kept += 1
        elif not found and not len(own.model.predict(bgr, conf=.05, verbose=False, device=own.device)[0].boxes):      # a second opinion: hands and faces alone are nobody to Vision
            empty += 1
            if split == "train":
                cv2.imwrite(str(out / "empty" / f"{name}_{i:05d}.jpg"), bgr)
    print(f"{path.name}: {kept} labelled, {empty} empty, {doubtful} doubtful frames dropped ({split})", flush=True)


def from_renders(folder, stride, out, held=()):
    """`held`: numbers of the takes that go to the validation split."""
    made = 0
    for take in sorted(folder.glob("take_*/meta.json")):   # written last, so the take is complete
        meta = json.loads(take.read_text())
        if not meta["frames_written"]:
            continue
        if "held" not in meta:
            raise SystemExit(f"{take.parent} comes from an older generator, whose joints do not match its pictures")
        for camera in meta["cameras"]:
            cam_dir = camera_dir(take.parent, camera)
            poses = np.load(cam_dir / "pose_2d.npy").reshape(-1, 33, 4)[:, MP33[:17]]
            for i in range(0, len(poses), stride):
                bgr = cv2.imread(str(cam_dir / "frames" / f"{i:05d}.png"))
                p = np.c_[poses[i, :, :2] * bgr.shape[1::-1], 1. + (poses[i, :, 3] > .5)]
                inside = (p[:, :2] >= 0).all(1) & (p[:, :2] < bgr.shape[1::-1]).all(1)
                if (inside & (p[:, 2] == 2))[5:].sum() >= 4:
                    split = "val" if meta["index"] in held else "train"
                    write(out, split, f"render-{folder.name}-{take.parent.name}-{camera}_{i:05d}", bgr, [p])
                    made += 1
    print(f"{folder}: {made} rendered frames", flush=True)


def paint(rng, m, suit):
    """Per-vertex BGR for a made-up person: skin, shirt, sleeves and trousers, or a white, grey or orange suit."""
    bone = np.array(BONES)[m.bone_ix[:, 0]]                # the strongest comes first
    if suit:
        return m.color * rng.choice([(1, 1, 1), (.8, .8, .8), (.35, .6, 1.05)], p=[.6, .25, .15]) * rng.uniform(.8, 1.9)
    skin = np.array([(150, 180, 225), (110, 145, 200), (70, 95, 150), (45, 60, 95)])[rng.integers(4)] * rng.uniform(.8, 1.1)
    shirt, legs = rng.uniform(15, 235, 3), rng.uniform(15, 200, 3)
    if rng.random() < .3:
        legs = shirt                                       # flight suit
    colour = np.tile(shirt, (len(bone), 1))
    colour[np.isin(bone, ("l_thigh", "l_shin", "r_thigh", "r_shin", "pelvis"))] = legs
    bare = ("head", "l_hand", "r_hand") + (("l_farm", "r_farm") if rng.random() < .6 else ())
    colour[np.isin(bone, bare)] = skin
    return colour


def covered(uv, depth, faces, joints, joint_depth):
    """Joints behind another part of the person's own body: some triangle of the skin drawn over them is over 20 cm
    nearer to the camera, or 30 cm for shoulders and hips, which lie deep in the trunk."""
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    a, b, c = (uv[faces[:, k]] - joints[:, None] for k in range(3))        # corners seen from each joint: joints x faces x 2
    share = np.stack([cross(b, c), cross(c, a), cross(a, b)], -1)
    whole = share.sum(-1)
    share = share / np.where(whole == 0, np.inf, whole)[..., None]
    over = (share >= 0).all(-1) & (whole != 0)
    gap = np.where(np.isin(np.arange(len(joints)), (5, 6, 11, 12)), .3, .2)
    return (over & ((share * depth[faces]).sum(-1) < (joint_depth - gap)[:, None])).any(1)


CASES = ((235, 235, 235), (150, 150, 150), (60, 60, 60), (40, 40, 190), (40, 190, 230), (170, 90, 30))       # BGR


def synthetic(n, out, seed=0):
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    empties = sorted((out / "empty").glob("*.jpg"))
    if not empties:
        raise SystemExit("no person-free training frames to use as backgrounds: label some videos first")
    W, H = 640, 384
    load = lambda: cv2.resize(cv2.imread(str(empties[rng.integers(len(empties))])), (W, H))
    poses = sample_poses(n, gen, "cpu")
    N, U = lambda s: torch.randn(n, generator=gen) * s, lambda: torch.rand(n, generator=gen)
    kind = U()
    at_rack, close = kind < .4, kind > .7
    roll, pitch, yaw = torch.where(U() < .6, N(25), 360 * U()), torch.where(U() < .85, N(25).clamp(-75, 75), 180 * U() - 90), 360 * U()
    cam = rot("z", roll) @ rot("x", torch.where(at_rack, (40 + N(18)).clamp(0, 80), pitch)) @ rot("y", torch.where(at_rack, N(35), yaw))
    poses = (cam[:, None] @ (poses - poses[:, [5, 6]].mean(1, keepdim=True))[..., None])[..., 0].numpy().astype(float)
    made = 0
    for i, j in enumerate(poses):
        suit = rng.random() < .55
        m = mesh("suit" if suit else "crew")
        v, normal = m.pose(j)
        room, far = (.2, 2) if close[i] else (.35, 5)      # the camera stays outside the body
        dist = max(.45 if close[i] else .9, room - v[:, 2].min()) * np.exp(rng.random() * np.log(far))
        focal = rng.uniform(.8, 1.3) * W
        shift = np.array([rng.uniform(-.45, .45) * W, rng.uniform(-.3, .55) * H]) * rng.uniform(.3, 1)
        flat = lambda q: q[:, :2] * (focal / (q[:, 2:] + dist)) + (W / 2, H * .42) + shift
        uv, joints = flat(v), flat(j)[:17]
        turn = rng.uniform(0, 2 * np.pi)                   # light from anywhere: turn the normals under a fixed lamp
        c, s = np.cos(turn), np.sin(turn)
        coarse = rng.choice((6, 16, 48))                   # folds and patches, from fine to broad
        cloth = cv2.resize(rng.normal(1, rng.uniform(.03, .2), (H // coarse, W // coarse)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        cloth, colour, lamp = cloth[..., None] * rng.uniform(.6, 1.15), paint(rng, m, suit), np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

        def add(frame, part):
            """Draw the vertices in `part` over the frame."""
            image, alpha = render_mesh(uv, v[:, 2], normal @ lamp, np.c_[colour, part * 1.], m.faces, (W, H))
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0)[..., None]
            return frame * (1 - alpha) + image * cloth * alpha
        frame = add(load().astype(np.float32), np.ones(len(v)))
        inside = (joints >= 0).all(1) & (joints < (W, H)).all(1)
        seen = np.where(inside, 2. - covered(uv, v[:, 2], m.faces, joints, j[:17, 2]), 0)
        if at_rack[i]:                                     # a case before the legs or a box between the hands, arms in front
            hips, wrists = joints[[11, 12]].mean(0), joints[[9, 10]].mean(0)
            down = hips - joints[[5, 6]].mean(0)
            down /= max(np.linalg.norm(down), 1)
            body = focal / dist                            # pixels in a metre
            if rng.random() < .6:
                middle, half = hips + down * body * rng.uniform(.1, .5), body * rng.uniform((.25, .15), (.6, .4))
                middle = middle + down * half[1]
            else:
                middle, half = wrists, body * rng.uniform((.12, .08), (.28, .2))
            across = np.array([-down[1], down[0]])
            corners = [middle + a * half[0] * across + b * half[1] * down for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            case = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.rint(corners).astype(np.int32), 1) > 0
            frame[case] = load()[case] if rng.random() < .3 else np.array(CASES[rng.integers(len(CASES))]) * rng.uniform(.5, 1.1)
            frame = add(frame, m.holds)
            x, y = np.rint(np.clip(joints, 0, (W - 1, H - 1))).astype(int).T
            seen[inside & case[y, x] & ~np.isin(np.arange(17), (7, 8, 9, 10))] = 1
        for _ in range(rng.integers(0, 4)):                # things in front of the body
            w, h = rng.integers(30, 200, 2)
            x, y = rng.integers(0, W - w), rng.integers(0, H - h)
            frame[y:y + h, x:x + w] = load()[y:y + h, x:x + w] if rng.random() < .6 else rng.uniform(10, 240, 3)
            behind = (joints >= (x, y)).all(1) & (joints < (x + w, y + h)).all(1)
            seen[behind & (seen > 0)] = 1
        if (seen[5:] == 2).sum() < (3 if close[i] else 5) or not seen[5:7].any():
            continue
        if rng.random() < .5:
            frame = cv2.GaussianBlur(frame, (0, 0), rng.uniform(.4, 1.6))
        frame = np.clip(frame + rng.normal(0, rng.uniform(0, 9), frame.shape), 0, 255).astype(np.uint8)
        write(out, "train", f"synthetic_{seed}_{i:05d}", frame, [np.c_[joints, seen] * (seen > 0)[:, None]])
        made += 1
    print(f"synthetic: {made} of {n} kept", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video", action="append", default=[], metavar="PATH:EVERY_NTH_FRAME")
    ap.add_argument("--holdout", nargs="*", default=[], help="file stems of clips kept for validation")
    ap.add_argument("--renders", action="append", default=[], metavar="FOLDER:EVERY_NTH_FRAME")
    ap.add_argument("--hold-takes", nargs="*", type=int, default=[], help="numbers of rendered takes kept for validation")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    videos = [(Path(video), int(stride)) for video, stride in (spec.rsplit(":", 1) for spec in a.video)]
    stems = [video.stem for video, _ in videos]
    if a.out.exists() and any(a.out.iterdir()):
        ap.error(f"{a.out} is not empty: a clip could end up in both splits")
    if len(set(stems)) < len(stems) or not set(a.holdout) <= set(stems):
        ap.error("every --video needs its own file name, and every --holdout must be one of them (without .mp4)")
    (a.out / "empty").mkdir(parents=True, exist_ok=True)
    for video, stride in videos:
        from_video(video, stride, a.out, "val" if video.stem in a.holdout else "train")
    for spec in a.renders:
        folder, stride = spec.rsplit(":", 1)
        from_renders(Path(folder), int(stride), a.out, a.hold_takes)
    if a.synthetic:
        synthetic(a.synthetic, a.out, a.seed)
