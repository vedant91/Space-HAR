"""
How right is the live 3D body? Follows real clips and compares what it shows with
the frames labelled in dataset/body_benchmark.json.

    python tools/score_body.py --clips FOLDER            # the five generated spacesuit clips are not in the repository
    python tools/score_body.py --lead 100000             # follow every clip from its first frame, as the monitor does
    python tools/score_body.py --network                 # without Apple Vision, as on Linux and Windows

A joint is right when it lies within a tenth of the person's size (the longer side
of their box) from its label. Everyone who is missed counts with all joints wrong.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.body_view import BodyView  # noqa: E402
from pipeline.body3d import L_SH, L_WR  # noqa: E402
from pipeline.crop_pose import WEIGHTS, CropPose  # noqa: E402
from tools.body3d_video import fit  # noqa: E402

BODY = np.arange(17) >= L_SH                               # faces are not scored: a visor hides them


def compare(shown, label):
    """Counts for one labelled frame. shown: body_view.Shown bodies."""
    n, people = Counter(), label["persons"]
    if label["kind"] == "none":
        return Counter(empty=1, ghost_frames=bool(shown))
    bodies = [(b.joints[:17, :2], b.visible & True) for b in shown]
    truth = [(np.array(p["joints"], float), max(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1])) for p in people]
    pairs = []
    for i, (g, size) in enumerate(truth):
        for j, (q, seen) in enumerate(bodies):
            both = seen & (g[:, 2] > 0)
            if both.sum() >= 2:
                pairs.append((np.linalg.norm(g[both, :2] - q[both], axis=1).mean() / size, i, j))
    match = {}
    for off, i, j in sorted(pairs):
        if off < .35 and i not in match and j not in match.values():
            match[i] = j
    n.update(extra=len(bodies) - len(match))
    for i, (g, size) in enumerate(truth):
        q, seen = bodies[match[i]] if i in match else (np.zeros((17, 2)), np.zeros(17, bool))
        right = seen & (np.linalg.norm(g[:, :2] - q, axis=1) < .1 * size)
        want, wrist = BODY & (g[:, 2] == 2), np.isin(np.arange(17), (L_WR, L_WR + 1))
        n.update(people=1, found=i in match, joints=want.sum(), right=(want & right).sum(), wrists=(want & wrist).sum(),
                 wrists_right=(want & wrist & right).sum(), shown=(seen & BODY).sum(), wrong=(seen & BODY & ~right & (g[:, 2] > 0)).sum(),
                 unseen=(seen & BODY & (g[:, 2] == 0)).sum())
    hands = [b.hand_centre(k) for b in shown for k in (0, 1) if b.visible[L_WR + k]]
    near = lambda c, h: np.linalg.norm(c - h["centre"]) < .6 * max(h["size"], 40)
    n.update(hands=len(label["hands"]), hands_found=sum(any(near(c, h) for c in hands) for h in label["hands"]),
             hands_shown=len(hands), hands_right=sum(any(near(c, h) for h in label["hands"]) for c in hands))
    if shown and label["kind"] != "hands":                 # where only hands are in view, nobody labelled the clothes
        n.update(dressed=1, dressed_right=shown[0].outfit == label["kind"])
    return n


def report(name, n):
    share = lambda a, b: f"{100 * n[a] / n[b]:.0f}%" if n[b] else "-"
    print(f"{name:22s} people {n['found']}/{n['people']}, {n['extra']} too many  joints {share('right', 'joints')}  wrists {share('wrists_right', 'wrists')}  "
          f"shown but wrong {share('wrong', 'shown')}, not visible {share('unseen', 'shown')}  hands found {share('hands_found', 'hands')}, "
          f"right {share('hands_right', 'hands_shown')}  outfit {n['dressed_right']}/{n['dressed']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, help="folder with kling.mp4, cabin.mp4, pika.mp4, minimax.mp4 and gemini.mp4")
    ap.add_argument("--lead", type=int, default=12, help="frames to follow before each labelled one")
    ap.add_argument("--rate", type=float, help="search only this often a second, as the live monitor does, and follow for 3 s; "
                                               "by default every frame is searched")
    ap.add_argument("--only", nargs="*", help="names of clips to score")
    ap.add_argument("--network", type=Path, nargs="?", const=WEIGHTS, help="score our own joint network alone (default: the shipped weights)")
    a = ap.parse_args()
    view, total = BodyView(eyes=CropPose(a.network) if a.network else None), {}
    for name, clip in json.loads((ROOT / "dataset" / "body_benchmark.json").read_text())["clips"].items():
        path = next((p for p in (ROOT / "dataset" / "nasa_iss" / clip["file"], (a.clips or ROOT) / clip["file"]) if p.exists()), None)
        if a.only and name not in a.only:
            continue
        if path is None:
            print(f"{name:22s} skipped: no {clip['file']}", flush=True)
            continue
        labels = {int(i): label for i, label in clip["frames"].items()}
        cap, own = cv2.VideoCapture(str(path)), Counter()
        fps, last = cap.get(cv2.CAP_PROP_FPS), None
        step = max(1, round(fps / a.rate)) if a.rate else 1
        lead = round(3 * fps) if a.rate else a.lead
        for i in range(max(labels) + 1):
            ahead = min(f for f in labels if f >= i) - i
            if ahead > lead or ahead % step:
                cap.grab()
                continue
            if last is None or i - last > 2 * step:
                view.reset()
            last = i
            ok, frame = cap.read()
            if not ok or not fps:
                raise SystemExit(f"{path}: cannot read frame {i}")
            view.update(fit(frame), i / fps)
            if i in labels:
                n = compare(view.shown(), labels[i])
                own += n
                total.setdefault(labels[i]["kind"], Counter()).update(n)
        report(name, own)
    for kind in ("suit", "crew", "hands"):
        if kind in total:
            report(f"ALL, {kind}", total[kind])
    if "none" in total:
        print(f"frames with nobody: a body in {total['none']['ghost_frames']} of {total['none']['empty']}")


if __name__ == "__main__":
    main()
