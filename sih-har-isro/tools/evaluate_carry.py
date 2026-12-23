"""
Score pipeline/carry.py against rendered ground truth.

    python tools/evaluate_carry.py runs/crew_test [more dataset dirs] --out runs/carry_eval.json

For every rendered take and each payload (red, yellow) the render records the
box's true position per frame, so the true pick time (first movement) and
place time (last movement) are known. It also records whether the camera could
see it: a box that starts inside a closed container cannot be seen being picked
until it comes out, so the pick's clock runs from then, and a place where the
box is out of view afterwards is not scored. A place reported while the box
still moves or a hand still holds it (the render records the grip) is a false
confirmation. One reported after that, but before the true hands are clear of
the box, is true by luck: it rests on a hand seen in the wrong place, and it
counts as neither false nor confirmed. Perception is the live one: frames go
through tools/build_sequences' cached pass (detector + MediaPipe), the verifier
sees only detections and hand points.

Regions are what an operator would draw: the box's resting place at the start
(source) and at the end (target), each grown by one box size. The truth is
used for nothing else. Each take also runs a decoy: the same box with the
OTHER box's target region, where it never goes. A decoy place is a false
confirmation.

Four more negatives reuse the same recorded boxes with the hand evidence
changed, so the object moves exactly as before but nothing shows a hand doing it:
  hands_lost     no hand is observed after the pick: a later move or place is false
  hands_away     a hand is seen in a far corner after the pick: same (free drift)
  hands_never    no hand is ever observed: any event is false
  hands_absent   a hand is seen in a far corner throughout: any event is false
And one plays the recording backwards, so the box is carried back to where it
came from:
  put_back       any event is false

Synthetic renders of a scripted protocol: this measures the logic and the
perception it runs on, not a real crew member.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "tools"))

from pipeline.carry import _iou as overlap  # noqa: E402
from pipeline.carry import CLEAR_MARGIN, CLEAR_S, REST_S, CarryVerifier, Region, hand_near, hand_points  # noqa: E402

OBJECTS = ("red_box", "yellow_box")
PICK_WINDOW = (-0.5, 1.5)          # seconds: from the first true movement, to this long after it can be seen
PLACE_WINDOW = (-0.5, REST_S + 1.5)  # seconds: around the moment the release can be seen


def truth(cam_dir: Path, resolution) -> dict:
    """Per object: normalised boxes and visibility per frame, first and last moving frame."""
    payload = json.loads((cam_dir / "payload.json").read_text(encoding="utf-8"))
    w, h = resolution
    out = {}
    for name in OBJECTS:
        boxes = np.array([[b / s for b, s in zip(p[name]["bbox"], (w, h, w, h))] for p in payload])
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        moving = np.where(np.linalg.norm(np.diff(centers, axis=0), axis=1) > 0.5 / w)[0]
        out[name] = {"boxes": boxes, "seen": np.array([bool(p[name]["visible"]) for p in payload]),
                     "first": int(moving[0]) + 1, "last": int(moving[-1]) + 1}
    return out


def release_frame(cam_dir: Path, boxes, let_go: int, fps: float):
    """First frame, once nobody holds the box, from which the TRUE hands are
    clear of the true box, or None. A glove can hover over an object it has let
    go, and no camera can see that release earlier; the place clock starts here."""
    truth_pose = np.load(cam_dir / "pose_2d.npy")
    run_length = 0
    for i in range(let_go, min(len(truth_pose), len(boxes))):
        box = boxes[i]
        near = hand_near(hand_points(truth_pose[i]), box, CLEAR_MARGIN * max(box[2] - box[0], box[3] - box[1]))
        run_length = 0 if near else run_length + 1
        if (run_length - 1) / fps >= CLEAR_S:
            return i
    return None


def grown(name: str, box, k: float = 1.0) -> Region:
    x0, y0, x1, y1 = box
    m = k * max(x1 - x0, y1 - y0)
    return Region(name, (max(0.0, x0 - m), max(0.0, y0 - m), min(1.0, x1 + m), min(1.0, y1 + m)))


NO_HAND = np.zeros((0, 4), dtype=np.float32)
FAR_HAND = np.array([[0.02, 0.02, 1.0, 15], [0.02, 0.05, 1.0, 16]], dtype=np.float32)
NEGATIVES = {"hands_lost": (NO_HAND, True), "hands_away": (FAR_HAND, True),
             "hands_never": (NO_HAND, False), "hands_absent": (FAR_HAND, False)}
FALSE = ("early_pick", "early_place", "false_place", "put_back", *NEGATIVES)     # each is an event nothing supports


def run(verifier: CarryVerifier, poses, dets, wh, fps, replace=None, after_pick=False) -> dict:
    """`replace`: hand points to substitute for the observed ones, from the
    start or only once the pick has been confirmed."""
    w, h = wh
    for i in range(len(poses)):
        frame = [(d.label, (d.bbox[0] / w, d.bbox[1] / h, d.bbox[2] / w, d.bbox[3] / h)) for d in dets[i]]
        swap = replace is not None and (verifier.events or not after_pick)
        verifier.update(i / fps, frame, replace if swap else hand_points(poses[i]))
    return dict((name, round(t, 2)) for name, t in verifier.events)


def false_events(name, target, source, poses, dets, wh, fps) -> dict:
    """Per negative: the events confirmed that nothing supports, or None when
    the pick it starts from was never confirmed."""
    out = {}
    for key, (hands, after_pick) in NEGATIVES.items():
        got = run(CarryVerifier(name, target, source), poses, dets, wh, fps, hands, after_pick)
        out[key] = None if after_pick and "pick" not in got else [e for e in got if not (after_pick and e == "pick")]
    return out


def evaluate_take(take_dir: Path) -> dict:
    """One row per take. A pick or place the camera could not see is not scored
    (None); a decoy is invalid when its region covers where the object really
    ends up (`false_place` None)."""
    from build_sequences import _frame_inputs, _load_take

    loaded = _load_take(take_dir)
    meta, cam_dir = loaded["meta"], loaded["dir"]
    fps = float(meta["fps"])
    poses, dets, wh, stats = _frame_inputs(str(take_dir.parent), take_dir, cam_dir, "mediapipe", True)
    gt = truth(cam_dir, meta["resolution"])
    row = {"take": take_dir.name, "tag": meta.get("tag"), "frames": len(poses), "pose_detect_rate": stats["detect_rate"]}
    for name in OBJECTS:
        other = OBJECTS[1 - OBJECTS.index(name)]
        g = gt[name]
        source, target = grown("source", g["boxes"][0]), grown("target", g["boxes"][-1])
        events = run(CarryVerifier(name, target, source), poses, dets, wh, fps)
        decoy_region = grown("decoy", gt[other]["boxes"][-1])
        end = ((g["boxes"][-1][0] + g["boxes"][-1][2]) / 2, (g["boxes"][-1][1] + g["boxes"][-1][3]) / 2)
        decoy_valid = not decoy_region.contains(end)
        decoy = run(CarryVerifier(name, decoy_region, source), poses, dets, wh, fps) if decoy_valid else {}
        t_first, t_last = g["first"] / fps, g["last"] / fps
        # Renders before 22 December 2026 do not record the grip: then the last movement has to do.
        let_go = max([g["last"], *(i + 1 for i, held in enumerate(meta.get("held", ())) if held[OBJECTS.index(name)])])
        shown = release_frame(cam_dir, g["boxes"], let_go, fps)
        observable = shown is not None and g["seen"][shown:len(poses)].sum() / fps >= REST_S + 0.5
        up = next((i / fps for i in range(g["first"], len(poses)) if g["seen"][i]), None)   # the pick can be seen from here
        back = run(CarryVerifier(name, target, source), poses[::-1], dets[::-1], wh, fps)
        pick, place = events.get("pick"), events.get("place")
        early_place = place is not None and place < let_go / fps
        row[name] = {
            "true_pick_s": round(t_first, 2), "true_place_s": round(t_last, 2), "events": events,
            "pick_shown_s": None if up is None else round(up, 2),
            "pick_ok": None if up is None else pick is not None and t_first + PICK_WINDOW[0] <= pick <= up + PICK_WINDOW[1],
            "early_pick": pick is not None and pick < t_first + PICK_WINDOW[0],
            "pick_latency_s": None if pick is None else round(pick - t_first, 2),
            "move_ok": "move" in events,
            "let_go_s": round(let_go / fps, 2),
            "release_shown_s": None if shown is None else round(shown / fps, 2),
            "place_ok": (place is not None and not early_place
                         and PLACE_WINDOW[0] <= place - shown / fps <= PLACE_WINDOW[1]) if observable else None,
            "early_place": early_place,
            "false_place": ("place" in decoy) if decoy_valid else None,
            "put_back": None if source.contains(end) else bool(back),
            **{k: None if v is None else bool(v)
               for k, v in false_events(name, target, source, poses, dets, wh, fps).items()},
        }
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    mark = {True: "Y", False: "n", None: "-"}
    report = {"evidence": "synthetic Blender renders; shipped detector + MediaPipe; regions from the start/end "
                          "rest positions", "sets": {}}
    for d in args.datasets:
        rows = [evaluate_take(t) for t in sorted(d.glob("take_*")) if (t / "meta.json").exists()
                and json.loads((t / "meta.json").read_text())["tag"] not in ("skip", "recover", "heldout_view")]
        for r in rows:
            print(f"{r['take']} {r['tag']:18s} " + "  ".join(
                f"{n[:3]}: pick {mark[r[n]['pick_ok']]} move {mark[r[n]['move_ok']]} place {mark[r[n]['place_ok']]} "
                f"decoy {({True: 'FALSE', False: 'ok', None: '-'})[r[n]['false_place']]}"
                for n in OBJECTS), flush=True)
        carries = [r[n] for r in rows for n in OBJECTS]

        def count(key):
            scored = [c[key] for c in carries if c[key] is not None]
            return {"true": int(sum(scored)), "of": len(scored)}
        lat = [c["pick_latency_s"] for c in carries if c["pick_latency_s"] is not None]
        report["sets"][str(d)] = {
            "takes": len(rows), "carries": len(carries),
            **{k: count(k) for k in ("pick_ok", "move_ok", "place_ok", *FALSE)},
            "pick_latency_s_median": round(float(np.median(lat)), 2) if lat else None, "rows": rows}
        print(str(d), json.dumps({k: v for k, v in report["sets"][str(d)].items() if k != "rows"}), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
