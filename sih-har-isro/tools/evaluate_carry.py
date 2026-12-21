"""
Score pipeline/carry.py against rendered ground truth.

    python tools/evaluate_carry.py runs/blender_audit_r1 [more dataset dirs] --out runs/carry_eval.json

For every rendered take and each payload (red, yellow) the render records the
box's true position per frame, so the true pick time (first movement) and
place time (last movement) are known. Perception is the live one: frames go
through tools/build_sequences' cached pass (shipped detector + MediaPipe), the
verifier sees only detections and hand points.

Regions are what an operator would draw: the box's resting place at the start
(source) and at the end (target), each grown by one box size. The truth is
used for nothing else. Each take also runs a decoy: the same box with the
OTHER box's target region, where it never goes. A decoy place is a false
confirmation.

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

from pipeline.carry import REST_S, CarryVerifier, Region, hand_points  # noqa: E402

OBJECTS = ("red_box", "yellow_box")
PICK_WINDOW = (-0.5, 1.5)          # seconds around the first true movement
PLACE_WINDOW = (0.0, REST_S + 1.5)  # seconds after the last true movement


def truth(cam_dir: Path, resolution) -> dict:
    """Per object: normalised boxes per frame, first and last moving frame."""
    payload = json.loads((cam_dir / "payload.json").read_text(encoding="utf-8"))
    w, h = resolution
    out = {}
    for name in OBJECTS:
        boxes = np.array([[b / s for b, s in zip(p[name]["bbox"], (w, h, w, h))] for p in payload])
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        moving = np.where(np.linalg.norm(np.diff(centers, axis=0), axis=1) > 0.5 / w)[0]
        out[name] = {"boxes": boxes, "first": int(moving[0]) + 1, "last": int(moving[-1]) + 1}
    return out


def grown(name: str, box, k: float = 1.0) -> Region:
    x0, y0, x1, y1 = box
    m = k * max(x1 - x0, y1 - y0)
    return Region(name, (max(0.0, x0 - m), max(0.0, y0 - m), min(1.0, x1 + m), min(1.0, y1 + m)))


def run(verifier: CarryVerifier, poses, dets, wh, fps) -> dict:
    w, h = wh
    for i in range(len(poses)):
        frame = [(d.label, (d.bbox[0] / w, d.bbox[1] / h, d.bbox[2] / w, d.bbox[3] / h)) for d in dets[i]]
        verifier.update(i / fps, frame, hand_points(poses[i]))
    return dict((name, round(t, 2)) for name, t in verifier.events)


def evaluate_take(take_dir: Path) -> dict:
    """One row per take. A place is unobservable when the video ends before
    the object could be seen at rest (`place_ok` None); a decoy is invalid when
    its region covers where the object really ends up (`false_place` None)."""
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
        end = g["boxes"][-1]
        decoy_valid = not decoy_region.contains(((end[0] + end[2]) / 2, (end[1] + end[3]) / 2))
        decoy = run(CarryVerifier(name, decoy_region, source), poses, dets, wh, fps) if decoy_valid else {}
        t_first, t_last = g["first"] / fps, g["last"] / fps
        observable = (len(poses) - 1) / fps - t_last >= REST_S + 0.5
        pick, place = events.get("pick"), events.get("place")
        row[name] = {
            "true_pick_s": round(t_first, 2), "true_place_s": round(t_last, 2), "events": events,
            "pick_ok": pick is not None and PICK_WINDOW[0] <= pick - t_first <= PICK_WINDOW[1],
            "pick_latency_s": None if pick is None else round(pick - t_first, 2),
            "move_ok": "move" in events,
            "place_ok": (place is not None and PLACE_WINDOW[0] <= place - t_last <= PLACE_WINDOW[1])
            if observable else None,
            "false_place": ("place" in decoy) if decoy_valid else None,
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
            **{k: count(k) for k in ("pick_ok", "move_ok", "place_ok", "false_place")},
            "pick_latency_s_median": round(float(np.median(lat)), 2) if lat else None, "rows": rows}
        print(str(d), json.dumps({k: v for k, v in report["sets"][str(d)].items() if k != "rows"}), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
