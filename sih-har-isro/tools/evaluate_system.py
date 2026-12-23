"""
One command, every layer, the same takes: the baseline each change is judged by.

    python tools/evaluate_system.py runs/crew_test --out runs/system_eval/today.json
    python tools/evaluate_system.py runs/crew_test --out runs/system_eval/new.json \
        --detector runs/new_boxes.pt --model runs/new_lstm.pt --compare runs/system_eval/today.json

Scores objects, hands, activity, procedure, carries and false confirmations
against the renders' own ground truth, then live speed, next to the MVP targets.
Perception is the live one, cached per take; a first run is minutes, later runs
about one. Ranges are 95% bootstrap intervals over takes, because the frames of
one take are not independent samples. A target is marked met only when the whole
range clears it: zero false events in 90 chances shows "below about 3%", not 0.
Takes that record the crew's outfit are also reported per outfit.

Synthetic renders only. Run generated or real footage as its own dataset and
report it separately; never pool them with this.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "tools"))

import evaluate_carry as ec  # noqa: E402

MODEL = REPO / "models" / "lstm_blender_core.pt"
DETECTOR = REPO / "models" / "yolo_boxes.pt"
SKIP_TAGS = ("skip", "recover", "heldout_view")
WRISTS, ARMS = (15, 16), (11, 12, 13, 14, 15, 16)
# name: (what it is, MVP target or None, True when higher is better)
METRICS = {
    "object_recall": ("Payload found, IoU >= 0.5", 0.95, True),
    "object_precision": ("Payload boxes that are right", 0.95, True),
    "object_hidden": ("Fully hidden payload reported anyway", 0.05, False),
    "body_found": ("Frames with a body", None, True),
    "wrist_seen": ("Visible wrists the tracker reports as visible", 0.90, True),
    "wrist_pck": ("Visible wrists within half a torso", 0.90, True),
    "arm_pck": ("Visible arm joints within half a torso", 0.90, True),
    "activity_accuracy": ("Activity windows right (chance 0.125)", 0.90, True),
    "procedure_complete": ("Eight-step procedures completed", 0.90, True),
    "procedure_false": ("Procedure steps confirmed before they began", 0.01, False),
    "order_alarm": ("Procedures out of order that raise an alarm", 0.95, True),
    "order_false": ("Procedures with a false order alarm", 0.05, False),
    "pick_recall": ("Picks within 1.5 s", 0.95, True),
    "move_recall": ("Moves confirmed", 0.95, True),
    "place_recall": ("Observable places confirmed", 0.95, True),
    "carry_false": ("Carry events nothing supports", 0.01, False),
}


def objects(dets, wh, truth_boxes, payload) -> dict:
    """A box nothing of which can be seen must not be reported, even at the
    right place: that is memory of the scene, not sight."""
    (w, h), found, shown, right, made, ghosts, hidden = wh, 0, 0, 0, 0, 0, 0
    for i, frame in enumerate(dets):
        for name in ec.OBJECTS:
            boxes = [np.array(d.bbox) / [w, h, w, h] for d in frame if d.label == name]
            hits = [ec.overlap(b, truth_boxes[name]["boxes"][i]) >= 0.5 for b in boxes]
            if payload[i][name]["visible"]:
                shown += 1
                found += any(hits)
                made += len(boxes)
                right += sum(hits)
            elif payload[i][name]["visible_fraction"] == 0:
                hidden += 1
                ghosts += bool(boxes)
                made += len(boxes)
            else:
                made += sum(not hit for hit in hits)   # finding a sliver of a box is neither required nor wrong
    return {"object_recall": (found, shown), "object_precision": (right, made), "object_hidden": (ghosts, hidden)}


def hands(poses, truth_pose) -> dict:
    lm, gt = poses.reshape(-1, 33, 4), truth_pose.reshape(-1, 33, 4)[:len(poses)]
    body = np.any(poses, axis=1)
    torso = np.linalg.norm(gt[:, [11, 12], :2].mean(1) - gt[:, [23, 24], :2].mean(1), axis=1)
    out = {"body_found": (int(body.sum()), len(body))}

    def rate(joints, test):
        good = total = 0
        for j in joints:
            shown = (gt[:, j, 3] >= 0.5) & (gt[:, j, :2] >= 0).all(1) & (gt[:, j, :2] <= 1).all(1)
            total += int(shown.sum())
            good += int((shown & body & test(j)).sum())
        return good, total

    def near(j):
        return np.linalg.norm(lm[:, j, :2] - gt[:, j, :2], axis=1) <= 0.5 * torso
    return {**out, "wrist_seen": rate(WRISTS, lambda j: lm[:, j, 3] >= 0.5), "wrist_pck": rate(WRISTS, near), "arm_pck": rate(ARMS, near)}


def activity(poses, dets, wh, labels, fps, model=MODEL) -> dict:
    """The deployed classifier and state machine on the deployed features."""
    import evaluate_real
    from build_sequences import take_features
    from config.experiment_config import FPS
    from pipeline.features import windows
    from pipeline.state_machine import ExperimentStateMachine

    runner = evaluate_real.LSTMRunner(str(model))
    contract = runner.contract
    feats = take_features(poses, dets, wh, bool(contract["rack_normalized"]), contract["feature_layout"])
    stamps = np.arange(len(feats)) / fps
    scored = [(runner.predict(x)[0], y) for x, y in windows(feats, labels, stride=1, sample_every=contract["sample_every"], timestamps=stamps)]
    runner.reader.reset()
    machine, begun, false, alarms = ExperimentStateMachine(), set(), [], []
    machine.on_step_completed = lambda rec: false.append(rec.step_id not in begun)
    # an alarm is true when a later step has begun and the expected one has not
    machine.on_step_skipped = machine.on_out_of_sequence = lambda expected, seen: alarms.append(
        seen > expected and seen in begun and expected not in begun)
    live = windows(feats, None, stride=1, purity=0.0, sample_every=contract["sample_every"], timestamps=stamps)
    for k, (x, _) in enumerate(live):
        seconds = (k + len(x) - 1) * contract["sample_every"] / FPS     # when this window's last sample was taken
        last = min(int(seconds * fps), len(labels) - 1)
        begun.update(labels[:last + 1].tolist())
        machine.feed_prediction(*runner.predict(x))
    in_order = bool(np.all(np.diff(labels) >= 0)) and set(labels.tolist()) == set(range(1, 9))   # else it must not complete
    return {"activity_accuracy": (sum(int(p) == int(y) for p, y in scored), len(scored)),
            "procedure_complete": (int(machine.get_status_summary()["experiment_complete"]), 1) if in_order else (0, 0),
            "procedure_false": (int(sum(false)), max(len(false), 1)),
            "order_alarm": (0, 0) if in_order else (int(any(alarms)), 1),
            "order_false": (int(not all(alarms)), 1)}


def carries(row) -> dict:
    cs = [row[name] for name in ec.OBJECTS]

    def count(key):
        scored = [bool(c[key]) for c in cs if c[key] is not None]
        return sum(scored), len(scored)
    false = [count(k) for k in ec.FALSE]
    return {"pick_recall": count("pick_ok"), "move_recall": count("move_ok"), "place_recall": count("place_ok"),
            "carry_false": (sum(f for f, _ in false), sum(n for _, n in false))}


def one_take(path: str, model=MODEL, detector=DETECTOR) -> dict:
    from build_sequences import _frame_inputs, _load_take
    from pipeline import yolo_detector
    yolo_detector.DEFAULT_WEIGHTS = Path(detector)      # everything below builds its detector from this
    take = Path(path)
    loaded = _load_take(take)
    meta, cam_dir = loaded["meta"], loaded["dir"]
    poses, dets, wh, _ = _frame_inputs(str(take.parent), take, cam_dir, "mediapipe", True)
    payload = json.loads((cam_dir / "payload.json").read_text(encoding="utf-8"))
    n = min(len(poses), len(payload))
    counts = {**objects(dets[:n], wh, ec.truth(cam_dir, meta["resolution"]), payload),
              **hands(poses, np.load(cam_dir / "pose_2d.npy")),
              **activity(poses, dets, wh, np.load(cam_dir / "labels.npy")[:len(poses)], float(meta["fps"]), model)}
    carry = ec.evaluate_take(take)
    return {"take": take.name, "tag": meta["tag"], "outfit": meta.get("outfit"), "counts": {**counts, **carries(carry)}, "carry": carry}


def summarise(rows) -> dict:
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(rows), (2000, len(rows)))
    out = {}
    for key in METRICS:
        good, total = np.array([r["counts"][key] for r in rows], dtype=float).T
        boot = good[draws].sum(1) / np.maximum(total[draws].sum(1), 1)
        g, n = float(good.sum()), max(float(total.sum()), 1.0)
        low, high = np.percentile(boot, [2.5, 97.5])
        if g == 0:
            high = min(1.0, 3 / n)            # rule of three: resampling zeros can only give zero
        elif g == n:
            low = max(0.0, 1 - 3 / n)
        out[key] = {"good": int(g), "of": int(total.sum()), "rate": round(g / n, 4),
                    "low": round(float(low), 4), "high": round(float(high), 4)}
    lat = [r["carry"][o]["pick_latency_s"] for r in rows for o in ec.OBJECTS if r["carry"][o]["pick_latency_s"] is not None]
    out["pick_delay_s_median"] = round(float(np.median(lat)), 2) if lat else None
    return out


def speed(take: Path, model=MODEL, detector=DETECTOR, frames: int = 90) -> dict:
    """The deployed pipeline, frame by frame, nothing cached. The first 15 warm it up."""
    import cv2
    from pipeline.har_pipeline import HARPipeline
    pngs = sorted(next(p for p in take.iterdir() if p.is_dir()).glob("frames/*.png"))
    images = [cv2.imread(str(p)) for p in pngs[len(pngs) // 3:][:frames]]
    pipe = HARPipeline(headless=True, enable_voice=False, enable_recording=False, use_threaded=False,
                       lstm_path=str(model), detector_weights=str(detector))
    ms = []
    try:
        for i, image in enumerate(images):
            start = time.perf_counter()
            pipe.process_frame(image, timestamp=i / 30)
            ms.append((time.perf_counter() - start) * 1000)
    finally:
        pipe.close()
    ms = ms[15:]
    return {"frames": len(ms), "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "fps": round(1000 / float(np.mean(ms)), 1)}


def show(report, before=None) -> str:
    outfits = report.get("by_outfit", {})
    lines = [f"{'':46s}{'now':>16s}{'95% range':>14s}{'target':>9s}" + (f"{'before':>10s}" if before else "")
             + "".join(f"{name:>9s}" for name in outfits)]
    for key, (what, target, higher) in METRICS.items():
        m = report["metrics"][key]
        ok = "  met" if target is not None and (m["low"] >= target if higher else m["high"] <= target) else ""
        goal = "" if target is None else f"{'>=' if higher else '<='}{target:.2f}"
        old = f"{before['metrics'][key]['rate']:10.3f}" if before and key in before["metrics"] else ""
        rate = f"{m['rate']:.3f} {m['good']}/{m['of']}"
        split = "".join(f"{part[key]['rate']:9.3f}" for part in outfits.values())
        lines.append(f"{what:46s}{rate:>16s}{m['low']:7.2f}-{m['high']:.2f}  {goal:>7s}{old}{split}{ok}")
    s = report["speed"]
    lines.append(f"{'Median pick delay (target < 1 s)':46s}{report['metrics']['pick_delay_s_median']} s")
    if s:
        lines.append(f"{'Speed (target >= 20 FPS, p95 < 150 ms)':46s}{s['fps']} FPS, median {s['median_ms']} ms, p95 {s['p95_ms']} ms")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", type=Path, help="An earlier report to print beside this one")
    ap.add_argument("--model", type=Path, default=MODEL, help="Activity checkpoint to score (default: the shipped one)")
    ap.add_argument("--detector", type=Path, default=DETECTOR, help="Box detector to score (default: the shipped one)")
    ap.add_argument("--takes", help="Comma-separated take numbers to score instead of all of them")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-speed", action="store_true", help="Skip the live speed measurement")
    args = ap.parse_args()
    from pipeline.provenance import code_revision, sha256_file
    takes = [t for t in sorted(args.dataset.glob("take_*")) if (t / "meta.json").exists()
             and json.loads((t / "meta.json").read_text(encoding="utf-8"))["tag"] not in SKIP_TAGS]
    if args.takes:
        wanted = {f"take_{int(n):04d}" for n in args.takes.split(",")}
        takes = [t for t in takes if t.name in wanted]
    if not takes or (args.takes and len(takes) != len(wanted)):
        sys.exit(f"refusing: no such finished takes under {args.dataset}")
    before = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    if before and [r["take"] for r in before["takes"]] != [t.name for t in takes]:
        sys.exit("refusing: --compare was scored on different takes")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(partial(one_take, model=args.model, detector=args.detector), map(str, takes)))
    outfits = sorted({r["outfit"] for r in rows if r["outfit"]})
    report = {"evidence": "synthetic Blender renders", "dataset": args.dataset.name, "code_revision": code_revision(),
              "activity_model": args.model.name, "activity_model_sha256": sha256_file(args.model),
              "detector": args.detector.name, "detector_sha256": sha256_file(args.detector),
              "metrics": summarise(rows), "by_outfit": {o: summarise([r for r in rows if r["outfit"] == o]) for o in outfits},
              "speed": None if args.no_speed else speed(takes[0], args.model, args.detector), "takes": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(rows)} takes, {report['evidence']}, {report['code_revision']}\n{show(report, before)}")


if __name__ == "__main__":
    main()
