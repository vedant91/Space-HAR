"""Sample a local recording for offline annotation, keeping one folder per take.

    python tools/extract_real_frames.py --source examples/tagged-transfer.mp4 --interval-s 1

Keep an entire take in one training or evaluation split. The CSV indexes
decoded frames, with approximate timestamps based on the nominal frame rate.
No labels are inferred and no footage is uploaded.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2

DEFAULT_OUT = "runs/unlabeled"


def extract(source: str, out_dir: str, interval_s: float) -> dict:
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("Choose a positive, finite sampling interval")
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    target = Path(out_dir) / source.stem.replace(" ", "_")
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no valid frame rate")
        period = max(1.0, fps * interval_s)
        frame_idx = n_written = 0
        target.mkdir(parents=True, exist_ok=False)
        with (target / "frames.csv").open("x", newline="", encoding="utf-8") as file:
            index = csv.writer(file)
            index.writerow(["image", "frame", "seconds"])
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Round absolute deadlines so fractional rates do not accumulate drift.
                if frame_idx == round(n_written * period):
                    path = target / f"{target.name}_{frame_idx:06d}.jpg"
                    if not cv2.imwrite(str(path), frame):
                        raise OSError(f"Could not write {path}")
                    index.writerow([path.name, frame_idx, f"{frame_idx/fps:.6f}"])
                    n_written += 1
                frame_idx += 1
        if not n_written:
            raise RuntimeError(f"No frames decoded from {source}")
    finally:
        cap.release()

    return {"frames_read": frame_idx, "frames_written": n_written, "out_dir": str(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample frames from real video for labeling")
    parser.add_argument("--source", required=True, help="Input video file")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Parent folder for a fresh take directory")
    parser.add_argument("--interval-s", type=float, default=1.0,
                        help="Seconds between sampled frames (default: 1.0)")
    args = parser.parse_args()

    result = extract(args.source, args.out, args.interval_s)
    print(f"Read {result['frames_read']} frames, wrote {result['frames_written']} "
         f"sampled frames to {result['out_dir']}")
