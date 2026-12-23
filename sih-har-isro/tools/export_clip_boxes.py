"""Realistic pictures for the box finder: labelled clip frames, and payloads pasted into cabin footage.

    python tools/export_clip_boxes.py --clips runs/body_benchmark --cabin runs/crew_boxes/nobody --out runs/crew_boxes/real

Why: trained on renders with a payload and real footage without one, the finder
learned "looks real = no boxes" and lost every box in the generated clips. Half
of the cabin frames get a payload here, the others stay as they are.

The boxes were read off the clips by eye (1280 x 720, cameras stand still) and are
interpolated between the moments given. As in the renders, main_box is the body of
the case without its lid. kling and minimax are not here: they score the finder.
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.har_pipeline import to_frame_size  # noqa: E402
from pipeline.yolo_detector import CLASSES  # noqa: E402

BOXES = {   # clip: {class: {second: (x0, y0, x1, y1)}}
    "cabin": {"main_box": {0: (555, 170, 1085, 565)},
              "yellow_box": {0: (772, 294, 888, 398)},
              "red_box": {0: (650, 175, 866, 350), 4.4: (650, 175, 866, 350), 5.1: (592, 152, 815, 330),
                          5.8: (525, 172, 752, 340), 6.5: (464, 219, 702, 407), 7.3: (437, 245, 665, 432),
                          8.0: (422, 258, 651, 472)}},
    "gemini": {"main_box": {0: (638, 383, 916, 644), 4.5: (638, 383, 917, 644), 6.8: (627, 385, 922, 636),
                            7.2: (628, 432, 928, 636), 7.8: (629, 405, 928, 636), 8.6: (623, 400, 930, 636)}},
    "pika": {"main_box": {0: (414, 478, 871, 711)},
             "yellow_box": {0: (657, 494, 799, 604)},
             "red_box": {0: (512, 494, 656, 600), 2.3: (512, 494, 656, 600), 2.7: (505, 470, 653, 594),
                         3.2: (500, 437, 658, 562), 3.6: (497, 420, 657, 576), 4.1: (523, 378, 687, 492),
                         4.5: (537, 363, 711, 482), 5.0: (560, 355, 725, 470)}},
}
UNSURE = {"cabin": (2.6, 4.8)}     # an arm hides most of the yellow box


def boxes_at(clip: str, t: float) -> dict:
    return {name: tuple(np.interp(t, list(keys), [b[i] for b in keys.values()]) for i in range(4))
            for name, keys in BOXES[clip].items()}


def save(path: Path, image: np.ndarray, boxes: dict) -> None:
    h, w = image.shape[:2]
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    path.with_suffix(".txt").write_text("".join(
        f"{CLASSES.index(n)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n"
        for n, (x0, y0, x1, y1) in boxes.items()))


def paste(cabin: np.ndarray, image: np.ndarray, boxes: dict, rng: random.Random):
    """The payload of `image`, with a little of its surroundings, somewhere in `cabin`."""
    b = np.array(list(boxes.values()))
    x0, y0 = np.maximum(b[:, :2].min(0) - 25, 0).astype(int)
    x1, y1 = (b[:, 2:].max(0) + 25).astype(int)
    cut = image[y0:y1, x0:x1]
    (H, W), (h, w) = cabin.shape[:2], cut.shape[:2]
    scale = rng.uniform(0.5, 1.2) * min(1.0, 0.8 * W / w / 1.2, 0.8 * H / h / 1.2)
    cut = cv2.resize(cut, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = cut.shape[:2]
    left, top = rng.randrange(W - w), rng.randrange(H - h)
    soft = np.zeros((h, w), np.float32)
    rim = max(3, int(16 * scale))
    soft[rim:-rim, rim:-rim] = 1.0
    soft = cv2.GaussianBlur(soft, (0, 0), rim / 2.5)[..., None]
    light = rng.uniform(0.6, 1.25)
    out = cabin.copy()
    spot = out[top:top + h, left:left + w]
    out[top:top + h, left:left + w] = np.clip(soft * cut * light + (1 - soft) * spot, 0, 255).astype(np.uint8)
    return out, {n: tuple((np.array(v) - (x0, y0, x0, y0)) * scale + (left, top, left, top)) for n, v in boxes.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--cabin", type=Path, required=True, help="Footage frames with no payload in them")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng, payloads = random.Random(17), []
    for clip in BOXES:
        cap = cv2.VideoCapture(str(args.clips / f"{clip}.mp4"))
        if not cap.isOpened():
            raise SystemExit(f"cannot read {args.clips / clip}.mp4")
        fps, i = cap.get(cv2.CAP_PROP_FPS), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t, (lo, hi) = i / fps, UNSURE.get(clip, (0, 0))
            if i % args.every == 0 and not lo < t < hi:
                payloads.append((to_frame_size(frame), boxes_at(clip, t)))
                save(args.out / f"{clip}_{i:04d}.jpg", *payloads[-1])
            i += 1
    cabins = sorted(p for p in args.cabin.iterdir() if p.suffix in (".jpg", ".png"))[::2]
    for p in cabins:
        save(args.out / f"paste_{p.stem}.jpg", *paste(to_frame_size(cv2.imread(str(p))), *rng.choice(payloads), rng))
    print(f"{len(payloads)} clip frames, {len(cabins)} pasted, in {args.out}")


if __name__ == "__main__":
    main()
