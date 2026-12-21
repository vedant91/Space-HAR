"""
Draw boxes around a project's objects on frames of a video.

    python tools/label_objects.py recording.mp4 --names laptop "cable bag" --out dataset/move-laptop

Samples a frame every --every seconds into OUT/images (once), then shows them
one by one. Drag with the mouse to box the selected object; the labels are
written in YOLO format to OUT/labels, ready for tools/train_objects.py.

    1-9   select the object to draw        d  delete the last box
    n / space / enter   save, next frame   b  save, previous frame
    q     save and quit                    (a frame with no boxes is saved as
                                            "nothing visible"; use n to move on)

Label an object on every frame where it is visible, including partly hidden
by a hand, and label frames spread over the whole video: about 50 frames per
object reached the trained detector's level on renders (docs/object-carry.md).
Resumes where it stopped; existing labels are shown.
"""
import argparse
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

COLORS = [(60, 76, 231), (0, 200, 255), (113, 204, 46), (219, 152, 52), (182, 89, 155), (156, 188, 26), (60, 126, 230), (166, 166, 166), (200, 200, 90)]
WINDOW = "label objects"


def to_yolo(box, size):
    """(x0, y0, x1, y1) pixels, in any corner order -> (cx, cy, w, h) normalised, or None if it has no area."""
    w, h = size
    x0, x1 = sorted((min(max(box[0], 0), w), min(max(box[2], 0), w)))
    y0, y1 = sorted((min(max(box[1], 0), h), min(max(box[3], 0), h)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def read_labels(path: Path, size):
    boxes = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = float(cx) * size[0], float(cy) * size[1], float(bw) * size[0], float(bh) * size[1]
                boxes.append((int(c), (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
    return boxes


def write_labels(path: Path, boxes, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for cls, box in boxes:
        norm = to_yolo(box, size)
        if norm:
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in norm))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


class Labeler:
    """Boxes of one frame and the selected object; the window only draws it."""

    def __init__(self, names, boxes=()):
        self.names, self.boxes, self.current, self.drag = list(names), list(boxes), 0, None

    def key(self, code: int):
        """-> 'next', 'back', 'quit' or None."""
        ch = chr(code) if 0 <= code < 128 else ""
        if ch.isdigit() and 1 <= int(ch) <= len(self.names):
            self.current = int(ch) - 1
        elif ch == "d" and self.boxes:
            self.boxes.pop()
        elif ch in ("n", " ", "\r", "\n"):
            return "next"
        elif ch == "b":
            return "back"
        elif ch == "q":
            return "quit"

    def mouse(self, event, x, y):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y, x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag = (self.drag[0], self.drag[1], x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            box, self.drag = (*self.drag[:2], x, y), None
            if to_yolo(box, (10 ** 6, 10 ** 6)):
                self.boxes.append((self.current, box))

    def draw(self, frame):
        view = frame.copy()
        for cls, (x0, y0, x1, y1) in self.boxes + ([(self.current, self.drag)] if self.drag else []):
            color = COLORS[cls % len(COLORS)]
            cv2.rectangle(view, (int(x0), int(y0)), (int(x1), int(y1)), color, 2)
            cv2.putText(view, self.names[cls], (int(min(x0, x1)), int(min(y0, y1)) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        legend = "  ".join(f"[{i + 1}] {n}" for i, n in enumerate(self.names))
        cv2.rectangle(view, (0, 0), (view.shape[1], 30), (20, 24, 28), -1)
        cv2.putText(view, f"drawing: {self.names[self.current]}   {legend}   d undo  n next  b back  q quit",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[self.current % len(COLORS)], 1)
        return view


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--names", nargs="+", required=True, help="Object names; numbers 1-9 select them")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=float, default=2.0, help="Seconds between sampled frames")
    args = ap.parse_args()
    if len(args.names) > 9:
        sys.exit("refusing: at most 9 objects per project")
    images_dir = args.out / "images"
    if not images_dir.is_dir():
        from tools.extract_real_frames import extract
        info = extract(str(args.video), str(args.out / "_sampled"), args.every)
        (args.out / "_sampled" / args.video.stem.replace(" ", "_")).rename(images_dir)
        (args.out / "_sampled").rmdir()
        print(f"sampled {info['frames_written']} frames")
    images = sorted(images_dir.glob("*.jpg"))
    if not images:
        sys.exit(f"refusing: no frames in {images_dir}")

    i = next((k for k, p in enumerate(images) if not (args.out / "labels" / (p.stem + ".txt")).is_file()), 0)
    cv2.namedWindow(WINDOW)
    while 0 <= i < len(images):
        frame = cv2.imread(str(images[i]))
        size = (frame.shape[1], frame.shape[0])
        label_path = args.out / "labels" / (images[i].stem + ".txt")
        labeler = Labeler(args.names, read_labels(label_path, size))
        cv2.setMouseCallback(WINDOW, lambda e, x, y, f, p: labeler.mouse(e, x, y))
        action = None
        while action is None:
            cv2.imshow(WINDOW, labeler.draw(frame))
            action = labeler.key(cv2.waitKey(30) & 0xFF)
        write_labels(label_path, labeler.boxes, size)
        if action == "quit":
            break
        i += 1 if action == "next" else -1
        print(f"\r{i}/{len(images)} frames", end="", flush=True)
    cv2.destroyAllWindows()
    done = sum(1 for p in images if (args.out / "labels" / (p.stem + ".txt")).is_file())
    print(f"\n{done}/{len(images)} frames labelled in {args.out}")


if __name__ == "__main__":
    main()
