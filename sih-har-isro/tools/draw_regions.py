"""
Draw and name the regions of a project on a still of its fixed camera.

    python tools/draw_regions.py frame.jpg                     # prints JSON
    python tools/draw_regions.py frame.jpg --project projects/move-laptop.json

Drag a rectangle, type its name (e.g. "rack a"), press Enter. s saves,
Backspace edits the name, Esc discards the rectangle being drawn, q quits.
Regions are fractions of the image, so they hold only while the camera stays
where it was when the still was taken: they are areas of the station, not of
the picture. With --project the file's "regions" are replaced.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

WINDOW = "draw regions"


class Drawer:
    """Rectangles and the name being typed for the last one."""

    def __init__(self):
        self.regions, self.pending, self.typing, self.drag = {}, None, "", None

    def key(self, code: int):
        """-> 'save', 'quit' or None. Letters go to the name while a rectangle awaits one."""
        if self.pending is not None:
            if code in (13, 10):
                name = " ".join(self.typing.split())
                if name and name not in self.regions:
                    self.regions[name] = self.pending
                    self.pending, self.typing = None, ""
            elif code in (8, 127):
                self.typing = self.typing[:-1]
            elif code == 27:
                self.pending, self.typing = None, ""
            elif 32 <= code < 127:
                self.typing += chr(code)
            return None
        return {ord("s"): "save", ord("q"): "quit"}.get(code)

    def mouse(self, event, x, y, size):
        if self.pending is not None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y, x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag = (self.drag[0], self.drag[1], x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            x0, x1 = sorted((self.drag[0], x))
            y0, y1 = sorted((self.drag[1], y))
            self.drag = None
            w, h = size
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                self.pending = (max(x0, 0) / w, max(y0, 0) / h, min(x1, w) / w, min(y1, h) / h)

    def draw(self, frame):
        view = frame.copy()
        h, w = view.shape[:2]
        for name, (x0, y0, x1, y1) in self.regions.items():
            cv2.rectangle(view, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (113, 204, 46), 2)
            cv2.putText(view, name, (int(x0 * w) + 6, int(y0 * h) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (113, 204, 46), 2)
        if self.drag:
            cv2.rectangle(view, self.drag[:2], self.drag[2:], (0, 200, 255), 2)
        if self.pending:
            x0, y0, x1, y1 = self.pending
            cv2.rectangle(view, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 200, 255), 2)
        cv2.rectangle(view, (0, 0), (w, 30), (20, 24, 28), -1)
        text = f"name: {self.typing}_  (Enter to keep, Esc to drop)" if self.pending else "drag a region   s save   q quit"
        cv2.putText(view, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return view


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image", type=Path)
    ap.add_argument("--project", type=Path)
    args = ap.parse_args()
    frame = cv2.imread(str(args.image))
    if frame is None:
        sys.exit(f"refusing: cannot read {args.image}")
    size = (frame.shape[1], frame.shape[0])
    drawer = Drawer()
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, lambda e, x, y, f, p: drawer.mouse(e, x, y, size))
    action = None
    while action is None:
        cv2.imshow(WINDOW, drawer.draw(frame))
        action = drawer.key(cv2.waitKey(30) & 0xFF)
    cv2.destroyAllWindows()
    if action == "quit":
        sys.exit("discarded")
    regions = {k: [round(v, 4) for v in box] for k, box in drawer.regions.items()}
    if args.project:
        from config.project import check_regions
        check_regions(regions)
        data = json.loads(args.project.read_text(encoding="utf-8"))
        data["regions"] = regions
        tmp = args.project.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(args.project)
    print(json.dumps(regions))


if __name__ == "__main__":
    main()
