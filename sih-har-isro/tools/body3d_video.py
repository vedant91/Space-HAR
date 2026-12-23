"""
Turn any video into a 3D body video: every person as a posed 3D mesh laid over
the footage, and the same bodies in a 3D room seen from the side.

    python tools/body3d_video.py clip.mp4 out.mp4
    python tools/body3d_video.py clip.mp4 out.mp4 --start 30 --seconds 20

No activity recognition runs here; tools/render_har_video.py renders the full monitor.
"""
import argparse
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.body_view import BodyView  # noqa: E402
from pipeline.pose_viz import BG, INK, MUTED, _text  # noqa: E402

VIDEO, ROOM = (1280, 720), 640


def fit(frame):
    """Whole frame inside 1280x720, never stretched."""
    h, w = frame.shape[:2]
    k = min(VIDEO[0] / w, VIDEO[1] / h)
    small = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    out = np.zeros((VIDEO[1], VIDEO[0], 3), np.uint8)
    y, x = (VIDEO[1] - small.shape[0]) // 2, (VIDEO[0] - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


class Mp4:
    """H.264 through ffmpeg (plays everywhere), else OpenCV's mp4v."""

    def __init__(self, path, fps, size):
        self.pipe = self.cv = None
        if shutil.which("ffmpeg"):
            self.pipe = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps),
                 "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", str(path)], stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self.cv.isOpened():
                raise SystemExit(f"cannot write {path}")

    def write(self, image):
        self.pipe.stdin.write(image.tobytes()) if self.pipe else self.cv.write(image)

    def close(self):
        if self.cv:
            return self.cv.release()
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise SystemExit("ffmpeg could not write the video")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out", type=Path)
    ap.add_argument("--outfit", choices=["auto", "crew", "suit"], default="auto")
    ap.add_argument("--start", type=float, default=0, help="seconds")
    ap.add_argument("--seconds", type=float, default=0, help="0 = to the end")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        ap.error(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    for _ in range(int(a.start * fps)):
        cap.grab()
    view = BodyView(a.outfit)
    writer = Mp4(a.out, fps, (VIDEO[0] + ROOM, VIDEO[1]))
    i, with_body, busy = 0, 0, []
    while not a.seconds or i < a.seconds * fps:
        ok, frame = cap.read()
        if not ok:
            break
        frame, t = fit(frame), i / fps
        start = time.perf_counter()
        view.update(frame, t)
        out = np.zeros((VIDEO[1], VIDEO[0] + ROOM, 3), np.uint8)
        out[:, VIDEO[0]:] = BG
        left, room = out[:, :VIDEO[0]], out[44:-34, VIDEO[0] + 8:-8]
        left[:] = frame
        painting = view.paint(left)
        view.scene(room, VIDEO, yaw=-35 + 25 * math.sin(2 * math.pi * t / 9))
        painting.result()
        busy.append(time.perf_counter() - start)
        n = len(view.shown())
        with_body += n > 0
        _text(out, "LIVE 3D BODY", (VIDEO[0] + 16, 30), .62, INK, 2)
        _text(out, "nobody in view" if not n else f"{n} {'person' if n == 1 else 'people'}: "
              + ", ".join(p.outfit for p in view.shown()), (VIDEO[0] + 190, 29), .5, MUTED)
        _text(out, "Depth is estimated from one camera. Darker limbs are out of view and guessed.", (VIDEO[0] + 16, VIDEO[1] - 12), .4, MUTED)
        writer.write(out)
        i += 1
    writer.close()
    print(f"{a.out}: {i} frames, a body in {with_body}; {1000 * np.median(busy):.0f} ms per frame ({1 / np.median(busy):.1f} FPS)")


if __name__ == "__main__":
    main()
