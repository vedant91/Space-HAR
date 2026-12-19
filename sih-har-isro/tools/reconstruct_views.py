"""Recover metric 3D joint trajectories from synchronized calibrated camera recordings."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.upright_pose import UprightPoseEstimator
from pipeline.multiview_pose import CalibratedView, triangulate, video_digest


def reconstruct(manifest, output):
    specs = json.loads(manifest.read_text())["views"]
    if len(specs) < 2:
        raise ValueError("Supply two or more synchronized views of the same person")
    xyz, counts, errors = [], [], []
    cameras, captures, estimators = [], [], []
    with ExitStack() as resources:
        for spec in specs:
            cam = CalibratedView(**spec["calibration"])
            cap = cv2.VideoCapture(str(manifest.parent / spec["video"]))
            resources.callback(cap.release)
            size = tuple(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            if not cap.isOpened() or size != cam.size:
                raise ValueError(f"Missing video or calibration raster mismatch: {spec['video']}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Each recording needs a known constant frame rate")
            if captures and abs(fps - rate) > .001:
                raise ValueError("Synchronize files to a common frame rate before reconstruction")
            rate = fps
            pose = UprightPoseEstimator(complexity=1, frame_width=cam.size[0], frame_height=cam.size[1])
            resources.callback(pose.close)
            if not pose.available:
                raise RuntimeError("MediaPipe pose model unavailable")
            cameras.append(cam)
            captures.append(cap)
            estimators.append(pose)
        last = [None] * len(cameras)
        while True:
            frames = [cap.read() for cap in captures]
            if not any(ok for ok, _ in frames):
                break
            if not all(ok for ok, _ in frames):
                raise ValueError("Views have unequal frame counts")
            observations = []
            for index, (pose, (_, frame)) in enumerate(zip(estimators, frames)):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                last[index] = pose.consensus(rgb, last[index])
                observation = last[index]
                observations.append(observation.reshape(33, 4) if observation is not None else np.zeros((33, 4)))
            joints, support, residual = triangulate(cameras, observations)
            xyz.append(joints)
            counts.append(support)
            errors.append(residual)
    if not xyz:
        raise ValueError("No synchronized frames decoded")
    with output.open("xb") as stream:
        ref = cameras[0]
        np.savez_compressed(stream, reference_sha256=video_digest(manifest.parent / specs[0]["video"]),
                            K=ref.K, R=ref.R, t=ref.t, size=ref.size, distortion=ref.distortion, xyz_m=xyz,
                            supporting_views=counts, rms_px=errors, time_s=np.arange(len(xyz)) / rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    reconstruct(**vars(parser.parse_args()))
