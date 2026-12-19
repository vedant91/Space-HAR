"""Triangulate a single tracked crew member in a calibrated station frame (metres)."""
from itertools import combinations
import hashlib

import cv2
import numpy as np


class CalibratedView:
    def __init__(self, K, R, t, size, distortion=()):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        self.R = np.asarray(R, dtype=float).reshape(3, 3)
        self.t = np.asarray(t, dtype=float).reshape(3)
        self.size = tuple(size)
        self.distortion = np.asarray(distortion, dtype=float).ravel()
        if (not all(np.isfinite(a).all() for a in (self.K, self.R, self.t, self.distortion))
                or not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.R), 1, atol=1e-5)
                or not np.allclose(self.K[2], [0, 0, 1]) or min(self.K[0, 0], self.K[1, 1]) <= 0
                or len(self.size) != 2 or min(self.size) <= 0):
            raise ValueError("Invalid intrinsics, world-to-camera transform or image size")
        self.projection = self.K @ np.column_stack((self.R, self.t))
        self.center = -self.R.T @ self.t


def fit(rows):
    _, _, vh = np.linalg.svd(rows.reshape(-1, 4))
    point = vh[-1]
    return point[:3] / point[3] if abs(point[3]) > 1e-9 else None


def residual(point, projections, uv, valid):
    projected = projections[:, :, :3] @ point + projections[:, :, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - uv, axis=1)
    return np.where(valid & (projected[:, 2] > 0), error, np.inf)


def triangulate(cameras, observations, tolerance_px=6.0):
    """Return XYZ, supporting camera count and RMS residual in undistorted pixels."""
    poses = np.asarray(observations, dtype=float)
    if len(cameras) < 2 or poses.shape != (len(cameras), 33, 4):
        raise ValueError("Expected synchronized observations from at least two cameras")
    pixels = []
    for cam, pose in zip(cameras, poses):
        xy = np.ascontiguousarray(pose[:, :2] * cam.size)
        pixels.append(cv2.undistortPoints(xy[:, None], cam.K, cam.distortion, P=cam.K)[:, 0])
    pixels = np.array(pixels)
    projs = np.stack([cam.projection for cam in cameras])
    xyz = np.full((33, 3), np.nan)
    support = np.zeros(33, dtype=int)
    rms = np.full(33, np.nan)
    for j in range(33):
        uv = pixels[:, j]
        conf = poses[:, j, 3]
        valid = (conf >= .5) & np.isfinite(conf) & np.isfinite(uv).all(axis=1)
        valid &= ((poses[:, j, :2] >= 0) & (poses[:, j, :2] <= 1)).all(axis=1)
        rows = (uv[:, :, None] * projs[:, 2:3] - projs[:, :2]) * np.sqrt(conf.clip(0, 1))[:, None, None]
        best = (0, -np.inf)
        for a, b in combinations(np.flatnonzero(valid), 2):
            point = fit(rows[[a, b]])
            if point is None:
                continue
            ids = np.flatnonzero(residual(point, projs, uv, valid) <= tolerance_px)
            if a not in ids or b not in ids:
                continue
            point = fit(rows[ids])
            if point is None:
                continue
            u, v = point - cameras[a].center, point - cameras[b].center
            if np.linalg.norm(np.cross(u, v)) <= np.sin(np.deg2rad(3)) * np.linalg.norm(u) * np.linalg.norm(v):
                continue
            errors = residual(point, projs, uv, valid)[ids]
            if errors.max() > tolerance_px:
                continue
            error = float(np.sqrt(np.mean(errors**2)))
            rank = (len(ids), -error)
            if rank > best:
                xyz[j], support[j], rms[j], best = point, len(ids), error, rank
    return xyz, support, rms


def video_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ReconstructedTrack:
    def __init__(self, path, video):
        with np.load(path) as track:
            if str(track["reference_sha256"]) != video_digest(video):
                raise ValueError("Track reference video differs from playback video")
            self.xyz = track["xyz_m"]
            self.support = track["supporting_views"]
            self.cam = CalibratedView(track["K"], track["R"], track["t"], track["size"], track["distortion"])
        if self.xyz.shape != (len(self.support), 33, 3) or self.support.shape[1:] != (33,):
            raise ValueError("Invalid multiview joint track")

    def frame(self, index):
        image = np.zeros((33, 4))
        pose = np.zeros((33, 4))
        if 0 <= index < len(self.xyz):
            camera = self.xyz[index] @ self.cam.R.T + self.cam.t
            seen = (self.support[index] >= 2) & np.isfinite(camera).all(1) & (camera[:, 2] > 0)
            if seen.any():
                pixels, _ = cv2.projectPoints(camera[seen], np.zeros(3), np.zeros(3),
                                               self.cam.K, self.cam.distortion)
                image[seen, :2] = pixels.reshape(-1, 2) / self.cam.size
                image[seen, 3] = 1
                pose[seen, :3] = camera[seen] * [1, -1, -1]
                pose[seen, 3] = 1
        return image, pose
