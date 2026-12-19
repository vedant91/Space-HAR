"""Project Sculta payload silhouettes and a tracked glove onto BAS camera plates."""
import json
import re
import struct
from pathlib import Path

import cv2
import numpy as np

from pipeline.transfer import DICT, CODES

NEGATIVES = ("place", "drift", "hold", "reach", "turn", "carry", "release")


def marker(code, width):
    return cv2.aruco.generateImageMarker(DICT, code, width)


def meshes(path):
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20+length])
    for mesh in gltf["meshes"]:
        index = mesh["primitives"][0]["attributes"]["POSITION"]
        a = gltf["accessors"][index]
        view = gltf["bufferViews"][a["bufferView"]]
        offset = 28 + length + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        points = np.frombuffer(data, "<f4", 3*a["count"], offset).reshape(-1, 3)
        if not np.allclose(np.ptp(points, axis=0), [.18,.095,.13]):
            raise ValueError("Expected the Sculta 180 mm payload pair")
        yield mesh["name"], (points - points.mean(0))[:, [0,2]] / .08


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class Twin:
    def __init__(self, take, glb):
        self.mesh = dict(meshes(glb))
        self.plates = [cv2.resize(cv2.imread(str(take / view / "0000.png")), (480, 320))
                       for view in ("front", "side", "top", "bottom")]
        truth = np.load(take / "truth_m.npy")
        # Use both wrist reach profiles, normalized to the rack approach distance.
        lengths = np.linalg.norm(np.diff(truth[:5, 15:17], axis=0), axis=2)
        self.progress = np.vstack([np.zeros(2), lengths.cumsum(0)]) / lengths.sum(0)
        protocol = Path("blender/bas_har/protocol.py").read_text()
        self.drag = float(re.search(r"^CABIN_DRAG = ([.0-9]+)", protocol, re.M)[1])
        self.tiles = {i: cv2.cvtColor(marker(i, 120), cv2.COLOR_GRAY2BGR) for i in CODES}

    def trajectory(self, kind, rng, demo=False):
        t = np.linspace(0, 1, 11)
        phase = t ** (1 if demo else rng.uniform(.87, 1.15))
        reach = np.interp(phase, np.linspace(0,.4,5), self.progress[:,rng.integers(2)])
        hold = 1.82 if demo else rng.uniform(1.72, 1.98)
        distance = 1.6 if demo else rng.uniform(1.2, 2.1)
        gap = np.full(11, hold)
        angle = np.zeros(11)
        box = np.zeros(11)
        if kind in ("pick","reach"):
            gap += (1-reach)*1.6
            if kind == "pick":
                box = distance * (.5-.5*np.cos(np.pi*np.clip((phase-.35)/.65,0,1)))
        elif kind in ("check","turn"):
            angle = np.clip(np.minimum(phase,1-phase)*3,0,1)
            angle *= rng.choice([-1,1]) * (rng.uniform(.95,1.6) if kind=="check" else .46)
        elif kind in ("throw","release","place"):
            # Accelerate together, then integrate free drift at 10 Hz.
            v = .46 if demo else rng.uniform(.38,.53)
            speed = v*np.clip((phase[1:]-.22)/.38,0,1)
            if kind == "release":
                speed[:6] = 0
            speed[6:] = 0 if kind == "place" else v*self.drag**(3*np.arange(4))
            box[1:] = speed.cumsum()
            gap[7:] += v*np.arange(1,5)
        elif kind in ("carry","drift"):
            box = 2*t
            if kind == "drift":
                gap += 1.4
        elif kind != "hold":
            raise ValueError(kind)
        return np.stack([box, gap, angle], axis=1)

    def frame(self, color, pose, roll, scale, plate, rng, noise=True):
        box, gap, angle = pose
        img = self.plates[plate].copy()
        axis = rotation(roll)
        center = np.array([240,160])+axis[:,0]*scale*box
        hand = center-axis[:,0]*gap*scale
        if noise:
            center += rng.normal(0,.6,2)
            hand += rng.normal(0,.85,2)
            angle += rng.normal(0,.021)
        basis = rotation(angle+roll)
        paint = (20,30,210) if color=="red" else (225,225,225)
        hull = cv2.convexHull(np.rint(center+self.mesh[color]@basis.T*scale).astype('i'))
        cv2.fillConvexPoly(img,hull,paint)
        cv2.circle(img,tuple(hand.round().astype(int)),int(scale*.65),(95,90,80),-1)
        square = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        for code, pos, rot, size in ((11 if color=="red" else 12, center, basis, scale),
                                      (13,hand,axis,scale*.75)):
            border = pos + square @ rot.T * size*.62
            cv2.fillConvexPoly(img, border.round().astype('i'), (255,255,255))
            mat = np.column_stack([rot*size/120, pos-rot@np.array([.5,.5])*size])
            cv2.warpAffine(self.tiles[code],mat,(480,320),dst=img,borderMode=cv2.BORDER_TRANSPARENT)
        return img
