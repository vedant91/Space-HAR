"""
Per-frame ground truth in exactly the format the HAR pipeline consumes.

What comes out of here is the reason the Blender work is worth doing at all.
For every rendered frame we can state, exactly:

  * where all 33 MediaPipe pose landmarks are, in MediaPipe's own normalised
    image convention (so a 132-dim feature vector is directly comparable
    with what `mp.solutions`/Tasks returns on the same frame);
  * whether each landmark is actually visible or occluded, by ray-casting
    the real geometry rather than asserting it;
  * the true pixel bounding box and visible fraction of the red box, the
    yellow box and the main container.

Those last two are what let the project finally measure the things it
currently only asserts:

  - MediaPipe's own landmark error, by comparing its output on the rendered
    frame against this ground truth. The repo has never measured this - the
    simulation injects ground-truth pose straight into the LSTM
    (`run_pipeline_on_clip(inject_pose=True)`), so the camera-to-pose stage
    is untested.
  - Real HSV detector recall, against true boxes. The current 1.0 is
    tautological: `simulation/renderer.py` paints the boxes in colours
    chosen to sit inside the detector's own thresholds, on top of everything
    else so nothing can occlude them.

MediaPipe landmark conventions reproduced here:
  x, y   normalised to the image, origin at TOP-left, y increasing downward
  z      depth relative to the hip midpoint, in roughly the same units as x,
         negative toward the camera
  visibility  0..1
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from .astronaut import BONES

NUM_LANDMARKS = 33

# ── Landmark -> rig definition ───────────────────────────────────────────────
# Each entry is (bone, end, offset). `end` picks the bone's head, tail or
# middle; offset, in the crew's rest frame (see _bone_point), places the
# landmarks that have no bone of their own (face, fingers, heel).
#
# The .L bones are the ones on -X, which is the crew member's own LEFT
# (see astronaut.py's frame note) - so they map to MediaPipe's *left*
# indices. Getting this backwards silently mirrors every exported label,
# and would not show up as an error anywhere downstream.

_HEAD_R = 0.135

LANDMARKS: List[Tuple[str, str, Tuple[float, float, float]]] = [
    ("head", "mid", (0.000, _HEAD_R, 0.010)),           # 0  nose
    ("head", "mid", (-0.028, _HEAD_R * 0.88, 0.050)),   # 1  left eye inner
    ("head", "mid", (-0.045, _HEAD_R * 0.86, 0.052)),   # 2  left eye
    ("head", "mid", (-0.062, _HEAD_R * 0.82, 0.050)),   # 3  left eye outer
    ("head", "mid", (0.028, _HEAD_R * 0.88, 0.050)),    # 4  right eye inner
    ("head", "mid", (0.045, _HEAD_R * 0.86, 0.052)),    # 5  right eye
    ("head", "mid", (0.062, _HEAD_R * 0.82, 0.050)),    # 6  right eye outer
    ("head", "mid", (-0.115, 0.010, 0.030)),            # 7  left ear
    ("head", "mid", (0.115, 0.010, 0.030)),             # 8  right ear
    ("head", "mid", (-0.030, _HEAD_R * 0.90, -0.048)),  # 9  mouth left
    ("head", "mid", (0.030, _HEAD_R * 0.90, -0.048)),   # 10 mouth right

    ("upperarm.L", "head", (0.0, 0.0, 0.0)),            # 11 left shoulder
    ("upperarm.R", "head", (0.0, 0.0, 0.0)),            # 12 right shoulder
    ("forearm.L", "head", (0.0, 0.0, 0.0)),             # 13 left elbow
    ("forearm.R", "head", (0.0, 0.0, 0.0)),             # 14 right elbow
    ("hand.L", "head", (0.0, 0.0, 0.0)),                # 15 left wrist
    ("hand.R", "head", (0.0, 0.0, 0.0)),                # 16 right wrist
    # The palm faces forward at rest, so the thumb is on the outside and the
    # pinky nearest the body.
    ("hand.L", "tail", (0.030, 0.012, 0.0)),            # 17 left pinky
    ("hand.R", "tail", (-0.030, 0.012, 0.0)),           # 18 right pinky
    ("hand.L", "tail", (-0.018, 0.022, 0.0)),           # 19 left index
    ("hand.R", "tail", (0.018, 0.022, 0.0)),            # 20 right index
    ("hand.L", "mid", (-0.030, 0.026, 0.0)),            # 21 left thumb
    ("hand.R", "mid", (0.030, 0.026, 0.0)),             # 22 right thumb

    ("thigh.L", "head", (0.0, 0.0, 0.0)),               # 23 left hip
    ("thigh.R", "head", (0.0, 0.0, 0.0)),               # 24 right hip
    ("shin.L", "head", (0.0, 0.0, 0.0)),                # 25 left knee
    ("shin.R", "head", (0.0, 0.0, 0.0)),                # 26 right knee
    ("foot.L", "head", (0.0, 0.0, 0.0)),                # 27 left ankle
    ("foot.R", "head", (0.0, 0.0, 0.0)),                # 28 right ankle
    ("foot.L", "head", (0.0, -0.045, 0.0)),             # 29 left heel
    ("foot.R", "head", (0.0, -0.045, 0.0)),             # 30 right heel
    ("foot.L", "tail", (0.0, 0.030, 0.0)),              # 31 left foot index
    ("foot.R", "tail", (0.0, 0.030, 0.0)),              # 32 right foot index
]

LEFT_HIP, RIGHT_HIP = 23, 24

# Visibility levels. MediaPipe's `visibility` is a model confidence, not a
# hard occlusion flag, so an occluded-but-inferable landmark keeps a
# non-trivial value rather than dropping to zero - that is what the real
# detector reports, and training against a hard 0/1 would teach the sequence
# model a signal MediaPipe never produces.
VIS_CLEAR = 0.97
VIS_OCCLUDED = 0.32
VIS_OFFSCREEN = 0.04

# How deep inside its own body part a joint can sit (helmet, hips).
SELF_SURFACE_M = 0.16
# Body parts that show a joint: the bone itself and the one it hangs from.
PART_OF = {bone: {bone, parent} | ({"chest"} if bone.startswith("upperarm") else set())
           for bone, (_head, _tail, parent) in BONES.items()}
# Where on each face of a box to test for visibility.
SURFACE_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)


def _bone_point(rig: bpy.types.Object, bone_name: str, end: str,
                offset: Sequence[float]) -> Vector:
    """World position of a point carried rigidly by a bone. `offset` is in the
    crew's rest frame (x right, y the way they face, z up), from the bone's
    head, tail or middle. It used to be read along the posed bone's own axes,
    which point backwards for the head: every nose and eye label sat on the
    back of the skull."""
    bone = rig.pose.bones.get(bone_name)
    if bone is None:
        return rig.matrix_world.translation.copy()

    rest = rig.data.bones[bone_name]
    if end == "head":
        base = rest.head_local
    elif end == "tail":
        base = rest.tail_local
    else:
        base = (rest.head_local + rest.tail_local) * 0.5
    follow = bone.matrix @ rest.matrix_local.inverted()
    return rig.matrix_world @ (follow @ (base + Vector(offset)))


class GroundTruthSampler:
    """Samples landmark + payload ground truth for the current frame."""

    def __init__(self, scene: bpy.types.Scene, camera: bpy.types.Object,
                 rig: bpy.types.Object, payload: Dict):
        self.scene = scene
        self.body = body = next(child for child in rig.children if child.type == "MESH")
        # The bone each face of the body follows most.
        names = {g.index: g.name for g in body.vertex_groups}
        of_vertex = [names[max(v.groups, key=lambda g: g.weight).group] for v in body.data.vertices]
        self.face_bone = [of_vertex[f.vertices[0]] for f in body.data.polygons]
        self.camera = camera
        self.rig = rig
        self.payload = payload
        self.width = scene.render.resolution_x
        self.height = scene.render.resolution_y

    # ── projection ───────────────────────────────────────────────────────

    def _project(self, world: Vector) -> Tuple[float, float, float]:
        """World point -> (x, y, depth) with MediaPipe's top-left origin."""
        co = world_to_camera_view(self.scene, self.camera, world)
        return float(co.x), float(1.0 - co.y), float(co.z)

    def _first_hit(self, depsgraph, world: Vector):
        """(object name, face index, hit point) the camera sees towards `world`."""
        origin = self.camera.matrix_world.translation
        delta = world - origin
        hit, point, _normal, face, obj, _matrix = self.scene.ray_cast(
            depsgraph, origin, delta.normalized(), distance=delta.length + 0.005)
        return (obj.name, face, point) if hit else None

    def _landmark_visible(self, depsgraph, world: Vector, bone: str) -> bool:
        """Is the body part this landmark belongs to what the camera sees there?

        A landmark is a joint centre inside the body, so its own limb is always
        in the way: that counts as visible, up to SELF_SURFACE_M. Anything else
        in front (a box, the rack, the other arm, the torso) hides it. It used
        to count as visible whenever the hit was within 16 cm, whatever it was,
        so a wrist behind a box or behind the chest was labelled as seen.
        """
        hit = self._first_hit(depsgraph, world)
        if hit is None:
            return True
        name, face, point = hit
        return (name == self.body.name and self.face_bone[face] in PART_OF[bone]
                and (point - world).length <= SELF_SURFACE_M)

    def _visible_share(self, depsgraph, obj) -> float:
        """Share of a box's camera-facing surface that the camera really sees."""
        origin = self.camera.matrix_world.translation
        low, high = Vector(obj.bound_box[0]), Vector(obj.bound_box[6])
        size, matrix = high - low, obj.matrix_world
        seen = total = 0
        for axis in range(3):
            for end in (0.0, 1.0):
                normal = Vector((0.0, 0.0, 0.0))
                normal[axis] = 2.0 * end - 1.0
                normal = matrix.to_3x3() @ normal
                for a in SURFACE_GRID:
                    for b in SURFACE_GRID:
                        at = Vector((0.0, 0.0, 0.0))
                        at[axis], at[(axis + 1) % 3], at[(axis + 2) % 3] = end, a, b
                        point = matrix @ (low + Vector([size[i] * at[i] for i in range(3)]))
                        if normal.dot(origin - point) <= 0.0:
                            continue
                        total += 1
                        hit = self._first_hit(depsgraph, point)
                        seen += hit is not None and hit[0] == obj.name
        return seen / max(total, 1)

    # ── pose ─────────────────────────────────────────────────────────────

    def sample_pose(self, depsgraph) -> Tuple[np.ndarray, np.ndarray]:
        """Return (features_132, world_xyz_33x3) for the current frame."""
        face = float(self.rig.get("face_scale", 1.0))
        world_pts: List[Vector] = [
            _bone_point(self.rig, bone, end, [v * face for v in off] if bone == "head" else off)
            for bone, end, off in LANDMARKS
        ]

        projected = [self._project(p) for p in world_pts]
        hip_depth = 0.5 * (projected[LEFT_HIP][2] + projected[RIGHT_HIP][2])

        # Convert metric depth difference into MediaPipe's x-like units: the
        # world width the frame spans at the hip plane.
        sensor_fit = self.camera.data.sensor_width
        focal = self.camera.data.lens
        frame_world_width = max(hip_depth * sensor_fit / max(focal, 1e-6), 1e-6)

        feats = np.zeros((NUM_LANDMARKS, 4), dtype=np.float32)
        for i, ((x, y, depth), world, (bone, _end, _offset)) in enumerate(zip(projected, world_pts, LANDMARKS)):
            feats[i, 0] = x
            feats[i, 1] = y
            feats[i, 2] = (depth - hip_depth) / frame_world_width

            on_screen = (-0.05 <= x <= 1.05) and (-0.05 <= y <= 1.05) and depth > 0.0
            if not on_screen:
                feats[i, 3] = VIS_OFFSCREEN
            elif self._landmark_visible(depsgraph, world, bone):
                feats[i, 3] = VIS_CLEAR
            else:
                feats[i, 3] = VIS_OCCLUDED

        world_arr = np.array([[p.x, p.y, p.z] for p in world_pts], dtype=np.float32)
        return feats.reshape(-1), world_arr

    # ── payload ──────────────────────────────────────────────────────────

    def sample_payload(self, depsgraph) -> Dict:
        """True pixel bbox + visible fraction for each detector target."""
        out: Dict[str, Dict] = {}
        for key, obj in (("red_box", self.payload["red"]),
                         ("yellow_box", self.payload["yellow"]),
                         ("main_box", self.payload["container"])):
            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            projected = [self._project(p) for p in corners]
            xs = [p[0] for p in projected]
            ys = [p[1] for p in projected]
            in_front = all(p[2] > 0.0 for p in projected)
            frac = self._visible_share(depsgraph, obj)

            x1 = max(0.0, min(xs)) * self.width
            x2 = min(1.0, max(xs)) * self.width
            y1 = max(0.0, min(ys)) * self.height
            y2 = min(1.0, max(ys)) * self.height
            on_screen = in_front and x2 > x1 and y2 > y1

            out[key] = {
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "visible_fraction": round(frac, 3),
                # The detector is expected to find it only when a real,
                # unoccluded patch of colour is on screen. 0.15 is the
                # smallest fraction that still yields a contour above
                # MIN_BOX_AREA_PX at 1280x720.
                "visible": bool(on_screen and frac >= 0.15),
                "on_screen": bool(on_screen),
            }
        return out


def collect_take(scene: bpy.types.Scene, camera: bpy.types.Object,
                 rig: bpy.types.Object, payload: Dict,
                 labels: Sequence[int],
                 frame_start: int, frame_end: int,
                 progress_every: int = 0, stride: int = 1) -> Dict:
    """Step the timeline and sample ground truth for every frame.

    Returns arrays aligned frame-for-frame with the rendered images, so a
    caller can render and sample in the same pass without re-deriving which
    frame is which.
    """
    sampler = GroundTruthSampler(scene, camera, rig, payload)

    poses: List[np.ndarray] = []
    worlds: List[np.ndarray] = []
    payloads: List[Dict] = []

    for idx, frame in enumerate(range(frame_start, frame_end + 1, stride)):
        scene.frame_set(frame)
        # Re-fetch the depsgraph after frame_set: the cached one still holds
        # the previous frame's evaluated transforms, which would offset every
        # ray-cast occlusion test by one frame.
        depsgraph = bpy.context.evaluated_depsgraph_get()
        feats, world = sampler.sample_pose(depsgraph)
        poses.append(feats)
        worlds.append(world)
        payloads.append(sampler.sample_payload(depsgraph))
        if progress_every and idx % progress_every == 0:
            print(f"  ground truth {idx + 1}/{frame_end - frame_start + 1}", flush=True)

    return {
        "pose_2d": np.stack(poses, axis=0),
        "pose_world": np.stack(worlds, axis=0),
        "payload": payloads,
        "labels": np.array(list(labels[::stride][:len(poses)]), dtype=np.int64),
    }
