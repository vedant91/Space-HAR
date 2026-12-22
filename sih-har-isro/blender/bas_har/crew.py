"""
Shirt-sleeve crew member: how people actually work inside a station.

Same skeleton, IK, motion and labels as the pressure suit in astronaut.py;
only the surface differs. The suit is rigid shells, one bone each. A clothed
body is not, so each part here is a union of simple volumes fused into one
smooth surface, and its vertices follow the two nearest bones.

What varies per take (`appearance`): skin, hair, shirt, trousers, bare hands
or thin lab gloves. Hands have five separate fingers in a light grip, because
hand trackers look for fingers.

Hands hang with the palm facing forward (+Y): the thumb is on the outside,
then index to pinky towards the body.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import bpy
from mathutils import Matrix, Vector

from . import common as C
from . import materials as M

SKIN = ("#F0C9A8", "#E0AC82", "#C58C5E", "#9A6440", "#6B4429", "#4A2F20")
HAIR = ("#15110F", "#2B1C14", "#4A3020", "#7A5A38", "#8C8984", None)          # None: bald
SHIRT = ("#1D2B4A", "#7C1F24", "#1F6470", "#5B6066", "#17181A", "#3C5A3A", "#C9CCD0")
TROUSERS = ("#8A7A5C", "#1E2638", "#4B4F55", "#2A2A2C")
GLOVES = (None, None, None, "#3E86C8", "#E9E9EC")                             # None: bare hands


def appearance(seed: int) -> Dict:
    """Drawn apart from the motion's random stream, so changing the outfit of a
    take never changes its performance."""
    rng = random.Random(seed * 7919 + 13)
    return {"skin": rng.choice(SKIN), "hair": rng.choice(HAIR), "shirt": rng.choice(SHIRT),
            "trousers": rng.choice(TROUSERS), "gloves": rng.choice(GLOVES), "long_sleeves": rng.random() < 0.35}


def _capsule(name, a, b, ra, rb, coll):
    """A tapered capsule from a to b."""
    a, b = Vector(a), Vector(b)
    axis = b - a
    obj = C.capsule(name, radius=1.0, length=1.0, segments=24, rings=8, collection=coll)
    top = max(v.co.z for v in obj.data.vertices)
    for v in obj.data.vertices:
        t = min(max(v.co.z / (top - 1.0) * 0.5 + 0.5, 0.0), 1.0) if top > 1.0 else 0.5
        r = ra + (rb - ra) * t
        cap = v.co.z - (top - 1.0) if v.co.z > top - 1.0 else v.co.z + (top - 1.0) if v.co.z < 1.0 - top else 0.0
        v.co = Vector((v.co.x * r, v.co.y * r, (t - 0.5) * axis.length + cap * r))
    obj.data.transform(Matrix.Translation((a + b) / 2) @ axis.to_track_quat("Z", "Y").to_matrix().to_4x4())
    return obj


def _ball(name, centre, radii, coll):
    obj = C.capsule(name, radius=1.0, length=0.0001, segments=28, rings=12, collection=coll)
    obj.data.transform(Matrix.Translation(centre) @ Matrix.Diagonal((*radii, 1.0)))
    return obj


def _fuse(name, parts, voxel, smooth, material, coll):
    """Fuse overlapping volumes into one smooth surface."""
    obj = C.join(parts, name)
    remesh = obj.modifiers.new("fuse", "REMESH")
    remesh.mode, remesh.voxel_size = "VOXEL", voxel
    soft = obj.modifiers.new("soft", "SMOOTH")
    soft.factor, soft.iterations = 0.5, smooth
    C.apply_all(obj)
    obj.data.materials.clear()
    C.assign_material(obj, material)
    for face in obj.data.polygons:
        face.material_index = 0
        face.use_smooth = True
    return obj


def _weight(obj, bones, blend=0.045):
    """Follow the two nearest of `bones`, blended over `blend` metres at the
    joint between them and rigidly elsewhere."""
    from .astronaut import BONES
    ends = {b: (Vector(BONES[b][0]), Vector(BONES[b][1])) for b in bones}

    def distance(p, seg):
        a, b = seg
        d = b - a
        t = min(max((p - a).dot(d) / d.length_squared, 0.0), 1.0)
        return (p - (a + d * t)).length
    groups = {b: obj.vertex_groups.new(name=b) for b in bones}
    for v in obj.data.vertices:
        near = sorted((distance(v.co, seg), b) for b, seg in ends.items())[:2]
        share = 1.0 if len(near) == 1 else min(max(0.5 + (near[1][0] - near[0][0]) / blend / 2, 0.5), 1.0)
        groups[near[0][1]].add([v.index], share, "REPLACE")
        if share < 1.0:
            groups[near[1][1]].add([v.index], 1.0 - share, "REPLACE")


def _hand(side: str, material, coll):
    from .astronaut import BONES
    head, tail = Vector(BONES[f"hand.{side}"][0]), Vector(BONES[f"hand.{side}"][1])
    along = (tail - head).normalized()
    palm_side = (Vector((0, 1, 0)) - along * along.y).normalized()            # the way the palm faces
    out = along.cross(palm_side)
    outward = out if out.x * (-1 if side == "L" else 1) > 0 else -out         # towards the thumb

    def at(length, across, lift=0.0):
        return head + along * length + outward * across + palm_side * lift
    parts = [_capsule("wrist", at(-0.03, 0), at(0.02, 0), 0.027, 0.029, coll)]
    for k in range(5):                                                        # palm: five bars, flat
        x = 0.030 - k * 0.015
        parts.append(_capsule(f"palm{k}", at(0.022, x * 0.75), at(0.088, x), 0.015, 0.014, coll))
    curl = (0.0, math.radians(28), math.radians(62))
    for k, (x, scale) in enumerate(((0.031, 0.94), (0.010, 1.0), (-0.011, 0.95), (-0.031, 0.78))):
        p, spread = at(0.090, x), x * 0.10
        for j, (bone_len, r) in enumerate(((0.040, 0.0098), (0.026, 0.0088), (0.021, 0.0080))):
            step = (along * math.cos(curl[j]) + palm_side * math.sin(curl[j]) + outward * spread).normalized()
            q = p + step * bone_len * scale
            parts.append(_capsule(f"finger{k}{j}", p, q, r, r * 0.94, coll))
            p = q
    t0, t1 = at(0.028, 0.030, 0.006), at(0.064, 0.058, 0.022)
    parts += [_capsule("thumb0", t0, t1, 0.0145, 0.0115, coll),
              _capsule("thumb1", t1, at(0.093, 0.064, 0.036), 0.0112, 0.0092, coll)]
    return _fuse(f"hand.{side}", parts, 0.0032, 4, material, coll)


def build_segments(look: Dict, coll) -> List[Tuple[bpy.types.Object, None]]:
    """The whole body as weighted meshes in the skeleton's rest pose."""
    from .astronaut import BONES
    skin = M.pbr("crew_skin", M.hex_rgb(look["skin"]), roughness=0.55)
    shirt = M.fabric("crew_shirt", M.hex_rgb(look["shirt"]), roughness=0.9, sheen=0.2)
    trousers = M.fabric("crew_trousers", M.hex_rgb(look["trousers"]), roughness=0.9, sheen=0.2)
    dark = M.pbr("crew_dark", M.hex_rgb("#1A1513"), roughness=0.4)
    white = M.pbr("crew_eye", M.hex_rgb("#EDEBE6"), roughness=0.3)
    lip = M.pbr("crew_lip", M.hex_rgb(look["skin"]), roughness=0.45)
    lip.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = [
        c * f for c, f in zip(M.hex_rgb(look["skin"]), (0.75, 0.45, 0.42, 1.0))]
    socks = M.fabric("crew_socks", M.hex_rgb("#D8D8D6"), roughness=0.95, sheen=0.1)
    hands = skin if look["gloves"] is None else M.pbr("crew_gloves", M.hex_rgb(look["gloves"]), roughness=0.35)
    out = []

    def add(obj, bones, **kw):
        _weight(obj, bones, **kw)
        out.append((obj, None))

    def bone(name):
        return BONES[name][0], BONES[name][1]
    torso = [_ball("chest", (0, 0.004, 0.355), (0.155, 0.105, 0.145), coll), _ball("belly", (0, 0.008, 0.185), (0.132, 0.098, 0.150), coll),
             _ball("hem", (0, 0.004, 0.055), (0.145, 0.105, 0.075), coll), _capsule("yoke", (-0.150, -0.004, 0.440), (0.150, -0.004, 0.440), 0.058, 0.058, coll),
             _capsule("collar", (0, -0.004, 0.44), (0, 0, 0.485), 0.075, 0.062, coll)]
    add(_fuse("shirt", torso, 0.009, 6, shirt, coll), ["pelvis", "spine", "chest"])
    # Sleeves are separate from the body of the shirt: arms hang against the
    # torso at rest, and one fused surface would tear when they lift.
    for side in ("L", "R"):
        a, b = map(Vector, bone(f"upperarm.{side}"))
        c, d = map(Vector, bone(f"forearm.{side}"))
        sleeve = [_ball("cap", a, (0.062, 0.060, 0.058), coll),
                  _capsule("sleeve", a, b if look["long_sleeves"] else a.lerp(b, 0.62), 0.058, 0.050, coll)]
        if look["long_sleeves"]:
            sleeve.append(_capsule("cuff", c, c.lerp(d, 0.86), 0.048, 0.036, coll))
        add(_fuse(f"sleeve.{side}", sleeve, 0.008, 5, shirt, coll), [f"upperarm.{side}", f"forearm.{side}"])
    legs = [_ball("seat", (0, -0.004, -0.010), (0.150, 0.112, 0.095), coll)]
    for side in ("L", "R"):
        a, b = bone(f"thigh.{side}")
        c, d = bone(f"shin.{side}")
        legs += [_capsule(f"t.{side}", a, b, 0.082, 0.056, coll), _capsule(f"s.{side}", c, d, 0.057, 0.043, coll)]
    add(_fuse("trousers", legs, 0.010, 6, trousers, coll), ["pelvis", *[f"{b}.{s}" for s in ("L", "R") for b in ("thigh", "shin")]])
    for side, sx in (("L", -1), ("R", 1)):
        a, b = map(Vector, bone(f"upperarm.{side}"))
        c, d = map(Vector, bone(f"forearm.{side}"))
        arm = [_capsule("ua", a.lerp(b, 0.3), b, 0.046, 0.040, coll), _capsule("fa", c, c.lerp(d, 0.45), 0.040, 0.038, coll),
               _capsule("fb", c.lerp(d, 0.45), d, 0.038, 0.026, coll)]
        add(_fuse(f"arm.{side}", arm, 0.007, 5, skin, coll), [f"upperarm.{side}", f"forearm.{side}"])
        add(_hand(side, hands, coll), [f"hand.{side}"])
        foot = [_capsule("f0", (sx * 0.105, 0.0, -0.880), (sx * 0.105, 0.0, -0.905), 0.042, 0.044, coll),
                _capsule("f1", (sx * 0.105, -0.015, -0.915), (sx * 0.108, 0.155, -0.925), 0.036, 0.034, coll)]
        add(_fuse(f"foot.{side}", foot, 0.009, 4, socks, coll), [f"foot.{side}"])

    face = [_ball("skull", (0, -0.006, 0.690), (0.076, 0.096, 0.098), coll), _ball("cheeks", (0, 0.024, 0.640), (0.064, 0.072, 0.072), coll),
            _ball("chin", (0, 0.052, 0.588), (0.034, 0.036, 0.030), coll), _capsule("nose", (0, 0.088, 0.680), (0, 0.108, 0.647), 0.009, 0.014, coll),
            _ball("ear.L", (-0.078, -0.004, 0.660), (0.012, 0.020, 0.030), coll), _ball("ear.R", (0.078, -0.004, 0.660), (0.012, 0.020, 0.030), coll),
            _capsule("brow", (-0.040, 0.076, 0.704), (0.040, 0.076, 0.704), 0.013, 0.013, coll), _capsule("neck", (0, -0.006, 0.44), (0, 0.0, 0.61), 0.056, 0.053, coll)]
    add(_fuse("face", face, 0.0055, 4, skin, coll), ["neck", "head"], blend=0.06)

    def feature(name, obj, material):
        C.assign_material(obj, material)
        C.shade_smooth(obj, 60.0)
        add(obj, ["head"])
    for sx in (-1, 1):
        feature("eye", _ball("eye", (sx * 0.031, 0.083, 0.682), (0.0135, 0.008, 0.0085), coll), white)
        feature("iris", _ball("iris", (sx * 0.031, 0.0895, 0.682), (0.0062, 0.0035, 0.0065), coll), dark)
        feature("eyebrow", _capsule("eyebrow", (sx * 0.018, 0.0885, 0.704), (sx * 0.046, 0.0795, 0.706), 0.0042, 0.0032, coll), dark)
    feature("mouth", _capsule("mouth", (-0.021, 0.0885, 0.614), (0.021, 0.0885, 0.614), 0.0058, 0.0058, coll), lip)
    if look["hair"]:
        hair_mat = M.fabric("crew_hair", M.hex_rgb(look["hair"]), roughness=0.8, sheen=0.3)
        hair = [_ball("h0", (0, -0.020, 0.708), (0.083, 0.093, 0.093), coll), _ball("h1", (0, -0.050, 0.665), (0.074, 0.062, 0.080), coll)]
        add(_fuse("hair", hair, 0.006, 3, hair_mat, coll), ["head"])
    return out
