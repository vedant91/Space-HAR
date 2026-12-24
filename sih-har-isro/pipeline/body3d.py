"""
Skeleton-driven 3D body: 2D joints in, posed and shaded human mesh out.

    lift    17 image joints -> 19 3D joints        (models/body_lifter.npz)
    pose    3D joints -> skinned mesh vertices     (BodyMesh)
    render  vertices -> shaded pixels + alpha      (render_mesh)

The body is our own (tools/build_body_mesh.py builds it from simple volumes), so
there is no licensed body model (SMPL etc.), and no GPU or OpenGL dependency:
numpy only. Image x/y of every observed joint pass through the lift unchanged,
so the mesh sits on the drawn skeleton by construction; only depth, and the
joints nobody can see, are estimated.

Display only. Nothing here reaches the step classifier.

Axes everywhere: x image-right, y image-down, z away from the camera.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"
WEIGHTS = MODELS / "body_lifter.npz"        # train/train_body_lifter.py
MESH = MODELS / "body_mesh.npz"             # tools/build_body_mesh.py

# COCO-17 order plus toes.
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = range(11)
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN, L_TOE, R_TOE = range(11, 19)
NJ = 19

# Rest skeleton in metres: facing the camera (-z), arms 45 degrees down, legs apart so they mesh separately.
REST = np.zeros((NJ, 3))
for _l, _p in {L_EYE: (.032, -.675, -.085), L_EAR: (.075, -.655, .005), L_SH: (.18, -.47, .01),
               L_EL: (.375, -.275, .015), L_WR: (.55, -.10, 0), L_HIP: (.095, .02, 0),
               L_KN: (.162, .445, -.005), L_AN: (.228, .86, .015), L_TOE: (.25, .918, -.16)}.items():
    REST[_l], REST[_l + 1] = _p, (-_p[0], _p[1], _p[2])
REST[NOSE] = 0, -.645, -.115

BONES = ("pelvis", "spine", "chest", "head", "l_uarm", "l_farm", "l_hand", "r_uarm", "r_farm", "r_hand",
         "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot")
B = {n: i for i, n in enumerate(BONES)}
# A bone counts as observed (drawn solid) when each of its groups here has a joint that was seen.
SEEN = (((L_HIP,), (R_HIP,)), ((L_SH, R_SH), (L_HIP, R_HIP)), ((L_SH,), (R_SH,)), ((L_SH, R_SH), (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)),
        ((L_SH,), (L_EL,)), ((L_EL,), (L_WR,)), ((L_WR,),), ((R_SH,), (R_EL,)), ((R_EL,), (R_WR,)), ((R_WR,),),
        ((L_HIP,), (L_KN,)), ((L_KN,), (L_AN,)), ((L_AN,),), ((R_HIP,), (R_KN,)), ((R_KN,), (R_AN,)), ((R_AN,),))
# Where two bones meet, plain linear skinning pinches the skin as the joint bends. The weight a vertex gives to both
# goes to a helper bone turned half way between them.
BENDS = np.array([(B[a], B[b]) for a, b in (("chest", "l_uarm"), ("chest", "r_uarm"), ("l_uarm", "l_farm"), ("r_uarm", "r_farm"),
                                            ("pelvis", "l_thigh"), ("pelvis", "r_thigh"), ("l_thigh", "l_shin"), ("r_thigh", "r_shin"))])


# ── lift ─────────────────────────────────────────────────────────────────

def close_up(xy, seen):
    """Head and both shoulders only, as a webcam on a desk shows. The network never learned this, so the body is the
    rest pose fitted to the shoulders; only what was seen is drawn solid."""
    across = xy[L_SH] - xy[R_SH]                       # the person's left, image right when they face the camera
    width = float(np.linalg.norm(across))
    if width < 1e-6:
        return None
    side, middle = across / width, (xy[L_SH] + xy[R_SH]) / 2
    down = np.array([-side[1], side[0]])
    out = REST * (width / (REST[L_SH, 0] - REST[R_SH, 0]))
    if down @ (middle - xy[:5][seen[:5]].mean(0)) < 0:  # down is away from the head; if not, they face away
        down, out[:, 2] = -down, -out[:, 2]
    out[:, :2] = middle + np.outer(out[:, 0], side) + np.outer(out[:, 1] - out[L_SH, 1], down)
    out[:17][seen, :2] = xy[seen]
    return out.astype(np.float32)


def encode(xy, seen, xp=np):
    """Batched 2D joints -> (network input, root, scale). Shared by training (xp=torch) and
    runtime: coordinates relative to the visible shoulders, in units of the visible body's spread."""
    m = seen * 1.0
    root = (xy[:, 5:7] * m[:, 5:7, None]).sum(1) / m[:, 5:7].sum(1).clip(1)[:, None]
    local = (xy - root[:, None]) * m[..., None]
    scale = ((local[:, 5:] ** 2).sum(-1).sum(1) / m[:, 5:].sum(1).clip(1)).clip(1e-12) ** .5
    return xp.concatenate([(local / scale[:, None, None]).reshape(len(xy), 34), m], 1), root, scale


# A joint nobody saw hangs on the first of these that has a place, at the offset the network expects.
HANGS_ON = ((L_SH, (R_SH,)), (R_SH, (L_SH,)), (L_EL, (L_SH,)), (R_EL, (R_SH,)), (L_WR, (L_EL,)), (R_WR, (R_EL,)),
            (L_HIP, (R_HIP, L_SH)), (R_HIP, (L_HIP, R_SH)), (L_KN, (L_HIP,)), (R_KN, (R_HIP,)), (L_AN, (L_KN,)), (R_AN, (R_KN,)),
            (L_TOE, (L_AN,)), (R_TOE, (R_AN,)), (NOSE, (L_EYE, R_EYE, L_EAR, R_EAR, L_SH)), (L_EAR, (R_EAR, NOSE)),
            (R_EAR, (L_EAR, NOSE)), (L_EYE, (NOSE,)), (R_EYE, (NOSE,)))


class Lifter:
    """17 image joints -> 19 joints with depth, in the unit of the input."""

    def __init__(self, path=WEIGHTS):
        with np.load(path) as z:
            self.w = {k: z[k].astype(np.float32) for k in z.files}

    def __call__(self, xy, seen):
        """None when too little is visible: no shoulder, or fewer than three body joints and not head with both shoulders."""
        xy, seen = np.asarray(xy, np.float32), np.asarray(seen, bool)
        if not seen[5:7].any() or seen[5:].sum() < 3:
            return close_up(xy, seen) if seen[5:7].all() and seen[:5].any() else None
        x, root, scale = encode(xy[None], seen[None])
        layer = lambda name, v: v @ self.w[name + ".weight"].T + self.w[name + ".bias"]
        h = np.maximum(layer("first", x.astype(np.float32)), 0)
        for i in range(sum(k.endswith(".0.weight") for k in self.w)):
            h = h + np.maximum(layer(f"blocks.{i}.1", np.maximum(layer(f"blocks.{i}.0", h), 0)), 0)
        out = layer("last", h).reshape(NJ, 3) * scale[0]
        placed, guess = np.append(seen, [False, False]), out[:, :2].copy()
        out[:17][seen, :2] = xy[seen]                  # observed joints stay where they were seen
        for j, anchors in HANGS_ON:
            if not placed[j]:
                a = next(k for k in anchors if placed[k])
                out[j, :2], placed[j] = out[a, :2] + guess[j] - guess[a], True
        return out


# ── mesh ─────────────────────────────────────────────────────────────────

class BodyMesh:
    """Rest mesh, skin weights and colours. The monitor always shows the plain body, "crew"; "suit" only dresses the
    drawn people in training pictures (train/build_pose_dataset.py)."""

    def __init__(self, outfit: str = "crew", path=MESH):
        with np.load(path) as z:
            if f"{outfit}_v" not in z:
                raise ValueError(f"unknown outfit {outfit!r}")
            self.v, self.n, self.color, self.faces, self.bone_ix, self.bone_w = (
                z[f"{outfit}_{k}"] for k in ("v", "n", "color", "faces", "bone_ix", "bone_w"))
        self.color = self.color.astype(np.float32)
        self.bone_ix = self.bone_ix.astype(np.intp)
        self.holds = np.isin(self.bone_ix[:, 0], [B[n] for n in ("l_farm", "l_hand", "r_farm", "r_hand")])
        self._rest = _bone_frames(REST)
        weight = np.zeros((len(self.v), len(BONES)), np.float32)
        np.put_along_axis(weight, self.bone_ix, self.bone_w, 1)
        shared = np.minimum(weight[:, BENDS[:, 0]], weight[:, BENDS[:, 1]])
        k, shared = shared.argmax(1), shared.max(1, keepdims=True)
        self.bone_w = np.c_[self.bone_w - shared * (self.bone_ix[..., None] == BENDS[k][:, None]).any(-1), 2 * shared]
        self.bone_ix = np.c_[self.bone_ix, len(BONES) + k]

    def bones(self, joints, hand_dirs=None):
        """19x3 joints (any unit) -> per bone and helper bone the 3x4 matrix that moves its vertices and the 3x3 one that
        turns its normals. gui/web skins on the graphics card with these, pose() here."""
        rest, now = self._rest, _bone_frames(np.asarray(joints, float), hand_dirs)
        unit = body_unit(joints)                       # joint units per metre: sets limb thickness
        M = np.empty((len(BONES) + len(BENDS), 3, 4), np.float32)
        R = np.empty((len(BONES) + len(BENDS), 3, 3), np.float32)
        for i, ((o0, r0, l0), (o1, r1, l1)) in enumerate(zip(rest, now)):
            stretch = np.diag([unit, l1 / l0 if l0 else unit, unit])
            A = r1 @ stretch @ r0.T
            M[i, :, :3], M[i, :, 3], R[i] = A, o1 - A @ o0, r1 @ r0.T
        u, _, vt = np.linalg.svd(R[BENDS[:, 0]] + R[BENDS[:, 1]])      # the rotation nearest to the mean of two is half way
        half = u @ vt
        half *= np.linalg.det(half)[:, None, None]
        for i, (_, child) in enumerate(BENDS, len(BONES)):
            R[i] = half[i - len(BONES)]
            M[i, :, :3] = unit * R[i]
            M[i, :, 3] = now[child][0] - M[i, :, :3] @ rest[child][0]
        return M, R

    def pose(self, joints, hand_dirs=None):
        """19x3 joints (any unit) -> vertices and normals in the same unit."""
        M, R = self.bones(joints, hand_dirs)
        blend = np.einsum("vk,vkij->vij", self.bone_w, M[self.bone_ix])
        verts = np.einsum("vij,vj->vi", blend[..., :3], self.v) + blend[..., 3]
        normals = np.einsum("vk,vkij,vj->vi", self.bone_w, R[self.bone_ix], self.n)
        return verts, normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)

    def seen(self, observed):
        """Per-vertex 0..1: how much of the vertex hangs on joints that were observed."""
        return (self.bone_w * firm(observed)[self.bone_ix]).sum(1)


def firm(observed):
    """1 for each bone and helper bone whose joints were observed, 0 for those that are guessed."""
    ok = np.array([all(any(observed[j] for j in group) for group in need) for need in SEEN], np.float32)
    return np.append(ok, ok[BENDS[:, 1]])


@lru_cache(maxsize=2)
def mesh(outfit: str = "crew") -> BodyMesh:
    return BodyMesh(outfit)


_UNIT_BONES = np.array([(L_SH, L_EL), (R_SH, R_EL), (L_EL, L_WR), (R_EL, R_WR), (L_HIP, L_KN), (R_HIP, R_KN), (L_KN, L_AN),
                        (R_KN, R_AN), (L_SH, R_SH), (L_SH, L_HIP), (R_SH, R_HIP)])


def body_unit(j):
    """Joint units per metre, from the median bone."""
    j = np.asarray(j, float)
    a, b = _UNIT_BONES.T
    return float(np.median(np.linalg.norm(j[a] - j[b], axis=1) / np.linalg.norm(REST[a] - REST[b], axis=1)))


def _unit(v, fallback):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.asarray(fallback, float)


def _frame(y, x):
    """Rotation whose columns are x', y, z' with y exact and x' as close to x as possible."""
    y = _unit(y, (0, 1, 0))
    x = x - (x @ y) * y
    x = _unit(x, np.cross(y, (0, 0, 1)) if abs(y[2]) < .9 else np.cross(y, (1, 0, 0)))
    return np.stack([x, y, np.cross(x, y)], 1)


def _swing(R, y):
    """Turn frame R by the smallest rotation that points its y axis along y (no added twist)."""
    a, b = R[:, 1], _unit(y, R[:, 1])
    v, c = np.cross(a, b), float(a @ b)
    if c < -.9999:                                     # opposite: half turn about the frame's x axis
        return R @ np.diag([1., -1., -1.])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + K + K @ K / (1 + c)) @ R


def _bone_frames(j, hand_dirs=None):
    """(origin, rotation, length) for every bone; y runs along the bone."""
    hip, sh = (j[L_HIP] + j[R_HIP]) / 2, (j[L_SH] + j[R_SH]) / 2
    down, length = hip - sh, np.linalg.norm(hip - sh)
    pel, che = _frame(down, j[L_HIP] - j[R_HIP]), _frame(down, j[L_SH] - j[R_SH])
    if pel[:, 0] @ che[:, 0] < -.2:                    # a hip pair flipped against the shoulders is a bad read
        pel = che
    mid = _frame(down, pel[:, 0] + che[:, 0])
    ear = (j[L_EAR] + j[R_EAR]) / 2
    fwd, side = j[NOSE] - ear, j[L_EAR] - j[R_EAR]
    head = _frame(np.cross(_unit(side, che[:, 0]), _unit(fwd, -che[:, 2])), side) if np.linalg.norm(side) > 1e-6 else che
    if head[:, 1] @ che[:, 1] < 0 or head[:, 2] @ che[:, 2] < -.2:     # no neck bends or turns that far
        head = che
    out = [(hip, pel, length), (hip, mid, length), (sh, che, length), (ear, head, 0.0)]
    # A head keeps its size and sits on the neck; only its turn follows the face.
    for k, (s, e, w) in enumerate(((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR))):
        up = _swing(che, j[e] - j[s])
        fo = _swing(up, j[w] - j[e])
        ha = fo if hand_dirs is None or hand_dirs[k] is None else _swing(fo, hand_dirs[k])
        out += [(j[s], up, np.linalg.norm(j[e] - j[s])), (j[e], fo, np.linalg.norm(j[w] - j[e])), (j[w], ha, 0.0)]
    for h, k, a, t in ((L_HIP, L_KN, L_AN, L_TOE), (R_HIP, R_KN, R_AN, R_TOE)):
        th = _swing(pel, j[k] - j[h])
        si = _swing(th, j[a] - j[k])
        out += [(j[h], th, np.linalg.norm(j[k] - j[h])), (j[k], si, np.linalg.norm(j[a] - j[k])),
                (j[a], _frame(j[t] - j[a], si[:, 0]), 0.0)]
    return out


# ── renderer ─────────────────────────────────────────────────────────────

LIGHT = np.array([-.35, -.65, -.68]) / np.linalg.norm([-.35, -.65, -.68])


def render_mesh(uv, depth, normals, color, faces, size):
    """Smooth-shaded triangles with a z-buffer -> (BGR float image, 0..1 alpha), `size` = (w, h).

    uv: vertex pixels. depth: larger is farther. normals: camera frame, z away.
    color: per-vertex BGR, or BGRA with alpha 0..1 in the last column. What is fully clear hides nothing."""
    W, H = size
    out, alpha = np.zeros((H * W, 3), np.float32), np.zeros(H * W, np.float32)
    uv = np.asarray(uv, np.float32)
    a, b, c = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    e1, e2 = b - a, c - a
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    drawn = area > 1e-4                                                # the rest faces away or is edge-on
    if color.shape[1] == 4:
        drawn &= (color[faces, 3] > 0).any(1)
    front = np.flatnonzero(drawn)
    a, b, c = a[front], b[front], c[front]
    lo = np.maximum(np.ceil(np.minimum(np.minimum(a, b), c) - .5), 0)  # pixel centres are at +0.5
    hi = np.minimum(np.floor(np.maximum(np.maximum(a, b), c) - .5), (W - 1, H - 1))
    keep = np.flatnonzero((hi[:, 0] >= lo[:, 0]) & (hi[:, 1] >= lo[:, 1]))
    if not len(keep):
        return out.reshape(H, W, 3), alpha.reshape(H, W)
    front, a, lo, hi = front[keep], a[keep], lo[keep].astype(np.int32), hi[keep].astype(np.int32)
    f, e1, e2 = faces[front], e1[front] / area[front, None], e2[front]
    # Every pixel of every triangle's box, then only those inside the triangle.
    bw, bh = (hi - lo).T + 1
    n = bw * bh
    ix = np.repeat(np.arange(len(f)), n)
    k = np.arange(len(ix)) - np.repeat(np.cumsum(n) - n, n)
    row, w = np.divmod(k, bw[ix])
    px, py = lo[ix, 0] + w, lo[ix, 1] + row
    dx, dy = px.astype(np.float32) + .5 - a[ix, 0], py.astype(np.float32) + .5 - a[ix, 1]
    b1 = (dx * e2[ix, 1] - dy * e2[ix, 0]) / area[front][ix]
    b2 = dy * e1[ix, 0] - dx * e1[ix, 1]
    hit = np.flatnonzero((b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1))
    ix, b1, b2, pix = ix[hit], b1[hit], b2[hit], py[hit] * W + px[hit]
    i0, i1, i2 = f[ix].T
    b0 = 1 - b1 - b2
    depth = np.asarray(depth, np.float32)          # as precise as zbuf, or a pixel loses to its own rounded depth
    z = depth[i0] * b0 + depth[i1] * b1 + depth[i2] * b2
    zbuf = np.full(H * W, np.inf, np.float32)
    np.minimum.at(zbuf, pix, z)
    win = np.flatnonzero(z <= zbuf[pix])
    pix, i0, i1, i2, b0, b1, b2 = pix[win], i0[win], i1[win], i2[win], b0[win, None], b1[win, None], b2[win, None]
    mix = lambda v: v[i0] * b0 + v[i1] * b1 + v[i2] * b2
    nv, cv = mix(np.asarray(normals, np.float32)), mix(np.asarray(color, np.float32))
    nv /= np.maximum(np.sqrt((nv * nv).sum(1, keepdims=True)), 1e-6)
    diffuse = np.maximum(nv @ LIGHT.astype(np.float32), 0)
    half = LIGHT + (0, 0, -1)
    spec = np.maximum(nv @ (half / np.linalg.norm(half)).astype(np.float32), 0) ** 28
    rim = (1 - np.clip(-nv[:, 2], 0, 1)) ** 3
    out[pix] = cv[:, :3] * (.36 + .72 * diffuse - .22 * rim)[:, None] + (60 * spec)[:, None]
    alpha[pix] = cv[:, 3] if cv.shape[1] == 4 else 1
    return out.reshape(H, W, 3), alpha.reshape(H, W)
