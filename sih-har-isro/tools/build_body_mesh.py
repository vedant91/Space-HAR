"""
Build the rest meshes that pipeline/body3d.py poses: models/body_mesh.npz, and
models/body_mesh_fine.npz for the monitor page.

"crew" is the body the monitor shows, "suit" only dresses people in training
pictures. Each is a smooth union of simple volumes attached to the
rest skeleton, meshed with surface nets. A vertex's skin weights come from how
close each bone's own volume is to it. Edit the volumes below and re-run:

    python tools/build_body_mesh.py
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.body3d import (B, BONES, L_AN, L_EL, L_HIP, L_KN, L_SH, L_TOE, L_WR, MESH, R_WR, REST)  # noqa: E402


def _cone(a, b, ra, rb):
    """Capsule whose radius runs from ra to rb."""
    a, b = np.array(a, float), np.array(b, float)

    def f(p):
        q, d = p - a, b - a
        t = np.clip(q @ d / max(d @ d, 1e-9), 0, 1)
        return np.linalg.norm(q - t[..., None] * d, axis=-1) - (ra + t * (rb - ra))
    return f


def _ball(c, r):
    c, r = np.array(c, float), np.broadcast_to(np.array(r, float), 3)

    def f(p):
        q = (p - c) / r
        k = np.linalg.norm(q, axis=-1)
        return k * (k - 1) / np.maximum(np.linalg.norm(q / r, axis=-1), 1e-9)
    return f


def _box(c, half, r):
    c, half = np.array(c, float), np.array(half, float) - r

    def f(p):
        q = np.abs(p - c) - half
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0) - r
    return f


CLAY, DARK, GOLD, TRIM = (214, 196, 178), (150, 132, 116), (60, 150, 215), (190, 120, 70)      # BGR


def _limbs(side, suit):
    """Left or right arm and leg volumes: (bone, volume, colour)."""
    p = lambda j: REST[j + (side == "r")]
    g = 1.42 if suit else 1.0
    sh, el, wr, hip, kn, an, toe = map(p, (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN, L_TOE))
    heel, ball, shoe = an + (0, .05, .04), toe + (0, .002, .02), DARK if suit else CLAY
    parts = [("uarm", _cone(sh, el, .056 * g, .043 * g), CLAY), ("farm", _cone(el, el + .35 * (wr - el), .043 * g, .045 * g), CLAY),
             ("farm", _cone(el + .35 * (wr - el), wr, .045 * g, .029 * g), CLAY),
             ("thigh", _cone(hip, kn, .085 * (g * .92), .055 * g), CLAY),
             ("shin", _cone(kn, kn + .33 * (an - kn), .053 * g, .057 * g), CLAY),
             ("shin", _cone(kn + .33 * (an - kn), an, .057 * g, .037 * g), CLAY),
             ("foot", _cone(an, heel, .040 * g, .040 * g), shoe), ("foot", _cone(heel, ball, .038 * g, .041 * g), shoe),
             ("foot", _cone(ball, ball + (.004, .004, -.05), .041 * g, .034 * g), shoe)]
    if suit:
        d = (wr - el) / np.linalg.norm(wr - el)
        parts += [("farm", _cone(wr - .035 * d, wr - .01 * d, .054, .054), TRIM)]
    return [(f"{side}_{b}", f, c) for b, f, c in parts]


def _hand(side, suit):
    wr = REST[L_WR + (side == "r")]
    sx = 1 if side == "l" else -1
    along, across = np.array([sx * .707, .707, 0]), np.array([0, 0, 1.0])     # fingers; thumb side is -z
    palm_n = np.array([-sx * .707, .707, 0])                                  # palm faces the body
    g = 1.75 if suit else 1.0
    at = lambda a, c, n=0.0: wr + a * along + c * across + n * palm_n
    parts = [_cone(at(.0, 0), at(.03, 0), .027 * g, .026 * g), _cone(at(.035, -.022), at(.085, -.025), .020 * g, .017 * g),
             _cone(at(.035, .018), at(.08, .022), .020 * g, .017 * g), _cone(at(.03, 0), at(.085, 0), .021 * g, .018 * g)]
    for c, l in ((-.030, .070), (-.010, .080), (.010, .074), (.029, .058)):  # four slightly curled fingers
        k, m, e = at(.085, c), at(.085 + .55 * l, c * 1.08, .010), at(.085 + l, c * 1.1, .032)
        parts += [_cone(k, m, .0095 * g, .0088 * g), _cone(m, e, .0088 * g, .0075 * g)]
    parts += [_cone(at(.02, -.025), at(.055, -.055, .012), .013 * g, .011 * g), _cone(at(.055, -.055, .012), at(.090, -.062, .024), .011 * g, .009 * g)]
    return [(f"{side}_hand", f, DARK if suit else CLAY) for f in parts]


def _trunk(suit):
    if not suit:
        return [("pelvis", _ball((0, .0, .012), (.150, .115, .112)), CLAY), ("pelvis", _cone((.055, -.01, 0), (.075, .06, .0), .095, .085), CLAY),
                ("pelvis", _cone((-.055, -.01, 0), (-.075, .06, 0), .095, .085), CLAY),
                ("spine", _ball((0, -.17, .0), (.132, .17, .098)), CLAY),
                ("chest", _ball((0, -.335, .005), (.158, .165, .112)), CLAY), ("chest", _cone((.10, -.44, .015), (.165, -.465, .012), .060, .055), CLAY),
                ("chest", _cone((-.10, -.44, .015), (-.165, -.465, .012), .060, .055), CLAY),
                ("chest", _cone((0, -.47, .02), (0, -.60, .002), .060, .052), CLAY),
                ("chest", _cone((0, -.535, .018), (.13, -.480, .015), .046, .052), CLAY),
                ("chest", _cone((0, -.535, .018), (-.13, -.480, .015), .046, .052), CLAY),
                ("head", _ball((0, -.690, -.003), (.076, .098, .096)), CLAY), ("head", _ball((0, -.625, -.040), (.052, .062, .060)), CLAY),
                ("head", _cone((0, -.665, -.092), (0, -.640, -.106), .010, .015), CLAY),
                ("head", _ball((.076, -.655, .010), (.010, .030, .018)), CLAY), ("head", _ball((-.076, -.655, .010), (.010, .030, .018)), CLAY)]
    return [("pelvis", _ball((0, .0, .0), (.205, .15, .165)), CLAY), ("spine", _ball((0, -.17, .0), (.200, .18, .165)), CLAY),
            ("chest", _ball((0, -.34, .0), (.225, .18, .175)), CLAY), ("chest", _box((0, -.30, -.165), (.105, .075, .045), .02), DARK),
            ("chest", _box((0, -.36, .235), (.19, .30, .10), .05), CLAY), ("chest", _cone((0, -.50, 0), (0, -.535, 0), .135, .135), TRIM),
            ("head", _ball((0, -.675, .0), (.150, .165, .160)), CLAY), ("head", _ball((0, -.665, -.045), (.128, .125, .135)), GOLD)]


def _surface(parts, cell, blend, hand):
    """Smooth union of the parts -> (vertices, quads, normals) by surface nets."""
    field = lambda p: -blend * _lse([-f(p) / blend for _, f, _ in parts])
    lo, hi = REST.min(0) - .35, REST.max(0) + .35
    if hand:                                           # a small box around it
        c = parts[0][1]
        wr = REST[L_WR] if c(REST[L_WR][None])[0] < 0 else REST[R_WR]
        lo, hi = wr - .24, wr + .24
    ax = [np.arange(a, b, cell) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    # Only a thin shell near the surface needs the fine grid.
    rough = field(grid[::4, ::4, ::4]).repeat(4, 0).repeat(4, 1).repeat(4, 2)[tuple(map(slice, grid.shape[:3]))]
    near = np.abs(rough) < 9 * cell
    v = rough
    v[near] = field(grid[near])
    inside = v < 0
    corners = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    n = np.array(v.shape) - 1
    count = sum(inside[i:n[0] + i, j:n[1] + j, k:n[2] + k].astype(np.int8) for i, j, k in corners)
    cells = np.argwhere((count > 0) & (count < 8))
    index = np.full(n, -1)
    index[tuple(cells.T)] = np.arange(len(cells))
    # Each vertex starts at the mean of its cell's edge crossings ...
    total, hits = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(corners[a] - corners[b]).sum() != 1:
                continue
            va, vb = v[tuple((cells + corners[a]).T)], v[tuple((cells + corners[b]).T)]
            cross = (va < 0) != (vb < 0)
            t = np.where(cross, va / np.where(cross, va - vb, 1), 0)
            total += np.where(cross[:, None], corners[a] + t[:, None] * (corners[b] - corners[a]), 0)
            hits += cross
    verts = lo + cell * (cells + total / hits[:, None])
    for _ in range(2):                                 # ... then slides onto the true surface
        g = _gradient(field, verts)
        verts = verts - np.clip(field(verts), -cell / 2, cell / 2)[:, None] * g
    quads = []
    for axis in range(3):                              # one quad per grid edge that crosses the surface
        o = np.eye(3, dtype=int)
        e = np.argwhere(np.diff(inside.astype(np.int8), axis=axis) != 0)
        u, w = o[(axis + 1) % 3], o[(axis + 2) % 3]
        e = e[(e[:, (axis + 1) % 3] > 0) & (e[:, (axis + 2) % 3] > 0)]
        e = e[(e[:, (axis + 1) % 3] < n[(axis + 1) % 3]) & (e[:, (axis + 2) % 3] < n[(axis + 2) % 3])]
        q = np.stack([index[tuple((e - s).T)] for s in (u + w, w, 0 * u, u)], 1)
        flip = inside[tuple(e.T)]
        quads.append(np.where(flip[:, None], q[:, ::-1], q))
    return verts, np.concatenate(quads), _gradient(field, verts)


def _lse(terms):
    t = np.stack(terms)
    m = t.max(0)
    return m + np.log(np.exp(t - m).sum(0))


def _gradient(field, p, h=1e-3):
    g = np.stack([field(p + h * e) - field(p - h * e) for e in np.eye(3)], -1)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)


def build(outfit, fine):
    """fine: for the monitor page, whose graphics card poses it. The other one is posed and drawn by numpy."""
    suit = outfit == "suit"
    body = _trunk(suit) + _limbs("l", suit) + _limbs("r", suit)
    cells = (.0125, .0052) if fine else (.029, .0095) if suit else (.023, .0085)
    chunks = [(body, cells[0], .022, False)] + [(_hand(s, suit), cells[1], .005, True) for s in "lr"]
    V, F, W, C, N, base = [], [], [], [], [], 0
    for parts, cell, blend, hand in chunks:
        v, q, n = _surface(parts, cell, blend, hand)
        d = np.stack([f(v) for _, f, _ in parts], 1)
        w = np.zeros((len(v), len(BONES)))
        soft = np.exp(-(d - d.min(1, keepdims=True)) / .022)
        for i, (bone, _, _) in enumerate(parts):
            w[:, B[bone]] = np.maximum(w[:, B[bone]], soft[:, i])
        hard = np.exp(-(d - d.min(1, keepdims=True)) / .004)
        col = hard @ np.array([c for _, _, c in parts], float) / hard.sum(1, keepdims=True)
        V.append(v); F.append(q + base); W.append(w); C.append(col); N.append(n)
        base += len(v)
    q, w = np.concatenate(F), np.concatenate(W)
    top = np.argsort(-w, 1)[:, :4]                     # four strongest bones per vertex
    tw = np.take_along_axis(w, top, 1)
    return {"v": np.concatenate(V).astype(np.float32), "n": np.concatenate(N).astype(np.float32),
            "color": np.concatenate(C).round().astype(np.uint8), "bone_ix": top.astype(np.uint8),
            "faces": np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32),
            "bone_w": (tw / tw.sum(1, keepdims=True)).astype(np.float32)}


if __name__ == "__main__":
    for path, outfits in ((MESH, ("crew", "suit")), (MESH.with_name("body_mesh_fine.npz"), ("crew",))):
        np.savez_compressed(path, **{f"{o}_{k}": a for o in outfits for k, a in build(o, path != MESH).items()})
        print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
