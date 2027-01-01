"""
Pyramid of Djoser (Q192418), Saqqara — the step pyramid with its funerary complex, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Third Dynasty of Egypt, c. 2670 BC, for king Djoser; architect Imhotep. Public domain.

What is modelled:
- The step pyramid: six steps of small rough blocks, 62.5 m high on a base of 121 × 109 m, with its hollows, the sand
  that has slid on to the terraces, the recess propped with timbers and the Saite tunnel on the south face.
- The enclosure (277 × 544 m): the rubble core all round and the panelled «palace façade» with its bastions and niches,
  restored round the entrance; the colonnade of fluted columns under its modern roof.
- The Great South Court with its markers and altar, the chapels of the Sed festival with their arched cornices and thin
  columns, the South Tomb with the frieze of cobras, the mortuary temple, the serdab, the Houses of the South and the
  North, the western massifs.
- Outside: the ruined pyramids of Userkaf and Unas, and the tombs, walls and tracks of OpenStreetMap on the real relief.
- Not modelled: the dry moat, the underground galleries, the great shaft of the South Tomb.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 33909574 (pyramid outline) and its building:parts 477120209–477120219 (six levels,
  62.5 m), ways 246010733 / 246010740 / 1014557187 / 1244089482 (enclosure walls, height 10 m), 1014557156 (roof of
  the entrance colonnade), 1244915120 / 1014557160 / 1244600838 (Heb-Sed court rows, Temple T), 1245222262 /
  1245222263 / 1245222264 (B-shaped markers, altar), 1245222260 / 1014557155 / 1244089475 / 1244089479 /
  1244089485 (South Tomb), 1244915112 (mortuary temple), 1245222267 (serdab), 1244915114 / 1245222266 (Houses of
  the South and the North), 1246073385 (ruin east of the pyramid).
- Pyramid: 62.5 m, base 121 × 109 m (en.wikipedia; OSM part heights 12.5 … 62.5); the heights and setbacks of
  the six steps measured on frontal photographs of the south face scaled by the 121 m base (±1.5 m): faces rise
  13.5, 13, 10.5, 9.5, 8.5 and 7.5 m; top platform ~23 × 11 m.
- The whole complex is turned 3.8° clockwise from true north (OSM outlines); the model axes follow it.
- Enclosure wall 10.5 m at the restored gate (en.wikipedia), the stepping and the other heights from photographs
  (±1 m); colonnade columns 6.6 m, chapels 6–9 m, cobra frieze wall ~5 m: estimated from photographs (±20 %).

Axes (docs/MODEL_SPEC.md): +Y up, the south face of the pyramid (towards the Great South Court) faces +Z
(heading 183.8°), +X points east (93.8°), so north is −Z. Origin on the ground at the centre of the pyramid.

    python model_sources/Q192418_pyramid_of_djoser.py   -> models/Q192418/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import ottokit as O  # noqa: E402
import townkit as K  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm, noise3  # noqa: E402

QID = "Q192418"
RESTORED = (0.84, 0.68, 0.48)          # restored limestone facing (warm, orange-tan)
RESTORED_L = (0.86, 0.72, 0.53)
RUBBLE = (0.74, 0.63, 0.46)            # rubble core of the enclosure wall
DEBRIS = (0.77, 0.66, 0.49)            # sand and rubble on the terraces
SAND = (0.80, 0.69, 0.51)              # desert sand of the courts
CONCRETE = (0.83, 0.75, 0.62)          # modern roof of the colonnade
DARK = (0.08, 0.07, 0.06)
THETA = math.radians(3.8)              # the complex grid is turned 3.8° clockwise from true north
OSM_O = (8.5, 1.1)                     # model origin in the local east/north frame of the OSM data below
def P(e, n):
    """Local metres east/north of (29.8712, 31.2165) -> model (x, z): x along the complex east, z to its south."""
    de, dn = e - OSM_O[0], n - OSM_O[1]
    c, s = math.cos(THETA), math.sin(THETA)
    u = de * c - dn * s
    v = de * s + dn * c
    return (u, -v)


def PR(pts):
    return [P(*p) for p in pts]


STEPS = [(0.0, 13.5, 60.5, 57.0), (13.5, 26.5, 55.25, 52.0), (26.5, 37.0, 44.1, 41.5),
         (37.0, 46.5, 33.9, 31.5), (46.5, 55.0, 24.1, 22.0), (55.0, 62.5, 13.4, 11.5)]
DZ = 6.0                               # north-south half-size = east-west half-size − 6 (121 × 109 m base)
XE, XW = 126.6, -142.5                 # east and west wall lines (outer face), model x
ZS, ZN = 247.0, -289.5                 # south and north wall lines, model z
GATE_Z = 221.8                         # the entrance, on the east wall, in line with the colonnade
def side_frame(side):
    """(start point, direction along, outward normal) in (x, z), and the length, for each side going round."""
    if side == "E":
        return np.array([XE, ZS]), np.array([0.0, -1.0]), np.array([1.0, 0.0]), ZS - ZN
    if side == "N":
        return np.array([XE, ZN]), np.array([-1.0, 0.0]), np.array([0.0, -1.0]), XE - XW
    if side == "W":
        return np.array([XW, ZN]), np.array([0.0, 1.0]), np.array([-1.0, 0.0]), ZS - ZN
    return np.array([XW, ZS]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), XE - XW


def mound(side, hfn, seed):
    """Bank of rubble core along a side: a profile swept along it (inward distance d from the outer face line)."""
    o, t, nrm, L = side_frame(side)
    prof = [(-3.5, -3.0), (-2.5, 0.0), (0.6, 0.72), (2.6, 1.0), (5.2, 0.93), (8.4, 0.38), (11.0, 0.0), (12.0, -3.0)]
    ss = np.linspace(0.0, L, int(L / 5.0) + 1)
    V, F, C = [], [], []
    r = np.random.default_rng(seed)
    K = len(prof)
    for s in ss:
        h = hfn(s)
        for d, f in prof:
            y = f if f <= 0 else f * h
            dd = d + (r.uniform(-0.4, 0.4) if 0 < f < 1 else 0)
            p = o + t * s - nrm * dd
            V.append((p[0], y, p[1]))
    V = np.array(V)
    for i in range(len(ss) - 1):
        for k in range(K - 1):
            a, b = i * K + k, i * K + k + 1
            a2, b2 = a + K, b + K
            F += [(a, b, b2), (a, b2, a2)]
    F = np.array(F)
    # wind outwards (up): check one face
    m = Mesh(V, F, RUBBLE)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if np.cross(b - a, c - a)[:, 1].sum() < 0:
        m.f = m.f[:, ::-1]
    n = fbm(V, 0.07, seed + 5, 3)
    m.c = np.array(RUBBLE) * (0.88 + 0.22 * n)[:, None]
    sandy = fbm(V, 0.03, seed + 9, 2) > 0.5
    m.c[sandy] = m.c[sandy] * 0.5 + np.array(SAND) * 0.5
    return m


def _serdab():
    """A box 5.6 × 4.2 m leaning against the pyramid face at z = 0 (towards −z), sloping top."""
    w, d = 5.6, 4.2
    P8 = [(-w / 2, -1.0, 0.8), (w / 2, -1.0, 0.8), (w / 2, -1.0, -d), (-w / 2, -1.0, -d),
          (-w / 2, 5.4, 0.8), (w / 2, 5.4, 0.8), (w / 2, 4.0, -d), (-w / 2, 4.0, -d)]
    quads = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    V, F = [], []
    for q in quads:
        o = len(V); V += [P8[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    V = np.array(V); F = np.array(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ctr = V.mean(0)
    out = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - ctr) < 0
    F[out] = F[out][:, ::-1]
    return V, F




CORE = (0.80, 0.66, 0.47)
STONE = (0.87, 0.77, 0.58)
STONE_D = (0.78, 0.66, 0.47)
SAND2 = (0.86, 0.76, 0.58)
PLAN = json.loads((Path(__file__).resolve().parent / "Q192418_plan.json").read_text(encoding="utf-8"))
TERRAIN = terrain_height(QID)
SITE = [(-195, 385), (-195, 150), (-162, 60), (-165, -305), (-40, -322), (150, -318), (262, -310), (320, -200), (322, 60), (330, 200), (345, 330), (300, 420), (60, 432), (-120, 420)]


def relief(x, z):
    """The courts are level; the western massifs are long banks of rubble; outside the wall, the real relief."""
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    dx, dz = np.maximum(np.abs(x - (XE + XW) / 2) - (XE - XW) / 2 - 2, 0), np.maximum(np.abs(z - (ZS + ZN) / 2) - (ZS - ZN) / 2 - 2, 0)
    t = np.clip(1 - np.hypot(dx, dz) / 32, 0, 1)
    t = t * t * (3 - 2 * t)
    q = np.stack([x.ravel(), 0 * x.ravel(), z.ravel()], 1)
    n = fbm(q, 0.035, 12, 3).reshape(x.shape)

    def bank(a, b, c, d, h, e=9.0):
        return h * (0.55 + 0.9 * n) * np.clip(np.minimum(np.minimum(x - a, b - x), np.minimum(z - c, d - z)) / e, 0, 1)
    m = bank(-138, -101, -272, 196, 5.2) + bank(-97, -74, -262, 120, 3.8) + bank(-60, 60, -275, -225, 3.0, 14) + bank(60, 84, 38, 166, 2.8, 7) + bank(104, 124, 44, 168, 3.0, 5)
    return TERRAIN(x, z) * (1 - t) + np.where(t >= 1, m, 0)


GROUND = E.Desert(relief, (-205.0, 355.0, -332.0, 442.0), 8.0)
Y = GROUND.y


def solid(mat, ring, y0, y1, c, top=None):
    for a, b, l in A.sides(ring):
        with A.side(a, b):
            A.rect(mat, -l / 2, l / 2, y0, y1, c)
    A.deck(top or mat, K.ccw(ring), y1, np.clip(np.asarray(c) * 1.06, 0, 1))


def box_of(pts):
    q = PR(pts)
    return min(p[0] for p in q), max(p[0] for p in q), min(p[1] for p in q), max(p[1] for p in q)


# ── The step pyramid ─────────────────────────────────────────────────────────
def pyramid():
    R = np.random.default_rng(2670)
    dents = [(int(R.integers(4)), R.uniform(-0.9, 0.9), R.uniform(1, 60), R.uniform(2, 7), R.uniform(0.8, 1.8), R.uniform(0.5, 1.5)) for _ in range(90)]
    for k, (yb, yt, hb, ht) in enumerate(STEPS):
        half = lambda y, yb=yb, yt=yt, hb=hb, ht=ht: (hb + (ht - hb) * y / (yt - yb), hb + (ht - hb) * y / (yt - yb) - DZ)   # noqa: E731

        def push(f, u, y, k=k, yb=yb, half=half):
            h = half(y)[f % 2] * u
            d = sum(b[5] for b in dents if b[0] == f and abs(h - b[1] * 55) < b[3] and abs(y + yb - b[2]) < b[4])
            d += 1.0 * max(0, float(noise3(np.array([[f * 31 + h * 0.05, (y + yb) * 0.22, 3.0]]), 0.8, 9)[0]) - 0.55) * 4
            if k == 0 and f == 0 and 8 < -h < 40 and 2.0 < y < 4.4:            # the recess propped with timbers on the south face
                d += 2.0
            return min(d, 2.6)

        def tint(f, u, y, k=k, yb=yb):
            n = float(noise3(np.array([[f * 40 + u * 6.0, (y + yb) * 0.09, 5.0]]), 0.6, 4)[0])
            c = np.array(CORE) * (1.06 - 0.28 * max(0.0, n - 0.42) * 2.2)
            return c * (1.06, 1.05, 1.04) if k == 0 and f in (0, 1) else c
        n = int(round((yt - yb) / 0.95))
        E.stepped("sillares", 0, 0, yb, half, E.courses(yt - yb, 0.95, 0.9, 0.18, k), CORE, seg=3.6, rough=0.75, corner=2.6, seed=k, push=push, tint=tint, found=5.0 if k == 0 else 0.5, deep=1.2)
        if k:
            # the sand and chips that have slid on to the terrace below
            lo, H = STEPS[k - 1][3], R.uniform(0.5, 2.4, (4, 15))
            for f in range(4):
                H[f, -1] = H[(f + 1) % 4, 0]
            for f, (o, t) in enumerate(E.FACES):
                U = np.linspace(-1, 1, 15)
                w0, l0 = (lo - DZ, lo) if f % 2 == 0 else (lo, lo - DZ)
                w1, l1 = (hb - DZ, hb) if f % 2 == 0 else (hb, hb - DZ)
                pt = lambda u, w, l, y: (o[0] * w + t[0] * u * l, y, o[1] * w + t[1] * u * l)       # noqa: E731
                for i in range(14):
                    c = np.array(DEBRIS) * R.uniform(0.93, 1.06)
                    a, b = H[f, i], H[f, i + 1]
                    A.add("suelo", [pt(U[i], w0 - 1.0, l0 - 1.0, yb + 0.1), pt(U[i + 1], w0 - 1.0, l0 - 1.0, yb + 0.1), pt(U[i + 1], w1 - 0.9, l1 - 0.9, yb + b), pt(U[i], w1 - 0.9, l1 - 0.9, yb + a)], c, (o[0], 2, o[1]))

            def ledge(Q, lo=lo, hb=hb, yb=yb):
                o, t = E.FACES[int(Q.integers(4))]
                x = o[0] != 0
                w, l = (lo + hb) / 2 - (0 if x else DZ), lo - (DZ if x else 0) - 2
                w, l = w + Q.uniform(-0.8, 0.8), Q.uniform(-1, 1) * l
                return o[0] * w + t[0] * l, yb + 0.5, o[1] * w + t[1] * l
            E.rocks("sillares", 34 - 4 * k, ledge, 1.1, CORE, 60 + k)
    E.rocks("sillares", 16, lambda Q: (Q.uniform(-9, 9), STEPS[-1][1], Q.uniform(-4, 4)), 1.5, CORE, 70)

    def foot(Q):
        o, t = E.FACES[int(Q.integers(4))]
        x = o[0] != 0
        w, l = 61 - (0 if x else DZ) + Q.exponential(3), Q.uniform(-1, 1) * (54 if x else 60)
        return o[0] * w + t[0] * l, -0.1, o[1] * w + t[1] * l
    E.rocks("sillares", 260, foot, 1.1, CORE, 71)
    zf = 60.5 - DZ
    bx("stone", -7.6, -4.4, 0.0, 3.4, zf - 2.4, zf + 0.35, DARK, "ZxXY")                # the Saite tunnel
    for x in (-7.9, -4.1):
        bx("stone", x - 0.35, x + 0.35, 0.0, 3.5, zf - 1.5, zf + 0.7, STONE_D)
    bx("stone", -8.3, -3.7, 3.5, 4.1, zf - 1.5, zf + 0.8, STONE)
    for i in range(12):
        x = -38 + i * 2.5
        bx("madera", x - 0.12, x + 0.12, 0.0, 4.6, zf - 0.35, zf - 0.1, WOOD)


WOOD = (0.48, 0.36, 0.25)


# ── The enclosure: rubble core and panelled facing ───────────────────────────
def bay(u, p, h, c, fine=True, seed=0):
    """One bay of the «palace façade»: the wall and its bastion, panelled with narrow vertical niches."""
    R = np.random.default_rng(seed)
    c = np.clip(np.asarray(c) * R.uniform(0.94, 1.05), 0, 1)
    d = np.asarray(c) * 0.86
    e = p * 0.31
    hb = h * (1 if fine else R.uniform(0.65, 1.05))
    bx("stone", u - p / 2, u + p / 2, -4, h, -2.6, 0.0, c, "ZzYxX")
    bx("stone", u - e, u + e, -4, hb, 0.0, 1.5, d, "ZxXY")
    if h < 1.6:
        return
    for k in range(4):                                                      # the ribs between the niches
        a = u - e + (2 * e - 0.34) * k / 3
        bx("stone", a, a + 0.34, -0.5, hb - 0.55, 1.5, 1.72, c, "ZxXY")
    bx("stone", u - e, u + e, hb - 0.55, hb + 0.02, 1.5, 1.74, c, "ZxXYy")
    for s in (-1, 1):
        a = u + s * (p / 2 - 0.02)
        bx("stone", min(a, a - s * 0.36), max(a, a - s * 0.36), -0.5, h - 0.5, 0.0, 0.24, c, "ZxXY")


def enclosure():
    R = np.random.default_rng(545)

    def noisy(base, amp, seed):
        return lambda s: base + amp * (2 * float(fbm(np.array([[s * 0.045, 0.3, seed * 0.7]]), 1.0, seed, 3)[0]) - 1)   # noqa: E731
    for s, h, a, q in (("E", 4.6, 1.2, 1), ("N", 3.2, 1.0, 2), ("W", 3.4, 1.2, 3), ("S", 5.2, 1.4, 4)):
        A.mesh("mamposteria", mound(s, noisy(h, a, q), 100 + q))

    def run(a, b, s0, s1, hfn, p, skip, c, fine, seed):
        L = math.dist(a, b)
        n = max(1, int(round((s1 - s0) / p)))
        with A.side(a, b):
            for j in range(n):
                s = s0 + (s1 - s0) * (j + 0.5) / n
                if R.random() >= skip:
                    bay(s - L / 2, (s1 - s0) / n, hfn(s), c, fine, seed + j)
    SE, NE, NW, SW = (XE, ZS), (XE, ZN), (XW, ZN), (XW, ZS)

    def h_east(s):
        dz = abs(ZS - s - GATE_Z)
        return max(4.6 if ZS - s > GATE_Z else 4.2, 10.5 - 1.25 * max(0, math.ceil((dz - 11.0) / 4.1)))
    gs = ZS - GATE_Z
    run(SE, NE, 0.0, gs - 5.2, h_east, 4.1, 0, RESTORED, True, 200)
    run(SE, NE, gs + 5.2, ZS - 150.0, h_east, 4.1, 0, RESTORED, True, 240)
    run(SE, NE, ZS - 150.0, ZS - ZN, lambda s: R.uniform(0.8, 2.6), 4.1, 0.55, RESTORED_L, False, 300)
    run(SW, SE, 0.0, 44.0, lambda s: R.uniform(0.8, 2.4), 4.1, 0.6, RESTORED_L, False, 450)
    hs = noisy(3.9, 1.3, 7)
    run(SW, SE, 44.0, XE - XW, hs, 4.1, 0.08, RESTORED, True, 500)
    run(NE, NW, 0.0, XE - XW, lambda s: R.uniform(0.6, 2.0), 4.1, 0.7, RESTORED_L, False, 600)
    run(NW, SW, 0.0, ZS - ZN, lambda s: R.uniform(0.6, 2.0), 4.1, 0.7, RESTORED_L, False, 700)
    with A.side(SE, NE):                                                      # the gate, between its two deep bastions
        u = gs - (ZS - ZN) / 2
        for s in (-1, 1):
            a, b = sorted((u + s * 0.65, u + s * 5.2))
            bx("stone", a, b, -4, 10.5, -2.6, 2.6, RESTORED)
            for k in range(4):
                e = a + 0.1 + (b - a - 0.6) * k / 3
                bx("stone", e, e + 0.4, -0.5, 9.8, 2.6, 2.86, RESTORED_L, "ZxXY")
            bx("stone", a, b, 9.8, 10.55, 2.6, 2.9, RESTORED_L, "ZxXYy")
        bx("stone", u - 0.65, u + 0.65, 4.8, 10.5, -2.6, 2.2, STONE_D, "ZzYy")
        bx("stone", u - 0.65, u + 0.65, 0, 4.8, -2.4, -1.6, DARK, "Z")


# ── The entrance colonnade ───────────────────────────────────────────────────
def colonnade():
    x0, x1, zc, W = 68.0, XE - 2.6, GATE_Z, 9.6
    bx("losas", x0, x1, 0.0, 0.16, zc - 4.8, zc + 4.8, STONE, "Yx")
    for s in (-1, 1):
        a, b = sorted((zc + s * 4.0, zc + s * 5.6))
        bx("stone", x0, x1, -3.0, 5.2, a, b, RESTORED)
        for i, x in enumerate(np.linspace(x0 + 12.0, x1 - 3.0, 20)):
            p, q = sorted((zc + s * 1.5, zc + s * 4.0))
            bx("stone", x - 0.5, x + 0.5, 0.1, 5.5, p, q, RESTORED_L, "xXzZY")
            A.prism("stone", 0.56, 0.46, 0.1, 6.3, RESTORED_L if i % 3 else STONE, 14, x, zc + s * 1.2, caps="")
            bx("stone", x - 0.62, x + 0.62, 6.3, 6.7, zc + s * 1.2 - 0.62, zc + s * 1.2 + 0.62, STONE)
        for x in np.linspace(x0 + 10.5, x1 - 0.5, 9):
            bx("concrete", x - 0.22, x + 0.22, 5.2, 6.95, zc + s * 4.8 - 0.22, zc + s * 4.8 + 0.22, CONCRETE, "xXzZ")
        for x in np.linspace(x0 + 1.5, x0 + 9.0, 4):
            A.prism("stone", 0.56, 0.48, 0.1, 5.6, RESTORED_L, 14, x, zc + s * 2.6)
    for x in np.linspace(x0 + 1.5, x0 + 9.0, 4):
        bx("stone", x - 0.45, x + 0.45, 0.1, 4.2, zc - 1.8, zc + 1.8, RESTORED_L)
    bx("concrete", x0 + 10, x1, 6.95, 7.5, zc - 4.6, zc + 4.6, CONCRETE, "xXzZYy")
    bx("concrete", x0, x0 + 10, 6.0, 6.5, zc - 3.6, zc + 3.6, CONCRETE, "xXzZYy")


# ── The court of the Sed festival ────────────────────────────────────────────
def chapel(w, h, d, c, seed=0, ruined=False):
    """A dummy chapel, its front at w = 0: an arched cornice on three thin engaged columns, a low screen wall before it."""
    R = np.random.default_rng(seed)
    if ruined:
        t = np.linspace(-w / 2, w / 2, 5)
        y = R.uniform(0.42, 0.62, 5) * h
        A.slab("stone", [(-w / 2, -1)] + list(zip(t, y))[0:0] + [(w / 2, -1)] + list(zip(t, y))[::-1], -d, 0.0, c)
        return
    arc = [(w / 2 * a, h - 1.1 + 1.1 * (1 - a * a)) for a in np.linspace(1, -1, 9)]
    A.slab("stone", [(-w / 2, -1), (w / 2, -1)] + arc, -d, 0.0, c)
    big = [(a * 1.03, y + 0.05) for a, y in arc]
    A.slab("stone", [(a * 1.03, y - 0.4) for a, y in arc[::-1]] + big, 0.0, 0.3, STONE, back=False)
    for u in (-w * 0.3, 0.0, w * 0.3):
        A.prism("stone", 0.2, 0.15, 0.0, h - 0.5 - 1.1 * (2 * u / w) ** 2, STONE, 8, u, 0.08, caps="")
    for s in (-1, 1):
        bx("stone", s * w / 2 - 0.25, s * w / 2 + 0.25, 0.0, h - 1.3, 0.0, 0.28, STONE, "ZxXY")
    bx("stone", -w / 2, w / 2, 0.0, 1.5, 1.6, 2.4, STONE_D)
    bx("stone", -0.45, 0.45, 0.0, 1.9, -0.02, 0.05, DARK, "Z")


def heb_sed():
    R = np.random.default_rng(1700)
    w0, w1, e0, e1 = P(87.3, -64.4), P(84.6, -167.8), P(107.5, -76.4), P(105.9, -167.0)
    for a, b, n, good, hh in ((e0, e1, 13, 0.75, (6.2, 8.8)), (w1, w0, 12, 0.3, (4.6, 6.6))):
        L = math.dist(a, b)
        with A.side(a, b):
            for i in range(n):
                u, w = L * ((i + 0.5) / n - 0.5), L / n - 0.7
                ok = R.random() < good
                with at(0, u, -2.6):
                    chapel(w, R.uniform(*hh), 6.5, np.array(RESTORED_L if ok else RESTORED) * R.uniform(0.94, 1.04), i, not ok)
    x0, x1, z0, z1 = box_of([(61.6, -136.7), (66.2, -136.9), (65.4, -153.9), (57.0, -153.5)])
    E.ruin("stone", [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], 1.2, 0.0, 1.8, 4.2, RESTORED, 17, seg=3.5, closed=True, gap=0.1)
    for i in range(3):
        bx("stone", x1 - 2, x1 - 1, 0, R.uniform(2.5, 4), z0 + 4 + i * 4, z0 + 5 + i * 4, STONE)
    bx("sillares", 94.0, 99.5, 0.0, 1.1, 145.0, 150.0, STONE_D)                # the dais at the south end


# ── The South Tomb and its frieze of cobras ──────────────────────────────────
def cobra(u, y, w, c):
    with at(0, u, w, y):
        A.skin("stone", [(0, 0, 0.0), (0, 0.5, 0.06), (0, 0.95, 0.02)], [0.22, 0.34, 0.16], c, 7, k=0.5)
        A.ball("stone", 0, 1.06, 0.16, 0.19, np.clip(np.asarray(c) * 1.05, 0, 1), 7, (0.85, 0.65, 1.5))


def south_tomb():
    R = np.random.default_rng(3)
    x0, x1 = P(-60.3, -235.0)[0], P(21.3, -235.0)[0]
    E.ruin("mamposteria", [(x0, ZS - 9), (x1, ZS - 9)], 11.5, 0.0, 3.6, 6.8, E.LIME, 5, seg=6.5, found=1.0)
    a0, a1, b0, b1 = box_of([(-61.7, -222.5), (-17.2, -224.6), (-17.0, -209.5), (-60.5, -207.5)])
    E.mastaba("stone", [(a0, b0), (a1 - 0.2, b0), (a1 - 0.2, ZS - 14), (a0, ZS - 14)], 0.0, 3.6, RESTORED, 33, batter=0.06, rim=1.6, sunk=0.8)
    with A.side((a1, ZS - 14), (a1, b0)):
        L = ZS - 14 - b0
        bx("stone", -L / 2, L / 2, -1, 5.0, -1.5, 0.0, RESTORED)
        n = int(L / 2.2)
        for i in range(n):                                                    # panels with their round lintels
            u = -L / 2 + L * (i + 0.5) / n
            bx("stone", u - 0.28, u + 0.28, 0.0, 3.4, 0.0, 0.05, STONE_D * np.array(0.62), "Z")
            for s in (-1, 1):
                bx("stone", u + s * 0.55 - 0.22, u + s * 0.55 + 0.22, 0.0, 4.0, 0.0, 0.26, RESTORED_L, "ZxXY")
        bx("stone", -L / 2, L / 2, 4.0, 5.1, 0.0, 0.34, STONE, "ZxXYy")
        for i in range(int(L / 0.72)):
            cobra(-L / 2 + 0.4 + i * 0.72, 5.1, -0.1, np.array(STONE) * R.uniform(0.92, 1.03))


STONE_D = np.array(STONE_D)


# ── North side, courts, houses ───────────────────────────────────────────────
def house(b, d, h, seed):
    """House of the South / of the North: a solid massif whose south front keeps its door and four fluted columns."""
    x0, x1, z0, z1 = b
    zf = z0 + d
    E.mastaba("mamposteria", [(x0, z0), (x1, z0), (x1, zf - 1.2), (x0, zf - 1.2)], 0.0, h, E.LIME, seed, batter=0.1, sunk=0.5)
    m, w = (x0 + x1) / 2, (x1 - x0) / 2
    R = np.random.default_rng(seed)
    with at(0, m, zf):
        N = 9
        for i in range(N):                                                    # the front, rebuilt to an uneven height
            u0, u1 = -w + 2 * w * i / N, -w + 2 * w * (i + 1) / N
            bx("stone", u0, u1, -1, h * (0.75 + 0.35 * (i in (2, 3, 4)) + 0.1 * R.random()), -1.4, 0, RESTORED_L)
        for u in (-w * 0.62, -w * 0.28, w * 0.28, w * 0.62):
            A.prism("stone", 0.48, 0.38, 0.0, h * R.uniform(0.7, 1.05), STONE, 12, u, 0.25)
        bx("stone", -0.95, 0.35, 0.0, 2.9, -0.02, 0.06, DARK, "Z")
        bx("stone", -1.3, 0.7, 2.9, 3.4, 0.0, 0.3, STONE, "ZxXYy")
    E.ruin("stone", [(x0, zf), (x0, z1), (x1, z1), (x1, zf)], 1.3, 0.0, 0.8, 3.2, RESTORED, seed + 1, seg=5)


def courts():
    for pts in ([(19.2, -110.2), (18.7, -109.0), (17.8, -108.1), (16.5, -107.7), (15.2, -108.0), (14.2, -108.8), (13.7, -110.0), (13.6, -112.9), (19.1, -113.1)],
                [(25.3, -110.4), (24.9, -109.1), (23.9, -108.3), (22.7, -107.9), (21.4, -108.2), (20.4, -109.0), (19.9, -110.2), (19.8, -113.1), (25.2, -113.3)]):
        solid("stone", PR(pts), -0.5, 1.1, STONE)
    solid("stone", PR([(23.6, -63.8), (21.3, -63.8), (21.6, -56.6), (28.3, -56.9), (28.1, -64.0)]), -0.5, 1.0, RESTORED)
    mt = PR([(-10.6, 56.1), (-10.0, 64.9), (-9.4, 64.9), (-7.6, 90.9), (11.2, 89.7), (9.1, 72.6), (12.0, 74.1), (14.5, 89.5), (37.0, 88.0), (35.1, 59.8), (41.7, 59.4)])
    E.ruin("sillares", mt, 1.9, 0.0, 1.0, 4.0, RESTORED, 41, seg=4)
    for pts, s in (([(-5.0, 66.0), (5.0, 65.5), (6.0, 86.0), (-4.0, 86.5)], 42), ([(17.0, 66.0), (33.0, 65.0), (34.0, 85.0), (18.0, 86.0)], 43)):
        E.ruin("stone", PR(pts), 1.3, 0.0, 0.6, 2.8, RESTORED_L, s, seg=3, closed=True, gap=0.1)
    sx, _ = P(47.0, 55.1)
    A.mesh("stone", Mesh(*_serdab(), RESTORED_L).T(sx, 0.0, -(STEPS[0][2] - DZ)))
    house(box_of([(131.5, 49.7), (129.1, -6.8), (114.4, -6.2), (90.9, 17.5), (92.4, 51.4)]), 32.0, 5.6, 51)
    house(box_of([(107.1, 74.5), (90.4, 75.4), (92.3, 106.8), (109.0, 105.9)]), 21.0, 5.2, 55)
    E.ruin("mamposteria", PR([(68.1, -9.4), (69.3, 9.4), (81.4, 8.6), (80.1, -10.2)]), 1.5, 0.0, 0.8, 2.4, E.LIME, 53, closed=True)
    R = np.random.default_rng(12)
    for cx, cz, n in ((15, 180, 60), (40, 190, 50), (-35, 205, 60), (60, 30, 40)):       # stones laid out by the restorers
        E.rocks("sillares", n, lambda Q: (cx + Q.normal(0, 6), 0.0, cz + Q.normal(0, 4)), 0.8, STONE, int(cx + 99))
    for x, z, s, n in ((30, 72, 9, 26), (62, 222, 5, 14), (97, 110, 5, 16), (10, 130, 22, 22), (139, 221, 6, 14)):
        for _ in range(n):
            a, b = x + R.normal(0, s), z + R.normal(0, s)
            if max(abs(a), abs(b) + DZ) > 63:
                O.visitor(a, Y(a, b), b, R)


# ── Round the enclosure: Userkaf, Unas and the tombs of the map ──────────────
def heap(cx, cz, r, top, seed, tan=0.95):
    half = lambda y: (max(r - y / tan, 1.5),) * 2                                # noqa: E731
    E.stepped("sillares", cx, cz, Y(cx, cz), half, E.courses(top, 1.25, 1.05, 0.3, seed), E.LIME, seg=3.6, rough=2.6, corner=r * 0.28, seed=seed, found=8.0, deep=2.9,
              push=lambda f, u, y: 4.0 * max(0, float(noise3(np.array([[f * 20 + u * 3, y * 0.08, seed]]), 0.9, seed)[0]) - 0.45))

    def fall(Q):
        a, d = Q.uniform(0, 2 * math.pi), r * Q.uniform(0.85, 1.4)
        x, z = cx + d * math.cos(a), cz + d * math.sin(a)
        return x, Y(x, z), z
    E.rocks("sillares", 130, fall, 1.9, E.LIME, seed)
    E.rocks("sillares", 26, lambda Q: (cx + Q.normal(0, 3), Y(cx, cz) + top - 0.3, cz + Q.normal(0, 3)), 2.2, E.LIME, seed + 1)


def around():
    GROUND.sheet("suelo", SITE, SAND2, [[(-56, -50), (56, -50), (56, 50), (-56, 50)]], seed=5, var=0.12, freq=0.02)
    heap(204, -260, 32.0, 24.0, 21, 1.0)
    heap(-136, 346, 28.5, 17.0, 22, 1.05)
    R = np.random.default_rng(8)
    for i, (kind, p) in enumerate(PLAN["ruins"]):
        a = K.area(p)
        if kind == "yes" and a < 400:
            solid("plaster", p, min(Y(*q) for q in p) - 1, max(Y(*q) for q in p) + 3.4, (0.84, 0.74, 0.58), "concrete")
        elif a > 30 and a < 420 and len(p) < 9:
            E.mastaba("mamposteria", p, Y, R.uniform(1.2, 2.8), E.LIME, i)
        elif a >= 12:
            E.ruin("mamposteria", p, min(1.4, math.sqrt(a) * 0.14), Y, 0.5, 2.4, E.LIME, i, seg=5, closed=True, gap=0.08)
    for i, l in enumerate(PLAN["walls"]):
        E.ruin("mamposteria", l, 0.9, Y, 0.5, 1.6, E.LIME, 400 + i, seg=7)
    for l in PLAN["roads"]:
        GROUND.path("suelo", l, 5.0, 0.14, (0.74, 0.67, 0.55))


def main():
    around()
    pyramid()
    enclosure()
    colonnade()
    heb_sed()
    south_tomb()
    courts()
    A.save(QID, SITE, vary=0.12, freq=0.03, join={"madera": "stone"})


if __name__ == "__main__":
    main()
