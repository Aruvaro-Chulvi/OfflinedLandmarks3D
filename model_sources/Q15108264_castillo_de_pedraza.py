"""
Castillo de Pedraza (Q15108264), at the end of the rocky spur of the walled village of Pedraza, Segovia (Spain) —
built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: a castle of the 13th century, rebuilt in the 15th (García Herrera) and reformed in the early 16th by
the Fernández de Velasco, dukes of Frías and Constables of Castile, who added the great wall joined to the keep and the
outer wall (barrera) with gun ports and a drawbridge (now gone). The sons of Francis I of France were held there
in 1528–1530. Bought by the painter Ignacio Zuloaga in 1926 and heavily restored (his studio and museum are in it).
Public domain (medieval and Renaissance work; the 20th-century restoration rebuilt the old forms).

What is modelled:
- The keep, 10 × 11 m, rubble with ashlar corners and a broken top without merlons, 20 m over the gate.
- The great wall joined to it with its crown of small corbels and teeth, the ruined turret on it, the door of the yard.
- The outer wall (barrera) of the front and of the south-west with its half-round cubos, the gate between two cubos on
  corbelled feet, the arms, the gun ports and the walk behind the broken parapet; the causeway over the ditch.
- The inner enclosure: the tall north wall with its two rows of windows, the east wall with its tower, the
  crenellated north-west tower and west wall, Zuloaga's house against it, the garden with its pool.
- The rock under the walls on the cliff side. The ditch and the esplanade are the real ground (IGN MDT05).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap ways 105318164, 819375749/50/52/53/54, 597314949/50 (© OpenStreetMap contributors, ODbL), the PNOA
  orthophoto and the IGN height model of buildings (MDS05), which puts right the lean of the towers on the photo.
- Heights: IGN MDS05 (keep 20 m, great wall 12 m, north-west tower 16 m, north wall 9–10 m, outer wall 4.5–5.5 m
  over y = 0) and the photographs on Wikimedia Commons.

Axes (docs/MODEL_SPEC.md): +Y up, the gate front (south-east, towards the esplanade and the village) faces +Z
(heading 134.6°, square to the long axis of the OSM outline), +X points to 44.6°. Origin at the centroid of OSM way
105318164.

    python model_sources/Q15108264_castillo_de_pedraza.py   -> models/Q15108264/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import toledokit as T  # noqa: E402
import villakit as V  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh  # noqa: E402

QID = "Q15108264"
rng = np.random.default_rng(1528)
arr = np.array
STONE = arr((0.885, 0.785, 0.635))      # the golden rough ashlar of the walls
KEEPC = arr((0.875, 0.77, 0.63))        # the rubble of the keep
DRESS = arr((0.915, 0.825, 0.68))       # dressed stone: corners, frames, corbels
ROCKC = arr((0.72, 0.65, 0.545))
ROOF = arr((0.69, 0.54, 0.44))
DARK = arr((0.14, 0.12, 0.10))
WOOD = arr((0.27, 0.19, 0.15))
IRON = arr((0.13, 0.13, 0.13))
PAVE = arr((0.80, 0.735, 0.63))
GRAVEL = arr((0.82, 0.775, 0.69))
LAWN = arr((0.46, 0.52, 0.31))
R_, D_, M_ = "sillares", "arenisca", "mamposter"

TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


# ── Plan ─────────────────────────────────────────────────────────────────────────
KEEP = [(-20.6, 11.4), (-20.6, 22.4), (-10.4, 22.4), (-10.4, 11.4)]
NWT = [(-29.2, -14.6), (-29.2, -7.0), (-21.6, -7.0), (-21.6, -14.6)]
W_END, SW_C, SE_C = (-50.6, -1.4), (-19.4, 28.0), (31.0, 26.6)
NORTH = [(31.2, -18.2), (10.0, -22.6), (-6.0, -26.0), (-14.0, -25.2), (-21.6, -19.6), (-21.6, -14.6)]
YARD, GARD, WEST = 0.0, 0.0, 0.9
WALK = 3.9                                # the walk behind the parapet of the outer wall


def cut(L, lo=1.3, hi=2.6):
    """The stretch −L/2..L/2 in uneven pieces."""
    P = [-L / 2]
    while P[-1] < L / 2 - hi:
        P.append(P[-1] + rng.uniform(lo, hi))
    return P + [L / 2]


def base(f, u0, u1, out=2.6):
    """The foot of a stretch of wall: 1.6 m under the lowest real ground around it."""
    a, n, t = f
    return min(gy(*(a + t * u + n * d)) for u in (u0, (u0 + u1) / 2, u1) for d in (-0.5, 0.6, out)) - 1.6


def frame(a, b):
    a, b = arr(a, float), arr(b, float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    return ((a + b) / 2, arr((-t[1], t[0])), t), L


def port(u, y, w=0.0, s=1.0):
    """A gun port: a low arched mouth in a dressed frame."""
    o = T.op("round", u, 1.15 * s, y, y + 0.85 * s, 5)
    T.arch(D_, o, 0.26, DRESS, w + 0.07, edge=0.09)
    A.flat("stone", T.outline(o), DARK, w + 0.03)
    A.bx(D_, u - 0.85 * s, u + 0.85 * s, y - 0.22, y, w, w + 0.12, DRESS, "xXZYy")


def ruin(a, b, top, th, inside, amp=0.45, walk=None, ports=(), slope=(0.0, 0.0), c=STONE, ends=""):
    """A wall with a broken top: uneven stretches, each down to its own ground; with a walk behind the parapet."""
    f, L = frame(a, b)
    P = cut(L)
    last = None
    with A.side(a, b):
        for u0, u1 in zip(P, P[1:]):
            q = (u0 + u1) / 2 / L + 0.5
            y = top + slope[0] * (1 - q) + slope[1] * q + rng.uniform(-amp, amp * 0.6)
            g = base(f, u0, u1)
            k = c * rng.uniform(0.96, 1.03)
            A.rect(R_, u0, u1, g, y, k, 0.0)
            t = 0.75 if walk is not None else th
            A.add(R_, [(u1, inside - 0.6 if walk is None else walk, -t), (u0, inside - 0.6 if walk is None else walk, -t), (u0, y, -t), (u1, y, -t)], k, (0, 0, -1))
            A.add(R_, [(u0, y, 0), (u1, y, 0), (u1, y, -t), (u0, y, -t)], k * 1.05, (0, 1, 0))
            for y0, u, s in ((last, u0, -1 if last is not None and y > last else 1),):
                if y0 is not None and abs(y - y0) > 0.02:
                    A.add(R_, [(u, min(y, y0), 0), (u, min(y, y0), -t), (u, max(y, y0), -t), (u, max(y, y0), 0)], k * 0.97, (s, 0, 0))
            last = y
        if walk is not None:
            A.up("losas", [(-L / 2, walk, -0.75), (L / 2, walk, -0.75), (L / 2, walk, -th), (-L / 2, walk, -th)], PAVE * 0.95)
            A.add(R_, [(L / 2, inside - 0.6, -th), (-L / 2, inside - 0.6, -th), (-L / 2, walk, -th), (L / 2, walk, -th)], c * 0.97, (0, 0, -1))
        for e in ends:
            u, s = (-L / 2, -1) if e == "x" else (L / 2, 1)
            A.add(R_, [(u, base(f, u, u), 0), (u, base(f, u, u), -th), (u, top, -th), (u, top, 0)], c * 0.97, (s, 0, 0))
        for u, y in ports:
            port(u, y)


def tall(a, b, top, th, inside, ops=(), merl=True, c=STONE, mat=R_, holes=True, band=True):
    """A high wall of the inner enclosure: both faces with the same windows through, its band and its merlons."""
    f, L = frame(a, b)
    g = min(base(f, u, u + 1) for u in np.linspace(-L / 2, L / 2, 9))
    with A.side(a, b):
        T.wall(-L / 2, L / 2, g, top, c, None, list(ops), mat=mat, course=0)
        for o in ops:
            T.reveal(D_, o, th, DRESS * 0.95, None)
            T.arch(D_, o, 0.16, DRESS, 0.03)
        if band:
            A.bx(D_, -L / 2, L / 2, top - 0.35, top, 0.0, 0.22, DRESS, "ZYy")
        A.up("losas", [(-L / 2, top - 0.6, -0.5), (L / 2, top - 0.6, -0.5), (L / 2, top - 0.6, -th), (-L / 2, top - 0.6, -th)], PAVE * 0.9)
        A.bx(R_, -L / 2, L / 2, top, top + 0.55, -0.5, 0.18, c, "zZY")
        A.add(R_, [(L / 2, top - 0.6, -0.5), (-L / 2, top - 0.6, -0.5), (-L / 2, top, -0.5), (L / 2, top, -0.5)], c * 0.95, (0, 0, -1))
        if merl:
            n = max(1, int(L / 2.0))
            for i in range(n):
                u = L * ((i + 0.5) / n - 0.5)
                h = rng.uniform(0.75, 1.05) * (0.55 if rng.random() < 0.15 else 1)
                A.bx(R_, u - 0.55, u + 0.55, top + 0.55, top + 0.55 + h, -0.45, 0.16, c * rng.uniform(0.95, 1.04), "xXzZY")
    with A.side(b, a):
        q = [dict(u=-o["u"], P=o["P"]) for o in ops]
        T.wall(-L / 2, L / 2, inside - 0.6, top - 0.6, c * 0.99, None, q, mat=mat, w=th, course=0)
        for o in q:
            T.arch(D_, o, 0.16, DRESS, th + 0.03)
        if holes:                                                                      # the holes of the beams of the lost floors
            for y in (inside + 3.5,):
                for u in np.arange(-L / 2 + 0.6, L / 2 - 0.5, 0.95):
                    A.rect("stone", u - 0.11, u + 0.11, y, y + 0.22, DARK * 1.5, th + 0.02)


def cubo(x, z, r, y1, y0=None, c=STONE, seg=16, ports=(), foot=False, cap_=True):
    """A half-round tower of the outer wall, with its worn coping."""
    y0 = min(gy(x + r * math.cos(t), z + r * math.sin(t)) for t in np.linspace(0, 6.28, 9)) - 1.6 if y0 is None else y0
    if foot:                                                                           # standing on rings of corbels
        P = [(0.35, y0), (0.35 * r + 0.2, y0 + 0.25)]
        for k in range(4):
            q = r * (0.55 + 0.45 * (k + 1) / 4)
            P += [(q, y0 + 0.3 + 0.38 * k), (q, y0 + 0.62 + 0.38 * k)]
        A.lat(D_, P, DRESS, seg, x, z)
        y0 += 1.7
    A.prism(R_, r, r * 0.985, y0, y1, c, seg, x, z, caps="")
    A.lat(D_, [(r * 0.985, y1 - 0.02), (r + 0.16, y1 + 0.03), (r + 0.18, y1 + 0.22), (r * 0.8, y1 + 0.42), (0.0, y1 + 0.55)], DRESS, seg, x, z)
    for ang, y in ports:
        with A.at(ang, x + r * math.sin(math.radians(ang)), z + r * math.cos(math.radians(ang))):
            port(0.0, y, -0.02, 0.8)


def outer():
    a, b = SW_C, SE_C
    X = lambda x: (x - (a[0] + b[0]) / 2)                                              # noqa: E731
    ruin(a, (-7.3, 27.75), 5.1, 2.5, YARD, 0.6, WALK, [(1.2, 0.9)], (0.6, 0.0))
    ruin((-3.4, 27.7), b, 5.0, 2.5, YARD, 0.65, WALK, [(-12.2, 0.8), (-3.0, 0.7), (6.5, 0.7), (12.5, 0.5)], (0.2, 0.5))
    ruin(W_END, a, 4.9, 2.2, WEST, 0.6, WALK, [(-14.0, 1.0), (-3.5, 0.2), (8.5, -0.2), (17.5, 0.0)], (0.4, 0.5))
    ruin((-29.2, -13.6), (-39.8, -12.4), 2.2, 1.0, WEST, 0.15)
    ruin((-39.8, -12.4), W_END, 2.6, 1.3, WEST, 0.25)
    # the terrace outside the east wall
    ruin((41.0, 23.5), (41.4, -2.4), -0.9, 0.9, -2.2, 0.25)
    ruin((41.4, -2.4), (32.0, -2.8), -0.9, 0.9, -2.2, 0.25)
    ruin((33.6, 25.4), (41.0, 23.5), -0.9, 0.9, -2.2, 0.25)
    A.up("jardin", [(31.0, -2.2, -2.8), (41.3, -2.2, -2.4), (41.0, -2.2, 23.5), (31.0, -2.2, 26.0)], LAWN)
    cubo(-17.3, 29.4, 2.45, 7.0, ports=[(-10, 1.0)])
    cubo(-8.4, 28.0, 1.7, 7.5, 0.55, foot=True)
    cubo(-2.3, 28.0, 1.7, 7.5, 0.55, foot=True)
    cubo(15.1, 27.6, 2.2, 6.9, ports=[(0, 1.0)])
    cubo(32.4, 27.6, 3.4, 7.4, seg=20, ports=[(0, 1.6), (60, 1.6)])
    cubo(-31.4, 17.3, 1.9, 6.5, ports=[(-45, 0.4)])
    cubo(-52.0, -2.0, 2.8, 3.6, seg=18)
    cubo(-41.0, -12.0, 2.2, 3.3)
    with A.at(0, -52.0, -2.0):
        for k in range(12):
            with A.at(30 * k):
                V.rail(-0.72, 0.72, 4.05, 2.55, 0.95, IRON, 0.24)
    # the gate
    with A.side((-7.3, 27.75), (-3.4, 27.7)):
        d = T.op("pointed", 0.0, 2.3, 0.0, 3.3, 8)
        T.wall(-1.95, 1.95, -5.5, 6.2, STONE * 1.02, None, [d], w=0.25, mat=D_, course=0)
        T.reveal(D_, d, 0.7, DRESS * 0.95, None, 0.25, sill=PAVE)
        T.arch(D_, d, 0.55, DRESS * 1.04, 0.3, edge=0.05)
        A.flat("madera", T.outline(d), WOOD, -0.45)
        A.rect("madera", -0.03, 0.03, 0.0, 3.2, WOOD * 0.5, -0.43)
        A.bx("madera", 0.2, 0.95, 0.05, 1.85, -0.45, -0.41, WOOD * 1.3, "xXZY")
        for i in range(9):
            for j in range(12):
                u, y = -1.0 + 0.25 * i, 0.2 + 0.25 * j
                if abs(u) < 1.08 * math.sqrt(max(0.0, 1 - max(0.0, (y - 1.7) / 1.6) ** 1.6)) and not (0.15 < u < 1.0 and y < 1.9):
                    A.rect("hierro", u - 0.04, u + 0.04, y - 0.04, y + 0.04, IRON * 0.8, -0.43)
        A.slab(D_, [(-0.45, 5.2), (0.45, 5.2), (0.45, 4.6), (0.0, 4.15), (-0.45, 4.6)][::-1], 0.25, 0.38, DRESS * 1.05)
        for k in (-1, 1):
            A.bx("hierro", *sorted((k * 0.75, k * 1.5)), 4.6, 5.35, 0.25, 0.32, IRON * 1.4, "xXZYy")
        A.bx(D_, -0.75, 0.75, 5.5, 5.75, 0.25, 0.42, DRESS, "xXZYy")
        A.bx(R_, -1.95, 1.95, 5.0, 6.2, -2.3, 0.25, STONE, "z")
        A.up("losas", [(-1.95, 6.2, 0.25), (1.95, 6.2, 0.25), (1.95, 6.2, -2.3), (-1.95, 6.2, -2.3)], PAVE)
        for u in (-1.35, 0.15, 1.45):
            A.bx(R_, u - 0.35, u + 0.35, 6.2, 6.2 + rng.uniform(0.4, 0.9), -0.4, 0.25, STONE, "xXzZY")
        A.bx(R_, -1.95, -1.15, YARD - 0.5, 5.0, -2.4, -0.7, STONE, "Xz")
        A.bx(R_, 1.15, 1.95, YARD - 0.5, 5.0, -2.4, -0.7, STONE, "xz")
        A.bx("losas", -1.6, 1.6, -5.5, 0.02, -2.6, 0.3, PAVE, "Y")
    # the causeway that took the place of the drawbridge
    x0, x1 = -7.2, -3.4
    A.bx(R_, x0, x1, min(gy(x, z) for x in (x0, x1) for z in (28, 31, 34, 37)) - 1.5, 0.0, 28.0, 38.2, STONE * 0.96, "xXZ")
    A.up("losas", [(x0, 0.02, 28.0), (x1, 0.02, 28.0), (x1, 0.02, 38.2), (x0, 0.02, 38.2)], PAVE)
    for x in (x0 + 0.2, x1 - 0.2):
        A.bx(R_, x - 0.24, x + 0.24, 0.0, 0.62, 29.6, 38.2, STONE * 0.95, "xXzZY")
        for z in (30.0, 37.9):
            A.bx(D_, x - 0.36, x + 0.36, 0.0, 0.85, z - 0.36, z + 0.36, DRESS, "xXzZY")
            A.ball(D_, x, 1.2, z, 0.38, DRESS, 10)


def lattice(o, k=0.25, d=0.35):
    T.reveal(D_, o, d, DRESS * 0.95, DARK, 0.0, "vidrio")
    T.arch(D_, o, 0.2, DRESS, 0.03)
    u, w, y0, y1 = o["u"], 2 * o["P"][0][1], o["P"][0][0], o["P"][-1][0]
    for x in np.linspace(u - w / 2, u + w / 2, max(3, int(w / k) + 1)):
        A.rect("hierro", x - 0.02, x + 0.02, y0, y1, IRON, -0.05)
    for y in np.linspace(y0, y1, max(3, int((y1 - y0) / 0.4) + 1)):
        A.rect("hierro", u - w / 2, u + w / 2, y - 0.02, y + 0.02, IRON, -0.045)


def keep():
    top = 19.4
    W = {0: [T.op("flat", 0.8, 0.9, 9.0, 10.3)], 1: [T.op("flat", 0.6, 1.15, 13.2, 15.0), T.op("flat", 0.7, 1.25, 5.6, 7.9)],
         2: [T.op("flat", 1.2, 2.9, 6.6, 8.5), T.op("flat", -2.4, 1.3, 1.4, 3.1), T.op("flat", 1.0, 0.8, 13.6, 14.8)], 3: [T.op("flat", 0.0, 0.9, 14.0, 15.3)]}
    for i, (a, b, L) in enumerate(A.sides(KEEP)):
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L
        k = 1 if n[1] > 0.5 else 0 if n[0] < -0.5 else 2 if n[0] > 0.5 else 3
        with A.side(a, b):
            T.wall(-L / 2, L / 2, -4.5, top, KEEPC, STONE, W[k], mat=M_, bmat=R_, quoin=0.95, course=0)
            for o in W[k]:
                lattice(o)
            if k == 1:
                A.bx(D_, -0.15, 1.6, 5.35, 5.6, 0.0, 0.7, DRESS, "xXZYy")
                V.rail(-0.1, 1.55, 5.6, 0.62, 0.95, IRON, 0.16)
                A.bx(D_, -0.35, 1.8, 8.05, 8.3, 0.0, 0.16, DRESS, "xXZYy")
            if k == 2:
                A.bx(D_, -0.5, 2.9, 8.6, 8.85, 0.0, 0.2, DRESS, "xXZYy")
                for j in range(6):
                    A.bx(R_, -5.2 + 0.32 * j, -1.5, 0.0, 0.23 * (j + 1), 0.0, 1.5, STONE, "xXZY")
            for u0, u1 in zip(*(lambda P: (P, P[1:]))(cut(L, 0.9, 1.7))):                # the broken edge
                y = top + rng.uniform(0.15, 1.05)
                A.bx(M_, u0, u1, top, y, -0.8, 0.0, KEEPC * rng.uniform(0.94, 1.03), "xXzZY")
            for u in np.arange(-L / 2 + 0.9, L / 2 - 0.5, 1.7):                         # scaffold holes and spouts under it
                A.rect("stone", u - 0.12, u + 0.12, top - 1.5, top - 1.25, DARK, 0.02)
            for q in range(14):
                u, y = rng.uniform(-L / 2 + 1.2, L / 2 - 1.2), rng.uniform(4, top - 2)
                if all(abs(u - o["u"]) > 1.8 for o in W[k]):
                    A.rect("stone", u - 0.09, u + 0.09, y, y + 0.18, DARK * 1.4, 0.02)
    A.hip("teja", [(-19.8, 21.6), (-11.2, 21.6), (-11.2, 12.2), (-19.8, 12.2)], top - 0.2, 1.3, ROOF, (4.2, 4.2))
    A.deck("losas", A.grow(KEEP, -0.4), top - 0.25, PAVE * 0.85)


def great_wall():
    top, th = 11.2, 3.4
    a, b = (-10.4, 13.4), (31.0, 12.6)
    L = math.dist(a, b)
    O = [T.op("pointed", -13.2, 1.5, 0.0, 2.9, 7), T.op("flat", -8.0, 0.7, 6.2, 7.3), T.op("flat", 4.0, 0.7, 6.4, 7.5), T.op("pointed", 13.0, 1.0, 5.8, 7.6, 6)]
    with A.side(a, b):
        T.wall(-L / 2, L / 2, -3.0, top, STONE, None, O, mat=R_, course=0)
        for i, o in enumerate(O):
            T.reveal(D_, o, 0.5, DRESS * 0.95, WOOD if i == 0 else DARK, 0.0, "madera" if i == 0 else "vidrio")
            T.arch(D_, o, 0.3 if i == 0 else 0.16, DRESS, 0.04)
        for u in np.arange(-L / 2 + 1, L / 2, 2.3):
            A.rect("stone", u - 0.1, u + 0.1, 4.6 + 0.3 * math.sin(u), 4.8 + 0.3 * math.sin(u), DARK * 1.5, 0.02)
        A.add(R_, [(L / 2, -5, 0), (L / 2, -5, -th), (L / 2, top, -th), (L / 2, top, 0)], STONE * 0.97, (1, 0, 0))
        A.add(R_, [(-L / 2, -3, 0), (-L / 2, -3, -th), (-L / 2, top, -th), (-L / 2, top, 0)], STONE * 0.97, (-1, 0, 0))
        A.up("losas", [(-L / 2, top, 0), (L / 2, top, 0), (L / 2, top, -th), (-L / 2, top, -th)], PAVE * 0.95)
    for p, q, w in ((a, b, 0.0), (b, a, th)):
        with A.side(p, q):
            if w:
                Q = [T.op("round", u, 1.3, 3.8, 5.8, 6) for u in (-14, -7, 0, 7, 14)] + [T.op("round", -3.5, 2.0, 0.0, 3.2, 7)]
                T.wall(-L / 2, L / 2, -1.0, top, STONE * 0.98, None, Q, w=w, mat=R_, course=0)
                for o in Q:
                    T.reveal(D_, o, 0.6, DRESS * 0.95, DARK, w)
                    T.arch(D_, o, 0.2, DRESS, w + 0.03)
            n = int(L / 0.92)
            for i in range(n):                                                          # the crown: a corbel and a tooth for each step
                u = L * ((i + 0.5) / n - 0.5)
                c = DRESS * rng.uniform(0.93, 1.03)
                A.bx(D_, u - 0.2, u + 0.2, top - 0.75, top - 0.4, w, w + 0.24, c * 0.97, "xXZy")
                A.bx(D_, u - 0.2, u + 0.2, top - 0.4, top - 0.05, w, w + 0.46, c, "xXZy")
                A.bx(D_, u - 0.24, u + 0.24, top + 0.15, top + 0.62, w + 0.05, w + 0.48, c, "xXzZY")
            A.bx(D_, -L / 2, L / 2, top - 0.05, top + 0.15, w, w + 0.5, DRESS, "zZYy")
    x, z = 11.0, 11.4                                                                   # the ruined turret
    for d in (-0.95, 0.75):
        A.bx(R_, x + d - 0.3, x + d + 0.3, top, top + (2.1 if d < 0 else 1.7), z - 0.9, z + 0.9, STONE, "xXzZY")
    A.bx(D_, x - 1.25, x + 1.05, top + 1.55, top + 1.85, z - 0.95, z + 0.95, DRESS, "xXzZYy")
    A.bx("hierro", 30.2, 30.26, top, top + 4.2, 12.0, 12.06, IRON * 3)


def inner():
    # the north wall on the cliff, with the windows of the lost halls
    W = {0: [T.op("round", u, 1.5, 3.9, 6.0, 5) for u in (-7.5, 0.0, 7.0)], 1: [T.op("round", u, 1.6, 3.9, 6.2, 5) for u in (-5.2, 0.4, 5.4)] + [T.op("round", 3.0, 1.4, 7.0, 8.6, 5)],
         2: [T.op("round", 0.0, 1.5, 3.9, 6.0, 5)], 3: [T.op("round", 0.0, 1.5, 3.9, 6.0, 5)]}
    for i, (a, b) in enumerate(zip(NORTH, NORTH[1:])):
        ops = W.get(i, [])
        if i < 2:
            ops = ops + [T.op("round", u, 1.3, 0.7, 2.1, 5) for u in ((-3.6, 3.2) if i == 0 else (-2.4, 2.9))]
        tall(a, b, 9.6, 1.9, GARD, ops)
    # the east wall and its tower
    tall((31.0, 12.6), (31.1, 1.9), 8.2, 2.4, GARD, [T.op("round", 0.0, 1.4, 3.6, 5.4, 5)], merl=False)
    tall((31.1, -4.0), (31.2, -18.2), 8.8, 2.4, GARD, [T.op("round", 1.5, 1.4, 3.6, 5.4, 5)])
    R = [(27.8, -4.2), (27.8, 2.1), (34.0, 2.1), (34.0, -4.2)]
    block(R, 11.4, [2], mer=False)
    # the crenellated tower of the north-west and the west wall up to the keep
    block(NWT, 14.6, [], M_)
    tall((-21.6, -7.0), (-20.6, 11.4), 11.4, 1.6, GARD, [], holes=False)
    f = ((-21.6, -7.0), (-20.6, 11.4))
    with A.side(*f):
        for u, y, w, h in ((-5.6, 4.6, 1.2, 1.6), (-1.2, 4.6, 1.2, 1.6), (3.6, 4.6, 1.2, 1.6), (-6.4, 2.6, 0.35, 0.8), (-2.2, 1.9, 0.45, 0.9), (6.4, 7.0, 0.8, 1.1)):
            o = T.op("flat", u, w, y, y + h)
            T.arch(D_, o, 0.18, DRESS, 0.05, edge=0.05)
            A.flat("vidrio", T.outline(o), DARK, 0.03)
            A.rect("madera", u - 0.03, u + 0.03, y, y + h, WOOD, 0.04)
            A.rect("madera", u - w / 2, u + w / 2, y + h / 2 - 0.03, y + h / 2 + 0.03, WOOD, 0.04)
    # Zuloaga's house against the west wall
    R = [(-19.6, -13.4), (-19.8, 7.6), (-11.8, 7.6), (-11.8, -13.4)]
    for a, b, L in A.sides(R):
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L
        with A.side(a, b):
            O = [T.op("flat", L * ((k + 0.5) / 5 - 0.5), 1.0, y, y + 1.7) for k in range(5) for y in (1.0, 5.4)] if n[0] > 0.5 else []
            T.wall(-L / 2, L / 2, -1.5, 8.8, STONE * 0.99, None, O, mat=R_, course=0)
            for o in O:
                T.reveal(D_, o, 0.25, DRESS * 0.95, DARK, 0.0, "vidrio")
                T.arch(D_, o, 0.17, DRESS, 0.04)
    A.hip("teja", [(-11.4, 8.0), (-11.4, -13.8), (-20.0, -13.8), (-20.0, 8.0)], 8.8, 2.4, ROOF, (None, None), 0.3)
    A.bx(R_, -16.6, -15.7, 9.5, 12.2, -3.0, -2.2, STONE, "xXzZY")
    A.bx(R_, -20.6, -10.6, -1.0, 7.2, 7.5, 11.5, STONE, "xXzZ")
    A.up("teja", [(-20.6, 7.3, 7.4), (-10.4, 7.3, 7.4), (-10.4, 8.4, 11.5), (-20.6, 8.4, 11.5)], ROOF * 0.95)


def block(R, top, win, mat=R_, mer=True):
    g = min(gy(*p) for p in A.grow(R, 1.0)) - 1.6
    for a, b, L in A.sides(R):
        with A.side(a, b):
            O = [T.op("round", 0.0, 0.9, 6.5, 8.0, 5)] if win else []
            T.wall(-L / 2, L / 2, g, top, KEEPC if mat == M_ else STONE, STONE, O, mat=mat, bmat=R_, quoin=0.7, course=0)
            for o in O:
                T.reveal(D_, o, 0.4, DRESS * 0.95, DARK)
                T.arch(D_, o, 0.18, DRESS, 0.03)
            if mer:
                A.bx(D_, -L / 2 - 0.25, L / 2 + 0.25, top - 0.3, top, -0.1, 0.25, DRESS, "ZYy")
                A.bx(R_, -L / 2 - 0.2, L / 2 + 0.2, top, top + 0.75, -0.45, 0.2, STONE, "xXzZY")
                for i in range(4):
                    u = L * ((i + 0.5) / 4 - 0.5) * 1.06
                    A.bx(R_, u - 0.6, u + 0.6, top + 0.75, top + 1.75 + rng.uniform(-0.12, 0.1), -0.42, 0.18, STONE * rng.uniform(0.95, 1.03), "xXzZY")
            else:
                for u0, u1 in zip(*(lambda P: (P, P[1:]))(cut(L, 0.9, 1.7))):
                    A.bx(R_, u0, u1, top, top + rng.uniform(0.1, 0.8), -0.6, 0.0, STONE * rng.uniform(0.95, 1.03), "xXzZY")
    A.deck("losas", R, top + 0.02, PAVE * 0.9)


def floors():
    y = YARD
    A.deck("losas", [(-20.6, 22.3), (-20.6, 27.0), (3.0, 26.6), (3.0, 13.2), (-10.5, 13.3), (-10.5, 22.3)][::1] if A.ring_area([(-20.6, 22.3), (-20.6, 27.0), (3.0, 26.6), (3.0, 13.2), (-10.5, 13.3), (-10.5, 22.3)]) > 0
           else [(-20.6, 22.3), (-20.6, 27.0), (3.0, 26.6), (3.0, 13.2), (-10.5, 13.3), (-10.5, 22.3)][::-1], y, PAVE)
    q = [(3.0, 13.2), (3.0, 26.6), (31.0, 26.0), (31.0, 12.6)]
    A.deck("jardin", q if A.ring_area(q) > 0 else q[::-1], y, LAWN)
    ruin((29.6 + 1.4, 26.0), (31.0, 12.6), 4.6, 1.4, YARD, 0.3)
    A.up("losas", [(3.0, y + 0.02, 14.0), (17.0, y + 0.02, 14.0), (17.0, y + 0.02, 15.6), (3.0, y + 0.02, 17.6)], PAVE * 0.97)
    for k, s in enumerate((2.2, 1.65, 1.1)):                                            # the steps of the cross
        A.bx(D_, 20.4 - s, 20.4 + s, y + 0.28 * k, y + 0.28 * (k + 1), 18.6 - s, 18.6 + s, DRESS, "xXzZY")
    A.bx(D_, 20.1, 20.7, y + 0.84, y + 2.1, 18.3, 18.9, DRESS, "xXzZY")
    # the stair from the yard up to the walk
    for k in range(10):
        A.bx(R_, 3.0 + 0.35 * k, 3.0 + 0.35 * (k + 1), y - 0.3, y + 0.39 * (k + 1), 23.6, 25.3, STONE, "xXzY")
    # the garden
    G = [(31.0, 10.0), (31.1, -18.0), (10.0, -22.4), (-6.0, -25.8), (-14.0, -25.0), (-21.5, -19.5), (-21.5, 10.0)]
    pool = [(22.6, -11.2), (26.3, -11.5), (27.2, -2.1), (23.5, -1.7)]
    A.deck("jardin", G if A.ring_area(G) > 0 else G[::-1], GARD, LAWN, [pool])
    for P in ([(-9.5, -15.0), (9.5, -15.6), (9.5, -12.0), (-9.5, -11.4)], [(3.0, -12.0), (6.0, -12.0), (6.2, 9.0), (2.6, 9.0)], [(-14.0, -23.5), (-11.8, -23.5), (-11.8, -13.0), (-14.0, -13.0)], [(-11.8, -13.0), (-9.6, -13.0), (-9.6, 9.0), (-11.8, 9.0)]):
        A.deck("suelo", P if A.ring_area(P) > 0 else P[::-1], GARD + 0.03, GRAVEL)
    for a, b, L in A.sides(pool):
        with A.side(b, a):
            A.rect("marmol", -L / 2, L / 2, GARD - 0.6, GARD + 0.12, (0.86, 0.88, 0.88), 0.0)
            A.bx("losas", -L / 2 - 0.5, L / 2 + 0.5, GARD, GARD + 0.12, -0.6, 0.0, PAVE * 1.03, "zY")
    A.deck("water", pool if A.ring_area(pool) > 0 else pool[::-1], GARD - 0.12, (0.33, 0.55, 0.62))
    for x0, x1, z0, z1 in ((-9.0, 2.4, -10.8, -10.1), (6.6, 13.0, -10.8, -10.1), (-9.0, 2.4, 5.0, 5.7), (6.6, 20.0, 5.0, 5.7)):      # hedges
        A.bx("jardin", x0, x1, GARD, GARD + 0.8, z0, z1, (0.27, 0.37, 0.22), "xXzZY")
    # the west bailey with its terrace
    B = [(-49.8, -1.4), (-20.6, 26.0), (-20.6, 11.4), (-21.6, -7.0), (-29.2, -7.0), (-29.2, -12.6), (-39.8, -11.4)]
    A.deck("jardin", B if A.ring_area(B) > 0 else B[::-1], WEST, LAWN * 0.97)
    Q = [(-38.8, -11.4), (-33.0, -8.0), (-29.3, -7.0), (-29.3, -12.5)]
    A.deck("losas", Q if A.ring_area(Q) > 0 else Q[::-1], WEST + 0.03, arr((0.80, 0.64, 0.54)))
    # the ivy on the inside of the diagonal wall
    with A.side((-20.6, 26.0), (-49.8, -1.4)):
        r = np.random.default_rng(12)
        for k in range(26):
            A.clump(r.uniform(-16, 17), WEST + r.uniform(1.0, 2.7), 0.62, r.uniform(0.7, 1.1), arr((0.26, 0.37, 0.18)) * r.uniform(0.85, 1.15), 90 + k, 5, 1.0)


def rock():
    """The living rock under the walls of the cliff side, from the foot of the masonry out to the real slope."""
    P = [(41.4, -3.4), (32.6, -4.4), (31.8, -18.6), (10.0, -23.2), (-6.0, -26.6), (-14.4, -25.8), (-22.2, -19.8), (-29.9, -15.2), (-39.9, -13.2), (-51.6, -3.6)]
    pts = []
    for a, b in zip(P, P[1:]):
        n = max(1, int(math.dist(a, b) / 2.4))
        pts += [tuple(arr(a) + (arr(b) - arr(a)) * k / n) for k in range(n)]
    pts.append(P[-1])
    Q = arr(pts)
    d = np.gradient(Q, axis=0)
    N = np.stack([-d[:, 1], d[:, 0]], 1)
    N /= np.linalg.norm(N, axis=1)[:, None]
    rows = [(-0.55, -1.4), (0.35, -2.0), (0.9, -4.2), (1.7, -6.6), (3.4, -9.4), (4.6, -12.0)]
    VV, F, C = [], [], []
    r = np.random.default_rng(77)
    for j, (o, y) in enumerate(rows):
        for (x, z), n in zip(Q, N):
            k = (o + r.uniform(-0.35, 0.45) * (j > 0))
            px, pz = x + n[0] * k, z + n[1] * k
            g = gy(px, pz)
            yy = y + r.uniform(-0.5, 0.5) * (j > 0)
            t = j / (len(rows) - 1)
            yy = min(yy, -1.2) if j < 2 else max(yy, g - 1.2) * (1 - t) + (g - 1.2) * t
            VV.append((px, yy, pz))
            C.append(ROCKC * r.uniform(0.86, 1.1))
    m = len(Q)
    for j in range(len(rows) - 1):
        for i in range(m - 1):
            a, b, c, e = j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i
            F += [(a, b, c), (a, c, e)]
    M = Mesh(VV, F, arr(C))
    v = M.v
    nn = np.cross(v[M.f[:, 1]] - v[M.f[:, 0]], v[M.f[:, 2]] - v[M.f[:, 0]])
    ctr = v[M.f].mean(1)
    bad = nn[:, 1] < 0
    bad = np.where(np.abs(nn[:, 1]) > 0.02 * np.linalg.norm(nn, axis=1), bad, False)
    if bad.mean() > 0.5:
        M.f = M.f[:, ::-1]
    A.mesh("roca", M)


def cedar(x, z, y, h, r, c, seed, bare=0.2):
    R = np.random.default_rng(seed)
    A.limb("madera", (x, y - 0.3, z), (x + 0.2, y + 0.9 * h, z), 0.028 * h, 0.06, (0.46, 0.38, 0.31), 7)
    for k in range(13):
        t = k / 12
        q = r * (0.35 + 0.65 * math.sin(math.pi * min(1.0, 0.22 + 0.86 * t))) * R.uniform(0.8, 1.1)
        a, d = R.uniform(0, 6.28), 0.45 * q * (1 - 0.7 * t)
        A.clump(x + d * math.cos(a), y + h * (bare + (0.95 - bare) * t), z + d * math.sin(a), 0.62 * q, c * R.uniform(0.86, 1.12), seed * 31 + k, 5, 1.0)


def trees():
    C = arr((0.25, 0.34, 0.20))
    cedar(10.6, 22.4, YARD, 12.0, 3.0, C, 5)
    cedar(13.2, 23.6, YARD, 10.0, 2.4, C * 1.05, 6)
    cedar(-14.6, 25.0, YARD, 7.5, 1.7, C, 7, 0.05)
    for i, (x, z, h, r) in enumerate(((-6.0, -5.0, 10.0, 3.0), (0.0, -4.0, 8.2, 2.6), (-3.0, 1.5, 9.0, 2.8), (14.0, -4.5, 8.6, 3.0), (18.0, -1.0, 8.4, 2.7), (11.0, 1.5, 8.0, 2.5))):
        A.leafy(x, z, GARD, h, r, arr((0.33, 0.44, 0.21)) * rng.uniform(0.9, 1.1), 40 + i)
    cedar(-8.0, -17.6, GARD, 9.0, 1.6, C, 21, 0.06)
    cedar(12.0, -13.6, GARD, 9.0, 1.6, C, 22, 0.06)
    r = np.random.default_rng(9)
    for x, z, q in ((-14.0, 33.8, 1.3), (23.0, 33.4, 1.9), (5.0, 35.0, 0.9)):         # bushes in the ditch
        for k in range(6):
            a, b = x + r.normal(0, 0.6) * q, z + r.normal(0, 0.5) * q
            A.clump(a, gy(a, b) + q * r.uniform(0.4, 1.3), b, q * 0.8, C * r.uniform(1.1, 1.5), 400 + k, 6, 1.0)


def main():
    keep()
    great_wall()
    outer()
    inner()
    floors()
    rock()
    trees()
    A.save(QID, vary=0.09, freq=0.2)


if __name__ == "__main__":
    main()
