"""
Santa María la Blanca, the old Main Synagogue of Toledo (Q1568115) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: synagogue of about 1180 (date on a beam; rebuilt in the 13th century), Mudéjar work of Muslim
builders for the Jewish community; church from 1411, chapels at the head by Alonso de Covarrubias (died 1570) in
the 16th century; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 150415814: a slightly skewed block 21.3 m wide and 25–28.5 m long, long axis at 73.8°. The five
  naves run along it, from the foot (west, on the garden) to the head with the chapels (east). The garden courtyard
  in front of the foot and along the north side is the OSM area way 150415800 (tourism=attraction), entered from
  the street through a gate up a few steps.
- Main façade: the foot of the naves on the garden, facing 253.8° (west-south-west).
- Wikipedia: five naves on 32 octagonal brick pillars with horseshoe arches, white plain walls, a sober exterior.
  The naves step up to the central one, as on the photos of the foot and on the PNOA orthophoto (the parallel
  ridges of the roofs): outer naves 4.1 m wide with walls 6 m high and lean-to roofs, the inner ones 4.0 m, raised
  to 8.2–9.6 m, the central one 5.0 m wide, eaves 10.6 m, ridge 12.2 m (estimated on the photos, ±10 %).
  A brick plinth below, whitewashed plaster above, big modern glazed windows in the foot, Arab tiles.

Axes (docs/MODEL_SPEC.md): +Y up, the foot of the naves faces +Z, +X to the south-south-east (heading − 90°),
origin at the centroid of the OSM outline; y = 0 is the ground at the door in the foot (ground_at). The ground
falls about 3 m from the head to the street in front of the garden ("ground": "keep").

    python model_sources/Q1568115_santa_maria_la_blanca.py   -> models/Q1568115/model.glb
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

QID = "Q1568115"
rng = np.random.default_rng(1180)
arr = np.array
PLAS = arr((0.955, 0.905, 0.80))       # the ochre-white plaster
BRK = arr((0.90, 0.80, 0.675))         # old thin bricks
RUB = arr((0.82, 0.765, 0.67))
ROOF = arr((0.70, 0.585, 0.49))
STONE = arr((0.80, 0.755, 0.67))
GLASS = arr((0.23, 0.26, 0.28))
FRAME = arr((0.20, 0.16, 0.13))
WOOD = arr((0.46, 0.25, 0.15))
SAND = arr((0.84, 0.76, 0.63))
PAVE = arr((0.76, 0.70, 0.62))
LEAF = arr((0.24, 0.33, 0.20))
P_, B_, M_ = "stucco", "ladrill", "mamposter"
FOUND = -4.0
GARDEN = -0.15                          # the garden floor, a step below the door

# OSM way 150415814 in model metres (osm.py --heading 253.8): the foot (+z) and the head (−z) edges
NW, SW, NE, SE = (-10.5, 14.2), (10.8, 13.05), (-10.5, -11.5), (10.8, -15.3)
GARDEN_RING = [(-27.8, 35.9), (-17.7, 35.7), (-5.9, 35.6), (-5.9, 30.4), (-2.1, 30.6), (17.8, 31.1), (13.2, 12.9),
               (10.8, 13.05), (-10.5, 14.2), (-10.5, -11.5), (-22.4, -9.4), (-20.8, -1.4), (-20.3, 6.2),
               (-19.3, 15.3), (-17.7, 17.5), (-17.5, 23.3), (-17.4, 25.0), (-22.9, 25.0), (-23.0, 29.3), (-28.5, 28.9)]
# the roofs of the five naves: x0, x1, y at x0, y at x1
ROOFS = [(-10.5, -6.4, 6.2, 8.0), (-6.4, -2.45, 8.4, 10.2), (-2.45, 0.1, 10.6, 12.0), (0.1, 2.65, 12.0, 10.6),
         (2.65, 6.6, 10.2, 8.4), (6.6, 10.8, 8.0, 6.2)]


def zf(x):
    return 14.2 - 1.15 * (x + 10.5) / 21.3


def zb(x):
    return -11.5 - 3.8 * (x + 10.5) / 21.3


def grid(u, w, y0, y1, d, k=0.56):
    """A tall window of square panes in dark iron bars, set d deep."""
    o = T.op("flat", u, w, y0, y1)
    A.flat("vidrio", T.outline(o), GLASS, -d)
    n, m = max(2, int(round(w / k))), max(2, int(round((y1 - y0) / k)))
    for i in range(n + 1):
        x = u - w / 2 + w * i / n
        A.bx("hierro", x - 0.035, x + 0.035, y0, y1, -d, -d + 0.08, FRAME, "xXZ")
    for j in range(m + 1):
        y = y0 + (y1 - y0) * j / m
        A.bx("hierro", u - w / 2, u + w / 2, y - 0.035, y + 0.035, -d, -d + 0.07, FRAME, "ZYy")


def beam(u, w, y, h=0.34, out=0.22, d=0.4):
    A.bx("madera", u - w / 2 - 0.25, u + w / 2 + 0.25, y, y + h, -d, out, FRAME * 1.5, "xXZYy")


def foot():
    """The west front on the garden: a stepped gable of plaster over a brick plinth, with its three great glazed windows."""
    with A.side(NW, SW):
        X = lambda x: (x - 0.15) * 1.0015                                            # noqa: E731
        top = [(X(ROOFS[0][0]), ROOFS[0][2])]
        for x0, x1, a, b in ROOFS:
            top += [(X(x0), a), (X(x1), b)]
        prof = [(X(-10.5), 3.2), (X(10.8), 3.2)] + [q for q in top[1:]][::-1]
        prof = [q for i, q in enumerate(prof) if i == 0 or math.dist(q, prof[i - 1]) > 1e-6]
        O = [T.op("flat", X(-4.4), 3.3, 3.5, 8.7), T.op("flat", X(0.1), 2.8, 3.2001, 9.0), T.op("flat", X(4.6), 2.9, 3.5, 8.3),
             T.op("flat", X(8.4), 0.85, 4.5, 5.5), T.op("flat", X(-0.75), 0.55, 9.55, 10.4), T.op("flat", X(0.95), 0.55, 9.55, 10.4)]
        ocu = [(X(0.1) + 0.32 * math.cos(t), 11.15 + 0.32 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
        A.flat(P_, prof, PLAS, 0.0, [T.outline(o) for o in O] + [ocu])
        A.disc("vidrio", X(0.1), 11.15, 0.34, GLASS * 0.7, -0.15, 10)
        A.ring(P_, X(0.1), 11.15, 0.32, 0.44, PLAS * 1.03, 0.03, 10)
        for o, d in zip(O, (0.55, 0.7, 0.55, 0.3, 0.3, 0.3)):
            T.reveal(P_, o, d, PLAS * 0.95)
        grid(X(-4.4), 3.3, 3.5, 8.7, 0.5)
        grid(X(4.6), 2.9, 3.5, 8.3, 0.5)
        beam(X(-4.4), 3.3, 6.0)
        beam(X(-4.4), 3.3, 8.7)
        beam(X(4.6), 2.9, 5.8)
        beam(X(4.6), 2.9, 8.3)
        grid(X(0.1), 2.8, 5.75, 8.8, 0.65)
        grid(X(0.1), 2.8, 4.25, 5.4, 0.65)
        beam(X(0.1), 2.8, 5.4, 0.35, 0.1, 0.65)
        beam(X(0.1), 2.8, 8.8, 0.3, 0.12, 0.65)
        for u in (X(8.4), X(-0.75), X(0.95)):
            o = [q for q in O if abs(q["u"] - u) < 1e-6][0]
            h = o["P"][0][1]
            grid(u, 2 * h, o["P"][0][0], o["P"][-1][0], 0.25, 0.28)
        # the plaster piers of the inner naves, on either side of the door
        for a, b, y in ((-2.62, -1.42, 9.1), (1.62, 2.95, 8.6)):
            A.bx(P_, X(a), X(b), FOUND, y, 0.0, 0.55, PLAS * 1.01, "xXZ")
            A.add(P_, [(X(a), y, 0.55), (X(b), y, 0.55), (X(b), y + 0.6, 0.0), (X(a), y + 0.6, 0.0)], PLAS, (0, 1, 1))
        # the door
        d = T.op("flat", X(0.1), 2.8, 0.0, 3.21)
        T.reveal(P_, d, 0.7, PLAS * 0.93, None)
        A.bx("madera", X(0.1) - 1.4, X(0.1) + 1.4, 4.0, 4.25, -0.7, -0.45, WOOD * 0.9, "Zy")
        A.rect("madera", X(0.1) - 1.4, X(0.1) + 1.4, 0.0, 4.0, WOOD, -0.65)
        for k in (-1, 1):
            for y0, y1 in ((0.25, 1.3), (1.5, 2.55), (2.75, 3.8)):
                A.bx("madera", *sorted((X(0.1) + k * 0.16, X(0.1) + k * 1.24)), y0, y1, -0.65, -0.6, WOOD * 1.12, "xXZYy")
        A.rect("madera", X(0.1) - 0.03, X(0.1) + 0.03, 0.0, 4.0, WOOD * 0.5, -0.63)
        A.bx("losas", X(-1.7), X(1.9), GARDEN - 0.3, 0.0, -0.7, 1.0, STONE, "xXZY")
        # the brick plinth, its ledge of old tiles, its thicker piers and the framed niche
        for a, b, o in ((-10.7, -2.62, [T.op("flat", X(-5.1), 1.25, 0.9, 2.5)]), (2.95, 11.0, [])):
            T.wall(X(a), X(b), FOUND, 3.15, BRK, None, o, w=0.4, mat=B_, course=0)
            for q in o:
                T.reveal(P_, q, 0.3, PLAS * 0.95, WOOD * 0.9, 0.4, "madera")
                T.arch(P_, q, 0.2, PLAS * 1.02, 0.43)
            A.add("teja", [(X(a) - 0.1, 3.1, 0.62), (X(b) + 0.1, 3.1, 0.62), (X(b), 3.38, 0.0), (X(a), 3.38, 0.0)], ROOF * 0.9, (0, 1, 0.3))
            A.rect(B_, X(a) - 0.1, X(b) + 0.1, 2.98, 3.1, BRK * 1.03, 0.6)
            for e, n in ((X(a), -1), (X(b), 1)):
                A.add(B_, [(e, FOUND, 0.4), (e, FOUND, -0.2), (e, 3.15, -0.2), (e, 3.15, 0.4)], BRK, (n, 0, 0))
        for a, b in ((-9.4, -8.7), (-3.5, -2.62), (2.95, 3.8), (6.4, 7.0)):
            A.bx(B_, X(a), X(b), FOUND, 3.0, 0.4, 0.62, BRK * 1.02, "xXZ")
        A.bx(P_, X(9.9), X(10.95), 3.2, 6.1, 0.0, 0.45, PLAS, "xXZY")
        for k in range(3):                                                           # benches of the visitors
            A.bx("losas", X(-8.0 + k * 1.9), X(-6.6 + k * 1.9), GARDEN, 0.32, 1.0, 1.45, STONE, "xXZY")


def sides_():
    for a, b in ((NE, NW), (SW, SE), (SE, NE)):
        L = math.dist(a, b)
        with A.side(a, b):
            if (a, b) == (SE, NE):                                                    # the head
                top = []
                X = lambda x: -(x - 0.15) * L / 21.3                                  # noqa: E731
                for x0, x1, p, q in ROOFS[::-1]:
                    top += [(X(x1), q), (X(x0), p)]
                prof = [(-L / 2, FOUND), (L / 2, FOUND)] + top[::-1]
                prof = [q for i, q in enumerate(prof) if i == 0 or math.dist(q, prof[i - 1]) > 1e-6]
                O = [T.op("round", X(x), 0.8, y, y + 1.5, 6) for x, y in ((-4.4, 5.6), (0.1, 7.4), (4.6, 5.6))]
                A.flat(P_, prof, PLAS * 0.98, 0.0, [T.outline(o) for o in O])
                for o in O:
                    T.reveal(P_, o, 0.3, PLAS * 0.95, GLASS, 0.0, "vidrio")
                continue
            north = a == NE
            O = []
            if north:
                d = T.op("flat", -4.6, 1.5, gz(-3.2), gz(-3.2) + 2.7)
                O = [d]
            R = [(u, 5.0) for u in ((-7.4, -1.5) if north else ())]
            holes = [[(u + 0.45 * math.cos(t), y + 0.45 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 14, endpoint=False)] for u, y in R]
            A.flat(P_, [(-L / 2, FOUND), (L / 2, FOUND), (L / 2, 6.2), (-L / 2, 6.2)], PLAS, 0.0, [T.outline(o) for o in O] + holes)
            for u, y in R:
                A.disc("vidrio", u, y, 0.47, GLASS * 0.8, -0.3, 14)
                A.ring(P_, u, y, 0.45, 0.6, PLAS * 1.03, 0.04, 14)
            for o in O:
                T.reveal("arenisca", o, 0.35, STONE, WOOD * 0.55, 0.0, "madera")
                T.arch("arenisca", o, 0.28, STONE * 1.03, 0.07, edge=0.07)
            if north:
                A.add("losas", [(-3.55, FOUND, 0.05), (L / 2, FOUND, 0.05), (L / 2, gz(14) + 0.95, 0.05), (-3.55, gz(-2) + 0.95, 0.05)], STONE * 1.07, (0, 0, 1))
            A.bx(B_, -L / 2, L / 2, 5.75, 5.87, 0.0, 0.12, BRK, "ZYy")
            T.corbels(B_, -L / 2 + 0.2, L / 2 - 0.2, 5.87, 0.3, 0.5, BRK, 0.0, 0.32, 0.16, 2)


def roofs():
    o = 0.28
    for i, (x0, x1, a, b) in enumerate(ROOFS):
        s = (b - a) / (x1 - x0)
        e0, e1 = (0.45 if i == 0 else 0.0), (0.45 if i == 5 else 0.0)
        if i in (0, 1, 2):
            e0 = max(e0, 0.12)
        else:
            e1 = max(e1, 0.12)
        p0, p1 = x0 - e0, x1 + e1
        y0, y1 = a - e0 * s + 0.12, b + e1 * s + 0.12
        zz = lambda x, k: (zf(x) + o) if k else (zb(x) - o)                           # noqa: E731
        A.up("teja", [(p0, y0, zz(p0, 0)), (p1, y1, zz(p1, 0)), (p1, y1, zz(p1, 1)), (p0, y0, zz(p0, 1))], ROOF * rng.uniform(0.96, 1.04))
        for k, n in ((0, -1), (1, 1)):                                               # the edges of the tiles
            A.add("teja", [(p0, y0 - 0.16, zz(p0, k)), (p1, y1 - 0.16, zz(p1, k)), (p1, y1, zz(p1, k)), (p0, y0, zz(p0, k))], ROOF * 0.85, (0, 0, n))
            A.add("teja", [(p0, y0 - 0.16, zz(p0, k)), (p1, y1 - 0.16, zz(p1, k)), (p1, y1 - 0.16, zz(p1, k) - n * o), (p0, y0 - 0.16, zz(p0, k) - n * o)], ROOF * 0.6, (0, -1, 0))
        x, y, n = (p0, y0, -1) if i < 3 else (p1, y1, 1)
        A.add("teja", [(x, y - 0.16, zz(x, 0)), (x, y - 0.16, zz(x, 1)), (x, y, zz(x, 1)), (x, y, zz(x, 0))], ROOF * 0.85, (n, 0, 0))
        if i in (0, 5):
            q = x0 if i == 0 else x1
            A.add("teja", [(x, y - 0.16, zz(x, 0)), (x, y - 0.16, zz(x, 1)), (q, y - 0.02, zz(q, 1)), (q, y - 0.02, zz(q, 0))], ROOF * 0.6, (0, -1, 0))
    for x, lo, hi, n in ((-6.4, 8.0, 8.5, -1), (-2.45, 10.2, 10.7, -1), (2.65, 10.2, 10.7, 1), (6.6, 8.0, 8.5, 1)):
        A.add(P_, [(x, lo, zb(x)), (x, lo, zf(x)), (x, hi, zf(x)), (x, hi, zb(x))], PLAS * 0.97, (n, 0, 0))
    A.limb("teja", (0.1, 12.14, zb(0.1) - o), (0.1, 12.14, zf(0.1) + o), 0.13, 0.13, ROOF * 1.06, 6)


# ── The garden ───────────────────────────────────────────────────────────────────
def gz(z):
    """The level of the garden: flat before the front, rising a little along the north side."""
    return GARDEN + 0.055 * max(0.0, 12.0 - z)


def lay(mat, ring, c, dy=0.0):
    m = A.cap(ring, 0.0, c)
    m.v[:, 1] = [gz(z) + dy for z in m.v[:, 2]]
    A.mesh(mat, m)


def bed(x0, x1, z0, z1, seed):
    y = GARDEN
    A.bx(B_, x0, x1, y, y + 0.22, z0, z1, BRK * 0.95, "xXzZY")
    A.bx("jardin", x0 + 0.25, x1 - 0.25, y, y + 0.26, z0 + 0.25, z1 - 0.25, (0.40, 0.42, 0.26), "Y")
    r = np.random.default_rng(seed)
    for k in range(int((x1 - x0) * (z1 - z0) / 7)):
        A.clump(r.uniform(x0 + 0.6, x1 - 0.6), y + 0.5, r.uniform(z0 + 0.6, z1 - 0.6), r.uniform(0.4, 0.75), LEAF * r.uniform(1.0, 1.5), seed + k, 5, 0.8)


TREES = [  # tall cypresses and cedars, from the PNOA orthophoto and the photos: x, z, height, radius
    (-13.6, 17.5, 15, 2.3), (-14.6, 23.6, 14, 2.2), (-11.0, 27.6, 15, 2.5), (-7.4, 20.6, 15.5, 2.5), (-3.0, 27.2, 14.5, 2.4), (-15.6, 8.6, 13, 2.2),
    (-16.6, 1.4, 13, 2.3), (-17.0, -5.0, 11.5, 2.0), (5.6, 23.4, 15, 2.4), (8.6, 26.8, 13.5, 2.4), (12.2, 20.2, 14, 2.2), 
    (-24.6, 31.8, 12, 2.0), (-20.0, 28.6, 13, 2.2), (14.6, 28.2, 12, 2.0)]


def cedar(x, z, y, h, r, c, seed):
    """An old Arizona cypress: a tall bare trunk and ragged tufts of grey-green foliage up to a loose point."""
    R = np.random.default_rng(seed)
    A.limb("madera", (x, y - 0.3, z), (x + 0.2, y + 0.9 * h, z), 0.3, 0.06, (0.50, 0.41, 0.34), 7)
    n = 16
    for k in range(n):
        t = k / (n - 1)
        q = r * (0.42 + 0.58 * math.sin(math.pi * min(1.0, 0.25 + 0.85 * t))) * R.uniform(0.75, 1.1)
        a, d = R.uniform(0, 6.28), 0.42 * q * (1 - 0.6 * t)
        A.clump(x + d * math.cos(a), y + h * (0.33 + 0.62 * t), z + d * math.sin(a), 0.74 * q, c * R.uniform(0.86, 1.12), seed * 31 + k, 6, 1.15)


def garden():
    front = [(-19.52, 12.0), (-10.5, 12.0)] + [NW, SW, (13.2, 12.9), (17.8, 31.1), (-2.1, 30.6), (-5.9, 30.4), (-5.9, 35.6), (-17.7, 35.7), (-27.8, 35.9), (-28.5, 28.9),
                                                (-23.0, 29.3), (-22.9, 25.0), (-17.4, 25.0), (-17.5, 23.3), (-17.7, 17.5), (-19.3, 15.3)]
    lay("suelo", front if A.ring_area(front) > 0 else front[::-1], SAND)
    lane = [(-10.5, 12.0), (-10.5, -11.5), (-22.4, -9.4), (-20.8, -1.4), (-20.3, 6.2), (-19.52, 12.0)]
    lay("losas", lane if A.ring_area(lane) > 0 else lane[::-1], PAVE)
    lay("losas", [(-10.5, 12.0), (-14.0, 12.0), (-14.0, 17.8), (13.6, 16.4), (13.0, 12.9)][::1] if A.ring_area([(-10.5, 12.0), (-14.0, 12.0), (-14.0, 17.8), (13.6, 16.4), (13.0, 12.9)]) > 0
        else [(-10.5, 12.0), (-14.0, 12.0), (-14.0, 17.8), (13.6, 16.4), (13.0, 12.9)][::-1], PAVE, 0.03)
    for i, (x0, x1, z0, z1) in enumerate(((-17.0, -9.6, 25.4, 30.4), (-2.0, 6.5, 26.0, 29.8), (8.6, 14.8, 22.0, 30.0))):
        bed(x0, x1, z0, z1, 300 + 40 * i)
    # the iron railing in front of the south aisle
    ring = [(3.4, 17.3), (9.6, 17.0), (9.9, 20.0), (3.6, 20.3)]
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            A.bx("losas", -L / 2, L / 2, GARDEN, GARDEN + 0.18, -0.15, 0.15, STONE, "zZY")
            V.rail(-L / 2, L / 2, GARDEN + 0.18, 0.0, 0.95, (0.20, 0.17, 0.15), 0.3)
    # the walls: rubble between courses of brick under a cap of tiles; the gate of the street, up its steps
    gate = ((-17.7, 35.7), (-5.9, 35.6))
    bare = {(13.2, 12.9), (10.8, 13.05), NW}
    R = GARDEN_RING if A.ring_area(GARDEN_RING) > 0 else GARDEN_RING[::-1]
    for a, b, L in A.sides(R):
        if (a in bare and b in bare) or (a, b) in ((SW, NW), (NW, SW)) or {a, b} == {NW, (-10.5, -11.5)}:
            continue
        g = max(gz(a[1]), gz(b[1]))
        top = g + 2.9
        with A.side(a, b):
            O = [T.op("flat", 0.0, 2.1, GARDEN, GARDEN + 3.1)] if set(gate) == {a, b} else []
            t = top + (0.5 if O else 0.0)
            T.wall(-L / 2, L / 2, FOUND, t, RUB, BRK, O, step=1.0, w=0.25, quoin=0.5)
            if O:
                T.reveal(B_, O[0], 0.5, BRK, None, 0.25, sill=STONE)
                for k in (-1, 1):
                    A.bx(B_, *sorted((k * 1.05, k * 1.95)), FOUND, t, 0.25, 0.33, BRK, "xXZ")
                    A.bx("madera", *sorted((k * 1.02, k * 0.94)), GARDEN, GARDEN + 3.0, -1.2, -0.2, WOOD, "xXzZY")
                A.bx("madera", -1.4, 1.4, GARDEN + 3.1, GARDEN + 3.35, -0.2, 0.36, WOOD * 0.8, "xXZYy")
                A.rect("marmol", -4.6, -2.6, GARDEN + 1.7, GARDEN + 2.7, (0.93, 0.92, 0.88), 0.28)
                for j in range(3):
                    A.rect("hierro", -4.4, -2.8, GARDEN + 1.9 + 0.25 * j, GARDEN + 1.98 + 0.25 * j, (0.24, 0.27, 0.40), 0.29)
                for k in range(6):
                    A.bx("losas", -1.6, 1.6, FOUND, GARDEN - 0.17 * k, 0.25, 0.62 + 0.33 * k, STONE, "xXZY")
            for s in (1, -1):
                A.add("teja", [(-L / 2 - 0.2, t, 0.42 * s), (L / 2 + 0.2, t, 0.42 * s), (L / 2 + 0.2, t + 0.28, 0), (-L / 2 - 0.2, t + 0.28, 0)], ROOF, (0, 1, s * 0.5))
        with A.side(b, a):
            O = [T.op("flat", 0.0, 2.1, GARDEN, GARDEN + 3.1)] if set(gate) == {a, b} else []
            T.wall(-L / 2, L / 2, FOUND, t, RUB, BRK, O, step=1.0, w=0.25, quoin=0.5)
    for i, (x, z, h, r) in enumerate(TREES):
        cedar(x, z, gz(z), h, 0.8 * r, LEAF * rng.uniform(0.95, 1.2), 700 + i)
    A.leafy(-13.0, 33.0, GARDEN, 7.0, 2.6, arr((0.34, 0.45, 0.20)), 902)


def main():
    foot()
    sides_()
    roofs()
    garden()
    A.save(QID, vary=0.07, freq=0.25)


if __name__ == "__main__":
    main()
