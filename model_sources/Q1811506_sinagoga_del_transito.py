"""
Sinagoga del Tránsito, or Synagogue of Samuel ha-Leví (Q1811506), Toledo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: 1355–1357, for Samuel ha-Leví, treasurer of Pedro I of Castile; builder unknown; public domain.
Church of the Order of Calatrava after 1492, home of the Museo Sefardí since 1964.

Measurements (see meta.json for the sources):
- OpenStreetMap way 113942748 with its four building:parts: the prayer hall (4 levels) 25.6 × 12.8 m, long axis
  at 48.6° (Wikipedia gives 23 × 9.5 m inside), a strip of 3 levels along its south-east side (the old women's
  gallery and the entrance block under the bell tower), a strip of 2 levels along the north-west side and a small
  one-level room at the east corner. The street front of the south-east strip curves a little.
- The entrance façade, with the bell tower and the museum door, faces the small square of Calle Samuel Leví to
  the south-east (photos on Wikimedia Commons; PNOA orthophoto): heading 138.6°.
- Heights measured on a near-frontal photo of that façade (Wikimedia Commons, «España - Toledo - Sinagoga del
  Tránsito - Fachada.JPG», scaled by the 26 m of the front, ±5 %): masonry of the front up to the tiled ledge at
  12 m, the brick upper band of the hall with its row of small arched windows, cornice at 15.2 m, hipped tiled roof
  to about 18 m; the entrance block 9.3 m wide up to 14.9 m, with a little open loggia at its west corner; the
  bell tower 4.5 m wide with two bell arches up to its cornice at 18.4 m, a small pediment to 20.3 m and an iron
  cross to 21.3 m.
Toledo masonry (rubble between courses of brick) below, brick above and at the corners, Arab tiles on the roofs.

Axes (docs/MODEL_SPEC.md): +Y up, the entrance façade faces +Z, +X to the north-east (heading − 90°), origin at
the centroid of the OSM outline; y = 0 is the ground at the museum door (ground_at), the ground falls about 1.5 m
to the south-west corner and rises about 2.5 m to the east one ("ground": "keep").

    python model_sources/Q1811506_sinagoga_del_transito.py   -> models/Q1811506/model.glb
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

QID = "Q1811506"
rng = np.random.default_rng(1357)
arr = np.array
RUB = arr((0.86, 0.80, 0.69))          # Toledo masonry: grey and ochre rubble
BRK = arr((0.915, 0.80, 0.655))
ROOF = arr((0.68, 0.585, 0.50))        # old Arab tiles, greyish brown
DARK = arr((0.13, 0.115, 0.10))
WOOD = arr((0.42, 0.26, 0.17))
IRON = arr((0.13, 0.13, 0.13))
STONE = arr((0.80, 0.765, 0.69))
BRONZE = arr((0.34, 0.33, 0.25))
B_, M_ = "ladrill", "mamposter"
FOUND = -5.0

# OSM building:parts in model metres (osm.py way 113942748 --heading 138.6); the curved street front in four stretches
HALL = [(12.1, -6.3), (-13.5, -6.3), (-12.6, 6.45), (12.1, 6.3)]
STREET = [(-12.1, 10.5), (-4.1, 11.45), (7.4, 10.3), (12.4, 8.8), (14.4, 8.5)]
BACK = [(-13.4, -6.3), (-13.2, -10.7), (13.3, -10.8), (13.0, -6.3)]
SMALL = [(13.8, 5.2), (14.4, 8.5), (16.8, 7.7), (16.0, 4.8)]
EAVE, LEDGE, BLOCK = 15.2, 12.0, 15.0


def ccw(r):
    return list(r) if A.ring_area(r) > 0 else list(r)[::-1]


def grille(o, d=0.2, k=0.17):
    """A window behind its wrought-iron cage, on a brick or stone sill."""
    u, w, y0, y1 = o["u"], 2 * o["P"][0][1], o["P"][0][0], o["P"][-1][0]
    T.reveal(B_, o, d, BRK * 0.95, DARK, 0.0, "vidrio")
    T.arch(B_, o, 0.22, BRK * 1.03, 0.02)
    A.bx("losas", u - w / 2 - 0.2, u + w / 2 + 0.2, y0 - 0.14, y0, 0.0, 0.25, STONE, "xXZYy")
    n = int(w / k)
    for i in range(n + 1):
        x = u - w / 2 - 0.05 + (w + 0.1) * i / n
        A.rect("hierro", x - 0.018, x + 0.018, y0, y1 + 0.1, IRON, 0.16)
    for y in np.linspace(y0 + 0.1, y1, 6):
        A.rect("hierro", u - w / 2 - 0.1, u + w / 2 + 0.1, y - 0.025, y + 0.025, IRON, 0.17)


def celosia(o):
    """The wooden lattice over the door."""
    u, w, y0, y1 = o["u"], 2 * o["P"][0][1], o["P"][0][0], o["P"][-1][0]
    T.reveal(B_, o, 0.12, BRK * 0.95, WOOD * 0.45, 0.0, "madera")
    for i in range(29):
        x = u - w / 2 + w * i / 28
        A.rect("madera", x - 0.022, x + 0.022, y0, y1, WOOD, -0.06)
    for j in range(25):
        y = y0 + (y1 - y0) * j / 24
        A.rect("madera", u - w / 2, u + w / 2, y - 0.02, y + 0.02, WOOD * 1.08, -0.055)
    for x in np.linspace(u - w / 2, u + w / 2, 5):
        A.bx("madera", x - 0.06, x + 0.06, y0, y1, -0.1, 0.03, WOOD * 0.95, "xXZ")
    for y in (y0, y0 + 0.4 * (y1 - y0), y1):
        A.bx("madera", u - w / 2 - 0.06, u + w / 2 + 0.06, y - 0.06, y + 0.06, -0.1, 0.035, WOOD * 0.95, "ZYy")


def front():
    # the walls of the street, rubble between courses of brick
    P = [HALL[2]] + STREET + [(13.8, 5.2)]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        with A.side(a, b):
            O, plain = [], ()
            if i == 1:
                O = [T.op("flat", 1.8, 3.0, 0.05, 4.3), T.op("flat", 1.8, 2.9, 7.9, 10.3)]
            elif i == 2:
                O = [T.op("flat", -1.9, 1.45, 1.6, 4.6), T.op("flat", 2.6, 1.15, 2.0, 4.4)]
            elif i == 3:
                O = [T.op("flat", 0.6, 1.3, 7.0, 9.0)]
            T.wall(-L / 2, L / 2, FOUND, LEDGE, RUB, BRK, O, step=0.98, course=0.17, quoin=0.7 if i in (0, 1) else 0.35)
            if i == 1:
                d, w = O
                T.reveal(B_, d, 0.7, BRK * 0.93, DARK, 0.0, "madera", sill=STONE)
                T.arch(B_, d, 0.35, BRK * 1.02, 0.03)
                A.bx("madera", 0.3, 3.3, 3.95, 4.3, -0.3, 0.05, WOOD, "xXZy")
                A.rect("madera", 0.3, 3.3, 2.9, 3.95, WOOD * 1.02, -0.3)                  # studded panels over the glass doors
                for k in range(6):
                    A.bx("madera", 0.42 + 0.47 * k, 0.8 + 0.47 * k, 3.02, 3.8, -0.3, -0.25, WOOD * 1.15, "xXZYy")
                for x in (0.36, 1.05, 1.8, 2.55, 3.24):
                    A.bx("madera", x - 0.07, x + 0.07, 0.05, 2.95, -0.34, -0.22, WOOD, "xXZ")
                celosia(w)
                A.bx("losas", 0.0, 3.6, FOUND, 0.05, -0.7, 0.7, STONE, "xXZY")
                A.bx("losas", 0.4, 3.9, FOUND, 0.12, 0.7, 2.0, STONE * 0.95, "xXZY")
                for x in np.linspace(0.6, 3.9, 8):
                    A.bx("hierro", x - 0.025, x + 0.025, 0.1, 1.05, 1.9, 1.95, IRON * 2.2, "xXzZ")
                A.bx("hierro", 0.55, 3.95, 1.02, 1.08, 1.89, 1.96, IRON * 2.2)
                A.bx(B_, -L / 2, -L / 2 + 1.7, FOUND, LEDGE, 0.0, 0.05, BRK, "xXZ")
                A.limb("hierro", (3.72, 6.3, 0.0), (3.72, 9.6, 1.1), 0.035, 0.03, IRON * 4, 5)    # the flagpole
                A.add("tela", [(3.72, 8.9, 0.86), (3.72, 7.2, 0.35), (3.5, 6.6, 0.45), (3.5, 8.3, 0.82)], (0.78, 0.18, 0.14), (1, 0, 1))
                A.add("tela", [(3.71, 8.5, 0.80), (3.71, 7.6, 0.52), (3.49, 7.0, 0.62), (3.49, 7.9, 0.78)], (0.90, 0.72, 0.18), (1, 0, 1))
            elif i in (2, 3):
                for o in O:
                    grille(o)
                if i == 2:
                    A.limb("hierro", (-4.6, 6.6, 0), (-4.6, 7.0, 0.5), 0.03, 0.03, IRON, 4)
                    A.prism("hierro", 0.13, 0.2, 6.5, 7.0, IRON, 4, -4.6, 0.6)
    # the tiled lean-to, from the ledge on the street to under the windows of the hall
    S = STREET[1:]
    W = [(-2.8, 11.32)] + S[1:]
    H = [(-2.8, 6.38), (7.4, 6.33), (12.1, 6.3), (13.8, 5.2)]
    for (a, b), (c, d) in zip(zip(W, W[1:]), zip(H, H[1:])):
        n = arr((-(b[1] - a[1]), b[0] - a[0])); n = n / np.linalg.norm(n) * 0.4
        q = lambda p, y, k=0: (p[0] + n[0] * k, y, p[1] + n[1] * k)                    # noqa: E731
        A.up("teja", [q(a, LEDGE + 0.05, 1), q(b, LEDGE + 0.05, 1), q(d, 13.0), q(c, 13.0)], ROOF)
        A.add("teja", [q(a, LEDGE - 0.1, 1), q(b, LEDGE - 0.1, 1), q(b, LEDGE + 0.05, 1), q(a, LEDGE + 0.05, 1)], ROOF * 0.8, (n[0], 0, n[1]))
        A.add(B_, [q(a, LEDGE - 0.1, 1), q(b, LEDGE - 0.1, 1), q(b, LEDGE - 0.12), q(a, LEDGE - 0.12)], BRK * 0.7, (0, -1, 0))
        with A.side(a, b):
            L = math.dist(a, b)
            T.dentils(B_, -L / 2, L / 2, LEDGE - 0.3, 0.17, 0.3, BRK, 0.0, 0.14)
    A.add(M_, [(12.1, LEDGE - 0.05, 6.3), (13.8, LEDGE - 0.05, 5.2), (13.8, 13.0, 5.2), (12.1, 13.0, 6.3)], RUB, (0.5, 0, -1))
    # the entrance block under the bell tower, with the open gallery at its west corner
    R = [(-12.1, 6.45), (-12.1, 10.5), (-4.1, 11.45), (-2.8, 11.32), (-2.8, 6.38)]
    for i, (a, b) in enumerate(zip(R, R[1:])):
        L = math.dist(a, b)
        with A.side(a, b):
            O = []
            if i == 0:
                O = [T.op("round", 0.6, 1.5, 12.1, 14.5, 7)]
            elif i == 1:
                O = [T.op("round", -2.75, 1.5, 12.1, 14.5, 7), T.op("round", -0.75, 1.0, 12.1, 14.2, 7)]
            T.wall(-L / 2, L / 2, LEDGE, BLOCK, BRK, None, O, mat=B_, course=0)
            for o in O:
                T.reveal(B_, o, 0.6, BRK * 0.95, None, 0.0)
                T.arch(B_, o, 0.22, BRK * 1.05, 0.03)
            if i == 1:
                A.bx("losas", 0.0, 4.2, 11.0, 11.2, 0.0, 0.3, STONE * 0.95, "xXZYy")
            elif i == 3:
                pan = T.op("flat", 0.6, 1.3, 13.4, 14.6)
                T.arch(B_, pan, 0.12, BRK * 1.05, 0.05, edge=0.05)
    A.deck("suelo", ccw(R), LEDGE + 0.06, STONE * 0.8)
    for x0, x1, z0, z1 in ((-7.9, -7.6, 6.5, 10.9), (-12.0, -7.7, 6.9, 7.1)):           # the back walls of the gallery
        A.bx(B_, x0, x1, LEDGE, BLOCK - 0.3, z0, z1, BRK * 0.9, "xXzZ")
    A.mould(B_, ccw(R), [(0.0, BLOCK - 0.12), (0.18, BLOCK - 0.05), (0.18, BLOCK + 0.08), (0.0, BLOCK + 0.09)], BRK * 1.03)
    A.up("teja", [(-12.35, BLOCK + 0.1, 6.45), (-12.35, BLOCK + 0.1, 10.7), (-7.6, BLOCK + 0.5, 11.2), (-7.6, BLOCK + 0.9, 6.45)], ROOF)
    A.up("teja", [(-3.0, BLOCK + 0.45, 6.4), (-3.0, BLOCK + 0.3, 11.4), (-2.55, BLOCK + 0.1, 11.4), (-2.55, BLOCK + 0.1, 6.4)], ROOF)
    belfry()


def belfry():
    y0, y1 = BLOCK - 0.05, 18.4
    w, t = 2.25, 1.75
    with A.side(STREET[0], STREET[1]):
        with A.at(0, 2.45, -t):
            for k in range(4):
                e, d = (w, t) if k % 2 == 0 else (t, w)
                with A.at(90 * k):
                    O = [T.op("round", q * 0.98, 0.95, y0 + 1.2, y0 + 3.0, 7) for q in (-1, 1)] if k % 2 == 0 else []
                    T.wall(-e, e, y0, y1, BRK, None, O, w=d, mat=B_, course=0)
                    for o in O:
                        T.reveal(B_, o, 0.7, BRK * 0.92, None, d)
                        T.arch(B_, o, 0.13, BRK * 1.05, d + 0.04, edge=0.04)
                        T.arch(B_, T.op("flat", o["u"], 1.45, y0 + 1.0, y0 + 3.25), 0.12, BRK * 1.03, d + 0.05, edge=0.05)
                        A.bx(B_, o["u"] - 0.6, o["u"] + 0.6, y0 + 1.02, y0 + 1.2, d, d + 0.14, BRK * 1.04, "xXZYy")
                        A.lat("hierro", [(0.4, y0 + 1.55), (0.34, y0 + 1.72), (0.24, y0 + 2.2), (0.1, y0 + 2.4), (0.0, y0 + 2.4)], BRONZE, 9, o["u"], d - 0.42)
                        A.bx("madera", o["u"] - 0.48, o["u"] + 0.48, y0 + 2.38, y0 + 2.58, d - 0.52, d - 0.32, WOOD)
                    if k % 2 == 0:
                        for q in (-1, 0, 1):
                            A.bx(B_, q * (e - 0.14) - 0.14, q * (e - 0.14) + 0.14, y0 + 0.9, y1 - 0.05, d, d + 0.07, BRK * 1.02, "xXZ")
                    A.bx(B_, -e, e, y0 + 0.72, y0 + 0.9, d, d + 0.1, BRK * 1.04, "ZYy")
            sq = [(-w, t), (w, t), (w, -t), (-w, -t)]
            A.deck("suelo", ccw(sq), y0 + 1.15, STONE * 0.7)
            for x0, x1 in ((-w + 0.05, -1.5), (-0.46, 0.46), (1.5, w - 0.05)):
                pass
            A.mould(B_, ccw(sq), [(0.0, y1 - 0.05), (0.12, y1), (0.12, y1 + 0.12), (0.3, y1 + 0.22), (0.3, y1 + 0.38), (0.0, y1 + 0.39)], BRK * 1.03)
            yb, h = y1 + 0.38, 1.25
            for s in (1, -1):
                with A.at(0 if s > 0 else 180):
                    A.flat(B_, [(-w - 0.1, yb), (w + 0.1, yb), (0, yb + h - 0.1)], BRK, t + 0.05)
                    for q in (-1, 1):
                        A.strip(B_, [(q * (w + 0.35), yb), (0, yb + h)], [(q * (w - 0.35), yb), (0, yb + h - 0.24)], BRK * 1.05, t + 0.2)
                        A.add(B_, [(q * (w - 0.35), yb, t + 0.05), (0, yb + h - 0.24, t + 0.05), (0, yb + h - 0.24, t + 0.2), (q * (w - 0.35), yb, t + 0.2)], BRK * 0.7, (0, -1, 0))
                    A.add("teja", [(w + 0.4, yb, -t - 0.3), (w + 0.4, yb, t + 0.3), (0, yb + h + 0.06, t + 0.3), (0, yb + h + 0.06, -t - 0.3)], ROOF, (0.5, 1, 0))
            y = yb + h
            A.ball("hierro", 0, y + 0.25, t, 0.13, IRON, 6)
            A.bx("hierro", -0.03, 0.03, y, y + 1.35, t - 0.03, t + 0.03, IRON)
            A.bx("hierro", -0.33, 0.33, y + 0.85, y + 0.91, t - 0.03, t + 0.03, IRON)


def hall():
    H = ccw(HALL)
    for a, b, L in A.sides(H):
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L
        with A.side(a, b):
            long_ = L > 20
            X = lambda x: (x - (a[0] + b[0]) / 2) * (1 if n[1] > 0 else -1)            # noqa: E731
            if long_ and n[1] > 0:
                us = [X(x) for x in np.arange(-0.6, 11.6, 2.35)]
            elif long_:
                us = [X(x) for x in np.arange(-11.6, 11.6, 2.35)]
            else:
                us = [-3.6, -1.2, 1.2, 3.6]
            wall_low = n[1] > 0.5
            if not wall_low:
                O = [T.op("round", u, 0.95, 7.9, 10.2, 6) for u in (-3.6, 0.2, 3.8)] if n[0] < -0.5 else []
                T.wall(-L / 2, L / 2, FOUND, 12.4, RUB, BRK, O, step=0.98, course=0.17, quoin=0.7)
                for o in O:
                    T.reveal(B_, o, 0.4, BRK * 0.95, DARK)
                    T.arch(B_, o, 0.22, BRK * 1.03, 0.03)
            O = [T.op("shoe", u, 0.62, 13.15, 14.35, 6) for u in us]
            pans = [(u + s * 0.86, 13.55) for u in us for s in (1,)] if long_ else []
            Q = [T.op("flat", u + 1.17, 0.95, 13.5, 14.3) for u in us if u + 1.8 < L / 2]
            T.wall(-L / 2, L / 2, 12.4, EAVE - 0.4, BRK, None, O + Q, mat=B_, course=0)
            for o in O:
                T.reveal(B_, o, 0.4, BRK * 0.93, DARK)
                T.arch(B_, o, 0.1, BRK * 1.06, 0.02)
            for o in Q:
                T.reveal(B_, o, 0.1, BRK * 0.95, BRK * 1.03, 0.0, B_)
            A.bx(B_, -L / 2, L / 2, 14.5, 14.62, 0.0, 0.08, BRK * 1.04, "ZYy")
            T.dentils(B_, -L / 2, L / 2, EAVE - 0.55, 0.15, 0.28, BRK, 0.0, 0.14)
            T.corbels(B_, -L / 2, L / 2, EAVE - 0.35, 0.3, 0.42, BRK, 0.0, 0.4, 0.17, 2)
    A.mould(B_, H, [(0.0, EAVE - 0.4), (0.16, EAVE - 0.39), (0.16, EAVE - 0.35), (0.0, EAVE - 0.34)], BRK)
    A.mould(B_, H, [(0.0, EAVE - 0.06), (0.42, EAVE - 0.05), (0.42, EAVE + 0.06), (0.0, EAVE + 0.07)], BRK * 1.03)
    A.hip("teja", [(-13.4, 7.05), (12.7, 6.9), (12.7, -6.9), (-14.2, -6.9)], EAVE + 0.07, 3.25, ROOF, (5.6, 5.6), 0.3)


def back():
    top = 7.4
    P = [BACK[3], BACK[2], BACK[1], BACK[0]]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        with A.side(a, b):
            O = []
            if L > 20:
                O = [T.op("round", u, 0.95, 4.3, 5.9, 6) for u in np.arange(-10.6, 11, 4.2)] + [T.op("flat", u, 0.9, 2.2, 3.7) for u in np.arange(-8.5, 11, 4.2)]
            T.wall(-L / 2, L / 2, FOUND, top, RUB, BRK, O, step=0.98, course=0.17, quoin=0.6)
            for o in O:
                if o["P"][-1][1] > 0.1:
                    grille(o)
                else:
                    T.reveal(B_, o, 0.35, BRK * 0.95, DARK, 0.0, "vidrio")
                    T.arch(B_, o, 0.2, BRK * 1.03, 0.03)
            A.bx(B_, -L / 2, L / 2, top - 0.12, top, 0.0, 0.2, BRK, "ZYy")
            if L < 6:
                q = -1 if i == 0 else 1
                A.add(M_, [(-q * L / 2 * -1, top, 0), (q * L / 2 * -1, top, 0), (-L / 2 if i == 0 else L / 2, 9.2, 0)], RUB, (0, 0, 1))
    A.up("teja", [(-13.6, top + 0.02, -11.15), (13.65, top + 0.02, -11.25), (13.25, 9.25, -6.3), (-13.75, 9.25, -6.3)], ROOF)
    A.add("teja", [(-13.6, top - 0.12, -11.15), (13.65, top - 0.12, -11.25), (13.65, top + 0.02, -11.25), (-13.6, top + 0.02, -11.15)], ROOF * 0.8, (0, 0, -1))
    # the little one-storey room of the east corner
    R = [(14.4, 8.5), (16.8, 7.7), (16.0, 4.8), (13.8, 5.2)]
    for a, b in zip(R, R[1:]):
        L = math.dist(a, b)
        with A.side(a, b):
            T.wall(-L / 2, L / 2, FOUND, 5.6, RUB, BRK, [], step=0.98, course=0.17, quoin=0.35)
    A.up("teja", [(14.5, 5.7, 8.85), (17.15, 5.7, 7.95), (16.25, 6.6, 4.6), (13.7, 6.6, 5.0)], ROOF)


def main():
    hall()
    front()
    back()
    A.save(QID, vary=0.07, freq=0.25)


if __name__ == "__main__":
    main()
