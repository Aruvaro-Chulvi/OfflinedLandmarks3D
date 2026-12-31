"""
Puente romano de Córdoba (Q97625652) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the old bridge over the Guadalquivir, probably first built under Augustus, rebuilt many times, restored in
2006–2008; at its city end the Puerta del Puente (1572, Hernán Ruiz III), on the upstream parapet the Triunfo de San
Rafael (1651, Bernabé Gómez del Río). The Torre de la Calahorra is a separate model (Q97625199). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 403272673: the outline of the deck, of the pointed cutwaters (upstream) and of the rounded ones
  (downstream): 16 arches of 7.6–12.3 m; way 86304862: the Puerta del Puente, 16.9 x 8.6 m.
- PNOA orthophoto (IGN, CC BY 4.0): the archangel stands upstream at x = 28.4, the square bastion with its pillar
  upstream at x = 9.8, the half-round balcony downstream at x = 28.3, the terrace before the Calahorra.
- IGN MDT05: water at 87 m downstream and 89 m upstream, the deck at 97.7 m in the middle, 96.3 m at both ends.
- Photographs on Wikimedia Commons: two rings of voussoirs, the stepped stone roofs of the cutwaters, the smooth pale
  parapets of 2008, the box lamps, the gate (columns of 7.4 m on pedestals of 2.6 m, entablature 2.1 m, bronze panel).

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the river (88.0 m); the bridge along X (+X to 135.4°, towards the
Calahorra); the downstream face is +Z (225.4°).

    python model_sources/Q97625652_puente_romano_de_cordoba.py   -> models/Q97625652/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import bridgekit as K  # noqa: E402
import damkit  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q97625652"
arr = np.array
STONE = arr((0.90, 0.84, 0.73))        # golden calcarenite
CLEAN = arr((0.94, 0.90, 0.81))        # the parapets and copings of 2008
WET = arr((0.64, 0.60, 0.52))
PAVE = arr((0.74, 0.645, 0.60))        # pink granite
GATE = arr((0.93, 0.87, 0.76))
WHITE = arr((0.93, 0.91, 0.85))
BRONZE = (0.20, 0.21, 0.21)
S_, P_, F_ = "stone", "losas", "arenisca"
X0, X1 = -143.0, 146.5
W = 4.6

# deck edges from the OSM outline: upstream (−z) and downstream (+z)
UP = [(-143, -4.3), (-121, -5.5), (-112.4, -5.0), (-102.6, -4.4), (-93.3, -4.2), (-85, -3.6), (-75.7, -3.3),
      (-64.7, -3.3), (-54.9, -3.2), (-45.5, -3.3), (-35.9, -3.2), (-26.5, -3.3), (-16.1, -3.4), (-5.5, -3.5), (6, -3.4),
      (12.4, -3.2), (23.3, -3.4), (30.6, -3.6), (42.5, -3.4), (48.5, -3.2), (57.6, -3.3), (63.7, -3.4), (73.9, -3.6),
      (82.3, -3.8), (92.3, -4.1), (99.6, -4.2), (109.6, -4.8), (117.4, -5.1), (127.5, -5.6), (146.5, -5.7)]
DOWN = [(-143, -0.1), (-130.3, 2.0), (-122, 2.8), (-114.2, 3.5), (-103, 4.3), (-93.7, 5.1), (-84.8, 5.5), (-75.9, 5.8),
        (-64.1, 5.9), (-54.3, 6.2), (-45.5, 6.0), (-34.2, 6.1), (-26.2, 6.2), (-14.9, 6.1), (-5.1, 6.0), (5.8, 5.8),
        (12.2, 5.8), (23.5, 5.6), (30.6, 5.8), (42.6, 5.9), (49.1, 5.8), (58.4, 5.6), (65.2, 5.6), (74.8, 5.4),
        (83, 4.9), (93, 4.5), (100.7, 4.1), (110.8, 3.9), (119.3, 3.6), (129.6, 3.2), (137.4, 1.8), (146.5, 1.6)]

# the whole OSM outline (way 403272673) in model axes, for the cutwaters and buttresses
OUTLINE = [(-142.3, -4.3), (-141.5, -8.7), (-127.9, -6.7), (-124.9, -11.6), (-121.9, -14.9), (-121.0, -5.5), (-112.4, -5.0),
           (-111.6, -8.0), (-108.8, -11.9), (-105.9, -15.0), (-104.4, -11.9), (-102.9, -7.6), (-102.6, -4.4), (-93.3, -4.2),
           (-92.6, -6.9), (-90.7, -10.0), (-88.2, -13.1), (-86.9, -9.8), (-85.7, -6.6), (-85.0, -3.6), (-75.7, -3.3),
           (-74.3, -6.2), (-72.4, -8.6), (-69.8, -10.7), (-68.0, -8.5), (-66.0, -5.9), (-64.7, -3.3), (-54.9, -3.2),
           (-53.9, -6.7), (-51.7, -10.4), (-49.8, -12.9), (-47.8, -9.2), (-46.3, -6.3), (-45.5, -3.3), (-35.9, -3.2),
           (-35.3, -5.5), (-34.3, -7.6), (-32.9, -9.9), (-31.2, -12.7), (-29.3, -10.3), (-27.9, -7.9), (-26.8, -5.8),
           (-26.5, -3.3), (-16.1, -3.4), (-13.4, -9.8), (-11.1, -13.8), (-8.9, -10.7), (-6.6, -6.9), (-5.5, -3.5),
           (6.0, -3.4), (6.4, -6.0), (9.2, -10.4), (10.6, -8.5), (11.9, -5.7), (12.4, -3.2), (23.3, -3.4), (23.7, -5.0),
           (24.6, -6.9), (26.2, -9.6), (27.8, -8.0), (29.1, -5.7), (29.7, -4.0), (42.5, -3.4), (42.5, -4.5), (43.0, -6.4),
           (43.8, -7.8), (45.1, -8.8), (46.3, -7.9), (47.3, -6.9), (47.8, -6.2), (48.0, -5.3), (48.5, -3.2), (57.6, -3.3),
           (58.0, -5.7), (58.7, -7.1), (60.4, -8.5), (62.1, -7.3), (63.2, -5.6), (63.7, -3.4), (73.9, -3.6), (75.0, -6.3),
           (76.6, -9.0), (77.7, -10.4), (80.5, -7.4), (82.3, -3.8), (92.3, -4.1), (93.4, -7.8), (95.2, -10.8), (96.6, -9.8),
           (98.4, -7.6), (99.6, -4.2), (109.6, -4.8), (110.3, -7.4), (113.1, -10.5), (115.0, -8.8), (116.5, -7.4),
           (117.4, -5.1), (127.5, -5.6), (127.7, -8.6), (130.3, -13.2), (133.6, -10.0), (137.9, -14.1), (138.9, -15.1),
           (141.3, -13.4), (143.7, -11.7), (142.2, -9.1), (140.9, -7.9), (142.2, -5.6), (143.8, -5.6), (145.6, -5.7),
           (145.9, -2.2), (146.5, 1.4), (145.3, 1.7), (144.4, 1.7), (137.4, 1.8), (137.6, 4.2), (137.2, 5.6), (136.7, 6.7),
           (135.9, 7.8), (135.0, 8.5), (134.0, 8.6), (133.0, 8.5), (132.5, 8.2), (132.0, 7.8), (130.7, 6.4), (130.0, 4.7),
           (129.6, 3.2), (119.3, 3.6), (119.0, 4.8), (118.5, 6.1), (117.8, 7.5), (117.0, 8.6), (115.6, 9.7), (114.3, 9.1),
           (113.2, 7.8), (112.2, 6.5), (111.2, 5.0), (110.8, 3.9), (100.7, 4.1), (100.7, 5.3), (99.1, 8.3), (97.9, 10.0),
           (96.7, 9.2), (95.9, 8.5), (95.0, 7.5), (94.0, 6.0), (93.0, 4.5), (83.0, 4.9), (82.7, 6.0), (82.1, 7.3),
           (81.5, 8.4), (80.8, 9.4), (80.0, 10.1), (78.8, 10.3), (78.0, 9.5), (76.9, 8.5), (75.8, 7.1), (75.4, 6.3),
           (74.8, 5.4), (65.2, 5.6), (65.1, 6.8), (64.9, 7.8), (64.3, 8.6), (63.6, 9.3), (62.8, 9.8), (61.6, 10.0),
           (60.5, 9.9), (59.6, 9.3), (59.0, 8.2), (58.6, 7.0), (58.4, 5.6), (49.1, 5.8), (49.0, 6.5), (48.6, 7.5),
           (47.8, 8.4), (46.9, 9.1), (45.8, 9.4), (44.8, 9.3), (44.0, 8.8), (43.6, 8.3), (43.2, 7.7), (42.8, 7.0),
           (42.6, 5.9), (30.6, 5.8), (30.6, 6.9), (30.2, 7.9), (29.7, 8.8), (28.8, 9.5), (28.0, 9.8), (27.1, 9.9),
           (26.4, 9.9), (25.6, 9.5), (24.7, 8.9), (24.1, 8.1), (23.9, 7.5), (23.8, 6.9), (23.5, 5.6), (12.2, 5.8),
           (12.2, 9.4), (6.0, 9.4), (5.8, 5.8), (-5.1, 6.0), (-5.7, 7.9), (-6.9, 10.1), (-8.9, 11.4), (-11.4, 11.3),
           (-13.5, 9.9), (-14.3, 8.1), (-14.9, 6.1), (-26.2, 6.2), (-26.1, 8.1), (-26.3, 9.8), (-27.2, 11.1), (-29.3, 12.1),
           (-30.5, 12.0), (-31.9, 11.5), (-33.4, 10.2), (-34.2, 8.2), (-34.2, 6.1), (-45.5, 6.0), (-45.6, 7.9), (-45.8, 9.4),
           (-46.2, 10.6), (-47.0, 12.2), (-47.9, 13.0), (-49.2, 13.3), (-50.3, 13.1), (-50.9, 12.7), (-51.5, 12.2),
           (-52.4, 11.2), (-53.1, 10.1), (-53.6, 9.2), (-53.9, 8.1), (-54.3, 6.2), (-64.1, 5.9), (-64.2, 6.8), (-64.6, 7.6),
           (-65.2, 8.7), (-66.1, 9.7), (-66.9, 10.5), (-67.8, 11.1), (-69.0, 11.3), (-70.2, 11.3), (-71.6, 11.1),
           (-72.8, 10.5), (-73.9, 9.7), (-74.6, 9.0), (-75.2, 7.9), (-75.6, 6.8), (-75.9, 5.8), (-84.8, 5.5), (-85.2, 6.8),
           (-86.0, 8.0), (-86.7, 8.7), (-87.4, 9.1), (-88.2, 9.4), (-89.0, 9.6), (-90.0, 9.6), (-90.9, 9.3), (-91.7, 8.9),
           (-92.4, 8.2), (-93.1, 7.3), (-93.5, 6.7), (-93.6, 6.1), (-93.7, 5.1), (-103.0, 4.3), (-103.3, 6.1), (-104.0, 7.9),
           (-105.3, 9.5), (-107.2, 10.6), (-108.7, 10.6), (-110.2, 10.4), (-111.5, 9.6), (-112.6, 8.7), (-113.5, 6.8),
           (-113.9, 5.4), (-114.2, 3.5), (-121.9, 2.8), (-122.2, 3.7), (-122.8, 4.5), (-123.6, 5.3), (-124.7, 5.8),
           (-125.7, 5.9), (-126.7, 5.8), (-127.8, 5.4), (-128.6, 4.8), (-129.2, 4.2), (-129.7, 3.6), (-130.0, 2.8),
           (-130.3, 2.0), (-143.0, -0.1)]

# the 16 arches between the banks and the 15 piers (x of their two springings)
ARCHES = [(-140.5, -129.6), (-121.5, -113.9), (-102.8, -93.5), (-85.0, -75.8), (-64.4, -54.6), (-45.5, -34.2),
          (-26.4, -15.0), (-5.3, 5.9), (12.3, 23.4), (30.2, 42.5), (48.8, 58.0), (64.4, 74.3), (82.7, 92.7),
          (100.2, 110.3), (118.4, 128.6), (137.4, 145.0)]
DECK = [(-180, 8.3), (X0, 8.3), (-120, 8.6), (-95, 9.1), (-50, 9.6), (0, 9.8), (50, 9.6), (95, 9.0), (120, 8.6), (X1, 8.25)]
# the relief keeps the bridge as a dyke across the river: down to the bed, except at the two banks
damkit.lower(QID, lambda x, z: (x > -136) & (x < 122) & (z < 0) & (z > -24), 88.0)
damkit.lower(QID, lambda x, z: (x > -136) & (x < 128) & (z >= 0) & (z < 24), 87.0)
damkit.lower(QID, lambda x, z: (x > 118) & (x < 143) & (z > -13) & (z < 14), 90.0)
TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0]) - float(np.asarray(TH(-180.0, 0.0)).ravel()[0]) + 8.2


def zu(x):
    return np.interp(x, *zip(*UP))


def zd(x):
    return np.interp(x, *zip(*DOWN))


def deck(x):
    return float(np.interp(x, *zip(*DECK)))


def body():
    r = np.random.default_rng(97625652)
    top = lambda x: deck(x) - 0.05                                                     # noqa: E731
    bays = []
    for a, b in ARCHES:
        crown = deck((a + b) / 2) - 1.35
        rise = min((b - a) / 2 * 1.04, crown - 1.6)
        bays.append(K.Bay(a, b, crown - rise, rise))
    X = [X0] + [(p.b + q.a) / 2 for p, q in zip(bays, bays[1:])] + [X1]
    base = [bays[0].ys] + [min(p.ys, q.ys) for p, q in zip(bays, bays[1:])] + [bays[-1].ys]
    for i, b in enumerate(bays):
        c = STONE * r.uniform(0.985, 1.015)
        y = min(base[i], base[i + 1])
        K.spandrel(S_, b, X[i], X[i + 1], 0, 0, y, c, W, top)
        inner = K.Bay(b.a, b.b, b.ys, b.rise)
        I = K.voussoirs("dovela", inner, 0.62, CLEAN * 0.97, W, r, 0.7, 0.06)
        O = K.curve(b.a - 0.62, b.b + 0.62, b.ys, b.rise + 0.62, len(I) - 1)            # the hood over the ring
        H = K.curve(b.a - 0.95, b.b + 0.95, b.ys, b.rise + 0.95, len(I) - 1)
        for s in (1, -1):
            for (p, q), (u, v) in zip(zip(O, O[1:]), zip(H, H[1:])):
                A.add(S_, [(*p, s * (W + 0.16)), (*q, s * (W + 0.16)), (*v, s * (W + 0.16)), (*u, s * (W + 0.16))], STONE * 1.02, (0, 0, s))
                A.add(S_, [(*p, s * (W + 0.16)), (*q, s * (W + 0.16)), (*q, s * W), (*p, s * W)], STONE * 0.95, ((b.a + b.b) / 2 - p[0], -1, 0))
                A.add(S_, [(*u, s * (W + 0.16)), (*v, s * (W + 0.16)), (*v, s * W), (*u, s * W)], STONE, (u[0] - (b.a + b.b) / 2, 1, 0))
        P = [(b.a, y)] * (y < b.ys - 0.02) + I + [(b.b, y)] * (y < b.ys - 0.02)
        K.vault(S_, P, STONE * 0.9, W, ((b.a + b.b) / 2, b.ys))
    ends = [X0] + [v for b in bays for v in (b.a, b.b)] + [X1]
    for i, (a, b) in enumerate(zip(ends[::2], ends[1::2])):                            # the piers between the arches
        y = base[i]
        A.bx(S_, a - 0.12 * (i > 0), b + 0.12 * (i < 16), -3.0, 1.5, -W, W, WET * 1.12, "xXzZ")
        A.bx(S_, a - 0.12 * (i > 0), b + 0.12 * (i < 16), 1.5, y, -W - 0.05, W + 0.05, STONE * 0.94, "xXzZY")
        for s in (1, -1):                                                              # the string at the springing
            A.bx(S_, a - 0.2, b + 0.2, y - 0.02, y + 0.26, *sorted((s * (W - 0.1), s * (W + 0.24))), CLEAN * 0.95, "xXY" + ("Z" if s > 0 else "z") + "y")


def top_side():
    r = np.random.default_rng(20)
    K.road(P_, X0, X1, 12, -W + 0.4, W - 0.4, PAVE, deck, 0.02)
    gaps = {-1: [(8.1, 11.6), (26.9, 30.0)], 1: [(26.6, 30.2)]}
    for s in (1, -1):
        e = [X0] + [v for g in gaps[s] for v in g] + [128.6 if s < 0 else X1]
        for a, b in zip(e[::2], e[1::2]):
            K.along(F_, a, b, 7, [(W + 0.06, -0.55), (W + 0.06, 0.95)], CLEAN, deck, s, r, 0.02)
            K.along(F_, a, b, 7, [(W - 0.5, 0.0), (W - 0.5, 0.95)], CLEAN * 0.98, deck, -s)
            K.along(F_, a, b, 7, [(W - 0.54, 0.95), (W - 0.3, 1.1), (W + 0.12, 0.95)], CLEAN * 1.02, deck, s, r, 0.02)
            K.along(S_, a, b, 14, [(W, -0.75), (W + 0.18, -0.62), (W + 0.18, -0.5), (W, -0.5)], CLEAN * 0.95, deck, s)
        for i, x in enumerate(np.arange(-134, 128, 9.2)):                              # the box lamps
            if any(a - 1 < x < b + 1 for a, b in gaps[s]):
                continue
            z = s * (W - 1.25)
            y = deck(x)
            A.bx("hierro", x - 0.2, x + 0.2, y, y + 0.14, z - 0.13, z + 0.13, (0.2, 0.2, 0.2), "xXzZ")
            A.bx("vidrio", x - 0.18, x + 0.18, y + 0.14, y + 1.12, z - 0.11, z + 0.11, (0.62, 0.74, 0.71), "xXzZ")
            A.bx("hierro", x - 0.2, x + 0.2, y + 1.12, y + 1.22, z - 0.13, z + 0.13, (0.2, 0.2, 0.2), "xXzZY")


def prows():
    """The cutwaters on their real plan (OSM)."""
    r = np.random.default_rng(4)
    side = [1 if z > zd(x) + 0.25 else -1 if z < zu(x) - 0.25 else 0 for x, z in OUTLINE]
    i, n = 0, len(OUTLINE)
    while i < n:
        s = side[i]
        if not s:
            i += 1
            continue
        j = i
        while j + 1 < n and side[j + 1] == s:
            j += 1
        a, b = OUTLINE[i - 1], OUTLINE[(j + 1) % n]
        e = (lambda x: float(zd(x)) - 0.1) if s > 0 else (lambda x: float(zu(x)) + 0.1)
        P = [(a[0], e(a[0]))] + OUTLINE[i:j + 1] + [(b[0], e(b[0]))]
        m = sum(p[0] for p in P) / len(P)
        i = j + 1
        if s < 0 and m < -130:
            continue                                                                   # the quay wall of the map
        d = deck(m)
        if s > 0:
            K.prow(S_, P, -3.0, 3.5, d - 3.5 - 2.7, STONE, r, steps=5, cdark=WET * 1.15)
        else:
            K.prow(S_, P, -3.0, 4.3, d - 4.3 - 2.0, STONE * 0.94, r, steps=7, cdark=WET)


def saint():
    """The Triunfo de San Rafael on the upstream parapet, the pillar facing it and the square bastion."""
    x, z = 28.45, float(zu(28.45)) - 0.55
    y = deck(x)
    L = WHITE
    for (a, b, ya), (c, d, yb) in zip([(1.5, 1.5, 6.0), (1.62, 1.55, y - 0.1), (1.18, 1.05, y + 1.5)], [(1.62, 1.55, y - 0.1), (1.18, 1.05, y + 1.5), (1.02, 0.95, y + 2.1)]):
        q = lambda u, v, h: [(x - u, h, z - v), (x + u, h, z - v), (x + u, h, z + v), (x - u, h, z + v)]  # noqa: E731
        lo, hi = q(a, b, ya), q(c, d, yb)
        for k in range(4):
            m = (k + 1) % 4
            A.add(F_, [lo[k], lo[m], hi[m], hi[k]], L * 0.97, ((lo[k][0] + lo[m][0]) / 2 - x, 0.2, (lo[k][2] + lo[m][2]) / 2 - z))
    for y0, y1, e in ((2.1, 2.22, 0.12), (2.22, 2.4, 0.3), (2.4, 2.52, 0.16)):
        A.bx(F_, x - 1.02 - e, x + 1.02 + e, y + y0, y + y1, z - 0.95 - e, z + 0.95 + e, L, "xXzZYy")
    A.lat("marmol", [(0.95, 2.52), (0.95, 2.75), (0.72, 3.0), (0.42, 3.2), (0.42, 3.3), (0.62, 3.6), (0.66, 3.95), (0.5, 4.1), (0.55, 4.25), (0.0, 4.25)], L, 14, x, z, y)
    A.person("marmol", x, y + 4.25, z, 2.7, L, 180, "stand", 1, False, True)
    for k in (-1, 1):                                                                  # the wings, folded down the back
        for (a0, b0, r0), (a1, b1, r1) in zip([(0.2, 6.1, 0.1), (0.42, 6.35, 0.17), (0.4, 5.6, 0.17)], [(0.42, 6.35, 0.17), (0.4, 5.6, 0.17), (0.22, 4.75, 0.04)]):
            A.limb("marmol", (x + k * a0, y + b0, z - 0.3), (x + k * a1, y + b1, z - 0.36), r0, r1, L, 6)
    with A.at(180, x, z):
        A.ring("gilt", 0, y + 6.95, 0.27, 0.33, (0.55, 0.45, 0.25), -0.05, 12)
        A.disc("marmol", 0.75, y + 3.2, 0.45, L, 0.55, 12)
    A.bx("hierro", x - 0.5, x + 0.5, y + 0.3, y + 1.6, z + 1.0, z + 1.32, (0.2, 0.17, 0.15), "xXZY")   # the shrine
    for u in np.linspace(-1.3, 1.3, 9):
        A.bx("hierro", x + u - 0.02, x + u + 0.02, y, y + 0.9, z + 2.1, z + 2.14, (0.15, 0.15, 0.15), "xXzZ")
    A.bx("tela", x - 1.2, x + 1.2, y + 0.9, y + 1.05, z + 1.95, z + 2.25, (0.62, 0.08, 0.07), "xXzZYy")
    # downstream: a half-round balcony on a moulded corbel, with a pillar
    x = 28.4
    z, y = float(zd(x)) - 0.1, deck(x)
    a = np.linspace(0, math.pi, 11)
    for (r0, y0), (r1, y1) in zip([(0.9, y - 1.9), (1.2, y - 1.5), (1.55, y - 0.9), (1.7, y - 0.55), (1.7, y - 0.35)], [(1.2, y - 1.5), (1.55, y - 0.9), (1.7, y - 0.55), (1.7, y - 0.35), (1.6, y - 0.35)]):
        for p, q in zip(a, a[1:]):
            A.add(S_, [(x + r0 * math.cos(p), y0, z + r0 * math.sin(p)), (x + r0 * math.cos(q), y0, z + r0 * math.sin(q)),
                       (x + r1 * math.cos(q), y1, z + r1 * math.sin(q)), (x + r1 * math.cos(p), y1, z + r1 * math.sin(p))], CLEAN, (math.cos(p), -0.3 if r1 >= r0 else 1, math.sin((p + q) / 2)))
    A.bx(F_, x - 1.8, x + 1.8, y - 0.4, y + 0.98, z - 0.35, z + 0.2, CLEAN, "xXzZY")
    A.bx(F_, x - 0.95, x + 0.95, y - 0.35, y + 2.7, z - 0.2, z + 1.35, CLEAN * 1.01, "xXzZ")
    A.bx(F_, x - 1.05, x + 1.05, y + 2.7, y + 2.9, z - 0.3, z + 1.45, CLEAN * 1.03, "xXzZYy")
    # upstream: the square bastion that rises over its cutwater
    x, y = 9.85, deck(9.85)
    z = float(zu(x))
    A.bx(S_, x - 1.9, x + 1.9, 3.0, y - 0.05, z - 2.1, z + 0.1, STONE, "xXz")
    A.add(P_, [(x - 1.8, y + 0.02, z - 2.0), (x + 1.8, y + 0.02, z - 2.0), (x + 1.8, y + 0.02, z + 0.5), (x - 1.8, y + 0.02, z + 0.5)], PAVE, (0, 1, 0))
    for u0, u1, w0, w1, h in ((-1.95, 1.95, -2.15, -1.65, 2.5), (-1.95, -1.45, -1.65, 0.45, 1.05), (1.45, 1.95, -1.65, 0.45, 1.05)):
        A.bx(F_, x + u0, x + u1, y - 0.1, y + h, z + w0, z + w1, CLEAN, "xXzZY")


def gate():
    """The Puerta del Puente: two blocks with a pair of fluted Doric columns on each face, a recessed middle."""
    r = np.random.default_rng(1572)
    Y = gy(-165.6, -9.25) - 0.05
    HP, HC, HE = 2.6, 7.4, 2.1
    ang = math.degrees(math.atan2(0.952, 0.306))
    with A.at(ang, -165.6, -9.25, Y):
        A.bx(P_, -9.6, 9.6, -1.5, 0.08, -5.4, 5.4, PAVE, "xXzZY")
        T = HP + HC
        for s in (-1, 1):
            x0, x1 = sorted((s * 2.55, s * 7.75))
            A.bx(F_, x0, x1, HP - 0.1, T, -2.7, 2.7, GATE, "xXzZ")
            q = sorted((s * 2.75, s * 8.35))
            for k in range(4):                                                         # the rusticated pedestals
                y0 = 0.35 + k * 0.5
                A.bx("sillares", q[0], q[1], y0, y0 + 0.5, -3.75, 3.75, GATE * r.uniform(0.94, 1.02), "xXzZ")
            for y0, y1, e in ((0.05, 0.35, 0.16), (2.35, 2.6, 0.14)):
                A.bx(F_, q[0] - e, q[1] + e, y0, y1, -3.75 - e, 3.75 + e, GATE * 1.03, "xXzZYy")
            # entablature: architrave, frieze with triglyphs, cornice
            b = sorted((s * 2.7, s * 8.3))
            for y0, y1, e, k in ((0, 0.55, 0, 1.0), (0.55, 0.66, 0.07, 1.04), (0.66, 1.4, 0, 0.97), (1.4, 1.62, 0.22, 1.03), (1.62, 1.88, 0.55, 1.05), (1.88, 2.1, 0.68, 1.06)):
                A.bx(F_, b[0] - e, b[1] + e, T + y0, T + y1, -3.72 - e, 3.72 + e, GATE * k, "xXzZYy")
            for f in (0, 180):
                with A.at(f):
                    g = s if f == 0 else -s
                    for u in (3.45, 4.75, 6.05, 7.4):
                        A.bx(F_, g * u - 0.25, g * u + 0.25, T + 0.66, T + 1.4, 3.7, 3.8, GATE * 1.04, "xXZ")
                        for d in (-0.12, 0.06):
                            A.rect(F_, g * u + d, g * u + d + 0.06, T + 0.72, T + 1.32, GATE * 0.7, 3.83)
                    for u in (3.55, 7.45):
                        A.column(F_, g * u, 3.05, HP, T, 0.56, GATE * 1.02, "tuscan", 16, flutes=True)
                        A.pilaster(F_, g * u, HP, T, 0.95, 0.12, GATE, 2.7, "tuscan")
                    A.bx(F_, g * 5.5 - 0.95, g * 5.5 + 0.95, T - 2.2, T - 0.3, 2.68, 2.8, GATE * 1.04, "xXyYZ")
                    A.ball("marmol", g * 5.5, T - 1.15, 2.85, 0.42, GATE * 0.95, 7, (1.0, 1.2, 0.4))
                    A.ball("marmol", g * 5.5 + 0.25, T - 0.75, 2.88, 0.2, GATE * 0.95, 6, (1, 1.1, 0.7))
                    A.rect(F_, g * 5.5 - 0.95, g * 5.5 + 0.95, HP + 0.4, T - 2.6, GATE * 0.93, 2.72)
        # the middle: jambs, flat arch, bronze panel, its own entablature and the crown with the arms
        door = 6.05
        for s in (-1, 1):
            for k in range(11):
                A.bx("sillares", *sorted((s * 1.95, s * 2.8)), 0.05 + k * 0.6, min(door + 0.6, 0.05 + (k + 1) * 0.6), -1.85, 1.85, GATE * r.uniform(0.95, 1.03), "xXzZ")
        A.bx(F_, -2.8, 2.8, door + 0.6, T, -1.75, 1.75, GATE, "zZ")
        A.bx(F_, -1.95, 1.95, door, door + 0.62, -1.8, 1.8, GATE * 0.9, "y")
        for y0, y1, e, k in ((0, 0.55, 0, 1.0), (0.55, 0.66, 0.07, 1.04), (0.66, 1.4, 0, 0.97), (1.4, 1.62, 0.2, 1.03), (1.62, 2.0, 0.42, 1.05)):
            A.bx(F_, -2.75, 2.75, T + y0, T + y1, -1.95 - e, 1.95 + e, GATE * k, "zZYy")
        for f in (0, 180):
            with A.at(f):
                for k in range(-5, 6):                                                 # the voussoirs of the flat arch
                    a, b = k * 0.36 - 0.17, k * 0.36 + 0.17
                    A.flat("dovela", [(a, door), (b, door), (b * 1.35, door + 1.25), (a * 1.35, door + 1.25)], GATE * r.uniform(0.96, 1.05), 1.9)
                A.bx("bronce", -2.65, 2.65, door + 1.5, T - 0.35, 1.74, 1.9, BRONZE, "xXyYZ")
                for u, w in ((-1.9, 0.5), (-0.7, 0.6), (0.6, 0.6), (1.85, 0.5)):
                    A.ball("bronce", u, door + 2.5, 1.9, w, arr(BRONZE) * 1.5, 6, (1, 0.9, 0.25))
                C = [(2.95 * math.cos(t), T + 2.0 + 2.35 * math.sin(t)) for t in np.linspace(0, math.pi, 17)]
                A.flat(F_, C, GATE * 1.03, 0.7)
                D = [(u * 0.88, T + 2.0 + (v - T - 2.0) * 0.86) for u, v in C]
                A.strip(F_, C, D, GATE * 1.06, 0.88)
                for (p, q) in zip(C, C[1:]):
                    A.add(F_, [(*p, 0.88), (*q, 0.88), (*q, -0.05), (*p, -0.05)], GATE * 1.05, (p[0], p[1] - T - 1.5, 0))
                for (p, q) in zip(D, D[1:]):
                    A.add(F_, [(*p, 0.88), (*q, 0.88), (*q, 0.7), (*p, 0.7)], GATE * 0.9, (-p[0], T + 1.5 - p[1], 0))
                A.ball("marmol", 0, T + 3.05, 0.75, 0.62, WHITE, 9, (0.85, 1.1, 0.35))
                for u in (-1.35, 1.35):                                                # the two supporters
                    A.ball("marmol", u, T + 2.75, 0.75, 0.42, WHITE, 7, (0.7, 1.6, 0.5))
                    A.ball("marmol", u * 0.95, T + 3.6, 0.78, 0.18, WHITE, 6)


def terrace():
    """The approach between the upstream parapet and the Calahorra."""
    y = deck(138)
    P = [(128.6, float(zu(128.6))), (138.2, -16.2), (145.8, -25.0), (150.0, -14.6), (146.4, -13.0), (146.4, float(zu(X1)))]
    A.add(P_, [(x, y, z) for x, z in P], PAVE * 0.98, (0, 1, 0))
    for a, b in zip(P[:2], P[1:3]):
        d = arr(b) - arr(a)
        L = float(np.hypot(*d))
        n = arr((d[1], -d[0])) / L
        if n[0] > 0:
            n = -n
        i, j = arr(a) - n * 0.45, arr(b) - n * 0.45
        g = min(gy(*(arr(a) + n * 2)), gy(*(arr(b) + n * 2))) - 1.2
        A.add(S_, [(a[0], g, a[1]), (b[0], g, b[1]), (b[0], y, b[1]), (a[0], y, a[1])], STONE, (n[0], 0, n[1]))
        for p, q, m in ((a, b, n), (i, j, -n)):
            A.add(F_, [(p[0], y, p[1]), (q[0], y, q[1]), (q[0], y + 1.0, q[1]), (p[0], y + 1.0, p[1])], CLEAN, (m[0], 0, m[1]))
        A.add(F_, [(a[0], y + 1, a[1]), (b[0], y + 1, b[1]), (j[0], y + 1, j[1]), (i[0], y + 1, i[1])], CLEAN * 1.03, (0, 1, 0))


def main():
    body()
    top_side()
    K.bend(lambda x: (zu(x) + zd(x)) / 2, lambda x: (zd(x) - zu(x)) / (2 * W))
    prows()
    saint()
    gate()
    terrace()
    A.save(QID, vary=0.09, freq=0.12)


if __name__ == "__main__":
    main()
