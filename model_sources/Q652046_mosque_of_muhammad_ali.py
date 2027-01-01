"""
Mosque of Muhammad Ali, Citadel of Cairo (Q652046) — the Alabaster Mosque, its courtyard and the terrace of the
Citadel on the Muqattam spur, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: commissioned by Muhammad Ali Pasha, founded 1830, built mainly 1832–1848 in the Ottoman style of the
Istanbul imperial mosques (Yeni Cami, Sultan Ahmed); the architect is usually given as Yusuf Bushnak of Istanbul
(Wikipedia en calls him unknown, «probably a Greek or an Armenian»); decoration finished 1857; domes rebuilt to the
same shape 1935–1939. The clock tower was a gift of Louis-Philippe (c. 1846). Public domain.

What is modelled:
- The prayer hall: alabaster cladding with pilaster strips below, buff limestone above, its rows of windows with grilles,
  the fluted arch of the mihrab block, the round domed towers of the qibla corners, the side porticos.
- The cascade of lead domes on their rings of windows, the turrets, the drum with its buttresses, the central dome with
  its seams and finial; the two fluted minarets with their balconies.
- The courtyard: arcades all round with a dome over every bay, pavement, gates; the ablutions fountain under its
  flaring canopy of carved wood; the iron clock tower of Louis-Philippe with its four dials.
- Around it: the terraces with flower beds, palms and the lion fountain, the lower garden (OSM), the rooms of the
  Qasr al-Ablaq on the slope, the crenellated wall of the Citadel with its round towers.
- Not modelled: the interiors, the Gawhara Palace, the museums, the northern enclosure, the streets of the Citadel. The
  plan of the Ablaq rooms is invented within its real outline.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 446128 (outline 56.1 × 104.4 m and the courtyard) and its building:parts
  1104471451–1104471470 (hall, apse, semi-domes, corner domes, dome base, minarets, corner turrets); the
  fountain way 618096002; the city wall 1475401194 and the Qasr al-Ablaq way 1234924074; lawns 108122059,
  1232876084–86, 1234304522; the viewpoint node 321398125 and the fountain node 1240930538.
- The edges of the outline run at 132.7° / 312.7° within 0.2°: heading 312.7° (the courtyard front with the clock
  tower faces north-west, towards the city); the origin is the centre of the central dome (part 1104471467).
- Heights (Wikipedia en): central dome Ø 21 m, apex 52 m; minarets over 80 m, bases 3 m wide. Commons photos for
  the proportions of the hall (cornice ≈ 21 m), the semi-domes and corner domes, the arcades (≈ 9.5 m) and the
  clock tower; OSM parts for the roof plan (semi-domes Ø 20.7 m, corner domes Ø 8.9 m, central square 25 m,
  octagon 23.5 m, apse 21.4 × 7.8 m, corner turrets 4 × 4 m).
- Ground: SRTM (terrain.json): the plateau around the mosque is within ±4 m of the hall floor, the north-east
  garden falls 3–6 m, the slope of the Ablaq ruins 12–25 m and the city below the south-west wall 40–55 m.
  "ground": "keep"; y = 0 is the hall floor, the courtyard and the upper terrace (ground_at on the south-west plaza).

Axes (docs/MODEL_SPEC.md): +Y up, the courtyard front faces +Z (north-west, heading 312.7°), +X points to 222.7°
(south-west, to the cliff and the city). Origin at the centre of the central dome.

    python model_sources/Q652046_mosque_of_muhammad_ali.py   -> models/Q652046/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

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

QID = "Q652046"
WALLC = (0.72, 0.61, 0.45)            # Citadel masonry
FOUND = -4.0
HX, HZ0, HZ1 = 24.8, -24.7, 25.0          # prayer hall (part 1104471452)
OX = 28.1                                  # outer line of the porticos and the courtyard (outline)
CZ1 = 80.6                                 # north-west wall of the courtyard (outline)
IX, IZ0, IZ1 = 22.8, 29.2, 75.0            # open court (relation inner ring)
MINARETS = [(-21.7, 22.5), (22.7, 21.9)]   # parts 1104471455/56 (4 × 4 m)
QTURRETS = [(-22.1, -22.0), (22.1, -22.3)]   # parts 1104471453/54
SEMI = [(0.0, -10.9), (0.1, 10.7), (-10.6, 0.1), (11.0, 0.0)]   # 1104471463–66, Ø 20.7
CORNER_DOMES = [(-15.8, -16.2), (16.0, -16.3), (-15.5, 16.4), (16.6, 16.2)]   # 1104471459–62, Ø 8.9
SADIRVAN = (-0.9, 51.3)                    # way 618096002
CLOCK = (0.0, 77.8)
LION_FOUNTAIN = (96.8, -26.4)              # node 1240930538
UPPER = [(-36.0, -40.0), (140.6, -40.0), (118.6, -15.6), (120.4, -13.8), (110.7, -3.3), (109.6, -2.9),
         (99.4, 9.1), (97.2, 10.0), (94.9, 8.9), (91.5, 5.5), (78.8, 11.6), (75.5, 14.2), (73.1, 17.8),
         (72.0, 22.0), (72.4, 26.3), (74.1, 30.2), (27.6, 55.8), (27.7, 80.5), (-28.2, 80.1), (-28.0, 86.5),
         (-36.0, 86.5)]
LOWER = [(-95.0, -40.0), (-36.0, -40.0), (-36.0, 86.5), (-85.0, 86.8), (-95.0, 86.8)]
LOWER_Y = -4.0
ABLAQ = [(87.8, 55.2), (105.5, 43.6), (123.6, 67.6), (117.1, 72.1), (76.8, 100.3), (58.8, 73.3), (33.2, 86.7),
         (35.5, 92.5), (30.0, 95.3), (36.7, 112.2), (-21.9, 149.8), (-26.6, 141.9), (-28.3, 142.9), (-30.4, 138.6),
         (-33.3, 132.8), (-43.1, 136.9), (-45.6, 131.2), (-63.3, 135.8), (-68.3, 134.6), (-71.4, 131.9),
         (-76.2, 132.2), (-75.4, 127.6), (-77.1, 120.9), (-82.5, 120.5), (-84.9, 86.8), (-28.0, 86.5),
         (-28.2, 80.1), (27.7, 80.5), (27.6, 55.8), (74.1, 30.2)]
WALL = [(137.2, 83.5), (135.6, 81.7), (132.4, 84.4), (130.5, 82.2),
        (127.5, 85.2), (117.1, 72.1), (123.6, 67.6), (105.5, 43.6), (87.8, 55.2), (74.1, 30.2), (72.4, 26.3),
        (72.0, 22.0), (73.1, 17.8), (75.5, 14.2), (78.8, 11.6), (91.5, 5.5), (94.9, 8.9), (97.2, 10.0),
        (99.4, 9.1), (109.6, -2.9), (120.4, -13.8), (146.4, -47.5), (147.9, -51.0), (150.4, -57.5),
        (151.3, -60.2), (150.2, -62.6), (120.0, -96.9), (120.6, -99.2), (126.7, -103.3), (128.4, -105.7),
        (127.7, -108.6), (122.2, -116.0), (126.0, -120.0), (127.5, -125.0), (126.1, -130.1), (124.7, -132.4),
        (135.6, -139.9), (136.7, -142.0), (131.0, -151.0), (141.2, -158.6), (143.4, -163.1), (141.8, -167.9),
        (120.4, -203.1)]                     # way 1475401194, the stretch south-west and west of the mosque
TOWERS = [(149.0, -57.0, 5.5), (124.6, -105.0, 4.5), (122.0, -125.0, 6.5), (138.5, -163.0, 5.5),
          (96.6, 7.6, 3.2), (134.3, 84.0, 4.0)]      # round towers where the wall swells (x, z, r)
GRASS = [
    [(-52, 10), (-69, 23), (-72, 29), (-71, 36), (-68, 38), (-53, 50), (-48, 51), (-42, 50), (-39, 46), (-38, 43),
     (-38, 14), (-42, 10), (-47, 8)],
    [(-57, 56), (-57, 74), (-37, 74), (-37, 56), (-43, 59), (-51, 59)],
    [(-86, 52), (-90, 52), (-91, 38), (-85, 39), (-76, 43), (-61, 54), (-61, 74), (-85, 73)],
    [(-89, 11), (-91, 13), (-91, 23), (-84, 21), (-75, 17), (-68, 10), (-66, 8)],
]                                           # ways 108122059, 1232876085, 1232876086, 1234304522 (lower garden)
FOOTPRINT = [(-96, -41), (142, -41), (121, -14), (111, -3), (100, 10), (91, 5), (78, 11),
             (71.5, 22), (74, 30), (88, 55), (105.5, 43), (124.5, 67.5), (118, 73), (77, 101), (59, 74), (34, 87),
             (37, 112), (-22, 151), (-45, 132), (-77, 122), (-86, 121), (-86, 88), (-96, 88)]
def inside(px, pz, P):
    P = np.asarray(P, float); px = np.atleast_1d(px).astype(float); pz = np.atleast_1d(pz).astype(float)
    ins = np.zeros(len(px), bool)
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        m = (zi > pz) != (zj > pz)
        xc = (xj - xi) * (pz - zi) / np.where(zj - zi == 0, 1e-12, zj - zi) + xi
        ins ^= m & (px < xc)
    return ins


def subdivide(ring, step, closed=True):
    out = []
    n = len(ring)
    for i in range(n if closed else n - 1):
        (x0, z0), (x1, z1) = ring[i], ring[(i + 1) % n]
        k = max(1, int(math.hypot(x1 - x0, z1 - z0) / step))
        out += [(x0 + (x1 - x0) * t / k, z0 + (z1 - z0) * t / k) for t in range(k)]
    if not closed:
        out.append(ring[-1])
    return out




op, deck, add = A.op, A.deck, A.add
ALAB, ALAB_D, LIME, TRIM = np.array((0.88, 0.82, 0.70)), np.array((0.74, 0.67, 0.56)), np.array((0.79, 0.66, 0.49)), np.array((0.86, 0.77, 0.62))
LEAD, LEAD_D = np.array((0.70, 0.71, 0.71)), np.array((0.55, 0.56, 0.57))
O.STONE, O.TRIM, O.SHADE, O.LEAD, O.LEAD_D = LIME, TRIM, LIME * 0.8, LEAD, LEAD_D
O.RED = ALAB * 0.9
W = O.WALL
WOODC = np.array((0.33, 0.22, 0.14))
IRONC = np.array((0.36, 0.33, 0.27))
TERRAIN = terrain_height(QID)
g = lambda x, z: float(TERRAIN(x, z))                                              # noqa: E731
RQ = np.random.default_rng(1848)


def strips(L, y0, y1, us, w=0.0, c=ALAB, wd=0.5):
    """Flat pilaster strips of a cladded wall."""
    for u in us:
        bx("marmol", u - wd / 2, u + wd / 2, y0, y1, w, w + 0.14, c, "ZxX")


# ── The prayer hall ──────────────────────────────────────────────────────────
def hall():
    zc, L = (HZ0 + HZ1) / 2, HZ1 - HZ0
    us = [float(u) for u in np.linspace(-17.6, 17.6, 9)]
    for a, x, z, half in ((90, HX, zc, L / 2), (-90, -HX, zc, L / 2), (180, 0, HZ0, HX), (0, 0, HZ1, HX)):
        with at(a, x, z):
            qib = a == 180
            low = [u for u in us if not (qib and abs(u) < 12.5)]
            al = [op(0, 3.0, 0.4, 5.6, 1.5)] if a == 0 else []
            al += [O.low_window(u, 2.2, 5.0, 1.7, tymp=False, c=ALAB) for u in low if not (a == 0 and abs(u) < 3)]
            A.wall("marmol", -half, half, FOUND, 7.2, ALAB, 0, al, 5)
            if a == 0:
                A.recess("marmol", al[0], 0.7, ALAB * 0.9, WOODC, 0, pane=True, pmat="madera", n=5)
            A.wall("marmol", -half, half, 7.2, 11.0, ALAB, 0, [O.window(u, 8.0, 10.2, 1.3, c=ALAB) for u in low], 4)
            A.cornice("marmol", -half - 0.3, half + 0.3, 10.7, 0.6, 0.4, ALAB * 1.04, 0, ends=True)
            A.wall(W, -half, half, 11.0, 16.0, LIME, 0, [op(u + d, 1.15, 12.4, 15.0, 0) for u in low for d in (-0.95, 0.95)], 2)
            for u in low:
                for d in (-0.95, 0.95):
                    o = op(u + d, 1.15, 12.4, 15.0, 0)
                    A.recess(W, o, 0.35, LIME * 0.85, O.GLASS, 0, pane=True, pmat="glass"); A.band("piedra", o, 0.16, TRIM, 0.05)
                    for k in (-0.3, 0, 0.3):
                        A.rect("hierro", u + d + k - 0.03, u + d + k + 0.03, 12.4, 15.0, (0.06, 0.06, 0.06), -0.2)
            A.wall(W, -half, half, 16.0, 21.0, LIME, 0, [O.window(u + d, 17.0, 19.0, 1.0) for u in low for d in (-0.95, 0.95)], 4)
            A.cornice("piedra", -half, half, 16.0, 0.3, 0.16, TRIM)
            A.cornice("piedra", -half - 0.45, half + 0.45, 20.6, 0.85, 0.55, TRIM, 0, ends=True)
            bx("marmol", -half - 0.2, half + 0.2, -0.6, 0.9, 0, 0.22, ALAB * 0.93, "ZY")
            strips(L, 0.9, 10.7, [(p + q) / 2 for p, q in zip(low, low[1:]) if q - p < 5])
            for s in (-1, 1):                                                       # the corner piers, a little proud
                u = s * (half - 2.45)
                bx("marmol", u - 2.5, u + 2.5, FOUND, 11.0, 0, 0.3, ALAB, "ZxXY"); bx(W, u - 2.5, u + 2.5, 11.0, 21.2, 0, 0.28, LIME * 1.02, "ZxXY")
    deck("lead", [(-HX - 0.5, HZ0 - 0.5), (HX + 0.5, HZ0 - 0.5), (HX + 0.5, HZ1 + 0.5), (-HX - 0.5, HZ1 + 0.5)], 21.45, LEAD_D)
    # the mihrab block: a great fluted alabaster arch, two windows and an oval between them
    bw, zq = 10.6, 6.5
    with at(180, 0.15, HZ0):
        with at(0, 0, zq):
            o = op(0, 15.0, 0.6, 11.6, 3.4)
            A.wall("marmol", -bw, bw, FOUND, 13.6, ALAB, 0, [o], 10)
            A.recess("marmol", o, 0.7, ALAB * 0.9, ALAB * 0.95, 0, pane=True, pmat="marmol", n=10)
            A.band("marmol", o, 0.5, ALAB * 1.05, 0.12, n=10)
            for i in range(17):                                                       # the flutes
                u = -7.0 + 14.0 * i / 16
                if min(abs(abs(u) - 3.6), 9) < 1.2 or abs(u) < 1.0:
                    continue
                bx("marmol", u - 0.17, u + 0.17, 0.6, 8.0 + 3.0 * math.sqrt(max(0, 1 - (u / 7.5) ** 2)), -0.7, -0.5, ALAB * 1.02, "ZxX")
            for u in (-3.6, 3.6):
                O.low_window(u, 2.0, 6.0, 1.9, tymp=False, c=ALAB, w0=-0.7); A.rect("glass", u - 0.95, u + 0.95, 2.0, 6.0, O.GLASS, -0.66)
                for k in range(5):
                    A.rect("hierro", u - 0.8 + k * 0.4 - 0.03, u - 0.8 + k * 0.4 + 0.03, 2.0, 6.0, (0.06, 0.06, 0.06), -0.6)
            A.disc("glass", 0, 7.6, 0.75, O.GLASS, -0.62); A.ring("marmol", 0, 7.6, 0.75, 1.1, ALAB, -0.58)
            strips(0, -0.5, 12.6, (-10.2, -8.5, 8.5, 10.2), wd=0.7)
            A.cornice("marmol", -bw - 0.3, bw + 0.3, 12.6, 1.0, 0.55, ALAB * 1.04, 0, ends=True)
        for s in (-1, 1):
            with at(90 * s, s * bw, zq / 2):
                A.rect("marmol", -zq / 2, zq / 2, FOUND, 13.6, ALAB); A.cornice("marmol", -zq / 2, zq / 2 + 0.3, 12.6, 1.0, 0.5, ALAB * 1.04)
                strips(0, -0.5, 12.6, (-2.0, 2.0), wd=0.7)
            O.turret(s * (bw - 1.0), zq - 1.0, 13.6, 16.0, 0.75, 0.9, 0.22, win=False)
        deck("lead", [(-bw, 0), (bw, 0), (bw, zq), (-bw, zq)], 13.6, LEAD_D)
        bx(W, -9.4, 9.4, 13.6, 16.2, 0, 0.6, LIME, "ZxXY")
    O.half_dome(0.15, HZ0 + 0.4, 13.6, 6.5, 180, 11, 0.9, 14.4, 16.1, 16.7, 3.4, 30, 11, 0.3)
    # the two domed towers at the corners of the qibla front
    for x, z in QTURRETS:
        for r0, r1, y0, y1, c in ((2.5, 2.35, 21.2, 22.6, TRIM), (1.95, 1.75, 22.6, 26.6, LIME), (2.3, 2.3, 26.6, 27.2, TRIM), (1.75, 1.6, 27.2, 30.4, LIME), (1.95, 1.95, 30.4, 30.9, TRIM)):
            A.prism("piedra" if c is TRIM else W, r0, r1, y0, y1, c, 16, x, z)
        for k in range(8):
            with O.facet(x, z, 45 * k, 1.68):
                o = op(0, 0.55, 27.7, 29.7, 0.3)
                A.flat("glass", A.shape(o), O.GLASS, 0.05); A.band("piedra", o, 0.12, TRIM, 0.09)
            with O.facet(x, z, 45 * k + 22.5, 1.9):
                bx("piedra", -0.12, 0.12, 22.6, 26.6, -0.3, 0.04, TRIM, "ZxX")
        O.dome(x, z, 30.9, 1.75, 1.9, 16, 5, 0.42, ribs=8)


def porticos():
    L, zm, d = HZ1 - HZ0 - 1.0, (HZ0 + 1.0 + HZ1) / 2, OX - HX
    n = 11
    for s in (-1, 1):
        with at(90 * s, s * (OX - 0.3), zm):
            bx("marmol", -L / 2 - 0.3, L / 2, FOUND, 0.4, -d, 0.55, ALAB_D, "xXZY")
            O.arcade(L, n, 0.4, 5.9, 7.9, 9.2, 0.7, c=ALAB, r=0.3, cols=[ALAB * 0.98], vs=9, cor=0.25)
            A.cornice("marmol", -L / 2 - 0.3, L / 2 + 0.3, 9.1, 0.5, 0.4, ALAB * 1.04, 0, ends=True)
            deck("lead", [(-L / 2, -d), (L / 2, -d), (L / 2, 0.1), (-L / 2, 0.1)], 9.6, LEAD_D)
            add("plaster", [(-L / 2, 9.0, -d), (L / 2, 9.0, -d), (L / 2, 9.0, 0), (-L / 2, 9.0, 0)], ALAB_D, (0, -1, 0))
            for i in range(n):
                O.dome(-L / 2 + L / n * (i + 0.5), -d / 2, 9.6, 1.45, 1.15, 12, 4, 0.25, ribs=6)


# ── The cascade of domes ─────────────────────────────────────────────────────
def domes():
    for x, z in CORNER_DOMES:
        O.drum(x, z, 21.4, 24.1, 4.6, 12, 0.95, 21.9, 23.5, cor=0.35)
        O.dome(x, z, 24.1, 4.5, 3.9, 28, 7, 0.75, ribs=14)
    R = 10.35
    for (x, z), a in zip(SEMI, (180, 0, -90, 90)):
        O.half_dome(x, z, 21.4, R, a, 15, 1.1, 23.2, 25.6, 26.9, 7.2, 40, 15, 0.45)
        with at(a, x, z):                                                             # the great arch behind it
            T = np.linspace(0, math.pi, 17)
            A.slab(W, [(-R - 0.5, 26.0), (R + 0.5, 26.0)] + [((R + 0.5) * math.cos(t), 26.9 + 7.8 * math.sin(t)) for t in T], -1.0, 0.15, LIME)
    S = 12.4
    for k in range(4):
        with at(90 * k):
            A.rect(W, -S, S, 21.4, 31.0, LIME, S); A.cornice("piedra", -S - 0.4, S + 0.4, 30.5, 0.8, 0.45, TRIM, S, ends=True)
            for s in (-1, 1):
                A.flat("glass", A.shape(op(s * 11.3, 0.9, 27.0, 29.2, 0.45)), O.GLASS, S + 0.04); A.band("piedra", op(s * 11.3, 0.9, 27.0, 29.2, 0.45), 0.16, TRIM, S + 0.08)
    deck("lead", [(-S - 0.4, -S - 0.4), (S + 0.4, -S - 0.4), (S + 0.4, S + 0.4), (-S - 0.4, S + 0.4)], 31.3, LEAD_D)
    for sx in (-1, 1):
        for sz in (-1, 1):
            O.turret(sx * S, sz * S, 31.3, 37.2, 1.65, 1.9, 0.42, ribs=8, mids=(33.2,))
    Rd = 11.75
    O.drum(0, 0, 31.3, 39.0, Rd, 24, 1.3, 33.2, 36.9, butt=0.7, by=37.4, cor=0.5)
    O.dome(0, 0, 39.0, Rd - 0.25, 11.6, 64, 14, 0, ribs=32, lip=0.35)
    A.lat("lead", [(1.3, 50.4), (0.9, 50.9), (0.45, 51.2)], LEAD_D, 12)
    O.alem(0, 51.0, 0, 1.0)


def minarets():
    for x, z in MINARETS:
        O.minaret(x, z, FOUND, 2.5, 22.8, (50.5, 62.0), 71.0, 82.0, 1.75, 0.62, c=LIME)
        bx("marmol", x - 2.65, x + 2.65, FOUND, 11.2, z - 2.65, z + 2.65, ALAB, "xXzZY"); bx(W, x - 2.55, x + 2.55, 11.2, 22.0, z - 2.55, z + 2.55, LIME, "xXzZY")


# ── The courtyard ────────────────────────────────────────────────────────────
def courtyard():
    zc, LX, LZ, top = (IZ0 + IZ1) / 2, 2 * IX, IZ1 - IZ0, 9.4
    for a, x, z, L, back in ((0, 0, IZ0, LX, IZ0 - HZ1), (180, 0, IZ1, LX, CZ1 - IZ1 - 0.9), (90, -IX, zc, LZ, OX - IX - 0.9), (-90, IX, zc, LZ, OX - IX - 0.9)):
        with at(a, x, z):
            n = 11
            O.arcade(L, n, 0.3, 5.5, 7.5, top, 0.8, c=ALAB, r=0.32, cols=[ALAB * 1.02], ends=(True, False), vs=11, cor=0.4)
            A.cornice("marmol", -L / 2, L / 2, top - 0.5, 0.55, 0.35, ALAB * 1.05)
            bx("marmol", -L / 2, L / 2, -0.4, 0.3, -1.0, 0.45, ALAB_D, "ZY")
            if a:
                Lb = 2 * OX - 1.8 if a == 180 else CZ1 - HZ1 - 0.9
                ub = 0 if a == 180 else (-1 if a == 90 else 1) * ((HZ1 + CZ1 - 0.9) / 2 - zc)
                A.rect("marmol", ub - Lb / 2, ub + Lb / 2, -0.3, 9.0, ALAB_D, -back)
            for i in range(-1, n + 1):
                u = -L / 2 + L / n * (i + 0.5)
                if (a == 0 and abs(u) < 3) or abs(u) > L / 2 + back - 1:
                    continue
                if a and abs(u) < 1:
                    O.portal(3.6, 0.3, 7.0, -back + 0.25, 5.8, (1.9, 3.6), ALAB * 0.95, insc=False) if a != 180 else None
                    continue
                for s0, s1 in ((1.3, 3.9),) if a else ():
                    o = op(u, 1.5, s0, s1, 0)
                    A.rect("glass", u - 0.75, u + 0.75, s0, s1, O.GLASS, -back + 0.05); A.band("marmol", o, 0.22, ALAB, -back + 0.1)
                    for k in (-0.5, -0.25, 0, 0.25, 0.5):
                        A.rect("hierro", u + k - 0.025, u + k + 0.025, s0, s1, (0.06, 0.06, 0.07), -back + 0.08)
    inner = [(-IX, IZ0), (IX, IZ0), (IX, IZ1), (-IX, IZ1)]
    big = [(-OX + 0.9, HZ1), (OX - 0.9, HZ1), (OX - 0.9, CZ1 - 0.9), (-OX + 0.9, CZ1 - 0.9)]
    A.tiled("losas", -IX, IX, IZ0, IZ1, 0.0, ALAB * 0.97)
    for x0, x1, z0, z1 in ((-OX + 0.9, OX - 0.9, HZ1, IZ0 - 0.85), (-OX + 0.9, OX - 0.9, IZ1 + 0.85, CZ1 - 0.9), (-OX + 0.9, -IX - 0.85, IZ0 - 0.85, IZ1 + 0.85), (IX + 0.85, OX - 0.9, IZ0 - 0.85, IZ1 + 0.85)):
        bx("losas", x0, x1, 0, 0.3, z0, z1, ALAB * 0.9, "Y")
        add("plaster", [(x0, 9.0, z0), (x1, 9.0, z0), (x1, 9.0, z1), (x0, 9.0, z1)], ALAB_D, (0, -1, 0))
    deck("lead", [(-OX, HZ1), (OX, HZ1), (OX, CZ1), (-OX, CZ1)], top - 0.05, LEAD_D, holes=[inner])
    gx, gz = LX / 11, LZ / 11
    for x in [-25.4] + [gx * (i - 5) for i in range(11)] + [25.4]:
        for z in [27.1] + [IZ0 + gz * (i + 0.5) for i in range(11)] + [77.8]:
            if (abs(x) > 25 or z < 28 or z > 77) and not (abs(x) < 4.4 and z > 77):
                A.prism("marmol", 1.85, 1.85, top - 0.1, top + 0.4, ALAB, 12, x, z)
                O.dome(x, z, top + 0.4, 1.75, 1.45, 14, 4, 0.36, ribs=7)
    # the outside of the court
    for a, x, z, L in ((90, OX, (HZ1 + CZ1) / 2, CZ1 - HZ1), (-90, -OX, (HZ1 + CZ1) / 2, CZ1 - HZ1), (0, 0, CZ1, 2 * OX)):
        with at(a, x, z):
            us = [k * d for k in (-1, 1) for d in (6.4, 11.2, 16.0, 20.8, 25.0) if d < L / 2 - 1.4]
            A.wall("marmol", -L / 2, L / 2, FOUND, 6.2, ALAB, 0, [O.low_window(u, 1.6, 4.4, 1.6, tymp=False, c=ALAB) for u in us], 4)
            A.wall("marmol", -L / 2, L / 2, 6.2, 9.6, ALAB, 0, [O.window(u, 6.7, 8.4, 1.1, c=ALAB) for u in us], 4)
            A.cornice("marmol", -L / 2 - 0.35, L / 2 + 0.35, 9.3, 0.75, 0.45, ALAB * 1.04, 0, ends=True)
            bx("marmol", -L / 2 - 0.2, L / 2 + 0.2, -0.6, 0.8, 0, 0.22, ALAB * 0.93, "ZY")
            strips(L, 0.8, 9.3, [(p + q) / 2 for p, q in zip(sorted(us), sorted(us)[1:]) if q - p < 6], wd=0.7)
            if a:
                bx("marmol", -3.6, 3.6, FOUND, 11.0, 0, 0.9, ALAB, "xXY")
                with at(0, 0, 0.9):
                    o = op(0, 3.4, 0.0, 7.0, 1.7)
                    A.wall("marmol", -3.6, 3.6, FOUND, 11.0, ALAB, 0, [o], 6); A.recess("marmol", o, 0.8, ALAB * 0.9, WOODC, 0, pane=True, pmat="madera", n=6); A.band("marmol", o, 0.4, ALAB * 1.05, 0.1, n=6)
                    A.cornice("marmol", -3.9, 3.9, 10.5, 0.8, 0.5, ALAB * 1.04, 0, ends=True)
                for k in range(3):
                    bx("marmol", -3.0 - 0.4 * k, 3.0 + 0.4 * k, -2, -0.16 * k, 0.9, 1.7 + 0.45 * k, ALAB_D, "xXZY")


def fountain():
    """The ablutions fountain: marble arches on eight columns under a wide flaring canopy of carved wood."""
    cx, cz = SADIRVAN
    with at(0, cx, cz):
        for r, y in ((7.4, 0.2), (7.0, 0.4)):
            A.prism("marmol", r, r, -0.3, y, ALAB * 0.95, 8)
        k = 5.0
        L = 2 * k * math.tan(math.pi / 8)
        for i in range(8):
            with at(45 * i, 0, 0):
                with at(0, 0, k):
                    O.arcade(L, 1, 0.4, 3.9, 5.6, 6.6, 0.5, c=ALAB, r=0.26, cols=[ALAB * 1.02], ends=(True, False), vs=11, cor=0.3)
                a = math.radians(22.5)
                P = lambda r, y, s: (s * r * math.tan(a), y, r)                          # noqa: E731
                for r0, y0, r1, y1, c in ((k + 0.1, 6.6, 6.0, 7.1, 1.0), (6.0, 7.1, 7.4, 8.3, 0.75), (7.4, 8.3, 8.1, 9.3, 1.05)):
                    add("madera", [P(r0, y0, -1), P(r0, y0, 1), P(r1, y1, 1), P(r1, y1, -1)], WOODC * c, (0, -0.6, 1))
                add("madera", [P(8.1, 9.3, -1), P(8.1, 9.3, 1), P(8.25, 9.9, 1), P(8.25, 9.9, -1)], WOODC * 1.25, (0, 0, 1))
                add("lead", [P(8.25, 9.9, -1), P(8.25, 9.9, 1), P(3.1, 10.7, 1), P(3.1, 10.7, -1)], LEAD_D, (0, 1, 0))
                for j in range(9):                                                         # the carved brackets and the fringe
                    t = -0.92 + 1.84 * j / 8
                    A.limb("madera", (t * 5.3 * math.tan(a), 6.75, 5.35), (t * 8.0 * math.tan(a), 9.1, 7.95), 0.09, 0.14, WOODC * 1.5, 4)
                    bx("madera", t * 3.3 - 0.13, t * 3.3 + 0.13, 8.95, 9.35, 8.02, 8.2, WOODC * 1.6, "ZxXy")
                A.ring("madera", 0, 7.7, 0.35, 0.62, WOODC * 1.9, 6.78, 12)
            with at(45 * i, 0, 0):                                                          # the basin inside, carved panels and taps
                l = 2.5 * math.tan(a)
                A.rect("marmol", -l, l, 0.4, 4.2, ALAB * 0.95, 2.5); A.band("marmol", op(0, 1.1, 1.3, 3.3, 0.5), 0.14, ALAB * 1.05, 2.56, n=4)
                bx("marmol", -0.7, 0.7, 0.4, 1.0, 2.5, 3.1, ALAB, "xXZY")
        O.dome(0, 0, 4.2, 2.6, 1.9, 16, 5, 0, c=ALAB)
        A.prism("madera", 3.1, 3.0, 10.5, 11.3, WOODC * 1.2, 8)
        O.dome(0, 0, 11.3, 2.9, 2.2, 24, 6, 0.5, ribs=12)


def clock_tower():
    cx, cz = CLOCK
    y0 = 9.4
    with at(0, cx, cz):
        bx("marmol", -3.9, 3.9, y0 - 0.2, 13.8, -2.7, 2.7, ALAB)
        for a in range(4):
            with at(90 * a):
                w, h = (2.7, 3.9) if a % 2 == 0 else (3.9, 2.7)
                A.cornice("marmol", -h - 0.3, h + 0.3, 13.3, 0.7, 0.4, ALAB * 1.04, w, ends=True)
                A.flat("glass", A.shape(op(0, 1.5, 10.3, 12.6, 0.75)), O.GLASS, w + 0.04); A.band("marmol", op(0, 1.5, 10.3, 12.6, 0.75), 0.25, ALAB * 1.05, w + 0.1)
        y = 14.0
        A.prism("hierro", 2.15, 1.95, y, 21.0, IRONC * 0.55, 8)
        r = lambda yy: 2.3 - 0.03 * (yy - y)                                             # noqa: E731
        for i in range(8):
            with at(45 * i):
                l = 2.2 * math.tan(math.pi / 8)
                for s in (-1, 1):
                    A.limb("hierro", (s * l, y, 2.25), (s * l * 0.94, 21.0, 2.06), 0.13, 0.11, IRONC * 1.15, 4)
                for lo, hi in ((14.3, 16.6), (19.9, 20.9)) if i % 2 == 0 else ((14.3, 16.6), (17.0, 20.6)):
                    A.band("hierro", op(0, 1.1, lo, hi, 0.5), 0.12, IRONC * 1.3, r(lo) - 0.02, foot=True, n=4)
                    for q in (-0.28, 0, 0.28):
                        A.bar("hierro", (q, lo), (q, hi - 0.3), 0.05, IRONC * 1.25, r(lo) - 0.03)
                bx("hierro", -l, l, 16.7, 16.95, 1.9, 2.36, IRONC * 1.2, "ZYy")
                if i % 2 == 0:
                    A.disc("plaster", 0, 18.5, 0.78, (0.93, 0.91, 0.84), 2.24, 20); A.ring("hierro", 0, 18.5, 0.78, 0.98, IRONC * 1.3, 2.28, 20)
                    A.bar("hierro", (0, 18.5), (0.3, 18.85), 0.07, (0.05, 0.05, 0.05), 2.27); A.bar("hierro", (0, 18.5), (-0.1, 19.1), 0.05, (0.05, 0.05, 0.05), 2.27)
                with at(0, 0, 0):                                                            # gallery and belvedere
                    m = 2.95 * math.tan(math.pi / 8)
                    add("hierro", [(-l, 20.9, 2.0), (l, 20.9, 2.0), (m, 21.5, 2.95), (-m, 21.5, 2.95)], IRONC, (0, -1, 1))
                    bx("hierro", -m, m, 22.4, 22.52, 2.85, 2.97, IRONC * 1.2); bx("hierro", -m, m, 21.45, 21.6, 2.7, 2.97, IRONC * 1.1, "ZY")
                    for q in np.linspace(-m, m, 6):
                        bx("hierro", q - 0.03, q + 0.03, 21.5, 22.4, 2.88, 2.94, IRONC * 1.2, "xXzZ")
                    n = 1.75 * math.tan(math.pi / 8)
                    A.limb("hierro", (n, 21.5, 1.75), (n, 25.0, 1.75), 0.1, 0.1, IRONC * 1.2, 5)
                    A.slab("hierro", [(-n, 25.0), (-n, 24.1)] + [(-n * math.cos(t), 24.1 + 0.55 * math.sin(t)) for t in np.linspace(0.2, math.pi - 0.2, 6)] + [(n, 24.1), (n, 25.0)], 1.66, 1.8, IRONC * 1.15)
        A.prism("hierro", 2.9, 2.9, 21.3, 21.5, IRONC * 0.9, 8)
        A.prism("hierro", 2.25, 2.25, 25.0, 25.3, IRONC * 1.2, 8)
        A.lat("hierro", [(2.0, 25.3), (2.1, 25.9), (1.7, 26.7), (0.9, 27.3), (0.35, 27.8), (0.12, 28.6)], IRONC * 1.1, 8)
        O.alem(0, 28.5, 0, 0.4)


# ── The Citadel around it ────────────────────────────────────────────────────
def ablaq_y(x, z):
    return np.minimum(-3.0, TERRAIN(x, z) + 3.0)


def skirt(mat, ring, top, bot, c):
    for a, b, l in A.sides(subdivide(ring, 9.0)):
        m = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        n = (-(b[1] - a[1]) / l, (b[0] - a[0]) / l)
        if inside([m[0] + n[0] * 0.3], [m[1] + n[1] * 0.3], ring)[0]:
            n = (-n[0], -n[1])
        add(mat, [(a[0], bot(*a), a[1]), (b[0], bot(*b), b[1]), (b[0], top(*b), b[1]), (a[0], top(*a), a[1])], np.array(c) * RQ.uniform(0.94, 1.04), (n[0], 0, n[1]))


def parapet(pts, y, h=1.0, t=0.6, c=(0.74, 0.62, 0.45)):
    for a, b in zip(pts, pts[1:]):
        l = math.dist(a, b)
        with A.side(a, b):
            bx("sillares", -l / 2 - t / 2, l / 2 + t / 2, y - 0.3, y + h, -t / 2, t / 2, c)
            bx("piedra", -l / 2 - t / 2 - 0.05, l / 2 + t / 2 + 0.05, y + h, y + h + 0.14, -t / 2 - 0.08, t / 2 + 0.08, TRIM)


def shrub(x, z, y, r, seed):
    q = np.random.default_rng(seed)
    c = np.array((0.16, 0.27, 0.10)) * q.uniform(0.85, 1.35)
    A.ball("jardin", x, y + r * 0.7, z, r, c, 8, (1, 0.9, 1))


def terraces():
    deck("losas", K.ccw(UPPER), -0.16, (0.76, 0.69, 0.57))
    skirt("sillares", UPPER, lambda x, z: -0.16, lambda x, z: min(g(x, z), 0.0) - 4.0, WALLC)
    deck("suelo", K.ccw(LOWER), LOWER_Y, (0.72, 0.63, 0.50))
    skirt("sillares", LOWER, lambda x, z: LOWER_Y, lambda x, z: min(g(x, z), LOWER_Y) - 4.0, WALLC)
    parapet([(-36.2, -40), (-36.2, 86.5), (-28.2, 86.5), (-28.2, 81.5)], -0.16)
    parapet([(27.9, 79.5), (27.9, 56.2), (74.0, 30.5)], -0.16)
    for i, P in enumerate(GRASS):
        P = K.ccw([tuple(map(float, p)) for p in P])
        deck("jardin", P, LOWER_Y + 0.14, (0.27, 0.38, 0.15))
        for a, b, l in A.sides(P):
            with A.side(a, b):
                bx("piedra", -l / 2, l / 2, LOWER_Y - 0.1, LOWER_Y + 0.26, -0.1, 0.1, TRIM * 0.95, "ZzY")
        for k in range(26):
            p = np.array(P); q = p.min(0) + RQ.random(2) * np.ptp(p, 0)
            if inside([q[0]], [q[1]], P)[0]:
                shrub(q[0], q[1], LOWER_Y + 0.1, RQ.uniform(0.4, 0.9), i * 40 + k)
    # the garden in front of the qibla: beds with clipped bushes and flowers, as in the photographs
    for x0, x1, z0, z1 in ((-30, -14, -38.5, -33.5), (-11, 9, -38.8, -35.0), (13, 33, -38.5, -32), (38, 56, -37, -24), (40, 58, -14, -2), (42, 60, 4, 16)):
        bx("piedra", x0 - 0.2, x1 + 0.2, -0.4, 0.06, z0 - 0.2, z1 + 0.2, TRIM * 0.95, "xXzZY"); bx("jardin", x0, x1, 0.0, 0.18, z0, z1, (0.27, 0.37, 0.14), "Y")
        for k in range(int((x1 - x0) * (z1 - z0) / 7)):
            x, z = RQ.uniform(x0 + 0.5, x1 - 0.5), RQ.uniform(z0 + 0.5, z1 - 0.5)
            if k % 3 == 0:
                A.ball("jardin", x, 0.35, z, 0.42, [(0.75, 0.42, 0.10), (0.70, 0.20, 0.22), (0.80, 0.66, 0.16)][k % 9 // 3], 6, (1, 0.7, 1))
            else:
                shrub(x, z, 0.15, RQ.uniform(0.5, 1.05), 900 + k)
    for i, (x, z) in enumerate(((44, 12), (45, -11), (52, -30), (54, -6), (30, -35), (48, 8), (-26, -36), (-32, -8), (-32, 40), (-50, 30), (-66, 66), (-80, 20), (108, -30), (-60, 40), (-47, 66), (88, -36), (-76, 62), (-88, 46))):
        E.palm(x, z, -0.2 if inside([x], [z], UPPER)[0] else LOWER_Y, RQ.uniform(8, 13), i)
    for i, (x, z) in enumerate(((-45, 20), (-62, 30), (-80, 58), (-70, 60), (-45, 62), (-84, 15), (20, -36), (-20, -36))):
        A.leafy(x, z, -0.2 if inside([x], [z], UPPER)[0] else LOWER_Y, RQ.uniform(5, 8), RQ.uniform(2.0, 3.0), (0.20, 0.31, 0.12), i, 16)
    # the lion fountain
    with at(0, *LION_FOUNTAIN):
        A.prism("marmol", 4.7, 4.5, -0.3, 1.0, ALAB, 16, caps="")
        A.prism("water", 4.2, 4.2, 0, 0.7, (0.30, 0.44, 0.48), 16); A.lat("marmol", [(4.15, 0.6), (4.15, 1.05), (4.7, 1.05)], ALAB, 16)
        A.lat("marmol", [(1.1, 0.5), (0.5, 1.2), (0.45, 2.0), (1.7, 2.5), (1.8, 2.7), (0.4, 2.6), (0.3, 3.4), (0.0, 3.7)], ALAB, 12)
        for k in range(4):
            with at(45 + 90 * k, 0, 0):
                with at(0, 0, 4.4):
                    bx("marmol", -0.6, 0.6, 0.9, 1.15, -1.2, 0.9, ALAB)
                    A.skin("marmol", [(0, 1.45, -1.0), (0, 1.6, -0.2), (0, 1.75, 0.35), (0, 2.1, 0.65)], [0.3, 0.38, 0.45, 0.4], ALAB * 0.97, 7)
                    A.ball("marmol", 0, 2.3, 0.85, 0.34, ALAB, 7)
                    for s in (-1, 1):
                        bx("marmol", s * 0.3 - 0.11, s * 0.3 + 0.11, 1.1, 1.6, 0.3, 0.95, ALAB * 0.95)
    for _ in range(46):
        k = int(RQ.integers(4))
        x, z = [(RQ.uniform(-15, 15), RQ.uniform(33, 72)), (RQ.uniform(34, 38), RQ.uniform(-30, 28)), (88 + RQ.normal(0, 4), -6 + RQ.normal(0, 4)), (RQ.uniform(60, 85), RQ.uniform(-30, 5))][k]
        if math.hypot(x - SADIRVAN[0], z - SADIRVAN[1]) > 8:
            O.visitor(x, 0.0 if k == 0 else -0.16, z, RQ)


def ablaq():
    """The roofless rooms of the Ablaq palace on the slope."""
    G = E.Desert(ablaq_y, (-100.0, 140.0, 20.0, 160.0), 5.0)
    G.sheet("suelo", ABLAQ, (0.74, 0.63, 0.47), seed=3, var=0.14, freq=0.06)
    skirt("sillares", ABLAQ, lambda x, z: float(ablaq_y(x, z)) + 0.02, lambda x, z: min(g(x, z), -3.0) - 8.0, WALLC)
    # rooms: a plan turned to follow the slope
    a = math.radians(-31)
    d, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    at2 = lambda u, v: (30 + d[0] * u + n[0] * v, 100 + d[1] * u + n[1] * v)               # noqa: E731
    ok = lambda p: all(inside([p[0] + e], [p[1] + f], ABLAQ)[0] for e, f in ((3, 0), (-3, 0), (0, 3), (0, -3)))   # noqa: E731
    U, V = [-118 + 11 * i for i in range(22)], [-60 + 9 * i for i in range(14)]
    k = 0
    for i, u in enumerate(U):
        for j, v in enumerate(V):
            for q in ((u + 11, v), (u, v + 9)):
                p0, p1 = at2(u, v), at2(*q)
                k += 1
                if ok(p0) and ok(p1) and RQ.random() < 0.72:
                    E.ruin("sillares", [p0, p1], 1.1, G.y, 0.8, 3.4, (0.72, 0.60, 0.43), k, seg=4, gap=0.08, found=1.5)


def citadel_wall():
    """The curtain wall above the cliff with its merlons and round towers (way 1475401194)."""
    P = subdivide(WALL, 9.0, closed=False)
    c, t = np.array(WALLC) * 1.04, 1.3
    N, tops, bots = [], [], []
    for i, (x, z) in enumerate(P):
        a, b = np.array(P[max(i - 1, 0)]), np.array(P[min(i + 1, len(P) - 1)])
        d = (b - a) / (np.linalg.norm(b - a) or 1)
        n = np.array([d[1], -d[0]])
        home = lambda q: bool(inside([q[0]], [q[1]], UPPER)[0] or inside([q[0]], [q[1]], ABLAQ)[0])      # noqa: E731
        p = np.array([x, z])
        if (home(p - n * 6) and not home(p + n * 6)) or (not home(p + n * 6) and not home(p - n * 6) and np.dot(n, -p) < 0):
            n = -n
        up = inside([x + n[0] * 3], [z + n[1] * 3], UPPER)[0]
        lin = 0.0 if up else min(-3.0, g(x, z) + 4.0) if inside([x + n[0] * 3], [z + n[1] * 3], ABLAQ)[0] else g(*(p + n * 8))
        N.append(-n); tops.append(lin + (1.3 if up else 6.5)); bots.append(max(min(g(*(p - n * 10)), lin) - 3.0, -58))
    for i in range(len(P) - 1):
        p, q = np.array(P[i]), np.array(P[i + 1])
        o0, o1, i0, i1 = p + N[i] * t, q + N[i + 1] * t, p - N[i] * t, q - N[i + 1] * t
        m = (N[i] + N[i + 1]) / 2
        k = c * RQ.uniform(0.92, 1.05)
        add("sillares", [(o0[0], bots[i], o0[1]), (o1[0], bots[i + 1], o1[1]), (o1[0], tops[i + 1], o1[1]), (o0[0], tops[i], o0[1])], k, (m[0], 0, m[1]))
        add("sillares", [(i0[0], bots[i], i0[1]), (i1[0], bots[i + 1], i1[1]), (i1[0], tops[i + 1], i1[1]), (i0[0], tops[i], i0[1])], k * 0.95, (-m[0], 0, -m[1]))
        add("losas", [(o0[0], tops[i], o0[1]), (o1[0], tops[i + 1], o1[1]), (i1[0], tops[i + 1], i1[1]), (i0[0], tops[i], i0[1])], k, (0, 1, 0))
        l = math.dist(o0, o1)
        for j in range(int(l / 2.2)):
            s = (j + 0.5) * 2.2 / l
            e = o0 + (o1 - o0) * s - m * 0.35
            y = tops[i] + (tops[i + 1] - tops[i]) * s
            with at(math.degrees(math.atan2(m[0], m[1])), e[0], e[1], y):
                bx("sillares", -0.65, 0.65, -0.3, 0.75, -0.35, 0.35, k); bx("sillares", -0.35, 0.35, 0.75, 1.25, -0.35, 0.35, k)
    for x, z, r in TOWERS:
        up = inside([x], [z], UPPER)[0]
        y1, y0 = (3.0 if up else g(x, z) + 10.0), max(g(x, z) - 14.0, -58)
        A.prism("sillares", r + 0.5, r, y0, y1 - 1.0, c, 18, x, z, caps=""); A.prism("piedra", r + 0.25, r + 0.25, y1 - 1.0, y1 - 0.6, TRIM, 18, x, z); A.prism("sillares", r, r, y1 - 0.6, y1, c, 18, x, z)
        for k in range(10):
            with O.facet(x, z, 36 * k, r - 0.35):
                bx("sillares", -0.55, 0.55, y1, y1 + 0.8, -0.35, 0.35, c); bx("sillares", -0.3, 0.3, y1 + 0.8, y1 + 1.3, -0.35, 0.35, c)
            if k % 2:
                with O.facet(x, z, 36 * k, r):
                    bx("glass", -0.12, 0.12, y1 - 4.5, y1 - 3.2, 0.02, 0.1, DARKC, "Z")


DARKC = (0.06, 0.05, 0.05)


def main():
    hall(); porticos(); domes(); minarets(); courtyard(); fountain(); clock_tower()
    terraces(); ablaq(); citadel_wall()
    A.save(QID, FOOTPRINT, vary=0.1, freq=0.05, join={"plaster": "piedra"})


if __name__ == "__main__":
    main()
