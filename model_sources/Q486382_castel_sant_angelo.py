"""
Castel Sant'Angelo (Q486382), Rome — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Mausoleum of Hadrian (AD 134–139, architect Demetrianus), turned into a papal fortress over
the Middle Ages and the Renaissance (Nicholas V, Alexander VI with Antonio da Sangallo the Elder, Paul III), the
pentagonal bastioned enceinte begun under Paul IV and finished by Francesco Laparelli (1560s), the bronze
Archangel Michael by Peter Anton von Verschaffelt (1753) on top. In front, the Ponte Sant'Angelo (Pons Aelius,
AD 134; the two end arches rebuilt in 1892–1894) with Bernini's angels (1667–1669) and Saints Peter and Paul
(1534) on its parapets. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 8035487 (the castle: square curtain and its four bastions, 125.8 × 121.3 m, long axis at
  85.5°, so the front towards the bridge faces 175.5°) and its building:part pieces with their heights: the drum
  (Ø 67 m, a ring wall to 25 m and the corbelled gallery 25–31 m, coping to 32 m, the inner disc at 22 m), the
  buildings on the drum (wings to 28–31 m with tiled roofs), the spine of the papal apartments (north block to
  36–37 m, middle block to 42 m, the Terrazza dell'Angelo at 41 m with its parapet and merlons to 43 m, the front
  block with the Loggia of Julius II to 35–37 m), the curtain walls to 15–16 m, the back bastions to 16–18 m, the
  front-left bastion to 16 m, the front-right one to 10–12.5 m with its round tower to 21–25 m, the buildings in the
  courtyard (10–22 m).
- OSM way 128817395 (the pentagonal bastioned enceinte, castle_wall), 317486711 and 1547803491–504 (the outer
  retaining walls of the moat), 113038199 (Parco Adriano), 1288173xx (its wooded strips).
- OSM way 134399943 (Ponte Sant'Angelo, man_made=bridge): 9.7 m wide between the embankment walls at z 64.5 and
  190.5 (126 m), the four piers with their pointed cutwaters upstream (east) and their rectangular platforms
  downstream (west); multipolygon 5071 (the Tiber), ways 479293817/818, 128573112, 1446718830 (the embankment walls,
  «muraglioni»), 128573115/116/119/124 (the mud banks at their foot); relation 12043626 (Passetto di Borgo).
- Heights not mapped (±10 %), from photos on Commons scaled by the OSM widths: the keep's terrace at 43 m with merlons
  to 45.8 m, the Archangel 4.7 m tall on a 4.5 m pedestal (top at 52.5 m; the view from the dome of St Peter's gives it), the bridge deck about 12 m over the low river, the angels about 3 m on 2.3 m pedestals,
  the Passetto about 12 m to its walkway, the pentagonal walls about 8 m over the floor of the moat.

Axes (docs/MODEL_SPEC.md): +Y up, the front (towards the bridge and the Tiber) faces +Z (175.5°, south), +X to the
east (85.5°); origin on the ground at the centre of the drum; y = 0 is the ground of the park round the castle.

    python model_sources/Q486382_castel_sant_angelo.py   -> models/Q486382/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, quad, extrude, cap, walls, offset, triangulate,  # noqa: E402
                     crumple, noise3, fbm, ring_area, write_glb)

rng = np.random.default_rng(139)

# ── Colours ──────────────────────────────────────────────────────────────────
BRICK = np.array((0.70, 0.50, 0.37))       # the Renaissance brick of the curtain and the bastions
BRICK_D = np.array((0.60, 0.42, 0.31))
DRUM_B = np.array((0.79, 0.65, 0.48))      # the smooth band of the drum (travertine and brick)
DRUM_P = np.array((0.80, 0.61, 0.44))      # the parapet of the gallery
ROAD = np.array((0.45, 0.44, 0.42))
TUFA = np.array((0.55, 0.50, 0.43))        # the stripped Roman core of the drum
TRAV = np.array((0.86, 0.83, 0.75))        # travertine bands, coping, cornices
OCHRE = np.array((0.80, 0.60, 0.42))       # the rendered walls of the papal apartments
PINK = np.array((0.82, 0.64, 0.55))
ROOF = np.array((0.62, 0.33, 0.22))        # roof tiles
DARK = np.array((0.16, 0.14, 0.13))        # openings
BRONZE = np.array((0.24, 0.31, 0.27))
MARBLE = np.array((0.92, 0.90, 0.85))
BRIDGE_C = np.array((0.84, 0.81, 0.73))    # the travertine of the bridge
EMBANK = np.array((0.66, 0.63, 0.56))      # the muraglioni of the Tiber (1876–1926)
EMBANK_D = np.array((0.40, 0.39, 0.35))    # their wet, dark foot
QUAY = np.array((0.60, 0.57, 0.48))
MUD = np.array((0.47, 0.47, 0.37))
WATER = np.array((0.27, 0.36, 0.30))       # the green Tiber
GRASS = np.array((0.38, 0.48, 0.24))
GRASS_D = np.array((0.31, 0.41, 0.21))
GRAVEL = np.array((0.78, 0.72, 0.60))
WALL_P = np.array((0.60, 0.50, 0.41))      # the pentagonal enceinte (brick and tufa)

FOUND = -3.0          # foundations of the castle
MOAT = -7.0           # floor of the moat outside the pentagonal walls
BASE = 21.5          # height above sea level of y = 0 in the game's terrain (at ground_at)
W = 10.4 - BASE      # the Tiber (y): the river in the game's terrain is at about 10.4 m above sea level
QUAY_Y = W + 2.0      # the quays and mud banks at the foot of the embankment walls
STREET = 0.0          # the Lungotevere on both banks


def col(c, k=1.0, j=0.015):
    return tuple(np.clip(np.asarray(c) * k * (1 + rng.normal(0, j)), 0, 1))


def tint(m, c, seed, amp=0.10, freq=0.25):
    n = fbm(m.v, freq, seed, 3)
    m.c = np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ngon(cx, cz, r, n=24, a0=0.0):
    return [(cx + r * math.cos(a0 + a), cz + r * math.sin(a0 + a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def ccw(P):
    P = [tuple(p) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def closed(P):
    P = ccw(P)
    return P + [P[0]]


def inside(p, P):
    x, z = p
    c = False
    n = len(P)
    for i in range(n):
        (x1, z1), (x2, z2) = P[i], P[(i + 1) % n]
        if (z1 > z) != (z2 > z) and x < x1 + (z - z1) * (x2 - x1) / (z2 - z1):
            c = not c
    return c


def clip_x(pts, x0, x1):
    """A polyline running along x, cut (and interpolated) to x0..x1."""
    xs = [p[0] for p in pts]; zs = [p[1] for p in pts]
    inner = [p for p in pts if x0 < p[0] < x1]
    return [(x0, float(np.interp(x0, xs, zs)))] + inner + [(x1, float(np.interp(x1, xs, zs)))]


# ── Plans from OpenStreetMap, in model metres (x east, z south) ─────────────
CASTLE = [(-33.6, 43.2), (29.7, 45.8), (32.3, 55.4), (38.5, 57.2), (45.9, 56.3), (50.9, 50.5), (51.5, 42.2), (48.4, 36.3),
          (41.6, 33.9), (43.3, -28.2), (58.9, -30.2), (63.6, -39.7), (63.2, -51.9), (55.5, -60.5), (44.0, -64.2),
          (34.0, -59.3), (29.6, -43.3), (-29.0, -45.5), (-33.0, -60.1), (-43.0, -64.2), (-54.3, -62.3), (-61.0, -56.5),
          (-61.9, -45.4), (-57.5, -34.8), (-44.0, -30.3), (-45.1, 29.4), (-56.7, 32.5), (-59.7, 39.8), (-57.5, 48.2),
          (-52.7, 52.9), (-45.1, 55.4), (-37.4, 52.8)]
SQ = [(-43.7, -46.0), (43.7, -42.8), (41.3, 46.3), (-45.3, 42.7)]            # the square curtain (outer face)
BAST_BL = [(-43.0, -30.3), (-29.0, -45.5), (-33.0, -60.1), (-43.0, -64.2), (-54.3, -62.3), (-61.0, -56.5),
           (-61.9, -45.4), (-57.5, -34.8)]
BAST_BR = [(43.3, -28.2), (29.6, -43.3), (34.0, -59.3), (44.0, -64.2), (55.5, -60.5), (63.2, -51.9), (63.6, -39.7),
           (58.9, -30.2)]
BAST_FL = [(-45.1, 29.4), (-33.6, 43.2), (-37.4, 52.8), (-45.1, 55.4), (-52.7, 52.9), (-57.5, 48.2), (-59.7, 39.8),
           (-56.7, 32.5)]
BAST_FR = [(29.7, 45.8), (32.3, 55.4), (38.5, 57.2), (45.9, 56.3), (50.9, 50.5), (51.5, 42.2), (48.4, 36.3), (41.6, 33.9),
           (41.4, 41.1), (37.7, 46.1)]
TOWER_FR = (42.1, 45.4)
# buildings in the courtyard between the curtain and the drum: (plan, height, roof)
COURT = [
    ([(-43.8, -39.5), (-44.2, -20.5), (-36.7, -20.4), (-31.2, -31.1), (-28.3, -34.2), (-15.5, -39.5), (-16.5, -45.0),
      (-38.7, -45.8)], 20.0, "roof"),
    ([(14.4, -41.9), (14.1, -33.5), (41.2, -32.7), (41.5, -41.1)], 22.0, "roof"),
    ([(14.4, -41.9), (8.9, -42.1), (8.8, -37.3), (14.2, -37.1)], 18.0, "roof"),
    ([(-41.6, 11.0), (-38.5, 11.1), (-32.7, 25.8), (-27.5, 30.5), (-16.6, 37.9), (-13.3, 38.3), (-13.3, 40.3),
      (-42.5, 38.9)], 10.0, "flat"),
    ([(38.5, 23.1), (34.7, 21.6), (25.6, 31.2), (21.2, 34.6), (8.8, 36.8), (8.6, 40.3), (21.9, 40.7), (36.1, 41.1),
      (36.2, 38.5), (38.0, 38.5)], 10.0, "flat"),
    ([(27.3, 30.0), (33.4, 23.5), (39.9, 27.2), (37.0, 33.9)], 20.0, "roof"),
    ([(21.9, 41.0), (22.0, 36.1), (26.9, 35.1), (37.7, 35.6), (37.6, 41.5)], 20.0, "roof"),
    ([(-42.3, 33.7), (-42.5, 38.9), (-35.7, 39.2), (-35.5, 34.0)], 20.0, "roof"),
]
# buildings on the drum (on its inner disc at 22 m): (plan, height, roof)
DRUM_TOP = [
    ([(-19.8, 17.2), (-23.2, 16.7), (-26.7, 10.2), (-27.7, 7.3), (-28.4, 3.0), (-28.1, -5.7), (-25.1, -13.3), (-21.9, -18.2),
      (-18.7, -21.5), (-14.2, -24.4), (-10.9, -25.9), (-11.2, -14.6), (-16.7, -14.8)], 31.0, "roof"),
    ([(14.8, -29.0), (13.1, -25.3), (13.0, -17.2), (15.1, -17.1), (17.1, -15.1), (20.5, -10.4), (22.3, -5.4), (23.0, -1.7),
      (22.8, 2.8), (20.8, 9.9), (18.6, 13.6), (13.8, 18.5), (13.6, 24.1), (13.5, 29.7), (17.8, 27.4), (21.4, 24.7),
      (26.0, 19.7), (29.0, 15.1), (31.1, 9.8), (32.4, 4.0), (32.6, -1.9), (31.7, -7.5), (29.9, -13.0), (27.3, -17.8),
      (23.7, -22.3), (19.4, -26.1)], 31.0, "roof"),
    ([(-10.9, -25.4), (-11.2, -14.6), (-7.8, -14.5), (-7.5, -25.3)], 28.0, "flat"),
    ([(-20.2, 20.8), (-18.9, 8.7), (-16.0, 9.0), (-17.2, 21.1)], 28.0, "flat"),
    ([(13.7, 12.5), (13.6, 24.1), (14.6, 23.3), (14.8, 12.5)], 26.0, "flat"),
    ([(9.3, -28.0), (13.1, -25.3), (14.8, -29.0), (10.1, -30.8)], 28.0, "flat"),
    ([(8.6, 9.8), (20.6, 10.2), (19.2, 12.6), (14.8, 12.5), (8.5, 12.4)], 28.0, "flat"),
    ([(-8.6, 19.0), (-16.9, 17.5), (-17.3, 21.8), (-16.9, 22.3), (-11.9, 25.4), (-8.8, 26.3)], 28.5, "flat"),
    ([(13.6, 24.1), (8.3, 24.0), (8.2, 30.5), (10.2, 29.9), (13.5, 28.5)], 28.0, "flat"),
]
N_BLOCK = [(-8.5, -32.2), (-7.4, -28.4), (-7.6, -20.8), (9.1, -20.4), (9.3, -28.0), (10.1, -30.8), (10.5, -31.8), (5.9, -32.9),
           (0.4, -33.4), (-5.3, -33.0)]
MID_BLOCK = [(-7.9, -8.9), (8.9, -8.4), (9.1, -20.4), (-7.6, -20.8)]
CORE = [(-8.4, -9.2), (9.2, -8.7), (9.0, 8.2), (-8.6, 7.9)]
FRONT_BLOCK = [(8.6, 7.9), (-8.3, 7.6), (-8.8, 27.1), (-4.4, 28.3), (0.6, 28.7), (2.9, 28.7), (8.2, 27.6)]
LOGGIA = [(8.2, 27.6), (2.9, 28.7), (-4.4, 28.3), (-8.8, 27.1), (-8.9, 32.1), (-6.9, 32.8), (-0.9, 33.5), (5.4, 33.1), (8.2, 32.5)]
ENTRANCE = [(-7.0, 31.8), (-7.2, 36.5), (5.8, 37.0), (6.1, 32.1)]

# the pentagonal enceinte (outer face of its walls), from its east end on the river side round to its west end
PENTA = [(126.9, 35.7), (130.0, 26.5), (129.9, 23.0), (128.9, 20.0), (126.8, 17.8), (122.9, 16.7), (118.8, 17.6), (115.7, 21.7),
         (112.4, 29.8), (105.5, 27.2), (135.9, -70.4), (142.0, -68.1), (140.1, -54.3), (142.0, -51.6), (146.9, -50.4),
         (152.3, -52.4), (161.1, -70.8), (186.0, -118.1), (122.5, -141.2), (119.0, -141.5), (116.1, -140.3), (115.0, -137.2),
         (115.8, -133.5), (122.2, -127.6), (117.0, -120.7), (28.3, -185.0), (33.4, -191.3), (43.3, -185.9), (45.7, -185.9),
         (48.0, -187.2), (49.5, -189.6), (49.7, -192.4), (5.5, -245.6), (-37.1, -195.0), (-37.9, -192.6), (-37.5, -190.3),
         (-36.8, -188.7), (-34.1, -186.7), (-32.3, -186.5), (-21.4, -192.5), (-15.0, -185.1), (-112.9, -115.1),
         (-118.3, -121.5), (-107.6, -129.2), (-105.9, -131.8), (-106.1, -134.7), (-107.5, -136.7), (-110.0, -137.9),
         (-113.2, -137.4), (-173.8, -111.3), (-145.9, -52.7), (-143.7, -51.4), (-141.3, -51.3), (-138.8, -52.6),
         (-137.5, -56.4), (-138.8, -68.1), (-131.0, -69.8), (-104.4, 34.4), (-114.8, 36.6), (-118.5, 26.7), (-121.5, 24.8),
         (-125.2, 25.0), (-127.6, 26.4), (-128.5, 27.7), (-129.3, 30.1), (-129.2, 35.6), (-130.0, 39.2), (-132.3, 42.3)]
# the outer retaining wall of the moat (counterscarp), from the west round to the east
COUNTER = [(-153.5, 25.1), (-159.0, 20.6), (-154.3, -47.1), (-154.7, -55.0), (-156.1, -60.7), (-158.8, -68.0), (-181.9, -114.9),
           (-73.7, -165.3), (6.7, -262.1), (84.8, -167.3), (199.5, -121.8), (145.7, -17.1), (144.2, -11.5), (141.5, 34.2)]
# the park in front of the castle, from the west end of the enceinte to its east end
PARK_FRONT = [(-132.3, 42.3), (-118.6, 52.5), (-108.8, 53.0), (-68.3, 48.4), (-60.0, 56.0), (54.0, 58.5), (62.4, 45.7),
              (65.7, 42.3), (69.6, 27.2), (112.5, 37.9)]
# the wooded strips of the park (landuse=forest)
WOODS = [
    [(-99.0, -76.2), (-108.9, -80.3), (-110.6, -73.7), (-110.4, -60.8), (-89.5, 23.2), (-81.3, 21.3), (-101.0, -53.0), (-101.9, -65.2)],
    [(133.6, -134.8), (123.8, -138.1), (120.7, -135.3), (121.8, -121.0), (123.8, -116.7), (130.7, -110.1), (136.8, -99.3),
     (137.8, -93.3), (136.6, -79.6), (138.2, -73.8), (154.3, -65.8), (181.3, -117.0)],
    [(-129.0, -64.9), (-120.7, -67.0), (-97.0, 24.9), (-105.4, 27.0)],
    [(-12.5, -174.1), (-18.3, -182.2), (-105.1, -119.9), (-99.3, -111.8)],
    [(21.9, -174.5), (27.5, -182.8), (115.9, -122.8), (110.3, -114.6)],
    [(12.1, -158.5), (17.7, -166.7), (106.1, -106.8), (100.5, -98.5)],
    [(-0.7, -158.7), (-6.7, -166.6), (-92.0, -102.2), (-86.0, -94.3)],
    [(125.1, -73.5), (134.7, -70.6), (106.2, 22.7), (96.6, 19.8)],
    [(108.2, -78.7), (117.7, -75.8), (89.2, 17.5), (79.7, 14.5)],
]
PASSETTO = [(-60.5, -46.4), (-94.2, -47.15), (-166.0, -50.5), (-178.0, -51.6)]

# the Tiber: water edges, embankment walls (x −110…110)
XR = (-110.0, 110.0)
N_WALL = clip_x([(-135.1, 92.2), (-115.0, 82.1), (-94.0, 73.4), (-72.5, 66.6), (-52.7, 63.2), (-10.6, 62.4), (9.0, 63.0),
                 (60.5, 63.6), (198.7, 61.0)], *XR)
N_WATER = clip_x([(-124.5, 101.1), (-100.2, 98.0), (-79.5, 97.7), (-64.4, 91.8), (-38.0, 77.5), (-19.5, 74.8), (-2.8, 78.2),
                  (15.4, 87.3), (24.9, 88.0), (86.5, 82.5), (103.8, 84.3), (243.6, 75.8)], *XR)
S_WATER = clip_x([(-130.0, 212.2), (-110.2, 201.2), (-88.5, 192.7), (-57.0, 186.4), (-36.6, 184.4), (41.1, 184.7),
                  (94.1, 169.5), (183.7, 162.9)], *XR)
S_WALL = clip_x([(-127.0, 217.1), (-115.7, 210.1), (-94.8, 200.6), (-68.6, 193.8), (-43.8, 190.2), (-7.2, 190.3),
                 (2.2, 190.6), (11.8, 190.6), (11.9, 193.4), (112.6, 191.4), (173.5, 185.4)], *XR)

# Ponte Sant'Angelo, along z: centre line x = BX0 + BXK·(z − 64.5), half-width BW
BZ0, BZ1 = 64.5, 190.5
BX0, BXK, BW = -0.55, -0.0147, 4.85
SPANS = [(64.5, 85.0), (93.5, 111.0), (118.5, 137.0), (144.5, 161.5), (169.7, 190.5)]
PIERS = [(85.0, 93.5), (111.0, 118.5), (137.0, 144.5), (161.5, 169.7)]
CUTWATER = [(85.9, 95.0, 11.6), (109.8, 119.3, 11.8), (137.2, 143.9, 10.2), (161.8, 169.9, 9.6)]    # z0, z1, apex v
PLATFORM = [(85.1, 93.1, -15.6), (111.0, 117.8, -12.0), (136.6, 144.9, -12.5), (161.3, 169.6, -14.5)]  # z0, z1, v


def bx(z):
    return BX0 + BXK * (z - BZ0)


def deck(z):
    t = (np.asarray(z, float) - BZ0) / (BZ1 - BZ0)
    return STREET + 0.3 + 0.9 * np.sin(np.clip(t, 0, 1) * math.pi)


def corner_fill(sq_in, r):
    """The corners of the inner square outside the circle of radius r round the drum, as polygons."""
    out = []
    n = len(sq_in)
    for i in range(n):
        c = np.array(sq_in[i]); p = np.array(sq_in[i - 1]); q = np.array(sq_in[(i + 1) % n])

        def hit(a, b):
            d = b - a
            A, Bq, C = d @ d, 2 * a @ d, a @ a - r * r
            disc = Bq * Bq - 4 * A * C
            if disc < 0:
                return None
            t = (-Bq - math.sqrt(disc)) / (2 * A)
            return a + d * t if 0 <= t <= 1 else None
        ha, hb = hit(c, p), hit(c, q)
        if ha is None or hb is None:
            continue
        a0, a1 = math.atan2(ha[1], ha[0]), math.atan2(hb[1], hb[0])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        arc = [(r * math.cos(a0 + da * t), r * math.sin(a0 + da * t)) for t in np.linspace(0, 1, 7)]
        out.append([tuple(ha), tuple(c), tuple(hb)] + arc[::-1][1:-1])
    return out


# ── Building with archkit ────────────────────────────────────────────────────
import archkit as A  # noqa: E402

BR, BL, BD = np.array((0.66, 0.52, 0.405)), np.array((0.74, 0.60, 0.475)), np.array((0.54, 0.42, 0.33))     # the brick: walls, parapets, soot
OCHRE = np.array((0.77, 0.64, 0.50))
CORE_C = np.array((0.68, 0.60, 0.50))      # the stripped concrete of the mausoleum
PLAST = np.array((0.80, 0.73, 0.64))       # weathered plaster of the curtain and of the apartments
ROOF = np.array((0.62, 0.43, 0.33))
LT, HOLE = np.array((0.85, 0.80, 0.72)), np.array((0.10, 0.09, 0.09))
IRONC = np.array((0.13, 0.13, 0.13))
R_ = np.random.default_rng(1753)


def way(mat, pts, prof, c):
    """A profile [(offset, y)] drawn along a polyline (x, z), with mitred corners; + = to the right of the way (seen from above, +x east).
    Drawn from the + side up, over and down again, its faces look outwards."""
    P = np.asarray(pts, float)
    d = np.diff(P, axis=0); d /= np.hypot(*d.T)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    a, b = np.vstack([n[:1], n]), np.vstack([n, n[-1:]])
    m = (a + b) / np.maximum(1 + (a * b).sum(1), 0.35)[:, None]
    for k, ((o0, y0), (o1, y1)) in enumerate(zip(prof, prof[1:])):
        cc = c[k % len(c)] if isinstance(c, list) else c
        for i in range(len(P) - 1):
            q = [P[i] + m[i] * o0, P[i + 1] + m[i + 1] * o0, P[i + 1] + m[i + 1] * o1, P[i] + m[i] * o1]
            A.add(mat, [(q[0][0], y0, q[0][1]), (q[1][0], y0, q[1][1]), (q[2][0], y1, q[2][1]), (q[3][0], y1, q[3][1])], cc, (n[i][0] * (y1 - y0 + 1e-5), o0 - o1, n[i][1] * (y1 - y0 + 1e-5)))


def machi(L, y0, y1, out, c, step=1.5, w=0.0, stone=LT, ends=True):
    """A corbelled gallery: travertine corbels from y0, little round arches between them up to y1, all standing out by out."""
    n = max(1, int(round(L / step))); g = L / n; h = y1 - y0
    ya = y0 + 0.42 * h
    for i in range(n + 1):
        u = -L / 2 + i * g; e = 0.17 * g
        a, b = max(u - e, -L / 2), min(u + e, L / 2)
        A.add("stone", [(a, y0, w + 0.05), (b, y0, w + 0.05), (b, ya, w + out), (a, ya, w + out)], stone, (0, -0.4, 1))
        for x, q in ((a, -1), (b, 1)):
            A.add("stone", [(x, y0, w), (x, ya, w + out), (x, ya, w)], np.asarray(stone) * 0.82, (q, 0, 0))
    r = g * 0.33
    al = [A.op(-L / 2 + (i + 0.5) * g, 2 * r, ya, ya + r + 0.12 * h, r) for i in range(n)]
    A.wall("ladrillo", -L / 2, L / 2, ya, y1, c, w + out, al, 3)
    A.rect("ladrillo", -L / 2, L / 2, ya - 0.1, y1, np.asarray(c) * 0.42, w + 0.02)
    for i in range(n + 1):                                              # what divides the slots
        u = -L / 2 + i * g; e = 0.17 * g
        for x, q in ((max(u - e, -L / 2), -1), (min(u + e, L / 2), 1)):
            A.add("ladrillo", [(x, ya, w), (x, ya, w + out), (x, y1, w + out), (x, y1, w)], np.asarray(c) * 0.62, (q, 0, 0))


def guelph(L, y, h, c, wd=1.5, gap=1.15, th=0.75, w=0.0):
    """Merlons with rounded heads."""
    n = max(1, int(round((L - gap * 0.4) / (wd + gap)))); g = L / n
    for i in range(n):
        u = -L / 2 + (i + 0.5) * g; a = (g - gap) / 2
        A.bx("ladrillo", u - a, u + a, y, y + h * 0.78, w - th, w, np.asarray(c) * R_.uniform(0.93, 1.05), "xXzZ")
        for z0, z1, nz in ((w, w - th / 2, 1), (w - th, w - th / 2, -1)):
            A.add("ladrillo", [(u - a, y + h * 0.78, z0), (u + a, y + h * 0.78, z0), (u + a, y + h, z1), (u - a, y + h, z1)], np.asarray(c) * 1.08, (0, 1, nz))


def sash(o, d=0.4, frame=0.18, c=LT, cross=False, mat="stone"):
    A.recess("ladrillo", o, d, BD, HOLE, 0.0, pmat="glass")
    if frame:
        A.band(mat, o, frame, c, 0.07, o[4] == 0)
    if cross:
        A.rect("stone", o[0] - 0.05, o[0] + 0.05, o[2], o[3], LT, -d + 0.08); A.rect("stone", o[0] - o[1] / 2, o[0] + o[1] / 2, (o[2] + 2 * o[3]) / 3 - 0.05, (o[2] + 2 * o[3]) / 3 + 0.05, LT, -d + 0.08)


def house(P, y0, y1, c, mat="ladrillo", rows=(), roof=None, step=4.2, wd=1.0, skip=None, eave=0.45, lid=PLAST):
    """A block over a plan: walls with rows of windows [(sill, head)], and its roof: None flat, else the height of the tiles."""
    for a, b, L in A.sides(P):
        with A.side(a, b):
            if skip and skip((a[0] + b[0]) / 2, (a[1] + b[1]) / 2):
                A.rect(mat, -L / 2, L / 2, y0, y1, c, 0); continue
            n = int(L // step)
            al = [A.op(-L / 2 + (i + 0.5) * L / n, wd, s, h, 0) for i in range(n) for s, h in rows] if L > 3.2 else []
            A.wall(mat, -L / 2, L / 2, y0, y1, c, 0, al)
            for o in al:
                sash(o, 0.35, 0.16, cross=o[3] - o[2] > 1.6)
    if roof is None:
        A.deck("suelo", P, y1, tuple(np.asarray(lid) * 0.9))
    elif len(P) == 4:
        G = A.grow(P, eave)
        if np.linalg.norm(G[0] - G[1]) < np.linalg.norm(G[1] - G[2]):
            G = np.roll(G, -1, 0)
        A.hip("teja", [tuple(p) for p in G], y1, roof, ROOF * R_.uniform(0.95, 1.08)); A.mesh("teja", cap([tuple(p) for p in G], y1 - 0.02, tuple(ROOF * 0.5), up=False))
    else:
        G = A.grow(P, eave); ctr = G.mean(0); I = ctr + (G - ctr) * 0.25
        A.loop("teja", G, y1, I, y1 + roof, ROOF, "up"); A.mesh("teja", cap([tuple(p) for p in I], y1 + roof, tuple(ROOF)))
        A.mesh("teja", cap([tuple(p) for p in G], y1 - 0.02, tuple(ROOF * 0.5), up=False))


# ── The curtain and its four bastions ───────────────────────────────────────
def bastion(P, yc, yp, y_top, out=0.85, holes=True, mer=0.0):
    """A polygonal bastion: battered brick, travertine cordon, corbelled parapet with embrasures."""
    B0 = A.grow(P, 0.55)
    A.loop("ladrillo", B0, FOUND, A.grow(P, 0.0), yc, BR, "out")
    A.mould("stone", [tuple(p) for p in A.grow(P, 0.25)], [(0.0, yc * 0.5), (0.22, yc * 0.5 + 0.05), (0.22, yc * 0.5 + 0.3), (0, yc * 0.5 + 0.4)], [LT, LT, LT])
    A.deck("suelo", [tuple(p) for p in A.grow(P, out - 0.8)], y_top - 1.4, tuple(PLAST * 0.85))
    for a, b, L in A.sides([tuple(p) for p in A.grow(P, 0.0)]):
        with A.side(a, b):
            k = 0.42 * out                                                # the corbelled band turns the corners with the parapet
            machi(L, yc - 0.2, yp, out, BL)
    for a, b, L in A.sides([tuple(p) for p in A.grow(P, out)]):
        with A.side(a, b):
            n = int(L // 4.4)
            al = [A.op(-L / 2 + (i + 0.5) * L / n, 1.15, yp + 0.7, yp + 1.75, 0) for i in range(n)] if holes else []
            A.wall("ladrillo", -L / 2, L / 2, yp, y_top, BR * 1.04, 0, al)
            for o in al:
                A.recess("ladrillo", o, 0.8, BD, HOLE)
            for i in range(n):
                u = -L / 2 + (i + 0.5) * L / n + 1.6
                A.disc("stone", u, yp + 0.55, 0.2, LT, 0.03, 7); A.disc("stone", u, yp + 0.55, 0.1, HOLE, 0.05, 6)
            A.bx("stone", -L / 2, L / 2, yp - 0.05, yp + 0.18, 0, 0.1, LT, "xXZYy"); A.bx("ladrillo", -L / 2, L / 2, y_top - 1.4, y_top, -0.8, 0, BR * 1.08, "zY")
            if mer:
                guelph(L, y_top, mer, BR, 3.0, 0.9, 0.8)


def curtain():
    inner = offset(SQ, -3.5)
    for a, b, L in A.sides(SQ):
        with A.side(a, b):
            front = (a[1] + b[1]) / 2 > 40
            low = PLAST * (1.0 if front else 0.84)
            A.wall("plaster" if front else "ladrillo", -L / 2, L / 2, FOUND, 12.4, low if front else BR, 0, [A.op(q, 1.0, 7.4, 8.9, 0) for q in (-22, -14, -6, 10, 18, 26)] if front else [])
            if front:
                for q in (-22, -14, -6, 10, 18, 26):
                    sash(A.op(q, 1.0, 7.4, 8.9, 0), 0.5, 0.2)
            A.bx("stone", -L / 2, L / 2, 5.8, 6.15, 0, 0.2, LT, "ZYy")
            A.rect("ladrillo", -L / 2, L / 2, FOUND, 1.0, BD, 0.06)
            machi(L, 12.2, 14.3, 0.7, BL, 1.35)
            A.bx("stone", -L / 2, L / 2, 14.25, 14.45, 0.7, 0.82, LT, "ZYy")
            A.bx("ladrillo", -L / 2, L / 2, 14.3, 16.1, -0.05, 0.7, BR * 1.05, "zZY"); guelph(L, 16.1, 1.5, BR, w=0.7)
    A.deck("suelo", SQ, 15.0, tuple(PLAST * 0.8), [inner])
    for a, b, L in A.sides(inner):
        with A.side(b, a):
            n = int(L // 5); al = [A.op(-L / 2 + (i + 0.5) * L / n, 2.6, 0.1, 5.4, 1.3) for i in range(n)]
            A.wall("plaster", -L / 2, L / 2, 0, 15.0, PLAST * 0.92, 0, al); A.bx("ladrillo", -L / 2, L / 2, 15.0, 16.0, -0.4, 0, BR, "zZY")
            for o in al:
                A.recess("ladrillo", o, 1.4, BR, BD * 0.5)
    for P in corner_fill(inner, 46.0):
        A.mesh("ladrillo", extrude(P, 0.0, 15.0, tuple(BR), top_c=tuple(PLAST * 0.8)))
    A.deck("losas", inner, 0.12, tuple(GRAVEL * 0.9), [ngon(0, 0, 35.3, 40)])
    with A.at(-2.4, -1.3, 44.4):                                             # the gate
        o = A.op(0, 3.4, 0.0, 5.6, 1.7)
        A.wall("stone", -3.6, 3.6, 0, 8.6, LT, 0.45, [o]); A.recess("stone", o, 0.38, MARBLE * 0.8, HOLE, 0.45)
        for q in (-1, 1):
            A.pilaster("stone", q * 2.9, 0, 7.4, 0.9, 0.22, LT, 0.45, "tuscan"); A.add("stone", [(q * 3.6, 0, 0), (q * 3.6, 0, 0.45), (q * 3.6, 8.6, 0.45), (q * 3.6, 8.6, 0)], LT, (q, 0, 0))
        A.bx("stone", -3.9, 3.9, 7.4, 8.6, 0, 0.95, LT, "xXZYy"); A.bx("stone", -1.3, 1.3, 9.0, 11.6, 0, 0.35, LT, "xXZYy"); A.ball("marmol", 0, 10.4, 0.4, 0.75, MARBLE, 8, (1, 1.2, 0.4))
    bastion(BAST_BL, 12.0, 14.1, 17.3, mer=0.9); bastion(BAST_BR, 12.0, 14.1, 17.3, mer=0.9)
    bastion(BAST_FL, 11.4, 13.4, 16.6, mer=0.9); bastion(BAST_FR, 5.2, 7.4, 11.4)
    for P in (BAST_BL, BAST_BR):                                         # guard rooms on the platforms
        c = np.mean(P, 0)
        for k in (2, 5):
            q = c + (np.array(P[k]) - c) * 0.45
            house([(q[0] - 2.4, q[1] - 1.8), (q[0] + 2.4, q[1] - 1.8), (q[0] + 2.4, q[1] + 1.8), (q[0] - 2.4, q[1] + 1.8)], 15.8, 18.6, BL, rows=((16.6, 17.8),), roof=1.0, step=2.2, wd=0.7)
    # the round tower of the south-east bastion
    N = 24; r = 5.0
    for k in range(N):
        a = 360 * (k + 0.5) / N; w = r * math.cos(math.pi / N); L = 2 * r * math.sin(math.pi / N)
        with A.at(a, *TOWER_FR):
            A.rect("ladrillo", -L / 2, L / 2, 9.0, 18.0, BR, w)
            k1 = 1 + 0.85 / w; L1 = L * k1
            machi(L1, 16.4, 19.8, 0.85, BL, L1, w)
            A.bx("ladrillo", -L1 / 2, L1 / 2, 19.8, 22.6, w + 0.1, w + 0.85, BR * 1.05, "zZY"); A.bx("stone", -L1 / 2, L1 / 2, 19.75, 19.95, w + 0.85, w + 0.95, LT, "ZYy")
            if k % 4 != 3:
                A.bx("ladrillo", -L1 / 2, L1 / 2, 22.6, 23.8, w + 0.1, w + 0.85, BR, "zZYxX")
            if k % 6 == 2:
                A.rect("ladrillo", -0.09, 0.09, 13.0, 14.6, HOLE, w + 0.02); A.disc("ladrillo", 0, 12.8, 0.26, HOLE, w + 0.02, 8)
    A.deck("suelo", ngon(*TOWER_FR, 5.0, 24), 20.6, tuple(PLAST * 0.85))
    for i, (P, h, roof) in enumerate(COURT):
        tall = h > 12
        house(P, 0.0, h, OCHRE * (1.0 if i % 2 else 1.08) if tall else BL, "plaster" if tall else "ladrillo", ((h - 3.4, h - 1.6), (h - 8.0, h - 5.6)) if tall else ((5.4, 7.2),), 2.2 if roof == "roof" else None, 4.0, 1.0)


# ── The drum ────────────────────────────────────────────────────────────────
RG = 33.7                                  # outer radius of the corbelled gallery


def drum():
    # the plinth and the stripped Roman core: courses of concrete, putlog holes, ledges
    A.lat("stone", [(35.6, FOUND), (35.6, 0.6), (35.3, 0.8), (35.3, 4.6), (35.6, 4.8), (35.6, 5.2), (31.0, 5.2)], TRAV * 0.86, 72)
    n, m = 150, 17
    T, Y = np.linspace(0, 2 * math.pi, n + 1), np.linspace(5.1, 21.4, m)
    V = np.stack([np.outer(np.ones(m), np.cos(T)) * 10, np.outer(Y, np.ones(n + 1)) * 1.0, np.outer(np.ones(m), np.sin(T)) * 10], -1)
    f = fbm(V.reshape(-1, 3), 0.30, 5, 3).reshape(m, n + 1); f[:, -1] = f[:, 0]
    k = np.random.default_rng(3).normal(0, 0.05, m)[:, None]
    R = 32.3 + 2.1 * (f - 0.5) + k - 0.35 * np.linspace(0, 1, m)[:, None]
    R[-1] = 32.55; R[0] = np.maximum(R[0], 32.6)
    X = np.stack([R * np.cos(T), np.outer(Y, np.ones(n + 1)), R * np.sin(T)], -1).reshape(-1, 3)
    i = (np.arange(m - 1)[:, None] * (n + 1) + np.arange(n)).ravel()
    F = np.concatenate([np.stack([i, i + n + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + 1], 1)])
    g = fbm(X, 0.5, 9, 2)[:, None]
    C = np.clip(CORE_C * (0.74 + 0.5 * g) * (1 + 0.10 * (R.reshape(-1, 1) - 32.3)), 0, 1)
    A.mesh("mamposteria", Mesh(X, F, C))
    A.lat("stone", [(32.5, 21.3), (32.95, 21.4), (32.95, 21.8), (32.6, 21.9)], LT, 72); A.lat("stone", [(32.6, 23.0), (32.8, 23.05), (32.8, 23.3), (32.6, 23.35)], LT, 72)
    N = 72
    for j in range(N):
        a = 360 * (j + 0.5) / N; front = min(j, N - 1 - j); back = min(abs(j - N // 2), abs(j - N // 2 + 1))
        w, L = 32.6 * math.cos(math.pi / N), 2 * 32.6 * math.sin(math.pi / N)
        w1, L1 = RG * math.cos(math.pi / N), 2 * RG * math.sin(math.pi / N)
        with A.at(a):
            A.rect("ladrillo", -L / 2, L / 2, 21.8, 25.4, BR * R_.uniform(0.97, 1.03), w)
            machi(L1, 25.0, 27.0, w1 - w, BL, L1 / 2, w)
            A.bx("stone", -L1 / 2, L1 / 2, 26.95, 27.15, w1, w1 + 0.12, LT, "ZYy")
            if j % 6 == 2:                                                # round windows of the smooth band
                A.ring("stone", 0, 24.2, 0.42, 0.7, LT, w + 0.06, 12); A.disc("ladrillo", 0, 24.2, 0.42, HOLE, w + 0.04, 10)
            if front >= 3:
                side = 10 <= front <= 26
                if back <= 3:
                    o = None                                              # behind the loggia of Paul III
                elif side and j % 2 == 0:
                    o = A.op(0, 2.3, 28.5, 30.1, 0.55)
                elif j % 3 == 1:
                    o = A.op(0, 0.95, 28.6, 29.9, 0)
                else:
                    o = None
                A.wall("ladrillo", -L1 / 2, L1 / 2, 27.0, 32.0, BR * R_.uniform(0.98, 1.05), w1, [o] if o else [])
                if o:
                    A.recess("ladrillo", o, 0.9, BL * 0.9, HOLE, w1, pmat="glass", n=6)
                A.bx("ladrillo", -L1 / 2, L1 / 2, 31.9, 32.25, w1 - 0.7, w1 + 0.14, BL, "zZYy")
                k0 = 31.4 / RG
                A.add("teja", [(-L1 / 2, 31.4, w1 - 0.7), (L1 / 2, 31.4, w1 - 0.7), (L1 / 2 * 0.86, 32.4, w1 * 0.86), (-L1 / 2 * 0.86, 32.4, w1 * 0.86)], ROOF * R_.uniform(0.92, 1.08), (0, 1, 0.1))
                A.add("plaster", [(-L1 / 2 * 0.86, 22, w1 * 0.86), (L1 / 2 * 0.86, 22, w1 * 0.86), (L1 / 2 * 0.86, 32.4, w1 * 0.86), (-L1 / 2 * 0.86, 32.4, w1 * 0.86)], PLAST * 0.9, (0, 0, -1))
            else:
                facade(front, 1 if j < N / 2 else -1, w1, L1)
            if front in (3, 4):                                              # the shoulders that sweep up to the front block
                q = 1 if j < N / 2 else -1; H_ = {3: (39.6, 35.0), 4: (35.0, 32.2)}[front]
                yl, yr = (H_ if q > 0 else H_[::-1])
                for wf, nz in ((w1 + 0.01, 1), (w1 - 0.7, -1)):
                    A.add("ladrillo", [(-L1 / 2, 32.0, wf), (L1 / 2, 32.0, wf), (L1 / 2, yr, wf), (-L1 / 2, yl, wf)], BR * 1.02, (0, 0, nz))
                A.add("stone", [(-L1 / 2, yl, w1 + 0.1), (L1 / 2, yr, w1 + 0.1), (L1 / 2, yr, w1 - 0.75), (-L1 / 2, yl, w1 - 0.75)], LT * 0.95, (0, 1, 0))
    A.deck("losas", ngon(0, 0, 31.8, 72), 22.0, tuple(PLAST * 0.86))


def facade(front, q, w, L):
    """The front of the papal apartments over the gallery: loggia of Julius II, two rows of windows, the terrace."""
    lo = A.op(-0.1 * q, L - 0.35, 28.7, 31.7, 0) if front == 0 else A.op(0, 1.15, 28.9, 31.1, 0) if front == 1 else A.op(0, 0.8, 29.2, 30.4, 0)
    al = [lo, A.op(0 if front else 0.0, 1.2, 33.4, 35.9, 0), A.op(0, 0.95, 38.0, 39.4, 0)] if front else [lo]
    al = [(a[0] + (0 if front else 0), *a[1:]) for a in al]
    if front == 0:
        al = [(0.0, L - 0.4, 28.7, 31.7, 0)]
    if front == 2:
        al = [al[0], al[2]]
    A.wall("ladrillo", -L / 2, L / 2, 27.0, 41.6, BR * 1.05, w, al)
    for o in al:
        A.recess("ladrillo", o, 1.6 if front == 0 else 0.4, BL * 0.8, HOLE if front else PLAST * 0.35, w, pmat="glass" if front else None)
        A.band("stone", o, 0.2, LT, w + 0.08, True)
    if front == 0:
        for x in (-L / 2 + 0.1, 0.0, L / 2 - 0.1):
            A.column("stone", x, w - 0.2, 28.7, 31.7, 0.14, LT, "tuscan", 8)
        A.bx("stone", -L / 2, L / 2, 28.35, 28.7, w, w + 0.3, LT, "xXZYy"); A.bx("stone", -L / 2, L / 2, 31.8, 32.2, w, w + 0.35, LT, "xXZYy")
        A.bx("marmol", *sorted((0, q * -0.75)), 33.6, 35.6, w, w + 0.18, LT, "xXZYy"); A.bx("marmol", *sorted((q * -1.47, q * -0.75)), 33.6, 35.6, w, w + 0.18, LT, "xXZYy")
    if front == 1:                                                         # balconies
        A.bx("stone", -0.95, 0.95, 32.95, 33.2, w, w + 0.75, LT, "xXZYy")
        for k in range(8):
            A.bx("hierro", -0.9 + k * 0.255 - 0.02, -0.9 + k * 0.255 + 0.02, 33.2, 34.15, w + 0.68, w + 0.72, IRONC, "xXzZ")
        A.bx("hierro", -0.95, 0.95, 34.1, 34.18, w + 0.66, w + 0.74, IRONC, "zZYy")
    A.bx("stone", -L / 2, L / 2, 36.9, 37.3, w, w + 0.28, LT, "ZYy"); A.bx("stone", -L / 2, L / 2, 40.3, 40.6, w, w + 0.2, LT, "ZYy")
    A.bx("ladrillo", -L / 2, L / 2, 40.4, 41.9, w - 0.5, w, BR * 1.08, "zY")


def apartments():
    """What stands on the drum: the tiled ranges round it, the painted rooms, the keep with the terrace of the Angel."""
    for i, (P, h, roof) in enumerate(DRUM_TOP):
        if roof == "roof":
            for a, b, L in A.sides(P):
                if max(math.hypot(*a), math.hypot(*b)) < 26.5:
                    with A.side(a, b):
                        n = int(L // 3.6); al = [A.op(-L / 2 + (k + 0.5) * L / n, 1.0, 26.4, 28.6, 0) for k in range(n)]
                        A.wall("plaster", -L / 2, L / 2, 21.9, 31.0, PLAST, 0, al)
                        for o in al:
                            sash(o, 0.3, 0.15)
                else:
                    with A.side(a, b):
                        A.rect("plaster", -L / 2, L / 2, 21.9, 31.0, PLAST * 0.9, 0)
            A.loop("teja", A.grow(P, 0.4), 31.0, A.grow(P, -2.2), 32.5, ROOF, "up"); A.deck("teja", [tuple(p) for p in A.grow(P, -2.2)], 32.5, tuple(ROOF * 0.95))
        else:
            house(P, 21.9, h, PLAST * (0.95 + 0.04 * (i % 3)), "plaster", ((h - 2.9, h - 1.3),), None, 3.0, 0.8)
    NB = [(x * k, z * k) for x, z in N_BLOCK for k in (min(1.0, 32.2 / math.hypot(x, z)),)]
    house(NB, 21.9, 34.2, PLAST * 1.02, "plaster", ((28.4, 30.6), (31.8, 32.9)), 3.2, 4.4, 1.1, skip=lambda x, z: z < -29)
    house(MID_BLOCK, 21.9, 41.0, BR * 1.03, "ladrillo", ((28.4, 30.8), (37.6, 39.8)), 1.6, 5.0, 1.2)
    # the side walls of the front block and its terrace
    FB = [(8.6, 7.9), (-8.3, 7.6), (-8.8, 27.1), (-8.7, 32.4), (8.6, 32.4)]
    for a, b, L in A.sides(FB):
        if abs(a[0] - b[0]) > 5:
            continue
        with A.side(a, b):
            n = max(1, int(L // 4.6)); al = [A.op(-L / 2 + (k + 0.5) * L / n, 1.15, s, t, 0) for k in range(n) for s, t in ((28.2, 30.7), (33.0, 34.4), (37.9, 39.2))] if L > 6 else []
            A.wall("plaster", -L / 2, L / 2, 21.9, 41.9, PLAST * 1.03, 0, al)
            for o in al:
                sash(o, 0.35, 0.18, cross=o[3] - o[2] > 2)
            machi(L, 35.8, 36.8, 0.3, PLAST, 0.9); A.bx("stone", -L / 2, L / 2, 36.8, 37.2, 0, 0.35, LT, "ZYy")
            A.bx("ladrillo", -L / 2, L / 2, 40.4, 41.9, -0.4, 0.0, BR, "zY")
    A.deck("losas", FB[:3] + [(33.4 * math.sin(t), 33.4 * math.cos(t)) for t in np.linspace(-0.262, 0.262, 7)], 40.5, tuple(PLAST * 0.92))
    # the keep
    for a, b, L in A.sides(CORE):
        with A.side(a, b):
            al = [A.op(q * L * 0.27, 0.9, 33.0, 34.4, 0) for q in (-1, 1)]
            A.wall("ladrillo", -L / 2, L / 2, 21.9, 41.4, BR, 0, al)
            for o in al:
                sash(o, 0.35, 0.14)
            for x in (-L * 0.3, 0.0, L * 0.3):
                A.bx("ladrillo", x - 0.8, x + 0.8, 30.0, 30.3, 0, 0.12, BL, "xXZYy")
            machi(L + 1.0, 40.4, 42.3, 0.5, BL, 1.15)
            A.bx("ladrillo", -L / 2 - 0.5, L / 2 + 0.5, 42.3, 43.9, -0.4, 0.5, BR * 1.05, "zZYxX"); A.bx("stone", -L / 2 - 0.5, L / 2 + 0.5, 42.25, 42.45, 0.5, 0.62, LT, "xXZYy")
            guelph(L + 1.0, 43.9, 1.9, BR, 2.5, 1.2, 0.9, 0.5)
    A.deck("losas", [tuple(p) for p in A.grow(CORE, 0.3)], 43.0, tuple(PLAST * 0.9))
    # the loggia of Paul III, at the back
    with A.at(180, 0.9, -33.9):
        w5 = 3.55
        O1 = [A.op((k - 2) * w5, 2.35, 28.5, 32.4, 1.175) for k in range(5)]
        A.wall("ladrillo", -9.2, 9.2, 26.9, 37.8, BR * 1.04, 0, O1 + [A.op((k - 2) * w5, 0.95, 34.7, 36.3, 0) for k in range(5)], 5)
        for k, o in enumerate(O1):
            in_ = 0 < k < 4
            A.recess("stone", o, 0.14 if in_ else 0.12, PLAST * 0.8, HOLE * 1.5 if in_ else PLAST, 0.0, n=5); A.band("stone", o, 0.28, LT, 0.1, n=5)
            if not in_:
                A.rect("glass", o[0] - 0.55, o[0] + 0.55, 28.7, 30.7, HOLE, -0.09); A.band("stone", A.op(o[0], 1.1, 28.7, 30.7, 0), 0.16, LT, -0.05)
            sash(A.op((k - 2) * w5, 0.95, 34.7, 36.3, 0), 0.3, 0.2)
        for k in range(6):
            A.pilaster("stone", (k - 2.5) * w5, 27.4, 33.1, 0.6, 0.16, LT, 0.0, "tuscan")
        A.bx("stone", -9.4, 9.4, 27.0, 27.5, 0, 0.3, LT, "xXZYy"); A.bx("stone", -9.4, 9.4, 33.1, 33.9, 0, 0.35, LT, "xXZYy"); A.bx("stone", -9.4, 9.4, 37.4, 37.9, -0.2, 0.4, LT, "xXZYy")
        machi(18.4, 25.0, 27.0, 0.75, BL, 1.45, -0.75)
        for q in (-1, 1):
            with A.at(90 * q, q * 9.2):
                A.rect("ladrillo", *sorted((0, q * 6.0)), 26.9, 37.8, BR)
        A.hip("teja", [(-9.6, 0.4), (9.6, 0.4), (9.6, -7.0), (-9.6, -7.0)], 37.9, 1.7, ROOF)
    # the bell of the Misericordia and the Archangel
    with A.at(0, -5.6, 2.0, 43.0):
        for x in (-0.8, 0.8):
            A.bx("stone", x - 0.3, x + 0.3, 0, 3.4, -0.3, 0.3, LT, "xXzZY")
        A.bx("hierro", -1.0, 1.0, 5.0, 5.12, -0.06, 0.06, IRONC)
        for x in (-0.8, 0.8):
            A.limb("hierro", (x, 3.4, 0), (x * 0.5, 5.1, 0), 0.06, 0.06, IRONC, 4)
        A.lat("bronce", [(0.62, 3.7), (0.5, 3.9), (0.36, 4.6), (0.12, 4.9), (0, 4.9)], BRONZE, 10)
    with A.at(0, 0.5, 4.6, 43.0):
        A.prism("stone", 1.5, 1.5, 0, 0.6, LT, 8); A.prism("stone", 1.15, 1.1, 0.6, 3.9, LT, 8); A.prism("stone", 1.45, 1.45, 3.9, 4.5, LT, 8, caps="tb")
        A.boulder("bronce", 0, 4.6, 0, 0.9, BRONZE, 4, 7, (1.1, 0.5, 1))
        A.figure("bronce", 0, 4.75, 0, 4.7, BRONZE * 1.1, 0, 3, wings=1.12, helmet=True, seg=7, la=((0.24, 0.62, 0.06), (0.16, 0.5, 0.14)), ra=((-0.24, 0.84, 0.04), (-0.12, 1.02, 0.12)), ll=((0.1, 0.28, 0.1), (0.13, 0.04, 0.02)), rl=((-0.08, 0.27, 0.0), (-0.1, 0.02, -0.06)))
        A.skin("bronce", [(0, 7.2, 0), (0, 6.6, 0.05), (0, 6.0, 0.05)], [0.42, 0.62, 0.78], BRONZE, 12, pleat=0.25)            # the kilt
        A.limb("bronce", (-0.55, 9.5, 0.55), (0.9, 7.1, 0.75), 0.05, 0.03, BRONZE * 1.2, 4)                                  # the sword on its way to the sheath
    A.limb("hierro", (-1.5, 43.0, -7.0), (-1.5, 66.0, -7.0), 0.16, 0.05, IRONC * 2, 5)                                      # the mast
    clo = [(0.86, 0.86, 0.84), (0.75, 0.25, 0.2), (0.25, 0.4, 0.62), (0.88, 0.74, 0.35), (0.2, 0.22, 0.26), (0.45, 0.58, 0.45)]
    for k in range(18):
        folk(R_.uniform(-7.5, 7.5), R_.uniform(9, 31), 40.5, clo[k % 6])


def folk(x, z, y, c):
    with A.at(R_.uniform(0, 180), x, z, y):
        A.bx("tela", -0.2, 0.2, 0, 0.82, -0.12, 0.12, (0.24, 0.27, 0.34), "xXzZ"); A.bx("tela", -0.24, 0.24, 0.82, 1.45, -0.14, 0.14, c, "xXzZY"); A.bx("tela", -0.1, 0.1, 1.45, 1.72, -0.1, 0.1, (0.72, 0.54, 0.42), "xXzZY")


# ── The park, the moat and the pentagonal enceinte ──────────────────────────
INTERIOR = PENTA[::-1] + PARK_FRONT[::-1][:-1]             # from the west end round the back to the east end, then the front
_t = np.array(PENTA[10]) - np.array(PENTA[9])


def level(x, z):
    return 0.0 if inside((x, z), INTERIOR) else MOAT


def right_side(pts, test):
    """+1 when the points to the right of the polyline (as way() counts them) pass the test, −1 otherwise."""
    P = np.asarray(pts, float); s = 0
    for a, b in zip(P, P[1:]):
        d = (b - a) / np.hypot(*(b - a)); m = (a + b) / 2 + np.array((-d[1], d[0])) * 1.5
        s += np.hypot(*(b - a)) * (1 if test(tuple(m)) else -1)
    return 1 if s > 0 else -1


def grass(ring, y, c, holes=(), seed=1):
    A.deck("cesped", ring, y, tuple(c), list(holes))


def park():
    moat = PENTA + COUNTER
    A.deck("cesped", moat, MOAT, tuple(GRASS_D))
    A.deck("cesped", INTERIOR, 0.0, tuple(GRASS), [offset(SQ, 1.0)] if False else [])
    s = right_side(PENTA, lambda p: inside(p, INTERIOR))
    # the walls of the enceinte, battered brick from the moat to a low parapet over the park
    P = PENTA if s < 0 else PENTA[::-1]                                    # the moat to the right
    way("ladrillo", P, [(0.9, MOAT - 1.0), (0.0, -1.6)], WALL_P)
    way("stone", P, [(0.0, -1.6), (0.3, -1.5), (0.3, -1.15), (0.0, -1.0)], LT * 0.95)
    way("ladrillo", P, [(0.0, -1.0), (0.0, 1.2), (-0.8, 1.35), (-0.8, 0.0)], [WALL_P, LT * 0.9, WALL_P])
    s = right_side(COUNTER, lambda p: inside(p, moat))
    P = COUNTER if s > 0 else COUNTER[::-1]
    way("mamposteria", P, [(0.4, MOAT - 1.0), (0.0, 1.0), (-0.6, 1.0), (-0.6, -1.0)], [WALL_P * 0.95, LT * 0.9, WALL_P])
    # gravel walks with their hedges
    A.deck("suelo", offset(SQ, 11.0), 0.06, tuple(GRAVEL * 0.95), [offset(SQ, 5.0)])
    n = 0
    for i, P in enumerate(WOODS):                                        # stone pines, holm oaks and cypresses
        xs = [p[0] for p in P]; zs = [p[1] for p in P]
        Q = []
        for k in range(500):
            x, z = R_.uniform(min(xs), max(xs)), R_.uniform(min(zs), max(zs))
            if not inside((x, z), P) or any(math.hypot(x - a, z - b) < 8.0 for a, b in Q) or len(Q) > 14:
                continue
            Q.append((x, z)); y = level(x, z); n += 1
            kind = R_.random()
            if kind < 0.5:
                pine(x, z, y, n)
            elif kind < 0.8:
                A.leafy(x, z, y, R_.uniform(8, 12), R_.uniform(3.2, 4.4), (0.22, 0.31, 0.16), n, 9, 0.3)
            else:
                cypress(x, z, y, R_.uniform(11, 16))
    for x, z in ((-50, -75), (50, -80), (-14, -82), (18, -84), (-75, -20), (-78, 8), (76, -12), (74, 12)):
        pine(x, z, 0.0, int(x * z) % 997)
    for x, z in ((66, 34), (70, 30), (-66, 40), (-24, -58), (-19, -58), (20, -57), (25, -57)):
        cypress(x, z, 0.0, R_.uniform(12, 16))


def cypress(x, z, y, h):
    m = lathe([(0.35, 0.3), (1.0, h * 0.12), (1.15, h * 0.35), (0.95, h * 0.6), (0.55, h * 0.83), (0.0, h)], (0.15, 0.24, 0.13), 9)
    m.v[:, [0, 2]] *= (1 + 0.28 * (noise3(m.v, 1.1, int(h * 100)) - 0.5))[:, None]
    m.c = np.clip(np.asarray((0.16, 0.25, 0.13)) * (0.75 + 0.6 * noise3(m.v, 1.6, 3))[:, None], 0, 1)
    A.mesh("jardin", m.T(x, y, z))


def pine(x, z, y, seed):
    """A stone pine: a tall leaning trunk that opens in boughs under a flat umbrella."""
    r = np.random.default_rng(seed); h = r.uniform(14, 19); lean = r.normal(0, 0.9, 2)
    f = np.array((x + lean[0], y + h * 0.66, z + lean[1])); bark = np.array((0.44, 0.33, 0.25))
    A.limb("madera", (x, y - 0.3, z), f, 0.42, 0.27, bark, 7)
    for k in range(5):
        a = k * 1.257 + r.uniform(-0.3, 0.3); d = r.uniform(2.2, 3.6) if k else 0.4
        p = f + np.array((d * math.cos(a), h * r.uniform(0.17, 0.23) + (0.6 if not k else 0), d * math.sin(a)))
        A.limb("madera", f, p, 0.17, 0.07, bark, 4)
        A.pad(p[0], p[1] + 0.5, p[2], r.uniform(2.7, 3.7), (0.24, 0.35, 0.17), int(r.integers(1 << 30)), 9, 0.42, 0.22, core=0.75)
        A.pad(p[0], p[1] - 0.1, p[2], r.uniform(2.6, 3.3), (0.17, 0.26, 0.13), int(r.integers(1 << 30)), 8, 0.2, 0.12, core=0.7)


def passetto():
    """The Passetto di Borgo, as a stub: blind arches, the covered way and its merlons."""
    for a, b in zip(PASSETTO, PASSETTO[1:]):
        L = math.dist(a, b); y0 = min(level(*a), level(*b)) - 1.0
        for p, q in ((a, b), (b, a)):
            with A.side(p, q), A.at(0, 0, 1.5):
                n = max(1, int(L // 7.0)); yb = level((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                al = [A.op(-L / 2 + (k + 0.5) * L / n, 4.4, yb + 0.05, yb + 8.0, 2.2) for k in range(n)]
                A.wall("ladrillo", -L / 2, L / 2, y0, 12.0, BD * 1.12, 0, al, 5)
                for o in al:
                    A.recess("ladrillo", o, 0.9, BD, BD * 0.62, n=5); A.band("ladrillo", o, 0.4, BL, 0.05, n=5)
                A.bx("stone", -L / 2, L / 2, 11.3, 11.6, 0, 0.18, LT, "ZYy"); A.bx("ladrillo", -L / 2, L / 2, 12.0, 13.0, -0.5, 0, BR, "zZY"); guelph(L, 13.0, 1.3, BR, 1.4, 1.2, 0.5)
    way("suelo", PASSETTO, [(1.5, 12.0), (-1.5, 12.0)], PLAST * 0.8)


# ── The embankments and the bridge ──────────────────────────────────────────
def river():
    north = clip_x(PARK_FRONT, *XR)
    A.deck("asfalto", [(x, z - 3.0) for x, z in N_WALL] + north[::-1], STREET + 0.03, tuple(ROAD * 1.1))
    A.deck("asfalto", [(x, z + 3.0) for x, z in S_WALL] + [(x, z + 18.0) for x, z in S_WALL][::-1], STREET + 0.03, tuple(ROAD * 1.1))
    way("cesped", [(x, z + 18.0) for x, z in S_WALL][::-1] if right_side(S_WALL, lambda p: p[1] > 192) < 0 else [(x, z + 18.0) for x, z in S_WALL], [(10.0, -6.0), (0.0, 0.03)], GRASS_D)
    for wall_, wat, s in ((N_WALL, N_WATER, 1), (S_WALL, S_WATER, -1)):
        zm = float(np.mean([p[1] for p in wall_]))
        q = wall_ + wat[::-1]
        A.deck("rock", q, QUAY_Y, tuple(MUD * (0.95, 1.05, 0.9)))
        W_ = wat if right_side(wat, lambda p, w=wall_: (p[1] - np.interp(p[0], [a[0] for a in w], [a[1] for a in w])) * s > np.interp(p[0], [a[0] for a in wat], [a[1] - b for a, b in zip(wat, [0] * len(wat))]) * 0 + s * (np.interp(p[0], [a[0] for a in wat], [a[1] for a in wat]) - np.interp(p[0], [a[0] for a in w], [a[1] for a in w]))) > 0 else wat[::-1]
        way("rock", W_, [(1.6, W - 1.0), (0.0, QUAY_Y)], MUD * 0.8)
        P = wall_ if right_side(wall_, lambda p, w=wall_: (p[1] - np.interp(p[0], [a[0] for a in w], [a[1] for a in w])) * s > 0) > 0 else wall_[::-1]       # the river to the right
        way("suelo", P, [(6.0, QUAY_Y - 0.5), (6.0, QUAY_Y + 0.25), (0.6, QUAY_Y + 0.25)], [QUAY * 0.9, QUAY * 1.1])
        way("stone", P, [(1.5, W - 1.0), (0.95, QUAY_Y + 2.6), (0.0, -1.0)], [EMBANK * 0.72, EMBANK * 1.05])
        way("stone", P, [(0.0, -1.0), (0.3, -0.9), (0.3, -0.45), (0.0, -0.4), (0.0, 1.05), (0.12, 1.05), (0.12, 1.3), (-0.72, 1.3), (-0.72, 1.05), (-0.6, 1.05), (-0.6, 0.0)], [LT, LT, LT, TRAV, LT, LT, LT, LT, LT, TRAV])
        way("stone", P, [(-0.6, 0.18), (-3.0, 0.18), (-3.0, 0.0)], [TRAV * 0.85, TRAV * 0.8])
        for i, (x0, x1) in enumerate(zip(np.linspace(*XR, 12), np.linspace(*XR, 12)[1:])):    # plane trees along the Lungotevere
            x = (x0 + x1) / 2
            if abs(x) < 14:
                continue
            z = np.interp(x, [a[0] for a in wall_], [a[1] for a in wall_]) - s * 5.0
            A.leafy(x + R_.uniform(-2, 2), z, 0.0, R_.uniform(11, 14), R_.uniform(4.2, 5.4), (0.33, 0.42, 0.19), 900 + i + (s > 0) * 50, 11, 0.3)


def bridge():
    zc, L = (BZ0 + BZ1) / 2, BZ1 - BZ0
    xc = bx(zc)
    al = []
    for z0, z1 in SPANS:
        c = float(deck(np.array((z0 + z1) / 2))) - 1.55; w_ = z1 - z0
        al.append(((z0 + z1) / 2 - zc, w_, max(W + 1.2, c - w_ / 2), c, min(w_ / 2, c - W - 1.2)))
    top = lambda e: (lambda u: float(deck(np.array(zc - e * u))))      # noqa: E731
    for e, ang in ((1, 89.16), (-1, -90.84)):                              # east (upstream) and west faces
        with A.at(ang, xc, zc):
            O = [(-e * a[0], *a[1:]) for a in al]
            H = top(e)
            with A.at(0, 0, BW):
                # the wall between the arches in strips that follow the hump of the road
                A.wall("stone", -L / 2 - 2, L / 2 + 2, W - 3.0, 0, BRIDGE_C, 0, [(o[0], o[1], W - 3.0, o[3], o[4]) for o in O], 10, H)
                for o in O:
                    A.band("stone", o, 0.75, LT, 0.10, n=10); A.band("stone", (o[0], o[1] + 1.5, o[2], o[3] + 0.75, o[4] + 0.75), 0.2, BRIDGE_C * 0.9, 0.16, n=10)
                    if e > 0:
                        A.recess("stone", (o[0], o[1], W - 3.0, o[3], o[4]), 2 * BW, BRIDGE_C * 0.88, BRIDGE_C, 0.0, pane=False, n=10)
                U = np.linspace(-L / 2, L / 2, 25)
                for u0, u1 in zip(U, U[1:]):
                    y0, y1 = H(u0), H(u1)
                    for (wa, ya), (wb, yb), cc in (((0, -0.95), (0.35, -0.75), LT * 0.9), ((0.35, -0.75), (0.45, -0.3), LT), ((0.45, -0.3), (-0.1, -0.3), LT), ((0.12, 0.95), (0.12, 1.2), LT), ((0.12, 1.2), (-0.5, 1.2), LT), ((-0.5, 1.2), (-0.5, 0.95), LT), ((0.12, 0.95), (-0.5, 0.95), BRIDGE_C * 0.8), ((0.05, 0.0), (0.05, 0.28), LT), ((0.05, 0.28), (-0.45, 0.28), LT), ((-0.45, 0.28), (-0.45, 0.0), LT)):
                        A.add("stone", [(u0, y0 + ya, wa), (u1, y1 + ya, wa), (u1, y1 + yb, wb), (u0, y0 + yb, wb)], cc, (0, wa - wb, yb - ya + (1e-4 if ya != 0.95 or yb != 0.95 else 0)) if not (ya == yb == 0.95) else (0, -1, 0))
                    for k in range(2):                                      # dies and crossed iron grilles between them
                        u = u0 + (u1 - u0) * (k + 0.5) / 2; y = H(u); g = (u1 - u0) / 2
                        A.bx("stone", u - 0.32, u + 0.32, y + 0.28, y + 0.95, -0.42, 0.02, TRAV, "xXzZ")
                        for m in range(4):
                            x0 = u + 0.32 + (g - 0.64) * m / 4; x1 = u + 0.32 + (g - 0.64) * (m + 1) / 4
                            for p, q in (((x0, 0.28), (x1, 0.95)), ((x0, 0.95), (x1, 0.28))):
                                for nz in (-1, 1):
                                    A.add("hierro", [(p[0], y + p[1] - 0.03, -0.2), (q[0], y + q[1] - 0.03, -0.2), (q[0], y + q[1] + 0.03, -0.2), (p[0], y + p[1] + 0.03, -0.2)], IRONC, (0, 0, nz))
            # the piers: buttresses with niches, cutwaters upstream, platforms downstream
            for i, (q0, q1) in enumerate(PIERS):
                u = -e * ((q0 + q1) / 2 - zc); y = H(u)
                A.bx("stone", u - 2.5, u + 2.5, W - 3.0, y - 0.3, BW, BW + 1.35, BRIDGE_C * 1.03, "xXZ"); A.bx("stone", u - 2.7, u + 2.7, y - 1.0, y - 0.3, BW, BW + 1.6, LT, "xXZYy")
                o = A.op(u, 1.7, -7.4, -2.6, 0.85); A.band("stone", o, 0.3, LT, BW + 1.42, True, 5); A.flat("stone", A.shape(o, 0, 5), BRIDGE_C * 0.6, BW + 1.38)
                A.bx("stone", u - 2.7, u + 2.7, W - 3.0, -8.2, BW, BW + 1.6, LT * 0.95, "xXZY")
                if e > 0:
                    z0, z1, ap = CUTWATER[i]; a, b = sorted((-(z0 - zc), -(z1 - zc))); m = (a + b) / 2; y1 = W + 4.6
                    for p, q in (((a, BW), (m, ap)), ((m, ap), (b, BW))):
                        A.add("stone", [(p[0], W - 3, p[1]), (q[0], W - 3, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1])], BRIDGE_C * 0.9, (-1 if p[0] == a else 1, 0, 0.8)); A.add("stone", [(p[0], y1, p[1]), (q[0], y1, q[1]), (m, y1 + 2.2, BW + 1.3)], LT * 0.95, (0, 1, 0))
                else:
                    z0, z1, v = PLATFORM[i]; a, b = z0 - zc, z1 - zc
                    A.bx("stone", a, b, W - 3, W + 1.7, BW, -v, BRIDGE_C * 0.85); A.bx("stone", a - 0.15, b + 0.15, W + 1.4, W + 1.75, BW, -v + 0.15, LT * 0.9, "xXZYy")
            for u in (-L / 2 - 1.5, L / 2 + 1.5):                             # the abutments
                A.bx("stone", u - 2.2, u + 2.2, W - 3.0, H(u) - 0.3, BW, BW + 1.4, EMBANK, "xXZ")
            for i, z in enumerate([BZ0 + 3.0] + [(a + b) / 2 for a, b in PIERS] + [BZ1 - 3.0]):      # Bernini's angels, Peter and Paul
                u = -e * (z - zc); y = H(u)
                with A.at(0, u, BW + 0.45, y):
                    A.bx("stone", -1.2, 1.2, -0.3, 0.35, -1.15, 1.15, LT); A.bx("stone", -0.95, 0.95, 0.35, 2.0, -0.9, 0.9, LT, "xXzZ"); A.bx("stone", -1.2, 1.2, 2.0, 2.4, -1.15, 1.15, LT, "xXzZYy")
                    for a_ in (0, 90, 180, 270):
                        with A.at(a_):
                            A.band("stone", A.op(0, 1.3, 0.6, 1.8, 0), 0.08, BRIDGE_C * 0.72, 0.96 if a_ % 180 else 0.91, True)
                    M_ = MARBLE * 0.97
                    if i < 5:
                        A.boulder("marmol", 0, 2.55, 0, 0.85, M_, 60 + i, 7, (1.05, 0.45, 0.95))
                        k = i + (e > 0) * 5
                        A.figure("marmol", 0, 2.75, 0, 2.95, M_, 180 + (20 if k % 2 else -20), (-4, 5, -6, 3, 6)[i], robe=True, wings=0.8, seg=7, la=((0.22, 0.66, 0.08), (0.12 + 0.03 * i, 0.62 + 0.06 * (k % 4), 0.2)), ra=((-0.2, 0.62, 0.1), (-0.06, 0.52 + 0.09 * (k % 3), 0.22)), ll=((0.1, 0.28, 0.12), (0.08, 0.04, 0.0)))
                        if k == 7:
                            A.bx("marmol", -0.45, -0.33, 2.9, 6.4, -0.45, -0.33, M_); A.bx("marmol", -0.95, 0.17, 5.5, 5.62, -0.45, -0.33, M_)                # the cross
                        elif k % 3 == 1:
                            A.limb("marmol", (0.45, 2.9, -0.45), (0.3, 5.9, -0.45), 0.05, 0.04, M_, 4)                                      # lance, reed with the sponge
                        elif k % 3 == 2:
                            A.lat("marmol", [(0.16, 0), (0.12, 0.6), (0.16, 1.2)], M_, 7, 0.35, -0.55, 3.6)                                 # the column
                        else:
                            A.ball("marmol", 0.1, 4.55, -0.62, 0.26, M_, 8, (1, 0.35, 1))                                               # the crown of thorns
                    else:
                        A.figure("marmol", 0, 2.4, 0, 3.3, M_, 180, robe=True, seg=7, la=((0.22, 0.66, 0.06), (0.2, 0.82, 0.12)), held="sword" if e < 0 else None)
            for z in (74.7, 102, 127.7, 153, 180):                            # the lamps
                u = -e * (z - zc); y = H(u)
                with A.at(0, u, BW - 0.2, y + 1.2):
                    A.lat("hierro", [(0.3, 0), (0.22, 0.35), (0.1, 0.6), (0.07, 2.6), (0.14, 2.7), (0.05, 2.8), (0.05, 3.0)], IRONC, 7); A.lat("glass", [(0.12, 3.0), (0.26, 3.55)], (0.86, 0.87, 0.80), 6); A.lat("hierro", [(0.3, 3.55), (0.12, 3.8), (0.0, 4.0)], IRONC, 6)
    U = np.linspace(BZ0 - 2.0, BZ1 + 2.0, 27)
    for z0, z1 in zip(U, U[1:]):
        y0, y1 = float(deck(z0)), float(deck(z1))
        for a, b, c, g in ((-BW + 0.45, -3.0, TRAV * 0.86, 0.13), (-3.0, 3.0, ROAD * 1.15, 0.0), (3.0, BW - 0.45, TRAV * 0.86, 0.13)):
            A.up("empedrado" if g == 0 else "suelo", [(bx(z0) + a, y0 + g, z0), (bx(z0) + b, y0 + g, z0), (bx(z1) + b, y1 + g, z1), (bx(z1) + a, y1 + g, z1)], c)
    clo = [(0.86, 0.86, 0.84), (0.75, 0.25, 0.2), (0.25, 0.4, 0.62), (0.88, 0.74, 0.35), (0.2, 0.22, 0.26), (0.45, 0.58, 0.45)]
    for k in range(34):
        z = R_.uniform(BZ0 + 2, BZ1 - 2); folk(bx(z) + R_.uniform(-3.8, 3.8), z, float(deck(z)) + 0.05, clo[k % 6])


if __name__ == "__main__":
    curtain(); drum(); apartments(); park(); passetto(); river(); bridge()
    A.save("Q486382", None, vary=0.14, freq=0.12, join={"tela": "hierro", "glass": "hierro", "madera": "jardin", "asfalto": "suelo", "empedrado": "suelo", "losas": "suelo", "bronce": "hierro"})
