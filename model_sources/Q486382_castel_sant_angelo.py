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
- Heights not mapped (±10 %), from photos on Commons scaled by the OSM widths: the statue about 5.5 m on a 2.3 m
  pedestal (top at 48.5 m), the bridge deck about 12 m over the low river, the angels about 3 m on 2.3 m pedestals,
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


def seg_box(a, b, w, y0, y1, c, off=0.0, ext=0.0):
    """A wall w thick along the segment a→b (x, z), from y0 to y1, shifted sideways by off (to the left of a→b)."""
    (xa, za), (xb, zb) = a, b
    L = math.hypot(xb - xa, zb - za)
    if L < 1e-6:
        return None
    m = box(L + 2 * ext, y1 - y0, w, c).T(0, y0, 0)
    ang = math.atan2(zb - za, xb - xa)
    m.R(0, -ang, 0)
    nx, nz = -(zb - za) / L, (xb - xa) / L
    return m.T((xa + xb) / 2 + nx * off, 0, (za + zb) / 2 + nz * off)


def line_wall(pts, w, y0, y1, c, off=0.0, joints=True):
    out = []
    for a, b in zip(pts, pts[1:]):
        out.append(seg_box(a, b, w, y0, y1, col(c), off))
    if joints:
        for p in pts[1:-1]:
            out.append(cyl(w / 2, w / 2, y1 - y0, col(c), 8).T(p[0], y0, p[1]))
    return [m for m in out if m is not None]


def merlons(pts, y0, h, c, w=0.8, mw=1.4, gap=1.3, off=0.0):
    """Square merlons along a polyline (on top of a parapet)."""
    out = []
    for (xa, za), (xb, zb) in zip(pts, pts[1:]):
        L = math.hypot(xb - xa, zb - za)
        n = int(L // (mw + gap))
        if n < 1:
            continue
        for k in range(n):
            t0 = (k * (mw + gap) + gap / 2) / L
            t1 = t0 + mw / L
            a = (xa + (xb - xa) * t0, za + (zb - za) * t0)
            b = (xa + (xb - xa) * t1, za + (zb - za) * t1)
            out.append(seg_box(a, b, w, y0, y0 + h, col(c), off))
    return [m for m in out if m is not None]


def ccw(P):
    P = [tuple(p) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def closed(P):
    P = ccw(P)
    return P + [P[0]]


def loft(P, y0, y1, k, c):
    """A roof over the plan P from y0 up to y1, shrinking towards its centre to the scale k (hip roof / pyramid)."""
    P = np.asarray(P, float)
    cen = P.mean(0)
    Q = cen + (P - cen) * k
    n = len(P)
    V, F = [], []
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(P[i][0], y0, P[i][1]), (P[j][0], y0, P[j][1]), (Q[j][0], y1, Q[j][1]), (Q[i][0], y1, Q[i][1])]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    side = Mesh(V, F, c)
    pts, tris = triangulate([tuple(q) for q in Q])
    top = Mesh([(p[0], y1, p[1]) for p in pts], tris[:, ::-1], c)
    m = merge([side, top])
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nr = np.cross(b - a, cc - a)
    ctr = (a + b + cc) / 3 - np.array([cen[0], y0 - 5.0, cen[1]])
    inward = np.einsum("ij,ij->i", nr, ctr) < 0
    m.f[inward] = m.f[inward][:, ::-1]
    return m


def prism_xy(poly, z0, z1, c):
    """A prism from an outline drawn in the (x, y) plane, from z0 to z1."""
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    ring = [tuple(p) for p in pts]
    area = sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = ring[i], ring[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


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


# ── The castle ──────────────────────────────────────────────────────────────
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


def bastion(P, top, par, mer, c=BRICK, seed=0):
    out = [tint(extrude(P, FOUND, top, BRICK, top_c=col(TRAV, 0.85)), c, seed)]
    out.append(extrude(offset(P, 0.15), top - 0.9, top - 0.6, col(TRAV)))                  # string course
    ring = closed(P)
    out += line_wall(ring, 0.7, top, par, col(c, 1.03), off=0.35)
    out += merlons(ring, par, mer - par, col(c, 1.04), w=0.7, off=0.35)
    return out


def castle():
    parts = []
    # the square curtain: walls 3.5 m thick to 15 m, parapets and merlons to 17.6 m
    inner = offset(SQ, -3.5)
    parts.append(tint(extrude(SQ, FOUND, 15.0, BRICK, holes=[inner], top_c=col(TRAV, 0.8)), BRICK, 11))
    parts.append(extrude(offset(SQ, 0.12), 6.0, 6.5, col(TRAV)))                              # cordon
    parts += line_wall(closed(SQ), 0.7, 15.0, 16.2, BRICK, off=0.35)
    parts += merlons(closed(SQ), 16.2, 1.4, BRICK * 1.03, w=0.7, off=0.35)
    parts += line_wall(closed(inner), 0.5, 15.0, 16.0, BRICK, off=-0.25)
    for P in corner_fill(inner, 46.0):                                                       # the filled corners
        parts.append(tint(extrude(P, 0.0, 15.0, BRICK, top_c=col(TRAV, 0.8)), BRICK_D, 12))
    # the four bastions
    parts += bastion(BAST_BL, 16.0, 17.1, 18.4, seed=13)
    parts += bastion(BAST_BR, 16.0, 17.1, 18.4, seed=14)
    parts += bastion(BAST_FL, 15.0, 16.1, 17.4, seed=15)
    parts += bastion(BAST_FR, 10.0, 11.0, 12.2, seed=16)
    for P in (BAST_BL, BAST_BR):                                                              # sentry rooms on the parapets
        cx, cz = np.mean(P, 0)
        for k in (2, 4, 6):
            p = np.array(P[k]); d = np.array((cx, cz)) - p
            d = d / np.linalg.norm(d)
            q = p + d * 3.5
            parts.append(B(q[0] - 2.0, q[0] + 2.0, 16.0, 18.0, q[1] - 2.0, q[1] + 2.0, col(BRICK, 1.02)))
            parts.append(loft(ngon(q[0], q[1], 2.8, 4, math.pi / 4), 18.0, 19.0, 0.2, col(ROOF)))
    # the arcade at the foot of the front-right bastion (dark arches)
    for a in np.linspace(-0.2, 2.2, 12):
        x, z = TOWER_FR[0] + 9.0 * math.cos(a), TOWER_FR[1] + 9.0 * math.sin(a)
        parts.append(cyl(0.9, 0.9, 3.3, DARK, 6).T(x, 0.3, z))
    # its round tower: machicolations and merlons
    tx, tz = TOWER_FR
    parts.append(tint(cyl(5.0, 5.0, 21.0 - FOUND, BRICK, 24).T(tx, FOUND, tz), BRICK, 17))
    parts.append(cyl(5.7, 5.7, 2.5, col(BRICK, 1.02), 24).T(tx, 20.5, tz))
    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
        parts.append(B(-0.5, 0.5, 19.2, 20.5, -0.4, 0.4, col(TRAV)).T(0, 0, 0).R(0, -a, 0).T(tx + 5.3 * math.cos(a), 0, tz + 5.3 * math.sin(a)))
        parts.append(quad(0, 0, 0, 0.9, 1.0, "+x", DARK, eps=0).R(0, -a, 0).T(tx + 5.72 * math.cos(a), 21.6, tz + 5.72 * math.sin(a)))
    ring = ngon(tx, tz, 5.4, 16)
    parts += merlons(closed(ring), 23.0, 1.8, BRICK, w=0.6, mw=1.0, gap=1.1)
    # the buildings of the courtyard
    for P, h, roof in COURT:
        parts.append(tint(extrude(P, 0.0, h, OCHRE if h > 12 else BRICK, top_c=col(TRAV, 0.8)), OCHRE if h > 12 else BRICK_D, int(h * 7)))
        if roof == "roof":
            parts.append(loft(P, h, h + 2.0, 0.45, col(ROOF)))
    # the courtyard floor, the gate and its passage through the front curtain
    parts.append(cap(inner, 0.12, col(GRAVEL, 0.95), holes=[ngon(0, 0, 35.3, 40)]))
    parts.append(B(-3.6, 1.5, 0.0, 5.0, 41.0, 44.3, DARK))
    parts.append(B(-4.6, 2.5, 5.0, 6.3, 43.0, 44.2, col(TRAV)))
    return parts


# ── The drum and the papal apartments ───────────────────────────────────────
def drum():
    parts = []
    # the Roman plinth round the drum, to 5 m
    parts.append(tint(lathe([(35.3, FOUND), (35.3, 4.6), (34.9, 5.0), (0.0, 5.0)], TRAV * 0.86, 64), TRAV * 0.86, 21))
    # the drum: stripped core, a travertine band, brick, the corbelled gallery and its coping
    body = lathe([(32.6, 4.9), (32.6, 18.0)], TUFA, 72)
    parts.append(tint(body, TUFA, 22, amp=0.22, freq=0.15))
    parts.append(lathe([(32.75, 18.0), (32.75, 18.9)], col(TRAV), 72))
    parts.append(tint(lathe([(32.6, 18.9), (32.6, 24.6)], DRUM_B, 72), DRUM_B, 23))
    parts.append(lathe([(32.8, 20.6), (32.8, 21.0)], col(TRAV), 72))
    parts.append(lathe([(32.6, 24.6), (33.7, 25.4), (33.7, 26.6)], col(TRAV, 0.95), 72))
    for k in range(72):                                                                    # the row of little arches
        a = 2 * math.pi * (k + 0.5) / 72
        parts.append(quad(0, 0, 0, 1.6, 0.9, "+x", DARK, eps=0).R(0, -a, 0).T(33.75 * math.cos(a), 26.0, 33.75 * math.sin(a)))
    parts.append(tint(lathe([(33.7, 26.6), (33.7, 31.0), (33.9, 31.0), (33.9, 32.0), (31.6, 32.0), (31.6, 22.0)], DRUM_P, 72),
                      DRUM_P, 24))
    for k in range(36):                                                                    # windows of the gallery
        a = 2 * math.pi * (k + 0.25) / 36
        if abs(math.sin(a) - 1) < 0.05:
            continue
        parts.append(quad(0, 0, 0, 1.0, 1.3, "+x", DARK, eps=0).R(0, -a, 0).T(33.75 * math.cos(a), 28.6, 33.75 * math.sin(a)))
    parts.append(cap(ngon(0, 0, 31.6, 72), 22.0, col(TRAV, 0.78)))
    parts.append(tint(lathe([(31.6, 30.6), (29.6, 31.4)], ROOF, 72), ROOF, 25))         # the roof of the gallery
    # the buildings on the drum
    for P, h, roof in DRUM_TOP:
        c = PINK if h > 29 else OCHRE
        parts.append(tint(extrude(P, 21.5, h, c, top_c=col(TRAV, 0.85)), c, int(h * 11)))
        if roof == "roof":
            inn = offset(P, -2.2)
            parts.append(extrude(P, h, h + 0.6, col(ROOF)))
            parts.append(extrude(inn, h + 0.6, h + 1.8, col(ROOF, 0.95)))
    # the spine of the apartments: north block, middle block, the core with the terrace, the front block
    parts.append(tint(extrude(N_BLOCK, 21.5, 36.0, OCHRE, top_c=col(TRAV)), OCHRE, 31))
    parts.append(loft(N_BLOCK, 36.0, 37.6, 0.55, col(ROOF)))
    parts.append(tint(extrude(MID_BLOCK, 21.5, 42.0, BRICK, top_c=col(TRAV)), BRICK * 1.06, 32))
    parts.append(loft(MID_BLOCK, 42.0, 43.2, 0.5, col(ROOF)))
    parts.append(tint(extrude(CORE, 21.5, 41.0, OCHRE, top_c=col(TRAV, 0.88)), OCHRE * 0.97, 33))
    parts += line_wall(closed(CORE), 0.8, 41.0, 42.0, OCHRE, off=0.4)
    parts += merlons(closed(CORE), 42.0, 1.0, BRICK, w=0.8, mw=2.2, gap=1.4, off=0.4)
    # the front block with the Loggia of Julius II: OSM gives it 35.5–37 m, the photos from the bridge show three
    # floors over the gallery of the drum and its top level with the terrace (41 m)
    FB = [(8.6, 7.9), (-8.3, 7.6), (-8.8, 27.1), (-8.9, 32.1), (-6.9, 32.8), (-0.9, 33.5), (5.4, 33.1), (8.2, 32.5)]
    parts.append(tint(extrude(FB, 21.5, 40.5, DRUM_P * 1.02, top_c=col(TRAV, 0.85)), DRUM_P * 1.02, 34))
    parts.append(extrude(offset(FB, 0.25), 37.4, 37.9, col(TRAV)))                          # cornice
    parts += line_wall(closed(FB), 0.6, 40.5, 41.6, DRUM_P, off=0.3)
    zf = lambda x: float(np.interp(x, [-8.9, -6.9, -0.9, 5.4, 8.2], [32.1, 32.8, 33.5, 33.1, 32.5])) + 0.05
    for x in (-5.9, 5.9):
        parts.append(quad(x, 30.0, zf(x), 1.1, 2.0, "+z", DARK))
        parts.append(quad(x * 0.5, 39.0, zf(x * 0.5), 0.9, 0.8, "+z", DARK))
    for x in (-5.9, -1.95, 1.95, 5.9):
        parts.append(quad(x, 35.1, zf(x), 1.1, 2.2, "+z", DARK))
    parts.append(quad(0.0, 29.9, zf(0.0), 6.0, 3.0, "+z", DARK))                            # the loggia
    for x in (-1.0, 1.0):
        parts.append(B(x - 0.2, x + 0.2, 28.4, 31.4, zf(x) - 0.3, zf(x) + 0.15, col(TRAV)))
    parts.append(B(-3.3, 3.3, 31.4, 31.8, zf(0) - 0.3, zf(0) + 0.2, col(TRAV)))
    for y in (34.0, 37.0):
        for z in (12.0, 17.0, 22.0, 27.0):
            parts.append(quad(8.8, y, z, 1.0, 1.6, "+x", DARK))
            parts.append(quad(-8.9, y, z, 1.0, 1.6, "-x", DARK))
    for P, ys in ((N_BLOCK, (25.0, 28.5, 32.0)), (MID_BLOCK, (25.0, 29.0, 33.0, 37.0)), (CORE, (36.0, 38.5))):
        x0, x1 = min(p[0] for p in P), max(p[0] for p in P)
        z0, z1 = min(p[1] for p in P), max(p[1] for p in P)
        for y in ys:
            for t in (0.25, 0.5, 0.75):
                z = z0 + (z1 - z0) * t
                parts.append(quad(x1 + 0.02, y, z, 1.0, 1.5, "+x", DARK))
                parts.append(quad(x0 - 0.02, y, z, 1.0, 1.5, "-x", DARK))
    # the entrance building on the front of the drum
    parts.append(tint(extrude(ENTRANCE, 0.0, 17.0, BRICK, top_c=col(TRAV)), BRICK, 36))
    parts.append(loft(ENTRANCE, 17.0, 19.0, 0.4, col(ROOF)))
    # the bell of the Misericordia in its little iron frame, on the terrace
    parts.append(B(-6.5, -5.9, 41.0, 44.0, -7.5, -6.9, DARK)); parts.append(B(-4.1, -3.5, 41.0, 44.0, -7.5, -6.9, DARK))
    parts.append(B(-6.5, -3.5, 43.8, 44.2, -7.5, -6.9, DARK))
    parts.append(lathe([(0.0, 0.0), (0.7, 0.0), (0.45, 0.9), (0.0, 1.0)], BRONZE, 10).T(-5.0, 42.6, -7.2))
    parts += angel(0.6, 41.0, -1.0)
    return parts


def wing(side, c, s=1.0):
    """A flat wing raised behind the back, its tip up and out (side −1 left, +1 right)."""
    P = [(0, 0), (0.35, 0.5), (0.9, 1.6), (1.3, 2.7), (1.2, 2.9), (0.75, 2.2), (0.35, 1.4), (0.05, 0.55)]
    m = prism_xy([(side * x * s, y * s) for x, y in P], -0.08, 0.08, c)
    if side < 0:
        m.f = m.f[:, ::-1]
    return m


def angel(x, y, z):
    """Verschaffelt's bronze Archangel Michael sheathing his sword, on its pedestal, facing +z."""
    out = [B(x - 1.3, x + 1.3, y, y + 0.4, z - 1.3, z + 1.3, col(TRAV)),
           B(x - 1.0, x + 1.0, y + 0.4, y + 2.0, z - 1.0, z + 1.0, col(TRAV, 0.97)),
           B(x - 1.2, x + 1.2, y + 2.0, y + 2.3, z - 1.2, z + 1.2, col(TRAV))]
    y0 = y + 2.3
    out.append(lathe([(0.0, 0.0), (0.8, 0.0), (0.75, 0.3), (0.55, 1.2), (0.45, 2.2), (0.5, 2.7), (0.42, 3.1), (0.2, 3.35),
                      (0.0, 3.4)], BRONZE, 14).S(1.0, 1.0, 0.8).T(x, y0, z))
    out.append(sphere(0.33, BRONZE, 10, 6).T(x, y0 + 3.75, z + 0.05))
    for s in (-1, 1):
        w = wing(s, BRONZE, 0.95)
        w.R(0.25, 0, 0).T(x + s * 0.25, y0 + 2.2, z - 0.35)
        out.append(w)
    out.append(tube([(x + 0.4, y0 + 3.0, z), (x + 0.9, y0 + 3.2, z + 0.3), (x + 1.15, y0 + 3.55, z + 0.45)], 0.13, BRONZE, 6))
    out.append(tube([(x + 1.15, y0 + 3.55, z + 0.45), (x + 0.6, y0 + 2.4, z + 0.5)], 0.06, BRONZE, 5))     # the sword
    out.append(tube([(x - 0.4, y0 + 3.0, z), (x - 0.6, y0 + 2.3, z + 0.35)], 0.13, BRONZE, 6))
    return out


# ── The park, the moat and the pentagonal enceinte ──────────────────────────
INTERIOR = PENTA[::-1] + PARK_FRONT[::-1][:-1]             # from the west end round the back to the east end, then the front
PSIDE = 1.0 if ring_area(PENTA) > 0 else -1.0               # the side of the enceinte's line where the park is
CSIDE = 1.0 if ring_area(COUNTER) > 0 else -1.0             # the side of the counterscarp's line where the moat is


def level(x, z):
    return 0.0 if inside((x, z), INTERIOR) else MOAT


def park():
    parts = []
    moat = PENTA + COUNTER
    parts.append(tint(extrude(moat, MOAT - 3.0, MOAT, GRASS_D), GRASS_D, 41, amp=0.12, freq=0.05))
    parts.append(tint(cap(INTERIOR, 0.0, GRASS), GRASS, 42, amp=0.12, freq=0.04))
    parts += [m for m in [walls(INTERIOR, FOUND, 0.0, col(GRASS_D, 0.8))]]
    # the walls of the enceinte: 2.5 m thick, from the moat to a parapet 1.2 m over the park
    parts += [tint(m, WALL_P, 43, amp=0.12) for m in line_wall(PENTA, 2.5, MOAT - 3.0, 0.6, WALL_P, off=PSIDE * 1.25)]
    parts += line_wall(PENTA, 0.6, 0.6, 1.3, col(TRAV, 0.9), off=PSIDE * 0.3)
    parts += line_wall(PENTA, 0.4, -1.6, -1.2, col(TRAV, 0.9), off=-PSIDE * 0.15)       # the cordon
    # the counterscarp, with a low parapet over the moat
    parts += [tint(m, WALL_P * 0.95, 44, amp=0.12) for m in line_wall(COUNTER, 1.2, MOAT - 3.0, 0.8, WALL_P, off=-CSIDE * 0.6)]
    # gravel paths: round the castle and along the wooded strips
    parts.append(extrude(offset(SQ, 9.0), 0.02, 0.08, col(GRAVEL), holes=[offset(SQ, 3.0)]))
    # trees: umbrella pines, holm oaks and cypresses in the wooded strips of the park
    for i, P in enumerate(WOODS):
        xs = [p[0] for p in P]; zs = [p[1] for p in P]
        for k in range(400):
            x, z = rng.uniform(min(xs), max(xs)), rng.uniform(min(zs), max(zs))
            if not inside((x, z), P):
                continue
            if rng.random() > 0.13:
                continue
            kind = rng.choice(["pine", "oak", "cypress"], p=[0.45, 0.35, 0.2])
            parts += tree(x, z, level(x, z), kind, 1000 + i * 100 + k)
    return parts


def blob(cx, cy, cz, r, flat, c, seed, seg=8, rings=5):
    m = sphere(r, c, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.3, 1.2 / r, seed)
    m.T(cx, cy, cz)
    cc = np.asarray(c, float)
    lo = cy - r * flat

    def sh(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.7 + 0.4 * t + 0.14 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, cc), 0, 1)
    return m.paint(sh)


def tree(x, z, y, kind, seed):
    r = np.random.default_rng(seed)
    BARK = (0.36, 0.29, 0.22)
    if kind == "pine":                      # stone pine: a bare leaning trunk and a flat umbrella crown
        h = r.uniform(13, 18)
        lean = r.normal(0, 0.8, 2)
        top = (x + lean[0], y + h * 0.78, z + lean[1])
        out = [tube([(x, y, z), top], 0.3, BARK, 6)]
        for k in range(3):
            a = r.uniform(0, 2 * math.pi); d = r.uniform(0.5, 2.5)
            out.append(blob(top[0] + d * math.cos(a), top[1] + r.uniform(0.3, 1.2), top[2] + d * math.sin(a),
                            r.uniform(3.2, 4.4), 0.38, (0.21, 0.32, 0.17), seed + k))
        return out
    if kind == "cypress":
        h = r.uniform(10, 15)
        return [lathe([(0.0, 0.0), (0.9, 0.8), (1.1, h * 0.35), (0.8, h * 0.7), (0.0, h)], (0.15, 0.25, 0.14), 8).T(x, y, z)]
    h = r.uniform(8, 12)                    # holm oak
    out = [tube([(x, y, z), (x, y + h * 0.4, z)], 0.3, BARK, 6)]
    for k in range(3):
        a = r.uniform(0, 2 * math.pi); d = r.uniform(0.5, 1.8)
        out.append(blob(x + d * math.cos(a), y + h * r.uniform(0.55, 0.75), z + d * math.sin(a), r.uniform(2.6, 3.4), 0.8,
                        (0.20, 0.29, 0.16), seed + k))
    return out


def passetto():
    """The Passetto di Borgo, as a stub: a wall 3 m thick with blind arches, its walkway at 12 m and merlons."""
    parts = []
    base = lambda p: MOAT - 3.0 if level(*p) < 0 else FOUND
    for a, b in zip(PASSETTO, PASSETTO[1:]):
        parts.append(tint(seg_box(a, b, 3.0, MOAT - 3.0, 12.0, BRICK_D), BRICK_D, 51))
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = int(L // 7.0)
        for k in range(n):
            t = (k + 0.5) / n
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            yb = level(*p)
            for s in (-1, 1):
                d = s * 1.53
                nx, nz = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
                q = seg_box((p[0] - (b[0] - a[0]) / L * 2.2, p[1] - (b[1] - a[1]) / L * 2.2),
                            (p[0] + (b[0] - a[0]) / L * 2.2, p[1] + (b[1] - a[1]) / L * 2.2), 0.05, yb + 0.5, yb + 7.5, DARK,
                            off=d)
                parts.append(q)
    parts += line_wall(PASSETTO, 0.5, 12.0, 12.9, BRICK_D, off=1.25)
    parts += line_wall(PASSETTO, 0.5, 12.0, 12.9, BRICK_D, off=-1.25)
    parts += merlons(PASSETTO, 12.9, 1.2, BRICK_D, w=0.5, off=1.25)
    parts += merlons(PASSETTO, 12.9, 1.2, BRICK_D, w=0.5, off=-1.25)
    return parts


# ── The Tiber, its embankments and the bridge ───────────────────────────────
def river():
    parts = []
    # no water surface: the game draws the river. The roads along the walls (Lungotevere), so that the ground
    # behind the walls is at their top
    north = clip_x(PARK_FRONT, *XR)
    land_n = [(x, z - 3.0) for x, z in N_WALL]
    parts.append(extrude(land_n + north[::-1], FOUND, STREET + 0.03, col(ROAD), top_c=col(ROAD)))
    land_s = [(x, z + 3.0) for x, z in S_WALL]
    far_s = [(x, z + 18.0) for x, z in S_WALL]
    parts.append(extrude(land_s + far_s[::-1], FOUND, STREET + 0.03, col(ROAD), top_c=col(ROAD)))
    bank = Mesh([(x, STREET + 0.03, z + 18.0) for x, z in far_s] + [(x, STREET - 6.0, z + 28.0) for x, z in S_WALL], c=GRASS_D)
    n = len(far_s)
    bank.f = np.array([(i, i + 1, n + i + 1) for i in range(n - 1)] + [(i, n + i + 1, n + i) for i in range(n - 1)])
    parts.append(tint(bank, GRASS_D, 64, amp=0.1))
    for wall, wat, s in ((N_WALL, N_WATER, -1), (S_WALL, S_WATER, 1)):
        q = wall + wat[::-1]
        parts.append(tint(extrude(q, W - 1.0, QUAY_Y, MUD), MUD, 62 + s, amp=0.16, freq=0.05))
        # the paved quay along the foot of the wall
        parts += line_wall(wall, 5.0, QUAY_Y - 0.5, QUAY_Y + 0.15, QUAY, off=-s * 2.5)
        # the wall itself (the side facing the river is the face of the line), parapet on top
        off = s * 1.5
        for m in line_wall(wall, 3.0, W - 3.0, STREET, EMBANK, off=off):
            m.c = np.where((m.v[:, 1] < QUAY_Y + 3.0)[:, None], EMBANK_D, EMBANK) * (0.95 + 0.1 * fbm(m.v, 0.2, 63, 2)[:, None])
            parts.append(m)
        parts += line_wall(wall, 0.6, STREET, STREET + 1.1, col(TRAV, 0.92), off=s * 0.3)
    return parts


def to_model(m):
    """Bridge pieces are built with x along the bridge (u = z) and z across it (v): put them in place."""
    u, y, v = m.v[:, 0].copy(), m.v[:, 1].copy(), m.v[:, 2].copy()
    m.v = np.stack([bx(u) + v, y, u], 1)
    m.f = m.f[:, ::-1]
    return m


def arch_shape(z0, z1, n=18):
    zc, rx = (z0 + z1) / 2, (z1 - z0) / 2
    crown = float(deck(zc)) - 1.8
    spring = max(W + 1.2, crown - rx)
    ry = crown - spring
    return [(zc - rx * math.cos(t), spring + ry * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)], spring


def bridge():
    parts = []
    top = [(u, float(deck(u))) for u in np.linspace(BZ0 - 2.0, BZ1 + 2.0, 40)]
    bot = []
    for z0, z1 in reversed(SPANS):
        arc, sp = arch_shape(z0, z1)
        bot += [(z1, W - 4.0), (z1, sp)] + arc[::-1][1:-1] + [(z0, sp), (z0, W - 4.0)]
    poly = top + [(BZ1 + 2.0, W - 4.0)] + bot[1:-1] + [(BZ0 - 2.0, W - 4.0)]
    body = prism_xy(poly, -BW, BW, BRIDGE_C)
    tint(body, BRIDGE_C, 71, amp=0.12)
    parts.append(to_model(body))
    # the archivolts and the string course
    for z0, z1 in SPANS:
        arc, sp = arch_shape(z0, z1)
        zc = (z0 + z1) / 2
        out = [(zc + (p[0] - zc) * 1.09, sp + (p[1] - sp) * 1.07 + 0.0) for p in arc]
        ring = out + arc[::-1]
        parts.append(to_model(prism_xy(ring, -BW - 0.08, BW + 0.08, col(BRIDGE_C, 1.05))))
    band = [(u, float(deck(u)) - 0.75) for u in np.linspace(BZ0, BZ1, 30)]
    band += [(u, float(deck(u)) - 0.4) for u in np.linspace(BZ1, BZ0, 30)]
    parts.append(to_model(prism_xy(band, -BW - 0.2, BW + 0.2, col(BRIDGE_C, 1.06))))
    # the parapets: stone posts and iron grilles
    for s in (-1, 1):
        wall = [(u, float(deck(u))) for u in np.linspace(BZ0, BZ1, 30)]
        wall += [(u, float(deck(u)) + 0.35) for u in np.linspace(BZ1, BZ0, 30)]
        parts.append(to_model(prism_xy(wall, *sorted((s * (BW - 0.5), s * BW)), col(BRIDGE_C, 1.04))))
        cope = [(u, float(deck(u)) + 1.0) for u in np.linspace(BZ0, BZ1, 30)]
        cope += [(u, float(deck(u)) + 1.2) for u in np.linspace(BZ1, BZ0, 30)]
        parts.append(to_model(prism_xy(cope, *sorted((s * (BW - 0.55), s * BW)), col(BRIDGE_C, 1.06))))
        grille = [(u, float(deck(u)) + 0.35) for u in np.linspace(BZ0, BZ1, 30)]
        grille += [(u, float(deck(u)) + 1.0) for u in np.linspace(BZ1, BZ0, 30)]
        parts.append(to_model(prism_xy(grille, *sorted((s * (BW - 0.3), s * (BW - 0.22))), DARK)))
        for u in np.arange(BZ0 + 1.0, BZ1, 2.6):
            parts.append(to_model(B(u - 0.25, u + 0.25, float(deck(u)) + 0.3, float(deck(u)) + 1.05,
                                    *sorted((s * (BW - 0.5), s * BW)), col(BRIDGE_C, 1.03))))
    # the piers: pointed cutwaters upstream (+v), platforms and pilasters downstream (−v)
    for (z0, z1, apex), (p0, p1, pv), (q0, q1) in zip(CUTWATER, PLATFORM, PIERS):
        zc = (q0 + q1) / 2
        cw = [(BW - 0.2, z0), (apex, zc), (BW - 0.2, z1)]
        m = extrude([(v, u) for v, u in cw], W - 4.0, W + 6.0, BRIDGE_C)
        m.v = m.v[:, [2, 1, 0]]; m.f = m.f[:, ::-1]
        parts.append(to_model(tint(m, BRIDGE_C * 0.95, 72)))
        capm = loft([(v, u) for v, u in cw], W + 6.0, W + 8.0, 0.15, col(BRIDGE_C))
        capm.v = capm.v[:, [2, 1, 0]]; capm.f = capm.f[:, ::-1]
        parts.append(to_model(capm))
        parts.append(to_model(B(p0, p1, W - 4.0, W + 1.6, pv, -BW + 0.2, col(BRIDGE_C, 0.92))))
        for s in (-1, 1):
            parts.append(to_model(B(zc - 2.4, zc + 2.4, W, float(deck(zc)) - 0.4, *sorted((s * BW, s * (BW + 1.3))),
                                    col(BRIDGE_C, 1.0))))
    # the abutments in the embankment walls
    for u0, u1 in ((BZ0 - 4.0, BZ0 + 0.5), (BZ1 - 0.5, BZ1 + 4.0)):
        parts.append(to_model(B(u0, u1, W - 4.0, float(deck(u0)) - 0.4, -BW - 1.3, BW + 1.3, col(EMBANK))))
    # the statues: Bernini's angels over the piers and at the castle end, Saints Peter and Paul at the city end
    for i, u in enumerate([BZ0 + 3.0] + [(a + b) / 2 for a, b in PIERS] + [BZ1 - 3.0]):
        for s in (-1, 1):
            y = float(deck(u))
            v = s * (BW + 0.2)
            parts.append(to_model(B(u - 0.85, u + 0.85, y, y + 2.3, v - 0.85, v + 0.85, col(BRIDGE_C, 1.05))))
            parts.append(to_model(B(u - 1.0, u + 1.0, y + 2.1, y + 2.35, v - 1.0, v + 1.0, col(BRIDGE_C, 1.08))))
            parts += [to_model(p) for p in statue(u, y + 2.35, v, winged=(i < 5), seed=80 + i * 2 + s)]
    return parts


def statue(u, y, v, winged=True, seed=0):
    r = np.random.default_rng(seed)
    out = [lathe([(0.0, 0.0), (0.55, 0.0), (0.5, 0.4), (0.38, 1.4), (0.33, 2.1), (0.36, 2.4), (0.2, 2.6), (0.0, 2.65)],
                 MARBLE, 10).T(u, y, v)]
    out.append(sphere(0.21, MARBLE, 8, 5).T(u, y + 2.85, v))
    if winged:
        for s in (-1, 1):
            w = wing(s, MARBLE, 0.7)
            w.R(0.2 * np.sign(v), 0, 0).T(u + s * 0.15, y + 1.4, v - 0.3 * np.sign(v))
            out.append(w)
    a = r.uniform(-0.5, 0.5)
    out.append(tube([(u, y + 2.1, v), (u + 0.5 * math.cos(a), y + 2.9, v + 0.3 * math.sin(a))], 0.08, MARBLE, 5))  # an arm holding its emblem
    return out


def main():
    out = ROOT / "models" / "Q486382"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(castle() + drum() + park() + passetto() + river() + bridge())
    tris, size = write_glb(out / "model.glb", [("castel_sant_angelo", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
