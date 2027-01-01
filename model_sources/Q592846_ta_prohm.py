"""
Ta Prohm (Q592846), Angkor, Siem Reap, Cambodia — the royal monastery of Jayavarman VII, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: founded in 1186 (stele) by the Khmer king Jayavarman VII (died c. 1218) as the Buddhist monastery
Rajavihara, enlarged until the late 13th century; the architects are not known. Public domain.

What is modelled (a flat temple of five enclosures, left by the EFEO as it was found, under the forest):
- The five enclosures as the forest left them: the outer laterite wall (about 1000 × 650 m) with its two gates with faces
  and its two ruined ones; the fourth wall with its rows of laterite cells, its moats and swamps; the Hall of Dancers.
- The three galleried enclosures: lengths of gallery that stand and lengths fallen into heaps of blocks, the corner towers
  and gopuras, whole or broken, the sanctuary, the satellite temples, the library and the small shrines.
- The silk-cotton trees and strangler figs (at the trees of OpenStreetMap and the photographs) with the roots that run over
  the roofs and down the walls, and the forest round them; visitors. Built with tools/khmerkit.py.
- Not modelled: the props and walkways of the restoration, the interiors; which lengths are fallen is approximate.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap, turned by 2.5° to the axes of the temple (long axes of ways 228146902, 228147026: 87.4–87.5°).
- Heights estimated on Commons photographs (±20–30 %): galleries 3.5–4 m to the eaves and 5–5.8 m to the ridge;
  the central sanctuary 14 m; the towers of the gopuras 11–13 m; the face towers of the outer gopuras 13 m;
  corner towers 9–11 m; the outer wall 3 m (OSM height); the wall of the fourth enclosure 3.2 m.
Grey sandstone weathered with dark lichen and green moss; laterite walls, reddish brown.

Axes (docs/MODEL_SPEC.md): +Y up, the main (east) front faces +Z (heading 87.5°), +X points north (2.5° west of
north). Origin at the central sanctuary.

    python model_sources/Q592846_ta_prohm.py   -> models/Q592846/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import khmerkit as H  # noqa: E402
import ottokit as O  # noqa: E402
import townkit as K  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm  # noqa: E402

QID = "Q592846"
GX0, GX1, GZ0, GZ1 = -158.6, 157.8, -161.0, 172.2
CELLS = [  # (x, z, size along x, size along z) — OSM buildings 228146911…228147012
    (-108.1, -108.0, 4.0, 6.9), (-107.9, 117.8, 4.0, 6.9), (106.7, -108.2, 4.0, 6.9), (106.9, 117.5, 4.0, 6.9)]
V_WALL = [  # OSM ways 205583457, 447853604, 447853828, 651418495 (x, z)
    [(-5.0, -411.6), (-5.0, -417.6), (-27.3, -417.6), (-328.8, -420.2), (-334.1, 591.6), (-15.2, 593.7), (-9.0, 593.7)],
    [(14.6, -411.6), (14.6, -417.5), (31.3, -417.4), (324.0, -413.3), (323.4, 6.0)],
    [(323.4, -5.0), (318.6, 446.4)],
    [(124.8, 594.0), (19.1, 594.5), (10.0, 594.5)],
    [(-336.0, -10.0), (-336.0, 2.0)],
]
V_RUIN = [(318.6, 446.4), (318.1, 592.7), (215.7, 592.9), (124.8, 594.0)]   # OSM 651418496, ruined
FOOTPRINT = [(GX0 - 1, GZ0 - 1), (GX1 + 1, GZ0 - 1), (GX1 + 1, GZ1 + 1), (GX0 - 1, GZ1 + 1)]   # the temple and its moats


H.LITE, H.RIB, H.FEW = True, 3.4, True
H.RNG = np.random.default_rng(1186)
H.STONE = np.array((0.56, 0.545, 0.475))
H.LIGHT = np.array((0.65, 0.625, 0.54))
H.ROOF = np.array((0.44, 0.45, 0.385))
S, M, ST, LAT = "sillares", "mamposteria", H.STONE, np.array((0.52, 0.345, 0.25))
EARTH, LITTER, GRASS = np.array((0.60, 0.45, 0.32)), np.array((0.43, 0.35, 0.24)), np.array((0.34, 0.42, 0.20))
GR = 0.35                                                       # the forest floor
PALE, FIG = (0.74, 0.70, 0.60), (0.58, 0.53, 0.45)
WET = [(-150.5, 149.7, -153.0, -119.5), (-150.5, 149.7, 130.8, 164.1), (-150.5, -117.4, -119.5, 130.8), (116.6, 149.7, -119.5, 130.8),
       (-96.9, -27.6, -96.9, -75.8), (-96.9, -75.8, -75.8, 85.3), (-96.9, -71.2, 85.3, 106.4), (29.3, 95.9, -97.0, -75.9), (74.8, 95.9, -75.9, 85.1),
       (53.8, 95.9, 85.1, 106.2), (-64.6, -45.3, 85.2, 106.3), (29.0, 48.3, 85.1, 106.2)]


TREES = [  # x, z, base, height, fig?, the axis of the gallery it stands on, its width
         (-0.6, 175.2, 0.2, 39, 0, 0, 0), (9.5, 142.5, 0.3, 36, 0, 0, 0), (-32.7, -14.6, 0.3, 37, 0, 0, 0), (-42.0, -3.6, 4.4, 23, 1, "z", 2.5), (2.3, -42.0, 5.0, 41, 0, "z", 3.6), (19.0, -33.0, 0.3, 35, 0, 0, 0),
         (15.4, -83.5, 0.3, 37, 0, 0, 0), (8.0, 123.2, 5.6, 31, 0, "x", 4.6), (10.6, 51.0, 0.3, 39, 0, 0, 0), (-9.0, -21.9, 5.0, 27, 1, "x", 3.4), (-17.9, 37.8, 0.3, 34, 0, 0, 0), (47.1, 26.0, 4.9, 36, 0, "z", 3.2),
         (-47.1, -21.0, 4.9, 23, 1, "z", 3.2), (31.0, 64.5, 0.3, 33, 0, 0, 0), (-58.0, 42.0, 0.3, 35, 0, 0, 0), (21.0, -47.4, 4.9, 22, 1, "x", 3.2), (-22.9, -12.0, 5.2, 30, 0, "z", 3.4), (-47.1, 40.0, 4.9, 32, 0, "z", 3.2),
         (36.0, -11.0, 4.5, 21, 1, "x", 2.5), (-28.0, 56.4, 4.9, 34, 0, "x", 3.2)]


def heap(x, z, r, n, seed, y=GR, c=ST, size=1.0, mat=S):
    """A pile of fallen blocks, higher in the middle."""
    E.rocks(mat, n, lambda R: (lambda a, q: (x + r * q * math.cos(a), y + 0.55 * r * (1 - q) * R.uniform(0.2, 1), z + r * q * math.sin(a)))(R.uniform(0, 6.28), math.sqrt(R.random())), size, c, seed)


def gal(a, b, y, W, ye, yr, centre=(0, 0), intact=0.7, aisle=0.0, out="pillars", back="wall", piece=8.5, ends=(False, False)):
    """A gallery whose centre line runs from a to b: lengths that stand, and lengths that have fallen into a heap of blocks."""
    R = H.RNG
    a, b = np.array(a, float), np.array(b, float)
    L = math.dist(a, b)
    t = (b - a) / L
    o = np.array((t[1], -t[0]))
    if np.dot(o, (a + b) / 2 - np.array(centre)) < 0:
        o = -o
    if np.dot(b - a, (o[1], -o[0])) < 0:
        a, b, t = b, a, -t
    n = max(1, round(L / piece))
    up = [R.random() < intact for _ in range(n)]
    for k in range(n):                                              # what carries a tree still stands
        m = a + t * L * (k + 0.5) / n
        up[k] = up[k] or any(g[5] and math.dist(m, g[:2]) < piece * 0.5 + 2.5 and abs(np.dot(np.array(g[:2]) - m, o)) < 2 for g in TREES)
    i = 0
    H.plinth(H.K.ccw([tuple(p + o * s) for p, s in ((a, W / 2 + aisle + 0.3), (b, W / 2 + aisle + 0.3), (b, -W / 2 - 0.3), (a, -W / 2 - 0.3))]), GR - 0.1, y, top=H.LIGHT * 0.8, k=0.7, found=0.9)
    while i < n:
        j = i
        while j < n and up[j] == up[i]:
            j += 1
        p, q = a + t * L * i / n, a + t * L * j / n
        if up[i]:
            H.gallery(tuple(p + o * W / 2), tuple(q + o * W / 2), y, W, ye, yr, out=out, back=back, aisle=aisle, step=4.2, rib=1.1, lost=0.10, ends=(i > 0 or ends[0], j < n or ends[1]), crest=False)
        else:
            sd = int(R.integers(1 << 20))
            E.ruin(S, [tuple(p - o * (W / 2 - 0.3)), tuple(q - o * (W / 2 - 0.3))], 0.7, y, 0.7, ye - y, ST, sd, seg=3.6, found=0.1, gap=0.08)
            for k in range(int((j - i) * piece / 4.2)):
                u = p + (q - p) * (k + 0.5) / ((j - i) * piece / 4.2) + o * (W / 2 - 0.3)
                h = R.uniform(0.5, ye - y - 0.3)
                if R.random() < 0.5:
                    H.pillar(u[0], u[1], y, y + h, 0.27, H.LIGHT * 0.95, base=False)
                else:
                    with at(R.uniform(0, 180), u[0], u[1], y):
                        bx(S, -1.3, 1.3, 0, 0.5, -0.27, 0.27, H.tone(ST, 0.1), "xXzZY")
            m = (p + q) / 2
            k = max(1, round(math.dist(p, q) / 5))
            for e in range(k):
                c = p + (q - p) * (e + 0.5) / k + o * R.uniform(-1, W * 0.6)
                heap(c[0], c[1], 2.6, 5, sd + e, y, size=1.35)
        i = j


def ring(x0, x1, z0, z1, y, W, ye, yr, intact, aisle=0.0, gx=0.0, gz=0.0, cx=0.0, cz=0.0, back="wall"):
    """Galleries round a rectangle of centre lines, open for the gopuras (half widths gx on the z sides, gz on the x sides)."""
    C = ((x0 + x1) / 2, (z0 + z1) / 2)
    e = W / 2 + 0.3
    for z in (z0, z1):
        for p, q in (((x0 + e, z), (cx - gx, z)), ((cx + gx, z), (x1 - e, z))) if gx else (((x0 + e, z), (x1 - e, z)),):
            gal(p, q, y, W, ye, yr, C, intact, aisle, back=back)
    for x in (x0, x1):
        for p, q in (((x, z0 + e), (x, cz - gz)), ((x, cz + gz), (x, z1 - e))) if gz else (((x, z0 + e), (x, z1 - e)),):
            gal(p, q, y, W, ye, yr, C, intact, aisle, back=back)


def pav(x, z, y, L, hw, ye, yr, top=None, w=2.2, trunc=1.0, arms=(0, 90, 180, 270), porch=0.0, tiers=5, c=None):
    """A cruciform pavilion on its base, with its tower, whole or broken."""
    m = max(L) if isinstance(L, (tuple, list)) else L
    P = H.cross(x, z, *((L[arms.index(90)], L[arms.index(0)]) if isinstance(L, (tuple, list)) else (L, L)), hw, hw)
    H.plinth(H.grown(P, 0.5), GR - 0.1, y, top=H.LIGHT * 0.8, k=0.7, found=0.9)
    g = H.pavilion(x, z, y, L, hw, ye, yr, c=c, arms=arms, porch=porch, step=1.0 if m > 5 else 0, tall=0.4)
    if top:
        H.prasat(x, z, g - 0.3, top, w, tiers - 1, c=c, trunc=trunc, worn=0.07, leaf=0.35, peds=w > 2.25, ante=w > 2.05)
        if trunc < 0.75:
            heap(x + H.RNG.uniform(-3, 3), z + H.RNG.uniform(3, 5), 2.4, 9, int(H.RNG.integers(1 << 20)), y * 0.5)


def enclosures_i_to_iii():
    R = H.RNG
    # the third: a gallery with an outer aisle of pillars, broken towers at the corners, a gopura of three passages on each axis
    ring(-47.1, 47.1, -47.4, 56.4, 0.9, 3.2, 3.8, 5.3, 0.66, 1.9, 16.5, 8.0, 0.0, 0.8)
    for x in (-48.3, 48.3):
        for z in (-48.4, 57.2):
            pav(x, z, 0.9, 4.6, 2.0, 4.1, 5.6, 11.0, 2.1, R.uniform(0.35, 0.8))
    for z, top, tr in ((57.6, 14.0, 0.9), (-52.0, 13.0, 0.7)):
        pav(0, z, 0.9, [15.6, 5.2, 15.6, 5.2], 2.6, 4.5, 6.3, top, 2.9, tr, arms=(90, 0, 270, 180), porch=2.2, tiers=6)
        for x in (-12.2, 12.2):
            H.prasat(x, z, 5.6, 9.6, 1.7, 4, trunc=0.6, worn=0.08)
    for s in (-1, 1):
        pav(s * 58.8, 0.8, 0.9, [7.2, 6.0, 7.2, 6.0], 2.0, 4.2, 5.8, 11.0, 2.2, 0.65 if s < 0 else 0.9, arms=(90, 0, 270, 180), porch=1.8)
    # the second
    H.plinth(H.rring(-25.2, 25.2, -24.2, 24.2, 9), GR - 0.1, 0.75, top=EARTH * 0.55 + ST * 0.4, k=0.7)
    ring(-22.9, 22.9, -21.9, 21.9, 1.0, 3.4, 4.0, 5.6, 0.72, 0.0, 4.8, 4.8)
    for x in (-22.9, 22.9):
        for z in (-21.9, 21.9):
            pav(x, z, 1.0, 3.2, 1.9, 4.2, 5.7, R.uniform(10.0, 11.5), 2.0, 1.0 if R.random() < 0.6 else 0.55)
    for x, z in ((0, 21.9), (0, -21.9), (22.9, 0), (-22.9, 0)):
        pav(x, z, 1.0, 4.4, 2.1, 4.4, 6.0, 12.0, 2.3, 1.0 if z > 1 else 0.7)
    # the first and the sanctuary
    H.plinth(H.rring(-14.4, 14.4, -14.0, 14.0, 9), 0.7, 1.15, top=ST * 0.75, k=0.5, found=0.1)
    ring(-12.4, 12.4, -12.0, 12.0, 1.3, 2.9, 4.1, 5.8, 0.85, 0.0, 3.3, 3.3)
    for x in (-12.4, 12.4):
        for z in (-12.0, 12.0):
            pav(x, z, 1.3, 2.7, 1.6, 4.3, 5.8, 11.8, 1.95, 1.0 if x > 0 or z > 0 else 0.6)
    for x, z in ((0, 12.0), (0, -12.0), (12.4, 0), (-12.4, 0)):
        pav(x, z, 1.3, 3.1, 1.7, 4.3, 5.9)
    for a, b in (((0, 15.2), (0, 17.4)), ((0, -15.2), (0, -17.4)), ((15.6, 0), (18.2, 0)), ((-15.6, 0), (-18.2, 0))):
        gal(a, b, 1.3, 2.6, 4.0, 5.5, (30, 30), 1.0, out="wall")
    pav(0, 0, 1.3, 5.4, 2.2, 5.0, 6.9, 16.0, 3.0, 1.0, tiers=6)
    for k, (x, z) in enumerate(((7.0, -17.3), (-17.6, 8.0), (17.6, -9.0), (-8.0, 17.2), (17.4, 16.6), (-17.4, -16.0), (8, 7.5), (-7.5, -7))):
        heap(x, z, 2.1, 12, 700 + k, 0.8 if abs(x) > 14 or abs(z) > 14 else 1.15)


def axis_buildings():
    R = H.RNG
    gal((0, 26.8), (0, 51.5), 0.9, 5.2, 4.2, 6.5, (40, 40), 0.75, 0.0, back="pillars")           # the long east hall, its transept and towers
    for s in (-1, 1):
        gal((s * 3.4, 32), (s * 10.4, 32), 0.9, 3.0, 3.8, 5.3, (0, 60), 1.0, back="windows")
        pav(s * 13.3, 31.9, 0.9, 2.8, 1.6, 4.1, 5.5, 10.0, 1.9, 0.6 if s < 0 else 1.0)
    gal((0, -26.8), (0, -31.2), 0.9, 3.6, 3.8, 5.3, (40, 0), 1.0, out="wall"); gal((0, -38.2), (0, -46.3), 0.9, 3.6, 3.8, 5.3, (40, 0), 0.5, out="wall")
    pav(0, -34.7, 0.9, 3.4, 1.9, 4.2, 5.8, 10.5, 2.0, 0.65)
    gal((0, -58.5), (0, -76.6), 0.8, 3.8, 3.6, 5.1, (40, -80), 0.55); gal((0, -83.8), (0, -100.5), 0.8, 3.8, 3.6, 5.1, (-40, -80), 0.5)
    pav(0, -80.2, 0.8, [7.6, 3.4, 7.6, 3.4], 1.9, 4.0, 5.5, arms=(90, 0, 270, 180))
    for s in (-1, 1):                                                 # the satellite temples to the north and the south
        xa, xb = sorted((s * 29.5, s * 44.0))
        ring(xa, xb, -11.0, 17.2, 0.9, 2.5, 3.5, 4.9, 0.55, gx=2.9, cx=s * 36.7)
        for z in (-11.6, 17.8):
            pav(s * 36.7, z, 0.9, 2.6, 1.5, 3.8, 5.2)
        pav(s * 36.4, 3.0, 0.9, 3.7, 1.8, 4.3, 5.9, 12.0, 2.3, 0.8 if s > 0 else 1.0)
        gal((s * 25.6, 1.0), (s * 27.6, 1.0), 0.9, 2.3, 3.5, 4.8, (s * 26, 30), 1.0, out="wall")
    with at(0, -32.5, 39.0):                                           # the library of the south-east court
        H.plinth(H.rring(-5.6, 5.6, -14.4, 14.4, 6), GR - 0.1, 1.5, prof=H.PLINTH, top=H.LIGHT * 0.85)
        for a, l in ((0, 13.4), (180, 13.4)):
            H.arm(a, 0, 0, 1.5, 0.0, l, 3.2, 5.2, 7.9, ST, porch=0.0, rib=1.1, crest=False)
        H.steps(180, 0, 0, GR, 1.5, 14.6, 1.6, 2.4)
    for x, z, top, tr in ((-22.6, 44.8, 8.0, 1.0), (22.9, 44.8, 8.0, 0.6), (13.5, 44.8, 7.6, 1.0), (-13.2, 44.8, 7.0, 0.5), (21.8, 30.1, 7.2, 1.0), (13.6, -38.0, 11.0, 1.0), (-13.6, -38.0, 11.0, 0.7)):
        w = 2.5 if z < 0 else 1.6
        H.plinth(H.star(w + 0.7, x, z), GR - 0.1, 0.9, k=0.7, found=0.8)
        H.shrine(x, z, 0.9, 0.9 + (top - 0.9) * 0.42, w, dw=w * 0.5, dh=(top - 0.9) * 0.24); H.prasat(x, z, 0.9 + (top - 0.9) * 0.42, top, w * 0.95, 5 if w > 2 else 4, trunc=tr, worn=0.07, leaf=0.35)
    for x in (-37.2, -42.8):
        for z in (-37.2, -22.2):
            gal((x, z - 6), (x, z + 6), 0.7, 2.8, 3.2, 4.4, (0, z), 0.6, out="wall", piece=4)
    gal((22.7, 105.2), (22.7, 117.6), 0.7, 4.6, 3.6, 5.3, (0, 110), 1.0, out="windows", ends=(True, True))
    spots = [(30, -30), (38, -40), (-30, -44), (-20, -5), (32, 30), (40, 48), (-44, 8), (25, -18), (-14, -30), (10, -46), (-6, 47), (20, 50.5), (-22, 20), (44, -8), (-40, 26), (8, 66), (-25, 64), (30, 66),
             (-52, -55), (54, 20), (-55, 35), (12, -60), (-12, -66), (6, -90), (-6, -112), (14, 110), (-18, 112), (-53, -20), (53, -24), (28, 61), (-36, 62), (16, 26), (-19, 27), (33, 24), (-12, 38)]
    for k, (x, z) in enumerate(spots):
        heap(x, z, R.uniform(1.8, 3.2), int(R.integers(5, 8)), 900 + k, size=1.3)


def hall_of_dancers():
    y = 0.95
    H.plinth(H.rring(-13.3, 13.3, 69.6, 106.2, 9), GR - 0.1, y - 0.15, k=0.8, prof=H.PLINTH, top=EARTH * 0.4 + ST * 0.5)
    for a, b, c in (((-9.4, 71.4), (-2.2, 71.4), (0, 88)), ((2.2, 71.4), (9.4, 71.4), (0, 88)), ((-9.4, 104.4), (-2.2, 104.4), (0, 88)), ((2.2, 104.4), (9.4, 104.4), (0, 88)),
                    ((-11.6, 73.6), (-11.6, 102.2), (0, 88)), ((11.6, 73.6), (11.6, 102.2), (0, 88))):
        gal(a, b, y, 3.0, 4.2, 6.0, c, 0.8, out="wall", back="pillars")
    for a, b, c in (((0, 73.6), (0, 84.6), (40, 80)), ((0, 91.2), (0, 102.2), (40, 95)), ((-9.4, 87.9), (-3.2, 87.9), (0, 150)), ((3.2, 87.9), (9.4, 87.9), (0, 150))):
        gal(a, b, y, 3.2, 4.4, 6.3, c, 0.85, back="pillars")
    pav(0, 87.9, y, 3.2, 2.1, 5.0, 7.2)
    for x, z in ((-11.6, 71.4), (11.6, 71.4), (-11.6, 104.4), (11.6, 104.4), (0, 71.4), (0, 104.4)):
        pav(x, z, y, 2.2, 1.6, 4.4, 6.0)
    H.steps(180, 0, 69.3, GR, y, 0.0, 1.4, 3.4); H.steps(0, 0, 106.5, GR, y, 0.0, 1.4, 3.4)


def enclosure_iv():
    R = H.RNG
    X0, X1, Z0, Z1 = -112.5, 112.6, -114.4, 123.2
    def wall(p, q):
        L = math.dist(p, q)
        n = max(1, round(L / 7))
        with A.side(p, q):
            for i in range(n):
                u0, u1, c = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n, H.tone(LAT, 0.13)
                h = 3.1 if R.random() > 0.08 else R.uniform(0.9, 2.0)
                bx(M, u0, u1, -0.8, h - 0.5, -1.0, 1.0, c, "zZ" if h > 3 else "xXzZ"); bx(M, u0, u1, h - 0.5, h, -1.15, 1.15, c * 1.05, "xXzZyY")
                if h < 3:
                    f = (i + 0.5) / n
                    x, z = p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f
                    fallen.append((x - math.copysign(1.6, x) * (abs(q[0] - p[0]) < 1), z - math.copysign(1.6, z) * (abs(q[1] - p[1]) < 1)))
    fallen = []
    for p, q in (((X0, Z1), (-17, Z1)), ((17, Z1), (X1, Z1)), ((X1, Z1), (X1, Z0)), ((X1, Z0), (17.6, Z0)), ((-17.6, Z0), (X0, Z0)), ((X0, Z0), (X0, Z1))):
        wall(p, q)
    for k, (x, z) in enumerate(fallen):
        heap(x, z, 2.2, 8, 300 + k, GR, LAT, 0.9, M)
    for k, (x, z, dx, dz) in enumerate(CELLS):                         # the small cells against the wall
        c = H.tone(LAT * 0.95, 0.12)
        a = 90 if dx > dz and x < 0 else 270 if dx > dz else 0 if z < 0 else 180
        with at(a, x, z):
            w, d = min(dx, dz) / 2, max(dx, dz) / 2
            h = 2.6 if R.random() < 0.55 else R.uniform(0.7, 1.7)
            for t in (-1, 1):
                bx(M, *sorted((t * w, t * (w - 0.55))), 0, h * (1 if h > 2 else R.uniform(0.6, 1.1)), -d, d, c, "xXzZY")
            bx(M, -w, w, 0, h, -d, -d + 0.5, c, "zZY")
            if h > 2:
                for t in (-1, 1):
                    bx(M, *sorted((t * 0.5, t * w)), 0, h, d - 0.5, d, c, "xXzZ")
                bx(S, -0.75, 0.75, 1.9, 2.3, d - 0.55, d + 0.08, ST); A.rect(M, -0.5, 0.5, 2.3, h, c, d)
                A.add("piedra", [(-w - 0.2, h, -d - 0.2), (-w - 0.2, h, d + 0.2), (-w * 0.3, h + 1.0, d + 0.2), (-w * 0.3, h + 1.0, -d - 0.2)], H.tone(H.ROOF, 0.1), (-1, 1, 0))
                A.add("piedra", [(w + 0.2, h, -d - 0.2), (w + 0.2, h, d + 0.2), (w * 0.3, h + 1.0, d + 0.2), (w * 0.3, h + 1.0, -d - 0.2)], H.tone(H.ROOF, 0.1), (1, 1, 0))
                A.add("piedra", [(-w * 0.3, h + 1.0, -d - 0.2), (w * 0.3, h + 1.0, -d - 0.2), (w * 0.3, h + 1.0, d + 0.2), (-w * 0.3, h + 1.0, d + 0.2)], H.tone(H.ROOF, 0.1), (0, 1, 0))
                for t in (-1, 1):
                    A.add(M, [(-w - 0.1, h, t * d), (w + 0.1, h, t * d), (w * 0.3, h + 1, t * d), (-w * 0.3, h + 1, t * d)], c, (0, 0, t))
    for z, L, hw, top, tr in ((123.0, [15.4, 11.0, 15.4, 11.0], 2.7, 13.5, 0.7), (-116.0, [16.0, 9.0, 16.0, 9.0], 2.3, 13.0, 0.6)):
        pav(0, z, 0.9, L, hw, 4.5, 6.3, top, 2.7, tr, arms=(90, 0, 270, 180), porch=2.0)
        H.steps(0 if z > 0 else 180, 0, z, GR, 0.9, L[1] + 2.4, 1.6, 3.4)


def outer_wall():
    """The outer wall of laterite, a kilometre long, and its four gates: two with the faces of the Bayon, two in ruins."""
    c0 = LAT * 0.97
    for line in V_WALL:
        for a, b in zip(line[:-1], line[1:]):
            L = math.dist(a, b)
            n = max(1, round(L / 42))
            with A.side(a, b):
                for i in range(n):
                    u0, u1, c = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n, H.tone(c0, 0.12)
                    bx(M, u0, u1, -6.0, 2.6, -0.75, 0.75, c, "zZxX" if i in (0, n - 1) else "zZ"); bx(M, u0, u1, 2.6, 3.0, -0.95, 0.95, c * 1.07, "zZyYxX" if i in (0, n - 1) else "zZyY")
    for a, b in zip(V_RUIN[:-1], V_RUIN[1:]):
        E.ruin(M, [a, b], 1.6, 0.0, 0.2, 1.5, LAT * 0.9, 5, seg=11, found=6.0, gap=0.0)
    for x, z, ok, t in ((4.8, -411.6, 1, 0), (0.6, 594.0, 1, 0), (323.4, 0.5, 0, 90), (-336.0, -4.4, 0, 90)):
        with at(t, x, z):
            H.plinth(H.cross(0, 0, 10.2, 4.3, 2.9, 2.5), -6, 0.5, k=0.5, found=0.1)
            if ok:
                g = H.pavilion(0, 0, 0.5, [9.6, 3.6, 9.6, 3.6], 2.0, 4.6, 6.2, arms=(90, 0, 270, 180), step=1.0, tall=0.3)
                H.face_tower(0, 0, g - 0.6, 15.5, 2.5, fine=0, body=0.06, doors=(), tiers=3, trunc=0.8, worn=0.07)
            else:
                for s in (-1, 1):
                    E.ruin(S, [(s * 9.6, -1.8), (s * 2.0, -1.8), (s * 2.0, -3.6)], 0.9, 0.5, 1.0, 4.0, ST, 8 + s, seg=2.4, found=0.1)
                    E.ruin(S, [(s * 9.6, 1.8), (s * 2.0, 1.8), (s * 2.0, 3.6)], 0.9, 0.5, 1.0, 4.4, ST, 11 + s, seg=2.4, found=0.1)
                heap(3, 5, 3, 16, 77, 0.0); heap(-4, -5, 3, 16, 78, 0.0)


def ground():
    """The forest floor, the trodden courts and the flooded hollows and moats."""
    R = np.random.default_rng(8)
    def lines(a, b, k):
        L = set(np.round(np.linspace(a, b, k // 2), 2))
        for w in WET:
            for e in (w[0], w[1]) if a == GX0 else (w[2], w[3]):
                L |= {e - 0.8, e + 0.8} if a < e < b else set()
        for e in ((-4.2, 4.2, -24.2, 23.6) if a == GX0 else ()):
            L |= {e - 0.6, e + 0.6}
        L = sorted(L)
        return [v for i, v in enumerate(L) if i == 0 or v - L[i - 1] > 0.5 or v == b]
    xs, zs = np.array(lines(GX0, GX1, 46)), np.array(lines(GZ0, GZ1, 48))
    def wet_(X, Z):
        m = np.zeros(X.shape, bool)
        for x0, x1, z0, z1 in WET:
            m |= (X > x0 - 0.1) & (X < x1 + 0.1) & (Z > z0 - 0.1) & (Z < z1 + 0.1)
        return m & ~((np.abs(X) < 4.3) & (Z < 0)) & ~((X > -24.3) & (X < 23.7) & (Z > 129))
    X, Z = np.meshgrid(xs, zs)
    wv = wet_(X, Z)
    V = np.stack([X.ravel(), np.where(wv, -0.35, GR).ravel(), Z.ravel()], 1)
    n = len(xs)
    F = [f for j in range(len(zs) - 1) for i in range(n - 1) for q in [j * n + i] if not wv[j:j + 2, i:i + 2].all() for f in ((q, q + n, q + 1), (q + 1, q + n, q + n + 1))]
    k = np.clip((fbm(V, 0.05, 41, 3) - 0.35) * 3, 0, 1)[:, None]
    court = ((np.abs(V[:, 0]) < 60) & (V[:, 2] > -60) & (V[:, 2] < 66) | (np.abs(V[:, 0]) < 9))[:, None]
    C = np.where(court, EARTH * (1 - 0.35 * k) + GRASS * 0.35 * k, LITTER * (1 - k) + GRASS * k)
    C[V[:, 1] < 0] = (0.24, 0.27, 0.15)
    A.mesh("suelo", Mesh(V, F, np.clip(C * R.uniform(0.92, 1.08, (len(V), 1)), 0, 1)))
    for i, (x0, x1, z0, z1) in enumerate(WET):
        c = (0.20, 0.25, 0.16) if i < 4 else (0.30, 0.37, 0.17)           # the moat, and the swamps green with duckweed
        for a, b in ((x0, -4.5), (4.5, x1)) if i == 0 else ((x0, -24.6), (24, x1)) if i == 1 else ((x0, x1),):
            m = max(1, round((b - a) / 40)); q = max(1, round((z1 - z0) / 40))
            for s in range(m):
                for t in range(q):
                    A.add("water", [(a + (b - a) * u / m, 0.08, z0 + (z1 - z0) * v / q) for u, v in ((s, t), (s + 1, t), (s + 1, t + 1), (s, t + 1))], np.array(c), (0, 1, 0))
    for z0, z1, hw in ((-160.0, -127.0, 4.2), (136.0, 171.0, 6.2)):
        H.plinth(H.rring(-hw, hw, z0, z1, 8), -0.4, GR + 0.14, LAT, top=EARTH * 0.95, mat=M, k=0.4, found=0.3)


def drape(x, z, y, axis, W, seed, ye=4.0, n=5, aisle=0):
    """Roots that run over a roof and down both faces of a gallery, along the axis "x" or "z"."""
    R = np.random.default_rng(seed)
    f = (lambda u, v: (x + u, z + v)) if axis == "x" else (lambda u, v: (x + v, z + u))
    P = []
    for s in (-1, 1):
        for k in range(-n, n + 1):
            u = k * 0.85 + R.uniform(-0.2, 0.2)
            g = [(0.25 * u, 0.1 * s, y + 1.6 - 0.14 * abs(k)), (0.7 * u, s * W * 0.3, y + 0.5), (1.1 * u, s * (W / 2 + 0.55), ye + 0.35), (1.25 * u + R.uniform(-0.4, 0.4), s * (W / 2 + 0.75), ye * 0.55), (1.6 * u + R.uniform(-0.5, 0.5), s * (W / 2 + 1.0), 1.0), (2.1 * u + R.uniform(-0.6, 0.6), s * (W / 2 + 1.8 + R.uniform(0, 1.5)), GR)]
            if s == aisle:                                          # over the lower roof of the outer aisle
                g[3:] = [(1.3 * u, s * (W / 2 + 2.5), 2.75), (1.5 * u + R.uniform(-0.4, 0.4), s * (W / 2 + 2.75), 1.3), (1.9 * u + R.uniform(-0.6, 0.6), s * (W / 2 + 3.5 + R.uniform(0, 1.3)), GR)]
            P.append([(*f(a, b), h) for a, b, h in g])
        for k in range(2):
            q = s * (1 if k else 0.6)
            P.append([(*f(a * s, b), h) for a, b, h in ((0.3, 0.2, y + 1.2), (2.5, 0.5 * (1 if k else -1), y + 0.35), (5.0, 0.9 * (1 if k else -1), y + 0.15), (8.0, 1.2 * (1 if k else -1), y - 0.05))])
    return [[(a, h, b) for a, b, h in p] for p in P]


def trees():
    R = np.random.default_rng(77)
    for k, (x, z, y, h, fig, ax, W) in enumerate(TREES):
        d = drape(x, z, y, ax, W, k, n=4 if fig else 3, aisle=(1 if (x if ax == "z" else z) > 0 else -1) if W == 3.2 else 0) if ax else ()
        H.spung(x, z, y, h, 50 + k, crown=7.5 if fig else 10.5, fins=0 if ax else 8, fin=3.3, bark=FIG if fig else PALE, leaf=(0.20, 0.33, 0.14) if fig else (0.33, 0.44, 0.19), n=8, drape=d, lean=(R.uniform(-2, 2), R.uniform(-2, 2)))
        if not ax and y < 1:
            for i in range(5):                                          # roots snaking over the ground
                a = i * 1.26 + R.uniform(-0.3, 0.3)
                H.root([(x + r * math.cos(a + 0.16 * j), GR + e, z + r * math.sin(a + 0.16 * j)) for j, (r, e) in enumerate(((1.0, 0.7), (3.2, 0.25), (5.5, 0.12), (8.0, -0.05)))], 0.32, np.array(PALE) * 0.92, seg=4)
    keep = [(-55, 55, -58, 64), (-16, 16, 66, 109), (-114.5, 114.5, -118, -103), (-114.5, 114.5, 113, 126), (-115, -101, -118, 126), (101, 115, -118, 126), (-6, 6, -172, -50), (-9, 9, 104, 176)]
    P, k = [], 0
    for _ in range(5000):
        x, z = R.uniform(GX0 + 3, GX1 - 3), R.uniform(GZ0 + 3, GZ1 - 3)
        if any(a < x < b and c < z < d for a, b, c, d in keep) or any(math.dist((x, z), g[:2]) < 8 for g in TREES) or any(math.dist((x, z), p) < 17.0 for p in P):
            continue
        P.append((x, z))
        H.jungle(x, z, -0.2, R.uniform(16, 29), R.uniform(10.5, 13.5), k, n=2, leaves=5); k += 1
    for x, z, h in ((35, -42, 16), (-38, -8, 14), (41, 41, 17), (-24, 52, 13), (28, 10, 12), (-8, 40, 12), (17.5, 2, 11), (-52, 12, 18), (54, -14, 17), (-18, 64, 19), (20, 70, 21), (-20, 84, 20), (21, 92, 22)):
        H.jungle(x, z, GR, h, h * 0.28, k, n=5, leaves=6, bark=(0.60, 0.56, 0.48)); k += 1
    for x, z, y in ((47.1, -30, 5.0), (-47.1, 10, 5.0), (30, 56.4, 5.0), (-30, -47.4, 5.0), (22.9, 10, 5.3), (-11.6, 80, 5.8), (11.6, 96, 5.8), (-112.5, 60, 3.0), (112.6, -20, 3.0), (60, -114.4, 3.0), (0, -92, 4.8), (12.4, 6, 5.6), (-22.9, 6, 5.3), (-50, 123.2, 3)):
        for _ in range(3):                                              # ferns and saplings on the roofs
            A.clump(x + R.uniform(-1.5, 1.5), y + R.uniform(0.1, 0.6), z + R.uniform(-1.5, 1.5), R.uniform(0.5, 1.2), np.array((0.27, 0.42, 0.16)) * R.uniform(0.8, 1.2), k, 5, 0.9); k += 1
    for i in range(26):
        q = i % 4
        x, z = ((R.uniform(-3, 3), R.uniform(138, 170)), (R.uniform(-13, 13), R.uniform(60.5, 68.5)), (R.uniform(-34, -28), R.uniform(-12, -2)) if i % 8 == 2 else (R.uniform(4, 9), R.uniform(36, 50)), (R.uniform(16, 20), R.uniform(44, 54)))[q]
        O.visitor(x, GR + (0.15 if z > 137 else 0), z, R)


def main():
    enclosures_i_to_iii(); axis_buildings(); hall_of_dancers(); enclosure_iv(); outer_wall()
    H.lichen(0.5, mats=(S, H.MROOF), moss=(0.35, 0.46, 0.33), moss_k=0.42); H.lichen(0.5, mats=(M,), moss=(0.35, 0.42, 0.24), moss_k=0.25)
    ground(); trees()
    A.save(QID, FOOTPRINT, vary=0.1, freq=0.06, join={"tela": "madera"})


if __name__ == "__main__":
    main()
