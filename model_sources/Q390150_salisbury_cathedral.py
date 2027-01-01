"""
Salisbury Cathedral (Q390150), the Cathedral Church of the Blessed Virgin Mary, Salisbury, England — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Early English Gothic, founded 28 April 1220 by bishop Richard Poore, canon Elias of Dereham and
master mason Nicholas of Ely; nave, transepts and choir finished 1258, cloister from c. 1240, chapter house
c. 1263–1284, the tower and spire c. 1310–1330 (Richard of Farleigh); public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 149498084 (outline) and its building:parts, in model x/z for heading 270.6° and the origin
  at the centre of the spire (part 929166111): nave and choir vessel ±7.0 m from the axis (929009819, 36 m with
  a 10 m roof), aisles to ±13.45 m (929009816, 20 m with a 7 m roof), the north aisle buttresses (0.8 × 1.9 m),
  the north porch (929009813, 18 m), the main transept to x −32.7/+33.0 (929009817, 36 m) with its east aisle
  (929009814), the eastern transept to x −23.1/+23.8 (929009818) with its east aisle (929009809), the
  crossing tower 14 × 14 m (929009807, 69 m), the octagonal spire 10 m across from 69 to 123 m (929166111),
  the retrochoir aisles (929009811/12) and the Trinity Chapel to z −75.9 (929009810), the west screen
  (929166113, 29 m) and its corner turrets 4.5 m square (929166115/116, 30 m).
- OpenStreetMap: the cloister (929009805/929009815, 8 m; garth 227235091, 43 × 43 m inside walks 57 × 56 m),
  the library over the east walk (929009806, 11 m), the octagonal chapter house (205140178, 18 m, 20 m across)
  with its vestibule and stair turret (930582823), the link to the nave with its glass roof (929166112,
  929756989), the vestry/muniment room (929009808, 9 m) and its turret (930582821); the Close (27490177) and
  the grass east of the church (227235302), the footways (22931619, 27490332, 27490550), the tree rows
  (503236373, 503238336, 503238340) and the trees mapped as nodes, the two cloister trees (4935840323,
  13302597850).
- Wikipedia (en): spire 123 m (404 ft), base of the spire at 69 m (225 ft), the west front about 33 m high and
  wide, a screen front with stair turrets topped by spirelets, two niched buttresses and a central triple
  window, five tiers of niches; Chilmark stone, lancet windows; 450 tons of lead.
- Heights measured on near-frontal Commons photos scaled by the OSM widths (±5–10 %): the screen top 26.6 m,
  the turret tops 28.5 m and their spirelets to 36 m, the gable to 33.6 m (cross 35 m), the central lancets
  13.1–22.7 m; aisle walls 12.5 m, nave eaves 25.5 m, ridge 35 m.
Pale grey Chilmark stone, light grey lead roofs.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z, +X points to 180.6° (the south side, where the
cloister and the chapter house are), origin on the ground under the spire.

    python model_sources/Q390150_salisbury_cathedral.py   -> models/Q390150/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

AS, ST, SC, PB, GL, GR = "sillares", "stone", "plaster", "lead", "glass", "losas"
STONE, LIGHT, SHADE, DEEP = (0.775, 0.735, 0.63), (0.85, 0.81, 0.705), (0.65, 0.61, 0.52), (0.45, 0.42, 0.355)
CARVE, WEST = (0.83, 0.785, 0.68), (0.81, 0.755, 0.62)                          # the west front is the warmest stone
LEAD, LEAD_D = (0.52, 0.545, 0.58), (0.43, 0.455, 0.49)
PANE, WOOD, GOLD, COPPER = (0.15, 0.165, 0.185), (0.27, 0.20, 0.15), (0.80, 0.64, 0.28), (0.42, 0.56, 0.50)
GRASS, PATH = np.array((0.33, 0.49, 0.21)), (0.50, 0.49, 0.465)

FOUND = -3.0
AISLE_H, AISLE_IN, EAVE, RIDGE, RIDGE_E = 12.5, 18.0, 25.5, 35.0, 33.0
TOWER_TOP, SPIRE_TOP = 69.0, 121.4
NW, AW, Z_W, Z_F, Z_E = 7.0, 13.45, 67.85, 69.85, -53.0

OUTLINE = [(23.82, -24.18), (13.45, -24.22), (13.46, -19.32), (15.36, -19.32), (15.35, -18.5), (13.45, -18.53),
    (13.45, -13.8), (33.08, -13.7), (33.04, -6.68), (32.97, 7.01), (32.22, 7.01), (24.72, 6.98), (13.45, 6.91),
    (13.44, 58.47), (13.41, 65.22), (17.05, 65.2), (17.04, 69.88), (12.55, 69.87), (-12.61, 69.81), (-17.09, 69.8),
    (-17.13, 65.29), (-13.45, 65.26), (-13.45, 60.44), (-15.35, 60.41), (-15.34, 59.61), (-13.45, 59.62),
    (-13.44, 54.71), (-15.29, 54.69), (-15.29, 53.87), (-13.44, 53.89), (-13.44, 48.8), (-15.31, 48.81),
    (-15.29, 48.01), (-13.45, 48.02), (-13.44, 43.5), (-25.48, 43.46), (-25.56, 38.25), (-25.6, 35.26),
    (-13.43, 35.37), (-13.43, 31.22), (-15.36, 31.21), (-15.36, 30.4), (-13.43, 30.43), (-13.43, 25.39),
    (-15.38, 25.37), (-15.36, 24.56), (-13.42, 24.59), (-13.42, 19.51), (-15.38, 19.49), (-15.38, 18.69),
    (-13.43, 18.71), (-13.43, 13.57), (-15.34, 13.55), (-15.33, 12.75), (-13.43, 12.77), (-13.42, 6.85),
    (-32.71, 6.8), (-32.71, -7.02), (-32.72, -14.16), (-13.4, -13.94), (-13.41, -18.64), (-15.34, -18.66),
    (-15.33, -19.47), (-13.41, -19.45), (-13.4, -24.19), (-23.11, -24.17), (-23.08, -34.6), (-23.1, -41.64),
    (-13.39, -41.61), (-13.4, -44.1), (-15.34, -44.12), (-15.32, -44.94), (-13.4, -44.91), (-13.39, -49.7),
    (-15.3, -49.72), (-15.3, -50.52), (-13.39, -50.5), (-13.39, -52.89), (-13.54, -64.46), (-9.68, -64.43),
    (-9.72, -75.96), (9.96, -75.7), (9.91, -64.25), (13.4, -64.29), (13.45, -52.96), (13.46, -50.87),
    (15.26, -50.88), (15.26, -50.08), (13.46, -50.08), (13.46, -45.27), (15.28, -45.29), (15.29, -44.49),
    (13.46, -44.48), (13.46, -41.63), (23.78, -41.65), (23.74, -34.62)]
CHAPTER = [(52.2, 1.83), (58.58, 1.86), (65.05, -3.98), (65.31, -11.86), (59.44, -18.21), (51.35, -18.16),
    (45.53, -12.22), (45.54, -4.65)]
CH_C = (55.42, -8.18)                       # centre of the chapter house octagon
CH_A = 9.95                                 # its apothem
CLOISTER_OUT = (24.72, 81.6, 9.3, 65.22)    # x0, x1, z0, z1
GARTH = (32.3, 75.4, 16.1, 59.2)
MUNIMENT = [(32.91, -29.85), (29.4, -31.83), (27.73, -32.39), (27.95, -34.12), (28.43, -38.97), (31.44, -41.96),
    (36.05, -42.02), (39.02, -38.85), (38.87, -34.32), (35.79, -31.23)]
CLOSE = [(9.96, -75.7), (-9.72, -75.96), (-9.68, -64.43), (-13.54, -64.46), (-13.39, -52.89), (-13.39, -41.61),
    (-23.1, -41.64), (-23.11, -24.17), (-13.4, -24.19), (-13.4, -13.94), (-32.72, -14.16), (-32.71, 6.8),
    (-13.42, 6.85), (-13.43, 35.37), (-25.6, 35.26), (-25.48, 43.46), (-13.44, 43.5), (-13.45, 65.26),
    (-17.13, 65.29), (-17.09, 69.8), (12.55, 69.87), (17.04, 69.88), (81.68, 70.03), (93.38, 75.57),
    (106.22, 82.33), (206.39, 64.39), (279.04, 43.13), (284.75, 41.95), (288.42, 47.81), (304.32, 96.62),
    (302.59, 115.35), (289.86, 116.78), (184.83, 141.79), (129.32, 146.84), (99.05, 148.48), (63.66, 147.32),
    (-63.64, 130.16), (-116.74, 122.13), (-124.75, 117.91), (-126.48, 108.87), (-114.94, 111.55),
    (-114.81, 107.97), (-113.32, 64.98), (-113.25, 63.14), (-113.38, 43.77), (-102.37, 41.73), (-96.97, 39.29),
    (-93.07, 34.91), (-89.3, 25.55), (-88.65, 16.94), (-89.09, 14.89), (-91.22, 13.14), (-105.2, 12.58),
    (-113.9, 13.96), (-113.86, 13.25), (-106.8, -107.86), (-103.27, -111.13), (-90.04, -110.41),
    (-61.33, -108.85), (28.14, -103.26), (37.14, -102.73), (34.54, -75.91)]
GRASS_SE = [(13.4, -64.29), (33.45, -64.18), (34.54, -75.91), (37.14, -102.73), (37.66, -106.71), (48.13, -104.96),
    (77.78, -86.22), (80.37, -81.47), (78.41, -32.4), (75.63, -29.53), (51.66, -29.44), (43.71, -25.35),
    (36.05, -18.61), (33.08, -13.7), (23.82, -24.18), (23.78, -41.65), (13.46, -41.63)]
LAWN_BOX = (-114.0, 85.0, -112.0, 128.0)
PATHS = [   # footways (asphalt)
    [(85.0, 76.1), (78.98, 74.21), (29.7, 73.41), (-0.47, 73.39), (-20.42, 73.1), (-108.98, 61.75), (-113.0, 61.2)],
    [(-105.66, -110.87), (-73.36, -42.15), (-59.38, -11.64), (-35.44, 40.59), (-20.42, 73.1)],
    [(-0.47, 73.39), (-1.5, 128.0)],
]
TREE_ROWS = [
    [(-107.52, 117.72), (-7.53, 133.94), (70.8, 141.18), (72.43, 81.87), (32.45, 80.6)],
    [(-28.37, 78.32), (-69.91, 71.72)],
    [(34.27, -99.55), (-4.44, -101.43), (-34.97, -103.38), (-89.69, -106.15)],
]
TREES = [(-101.66, 67.93), (28.16, -87.77), (63.89, -89.0), (74.91, -75.59), (72.89, -53.43), (65.06, -48.85)]
CEDARS = [(59.8, 39.05), (50.18, 39.88)]



N_BUTT = [13.15, 19.1, 25.0, 30.8, 48.4, 54.3, 60.0]
S_BUTT = [13.15, 19.1, 25.0, 30.8, 36.7, 42.6, 48.4, 54.3, 60.0]
NAVE = [6.85, 13.15, 19.1, 25.0, 30.8, 36.7, 42.6, 48.4, 54.3, 60.0, 65.2]
R = np.random.default_rng(1220)
mids = lambda e: [(a + b) / 2 for a, b in zip(e, e[1:])]      # noqa: E731


# ── Walls of the Early English church ────────────────────────────────────────
def face(ang, d):
    """The frame of a wall that looks to ang, d metres out along that axis; U(v) turns a world coordinate into u."""
    a = math.radians(ang)
    x, z = d * round(math.sin(a)), d * round(math.cos(a))
    s = {0: 1, 90: -1, 180: -1, -90: 1}[ang]
    return at(ang, x, z), (lambda v: s * v)


def lancets(u, spec, sill, w0=0.0, d=0.45, lab=0.2, n=3):
    """A group of lancets: spec = [(offset, width, top)]; returns their openings (cut them in the wall)."""
    al = [op(u + a, w, sill, t, 0.95 * w) for a, w, t in spec]
    for o in al:
        recess(ST, o, d, LIGHT, PANE, w0, 0.84, pmat=GL, n=n)
        band(ST, o, lab, LIGHT, w0 + 0.09, n=n)
        rect(ST, o[0] - 0.03, o[0] + 0.03, sill, o[3] - 0.5, DEEP, w0 - d + 0.05)
    a, b = al[0], al[-1]
    bx(ST, a[0] - a[1] / 2 - 0.3, b[0] + b[1] / 2 + 0.3, sill - 0.28, sill, w0, w0 + 0.2, LIGHT, "xXZYy")
    return al


PAIR = [(-1.05, 1.4, 10.1), (1.05, 1.4, 10.1)]
TRIP = [(-1.55, 1.1, 23.2), (0.0, 1.2, 24.4), (1.55, 1.1, 23.2)]


def corbels(u0, u1, y, w=0.0, step=0.95):
    """The corbel table and parapet that run round the whole church."""
    n = max(1, int((u1 - u0) / step)); g = (u1 - u0) / n
    for k in range(n):
        x = u0 + (k + 0.5) * g
        bx(ST, x - 0.17, x + 0.17, y - 0.42, y, w, w + 0.24, SHADE, "xXZy")
    cornice(ST, u0, u1, y, 0.34, 0.34, LIGHT, w)
    bx(ST, u0, u1, y + 0.3, y + 1.15, w - 0.35, w + 0.06, STONE, "zZxX"); bx(ST, u0, u1, y + 1.15, y + 1.32, w - 0.45, w + 0.18, LIGHT, "xXzZYy")


def base(u0, u1, w=0.0):
    for p, y0, y1, c in ((0.55, FOUND, 0.7, SHADE), (0.38, 0.7, 1.25, STONE), (0.2, 1.25, 1.9, STONE)):
        rect(AS, u0, u1, y0, y1, c, w + p); add(ST, [(u0, y1, w + p), (u1, y1, w + p), (u1, y1 + 0.12, w), (u0, y1 + 0.12, w)], LIGHT, (0, 1, 1))
        for u, q in ((u0, -1), (u1, 1)):
            add(AS, [(u, y0, w), (u, y0, w + p), (u, y1, w + p), (u, y1, w)], c, (q, 0, 0))


def aisle(ang, d, v0, v1, cs, top=AISLE_H, spec=PAIR, sill=2.6, par=True):
    fr, U = face(ang, d)
    with fr:
        a, b = sorted((U(v0), U(v1)))
        al = []
        for v in cs:
            al += lancets(U(v), spec, sill)
        wall(AS, a, b, 1.9, top, STONE, 0, al, 3)
        base(a, b)
        if par:
            corbels(a, b, top)


def high(ang, d, v0, v1, cs, y0=AISLE_IN - 0.6, spec=TRIP, sill=18.9, low=None, y1=EAVE):
    """A clerestory wall (low = the full height wall of a transept, with its lower and middle windows)."""
    fr, U = face(ang, d)
    with fr:
        a, b = sorted((U(v0), U(v1)))
        al = []
        for v in cs:
            al += lancets(U(v), spec, sill, d=0.4)
        wall(AS, a, b, y0, y1, STONE, 0, al, 3); corbels(a, b, y1)
        cornice(ST, a, b, sill - 0.75, 0.25, 0.14, LIGHT)
        if low:
            al = []; am = []
            for v in cs:
                al += lancets(U(v), [(o, w * low, t) for o, w, t in PAIR], 2.6)
                am += lancets(U(v), [(-0.8, 0.95, 16.3), (0.8, 0.95, 16.3)], 13.2, d=0.4)
            wall(AS, a, b, 1.9, 12.0, STONE, 0, al, 3); wall(AS, a, b, 12.0, y0, STONE, 0, am, 3)
            cornice(ST, a, b, 11.9, 0.3, 0.18, LIGHT); base(a, b)


def butt(ang, d, v, dep=1.75, w=0.95, y=AISLE_H, pin=0.0, high_=False):
    """A stepped buttress with weathered set-offs and a gabled head."""
    fr, U = face(ang, d)
    with fr:
        u, h = U(v), w / 2
        st = [(FOUND, 1.2, dep + 0.5), (1.2, 6.2, dep), (6.2, y - 1.4, dep - 0.4)] + ([(y - 1.4, y + 3.2, dep - 0.8)] if high_ else [])
        for i, (y0, y1, p) in enumerate(st):
            q = st[i + 1][2] if i + 1 < len(st) else 0.1
            bx(AS, u - h, u + h, y0, y1, 0, p, STONE, "xXZ")
            add(ST, [(u - h - 0.04, y1, p + 0.05), (u + h + 0.04, y1, p + 0.05), (u + h, y1 + 0.75, q), (u - h, y1 + 0.75, q)], LIGHT, (0, 1, 1))
            for s in (-1, 1):
                add(AS, [(u + s * h, y1, p), (u + s * h, y1 + 0.75, q), (u + s * h, y1, q)], STONE, (s, 0, 0))
        if pin:
            pin(u, 0.45, y + 1.2, 0.75, pin)


def gable_roof(c, hw, a0, a1, y0, y1, ang=0, col=LEAD, step=1.5):
    """Lead roof along z (ang = 0) or x (ang = 90), with its rolls and ridge."""
    with at(ang):
        for s in (-1, 1):
            add(PB, [(c + s * hw, y0, a0), (c + s * hw, y0, a1), (c, y1, a1), (c, y1, a0)], col, (s, 1, 0))
            for z in np.arange(a0 + 0.6, a1 - 0.2, step):
                add(PB, [(c + s * hw, y0 + 0.08, z), (c + s * hw, y0 + 0.08, z + 0.13), (c, y1 + 0.08, z + 0.13), (c, y1 + 0.08, z)], LEAD_D, (s, 1, 0))
        bx(PB, c - 0.18, c + 0.18, y1 - 0.1, y1 + 0.22, a0, a1, LEAD_D, "xXYzZ")


def lean(sx, xi, xo, z0, z1, yi=AISLE_IN, yo=AISLE_H + 0.35, ang=0):
    with at(ang):
        add(PB, [(sx * xi, yi, z0), (sx * xi, yi, z1), (sx * xo, yo, z1), (sx * xo, yo, z0)], LEAD, (sx * 0.5, 1, 0))
        for z in np.arange(z0 + 0.6, z1 - 0.2, 1.5):
            add(PB, [(sx * xi, yi + 0.07, z), (sx * xi, yi + 0.07, z + 0.13), (sx * xo, yo + 0.07, z + 0.13), (sx * xo, yo + 0.07, z)], LEAD_D, (sx * 0.5, 1, 0))


def pin(x, z, y, s, h):
    """A slender pinnacle: a square shaft with a gablet on each face and an octagonal spirelet with its finial."""
    q, y1 = s * 0.36, y + 0.42 * h
    bx(ST, x - q, x + q, y - 0.3, y1, z - q, z + q, STONE, "xXzZ")
    for k in range(4):
        with at(90 * k, x, z, 0):
            add(ST, [(-q * 1.25, y1 - 0.12 * h, q * 1.18), (q * 1.25, y1 - 0.12 * h, q * 1.18), (0, y1 + 0.13 * h, q * 1.18)], LIGHT, (0, 0, 1))
            for e in (-1, 1):
                add(ST, [(e * q * 1.25, y1 - 0.12 * h, q * 1.18), (0, y1 + 0.13 * h, q * 1.18), (0, y1 + 0.13 * h, 0)], LIGHT, (e, 0.8, 0))
    prism(ST, q * 0.86, 0.03, y1, y + h, LIGHT, 8 if s > 0.7 else 4, x, z, caps="")
    if s > 0.7:
        lat(SC, [(0.05, y + h - 0.3), (0.2, y + h - 0.05), (0.0, y + h + 0.35)], CARVE, 5, x, z)


def cross(y, w=0.0, u=0.0, s=1.0):
    bx(SC, u - 0.13 * s, u + 0.13 * s, y, y + 2.0 * s, w - 0.13, w + 0.13, CARVE); bx(SC, u - 0.62 * s, u + 0.62 * s, y + 1.1 * s, y + 1.4 * s, w - 0.12, w + 0.12, CARVE)


def spirelet(x, z, r, y, h, c=LIGHT, bands=2):
    prism(ST, r, 0.08, y, y + h, c, 8, x, z, caps="")
    for k in range(bands):
        t = (k + 1) / (bands + 1)
        q = r + (0.08 - r) * t
        prism(ST, q + 0.1, q + 0.08, y + h * t, y + h * t + 0.3, SHADE, 8, x, z)
    lat(SC, [(0.06, y + h - 0.2), (0.24, y + h + 0.05), (0.1, y + h + 0.35), (0.2, y + h + 0.55), (0.0, y + h + 0.8)], CARVE, 6, x, z)


def corner(x, z, y1, r=1.3, h=8.0, y0=FOUND, low=True):
    """The octagonal corner turret of a transept, with its open upper stage and spirelet."""
    prism(AS, r, r, y0, y1, STONE, 8, x, z, caps="")
    if low:
        prism(AS, r + 0.45, r + 0.4, FOUND, 1.2, SHADE, 8, x, z); prism(ST, r + 0.16, r + 0.02, 12.0, 12.4, LIGHT, 8, x, z)
    for y in (EAVE - 0.4, y1 - 0.4) if y1 > EAVE else (y1 - 0.4,):
        prism(ST, r + 0.05, r + 0.28, y, y + 0.35, LIGHT, 8, x, z)
    for k in range(8):
        with at(45 * k, x, z):
            o = op(0, r * 0.42, y1 - 3.0, y1 - 0.7)
            flat(ST, shape(o, 0, 2), DEEP, r + 0.03); band(ST, o, 0.13, LIGHT, r + 0.1, n=2)
    spirelet(x, z, r + 0.05, y1, h)


# ── The transept fronts ──────────────────────────────────────────────────────
def front(ang, d, zc, hw, ridge, za, main_):
    """A transept front: lancets below, two groups of plate tracery, stepped lancets, and the gable."""
    fr, U = face(ang, d)
    with fr:
        c = U(zc)
        k = hw / 6.95
        lo = lancets(c, [(s * k, 1.35 * k, 10.4) for s in (-4.2, -1.45, 1.45, 4.2)], 2.6)
        wall(AS, c - hw, c + hw, 1.9, 12.0, STONE, 0, lo, 3)
        mid = [op(c + s * 2.55 * k, 3.5 * k, 13.1, 17.6, 1.9 * k) for s in (-1, 1)]
        for o in mid:
            recess(ST, o, 0.4, LIGHT, SHADE, 0, 0.9, pmat=ST, n=4); band(ST, o, 0.24, LIGHT, 0.1, n=4)
            for s in (-1, 1):
                q = op(o[0] + s * 0.72 * k, 1.0 * k, 13.3, 16.0)
                flat(GL, shape(q, 0, 3), PANE, -0.3); band(ST, q, 0.14, LIGHT, -0.2, n=3)
            disc(GL, o[0], 16.45, 0.42 * k, PANE, -0.3, 8); ring(ST, o[0], 16.45, 0.42 * k, 0.6 * k, LIGHT, -0.2, 8)
        wall(AS, c - hw, c + hw, 12.0, 18.4, STONE, 0, mid, 4)
        up_ = lancets(c, [(s * k, 1.25 * k, t) for s, t in ((-4.0, 23.0), (-2.0, 23.9), (0, 24.8), (2.0, 23.9), (4.0, 23.0))], 19.2)
        wall(AS, c - hw, c + hw, 18.4, EAVE + 0.3, STONE, 0, up_, 3)
        for y in (11.9, 18.3, EAVE):
            cornice(ST, c - hw, c + hw, y, 0.3, 0.2, LIGHT)
        base(c - hw, c + hw)
        top = lambda u: ridge + 0.9 - abs(u - c) * (ridge + 0.9 - EAVE - 0.3) / hw      # noqa: E731
        gl = [op(c + s * k, 0.95 * k, EAVE + 1.1, EAVE + t, 0.9 * k) for s, t in ((-2.1, 3.7), (-0.7, 4.7), (0.7, 4.7), (2.1, 3.7))]
        for o in gl:
            recess(ST, o, 0.35, LIGHT, PANE, 0, 0.85, pmat=GL, n=3); band(ST, o, 0.15, LIGHT, 0.09, n=3)
        wall(AS, c - hw, c + hw, EAVE + 0.3, 0, STONE, 0, gl, 3, top=top)
        for s in (-1, 0, 1):
            y = EAVE + (6.6 if s == 0 else 5.2)
            disc(ST, c + s * 1.4 * k, y, 0.45 * k, DEEP, 0.04, 8); ring(ST, c + s * 1.4 * k, y, 0.45 * k, 0.66 * k, LIGHT, 0.1, 8)
        for s in (-1, 1):                                                         # the coping
            a, b = (c + s * (hw + 0.1), top(c + s * hw)), (c, top(c))
            slab(ST, [a, b, (b[0], b[1] + 0.45), (a[0], a[1] + 0.45)], -0.7, 0.25, LIGHT)
        add(AS, [(c - hw, EAVE, -0.7), (c + hw, EAVE, -0.7), (c, ridge + 0.9, -0.7)], SHADE, (0, 0, -1))
        cross(ridge + 1.2, -0.2, c)
        # the end of the east aisle beside it
        a0, a1 = sorted((U(za[0]), U(za[1])))
        am = (a0 + a1) / 2
        al = lancets(am, [(-1.05, 1.3, 10.1), (1.05, 1.3, 10.1)], 2.6)
        s = 1 if am > c else -1
        inner = a0 if s > 0 else a1
        wall(AS, a0, a1, 1.9, 0, STONE, 0, al, 3, top=lambda u: AISLE_IN + 0.6 - abs(u - inner) * (AISLE_IN - AISLE_H) / (a1 - a0))
        base(a0, a1); cornice(ST, a0, a1, 11.9, 0.3, 0.18, LIGHT)
        o = op(am - s * 1.2, 1.0, 13.0, 15.0)
        flat(GL, shape(o, 0, 3), PANE, 0.04); band(ST, o, 0.18, LIGHT, 0.1, n=3)
    x = d if ang == 90 else -d
    q = 1 if ang == 90 else -1
    for z in (zc - hw, zc + hw):
        corner(x - q * 0.25, z, EAVE + 4.2, 1.3 * (1 if main_ else 0.88), 8.8 if main_ else 7.6)
    butt(ang, d, za[0] + 0.3 if za[0] < za[1] else za[1], 1.4, 1.1, AISLE_H)


# ── The west front ───────────────────────────────────────────────────────────
def niches(u0, u1, y0, y1, n, w0, stat=1.0, gab=False, trefoil=False, seed=0):
    """A tier of niches between shafts, with statues in part of them."""
    g = (u1 - u0) / n
    al = [op(u0 + (k + 0.5) * g, g * 0.72, y0 + 0.25, y1 - (0.9 if gab else 0.35)) for k in range(n)]
    wall(ST, u0, u1, y0, y1, WEST, w0, al, 3)
    rr = np.random.default_rng(seed)
    for k, o in enumerate(al):
        recess(ST, o, 0.42, SHADE, SHADE, w0, 0.85, n=3); band(ST, o, 0.1, LIGHT, w0 + 0.08, n=3)
        if gab:
            slab(ST, [(o[0] - g * 0.46, y1 - 1.25), (o[0], y1 - 0.02), (o[0], y1 + 0.2), (o[0] - g * 0.5, y1 - 1.05)], w0, w0 + 0.16, LIGHT)
            slab(ST, [(o[0] + g * 0.46, y1 - 1.25), (o[0], y1 - 0.02), (o[0], y1 + 0.2), (o[0] + g * 0.5, y1 - 1.05)], w0, w0 + 0.16, LIGHT)
        if rr.random() < stat:
            h = min(2.75, (o[3] - o[2]) * 0.72)
            bx(SC, o[0] - 0.24, o[0] + 0.24, o[2], o[2] + 0.4, w0 - 0.35, w0 + 0.14, LIGHT, "xXZY")
            figure(SC, o[0], o[2] + 0.4, w0 - 0.08, h, CARVE, 0, rr.uniform(-5, 5), robe=True, seg=5, flat_z=0.75,
                   la=((0.18, 0.62, 0.12), (0.08, 0.70, 0.22)) if rr.random() < 0.6 else None)
    for k in range(n + 1):
        x = min(max(u0 + k * g, u0 + 0.09), u1 - 0.09)
        prism(ST, 0.085, 0.085, y0 + 0.25, al[0][3] - al[0][4], LIGHT, 5, x, w0 + 0.09, caps="")
        prism(SC, 0.09, 0.17, al[0][3] - al[0][4], al[0][3] - al[0][4] + 0.28, CARVE, 5, x, w0 + 0.09)


def lozenges(u0, u1, y0, y1, w0):
    """The diaper band of quatrefoils and half quatrefoils."""
    rect(ST, u0, u1, y0, y1, WEST, w0)
    n = max(1, int(round((u1 - u0) / 1.5))); g = (u1 - u0) / n
    m = (y0 + y1) / 2
    for k in range(n):
        x = u0 + (k + 0.5) * g
        for s in (-1, 1):
            for q in (-1, 1):
                bar(ST, (x + s * g / 2, m), (x, m + q * (y1 - y0) / 2), 0.17, LIGHT, w0 + 0.09)
        disc(ST, x, m, 0.32, SHADE, w0 + 0.04, 6); ring(ST, x, m, 0.32, 0.46, LIGHT, w0 + 0.1, 6)
    for y in (y0, y1):
        cornice(ST, u0, u1, y - 0.12, 0.28, 0.24, LIGHT, w0)


T_ = (3.8, 9.2, 14.4, 20.2, 22.8, 29.2, 33.7)


def turret_face(w, seed, low=True):
    """One face of a corner tower of the west front, w wide: six tiers."""
    h = w / 2
    if low:
        rect(AS, -h, h, 1.9, T_[0], WEST, 0); base(-h, h)
        niches(-h, h, T_[0], T_[1], 3, 0, 0.75, True, seed=seed); cornice(ST, -h, h, T_[1] - 0.1, 0.35, 0.3, LIGHT)
        niches(-h, h, T_[1] + 0.2, T_[2], 4, 0, 0.7, seed=seed + 1)
    else:
        rect(AS, -h, h, FOUND, T_[2], WEST)
    cornice(ST, -h, h, T_[2] - 0.1, 0.4, 0.4, LIGHT)
    niches(-h, h, T_[2] + 0.3, T_[3], 4, 0, 0.6 if low else 0, seed=seed + 2)
    lozenges(-h, h, T_[3], T_[4], 0)
    o = op(0, w * 0.8, T_[4] + 0.4, T_[5] - 0.35)
    wall(ST, -h, h, T_[4], T_[5], WEST, 0, [o], 4); recess(ST, o, 0.35, SHADE, WEST, 0, 0.9, n=4); band(ST, o, 0.2, LIGHT, 0.1, n=4)
    for s in (-1, 1):
        q = op(s * w * 0.18, w * 0.27, T_[4] + 0.8, T_[4] + 4.1)
        flat(ST, shape(q, 0, 3), DEEP, -0.31); band(ST, q, 0.13, LIGHT, -0.22, n=3)
        if low:
            figure(SC, q[0], q[2] + 0.2, -0.05, 2.5, CARVE, 0, 4 * s, robe=True, seg=5, flat_z=0.75)
    ring(ST, 0, T_[4] + 4.7, 0.3, 0.46, LIGHT, -0.2, 8); disc(ST, 0, T_[4] + 4.7, 0.3, DEEP, -0.3, 8)
    cornice(ST, -h, h, T_[5] - 0.1, 0.35, 0.35, LIGHT)
    niches(-h, h, T_[5] + 0.2, T_[6], 3, 0, 0.35 if low else 0, seed=seed + 3)
    n = int(w / 0.5)
    for k in range(n):
        x = -h + (k + 0.5) * w / n
        bx(ST, x - 0.12, x + 0.12, T_[6] - 0.3, T_[6] + 0.1, 0, 0.3, SHADE, "xXZy")
    bx(ST, -h - 0.45, h + 0.45, T_[6] + 0.1, T_[6] + 0.75, -0.3, 0.45, LIGHT, "xXzZYy")


def west():
    for s in (-1, 1):                                                          # the corner towers
        cx, cz = s * 14.85, (65.25 + Z_F) / 2
        hx, hz = 2.25, (Z_F - 65.25) / 2
        for k, (ang, d, w) in enumerate(((0, hz, 4.5), (90 * s, hx, 4.6), (180, hz, 4.5), (-90 * s, hx, 4.6))):
            with at(ang, cx + (d * s if k == 1 else -d * s if k == 3 else 0), cz + (d if k == 0 else -d if k == 2 else 0)):
                if k < 2:
                    turret_face(w, 40 + 10 * k + (s > 0))
                else:
                    y0 = 12.0 if k == 2 else T_[5]
                    rect(AS, -w / 2, w / 2, y0, T_[6], WEST); cornice(ST, -w / 2, w / 2, T_[5], 0.35, 0.3, LIGHT)
                    bx(ST, -w / 2 - 0.45, w / 2 + 0.45, T_[6] + 0.1, T_[6] + 0.75, -0.3, 0.45, LIGHT, "xXzZYy")
                    if k == 2:
                        o = op(0, 1.1, 24, 28); flat(ST, shape(o, 0, 3), DEEP, 0.03); band(ST, o, 0.2, LIGHT, 0.1, n=3)
        deck(PB, [(cx - 2.2, cz - 2.2), (cx + 2.2, cz - 2.2), (cx + 2.2, cz + 2.2), (cx - 2.2, cz + 2.2)], T_[6] + 0.6, LEAD_D)
        spirelet(cx, cz, 1.7, T_[6] + 0.6, 8.6, STONE, 3)
        for q in (-1, 1):
            for e in (-1, 1):
                pin(cx + q * 1.95, cz + e * 1.95, T_[6] + 0.7, 0.55, 3.6)
    with at(0, 0, Z_F):
        L = 12.6
        base(-L, L)
        for s in (-1, 1):                                                      # the side bays: doorway, great window, upper windows
            a, b = sorted((s * 6.5, s * L))
            m = s * 9.4
            dr = op(m, 1.5, 0.12, 3.5)
            rect(AS, a, b, 1.9, 6.0, WEST)
            flat(ST, shape(op(m, 2.6, 0.12, 4.0), 0.0, 4), LIGHT, 0.62); flat("madera", shape(dr, 0, 4), WOOD, 0.72); band(ST, dr, 0.22, LIGHT, 0.8, n=4); band(ST, dr, 0.5, SHADE, 0.7, n=4)
            for q, w_, y in ((0, 1.9, 6.6), (-2.3 * s, 1.0, 5.6), (2.3 * s, 1.0, 5.6)):
                slab(ST, [(m + q - w_, y - 2.4 * (w_ / 1.9) ** 0.6), (m + q, y), (m + q + w_, y - 2.4 * (w_ / 1.9) ** 0.6)], 0, 0.85 if q == 0 else 0.4, LIGHT)
                lat(SC, [(0.1, y - 0.2), (0.22, y + 0.15), (0.06, y + 0.5)], CARVE, 6, m + q, 0.5)
            o = op(m, 3.5, 6.3, 12.6, 2.8)
            wall(ST, a, b, 6.0, 13.8, WEST, 0, [o], 6)
            window(ST, o, 0.6, LIGHT, PANE, 2, 0.24, 0.3, 0.9, 0, True, 6)
            cornice(ST, a, b, 13.8, 0.4, 0.35, LIGHT)
            al = [op(m + q * 1.35, 2.5, 14.9, 19.3, 1.9) for q in (-1, 1)]
            wall(ST, a, b, 14.2, T_[3], WEST, 0, al, 4)
            for o in al:
                window(ST, o, 0.5, LIGHT, PANE, 2, 0.16, 0.2, 0.9, 0, True, 4)
            lozenges(a, b, T_[3], T_[4], 0)
            al = [op(m + q * 1.45, 2.7, T_[4] + 0.4, 28.2, 2.2) for q in (-1, 1)]
            wall(ST, a, b, T_[4], T_[5], WEST, 0, al, 4)
            for i, o in enumerate(al):
                recess(ST, o, 0.35, SHADE, WEST, 0, 0.9, n=4); band(ST, o, 0.2, LIGHT, 0.1, n=4)
                for q in (-1, 1):
                    p = op(o[0] + q * 0.6, 0.95, o[2] + 0.2, 26.2)
                    flat(ST, shape(p, 0, 3), DEEP, -0.31); band(ST, p, 0.12, LIGHT, -0.22, n=3)
                    figure(SC, p[0], p[2] + 0.3, -0.05, 2.4, CARVE, 0, 3 * q, robe=True, seg=5, flat_z=0.75)
                ring(ST, o[0], 26.9, 0.28, 0.44, LIGHT, -0.2, 8)
            cornice(ST, a, b, T_[5] - 0.1, 0.3, 0.3, LIGHT)
            niches(a, b, T_[5] + 0.2, 31.2, 7, 0, 0.0, seed=70)
            bx(ST, a, b, 31.2, 31.8, -0.5, 0.3, LIGHT, "zZYy"); rect(AS, a, b, T_[5], 31.8, WEST, -0.5)
            # the niched buttresses beside the nave
            with at(0, s * 5.8, 0):
                for (y0, y1, p) in ((1.9, T_[0], 1.0), (T_[0], T_[1], 1.0), (T_[1], T_[2], 0.9), (T_[2], T_[3], 0.8), (T_[3], T_[4], 0.7), (T_[4], T_[5], 0.6), (T_[5], 32.0, 0.5)):
                    if y0 in (1.9, T_[3]):
                        rect(AS if y0 < 3 else ST, -0.75, 0.75, y0, y1, WEST, p)
                    else:
                        niches(-0.75, 0.75, y0, y1, 1, p, 1.0, y0 == T_[0], seed=int(y0 * 10) + (s > 0))
                    for q in (-1, 1):
                        add(ST, [(q * 0.75, y0, 0), (q * 0.75, y0, p), (q * 0.75, y1, p), (q * 0.75, y1, 0)], WEST, (q, 0, 0))
                    bx(ST, -0.85, 0.85, y1 - 0.12, y1 + 0.14, 0, p + 0.14, LIGHT, "xXZYy")
                base(-0.8, 0.8, 1.0)
                hip(ST, [(-0.8, -0.5), (0.8, -0.5), (0.8, 0.6), (-0.8, 0.6)], 32.1, 1.0, LIGHT)
        # the nave bay: row of saints, the triple window, the quatrefoil panels
        rect(AS, -5.05, 5.05, 1.9, 9.4, WEST)
        niches(-5.05, 5.05, 9.4, 14.2, 9, 0, 0.9, seed=91); cornice(ST, -5.05, 5.05, 14.2, 0.45, 0.35, LIGHT)
        al = [op(-3.1, 1.85, 15.0, 24.0, 1.6), op(0, 2.6, 15.0, 26.1, 2.3), op(3.1, 1.85, 15.0, 24.0, 1.6)]
        wall(ST, -5.05, 5.05, 14.6, T_[5], WEST, 0, al, 5)
        for o in al:
            recess(ST, o, 0.8, LIGHT, PANE, 0, 0.86, pmat=GL, n=5); band(ST, o, 0.34, LIGHT, 0.14, n=5); band(ST, o, 0.55, SHADE, 0.07, n=5)
            for y in np.arange(16.2, o[3] - 1.8, 1.2):
                rect(ST, o[0] - o[1] * 0.42, o[0] + o[1] * 0.42, y, y + 0.07, DEEP, -0.74)
        for x in (-4.3, -1.75, 1.75, 4.3):
            for y0, y1 in ((15.0, 18.6), (18.75, 22.3)):
                prism(ST, 0.13, 0.13, y0, y1, SHADE, 6, x, 0.2, caps="")
            for y in (18.55, 22.25):
                prism(SC, 0.24, 0.24, y, y + 0.28, CARVE, 6, x, 0.2)
        for s in (-1, 1):
            lozenges(*sorted((s * 1.95, s * 5.05)), 26.6, 28.8, 0.02)
        cornice(ST, -5.05, 5.05, T_[5] - 0.12, 0.35, 0.35, LIGHT)
        # the gable
        apx, hw = 39.6, 5.7
        top = lambda u: apx - abs(u) * (apx - T_[5] - 0.2) / hw                     # noqa: E731
        gl = [op(x, 0.8, 29.7, t, 0.75) for x, t in ((-2.45, 32.4), (-0.95, 32.6), (0.95, 32.6), (2.45, 32.4))]
        wall(ST, -hw, hw, T_[5] + 0.2, 0, WEST, 0, gl, 3, top=top)
        for o in gl:
            recess(ST, o, 0.45, LIGHT, PANE, 0, 0.9, pmat=GL, n=3); band(ST, o, 0.24, LIGHT, 0.12, n=3)
        for s in (-1, 1):
            disc(GL, s * 1.7, 33.75, 0.42, PANE, 0.05, 8); ring(ST, s * 1.7, 33.75, 0.42, 0.68, LIGHT, 0.12, 8)
            slab(ST, [(s * hw, T_[5] + 0.1), (0, apx), (0, apx + 0.55), (s * (hw + 0.35), T_[5] + 0.45)], -0.9, 0.3, LIGHT)
            for t in np.linspace(0.12, 0.92, 9):
                ball(SC, s * hw * (1 - t), top(hw * (1 - t)) + 0.55, 0.1, 0.14, CARVE, 4)
        V = [(0.85 * math.sin(a) * (0.75 if math.cos(a) > 0 else 1), 35.8 + 1.35 * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 13)[:-1]]   # Christ in the vesica
        flat(ST, V, SHADE, 0.05); strip(ST, V + [V[0]], [(x * 1.25, 35.8 + (y - 35.8) * 1.2) for x, y in V + [V[0]]], LIGHT, 0.14)
        person(SC, 0, 34.9, 0.12, 1.7, CARVE, 0, "sit")
        add(AS, [(-hw, T_[5], -0.9), (hw, T_[5], -0.9), (0, apx, -0.9)], SHADE, (0, 0, -1))
        cross(apx + 0.5, -0.2, 0, 1.25)
        # the triple porch
        P = 1.75
        for s, w_, y, ap in ((0, 4.1, 10.3, 7.1), (-1, 1.9, 8.1, 5.4), (1, 1.9, 8.1, 5.4)):
            u = s * 3.65
            o = op(u, w_, 0.12, ap, w_ * 0.62)
            e = w_ / 2 + 0.42
            wall(ST, u - e, u + e, 0.12, 0, WEST, P, [o], 6, top=lambda v: y - abs(v - u) * (y - ap + 1.7) / e)
            b = recess(ST, o, 1.5, LIGHT, SHADE, P, 0.86, n=6)
            for q, c in ((0.28, LIGHT), (0.5, SHADE)):
                band(ST, o, q, c, P + 0.2 - q * 0.25, n=6)
            for q in (-1, 1):
                slab(ST, [(u + q * e, ap - 1.7), (u, y), (u, y + 0.4), (u + q * (e + 0.3), ap - 1.5)], P - 0.2, P + 0.3, LIGHT)
                prism(ST, 0.16, 0.16, 0.12, ap - o[4], SHADE, 6, u + q * w_ * 0.47, P + 0.1, caps=""); prism(SC, 0.17, 0.3, ap - o[4], ap - o[4] + 0.35, CARVE, 6, u + q * w_ * 0.47, P + 0.1)
                add(PB, [(u, y, P), (u, y, 0), (u + q * e, ap - 1.7, 0), (u + q * e, ap - 1.7, P)], SHADE, (q, 1, 0))
            cross(y + 0.3, P, u, 0.5)
            if s == 0:
                for q in (-1, 1):
                    dd = op(q * 0.87, 1.45, 0.12, 4.6)
                    flat("madera", shape(dd, 0, 4), WOOD, P - 1.42); band(ST, dd, 0.16, LIGHT, P - 1.3, n=4)
                ring(ST, 0, 5.3, 0.35, 0.55, LIGHT, P - 1.35, 8); figure(SC, 0, 7.5, P + 0.15, 1.9, CARVE, 0, 0, robe=True, seg=6)
            else:
                qd = op(u, w_ * 0.36, 0.5, 3.6)
                for q in (-1, 1):
                    band(ST, op(u + q * 0.4, 0.62, 0.6, 3.6), 0.1, LIGHT, P - 1.4, n=3)
        bx(GR, -7.5, 7.5, -0.4, 0.12, 0, P + 1.2, LIGHT, "xXZY"); bx(GR, -8, 8, -0.4, 0.0, P + 1.2, P + 1.7, PATH, "xXZY")
    with at(180, 0, Z_W - 0.2):                                                 # the back of the screen, above the aisle roofs
        for s in (-1, 1):
            a, b = sorted((s * NW, s * 12.6))
            rect(AS, a, b, AISLE_H, 31.8, STONE)
            for y in (15.5, 20.5, 25.5):
                o = op((a + b) / 2, 1.2, y, y + 3.4); flat(ST, shape(o, 0, 3), DEEP, 0.03); band(ST, o, 0.18, LIGHT, 0.1, n=3)


# ── The body of the church ───────────────────────────────────────────────────
def body():
    nb = mids(NAVE)
    aisle(90, AW, 6.9, 65.2, nb)
    aisle(-90, AW, 6.9, 35.3, nb[:5]); aisle(-90, AW, 43.5, 65.2, nb[7:])
    for s in (1, -1):
        a = 90 * s
        high(a, NW, 6.85, 67.6, nb)
        aisle(a, AW, -24.2, -13.8, (-16.5, -21.6)); high(a, NW, -24.2, -14.0, (-16.5, -21.6))
        aisle(a, AW, -53.0, -41.65, (-47.4, -51.75) if s < 0 else (-47.4, -51.9), spec=[(-0.8, 1.05, 10.1), (0.8, 1.05, 10.1)]); high(a, NW, -53.0, -41.65, (-44.5, -49.6))
        aisle(a, AW - 0.02, -64.35, -53.0, (-55.8, -61.0))
        aisle(180, 64.38, s * 9.85, s * AW, (s * 11.65,), spec=[(0, 1.5, 10.1)])
        aisle(a, 9.84, -75.8, -64.4, (-67.4, -72.4))
        x0, x1 = (13.45, 32.7) if s < 0 else (13.45, 33.0)
        cs = [s * v for v in (16.6, 23.1, 29.0)]
        high(0, 6.85, s * x0, s * x1, cs, low=1.0)
        high(0, 6.85, s * 7.0, s * 13.45, [s * 10.2], y0=11.5); high(0, -24.2, s * 7.0, s * 13.45, [s * 10.2], y0=11.5, spec=[(-1.4, 1.0, 23.2), (0, 1.1, 24.4), (1.4, 1.0, 23.2)])
        aisle(180, 14.0, s * x0, s * x1, cs); high(180, 7.0, s * 7.0, s * x1, [s * 10.2] + cs)
        x1 = 23.1 if s < 0 else 23.8
        cs = [s * 15.7, s * 20.3]
        with_low = [(-0.85, 1.15, 10.1), (0.85, 1.15, 10.1)]
        high(0, -24.2, s * x0, s * x1, cs, low=0.85, spec=[(-1.4, 1.0, 23.2), (0, 1.1, 24.4), (1.4, 1.0, 23.2)])
        aisle(180, 41.65, s * x0, s * x1, cs, spec=with_low); high(180, 34.6, s * 7.0, s * x1, [s * 9.8] + cs, spec=[(-1.4, 1.0, 23.2), (0, 1.1, 24.4), (1.4, 1.0, 23.2)])
        for z in (S_BUTT if s > 0 else N_BUTT):
            butt(a, AW, z)
        for z in (-19.0, -44.6, -50.3):
            butt(a, AW, z)
        for z in ((25.0, 54.3) if s < 0 else (25.0, 42.6, 54.3)):               # the few flying buttresses of the nave
            with at(0, 0, z):
                P = [(AW - 0.2, AISLE_H + 0.4), (AW - 0.2, AISLE_H + 3.2), (NW, 23.2), (NW, 21.6), (AW - 1.2, AISLE_H + 1.4)]
                slab(ST, [(s * x, y) for x, y in P], -0.35, 0.35, LIGHT); bx(ST, *sorted((s * (AW - 0.9), s * (AW + 0.5))), AISLE_H, AISLE_H + 3.4, -0.45, 0.45, STONE)
                hip(ST, [(s * AW - 0.9, -0.55), (s * AW + 0.7, -0.55), (s * AW + 0.7, 0.55), (s * AW - 0.9, 0.55)], AISLE_H + 3.4, 0.9, LIGHT, (0.01, 0.01))
        for x in ((19.8, 26.4) if s > 0 else (19.8, 26.2)):
            butt(0, 6.85, s * x, 1.3, 0.95, 17.5); butt(180, 14.0, s * x)
        butt(0, -24.2, s * 18.0, 0.9, 0.8, 17.5); butt(180, 41.65, s * 18.0)
        lean(s, NW, AW - 0.35, 6.85, 67.6); lean(s, NW, AW - 0.35, -24.2, -14.0); lean(s, NW, AW - 0.35, -53.0, -41.65)
        corner(s * 9.7, -75.6, 15.6, 0.85, 5.0, low=False)
        corner(s * NW, Z_E - 0.2, EAVE + 2.8, 0.95, 6.5, y0=AISLE_H, low=False)
    with at(90):                                                               # east aisles of the transepts (local x = −z, z = x)
        lean(1, 7.0, 13.65, -32.4, 32.7); lean(1, 34.6, 41.3, -22.8, 23.5)
    gable_roof(0, NW + 0.25, Z_E, Z_W - 0.3, EAVE + 0.35, RIDGE)
    with at(0):
        gable_roof(0.07, 7.15, -32.2, 32.5, EAVE + 0.35, RIDGE, 90); gable_roof(29.4, 5.4, -22.6, 23.3, EAVE + 0.35, RIDGE_E, 90)
    gable_roof(0.05, 9.8, -75.4, Z_E, AISLE_H + 0.35, 19.6)
    for x in (-11.65, 11.65):
        gable_roof(x, 1.85, -64.0, Z_E, AISLE_H + 0.35, 15.2)
    front(-90, 32.71, -0.07, 6.95, RIDGE, (-14.1, -7.0), True); front(90, 33.0, -0.07, 6.95, RIDGE, (-13.7, -7.0), True)
    front(-90, 23.1, -29.4, 5.2, RIDGE_E, (-41.6, -34.6), False); front(90, 23.8, -29.4, 5.2, RIDGE_E, (-41.6, -34.6), False)
    # the presbytery gable above the retrochoir, and the end of the Trinity chapel
    with at(180, 0, Z_E):
        al = lancets(0, [(-2.6, 1.4, 23.6), (0, 1.6, 24.8), (2.6, 1.4, 23.6)], 20.2)
        wall(AS, -NW, NW, AISLE_H, EAVE + 0.3, STONE, 0, al, 3); cornice(ST, -NW, NW, EAVE, 0.3, 0.2, LIGHT)
        top = lambda u: RIDGE + 0.9 - abs(u) * (RIDGE + 0.6 - EAVE) / NW           # noqa: E731
        gl = lancets(0, [(-1.7, 1.0, 29.4), (0, 1.1, 30.8), (1.7, 1.0, 29.4)], EAVE + 1.2)
        wall(AS, -NW, NW, EAVE + 0.3, 0, STONE, 0, gl, 3, top=top)
        for s in (-1, 1):
            slab(ST, [(s * NW, top(NW)), (0, top(0)), (0, top(0) + 0.45), (s * (NW + 0.2), top(NW) + 0.45)], -0.6, 0.25, LIGHT)
        cross(RIDGE + 1.2)
    with at(180, 0.12, -75.83):
        al = lancets(0, [(-3.1, 1.6, 9.6), (0, 1.9, 11.0), (3.1, 1.6, 9.6)], 2.6)
        wall(AS, -9.8, 9.8, 1.9, AISLE_H, STONE, 0, al, 3); base(-9.8, 9.8)
        top = lambda u: 20.6 - abs(u) * (20.6 - AISLE_H - 0.3) / 9.8               # noqa: E731
        gl = lancets(0, [(-1.7, 1.0, 16.4), (0, 1.1, 17.6), (1.7, 1.0, 16.4)], 13.6)
        wall(AS, -9.8, 9.8, AISLE_H, 0, STONE, 0, gl, 3, top=top); cornice(ST, -9.8, 9.8, AISLE_H - 0.2, 0.3, 0.2, LIGHT)
        for s in (-1, 1):
            slab(ST, [(s * 9.8, top(9.8)), (0, top(0)), (0, top(0) + 0.4), (s * 10, top(9.8) + 0.4)], -0.6, 0.25, LIGHT)
            with at(0, s * 5.0, 0):
                bx(AS, -0.45, 0.45, FOUND, 11.0, 0, 1.2, STONE, "xXZY")
        add(AS, [(-9.8, AISLE_H, -0.6), (9.8, AISLE_H, -0.6), (0, 20.6, -0.6)], SHADE, (0, 0, -1)); cross(20.9)
    porch()


def porch():
    """The north porch: a tall moulded arch, two pairs of lights above, gable and pinnacles; its sides with blind arcades."""
    with at(-90, -25.5, 39.4):
        o = op(0, 4.4, 0.1, 8.1, 3.4)
        wall(AS, -4.1, 4.1, 0.1, 10.0, STONE, 0, [o], 6)
        b = recess(ST, o, 3.0, LIGHT, DEEP, 0, 0.94, n=6)
        for t, c, w in ((0.3, LIGHT, 0.16), (0.55, SHADE, 0.1), (0.8, LIGHT, 0.05)):
            band(ST, o, t, c, w, n=6)
        for s in (-1, 1):
            q = op(s * 0.95, 1.6, 0.1, 5.0); flat("madera", shape(q, 0, 4), WOOD, -2.9); band(ST, q, 0.2, LIGHT, -2.8, n=4)
            for k in range(2):
                prism(ST, 0.13, 0.13, 0.1, 4.7, SHADE, 6, s * (2.35 + 0.3 * k), 0.14, caps=""); prism(SC, 0.14, 0.26, 4.7, 5.0, CARVE, 6, s * (2.35 + 0.3 * k), 0.14)
            bx(AS, *sorted((s * 3.5, s * 4.7)), FOUND, 9.4, 0, 1.3, STONE, "xXZY"); bx(AS, *sorted((s * 3.6, s * 4.6)), 9.4, 13.6, 0, 0.7, STONE, "xXZY")
            pin(s * 4.0, 0.1, 13.6, 1.0, 5.2)
        cornice(ST, -4.1, 4.1, 9.9, 0.3, 0.2, LIGHT)
        top = lambda u: 19.4 - abs(u) * 6.6 / 4.1                                   # noqa: E731
        al = [op(s * 1.35, 2.3, 10.7, 14.3, 1.7) for s in (-1, 1)]
        wall(AS, -4.1, 4.1, 10.0, 0, STONE, 0, al, 4, top=top)
        for o in al:
            window(ST, o, 0.45, LIGHT, PANE, 2, 0.16, 0.2, 0.9, 0, True, 4)
        ring(ST, 0, 15.9, 0.5, 0.75, LIGHT, 0.1, 8); disc(ST, 0, 15.9, 0.5, DEEP, 0.04, 8)
        for s in (-1, 1):
            slab(ST, [(s * 4.1, 12.8), (0, 19.4), (0, 19.8), (s * 4.3, 13.2)], -0.6, 0.25, LIGHT)
        cross(19.8)
        add(AS, [(-4.1, 12.5, -0.6), (4.1, 12.5, -0.6), (0, 19.4, -0.6)], SHADE, (0, 0, -1))
    for ang, d in ((0, 43.48), (180, -35.3)):
        fr, U = face(ang, d)
        with fr:
            a, b = sorted((U(-25.5), U(-13.45)))
            al = lancets((a + b) / 2, [(-3.2, 1.0, 11.4), (0, 1.0, 11.4), (3.2, 1.0, 11.4)], 8.4)
            wall(AS, a, b, 1.9, AISLE_H, STONE, 0, al, 3); base(a, b); corbels(a, b, AISLE_H); cornice(ST, a, b, 7.4, 0.3, 0.18, LIGHT)
    gable_roof(-39.4, 4.0, -25.3, -13.0, AISLE_H + 0.35, 18.6, 90)


# ── Tower and spire ──────────────────────────────────────────────────────────
def tower():
    T = 6.85
    for q in range(4):
        with at(90 * q):
            with at(0, 0, T):
                rect(AS, -T, T, 24.5, 35.6, STONE)
                al = [op(-5.0 + 1.25 * k, 0.8, 36.4, 40.0) for k in range(9)]     # the early lantern stage
                wall(ST, -T, T, 35.6, 41.0, STONE, 0, al, 3)
                for i, o in enumerate(al):
                    recess(ST, o, 0.3, LIGHT, PANE if i in (1, 4, 7) else SHADE, 0, 0.88, n=3); band(ST, o, 0.13, LIGHT, 0.09, n=3)
                lozenge(-T, T, 41.0, 42.4)
                stage(T, 42.4, 53.6, 1); lozenge(-T, T, 53.6, 55.0); stage(T, 55.0, 66.4, 2); lozenge(-T, T, 66.4, 67.6)
                n = 17                                                         # the pierced parapet of lozenges
                bx(ST, -T, T, 67.6, 67.95, -0.4, 0.38, LIGHT, "zZYy"); bx(ST, -T, T, 69.35, 69.6, -0.12, 0.42, LIGHT, "zZYy")
                g = 2 * T / n
                for k in range(n):
                    x = -T + (k + 0.5) * g
                    for s in (-1, 1):
                        bar(ST, (x - s * g / 2, 67.95), (x + s * g / 2, 69.35), 0.13, LIGHT, 0.3); bar(ST, (x - s * g / 2, 67.95), (x + s * g / 2, 69.35), 0.13, SHADE, 0.02)
                for x in (-3.4, 0, 3.4):
                    pin(x, 0.1, 69.3, 0.42, 2.7)
        with at(45 + 90 * q):                                                   # corner turrets and the clusters of pinnacles
            r = T * math.sqrt(2) - 0.35
            with at(0, 0, r):
                prism(ST, 1.15, 1.15, 24.5, 69.6, STONE, 8, caps="")
                for y in (35.6, 41.0, 42.3, 47.8, 53.6, 54.9, 60.6, 66.4, 67.5, 69.4):
                    prism(ST, 1.18, 1.36, y, y + 0.3, LIGHT, 8)
                for k in range(-2, 3):
                    with at(45 * k):
                        for y0, y1 in ((43.0, 47.4), (48.6, 53.2), (55.7, 60.2), (61.4, 66.0)):
                            flat(ST, shape(op(0, 0.5, y0, y1), 0, 2), SHADE, 1.19)
                pin(0, 0, 69.7, 1.5, 6.6)
                for s in (-1, 1):
                    pin(s * 1.05, -0.7, 69.4, 0.55, 4.6)
            with at(0, 0, r - 2.7):                                              # the taller ones that stand on the broaches of the spire
                bx(ST, -0.8, 0.8, 68, 73.6, -1.6, 0.7, STONE, "xXZY")
                o = op(0, 0.8, 70.2, 73.0); flat(ST, shape(o, 0, 3), DEEP, 0.74); band(ST, o, 0.16, LIGHT, 0.8, n=3)
                pin(0, 0, 73.4, 1.25, 8.6)
                for s in (-1, 1):
                    pin(s * 0.95, 0.25, 72.0, 0.45, 5.0)
    deck(PB, [(-T, -T), (T, -T), (T, T), (-T, T)], 68.2, LEAD_D)
    # the octagonal spire with its three carved bands
    apo, y0 = 5.25, 68.2
    A = lambda y: apo + (0.22 - apo) * (y - 69.0) / (SPIRE_TOP - 69.0)              # noqa: E731
    cuts = [y0, 72.5, 77.0, 81.5, 85.4, 88.6, 93.2, 97.6, 100.6, 105.0, 109.0, 111.4, 116.4, SPIRE_TOP]
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        bd = i in (4, 7, 10)
        prism(SC if bd else AS, A(a) + 0.09 * bd, A(b) + 0.09 * bd, a, b, SHADE if bd else np.array(STONE) * (0.97 + 0.03 * (i % 2)), 8, caps="")
        if bd:
            for y in (a, b):
                prism(ST, A(y) + 0.2, A(y) + 0.16, y - 0.12, y + 0.14, LIGHT, 8)
            for k in range(8):
                with at(45 * k):
                    h = A((a + b) / 2) * math.tan(math.pi / 8)
                    n = 3 if h > 1.2 else 2
                    for j in range(n):
                        x0, x1 = -h + 2 * h * j / n, -h + 2 * h * (j + 1) / n
                        for u0, u1 in ((x0, x1), (x1, x0)):
                            add(SC, [(u0 - 0.07, a, A(a) + 0.15), (u0 + 0.07, a, A(a) + 0.15), (u1 + 0.07, b, A(b) + 0.15), (u1 - 0.07, b, A(b) + 0.15)], LIGHT, (0, 0.1, 1))
        elif 0 < i:
            prism(ST, A(a) + 0.05, A(a) + 0.03, a - 0.05, a + 0.06, SHADE, 8, caps="")
    for k in range(8):                                                          # crocketed arrises
        with at(22.5 + 45 * k):
            q = 1 / math.cos(math.pi / 8)
            limb(ST, (0, y0, A(y0) * q), (0, SPIRE_TOP - 0.4, A(SPIRE_TOP - 0.4) * q), 0.17, 0.08, LIGHT, 4)
            for y in np.arange(71.5, 118, 2.3):
                r = A(y) * q
                add(SC, [(-0.09, y, r + 0.1), (0.09, y, r + 0.1), (0, y + 0.28, r + 0.42)], CARVE, (0, -0.3, 1)); add(SC, [(-0.09, y + 0.34, r + 0.05), (0.09, y + 0.34, r + 0.05), (0, y + 0.28, r + 0.42)], CARVE, (0, 1, 0.3))
    for q in range(4):                                                          # the lucarnes
        with at(90 * q, 0, 0):
            w = apo + 0.75
            o = op(0, 1.7, 69.4, 74.6)
            wall(ST, -1.45, 1.45, 68.2, 0, STONE, w, [o], 4, top=lambda u: 78.0 - abs(u) * 2.6)
            recess(ST, o, 0.5, LIGHT, DEEP, w, 0.9, n=4); band(ST, o, 0.2, LIGHT, w + 0.1, n=4); rect(ST, -0.08, 0.08, 69.4, 74.0, LIGHT, w - 0.35)
            for s in (-1, 1):
                add(ST, [(s * 1.45, 68.2, w), (s * 1.45, 74.2, w), (s * 1.45, 74.2, 3.5), (s * 1.45, 68.2, 3.5)], STONE, (s, 0, 0))
                add(ST, [(s * 1.6, 74.0, w + 0.2), (0, 78.2, w + 0.2), (0, 78.2, 3.6), (s * 1.6, 74.0, 3.6)], LIGHT, (s * 2, 1, 0))
                pin(s * 1.75, w - 0.1, 69.0, 0.5, 6.4)
            pin(0, w - 0.1, 77.4, 0.5, 5.6)
    lat(SC, [(0.25, SPIRE_TOP - 1.0), (0.7, SPIRE_TOP - 0.5), (0.72, SPIRE_TOP), (0.3, SPIRE_TOP + 0.4)], CARVE, 8)
    bx("gilt", -0.07, 0.07, SPIRE_TOP + 0.3, 123.2, -0.07, 0.07, GOLD); bx("gilt", -0.55, 0.55, 122.3, 122.45, -0.06, 0.06, GOLD)


def lozenge(u0, u1, y0, y1):
    rect(ST, u0, u1, y0, y1, SHADE, 0.02)
    n = int((u1 - u0) / 1.05); g = (u1 - u0) / n
    for k in range(n):
        x = u0 + (k + 0.5) * g
        for s in (-1, 1):
            bar(ST, (x - s * g / 2, y0 + 0.2), (x + s * g / 2, y1 - 0.2), 0.15, LIGHT, 0.12)
    for y in (y0, y1):
        bx(ST, u0, u1, y - 0.16, y + 0.16, 0, 0.32, LIGHT, "ZYy")


def stage(T, y0, y1, seed):
    """A fourteenth-century stage: two great two-light windows between panelled buttress strips, under crocketed gables."""
    al = [op(s * 2.55, 2.7, y0 + 1.0, y1 - 2.2, 2.3) for s in (-1, 1)]
    wall(AS, -T, T, y0, y1, STONE, 0, al, 5)
    for o in al:
        window(ST, o, 0.7, LIGHT, (0.10, 0.10, 0.10), 2, 0.24, 0.26, 0.88, 0, True, 5, trans=((y0 + y1) / 2 - 0.6,))
        for y in np.arange(y0 + 1.5, y1 - 4.6, 0.75):                            # louvres
            rect("madera", o[0] - 1.15, o[0] + 1.15, y, y + 0.16, DEEP, -0.66)
        for s in (-1, 1):
            slab(ST, [(o[0] + s * 1.75, y1 - 4.2), (o[0], y1 - 0.25), (o[0], y1 + 0.1), (o[0] + s * 1.95, y1 - 4.1)], 0, 0.24, LIGHT)
    for x, w in ((-5.0, 0.5), (-4.45, 0.3), (0, 0.55), (4.45, 0.3), (5.0, 0.5)):
        bx(ST, x - w / 2, x + w / 2, y0, y1 - 1.6, 0, 0.34, LIGHT, "xXZ")
        prism(ST, w * 0.42, 0.03, y1 - 1.6, y1 - 0.2, LIGHT, 4, x, 0.2, caps="")
    for x in (-0.75, 0.75):
        for a, b in ((y0 + 0.8, (y0 + y1) / 2 - 0.5), ((y0 + y1) / 2 + 0.2, y1 - 1.6)):
            flat(ST, shape(op(x, 0.5, a, b), 0, 2), SHADE, 0.03)
    cornice(ST, -T, T, (y0 + y1) / 2 - 0.3, 0.3, 0.16, LIGHT)


# ── Cloister, chapter house, vestries ────────────────────────────────────────
def cloister():
    x0, x1, z0, z1 = CLOISTER_OUT
    g0, g1, h0, h1 = GARTH
    for ang, d, a, b in ((0, h0, g0, g1), (180, -h1, g0, g1), (90, g0, h0, h1), (-90, -g1, h0, h1)):       # the garth arcades
        fr, U = face(ang, d)
        with fr:
            u0, u1 = sorted((U(a), U(b)))
            n = 11; g = (u1 - u0) / n
            al = [op(u0 + (k + 0.5) * g, 3.05, 0.75, 5.0, 1.9) for k in range(n)]
            wall(AS, u0, u1, -0.4, 6.2, STONE, 0, al, 5)
            for o in al:
                recess(ST, o, 0.55, LIGHT, (0.12, 0.115, 0.10), 0, 0.94, n=5); band(ST, o, 0.2, LIGHT, 0.1, n=5)
                for s in (-1, 1):
                    q = op(o[0] + s * 0.72, 1.36, 0.75, 3.7, 0.85)
                    band(ST, q, 0.12, LIGHT, -0.3, n=3); ring(ST, q[0], 2.95, 0.16, 0.3, LIGHT, -0.32, 6)
                    rect(ST, q[0] - 0.06, q[0] + 0.06, 0.75, 2.6, LIGHT, -0.33)
                rect(ST, o[0] - 0.1, o[0] + 0.1, 0.75, 3.2, LIGHT, -0.28)
                ring(ST, o[0], 4.0, 0.42, 0.62, LIGHT, -0.28, 10)
                bx(ST, o[0] - 1.6, o[0] + 1.6, 0.5, 0.75, 0, 0.2, LIGHT, "xXZYy")
            for k in range(n + 1):
                x = min(max(u0 + k * g, u0 + 0.4), u1 - 0.4)
                bx(AS, x - 0.36, x + 0.36, -0.4, 4.6, 0, 0.95, STONE, "xXZ"); add(ST, [(x - 0.4, 4.6, 1.0), (x + 0.4, 4.6, 1.0), (x + 0.36, 5.7, 0), (x - 0.36, 5.7, 0)], LIGHT, (0, 1, 1))
            cornice(ST, u0, u1, 6.0, 0.35, 0.3, LIGHT); bx(ST, u0, u1, 6.35, 7.0, -0.35, 0.05, STONE, "zZY")
    for ang, d, a, b in ((0, z1, 13.4, x1), (180, -z0, x0, x1), (90, x1, z0, z1), (-90, -x0, z0, 58.5)):   # the outer walls
        fr, U = face(ang, d)
        with fr:
            u0, u1 = sorted((U(a), U(b)))
            rect(AS, u0, u1, 0.9, 6.3, STONE); base_low(u0, u1); cornice(ST, u0, u1, 6.2, 0.3, 0.25, LIGHT); bx(ST, u0, u1, 6.5, 7.15, -0.35, 0.05, STONE, "zZYxX")
            for v in np.arange(u0 + 3.0, u1 - 2.0, 5.3):
                bx(AS, v - 0.4, v + 0.4, FOUND, 4.6, 0, 0.9, STONE, "xXZ"); add(ST, [(v - 0.4, 4.6, 0.9), (v + 0.4, 4.6, 0.9), (v + 0.4, 5.6, 0), (v - 0.4, 5.6, 0)], LIGHT, (0, 1, 1))
    q = [(x0 + 0.35, z0 + 0.35, x1 - 0.35, z1 - 0.35), ((x0 + g0) / 2, (z0 + h0) / 2, (x1 + g1) / 2, (z1 + h1) / 2), (g0 - 0.35, h0 - 0.35, g1 + 0.35, h1 + 0.35)]
    rg = [[(a, b), (c, b), (c, d), (a, d)] for a, b, c, d in q]
    for P, ya, Q_, yb in ((rg[0], 6.4, rg[1], 8.3), (rg[2], 6.4, rg[1], 8.3)):
        for i in range(4):
            j = (i + 1) % 4
            L = math.dist(P[i], P[j]); n = int(L / 2.4)
            up(PB, [(P[i][0], ya, P[i][1]), (P[j][0], ya, P[j][1]), (Q_[j][0], yb, Q_[j][1]), (Q_[i][0], yb, Q_[i][1])], LEAD)
    deck("suelo", [(g0, h0), (g1, h0), (g1, h1), (g0, h1)], 0.06, GRASS * 1.02)
    # the plumbery between the nave and the cloister, under its glass roof, and the wall that continues the west front
    for z in (10.0, 58.4):
        with at(180 if z < 20 else 0, 19.1, z):
            rect(AS, -5.65, 5.65, FOUND, 6.0, STONE)
    deck(PB, [(13.45, 10), (24.7, 10), (24.7, 17.5), (13.45, 17.5)], 6.0, LEAD_D); deck(PB, [(13.45, 55), (24.7, 55), (24.7, 65), (13.45, 65)], 6.0, LEAD_D)
    up(GL, [(16.2, 6.0, 17.5), (16.2, 6.0, 55.0), (24.3, 8.6, 55.0), (24.3, 8.6, 17.5)], (0.36, 0.43, 0.47))
    deck(PB, [(13.45, 17.5), (16.2, 17.5), (16.2, 55), (13.45, 55)], 5.95, LEAD_D)
    for z in np.arange(17.5, 55.1, 2.5):
        up(ST, [(16.2, 6.08, z), (16.2, 6.08, z + 0.12), (24.3, 8.68, z + 0.12), (24.3, 8.68, z)], LIGHT)
    for z, n in ((17.5, -1), (55.0, 1)):
        add(GL, [(16.2, 6, z), (24.3, 6, z), (24.3, 8.6, z)], PANE, (0, 0, n))
    with at(0, 19.0, 65.25):                                                     # the gateway beside the south tower
        o = op(1.2, 2.4, 0.1, 3.9); flat(ST, shape(o, 0, 4), DEEP, 0.03); band(ST, o, 0.35, LIGHT, 0.14, n=4)
        for k in range(8):
            bx(ST, -1.6 + k * 0.95, -1.0 + k * 0.95, 7.1, 7.7, -0.35, 0.05, LIGHT)
    # the library over the east walk
    a, b, c, d = 32.2, 53.1, 9.3, 16.3
    for ang, dd, v0, v1 in ((0, d, a, b), (180, -c, a, b), (90, b, c, d), (-90, -a, c, d)):
        fr, U = face(ang, dd)
        with fr:
            u0, u1 = sorted((U(v0), U(v1)))
            al = [op(U(x), 1.5, 7.4, 9.7, 0.9) for x in (35.0, 38.7, 42.6, 46.5, 50.3)] if v0 == a else []
            wall(AS, u0, u1, 6.0, 10.4, STONE, 0, al, 3)
            for o in al:
                window(ST, o, 0.3, LIGHT, PANE, 2, 0.12, 0.14, 0.9, 0, False, 3)
            cornice(ST, u0, u1, 10.3, 0.3, 0.25, LIGHT)
            if v0 == c:
                add(AS, [(u0, 10.4, -0.02), (u1, 10.4, -0.02), ((u0 + u1) / 2, 12.6, -0.02)], STONE, (0, 0, 1))
    gable_roof(-12.8, 3.6, a, b, 10.55, 12.8, 90)


def base_low(u0, u1):
    rect(AS, u0, u1, FOUND, 0.9, SHADE, 0.2); add(ST, [(u0, 0.9, 0.2), (u1, 0.9, 0.2), (u1, 1.05, 0), (u0, 1.05, 0)], LIGHT, (0, 1, 1))


def chapter():
    cx, cz = CH_C
    H = CH_A * math.tan(math.pi / 8)
    for k in range(8):
        ang = 45 * k
        with at(ang, cx, cz):
            with at(0, 0, CH_A):
                if k == 0:                                                      # towards the vestibule: a blind wall
                    rect(AS, -H, H, 0.9, 16.0, STONE)
                else:
                    o = op(0, 6.0, 4.0, 14.6, 4.0)
                    wall(AS, -H, H, 0.9, 16.0, STONE, 0, [o], 6)
                    recess(ST, o, 0.7, LIGHT, PANE, 0, 0.93, pmat=GL, n=6); band(ST, o, 0.36, LIGHT, 0.14, n=6)
                    for s in (-1, 1):                                           # four lights, two circles and the great one
                        q = op(s * 1.4, 2.7, 4.0, 11.9, 1.7)
                        tracery(ST, q, LIGHT, -0.5, 2, 0.16, True, 3)
                        band(ST, q, 0.14, LIGHT, -0.48, n=4)
                    ring(ST, 0, 12.6, 0.85, 1.08, LIGHT, -0.46, 14)
                    for a in range(8):
                        e = math.radians(45 * a); bar(ST, (0, 12.6), (0.9 * math.cos(e), 12.6 + 0.9 * math.sin(e)), 0.1, LIGHT, -0.47)
                    for y in (6.5, 9.0):
                        rect(ST, -2.8, 2.8, y, y + 0.1, LIGHT, -0.5)
                base_low(-H, H); cornice(ST, -H, H, 3.2, 0.3, 0.2, LIGHT); corbels(-H, H, 16.0)
        if k in (0, 7):
            pass
        with at(ang + 22.5, cx, cz):
            R0 = CH_A / math.cos(math.pi / 8)
            for y0, y1, p in ((FOUND, 1.2, 2.5), (1.2, 7.0, 2.1), (7.0, 13.0, 1.6)):
                bx(AS, -0.7, 0.7, y0, y1, R0 - 0.6, R0 + p, STONE, "xXZ"); add(ST, [(-0.75, y1, R0 + p + 0.06), (0.75, y1, R0 + p + 0.06), (0.7, y1 + 0.9, R0 + p - 0.8), (-0.7, y1 + 0.9, R0 + p - 0.8)], LIGHT, (0, 1, 1))
                add(ST, [(-0.7, y1, R0), (0.7, y1, R0), (0.7, y1, R0 + p), (-0.7, y1, R0 + p)], STONE, (0, 1, 0))
            bx(AS, -0.6, 0.6, 13.0, 17.0, R0 - 0.6, R0 + 0.75, STONE, "xXZY"); pin(0, R0 + 0.1, 17.0, 1.0, 5.4)
    prism(PB, CH_A - 0.4, 0.3, 16.4, 20.2, LEAD, 8, cx, cz)
    for k in range(8):
        with at(45 * k + 22.5, cx, cz):
            limb(PB, (0, 16.45, 10.3), (0, 20.2, 0.3), 0.12, 0.1, LEAD_D, 4)
    lat(PB, [(0.6, 20.0), (0.35, 20.5), (0.12, 21.6), (0.0, 22.4)], LEAD_D, 8, cx, cz)
    for s in (-1, 1):                                                          # the vestibule
        with at(90 * s, cx + s * 3.2, 5.6):
            rect(AS, -3.8, 3.8, FOUND, 9.0, STONE)
            o = op(0, 1.8, 2.6, 7.2); flat(GL, shape(o, 0, 4), PANE, 0.03); band(ST, o, 0.25, LIGHT, 0.12, foot=True); cornice(ST, -3.8, 3.8, 8.8, 0.3, 0.25, LIGHT)
    gable_roof(cx, 3.4, 1.6, 9.3, 9.1, 11.4)
    prism(AS, 1.5, 1.5, FOUND, 14.5, STONE, 8, 51.04, 2.28); prism(ST, 1.55, 1.8, 14.2, 14.6, LIGHT, 8, 51.04, 2.28); spirelet(51.04, 2.28, 1.55, 14.6, 4.0, LIGHT, 1)
    # the vestry (muniment room), octagonal with a copper roof, its passage and stair turret
    M = MUNIMENT
    for a, b, L in sides(M):
        with side(a, b):
            al = [op(0, 1.2, 3.2, 6.0)] if L > 3 else []
            wall(AS, -L / 2, L / 2, 0.9, 8.0, STONE, 0, al, 3)
            for o in al:
                recess(ST, o, 0.35, LIGHT, PANE, pmat=GL, n=3); band(ST, o, 0.2, LIGHT, 0.1, n=3)
            base_low(-L / 2, L / 2); cornice(ST, -L / 2, L / 2, 7.8, 0.4, 0.3, LIGHT)
    mx, mz = np.mean([p[0] for p in M]), np.mean([p[1] for p in M])
    for a, b in zip(M, M[1:] + M[:1]):
        up("cobre", [(a[0], 8.2, a[1]), (b[0], 8.2, b[1]), (mx, 11.6, mz)], COPPER)
    for ang, z in ((0, -30.6), (180, -34.3)):
        with at(ang, 26.0, z):
            rect(AS, -3.0, 3.0, FOUND, 6.8, STONE); cornice(ST, -3, 3, 6.6, 0.3, 0.25, LIGHT)
    deck(PB, [(23.8, -34.3), (29, -34.3), (29, -30.6), (23.8, -30.6)], 6.85, LEAD_D)
    prism(AS, 1.05, 1.05, FOUND, 11.0, STONE, 8, 29.0, -33.1); spirelet(29.0, -33.1, 1.15, 11.0, 3.2, LIGHT, 1)


# ── The Close ────────────────────────────────────────────────────────────────
def clip(P, b):
    for ax, lim, sg in ((0, b[0], 1), (0, b[1], -1), (1, b[2], 1), (1, b[3], -1)):
        Q_ = []
        for p, q in zip(P, P[1:] + P[:1]):
            i, j = sg * (p[ax] - lim) >= 0, sg * (q[ax] - lim) >= 0
            if i:
                Q_.append(p)
            if i != j:
                t = (lim - p[ax]) / (q[ax] - p[ax]); Q_.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        P = Q_
    return P


def close():
    deck("suelo", clip(CLOSE, LAWN_BOX), 0.03, GRASS); deck("suelo", GRASS_SE, 0.03, GRASS)
    deck("suelo", [(9.96, -75.7), (34.54, -75.91), (33.45, -64.18), (9.91, -64.25)], 0.035, GRASS * 0.98)
    for pts in PATHS + [[(-10.0, 72.9), (10.0, 72.9)], [(-28.6, 39.4), (-36.0, 39.4)]]:
        for i, (p, q) in enumerate(zip(pts, pts[1:])):
            L = math.dist(p, q); t = np.array((q[0] - p[0], q[1] - p[1])) / L; m = np.array((-t[1], t[0])) * 1.6
            a, b = np.array(p) - t * 0.6, np.array(q) + t * 0.6
            deck(GR, [tuple(a + m), tuple(b + m), tuple(b - m), tuple(a - m)], 0.10 + 0.012 * (i % 3), PATH)
    k = 0
    def tree(x, z, h, r, seed):
        g = np.random.default_rng(seed)
        leafy(x, z, 0.0, h, r, np.array((0.27, 0.41, 0.17)) * g.uniform(0.9, 1.12), seed, n=13, trunk=0.26)
    for row in TREE_ROWS:
        for p, q in zip(row, row[1:]):
            L = math.dist(p, q); n = max(1, int(L / 13.0))
            for i in range(n + (q == row[-1])):
                t = i / n
                x, z = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
                if LAWN_BOX[0] < x < LAWN_BOX[1] and LAWN_BOX[2] < z < LAWN_BOX[3]:
                    k += 1
                    g = np.random.default_rng(900 + k)
                    tree(x + g.normal(0, 0.8), z + g.normal(0, 0.8), 14 + 6 * g.random(), 5.4 + 1.6 * g.random(), 900 + k)
    for i, (x, z) in enumerate(TREES):
        tree(x, z, 17.0, 6.6, 700 + i)
    for i, (x, z) in enumerate(CEDARS):                                          # the two cedars of the cloister garth, planted in 1837
        g = np.random.default_rng(300 + i)
        limb("madera", (x, -0.2, z), (x + 0.3, 18.0 - i, z), 0.75, 0.15, (0.33, 0.27, 0.22), 7)
        for j, y in enumerate(np.linspace(6.0, 18.0 - i, 7)):
            for m in range(5 if j < 5 else 3):
                a = m * 2 * math.pi / 5 + j * 0.7 + g.uniform(-0.2, 0.2); rr = (8.0 - 0.95 * j) * g.uniform(0.55, 0.9)
                p = (x + rr * math.cos(a), y + 0.5, z + rr * math.sin(a))
                limb("madera", (x, y - 0.6, z), p, 0.2, 0.06, (0.33, 0.27, 0.22), 4)
                clump(p[0], p[1], p[2], 2.7 - 0.2 * j, np.array((0.17, 0.29, 0.19)) * g.uniform(0.9, 1.15), int(g.integers(1 << 30)), 6, 0.32)


def main():
    body(); west(); tower(); cloister(); chapter(); close()
    save("Q390150", vary=0.09, join={"madera": "plaster", "cobre": "lead", "gilt": "plaster"})


if __name__ == "__main__":
    main()
