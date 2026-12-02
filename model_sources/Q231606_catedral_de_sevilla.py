"""
Catedral de Sevilla (Q231606), Santa María de la Sede, with the Giralda (Q834479) and the Patio de los Naranjos,
Seville (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the Gothic cathedral raised 1433–1506 on the site of the Almohad great mosque (Ahmad ibn Baso, 1172),
a hall-like rectangle of five naves with side chapels, taller central nave and transept; the Renaissance Capilla Real
(Martín de Gainza, Hernán Ruiz, 1551–1575), the Sacristía Mayor (Diego de Riaño, Martín de Gainza, 1528–1547) and
the oval Sala Capitular (Hernán Ruiz, from 1558) on the south-east; the Iglesia del Sagrario (Miguel de Zumárraga,
1618–1662) on the west of the patio. Of the mosque remain the Patio de los Naranjos (the ablutions court, with the
Puerta del Perdón) and the minaret, the Giralda (Ahmad ibn Baso and Ali al-Gumari, 1184–1198), crowned in
1558–1568 by Hernán Ruiz the Younger's Renaissance bell tower and the bronze Giraldillo (Bartolomé Morel, 1568).
Public domain.

What is modelled:
- The body in three stepped tiers: the side chapels (19 m), the four aisles (25.4 m, OSM) and the central nave and
  transept (36 m, OSM), each crowned with a pierced balustrade; the "pillow" extrados of the vaults, one per bay,
  as seen from the air; the pinnacled buttresses of every pier, the intermediate piers on the aisles and the double
  flying buttresses up to the nave; chapel, aisle and clerestory windows; the crossing (cimborrio, 42 m) with its
  four corner towers (49 m, OSM).
- The west front: the porch block (24.4 m) with the Puerta de la Asunción and the side doors, its big buttresses
  with pinnacles, the rose window and the gable of the nave; the transept fronts with their rose windows, the Puerta
  de la Concepción porch to the patio (27 m) and the low porch of the Puerta del Príncipe.
- The Capilla Real: the square block (32 m), the stepped dome, the lantern with its blue-and-white tiled cupola
  (41.4 m), the half-round apse, the two side chapels (18 m) and the two round turrets (40 m).
- The south-east: the Sacristía Mayor with its dome and lantern, the oval Sala Capitular, the low offices (12 m),
  the low annex on the south-west (9.8 m) with its small courtyard.
- The Giralda: the Almohad shaft (13.6 m square, 50.85 m) in brick with the central column of twin windows and
  balconies, the side panels of sebka lattice over blind arches and the top frieze of interlaced arches; the bell
  body (to 60.45 m) with its openings and bells, the terraza de las azucenas with the four lily vases, the clock
  body, the body of the stars with its arches and the inscription band (to 74.4 m), the round body of the
  carambolas (to 81 m), the penacho with the sphere (87 m) and the Giraldillo on its pedestal (94.7 m).
- The Patio de los Naranjos: the brick floor, rows of orange trees, the central fountain; the north range with its
  merlons and the Puerta del Perdón, the east ranges (Biblioteca Colombina), the Iglesia del Sagrario with its dome.
- Not modelled: interiors, tracery of the windows (plain dark openings), sculpture, the iron railings and the
  columns with chains round the steps (gradas), the Archivo de Indias (its own model, Q477051).

Measurements (see meta.json for the sources):
- Plan and heights: OpenStreetMap relation 5641600 and its 54 building:parts (© OpenStreetMap contributors, ODbL):
  outline, the patio and the small south-west courtyard; nave and transept 36 m, aisles 25.4 m, crossing 42–43.4 m
  with corner towers to 49 m, Capilla Real 32 m / dome 37 m / lantern 41.4 m, apse 25.4 m, side chapels 18 m,
  turrets 40 m, west porch 24.4 m, side porches 20 m, Concepción porch 27 m, Sagrario 25.4 m with its dome to 43 m,
  Sacristía Mayor 20 m / dome 28.8 m / lantern 33 m, Sala Capitular 15 m / lantern 18.6 m, offices 12 m, south-west
  annex 9.8 m, patio ranges 16 m, Puerta del Perdón 24 m, Giralda stages 60.45 / 65.3 / 74.4 / 81 / 87 m.
- The bays and piers of the body from the PNOA orthophoto: outer walls at x = ±38.3, chapel/aisle line ±30.4,
  aisle/aisle line ±19.5, nave walls ±9.0; five bays of 12 m west of the transept, the transept 17 m wide, four
  bays east of it (10.5, 11, 11 and 8.5 m: the last one the row of east chapels).
- Giralda: es.wikipedia (Giralda, «Dimensiones»: shaft 50.85 m and 13.5–13.6 m square, bell body to 60.45 m,
  terrace to 65.30 m, clock body 6.8 m square to 74.40 m, carambolas 4.5 m across to 81 m, penacho to 87 m,
  Giraldillo 3.5 m — 7.5 m with its pedestal — total 94.69 m).
- The chapel tier (19 m) is not in OSM (its parts give 25.4 m for chapels and aisles together): measured on
  photographs, ±2 m.
- Ground: IGN MDT05 — the ground round the cathedral lies between 9 and 11 m above sea level, flat for the game.

Axes (docs/MODEL_SPEC.md): +Y up, the west front (Puerta de la Asunción, Avenida de la Constitución) faces +Z
(heading 265°, square to the OSM outline), +X points to 175° (south), so the patio and the Giralda are on the −X
side and the Capilla Real at −Z. Origin at the centre of the crossing (OSM way 378332093).

    python model_sources/Q231606_catedral_de_sevilla.py   -> models/Q231606/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, cap, walls, extrude, offset, ring_area, fbm, noise3, crumple,  # noqa: E402
                     tube, grid, write_glb)

rng = np.random.default_rng(1433)

STONE = (0.82, 0.74, 0.60)       # the golden-grey sandstone of the cathedral (El Puerto de Santa María)
STONE_L = (0.88, 0.82, 0.69)     # pinnacles, balustrades, cornices
STONE_D = (0.64, 0.57, 0.46)     # deep reveals, portal recesses
VAULT = (0.67, 0.64, 0.58)       # the lime-and-stone extrados of the vaults
TERR = (0.66, 0.60, 0.51)        # flat roofs
TILE = (0.62, 0.42, 0.32)
DARK = (0.10, 0.09, 0.09)
GLASS = (0.17, 0.17, 0.20)
BRICK = (0.79, 0.62, 0.49)       # the Giralda shaft
BRICK_L = (0.85, 0.70, 0.57)
BRICK_D = (0.60, 0.45, 0.36)
BELL = (0.90, 0.84, 0.72)        # the Renaissance body (stone and white render)
OCHRE = (0.82, 0.60, 0.36)
BLUE = (0.20, 0.32, 0.60)
WHITE = (0.93, 0.92, 0.88)
BRONZE = (0.32, 0.29, 0.22)
IRON = (0.16, 0.16, 0.17)
WALL_P = (0.80, 0.68, 0.52)      # the patio ranges (old mosque walls, rendered brick)
PAVE = (0.71, 0.58, 0.46)        # brick floor of the patio
LEAF = (0.21, 0.37, 0.16)
TRUNK = (0.36, 0.29, 0.22)
WATER = (0.30, 0.42, 0.46)

FOUND = -3.0
XO, XC, XA, XN = 38.3, 30.4, 19.5, 9.0                 # outer walls, chapel/aisle, aisle/aisle, nave walls
XT = 41.2                                              # transept fronts
ZW, ZE, ZE_CH = 68.4, -49.6, -41.1                     # west wall, east wall, east end of the aisles
ZT0, ZT1 = 8.4, -8.6                                   # transept: west and east sides
Y_CH, Y_AI, Y_NV, Y_CR = 19.0, 25.4, 36.0, 42.0
ZW_BAYS = [68.4, 56.4, 44.4, 32.4, 20.4, 8.4]
ZE_BAYS = [-8.6, -19.1, -30.1, -41.1]
ZLINES = ZW_BAYS + ZE_BAYS + [ZE]
XLINES = [-XO, -XC, -XA, -XN, XN, XA, XC, XO]

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 265°) ──────
PATIO = [(-83.2, 52.0), (-83.6, 18.5), (-83.5, 14.2), (-83.5, 9.8), (-83.8, -26.1), (-38.2, -26.4), (-38.2, -24.3),
         (-38.2, -12.4), (-41.5, -11.6), (-42.1, -9.7), (-44.3, -8.7), (-44.3, -6.4), (-42.1, -5.4), (-42.0, 0.4),
         (-42.0, 6.2), (-44.2, 7.2), (-44.2, 9.5), (-41.9, 10.5), (-41.3, 12.2), (-38.1, 13.0), (-37.8, 51.8)]
SW_COURT = [(38.5, 41.4), (38.4, 29.1), (45.8, 29.1), (50.8, 29.0), (50.9, 41.3)]
SW_ANNEX = [(38.7, 69.2), (45.3, 69.2), (45.3, 56.6), (61.5, 56.5), (65.9, 52.0), (65.6, 8.5), (53.6, 9.4), (47.9, 9.8),
            (46.0, 11.9), (45.8, 29.1), (50.8, 29.0), (50.9, 41.3), (38.5, 41.4), (38.6, 67.1)]          # way/378332095
WEST_PORCH = [(-22.5, 68.3), (-22.6, 69.6), (-22.0, 70.0), (-21.0, 70.1), (-21.1, 71.0), (-19.7, 71.1), (-19.8, 72.2),
              (-18.9, 72.3), (-18.8, 73.8), (-9.7, 73.6), (-9.7, 75.8), (-6.0, 75.7), (-5.9, 73.0), (0.4, 72.9),
              (6.7, 72.8), (6.7, 75.6), (10.4, 75.6), (10.4, 73.4), (19.4, 73.3), (19.5, 72.0), (20.5, 72.1),
              (20.6, 71.0), (22.0, 71.1), (22.1, 69.9), (23.4, 68.7), (23.4, 67.7), (9.3, 68.3), (-8.3, 68.2)]  # 378332099
PORCH_S = [(38.6, 67.1), (26.3, 67.6), (27.8, 69.8), (27.9, 70.8), (29.3, 70.9), (29.3, 71.7), (38.7, 71.9),
           (38.7, 69.2)]                                                                                     # 378332109
PORCH_N = [(-37.8, 68.4), (-37.6, 72.2), (-28.8, 72.2), (-28.6, 71.2), (-26.9, 71.2), (-26.8, 69.9), (-26.1, 70.0),
           (-25.5, 69.4), (-25.4, 68.4)]                                                                     # 378332110
SALA_CAP = [(40.9, -54.7), (41.5, -56.5), (42.7, -57.8), (44.5, -58.6), (46.2, -59.0), (48.1, -59.2), (50.1, -58.9),
            (51.7, -58.0), (53.1, -56.9), (53.5, -55.7), (53.6, -54.2), (52.8, -52.7), (51.6, -51.8), (50.0, -51.1),
            (48.0, -50.8), (46.1, -50.8), (44.3, -51.1), (42.9, -51.7), (41.6, -52.9)]                       # 378538907
S_ANNEX = [(28.0, -50.1), (27.9, -61.8), (59.9, -61.7), (65.1, -57.4), (65.5, -9.6), (45.5, -9.9), (46.0, -9.0),
           (45.8, -7.9), (45.4, -7.1), (44.8, -6.5), (43.9, -6.5), (43.8, -0.5), (43.7, 5.5), (44.7, 5.6),
           (45.5, 6.2), (46.1, 7.1), (46.3, 8.0), (47.9, 9.8), (46.0, 11.9), (46.0, 8.4), (41.4, 8.4), (41.2, -8.7),
           (38.5, -8.7), (38.4, -20.6), (58.2, -20.7), (58.1, -23.6), (60.2, -23.6), (60.1, -40.4), (58.1, -40.4),
           (58.0, -43.3), (38.1, -43.0), (38.0, -50.3)]                                                       # 378538911
SACRISTIA = [(38.1, -43.0), (58.0, -43.3), (58.1, -40.4), (60.1, -40.4), (60.2, -23.6), (58.1, -23.6), (58.2, -20.7),
             (38.4, -20.6)]                                                                                  # 378538934
APSE_N = [(-20.2, -49.4), (-20.3, -54.3), (-19.3, -57.1), (-17.2, -58.6), (-13.8, -58.7), (-11.0, -58.6), (-9.9, -58.7),
          (-8.9, -61.1), (-7.3, -59.9), (-7.3, -57.9), (-9.4, -57.9), (-9.3, -49.5)]                         # 378737969
APSE_S = [(8.5, -50.0), (8.4, -57.5), (6.0, -57.6), (6.0, -59.8), (7.2, -61.3), (8.7, -58.9), (9.8, -58.9), (12.5, -59.0),
          (14.5, -58.9), (16.2, -58.6), (17.8, -57.5), (18.6, -55.3), (18.9, -50.1)]                         # 378332100
APSE_E = [(6.0, -59.8), (6.0, -57.6), (-7.3, -57.9), (-7.3, -59.9), (-8.9, -61.1), (-7.2, -63.0), (-4.7, -64.5),
          (-1.8, -65.1), (2.3, -64.8), (4.6, -63.9), (6.2, -62.8), (7.2, -61.3)]                             # 378737970
N_RANGE_W = [(-94.8, 18.5), (-83.6, 18.5), (-83.2, 52.0), (-95.0, 52.0)]                                    # 378737975
PERDON = [(-94.8, 18.5), (-83.6, 18.5), (-83.5, 14.2), (-83.5, 9.8), (-94.8, 9.7)]                          # 378737982
N_RANGE_E = [(-94.8, 9.7), (-94.7, -42.1), (-85.1, -42.2), (-85.1, -27.5), (-83.8, -26.1), (-83.5, 9.8)]    # 378737985
E_RANGE_1 = [(-38.3, -34.4), (-38.3, -42.8), (-47.0, -42.7), (-85.1, -42.2), (-85.1, -34.1)]               # 378737983
E_RANGE_2 = [(-38.2, -26.4), (-38.3, -34.4), (-85.1, -34.1), (-85.1, -27.5), (-83.8, -26.1)]               # 378737984
N_PORCH = [(-38.1, 13.0), (-38.1, 9.0), (-40.9, 9.1), (-41.0, -8.2), (-38.2, -8.3), (-38.2, -12.4), (-41.5, -11.6),
           (-42.1, -9.7), (-44.3, -8.7), (-44.3, -6.4), (-42.1, -5.4), (-42.0, 6.2), (-44.2, 7.2), (-44.2, 9.5),
           (-41.9, 10.5), (-41.3, 12.2)]                                                                     # 378926437
SAGRARIO = [(-95.0, 72.9), (-95.0, 52.0), (-37.8, 51.8), (-37.8, 68.4), (-37.6, 72.2)]                      # 928784394
CAP_REAL = (-9.4, 8.6, -57.9, -41.0)                       # x0, x1, z0, z1 of way 378332105 (32 m)
CR_C = (-0.45, -49.55)                                     # centre of its dome (ways 378538894, 378538890)
GX, GZ, GW = -39.9, -49.7, 13.6                            # the Giralda (way 310065910 and its stages)
SAG_DOME = (-77.95, 62.8)                                  # dome of the Sagrario (way 378332108)
SAC_DOME = (49.05, -31.75)                                 # dome of the Sacristía Mayor (way 378538901)
SALA_C = (47.25, -54.95)                                   # Sala Capitular (ways 378538907, 378538882)


# ── Helpers (as in Q1499912 Catedral de Segovia) ─────────────────────────────
def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def sphere(r, c, seg=10, rings=5):
    prof = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return lathe(prof, c, seg)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


class Face:
    """A wall plane: a = a point on it (x, z), t = the direction along it, n = its outward normal."""
    def __init__(self, a, t, n):
        self.a, self.t, self.n = np.asarray(a, float), np.asarray(t, float), np.asarray(n, float)

    def P(self, u, y, w):
        p = self.a + self.t * u + self.n * w
        return (p[0], y, p[1])

    def poly(self, pts, c, w=0.05):
        V = [self.P(u, y, w) for u, y in pts]
        F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
        m = Mesh(V, F, c)
        a, b, cc = np.array(V[0]), np.array(V[1]), np.array(V[2])
        nn = np.cross(b - a, cc - a)
        if np.dot([nn[0], nn[2]], self.n) < 0:
            m.f = m.f[:, ::-1]
        return m

    def slab(self, u0, u1, y0, y1, w0, w1, c):
        P = [self.P(u, y, w) for w in (w0, w1) for y in (y0, y1) for u in (u0, u1)]
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2), (0, 1, 5, 4)]
        V, F = [], []
        for q in quads:
            o = len(V); V += [P[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        m = Mesh(V, F, c)
        ctr = np.mean(np.array(P), 0)
        for k in range(0, len(F), 2):
            a, b, cc = (np.array(V[i]) for i in F[k])
            if np.dot(np.cross(b - a, cc - a), (a + b + cc) / 3 - ctr) < 0:
                m.f[k] = m.f[k][::-1]; m.f[k + 1] = m.f[k + 1][::-1]
        return m

    def disc(self, u, y, r, c, w=0.05, seg=16):
        return self.poly([(u + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)], c, w)


def FX(x, sgn):
    """The wall plane x = const facing +x (sgn 1) or -x (sgn -1); u runs along z."""
    return Face((x, 0.0), (0, -sgn), (sgn, 0))


def FZ(z, sgn):
    """The wall plane z = const facing +z (sgn 1) or -z (sgn -1); u runs along x."""
    return Face((0.0, z), (sgn, 0), (0, sgn))


def edges(P):
    P = ccw(P)
    for i in range(len(P)):
        a, b = np.array(P[i], float), np.array(P[(i + 1) % len(P)], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-3:
            continue
        t = (b - a) / L
        yield a, b, L, t, np.array([t[1], -t[0]])


def arch_pts(u, y0, ys, half, seg=6, pointed=True):
    pts = [(u - half, y0), (u + half, y0)]
    if pointed:                          # a Gothic pointed arch: two arcs of radius 1.6 half
        r = 1.6 * half
        a_max = math.acos((r - half) / r)
        right = [(u - half + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(0, a_max, seg // 2 + 1)]
        left = [(u + half - r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(a_max, 0, seg // 2 + 1)]
        pts += right[:-1] + left[1:-1]
    else:
        pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)[1:-1]]
    return pts


def horseshoe_pts(u, y0, ys, half, seg=10):
    """An Islamic horseshoe arch: the circle carried 30° below the springing line."""
    r = half / math.cos(math.radians(30))
    yc = ys + r * math.sin(math.radians(30))
    a = np.linspace(-math.radians(30), math.pi + math.radians(30), seg + 1)
    return [(u - half, y0), (u + half, y0)] + [(u + r * math.cos(t), yc + r * math.sin(t)) for t in a]


def beam(p0, p1, w, h, c):
    """A straight bar from p0 to p1 (3-D), w wide across and h deep vertically (a flying buttress)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    side = np.cross(d, [0, 1, 0]); side /= np.linalg.norm(side)
    V = []
    for p in (p0, p1):
        for s, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            V.append(p + side * s * w / 2 + np.array([0, v * h / 2, 0]))
    F = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (0, 3, 2), (0, 2, 1),
         (4, 5, 6), (4, 6, 7)]
    m = Mesh(V, F, c)
    ctr = (p0 + p1) / 2
    tri = m.v[m.f]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    bad = np.einsum("ij,ij->i", nn, tri.mean(1) - ctr) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def flyer(p0, p1, c=STONE):
    """A flying buttress: the sloping bar with a quarter-arch under it."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = [beam(p0, p1, 0.6, 0.75, c)]
    pts = []
    for t in np.linspace(0, 1, 5):
        q = p0 + (p1 - p0) * t
        sag = 2.6 * math.sin(math.pi * (0.5 + 0.5 * t)) * (1 - t) if t < 1 else 0.0
        pts.append(q - np.array([0, 1.0 + sag, 0]))
    for a, b in zip(pts[:-1], pts[1:]):
        out.append(beam(a, b, 0.5, 0.45, c))
    return out


# ── Ornament ─────────────────────────────────────────────────────────────────
def pinnacle(x, z, y0, h, w=1.1, c=STONE_L):
    """A crocketed Gothic pinnacle: square shaft, a gabled band, a tall needle with a finial knob."""
    sh = h * 0.42
    out = [box(w, sh, w, c).T(x, y0, z),
           box(w * 1.2, 0.35, w * 1.2, c).T(x, y0 + sh, z),
           cyl(w * 0.6, 0.0, h - sh - 0.35, c, 4).R(0, math.pi / 4, 0).T(x, y0 + sh + 0.35, z),
           sphere(0.14 + w * 0.08, c, 6, 3).T(x, y0 + h + 0.05, z)]
    yy = y0 + sh + 0.35 + (h - sh) * 0.3
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out.append(box(0.2, 0.45, 0.2, c).T(x + dx * w * 0.36, yy, z + dz * w * 0.36))
    return out


def balustrade(a, b, y, h=1.1, c=STONE_L, pierce=0.9):
    """A pierced balustrade along a straight segment a -> b (x, z): coping, base and a row of dark piercings."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 0.3:
        return []
    t = (b - a) / L
    f = Face(a, t, np.array([t[1], -t[0]]))
    out = [f.slab(0, L, y, y + 0.25, -0.3, 0.3, c), f.slab(0, L, y + h - 0.2, y + h, -0.32, 0.32, c),
           f.slab(0, L, y + 0.25, y + h - 0.2, -0.15, 0.15, c)]
    k = int(L / pierce)
    for j in range(k):
        u = (j + 0.5) * L / k
        for s in (1, -1):
            g = Face(a + f.n * s * 0.16, t * s, f.n * s)
            uu = u if s > 0 else -u
            out.append(g.poly([(uu - 0.2, y + 0.35), (uu + 0.2, y + 0.35), (uu + 0.2, y + h - 0.3), (uu - 0.2, y + h - 0.3)],
                              STONE_D, 0.01))
    return out


def bal_ring(P, y, h=1.1, c=STONE_L, skip=None):
    out = []
    P = ccw(P)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        if skip and skip(a, b):
            continue
        out += balustrade(a, b, y, h, c)
    return out


def window(f, u, y0, w, h, c=GLASS, frame=True):
    out = [f.poly(arch_pts(u, y0, y0 + h - w * 0.8, w / 2, 6), c, 0.07)]
    if frame:
        out.append(f.poly(arch_pts(u, y0 - 0.3, y0 + h - w * 0.8, w / 2 + 0.4, 6), STONE_D, 0.04))
    return out


def rose(f, u, y, r):
    out = [f.disc(u, y, r * 1.12, STONE_L, 0.04, 20), f.disc(u, y, r, GLASS, 0.07, 20), f.disc(u, y, r * 0.25, STONE_L, 0.1, 10)]
    for k in range(12):
        a = 2 * math.pi * k / 12
        ca, sa = math.cos(a), math.sin(a)
        p0, p1 = (u + r * 0.25 * ca, y + r * 0.25 * sa), (u + r * ca, y + r * sa)
        nx, ny = -sa * 0.09, ca * 0.09
        out.append(f.poly([(p0[0] - nx, p0[1] - ny), (p1[0] - nx, p1[1] - ny), (p1[0] + nx, p1[1] + ny), (p0[0] + nx, p0[1] + ny)],
                          STONE_L, 0.1))
    return out


def pillow(x0, x1, z0, z1, y, rise, c=VAULT, n=6, inset=0.35):
    """The extrados of a rib vault seen from the air: a low cushion over the bay."""
    xm, zm, w, d = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2 - inset, (z1 - z0) / 2 - inset

    def h(X, Z):
        u, v = (X - xm) / w, (Z - zm) / d
        return y + rise * np.sqrt(np.clip((1 - u * u) * (1 - v * v), 0, 1)) * 0.9 + 0.05
    return grid(xm - w, xm + w, zm - d, zm + d, n, n, h, c)


def bays(lines):
    return list(zip(lines[:-1], lines[1:]))


# ── The body ─────────────────────────────────────────────────────────────────
def body():
    out = []
    # chapel tier: the north and south strips and the row of east chapels
    for s in (-1, 1):
        x0, x1 = sorted((s * XO, s * XC))
        out.append(extrude(rect(x0, x1, ZE, ZW), FOUND, Y_CH, STONE, top_c=TERR))
    out.append(extrude(rect(-XC, XC, ZE, ZE_CH), FOUND, Y_CH, STONE, top_c=TERR))
    # aisle tier, nave, transept, crossing
    out.append(extrude(rect(-XC, XC, ZE_CH, ZW), FOUND, Y_AI, STONE, top_c=TERR))
    out.append(extrude(rect(-XN, XN, ZE_CH, ZW), Y_AI - 1, Y_NV, STONE, top_c=TERR))
    out.append(extrude(rect(-XT, XT, ZT1, ZT0), FOUND, Y_NV, STONE, top_c=TERR))
    out.append(extrude(rect(-7.3, 7.3, -7.3, 7.5), Y_NV - 1, Y_CR, STONE, top_c=TERR))
    # the south-west chapels outside the outer wall (two bays, OSM way 378332094)
    out.append(extrude(rect(XO, 45.8, ZT0, 29.1), FOUND, Y_CH - 2, STONE, top_c=TERR))
    out += bal_ring(rect(XO, 45.8, ZT0, 29.1), Y_CH - 2, skip=lambda a, b: abs(a[0] - XO) < 0.1 and abs(b[0] - XO) < 0.1)

    # pillows of the vaults, one per bay
    zb = bays(ZW_BAYS[::-1]) + bays(ZE_BAYS[::-1])
    for z0, z1 in zb:
        for s in (-1, 1):
            x0, x1 = sorted((s * XO, s * XC)); out.append(pillow(x0, x1, z0, z1, Y_CH, 1.4))
            x0, x1 = sorted((s * XC, s * XA)); out.append(pillow(x0, x1, z0, z1, Y_AI, 2.0))
            x0, x1 = sorted((s * XA, s * XN)); out.append(pillow(x0, x1, z0, z1, Y_AI, 2.0))
        out.append(pillow(-XN, XN, z0, z1, Y_NV, 2.4))
    for s in (-1, 1):                                   # the corner chapels of the east row and the chapels by it
        x0, x1 = sorted((s * XO, s * XC)); out.append(pillow(x0, x1, ZE, ZE_CH, Y_CH, 1.2))
        for xa, xb in ((XC, XA), (XA, 9.4)):
            x0, x1 = sorted((s * xa, s * xb)); out.append(pillow(x0, x1, ZE, ZE_CH, Y_CH, 1.2))
        for xa, xb in ((XN, XA), (XA, XC), (XC, XT)):   # the transept arms
            x0, x1 = sorted((s * xa, s * xb)); out.append(pillow(x0, x1, ZT1, ZT0, Y_NV, 2.4))
    # south-west chapels
    for z0, z1 in ((ZT0, 20.4), (20.4, 29.1)):
        out.append(pillow(XO, 45.8, z0, z1, Y_CH - 2, 1.2))

    # balustrades of the three tiers
    for s in (-1, 1):
        out += balustrade((s * XO, ZE), (s * XO, ZT1), Y_CH)
        out += balustrade((s * XO, ZT0), (s * XO, ZW), Y_CH)
        out += balustrade((s * XO, ZW), (s * XC, ZW), Y_CH)
        out += balustrade((s * XO, ZE), (s * 9.4, ZE), Y_CH)
        out += balustrade((s * XC, ZE_CH), (s * XC, ZT1), Y_AI)
        out += balustrade((s * XC, ZT0), (s * XC, ZW), Y_AI)
        out += balustrade((s * XC, ZE_CH), (s * 9.4, ZE_CH), Y_AI)
        out += balustrade((s * XN, ZE_CH), (s * XN, ZT1), Y_NV)
        out += balustrade((s * XN, ZT0), (s * XN, ZW), Y_NV)
        out += balustrade((s * XN, ZT0), (s * XT, ZT0), Y_NV)
        out += balustrade((s * XN, ZT1), (s * XT, ZT1), Y_NV)
        out += balustrade((s * XC, ZW), (s * XN, ZW), Y_AI)
    out += balustrade((-XN, ZE_CH), (XN, ZE_CH), Y_NV)
    return out


def buttresses():
    """Piers with pinnacles on every tier, and the flying buttresses."""
    out = []
    for s in (-1, 1):
        for z in ZLINES:
            if abs(z - ZT0) < 0.5 or abs(z - ZT1) < 0.5 or z in (ZW, ZE):
                continue
            # outer buttress of the chapel wall
            out.append(B(s * XO - 0.8, s * XO + 0.8, FOUND, Y_CH + 1.4, z - 1.1, z + 1.1, STONE).T(s * 0.5, 0, 0))
            out += pinnacle(s * (XO + 0.5), z, Y_CH + 1.4, 7.5, 1.2)
            if z <= ZE_CH - 0.5:
                continue
            # pier on the chapel/aisle wall, with the lower flyer to the intermediate pier
            out.append(B(s * XC - 0.9, s * XC + 0.9, Y_CH, Y_AI + 1.6, z - 1.0, z + 1.0, STONE))
            out += pinnacle(s * XC, z, Y_AI + 1.6, 8.5, 1.3)
            if ZW - 0.5 < z:
                continue
            out.append(B(s * XA - 0.8, s * XA + 0.8, Y_AI, Y_AI + 6.0, z - 0.9, z + 0.9, STONE))
            out += pinnacle(s * XA, z, Y_AI + 6.0, 6.5, 1.2)
            out += flyer((s * (XC - 0.9), Y_AI - 0.4, z), (s * (XA + 0.8), Y_AI + 4.4, z))
            out += flyer((s * (XA - 0.8), Y_AI + 4.6, z), (s * (XN + 0.3), Y_NV - 2.2, z))
            out += pinnacle(s * XN, z, Y_NV + 1.1, 5.0, 0.9)
        # the east wall: buttresses with pinnacles
        for x in (XC, XA):
            out.append(B(s * x - 1.0, s * x + 1.0, FOUND, Y_CH + 1.4, ZE - 1.6, ZE + 0.2, STONE))
            out += pinnacle(s * x, ZE - 0.7, Y_CH + 1.4, 7.5, 1.2)
        # the transept corners: square turret-buttresses with tall pinnacles
        for z in (ZT0, ZT1):
            sz = 1 if z > 0 else -1
            out.append(B(s * XT - 1.3, s * XT + 1.3, FOUND, Y_NV + 3.0, z - 1.3 + sz * 0.6, z + 1.3 + sz * 0.6, STONE))
            out += pinnacle(s * XT, z + sz * 0.6, Y_NV + 3.0, 10.0, 1.8)
            out.append(B(s * XN - 1.0, s * XN + 1.0, Y_AI, Y_NV + 2.0, z - 1.0, z + 1.0, STONE))
            out += pinnacle(s * XN, z, Y_NV + 2.0, 7.0, 1.3)
            for x in (XA, XC):
                out.append(B(s * x - 0.9, s * x + 0.9, Y_AI, Y_NV + 1.2, z - 0.9 + sz * 0.6, z + 0.9 + sz * 0.6, STONE))
                out += pinnacle(s * x, z + sz * 0.6, Y_NV + 1.2, 6.0, 1.1)
        # corners of the body
        for z in (ZW, ZE):
            out.append(B(s * XO - 1.2, s * XO + 1.2, FOUND, Y_CH + 2.0, z - 1.2, z + 1.2, STONE))
            out += pinnacle(s * XO, z, Y_CH + 2.0, 9.0, 1.6)
    return out


def windows_all():
    out = []
    zb = bays(ZW_BAYS[::-1]) + bays(ZE_BAYS[::-1])
    for z0, z1 in zb:
        zc = (z0 + z1) / 2
        for s in (-1, 1):
            out += window(FX(s * XO, s), -s * zc if s > 0 else zc, 4.5, 3.4, 10.0)
            out += window(FX(s * XC, s), -s * zc if s > 0 else zc, Y_CH + 1.4, 4.2, 4.8)
            out += window(FX(s * XN, s), -s * zc if s > 0 else zc, Y_AI + 1.2, 4.8, 8.6)
    for s in (-1, 1):                                   # the clerestory of the transept arms and the east chapels
        for x0, x1 in ((XN, XA), (XA, XC), (XC, XT)):
            u = s * (x0 + x1) / 2
            out += window(FZ(ZT0, 1), u, Y_AI + 1.2, 4.6, 8.6)
            out += window(FZ(ZT1, -1), -u, Y_AI + 1.2, 4.6, 8.6)
        for x0, x1 in ((XO, XC), (XC, XA), (XA, 9.4)):
            out += window(FZ(ZE, -1), -s * (x0 + x1) / 2, 4.5, 3.0, 9.0)
    return out


def fronts():
    """The west front, the transept fronts and their porches."""
    out = []
    # the porch block of the west front (24.4 m) with the three doors
    out.append(extrude(WEST_PORCH, FOUND, 24.4, STONE, top_c=TERR))
    out += bal_ring(WEST_PORCH, 24.4, skip=lambda a, b: max(a[1], b[1]) < 68.9)
    for P, h in ((PORCH_N, 20.0), (PORCH_S, 20.0)):
        out.append(extrude(P, FOUND, h, STONE, top_c=TERR))
        out += bal_ring(P, h, skip=lambda a, b: max(a[1], b[1]) < 68.9)
    fw = FZ(72.9, 1)
    out.append(fw.slab(-5.8, 6.6, 0.0, 19.0, -0.1, 0.4, STONE_L))
    out.append(fw.poly(arch_pts(0.4, 0.0, 11.0, 5.0, 8), STONE_D, 0.45))
    out.append(fw.poly(arch_pts(0.4, 0.0, 9.0, 3.4, 8), STONE_D, 0.5))
    out.append(fw.poly([(-2.3, 0.0), (3.1, 0.0), (3.1, 9.6), (-2.3, 9.6)], IRON, 0.55))
    out.append(fw.poly([(-2.6, 9.6), (3.4, 9.6), (0.4, 14.2)], STONE_L, 0.52))
    for u, z in ((-14.2, 73.7), (14.9, 73.35)):
        f = FZ(z, 1)
        out.append(f.poly(arch_pts(u, 0.0, 7.5, 3.4, 8), STONE_D, 0.05))
        out.append(f.poly([(u - 1.6, 0.0), (u + 1.6, 0.0), (u + 1.6, 6.5), (u - 1.6, 6.5)], IRON, 0.1))
        out += window(f, u, 13.0, 3.0, 8.0)
    # the buttresses of the front: the pair at the nave rising above the gable, the others to the aisles
    for u0, u1 in ((-9.7, -6.0), (6.7, 10.4)):
        uc = (u0 + u1) / 2
        out.append(B(u0, u1, FOUND, Y_NV + 4.0, 68.4, 75.7, STONE))
        out += pinnacle(uc, 72.2, Y_NV + 4.0, 11.0, 2.2)
        for z in (74.8, 69.6):
            out += pinnacle(uc - 1.4, z, 24.4, 5.0, 0.8)
            out += pinnacle(uc + 1.4, z, 24.4, 5.0, 0.8)
    for x in (-XA, XA, -XC, XC):
        out.append(B(x - 1.1, x + 1.1, FOUND, Y_AI + 2.5, ZW, ZW + 4.6, STONE))
        out += pinnacle(x, ZW + 2.3, Y_AI + 2.5, 9.0, 1.6)
    # the nave front above the porch: the rose window and the gable
    fn = FZ(ZW, 1)
    out += rose(fn, 0.0, 30.6, 4.6)
    out.append(fn.poly([(-XN, Y_NV), (XN, Y_NV), (0.0, Y_NV + 6.5)], STONE, 0.0))
    out.append(FZ(ZW - 0.8, -1).poly([(XN, Y_NV), (-XN, Y_NV), (0.0, Y_NV + 6.5)], STONE, 0.0))
    out.append(cyl(0.5, 0.5, 0.8, STONE, 4).T(0, Y_NV + 6.4, ZW - 0.4))
    out += pinnacle(0.0, ZW - 0.4, Y_NV + 6.0, 4.0, 0.8)
    # the east gable of the nave above the Capilla Real
    fe = FZ(ZE_CH, -1)
    out.append(fe.poly([(XN, Y_NV), (-XN, Y_NV), (0.0, Y_NV + 5.0)], STONE, 0.0))
    out.append(FZ(ZE_CH + 0.8, 1).poly([(-XN, Y_NV), (XN, Y_NV), (0.0, Y_NV + 5.0)], STONE, 0.0))
    out += window(fe, 0.0, 26.5, 5.0, 8.4)
    # transept fronts: gables, rose windows, the Concepción porch to the patio and the Príncipe porch
    for s in (-1, 1):
        f = FX(s * XT, s)
        out.append(f.poly([(-8.5, Y_NV), (8.5, Y_NV), (0.0, Y_NV + 6.0)], STONE, 0.0))
        out.append(FX(s * (XT - 0.8), -s).poly([(-8.5, Y_NV), (8.5, Y_NV), (0.0, Y_NV + 6.0)], STONE, 0.0))
        out += rose(f, 0.0, 29.5, 4.4)
        out += window(f, -4.4, 15.5, 2.8, 8.0)
        out += window(f, 4.4, 15.5, 2.8, 8.0)
        out += pinnacle(s * (XT - 0.4), 0.0, Y_NV + 5.6, 4.0, 0.8)
    out.append(extrude(N_PORCH, FOUND, 27.0, STONE, top_c=TERR))
    out += bal_ring(N_PORCH, 27.0, skip=lambda a, b: max(a[0], b[0]) > -40.95)
    fc = FX(-44.3, -1)
    out.append(fc.poly(arch_pts(-0.4 * -1, 0.0, 10.5, 3.6, 8), STONE_D, 0.05))
    out.append(fc.poly([(-1.8 + 0.4, 0.0), (1.8 + 0.4, 0.0), (2.2, 8.5), (-1.4, 8.5)], IRON, 0.1))
    out += window(fc, 0.4, 16.0, 3.4, 8.0)
    for z in (-7.6, 8.4):
        out += pinnacle(-43.6, z, 27.0, 7.0, 1.3)
    fp = FX(XT + 0.6, 1)                                # Puerta del Príncipe, behind its low porch
    out.append(fp.poly(arch_pts(0.0, 12.0, 17.0, 4.0, 8), STONE_D, 0.05))
    return out


def crossing():
    """The cimborrio: the raised crossing with its balustrade and four corner towers (OSM 42 / 43.4 / 49 m)."""
    out = []
    P = rect(-7.3, 7.3, -7.3, 7.5)
    out += bal_ring(P, Y_CR, h=1.4)
    out.append(pillow(-7.3, 7.3, -7.3, 7.5, Y_CR, 1.6))
    for a, b, L, t, n in edges(P):
        f = Face(a, t, n)
        for u in (L * 0.3, L * 0.7):
            out += window(f, u, Y_NV + 0.6, 2.0, 4.6, frame=False)
    for x in (-8.0, 8.0):
        for z in (-7.9, 8.2):
            out.append(B(x - 1.7, x + 1.7, Y_NV, 45.0, z - 1.6, z + 1.6, STONE))
            out.append(B(x - 1.9, x + 1.9, 45.0, 45.4, z - 1.8, z + 1.8, STONE_L))
            out.append(cyl(1.5, 0.0, 3.6, STONE_L, 4).R(0, math.pi / 4, 0).T(x, 45.4, z))
            for dx in (-1.4, 1.4):
                for dz in (-1.4, 1.4):
                    out += pinnacle(x + dx, z + dz, 45.4, 2.6, 0.45)
    return out


# ── The Capilla Real ─────────────────────────────────────────────────────────
def capilla_real():
    out = []
    x0, x1, z0, z1 = CAP_REAL
    cx, cz = CR_C
    out.append(extrude(rect(x0, x1, z0, z1), FOUND, 32.0, STONE, top_c=TERR))
    out += bal_ring(rect(x0, x1, z0, z1), 32.0, h=1.2)
    for x, z in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
        out.append(cyl(0.45, 0.35, 1.6, STONE_L, 8).T(x, 33.2, z))
        out.append(sphere(0.4, STONE_L, 8, 4).T(x, 35.1, z))
    # the stepped dome, its cap and the lantern with the tiled cupola
    for k, (r, y) in enumerate(((7.6, 32.0), (7.1, 32.55), (6.6, 33.1), (6.1, 33.65))):
        out.append(cyl(r, r, 0.55, VAULT, 32).T(cx, y, cz))
    prof = [(5.9, 0.0)] + [(5.9 * math.cos(a), 2.4 * math.sin(a)) for a in np.linspace(0.15, 1.15, 5)] + [(2.5, 2.4)]
    out.append(lathe(prof, VAULT, 32).T(cx, 34.2, cz))
    yl = 36.5
    out.append(cyl(2.7, 2.7, 0.4, STONE_L, 16).T(cx, yl - 0.2, cz))
    out.append(cyl(2.3, 2.3, 3.2, BELL, 16, caps=False).T(cx, yl, cz))
    for k in range(8):
        th = 2 * math.pi * (k + 0.5) / 8
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * 2.3, np.array([-nn[1], nn[0]]), nn)
        out.append(f.poly(arch_pts(0, yl + 0.4, yl + 2.0, 0.55, 6, pointed=False), DARK, 0.04))
    out.append(cyl(2.6, 2.6, 0.35, STONE_L, 16).T(cx, yl + 3.2, cz))
    dome = lathe([(2.45, 0.0), (2.3, 0.6), (1.9, 1.2), (1.2, 1.7), (0.0, 1.95)], BLUE, 16).T(cx, yl + 3.55, cz)
    dome.paint(lambda v: np.where((np.floor((np.arctan2(v[:, 2] - cz, v[:, 0] - cx) + math.pi) / (2 * math.pi) * 16) % 2)[:, None] > 0,
                                  np.array(BLUE), np.array(WHITE)))
    out.append(dome)
    for k in range(8):
        th = 2 * math.pi * k / 8
        pts = [(cx + 2.48 * math.cos(a) * math.cos(th), yl + 3.55 + 1.95 * math.sin(a), cz + 2.48 * math.cos(a) * math.sin(th))
               for a in np.linspace(0.0, 1.3, 5)]
        out.append(tube(pts, 0.12, WHITE, 4))
    out.append(sphere(0.3, BRONZE, 8, 4).T(cx, yl + 5.8, cz))
    out.append(B(cx - 0.06, cx + 0.06, yl + 6.0, yl + 7.2, cz - 0.06, cz + 0.06, IRON))
    out.append(B(cx - 0.06, cx + 0.06, yl + 6.7, yl + 6.82, cz - 0.4, cz + 0.4, IRON))
    # windows of the block
    for a, b, L, t, n in edges(rect(x0, x1, z0, z1)):
        f = Face(a, t, n)
        for u in (L * 0.3, L * 0.7):
            out += window(f, u, 21.0, 3.0, 7.5, frame=True)
    # the half-round apse (25.4 m) with its half dome of stone
    out.append(extrude(APSE_E, FOUND, 25.4, STONE, top_c=TERR))
    ac = (-0.6, -57.7)
    prof = [(7.4, 0.0), (6.8, 1.4), (5.4, 2.6), (3.2, 3.4), (0.0, 3.7)]
    hd = lathe(prof, VAULT, 24).T(ac[0], 25.4, ac[1])
    keep = hd.v[:, 2] <= ac[1] + 0.01
    hd.v[~keep, 2] = ac[1]
    out.append(hd)
    out += bal_ring(APSE_E, 25.4, h=1.0, skip=lambda a, b: min(a[1], b[1]) > -58.0)
    for a, b, L, t, n in edges(APSE_E):
        if L > 2.5 and min(a[1], b[1]) < -60:
            out += window(Face(a, t, n), L / 2, 12.0, 1.8, 7.0)
    # the side chapels (18 m) and the round turrets (40 m)
    for P in (APSE_N, APSE_S):
        out.append(extrude(P, FOUND, 18.0, STONE, top_c=TERR))
        out += bal_ring(P, 18.0, h=1.0)
        for a, b, L, t, n in edges(P):
            if L > 3.0:
                out += window(Face(a, t, n), L / 2, 6.0, 1.8, 6.0)
    for x, z in ((-12.4, -57.3), (11.2, -57.65)):
        out.append(cyl(1.5, 1.5, 36.2 - FOUND, STONE, 12).T(x, FOUND, z))
        out.append(cyl(1.75, 1.75, 0.45, STONE_L, 12).T(x, 36.2, z))
        out.append(lathe([(1.5, 0), (1.3, 0.8), (0.8, 1.5), (0.0, 1.8)], STONE, 12).T(x, 36.6, z))
        out += pinnacle(x, z, 38.2, 1.8, 0.35)
    return out


# ── The south-east and south-west annexes ───────────────────────────────────
def parapet(P, y, h=0.9, c=STONE, holes=()):
    return [walls(P, y, y + h, c)] + [walls(H, y, y + h, c, hole=True) for H in holes]


def annexes():
    out = []
    out.append(extrude(S_ANNEX, FOUND, 12.0, STONE, top_c=TERR))
    out += parapet(S_ANNEX, 12.0)
    out.append(extrude(SW_ANNEX, FOUND, 9.8, STONE, top_c=TERR))
    out += parapet(SW_ANNEX, 9.8)
    out.append(cap(SW_COURT, 0.05, PAVE))
    for P, y in ((S_ANNEX, 12.0), (SW_ANNEX, 9.8)):
        for a, b, L, t, n in edges(P):
            if L > 8:
                f = Face(a, t, n)
                for u in np.arange(3.0, L - 2.0, 6.0):
                    out.append(f.poly([(u - 0.7, y - 5.5), (u + 0.7, y - 5.5), (u + 0.7, y - 3.0), (u - 0.7, y - 3.0)], DARK, 0.04))
    # the Sacristía Mayor: block, balustrade, dome with ribs and lantern
    out.append(extrude(SACRISTIA, FOUND, 20.0, STONE, top_c=TERR))
    out += bal_ring(SACRISTIA, 20.0, h=1.0)
    cx, cz = SAC_DOME
    out.append(cyl(7.65, 7.65, 0.6, STONE_L, 28).T(cx, 20.0, cz))
    prof = [(7.4, 0.0)] + [(7.4 * math.cos(a), 8.2 * math.sin(a)) for a in np.linspace(0.12, 1.25, 7)] + [(1.8, 8.2)]
    out.append(lathe(prof, VAULT, 28).T(cx, 20.6, cz))
    for k in range(8):
        th = 2 * math.pi * k / 8
        pts = [(cx + 7.45 * math.cos(a) * math.cos(th), 20.6 + 8.25 * math.sin(a), cz + 7.45 * math.cos(a) * math.sin(th))
               for a in np.linspace(0.0, 1.3, 6)]
        out.append(tube(pts, 0.3, STONE_L, 4))
    out.append(cyl(1.8, 1.8, 2.6, BELL, 12).T(cx, 28.6, cz))
    for k in range(6):
        th = 2 * math.pi * k / 6
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * 1.8, np.array([-nn[1], nn[0]]), nn)
        out.append(f.poly(arch_pts(0, 29.0, 30.4, 0.4, 4, pointed=False), DARK, 0.04))
    out.append(lathe([(2.0, 0), (1.5, 0.7), (0.6, 1.3), (0.0, 1.6)], VAULT, 12).T(cx, 31.2, cz))
    out.append(sphere(0.25, BRONZE, 6, 3).T(cx, 33.0, cz))
    for a, b, L, t, n in edges(SACRISTIA):
        if L > 10:
            f = Face(a, t, n)
            for u in (L * 0.3, L * 0.7):
                out += window(f, u, 13.0, 2.2, 4.5)
    # the oval Sala Capitular: an elliptical dome and its lantern
    cx, cz = SALA_C
    prof = [(1.0, 0.0), (0.93, 1.1), (0.72, 2.0), (0.4, 2.7), (0.2, 3.0)]
    out.append(lathe(prof, VAULT, 24).S(6.3, 1.0, 4.1).T(cx, 12.0, cz))
    out.append(cyl(1.3, 1.3, 1.9, BELL, 12).T(cx, 14.9, cz))
    out.append(lathe([(1.5, 0), (1.0, 0.7), (0.0, 1.3)], VAULT, 12).T(cx, 16.8, cz))
    out.append(sphere(0.2, BRONZE, 6, 3).T(cx, 18.4, cz))
    return out


# ── The Giralda ──────────────────────────────────────────────────────────────
def gfaces(cx, cz, half):
    for n in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        yield Face((cx + n[0] * half, cz + n[1] * half), (-n[1], n[0]), n)


def lozenges(f, u0, u1, y0, y1, nu, nv, c):
    """A sebka net seen from afar: dark lozenges in rows over a lighter panel."""
    out = []
    du, dv = (u1 - u0) / nu, (y1 - y0) / nv
    for i in range(nu):
        for j in range(nv):
            uc, yc = u0 + (i + 0.5) * du, y0 + (j + 0.5) * dv
            out.append(f.poly([(uc, yc - dv * 0.42), (uc + du * 0.36, yc), (uc, yc + dv * 0.42), (uc - du * 0.36, yc)], c, 0.06))
    return out


def vase(x, y, z, s, c=BELL, finial=True):
    out = [lathe([(0.25 * s, 0), (0.5 * s, 0.35 * s), (0.55 * s, 0.75 * s), (0.3 * s, 1.15 * s), (0.18 * s, 1.35 * s),
                  (0.3 * s, 1.55 * s), (0.0, 1.6 * s)], c, 8).T(x, y, z)]
    if finial:
        out.append(B(x - 0.05 * s, x + 0.05 * s, y + 1.55 * s, y + 3.1 * s, z - 0.05 * s, z + 0.05 * s, IRON))
        out.append(sphere(0.2 * s, IRON, 6, 3).T(x, y + 2.4 * s, z))
        for dx, dz in ((1, 0), (0, 1)):
            out.append(B(x - 0.35 * s * dx - 0.04, x + 0.35 * s * dx + 0.04, y + 2.75 * s, y + 2.83 * s,
                         z - 0.35 * s * dz - 0.04, z + 0.35 * s * dz + 0.04, IRON))
    return out


def giralda():
    out = []
    h = GW / 2
    # the Almohad shaft
    out.append(extrude(rect(GX - h, GX + h, GZ - h, GZ + h), FOUND, 50.85, BRICK, top_c=TERR))
    for f in gfaces(GX, GZ, h):
        # the central column of twin windows (ajimeces) with their balconies
        for k, y0 in enumerate((6.5, 13.0, 19.5, 26.0, 32.5, 39.0)):
            out.append(f.poly([(-1.7, y0 - 0.8), (1.7, y0 - 0.8), (1.7, y0 + 3.6), (-1.7, y0 + 3.6)], BRICK_D, 0.04))
            for u in (-0.5, 0.5):
                out.append(f.poly(arch_pts(u, y0, y0 + 1.6, 0.34, 4, pointed=False), DARK, 0.07))
            if k >= 2:
                out.append(f.slab(-1.3, 1.3, y0 - 0.5, y0 - 0.25, 0.0, 0.75, BELL))
                out.append(f.slab(-1.3, 1.3, y0 - 0.25, y0 + 0.6, 0.62, 0.72, BELL))
        # the side panels: blind arches below, sebka lattice above, in two tiers
        for su in (-1, 1):
            uc = su * 4.15
            for y0, y1 in ((21.5, 33.5), (35.0, 46.0)):
                out.append(f.poly([(uc - 1.9, y0), (uc + 1.9, y0), (uc + 1.9, y1), (uc - 1.9, y1)], BRICK_L, 0.04))
                for du in (-0.9, 0.9):
                    out.append(f.poly(arch_pts(uc + du, y0 + 0.3, y0 + 2.2, 0.62, 6), BRICK_D, 0.06))
                out += lozenges(f, uc - 1.8, uc + 1.8, y0 + 3.2, y1 - 0.2, 4, 6, BRICK_D)
        # the top frieze of interlaced arches and the cornice
        out.append(f.poly([(-h, 46.6), (h, 46.6), (h, 50.2), (-h, 50.2)], BRICK_L, 0.04))
        for k in range(9):
            u = -h + (k + 0.5) * GW / 9
            out.append(f.poly(arch_pts(u, 47.0, 48.9, 0.48, 6), BRICK_D, 0.06))
        out.append(f.slab(-h - 0.3, h + 0.3, 50.85, 51.35, -0.1, 0.35, BELL))
    # the bell body (Hernán Ruiz): openings, pilasters, oculi, cornice
    out.append(extrude(rect(GX - h, GX + h, GZ - h, GZ + h), 50.85, 60.45, BELL, top_c=TERR))
    for f in gfaces(GX, GZ, h):
        for u, w, hh in ((-4.6, 1.3, 4.8), (-2.4, 1.3, 4.8), (0.0, 2.2, 5.6), (2.4, 1.3, 4.8), (4.6, 1.3, 4.8)):
            out.append(f.poly(arch_pts(u, 51.8, 51.8 + hh - w / 2, w / 2, 6, pointed=False), DARK, 0.06))
        for u in (-5.95, -3.5, -1.3, 1.3, 3.5, 5.95):
            out.append(f.slab(u - 0.3, u + 0.3, 51.35, 57.6, 0.0, 0.25, OCHRE))
        for u in (-4.2, -1.6, 1.6, 4.2):
            out.append(f.disc(u, 58.6, 0.42, DARK, 0.06, 8))
        out.append(f.slab(-h - 0.45, h + 0.45, 59.9, 60.45, -0.1, 0.45, BELL))
        out.append(f.poly([(-h, 57.6), (h, 57.6), (h, 57.85), (-h, 57.85)], OCHRE, 0.03))
    # the terrace of the lilies: balustrade round the edge and the four lily vases at the corners
    for a, b, L, t, n in edges(rect(GX - h, GX + h, GZ - h, GZ + h)):
        out += balustrade(a + n * 0.2, b + n * 0.2, 60.45, h=1.0, c=BELL)
    for sx in (-1, 1):
        for sz in (-1, 1):
            out += vase(GX + sx * (h - 0.4), 60.45, GZ + sz * (h - 0.4), 1.6)
    # the clock body (7.6 m) and the body of the stars (6.8 m) with its arches and inscription band
    out.append(extrude(rect(GX - 3.8, GX + 3.8, GZ - 3.8, GZ + 3.8), 60.45, 65.3, BELL, top_c=TERR))
    for f in gfaces(GX, GZ, 3.8):
        out.append(f.disc(0.0, 63.0, 0.9, BRONZE, 0.05, 12))
        for u in (-2.6, 2.6):
            out.append(f.poly(arch_pts(u, 61.3, 63.6, 0.4, 4, pointed=False), DARK, 0.05))
        out.append(f.slab(-4.05, 4.05, 65.0, 65.5, -0.1, 0.3, BELL))
    out.append(extrude(rect(GX - 3.4, GX + 3.4, GZ - 3.4, GZ + 3.4), 65.3, 74.4, BELL, top_c=TERR))
    for f in gfaces(GX, GZ, 3.4):
        out.append(f.poly(arch_pts(0.0, 66.2, 69.6, 1.25, 8, pointed=False), DARK, 0.06))
        for u in (-2.35, 2.35):
            out.append(f.slab(u - 0.45, u + 0.45, 65.5, 72.0, 0.0, 0.3, OCHRE))
        out.append(f.poly([(-3.4, 72.2), (3.4, 72.2), (3.4, 73.4), (-3.4, 73.4)], OCHRE, 0.04))
        out.append(f.poly([(-2.6, 72.6), (2.6, 72.6), (2.6, 73.0), (-2.6, 73.0)], DARK, 0.06))
        out.append(f.slab(-3.75, 3.75, 73.8, 74.4, -0.1, 0.4, BELL))
    for a, b, L, t, n in edges(rect(GX - 3.4, GX + 3.4, GZ - 3.4, GZ + 3.4)):
        out += balustrade(a + n * 0.25, b + n * 0.25, 65.5, h=0.9, c=BELL)
    for sx in (-1, 1):
        for sz in (-1, 1):
            out += vase(GX + sx * 3.4, 74.4, GZ + sz * 3.4, 0.8, finial=False)
            out += vase(GX + sx * 3.6, 65.5, GZ + sz * 3.6, 0.9, finial=False)
    # the round body of the carambolas, the penacho with its dome and the sphere
    out.append(cyl(3.1, 3.1, 0.4, BELL, 20).T(GX, 74.4, GZ))
    out.append(cyl(2.25, 2.25, 5.6, BELL, 20, caps=False).T(GX, 74.8, GZ))
    for k in range(10):
        th = 2 * math.pi * (k + 0.5) / 10
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([GX, GZ]) + nn * 2.25, np.array([-nn[1], nn[0]]), nn)
        out.append(f.poly(arch_pts(0.0, 75.6, 78.6, 0.42, 4, pointed=False), DARK, 0.05))
        th2 = 2 * math.pi * k / 10
        out.append(cyl(0.18, 0.18, 4.8, OCHRE, 6).T(GX + 2.4 * math.cos(th2), 74.8, GZ + 2.4 * math.sin(th2)))
        out.append(sphere(0.28, BELL, 6, 3).T(GX + 2.85 * math.cos(th2), 75.1, GZ + 2.85 * math.sin(th2)))
    out.append(cyl(2.6, 2.6, 0.6, BELL, 20).T(GX, 80.4, GZ))
    out.append(lathe([(2.2, 0.0), (2.1, 0.8), (1.75, 1.6), (1.75, 2.6), (1.5, 3.4), (1.1, 4.3), (0.6, 5.0), (0.35, 5.6),
                      (0.0, 6.0)], BELL, 16).T(GX, 81.0, GZ))
    for k in range(8):
        th = 2 * math.pi * k / 8
        out.append(sphere(0.25, BELL, 6, 3).T(GX + 2.15 * math.cos(th), 82.0, GZ + 2.15 * math.sin(th)))
    out.append(sphere(0.72, BRONZE, 12, 6).T(GX, 87.7, GZ))
    # the Giraldillo (Bartolomé Morel, 1568): pedestal of stacked bronze pieces and the figure of Faith with
    # the banner (lábaro) that turns with the wind and the palm
    out.append(cyl(0.22, 0.16, 2.6, BRONZE, 8).T(GX, 88.3, GZ))
    out.append(sphere(0.45, BRONZE, 8, 4).T(GX, 89.2, GZ))
    out.append(cyl(0.5, 0.35, 0.5, BRONZE, 8).T(GX, 90.7, GZ))
    out.append(lathe([(0.7, 0.0), (0.55, 0.9), (0.35, 1.8), (0.25, 2.5), (0.32, 2.8), (0.0, 2.95)], BRONZE, 10).T(GX, 91.2, GZ))
    out.append(sphere(0.22, BRONZE, 8, 4).T(GX, 94.45, GZ))
    out.append(B(GX - 0.04, GX + 0.04, 91.2, 95.5, GZ - 0.9, GZ - 0.82, BRONZE))       # the staff of the banner
    out.append(Mesh([(GX, 93.6, GZ - 0.86), (GX, 93.6, GZ - 2.6), (GX, 95.3, GZ - 2.4), (GX, 95.4, GZ - 0.86)],
                    [(0, 1, 2), (0, 2, 3)], BRONZE))
    out.append(B(GX - 0.05, GX + 0.05, 92.4, 92.5, GZ, GZ + 1.1, BRONZE))
    out.append(tube([(GX, 92.45, GZ + 1.1), (GX, 93.4, GZ + 1.3), (GX, 94.0, GZ + 1.1)], 0.08, BRONZE, 4))
    return out


# ── The Patio de los Naranjos and its ranges ─────────────────────────────────
def gable_range(P, axis, eave, ridge, c=WALL_P):
    """A range of rooms: walls to the eaves and a gabled tile roof (ridge along axis 'x' or 'z')."""
    xs = [p[0] for p in P]; zs = [p[1] for p in P]
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    out = [extrude(P, FOUND, eave, c, top=False)]
    if axis == "z":
        xm = (x0 + x1) / 2
        V = [(x0 - 0.4, eave - 0.2, z0), (xm, ridge, z0), (x1 + 0.4, eave - 0.2, z0),
             (x0 - 0.4, eave - 0.2, z1), (xm, ridge, z1), (x1 + 0.4, eave - 0.2, z1)]
    else:
        zm = (z0 + z1) / 2
        V = [(x0, eave - 0.2, z0 - 0.4), (x0, ridge, zm), (x0, eave - 0.2, z1 + 0.4),
             (x1, eave - 0.2, z0 - 0.4), (x1, ridge, zm), (x1, eave - 0.2, z1 + 0.4)]
    out.append(flip_up(Mesh(V, [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)], TILE)))
    out.append(Mesh(V, [(0, 2, 1), (3, 4, 5)], c))
    return out


def merlons(a, b, y, c=WALL_P, pitch=2.2):
    """Almohad stepped merlons along a wall top."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a)); t = (b - a) / L
    out = [Face(a, t, np.array([t[1], -t[0]])).slab(0, L, y - 0.3, y, -0.5, 0.5, c)]
    for k in range(int(L / pitch)):
        p = a + t * (k + 0.5) * L / int(L / pitch)
        m = box(0.95, 1.0, 0.8, c).T(0, y, 0)
        m2 = box(0.55, 0.45, 0.8, c).T(0, y + 1.0, 0)
        cap_ = cyl(0.39, 0.0, 0.45, c, 4).R(0, math.pi / 4, 0).S(0.75, 1, 1.05).T(0, y + 1.45, 0)
        for mm in (m, m2, cap_):
            mm.R(0, -math.atan2(t[1], t[0]), 0).T(p[0], 0, p[1])
            out.append(mm)
    return out


def orange_tree(x, z, seed):
    rr = np.random.default_rng(seed)
    s = 0.85 + 0.3 * rr.random()
    out = [tube([(x, 0.0, z), (x + rr.normal(0, 0.15), 1.7 * s, z + rr.normal(0, 0.15))], 0.16 * s, TRUNK, 5)]
    for k in range(2):
        r = (1.9 if k == 0 else 1.35) * s
        dx, dz = rr.normal(0, 0.35, 2)
        m = sphere(r, LEAF, 9, 5).S(1, 0.85, 1)
        crumple(m, r * 0.28, 1.3 / r, seed * 7 + k)
        m.T(x + dx, (3.3 if k == 0 else 4.6) * s, z + dz)
        lo = m.v[:, 1].min(); hi = m.v[:, 1].max()
        m.paint(lambda v: np.clip(np.outer(0.68 + 0.45 * (v[:, 1] - lo) / (hi - lo + 1e-6) + 0.14 * (noise3(v, 0.9, seed) - 0.5),
                                           LEAF), 0, 1))
        out.append(m)
    return out


def patio():
    out = []
    out.append(cap(PATIO, 0.05, PAVE))
    # brick channels (acequias) along the rows and the paths, as slightly darker strips
    xs = [-79.0, -73.5, -68.0, -62.5, -56.5, -51.0, -45.5]
    for x in xs:
        out.append(B(x - 0.25, x + 0.25, 0.05, 0.1, -23.0, 49.0, (0.58, 0.45, 0.36)))
    trees = []
    for i, x in enumerate(xs):
        for z in np.arange(-22.0, 49.5, 5.6):
            if 8.0 < z < 20.0 and -66 < x < -58:
                continue                                  # round the fountain
            if 10.5 < z < 17.5:
                continue                                  # the path from the Puerta del Perdón
            trees.append((x + rng.normal(0, 0.35), z + rng.normal(0, 0.35)))
    for k, (x, z) in enumerate(trees):
        out += orange_tree(x, z, 100 + k)
    # the fountain: an octagonal basin with the Visigothic cup in the middle
    fx, fz = -62.0, 14.0
    out.append(cyl(3.2, 3.2, 0.55, STONE_L, 8).T(fx, 0.0, fz))
    out.append(cyl(2.9, 2.9, 0.02, WATER, 8).T(fx, 0.55, fz))
    out.append(cyl(0.35, 0.3, 1.0, STONE_L, 8).T(fx, 0.5, fz))
    out.append(lathe([(0.3, 0), (1.1, 0.3), (1.3, 0.55), (0.0, 0.5)], STONE_L, 12).T(fx, 1.4, fz))
    # the north range (the old mosque wall to the street) with the Puerta del Perdón
    out += gable_range(N_RANGE_W, "z", 12.6, 16.0)
    out += gable_range(N_RANGE_E, "z", 12.6, 16.0)
    out += merlons((-95.0, 52.0), (-94.8, 18.5), 12.6)
    out += merlons((-94.8, 9.7), (-94.7, -42.1), 12.6)
    for P in (N_RANGE_W, N_RANGE_E):
        f = FX(-83.4, 1)
        zs = [p[1] for p in P]
        for z in np.arange(min(zs) + 2.6, max(zs) - 1.5, 4.4):
            out.append(f.poly(arch_pts(-z, 0.0, 6.0, 1.5, 6, pointed=False), DARK, 0.05))
    # the Puerta del Perdón: the Almohad gate (horseshoe arch) and the Plateresque top
    out.append(extrude(PERDON, FOUND, 17.0, WALL_P, top_c=TERR))
    for f, u0 in ((FX(-94.8, -1), 14.1), (FX(-83.5, 1), -14.1)):
        out.append(f.poly([(u0 - 3.6, 0.0), (u0 + 3.6, 0.0), (u0 + 3.6, 13.0), (u0 - 3.6, 13.0)], STONE_D, 0.04))
        out.append(f.poly(horseshoe_pts(u0, 0.0, 6.6, 2.2), DARK, 0.08))
    out.append(B(-94.9, -91.0, 17.0, 21.5, 10.8, 17.4, WALL_P))
    fa = FX(-94.9, -1)
    out.append(fa.poly(arch_pts(14.1, 17.8, 19.6, 0.9, 6, pointed=False), DARK, 0.05))
    out.append(fa.poly([(10.8 - 0.0, 21.5), (17.4, 21.5), (14.1, 23.6)], WALL_P, 0.0))
    out.append(FX(-91.0, 1).poly([(-17.4, 21.5), (-10.8, 21.5), (-14.1, 23.6)], WALL_P, 0.0))
    out.append(B(-94.9, -91.0, 21.45, 21.55, 10.8, 17.4, WALL_P))
    for z in (10.9, 17.3):
        out += vase(-94.4, 21.5, z, 0.9, c=WALL_P, finial=False)
    out += vase(-93.0, 23.4, 14.1, 0.7, c=WALL_P)
    out += merlons((-94.8, 18.5), (-94.8, 9.7), 17.0)
    # the east ranges (Biblioteca Colombina), with their windows to the patio
    out += gable_range(E_RANGE_1, "x", 12.6, 16.0)
    out += gable_range(E_RANGE_2, "x", 12.6, 16.0)
    f = FZ(-26.25, 1)
    for x in np.arange(-80.0, -40.0, 5.0):
        out.append(f.poly([(x - 0.8, 7.5), (x + 0.8, 7.5), (x + 0.8, 10.0), (x - 0.8, 10.0)], DARK, 0.05))
        out.append(f.poly(arch_pts(x, 0.0, 3.6, 1.2, 6, pointed=False), DARK, 0.05))
    out += merlons((-85.1, -42.2), (-47.0, -42.7), 12.6)
    return out


def sagrario():
    """The Iglesia del Sagrario (1618–1662): its block with balustrade and vases, windows and the dome."""
    out = [extrude(SAGRARIO, FOUND, 25.4, STONE, top_c=TERR)]
    out += bal_ring(SAGRARIO, 25.4, h=1.1)
    for p in ccw(SAGRARIO):
        out += vase(p[0], 26.5, p[1], 1.0, c=STONE_L, finial=False)
    for z, s in ((72.9, 1), (51.8, -1)):
        f = FZ(z, s)
        for x in np.arange(-90.0, -42.0, 8.0):
            out += window(f, s * x, 12.0, 2.4, 6.0, frame=True)
    cx, cz = SAG_DOME
    out.append(cyl(8.0, 8.0, 2.4, BELL, 28).T(cx, 25.4, cz))
    out.append(cyl(8.25, 8.25, 0.4, STONE_L, 28).T(cx, 27.8, cz))
    prof = [(7.6, 0.0)] + [(7.6 * math.cos(a), 5.2 * math.sin(a)) for a in np.linspace(0.12, 1.3, 7)] + [(2.6, 5.2)]
    out.append(lathe(prof, TILE, 28).T(cx, 28.2, cz))
    for k in range(8):
        th = 2 * math.pi * k / 8
        pts = [(cx + 7.65 * math.cos(a) * math.cos(th), 28.2 + 5.25 * math.sin(a), cz + 7.65 * math.cos(a) * math.sin(th))
               for a in np.linspace(0.0, 1.25, 6)]
        out.append(tube(pts, 0.28, WHITE, 4))
    out.append(cyl(2.6, 2.6, 4.0, BELL, 12).T(cx, 33.2, cz))
    for k in range(6):
        th = 2 * math.pi * (k + 0.5) / 6
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * 2.6, np.array([-nn[1], nn[0]]), nn)
        out.append(f.poly(arch_pts(0, 33.8, 35.8, 0.5, 6, pointed=False), DARK, 0.04))
    out.append(lathe([(2.9, 0), (2.4, 0.9), (1.4, 1.8), (0.4, 2.3), (0.0, 2.4)], TILE, 12).T(cx, 37.2, cz))
    out.append(cyl(0.35, 0.12, 2.8, STONE_L, 8).T(cx, 39.5, cz))
    out.append(sphere(0.3, IRON, 6, 3).T(cx, 42.4, cz))
    out.append(B(cx - 0.05, cx + 0.05, 42.6, 43.0, cz - 0.05, cz + 0.05, IRON))
    return out


def build():
    parts = {
        "body": body() + windows_all(),
        "buttresses": buttresses(),
        "fronts": fronts(),
        "crossing": crossing(),
        "capilla_real": capilla_real(),
        "annexes": annexes(),
        "giralda": giralda(),
        "patio": patio(),
        "sagrario": sagrario(),
    }
    return [(k, merge(v)) for k, v in parts.items()]


def main():
    out_dir = ROOT / "models" / "Q231606"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in build():
        k = 0.95 + 0.07 * fbm(m.v, 0.13, 11, 2)
        m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.85)
    allv = np.vstack([m.v for _, m in named])
    for name, m in named:
        print(f"  {name:13s} {m.tris:7d} triangles")
    print(f"model.glb: {tris} triangles, {size / 1e6:.2f} MB; x {allv[:, 0].min():.1f}..{allv[:, 0].max():.1f}, "
          f"y {allv[:, 1].min():.1f}..{allv[:, 1].max():.1f}, z {allv[:, 2].min():.1f}..{allv[:, 2].max():.1f}")


if __name__ == "__main__":
    main()
