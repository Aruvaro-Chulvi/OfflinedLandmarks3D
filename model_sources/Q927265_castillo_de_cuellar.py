"""
Castillo de Cuéllar, or Castillo de los Duques de Alburquerque (Q927265), on the high western edge of the walled
town of Cuéllar, Segovia (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: a castle-palace begun on two stretches of the town walls; works from the 13th to the 18th century,
mostly Gothic and Renaissance. Álvaro de Luna built the keep and the north and east fronts (from 1433–1453, Juan
Guas, Hanequin de Bruselas); Beltrán de la Cueva added the barbican (falsabraga) in 1465; the dukes of Alburquerque
turned it into a palace in the 16th century (Juan de Álava, Juan and Rodrigo Gil de Hontañón: the Renaissance
gallery of the courtyard, 1559, and the loggia of the south front, 1552–1557); the east range is of the 17th
century. Restored from 1972 to the 1990s. Public domain.

What is modelled:
- The three ranges round the courtyard (the north side was never built, only its crenellated curtain): the south
  range (the palace) with its upper loggia, machicolation band and windows on the outside and the two-storey
  Renaissance arcade with its lintelled top gallery on the courtyard; the east range (armoury) with its band of
  machicolations, its top row of small windows and the corbelled turret in the middle; the west range (service)
  with three corbelled bartizans; tiled roofs and chimneys.
- The round keep (torre del homenaje, about 12 m across, 20 m, a low tiled roof inside the merlons) at the
  north-east corner; the tower-gate (Torre-Puerta) at the south-east corner with the Mudéjar arch, its round
  corner turret and the corbelled bartizan; the great artillery tower (Torreón de Santo Domingo, about 22 m across)
  on the west front; the slender turret at the north-west corner; the north curtain with its merlons.
- The barbican (falsabraga) along the east and north fronts with its six round flanking towers, the gate of the
  liza; the stretches of the town walls joined to the castle: south from the tower-gate and north-east along the
  road (about 90 m).
- The courtyard floor, the liza, the moat and the slopes round the castle (IGN MDT05) and a few trees on the slope
  of the Huerta del Duque.
- Not modelled: the rest of the town walls and the Huerta, the esplanade and its gardens, interiors, railings,
  the masonry detail, the heraldry.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 844194135 (the castle, its courtyard and towers), 1246850662 (the barbican and its
  towers), 1246850659/1246850660/1246850664/1137820375 (the old town walls in the castle), 469638353 and
  609808839 (the town walls) (© OpenStreetMap contributors, ODbL), checked on the PNOA orthophoto (IGN, CC BY 4.0).
- Heights: the keep 20 m (Wikipedia); the rest from the IGN height model of buildings (MDS05), checked on the
  photographs on Wikimedia Commons.
- Ground: IGN MDT05 (5 m): y = 0 is the esplanade in front of the east front (882.0 m); the courtyard is about
  1 m higher, the moat 3–4 m lower and the Huerta, to the south, falls to about −14 m.

Axes (docs/MODEL_SPEC.md): +Y up, the east front (towards the esplanade, the barbican and the entrance) faces +Z
(heading 101.6°, square to the east range of the OSM outline), +X points to 11.6° (north). Origin at the
centroid of OSM way 844194135 (the middle of the courtyard).

    python model_sources/Q927265_castillo_de_cuellar.py   -> models/Q927265/model.glb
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

QID = "Q927265"
rng = np.random.default_rng(1465)
arr = np.array
ASH = arr((0.935, 0.90, 0.83))         # the pale limestone ashlar
RUB = arr((0.90, 0.86, 0.785))         # the rubble of the barbican and the walls
DRESS = arr((0.95, 0.92, 0.855))        # corbels, copings, frames
PLAS = arr((0.95, 0.91, 0.835))        # the old sgraffito render of the palace
BRK = arr((0.84, 0.70, 0.59))
ROOF = arr((0.73, 0.56, 0.455))
DARK = arr((0.13, 0.12, 0.11))
SHADE = arr((0.62, 0.58, 0.52))
WOOD = arr((0.29, 0.21, 0.165))
GLASS = arr((0.21, 0.27, 0.33))
IRON = arr((0.13, 0.13, 0.13))
PAVE = arr((0.77, 0.735, 0.67))
LAWN = arr((0.46, 0.52, 0.31))
S_, D_, M_ = "sillares", "arenisca", "mamposter"

TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def ccw(r):
    return list(r) if A.ring_area(r) > 0 else list(r)[::-1]


# ── Plan (model metres; OSM way 844194135 and the PNOA orthophoto) ───────────
SOUTH = [(-19.36, -16.84), (-21.29, 23.4), (-10.6, 24.75), (-5.2, 24.8), (-5.41, 19.22), (-3.36, -15.69),
         (-6.0, -19.0)]
EAST = [(-5.41, 19.22), (-5.2, 24.8), (31.18, 25.08), (30.88, 18.96)]
WEST = [(-3.36, -15.69), (-1.0, -24.4), (10.47, -23.89), (28.4, -18.86), (28.22, -11.11)]
GATE_TOWER = [(-25.24, 23.4), (-25.67, 40.56), (-16.15, 39.94), (-15.3, 23.6)]
KEEP_C, KEEP_R = (40.1, 25.4), 5.95
SD_C, SD_R = (-10.0, -27.2), 11.2                      # Torreón de Santo Domingo
NW_C, NW_R = (38.7, -14.8), 2.9
TURRET_C, TURRET_R = (-13.0, 27.3), 3.4                # the round turret of the tower-gate
COURT = [(-5.41, 19.22), (-3.36, -15.69), (28.22, -11.11), (36.7, -12.6), (36.5, 19.6), (34.3, 22.6),
         (33.9, 25.0), (31.18, 25.08), (30.88, 18.96)]
Y_COURT = 1.05                                         # the courtyard (paved)

# the barbican (OSM way 1246850662) from its south end to where it meets the town wall on the north, without the
# round towers, which are drawn as cylinders
BARB = [(-37.22, 43.48), (-33.0, 44.95), (-29.25, 46.67), (-19.14, 43.86), (-16.15, 39.94), (-15.75, 36.34),
        (-14.51, 35.88), (-12.84, 35.02), (-11.3, 33.98), (-10.5, 32.37), (-9.75, 30.56), (24.07, 31.07),
        (27.16, 34.16), (32.18, 35.09), (40.87, 34.86), (43.95, 31.33), (44.39, 29.54)]
BARB_N = [(45.74, 23.49), (51.59, 21.49), (50.87, 16.46), (43.0, 11.8), (49.58, -5.66)]
BARB_TOWERS = [(-31.6, 47.4, 2.5), (-16.2, 42.6, 2.8), (7.1, 31.2, 2.4), (29.6, 35.7, 2.5), (43.3, 33.8, 2.4),
               (53.6, 19.2, 2.9)]
# the town walls: south from the tower-gate (OSM 1137820375, 469638353) and north-east along the road (609808839)
TOWN_S = [(-25.67, 40.56), (-37.22, 43.48), (-39.22, 43.74), (-59.86, 65.5), (-61.37, 68.48), (-61.5, 73.6),
          (-60.29, 81.23), (-58.58, 87.45), (-55.03, 99.16)]
TOWN_N = [(39.23, -11.97), (49.58, -5.66), (82.24, 15.32), (97.09, 27.0), (102.89, 33.13), (107.58, 41.0)]



# ── Pieces ───────────────────────────────────────────────────────────────────────
def seg(u, w, y0, top, rise, n=5):
    """An opening under a low (segmental) arch."""
    h = w / 2
    return dict(u=u, P=[(y0, h)] + [(top - rise + rise * math.sin(t), h * math.cos(t)) for t in np.linspace(0, math.pi / 2, n)])


def low(pts, d=1.6):
    return min(gy(x + i, z + j) for x, z in pts for i in (-2, 0, 2) for j in (-2, 0, 2)) - d


def window(u, y, w=0.95, h=1.6, w0=0.0, bars=True, glass=DARK):
    """A window in its dressed frame, with its iron cage."""
    o = T.op("flat", u, w, y, y + h)
    T.arch(D_, o, 0.2, DRESS, w0 + 0.06, edge=0.06)
    A.flat("vidrio", T.outline(o), glass, w0 + 0.03)
    if bars:
        for x in np.linspace(u - w / 2, u + w / 2, 5):
            A.rect("hierro", x - 0.018, x + 0.018, y, y + h, IRON, w0 + 0.09)
        for q in np.linspace(y + 0.15, y + h - 0.15, 4):
            A.rect("hierro", u - w / 2, u + w / 2, q - 0.018, q + 0.018, IRON, w0 + 0.095)


def slit(u, y, w0):
    A.rect("stone", u - 0.045, u + 0.045, y, y + 0.55, DARK, w0 + 0.02)
    A.rect("stone", u - 0.12, u + 0.12, y - 0.16, y + 0.04, DARK, w0 + 0.02)


def corbel(u, y, h, d, w0, c, wd=0.3, n=3):
    """A machicolation corbel: three rolls, each further out."""
    for j in range(n):
        A.bx(D_, u - wd / 2, u + wd / 2, y + h * j / n, y + h * (j + 1) / n, w0, w0 + d * (j + 1) / n, c * (0.93 + 0.035 * j), "xXZy")


def gallery(L, y, top, w0=0.0, c=ASH, win=2.6, cor=0.95):
    """The covered wall-walk of the towers: its corbels, the wall with square windows and loops, up to the eaves."""
    n = max(1, int(L / cor))
    for i in range(n + 1):
        corbel(L * (i / n - 0.5), y, 1.15, 0.5, w0, DRESS * rng.uniform(0.95, 1.03))
    y += 1.15
    O = []
    m = max(1, int(round(L / win)))
    for i in range(m):
        O.append(T.op("flat", L * ((i + 0.5) / m - 0.5), 0.85, top - 1.35, top - 0.35))
    T.wall(-L / 2 - 0.5, L / 2 + 0.5, y, top, c, None, O, w=w0 + 0.52, mat=S_, course=0)
    A.rect(D_, -L / 2 - 0.5, L / 2 + 0.5, y, y, c, 0.0)
    A.add(D_, [(-L / 2 - 0.5, y, w0), (L / 2 + 0.5, y, w0), (L / 2 + 0.5, y, w0 + 0.52), (-L / 2 - 0.5, y, w0 + 0.52)], c * 0.6, (0, -1, 0))
    for o in O:
        T.reveal(D_, o, 0.45, c * 0.95, DARK, w0 + 0.52)
        slit(o["u"], y + 0.4, w0 + 0.52)
    A.bx(D_, -L / 2 - 0.62, L / 2 + 0.62, top, top + 0.14, w0 + 0.3, w0 + 0.64, DRESS, "zZYy")


def drum(x, z, r, y0, y1, c, mat=S_, seg_=20):
    A.prism(mat, r, r, y0, y1, c, seg_, x, z, caps="")


def round_gallery(x, z, r, y, top, a0=0, a1=360, roof=None, win=6, c=ASH):
    """The same covered walk on a round tower."""
    n = int(2 * math.pi * r / 0.95)
    for k in range(n):
        with A.at(360 * k / n, x, z):
            corbel(0.0, y, 1.1, 0.5, r - 0.04, DRESS * rng.uniform(0.95, 1.03))
    A.lat(S_, [(r, y + 1.09), (r + 0.5, y + 1.1), (r + 0.5, top), (r + 0.64, top), (r + 0.64, top + 0.14), (r + 0.3, top + 0.15)], c, 20, x, z)
    for k in range(win):
        with A.at(360 * (k + 0.5) / win, x, z):
            A.rect("stone", -0.38, 0.38, top - 1.3, top - 0.4, DARK, r + 0.53)
            slit(1.1 * r / 3.4, y + 1.5, r + 0.42)
    if roof:
        A.lat("teja", [(r + 0.75, top + 0.12), (r * 0.72, top + 0.75), (r * 0.72, top + 1.5)], ROOF, 20, x, z)
        A.lat("teja", [(r * 0.86, top + 1.45), (0.0, top + 1.45 + roof)], ROOF, 20, x, z)


def crown(x, z, r, y, n, c=DRESS, tooth=0.55, wd=0.34, d=0.42):
    """A crown of long corbels carrying little teeth: the turrets, the keep, Santo Domingo."""
    A.lat(D_, [(r, y + 0.75), (r + d, y + 0.8), (r + d, y + 1.0), (r - 0.5, y + 1.0), (r - 0.5, y + 0.3)], c, max(16, n // 2), x, z)
    for k in range(n):
        with A.at(360 * k / n, x, z):
            k_ = c * rng.uniform(0.92, 1.04)
            for j in range(3):
                A.bx(D_, -wd / 2, wd / 2, y + 0.26 * j, y + 0.26 * (j + 1), r - 0.1, r + d * (j + 1) / 3, k_ * (0.94 + 0.03 * j), "xXZy")
            if tooth:
                A.bx(D_, -wd / 2 - 0.04, wd / 2 + 0.04, y + 1.0, y + 1.0 + tooth * rng.uniform(0.8, 1.1), r + d - 0.3, r + d, k_, "xXzZY")


def cone(x, z, r, y0, y1, c=DRESS, n=5, seg_=18):
    """The moulded inverted cone under a corbelled turret."""
    P = [(0.0, y0), (0.25, y0)]
    for k in range(n):
        q = 0.25 + (r - 0.25) * ((k + 1) / n) ** 0.7
        a, b = y0 + (y1 - y0) * k / n, y0 + (y1 - y0) * (k + 1) / n
        P += [(q - 0.06, a + 0.1), (q, a + 0.55 * (b - a)), (q, b - 0.05)]
    A.lat(D_, P, c, seg_, x, z)


def merlon(u, y, c, w=1.0, h=1.05, t=0.6, w0=0.0, cap_=True):
    A.bx(S_, u - w / 2, u + w / 2, y, y + h, w0 - t, w0, c, "xXzZY")
    if cap_:
        P = [(u - w / 2 - 0.05, w0 + 0.05), (u + w / 2 + 0.05, w0 + 0.05), (u + w / 2 + 0.05, w0 - t - 0.05), (u - w / 2 - 0.05, w0 - t - 0.05)]
        for (a, b), (e, f) in zip(P, P[1:] + P[:1]):
            A.add(D_, [(a, y + h, b), (e, y + h, f), (u, y + h + 0.5, w0 - t / 2)], c * 1.04, ((a + e) / 2 - u, 0.6, (b + f) / 2 - w0 + t / 2))


def broken(P, top, th, c=RUB, inside=None, loops=0, crenel=False, amp=0.25, skip=()):
    """A rubble wall along a line, its broken top at the heights top (one for each point), down to its own ground."""
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        if i in skip:
            continue
        t0, t1 = top[i], top[i + 1]
        n = max(1, int(round(L / 3.2)))
        for a_, b_, s in ((a, b, 1), (b, a, -1)):
            with A.side(a_, b_):
                w = 0.0 if s > 0 else th
                for k in range(n):
                    u0, u1 = L * (k / n - 0.5), L * ((k + 1) / n - 0.5)
                    f = (k + 0.5) / n if s > 0 else 1 - (k + 0.5) / n
                    j = k if s > 0 else n - 1 - k
                    r = np.random.default_rng(1000 + 37 * i + j + int(abs(a[0] * 10)))
                    y = t0 + (t1 - t0) * f + r.uniform(-amp, amp)
                    q = arr(a) + (arr(b) - arr(a)) * f
                    g = low([tuple(q)], 1.4)
                    k_ = c * r.uniform(0.95, 1.04)
                    A.rect(M_, u0, u1, g, y, k_, w)
                    if s > 0:
                        A.add(M_, [(u0, y, 0), (u1, y, 0), (u1, y, -th), (u0, y, -th)], k_ * 1.05, (0, 1, 0))
                        for u, e in ((u0, -1), (u1, 1)):
                            A.add(M_, [(u, y - 1.2, 0), (u, y - 1.2, -th), (u, y, -th), (u, y, 0)], k_ * 0.97, (e, 0, 0))
                        if loops and (k % loops == 0):
                            slit((u0 + u1) / 2, y - 2.0, 0.0)
                        if crenel:
                            for e in (0.25, 0.75):
                                h = r.uniform(0.6, 1.15)
                                if r.random() < 0.85:
                                    A.bx(M_, u0 + (u1 - u0) * e - 0.5, u0 + (u1 - u0) * e + 0.5, y, y + h, -0.6, 0.0, k_, "xXzZY")


# ── The palace (south range) ─────────────────────────────────────────────────────
SA, SB = (-19.4, -16.8), (-21.3, 23.4)


def palace():
    EV = 15.5
    L = math.dist(SA, SB)
    B0 = low([SA, SB, (-22, 0), (-22, 10)])
    with A.side(SA, SB):                                                               # the south front, over the gardens
        A.rect(S_, -L / 2, L / 2, B0, 9.4, PLAS, 0.0)
        n = int(L / 0.95)
        for i in range(n):                                                             # the band of corbels under the loggia
            u = L * ((i + 0.5) / n - 0.5)
            corbel(u, 9.4, 1.35, 0.72, 0.0, DRESS * rng.uniform(0.94, 1.03), 0.36)
            if i % 2 == 0:
                corbel(u, 8.9, 0.5, 0.2, 0.0, DRESS * 0.95, 0.36, 1)
        A.rect(S_, -L / 2, L / 2, 9.4, 10.8, PLAS * 0.95, 0.0)
        A.bx(D_, -L / 2, L / 2, 10.75, 11.05, 0.0, 0.85, DRESS, "xXZYy")
        u0, u1, m = -L / 2 + 8.0, L / 2 - 0.4, 12                                       # the loggia of 1552
        g = (u1 - u0) / m
        O = [seg(u0 + g * (k + 0.5), g - 0.5, 11.05, 14.3, 0.55) for k in range(m)]
        T.wall(u0, u1, 13.2, EV, DRESS, None, [dict(u=o["u"], P=[(13.2, o["P"][0][1])] + o["P"][1:]) for o in O], w=0.7, mat=D_, course=0)
        for k, o in enumerate(O):
            T.reveal(D_, dict(u=o["u"], P=[(13.2, o["P"][0][1])] + o["P"][1:]), 0.5, DRESS * 0.92, None, 0.7)
            A.balustrade(D_, o["u"] - g / 2 + 0.25, o["u"] + g / 2 - 0.25, 11.05, 0.95, DRESS, 0.68, 0.28, 0.18)
        for k in range(m + 1):
            u = u0 + g * k
            A.bx(D_, u - 0.27, u + 0.27, 11.05, 12.05, 0.2, 0.75, DRESS * 1.02, "xXZY")
            A.prism(D_, 0.2, 0.17, 12.05, 12.95, DRESS, 8, u, 0.45)
            A.bx(D_, u - 0.27, u + 0.27, 12.95, 13.2, 0.18, 0.72, DRESS * 1.02, "xXZYy")
        A.rect("stucco", u0, u1, 11.05, 15.0, PLAS * 0.82, -1.7)
        A.add("losas", [(u0, 11.05, 0.7), (u1, 11.05, 0.7), (u1, 11.05, -1.7), (u0, 11.05, -1.7)], PAVE, (0, 1, 0))
        A.add("madera", [(u0, 14.9, 0.7), (u1, 14.9, 0.7), (u1, 14.9, -1.7), (u0, 14.9, -1.7)], WOOD * 1.2, (0, -1, 0))
        for k in range(1, m, 2):
            A.rect("madera", u0 + g * (k + 0.5) - 0.55, u0 + g * (k + 0.5) + 0.55, 11.05, 13.4, WOOD * 1.3, -1.68)
        # the wooden gallery at the west end, on five rows of corbels, and the wooden balcony under it
        v0, v1 = -L / 2 + 0.3, u0
        for j in range(5):
            for i in range(int((v1 - v0) / 0.62)):
                u = v0 + 0.31 + 0.62 * (i + 0.5 * (j % 2))
                if u < v1 - 0.2:
                    A.bx(D_, u - 0.2, u + 0.2, 8.4 + 0.47 * j, 8.4 + 0.47 * (j + 1), 0.0, 0.17 * (j + 1) + 0.1, DRESS * rng.uniform(0.92, 1.03), "xXZy")
        A.bx("madera", v0, v1, 11.05, 11.3, -0.2, 1.15, WOOD, "xXZYy")
        A.rect("madera", v0, v1, 11.05, 15.0, WOOD * 0.55, -0.6)
        for u in np.linspace(v0 + 0.1, v1 - 0.1, 5):
            A.bx("madera", u - 0.09, u + 0.09, 11.3, 14.9, 0.92, 1.1, WOOD, "xXzZ")
        A.bx("madera", v0, v1, 12.15, 12.3, 0.95, 1.08, WOOD, "zZYy")
        for u in np.arange(v0 + 0.2, v1, 0.22):
            A.rect("madera", u - 0.04, u + 0.04, 11.3, 12.2, WOOD * 1.1, 1.0)
        A.bx("madera", v0, v1, 14.75, 15.0, 0.85, 1.12, WOOD, "zZYy")
        w0, w1 = v0 - 1.0, v0 + 4.2
        for j in range(3):
            for i in range(8):
                u = w0 + 0.4 + 0.62 * (i + 0.5 * (j % 2))
                A.bx(D_, u - 0.19, u + 0.19, 5.0 + 0.42 * j, 5.0 + 0.42 * (j + 1), 0.0, 0.32 * (j + 1), DRESS * rng.uniform(0.92, 1.03), "xXZy")
        A.bx(D_, w0, w1, 6.26, 6.46, 0.0, 1.1, DRESS, "xXZYy")
        for u in np.arange(w0 + 0.05, w1, 0.16):
            A.rect("madera", u - 0.035, u + 0.035, 6.46, 7.3, WOOD, 1.03)
        for y in (6.5, 7.3):
            A.bx("madera", w0, w1, y, y + 0.1, 0.98, 1.08, WOOD, "xXzZYy")
        for u, y, w, h in ((-16.0, 6.6, 1.0, 1.9), (-14.6, 3.2, 0.8, 1.6), (-16.6, 3.2, 0.8, 1.6), (-10.0, 6.2, 1.1, 2.2), (-9.4, 2.6, 0.9, 1.7), (-5.6, 6.2, 1.1, 2.2), (-5.2, 1.6, 0.8, 1.5),
                           (-1.0, 6.0, 1.3, 2.4), (-0.6, 1.8, 0.9, 1.6), (4.0, 6.2, 1.1, 2.2), (4.6, 2.2, 0.9, 1.6), (9.2, 5.8, 1.9, 2.5), (9.0, 1.6, 0.8, 1.4), (13.8, 6.2, 1.1, 2.2), (14.0, 2.4, 0.9, 1.7),
                           (17.6, 6.4, 1.1, 2.2), (-12.6, -1.6, 0.6, 0.8), (-6.6, -1.8, 0.6, 0.8), (0.2, -1.6, 0.6, 0.8), (7.0, -1.8, 0.6, 0.8), (13.0, -1.6, 0.6, 0.8)):
            window(u, y, w, h)
    a = (-5.4, 24.6)
    court_arcade()
    for p, q, y0 in (((-3.4, -15.7), SA, B0),):                                         # the short west end, behind Santo Domingo
        with A.side(p, q):
            A.rect(S_, -math.dist(p, q) / 2, math.dist(p, q) / 2, y0, EV, PLAS, 0.0)
    with A.side(SB, a):
        A.rect(S_, -8.2, 8.2, 8.0, EV, PLAS, 0.0)
    A.hip("teja", [(-20.4, -17.4), (-22.4, 23.9), (-4.7, 24.9), (-2.7, -16.2)], EV, 3.4, ROOF, (6.5, 6.5), 0.3)
    for x, z in ((-12.8, -5.0), (-13.6, 11.5)):
        A.bx("ladrill", x - 0.55, x + 0.55, 17.6, 20.0, z - 0.45, z + 0.45, BRK, "xXzZ")
        A.bx("ladrill", x - 0.68, x + 0.68, 20.0, 20.25, z - 0.58, z + 0.58, BRK * 1.05, "xXzZYy")


def court_arcade():
    """The courtyard front of 1559: two storeys of low arches on columns and a closed gallery on top."""
    a, b = (-5.4, 19.2), (-3.4, -15.7)
    L = math.dist(a, b)
    Y = Y_COURT
    n = 9
    g = L / n
    with A.side(a, b):
        for y0, ys, top, y1 in ((Y, Y + 3.7, Y + 4.55, Y + 5.2), (Y + 5.2, Y + 8.7, Y + 9.45, Y + 10.1)):
            O = [seg(g * (k + 0.5 - n / 2), g - 0.75, ys, top, top - ys - 0.02) for k in range(n)]
            T.wall(-L / 2, L / 2, ys, y1, DRESS, None, O, mat=D_, course=0)
            for o in O:
                T.reveal(D_, o, 0.6, DRESS * 0.9, None)
                T.arch(D_, o, 0.2, DRESS * 1.03, 0.05, edge=0.05)
            for k in range(n + 1):
                u = g * (k - n / 2)
                A.column(D_, u, -0.3, y0, ys, 0.33, DRESS * rng.uniform(0.96, 1.03), "ionic", 10)
                A.disc(D_, u, ys + 0.75, 0.2, DRESS * 1.06, 0.06, 8)
            A.bx(D_, -L / 2, L / 2, y1 - 0.12, y1 + 0.1, 0.0, 0.32, DRESS * 1.03, "xXZYy")
            A.rect(M_ if y0 < 2 else "vidrio", -L / 2, L / 2, y0, y1, RUB if y0 < 2 else GLASS * 1.7, -3.3)
            A.add("madera", [(-L / 2, top + 0.1, -0.6), (L / 2, top + 0.1, -0.6), (L / 2, top + 0.1, -3.3), (-L / 2, top + 0.1, -3.3)], PLAS * 0.75, (0, -1, 0))
            for u in np.arange(-L / 2 + 0.3, L / 2, 0.62):
                A.rect("madera", u - 0.12, u + 0.12, top - 0.12, top + 0.1, WOOD * 1.3, -0.62)
            A.add("losas", [(-L / 2, y0 + 0.02, 0.0), (L / 2, y0 + 0.02, 0.0), (L / 2, y0 + 0.02, -3.3), (-L / 2, y0 + 0.02, -3.3)], PAVE, (0, 1, 0))
            for e in (-1, 1):
                A.add(M_, [(e * L / 2, y0, 0), (e * L / 2, y0, -3.3), (e * L / 2, y1, -3.3), (e * L / 2, y1, 0)], RUB, (-e, 0, 0))
        for k in range(n):
            u = g * (k + 0.5 - n / 2)
            A.balustrade(D_, u - g / 2 + 0.3, u + g / 2 - 0.3, Y + 5.3, 0.95, DRESS, 0.05, 0.27, 0.18)
            if k % 3 == 0:
                A.rect("madera", u - 0.7, u + 0.7, Y, Y + 2.6, WOOD * 1.2, -3.25)
            else:
                A.rect("vidrio", u - 0.5, u + 0.5, Y + 1.0, Y + 2.4, DARK, -3.25)
        O = [T.op("flat", L * ((k + 0.5) / 19 - 0.5), 1.0, Y + 11.1, Y + 12.7) for k in range(19)]
        T.wall(-L / 2, L / 2, Y + 10.1, 15.5, DRESS, None, O, mat=S_, course=0)
        for o in O:
            T.reveal(D_, o, 0.3, DRESS * 0.93, GLASS, 0.0, "vidrio")
            A.bx(D_, o["u"] + 0.6, o["u"] + 0.95, Y + 11.0, Y + 12.8, 0.0, 0.1, DRESS * 1.03, "xXZYy")
        A.bx(D_, -L / 2, L / 2, Y + 13.1, Y + 13.4, 0.0, 0.25, DRESS, "ZYy")
        A.bx(D_, -L / 2, L / 2, 15.2, 15.5, 0.0, 0.4, DRESS * 1.03, "ZYy")


# ── The armoury (east range) and its long front ──────────────────────────────────
def armoury():
    a, b = (-10.6, 24.9), (34.6, 25.1)
    L = math.dist(a, b)
    X = lambda x: x - (a[0] + b[0]) / 2                                                 # noqa: E731
    B0 = low([(x, 25.0) for x in (-8, 0, 10, 20, 30)])
    with A.side(a, b):
        A.rect(S_, -L / 2, L / 2, B0, 8.6, ASH, 0.0)
        A.bx(D_, -L / 2, L / 2, 8.6, 8.8, 0.0, 0.16, DRESS, "ZYy")
        A.rect(S_, -L / 2, L / 2, 8.8, 10.3, ASH * 1.01, 0.06)
        for u in np.arange(X(-4.5), L / 2 - 0.5, 1.75):                                 # the low merlons, half buried in the later wall
            if abs(u - X(13.4)) > 2.6:
                A.bx(S_, u - 0.5, u + 0.5, 10.3, 11.2, -0.55, 0.06, DRESS * rng.uniform(0.94, 1.04), "xXzZY")
        A.add(S_, [(L / 2, 10.3, -0.55), (-L / 2, 10.3, -0.55), (-L / 2, 10.3, 0.06), (L / 2, 10.3, 0.06)], ASH, (0, 1, 0))
        A.add(S_, [(L / 2, 9.8, -0.55), (-L / 2, 9.8, -0.55), (-L / 2, 11.0, -1.4), (L / 2, 11.0, -1.4)], ASH * 0.9, (0, 0.5, 1))
        for u, y, w, h in ((X(-8.2), 4.4, 0.8, 1.6), (X(-2.6), 3.2, 0.7, 0.5), (X(4.0), 5.4, 0.5, 0.5), (X(20.0), 4.2, 0.6, 0.7), (X(26.0), 5.6, 0.5, 0.5)):
            window(u, y, w, h)
        for u in np.arange(X(1), L / 2 - 2, 5.5):
            slit(u, 1.8, 0.0)
        # the block on corbels beside the tower
        for i in range(6):
            corbel(X(-9.4) + 0.85 * i, 9.6, 1.0, 0.55, 0.0, DRESS * rng.uniform(0.94, 1.03))
        A.bx(S_, X(-9.9), X(-4.6), 10.6, 12.9, -2.6, 0.58, ASH * 1.02, "xXzZYy")
        A.bx(D_, X(-10.0), X(-4.5), 12.9, 13.1, -2.7, 0.68, DRESS, "xXzZYy")
    cone(13.4, 25.6, 2.45, 5.9, 8.9)
    drum(13.4, 25.6, 2.45, 8.9, 12.7, ASH)
    crown(13.4, 25.6, 2.45, 12.6, 24)
    A.lat("losas", [(2.6, 13.0), (0.0, 13.0)], PAVE * 0.8, 16, 13.4, 25.6)
    # the courtyard side
    a, b = (30.9, 18.9), (-5.4, 19.2)
    L = math.dist(a, b)
    with A.side(a, b):
        A.rect(M_, -L / 2, L / 2, Y_COURT - 1.0, 10.4, RUB * 1.03, 0.0)
        for k in range(8):
            u = L * ((k + 0.5) / 8 - 0.5)
            if k in (2, 5):
                o = T.op("round", u, 2.0, Y_COURT, Y_COURT + 3.0, 6)
                T.arch(D_, o, 0.35, DRESS, 0.05, edge=0.05)
                A.flat("madera", T.outline(o), WOOD, 0.03)
            else:
                window(u, Y_COURT + 1.1, 0.8, 1.2)
            window(u, Y_COURT + 5.4, 0.9, 1.4)
        A.bx(D_, -L / 2, L / 2, 10.1, 10.4, 0.0, 0.3, DRESS, "ZYy")
    with A.side((31.2, 25.0), (30.9, 18.9)):
        A.flat(S_, [(-3.05, 0.0), (3.05, 0.0), (3.05, 10.4), (0.2, 12.7), (-3.05, 10.4)], ASH, 0.0)
    A.up("teja", [(-6.0, 10.5, 18.5), (31.3, 10.5, 18.4), (31.3, 12.8, 21.8), (-6.0, 12.8, 21.8)], ROOF)
    A.up("teja", [(-6.0, 12.8, 21.8), (31.3, 12.8, 21.8), (31.3, 11.0, 24.2), (-6.0, 11.0, 24.2)], ROOF * 0.97)
    A.bx(S_, 31.0, 34.6, low([(33, 26)]), 9.2, 23.0, 25.0, ASH, "xXzY")


# ── The service range on the west ────────────────────────────────────────────────
def service():
    EV = 13.0
    P = [(28.4, -18.86), (10.47, -23.89), (-1.0, -24.4)]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        with A.side(a, b):
            A.rect(M_, -L / 2, L / 2, low([a, b, tuple((arr(a) + arr(b)) / 2)]), 8.0, RUB * 1.02, 0.0)
            A.rect(S_, -L / 2, L / 2, 8.0, EV, PLAS * 0.99, 0.0)
            A.bx(D_, -L / 2, L / 2, EV - 0.3, EV, 0.0, 0.3, DRESS, "ZYy")
            for u in np.arange(-L / 2 + 2.0, L / 2 - 1, 4.2):
                window(u, 9.4, 0.8, 1.2)
                window(u + 0.8, 5.0, 0.5, 0.9)
            for u in ((-L * 0.33, L * 0.12) if i == 0 else (0.0,)):
                cone(u, 0.5, 1.15, 8.6, 10.4, seg_=12)
                A.prism(S_, 1.15, 1.15, 10.4, 13.6, ASH, 12, u, 0.5, "")
                A.lat("teja", [(1.35, 13.55), (0.0, 14.4)], ROOF, 12, u, 0.5)
    a, b = (-3.4, -15.7), (28.2, -11.1)
    L = math.dist(a, b)
    Y = Y_COURT
    with A.side(a, b):
        O = [seg(-L / 2 + 2.4, 3.2, Y + 6.2, Y + 9.4, 0.8), seg(-L / 2 + 6.4, 3.2, Y + 6.2, Y + 9.4, 0.8), T.op("flat", 6.0, 3.0, Y + 8.0, Y + 9.6)]
        O2 = [T.op("flat", -5.5 + 1.35 * k, 0.75, 11.4, 12.4) for k in range(13)]
        T.wall(-L / 2, L / 2, Y - 1.0, 11.0, PLAS * 0.99, None, O, mat=S_, course=0)
        T.wall(-L / 2, L / 2, 11.0, EV, PLAS, None, O2, mat=S_, course=0)
        for o in O:
            T.reveal(D_, o, 1.0 if o["P"][0][1] > 1.55 else 0.5, DRESS * 0.93, SHADE * 0.6)
            T.arch(D_, o, 0.25, DRESS, 0.05, edge=0.05)
        for q in (-0.5, 0.5):
            A.prism(D_, 0.12, 0.11, Y + 8.0, Y + 9.6, DRESS, 7, 6.0 + q, -0.2)
        for o in O2:
            T.reveal(D_, o, 0.4, DRESS * 0.93, DARK)
        window(-L / 2 + 10.0, 11.2, 0.9, 1.4, glass=GLASS)
        A.bx(M_, -L / 2 + 0.3, 11.0, Y - 1.0, Y + 5.2, 0.0, 2.7, RUB * 1.04, "xXZ")       # the terrace of the first floor
        A.bx(D_, -L / 2 + 0.3, 11.1, Y + 5.1, Y + 5.35, 0.0, 2.85, DRESS, "xXZY")
        A.balustrade(D_, -L / 2 + 0.6, 11.0, Y + 5.35, 0.95, DRESS, 2.75, 0.3, 0.18)
        o = T.op("round", -L / 2 + 2.6, 2.3, Y, Y + 3.7, 6)
        A.flat("stone", T.outline(o), DARK * 1.3, 2.73)
        T.arch(D_, o, 0.4, DRESS, 2.75, edge=0.05)
        window(-3.0, Y + 1.8, 0.8, 1.3, 2.7)
        window(6.0, Y + 1.8, 0.8, 1.3, 2.7)
        A.bx(D_, -L / 2, L / 2, EV - 0.25, EV, 0.0, 0.3, DRESS, "ZYy")
    with A.side((28.2, -11.1), (28.4, -18.86)):
        A.flat(S_, [(-3.9, -4.0), (3.9, -4.0), (3.9, EV), (0.0, EV + 2.4), (-3.9, EV)], ASH * 0.98, 0.0)
    A.up("teja", [(-4.6, EV, -15.3), (28.6, EV, -10.6), (28.6, EV + 2.7, -15.0), (-2.4, EV + 2.7, -19.6)], ROOF)
    A.up("teja", [(-2.4, EV + 2.7, -19.6), (28.6, EV + 2.7, -15.0), (28.7, EV, -19.3), (10.6, EV, -24.4)], ROOF * 0.96)
    A.up("teja", [(-2.4, EV + 2.7, -19.6), (10.6, EV, -24.4), (-1.6, EV, -24.9)], ROOF * 0.96)
    A.bx("ladrill", 13.4, 14.4, EV + 1.6, EV + 4.0, -17.9, -17.1, BRK, "xXzZY")


# ── The tower-gate ───────────────────────────────────────────────────────────────
def gate_tower():
    Y1, EV = 14.6, 18.5
    P = GATE_TOWER                                                                       # (−x −z), (−x +z), (+x +z), (+x −z)
    a, b, c_, d = P
    B0 = low(P)
    L = math.dist(a, b)
    with A.side(a, b):                                                                   # the south face with the Mudéjar arch
        g = gy(-27.5, 33.0)
        u = 1.2
        o = T.op("round", u, 6.0, g - 0.6, 6.3, 12)
        T.wall(-L / 2, L / 2, B0, Y1, ASH, None, [T.op("flat", 1.4, 6.9, 8.3, 11.3)] + [dict(u=u, P=[(B0, 3.0)] + o["P"])], mat=S_, course=0)
        T.nested(dict(u=u, P=[(g - 2.0, 3.0)] + o["P"][1:]), 1.5, T.op("round", u, 2.5, g - 0.6, 2.6, 8), 0.9, ASH * 0.98, WOOD * 0.8, 0.0, S_, "madera", (0.55, DRESS))
        T.arch("ladrill", o, 0.85, BRK, 0.06, edge=0.06)
        A.strip("ladrill", [(u - 4.3, 1.5), (u - 4.3, 7.75), (u + 4.3, 7.75), (u + 4.3, 1.5)], [(u - 3.75, 1.5), (u - 3.75, 7.25), (u + 3.75, 7.25), (u + 3.75, 1.5)], BRK, 0.05)
        A.add("losas", [(u - 3, g + 0.05, 1.2), (u + 3, g + 0.05, 1.2), (u + 3, g + 0.05, -1.5), (u - 3, g + 0.05, -1.5)], PAVE, (0, 1, 0))
        q = T.op("flat", 1.4, 6.9, 8.3, 11.3)                                            # the wooden balcony over it
        T.reveal(S_, q, 1.2, ASH * 0.9, WOOD * 0.6, 0.0, "madera")
        A.bx("madera", -2.2, 5.0, 8.1, 8.35, -0.2, 0.9, WOOD, "xXZYy")
        A.rect("stucco", -2.1, 4.9, 8.35, 9.2, PLAS, 0.8)
        for x in np.linspace(-2.1, 4.9, 6):
            A.bx("madera", x - 0.09, x + 0.09, 8.3, 11.1, 0.68, 0.86, WOOD, "xXzZ")
        A.add("teja", [(-2.6, 11.0, 1.4), (5.4, 11.0, 1.4), (5.3, 12.0, 0.0), (-2.5, 12.0, 0.0)], ROOF * 0.9, (0, 1, 0.5))
        A.add("madera", [(-2.6, 10.9, 1.4), (5.4, 10.9, 1.4), (5.3, 11.3, 0.0), (-2.5, 11.3, 0.0)], WOOD * 0.8, (0, -1, 0))
        A.bx(S_, -L / 2 - 0.3, -L / 2 + 4.2, B0, Y1, 0.0, 1.5, ASH * 1.01, "xXZ")        # the pier on its left
        with A.at(0, -L / 2 + 1.95, 0.75):
            for k, w in ((0, 4.5), (1, 1.5), (3, 1.5)):
                with A.at(90 * k):
                    gallery(w, Y1, EV - 0.4, 0.75 if k == 0 else 2.25)
        with A.at(0, 2.0, 0):
            gallery(L - 4.4, Y1 + 0.6, EV - 0.2, -0.1)
        window(-1.6, 12.2, 0.6, 0.7)
        window(L / 2 - 1.9, -1.6, 0.9, 2.4)
        A.bx(D_, -L / 2 + 4.2, L / 2, 7.95, 8.1, 0.0, 0.12, DRESS, "ZYy")
    for p, q in ((b, c_), (c_, d)):
        L2 = math.dist(p, q)
        with A.side(p, q):
            A.rect(S_, -L2 / 2, L2 / 2, B0, Y1, ASH * 1.01, 0.0)
            A.bx(D_, -L2 / 2, L2 / 2, 3.6, 3.85, 0.0, 0.2, DRESS, "ZYy")
            A.bx(S_, -L2 / 2 - 0.0, L2 / 2, B0, 0.8, 0.0, 0.25, ASH, "xXZY")
            gallery(L2, Y1, EV)
            window(-1.6 if p == b else 2.4, 9.4, 1.0, 1.1)
            window(1.8, 4.6, 0.6, 0.9)
            slit(-0.5, 6.4, 0.0)
            slit(0.6, 1.4, 0.0)
    with A.side(d, a):
        A.rect(S_, -5, 5, 8.0, EV, ASH * 0.98, 0.0)
    A.deck("losas", ccw(A.grow(ccw(P), 0.4)), EV - 0.05, PAVE * 0.8)
    A.hip("teja", [(-26.4, 22.9), (-26.6, 41.2), (-15.4, 40.7), (-14.7, 22.9)], EV + 0.12, 2.5, ROOF, (4.6, 4.6), 0.3)
    x, z = TURRET_C
    drum(x, z, TURRET_R, low([(x, z)]), 14.1, ASH * 1.02)
    round_gallery(x, z, TURRET_R, 13.6, 17.6, roof=0.9, win=8)
    with A.at(20, x, z):
        window(0.0, 4.6, 0.8, 1.5, TURRET_R + 0.02)
    x, z = -25.4, 40.2                                                                   # the turret of the outer corner, on its moulded cone
    cone(x, z, 2.1, 4.6, 8.4)
    drum(x, z, 2.1, 8.4, Y1 + 0.4, ASH * 1.02)
    round_gallery(x, z, 2.1, Y1 - 0.1, EV, win=6)
    A.lat("teja", [(2.9, EV + 0.12), (0.0, EV + 1.3)], ROOF, 18, x, z)


# ── The round towers ─────────────────────────────────────────────────────────────
def keep():
    x, z = KEEP_C
    r = KEEP_R
    g = low([(x + r * math.cos(t), z + r * math.sin(t)) for t in np.linspace(0, 6.28, 9)])
    A.lat(S_, [(r + 0.55, g), (r + 0.55, 1.6), (r, 3.2)], ASH * 0.96, 28, x, z)
    ys = [3.2, 6.4, 9.4, 12.6, 16.0, 19.0]
    for y0, y1 in zip(ys, ys[1:]):
        drum(x, z, r, y0, y1, ASH * rng.uniform(0.97, 1.03), S_, 28)
    crown(x, z, r, 18.95, 44, tooth=0.4, wd=0.3)
    A.lat("teja", [(r - 0.2, 19.6), (0.0, 22.0)], ROOF, 24, x, z)
    for ang, y, w, h in ((-150, 11.6, 1.0, 2.0), (-105, 8.6, 0.8, 1.6), (12, 13.6, 0.8, 1.5), (70, 9.0, 0.7, 1.4), (110, 14.6, 0.7, 1.2), (-15, 4.4, 0.6, 1.1), (165, 14.0, 0.8, 1.5)):
        with A.at(ang, x, z):
            o = T.op("round", 0.0, w, y, y + h, 6)
            A.flat("stone", T.outline(o), DARK, r + 0.02)
            T.arch(D_, o, 0.2, DRESS, r + 0.05, edge=0.12)
    for k in range(16):
        with A.at(360 * k / 16 + 7, x, z):
            A.rect("stone", -0.1, 0.1, 17.4, 17.62, DARK, r + 0.01)


def santo_domingo():
    x, z = SD_C
    r = SD_R
    n = 40
    for k in range(n):                                                                   # each stretch down to its own ground
        t0, t1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        P = [(x + r * math.sin(t), z + r * math.cos(t)) for t in (t0, t1)]
        q = ((P[0][0] + P[1][0]) / 2, (P[0][1] + P[1][1]) / 2)
        if q[1] > -19.5 and q[0] > -18.0:
            continue
        g = low([q])
        with A.side(P[0], P[1]):
            L = math.dist(*P)
            A.add(M_, [(-L / 2 - 0.08, g, 1.0), (L / 2 + 0.08, g, 1.0), (L / 2, g + 4.2, 0.0), (-L / 2, g + 4.2, 0.0)], RUB * 0.96, (0, 0.1, 1))
            A.rect(M_, -L / 2, L / 2, g + 4.2, 7.4, RUB * rng.uniform(0.97, 1.03), 0.0)
            A.rect(M_, -L / 2, L / 2, 7.4, 11.2, RUB * rng.uniform(0.98, 1.04), 0.0)
            if k % 4 == 1:
                window(0.0, 7.9, 0.55, 1.4)
            for j in range(9):
                u, y = rng.uniform(-L / 2 + 0.2, L / 2 - 0.2), rng.uniform(g + 5, 10.5)
                A.rect("stone", u - 0.08, u + 0.08, y, y + 0.16, DARK * 1.5, 0.02)
    crown(x, z, r, 11.0, 74, tooth=0.0, wd=0.42, d=0.6)
    A.lat("losas", [(r + 0.6, 12.0), (r - 1.6, 12.02), (r - 1.6, 11.2)], PAVE * 0.95, 40, x, z)
    A.lat("suelo", [(r - 1.6, 11.2), (0.0, 11.2)], (0.62, 0.55, 0.45), 40, x, z)
    drum(-3.4, -24.0, 3.0, low([(-2, -26)]), 14.6, ASH * 0.98)
    A.lat("teja", [(3.25, 14.55), (0.0, 15.9)], ROOF, 18, -3.4, -24.0)


def north_wall():
    a, b = (39.3, 18.99), (39.23, -11.97)
    L = math.dist(a, b)
    with A.side(a, b):                                                                   # outer (north) face
        A.rect(S_, -L / 2, L / 2, low([a, b, (39.3, 4)]), 9.9, ASH, 0.0)
        n = int(L / 0.95)
        for i in range(n):
            corbel(L * ((i + 0.5) / n - 0.5), 9.9, 0.75, 0.35, 0.0, DRESS * rng.uniform(0.94, 1.03), 0.26, 2)
        A.bx(S_, -L / 2, L / 2, 10.65, 11.9, -0.5, 0.36, ASH * 1.01, "zZYy")
        m = int(L / 2.0)
        for i in range(m):
            merlon(L * ((i + 0.5) / m - 0.5), 11.9, ASH * rng.uniform(0.95, 1.04), 0.95, 1.1, 0.6, 0.36)
        for i in range(5):
            slit(L * ((i + 0.5) / 5 - 0.5), 5.0, 0.0)
        A.up("losas", [(-L / 2, 10.9, -0.5), (L / 2, 10.9, -0.5), (L / 2, 10.9, -2.7), (-L / 2, 10.9, -2.7)], PAVE * 0.9)
    with A.side((36.6, -13.1), (36.6, 19.6)):
        L = 32.7
        A.rect(M_, -L / 2, L / 2, 0.0, 5.0, RUB, 0.0)
        A.rect(S_, -L / 2, L / 2, 5.0, 10.9, ASH * 0.98, 0.0)
        for y in (4.8, 8.4):
            for u in np.arange(-L / 2 + 0.8, L / 2 - 0.5, 1.3):
                A.rect("stone", u - 0.14, u + 0.14, y, y + 0.28, DARK * 1.3, 0.02)
        for u in (-9.0, 1.5, 9.5):
            window(u, 6.0, 1.0, 1.8, bars=False)
    x, z = NW_C
    drum(x, z, NW_R, low([(x, z)]), 14.0, ASH * 1.01)
    crown(x, z, NW_R, 13.9, 26, tooth=0.6)
    A.lat("losas", [(NW_R - 0.4, 14.2), (0.0, 14.2)], PAVE * 0.8, 16, x, z)
    with A.at(-70, x, z):
        window(0.0, 9.5, 0.6, 1.1, NW_R - 0.02)
    with A.side((36.4, -16.7), (28.4, -18.9)):                                            # the wall from the service range to the turret
        A.rect(M_, -4.15, 4.15, low([(32, -18), (36, -17)]), 11.2, RUB * 1.02, 0.0)
        A.bx(S_, -4.15, 4.15, 11.2, 11.5, -2.6, 0.1, DRESS, "zZY")
        for k in range(4):
            merlon(-3.1 + 2.05 * k, 11.5, ASH, 0.95, 1.0, 0.6, 0.05)
    with A.side((28.4, -16.2), (36.4, -14.0)):
        A.rect(M_, -4.15, 4.15, 0.0, 11.2, RUB, 0.0)


def barbican():
    P, Q = BARB, BARB_N
    broken(P, [3.8, 3.4, 2.6, 2.7, 2.8, 2.5, 2.4, 2.4, 2.3, 2.2, 2.2, 2.2, 2.7, 3.2, 3.6, 4.2, 4.4], 1.3, loops=2, skip=(4,))
    broken(Q, [5.2, 6.6, 6.4, 5.6, 5.4], 1.3, loops=2, amp=0.35)
    for (x, z, r), y in zip(BARB_TOWERS, (3.6, 3.4, 3.2, 3.6, 5.4, 5.6)):
        g = low([(x + r * math.cos(t), z + r * math.sin(t)) for t in np.linspace(0, 6.28, 9)])
        A.lat(M_, [(r + 0.25, g), (r, y - 3.0), (r, y), (r - 0.7, y + 0.05), (r - 0.7, y - 1.5)], RUB * rng.uniform(0.98, 1.03), 18, x, z)
        A.lat("suelo", [(r - 0.6, y - 1.5), (0.0, y - 1.5)], PAVE * 0.85, 18, x, z)
        for k in range(9):
            with A.at(40 * k, x, z):
                slit(0.0, y - 1.9, r)
    # the gate of the barbican, by the keep
    a, b = (51.2, 16.7), (43.0, 11.8)
    y0 = gy(48.6, 13.4)
    with A.side(a, b):
        d = T.op("round", 0.4, 2.3, y0, y0 + 3.0, 8)
        T.wall(-2.6, 3.0, y0 - 2.0, y0 + 6.0, RUB * 1.03, None, [d], w=0.5, mat=M_, course=0)
        T.reveal(D_, d, 0.6, DRESS * 0.95, WOOD, 0.5, "madera")
        T.arch(D_, d, 0.45, DRESS, 0.55, edge=0.05)
        A.flat(D_, [(-0.1, y0 + 3.9), (0.9, y0 + 3.9), (0.9, y0 + 5.0), (-0.1, y0 + 5.0)], DRESS * 1.05, 0.55)
        for u0, u1, h in ((-2.6, -1.2, 0.5), (-1.2, 0.3, 1.2), (0.3, 1.5, 0.8), (1.5, 3.0, 0.2)):
            A.bx(M_, u0, u1, y0 + 6.0, y0 + 6.0 + h, -0.9, 0.5, RUB, "xXzZY")
        for u, s in ((-2.6, -1), (3.0, 1)):
            A.add(M_, [(u, y0 - 2, 0.5), (u, y0 - 2, -0.9), (u, y0 + 6.0, -0.9), (u, y0 + 6.0, 0.5)], RUB, (s, 0, 0))
        A.rect("tela", 2.0, 2.75, y0 + 2.4, y0 + 4.4, (0.62, 0.16, 0.17), 0.56)
    # the paved way between the castle and the barbican
    A.deck("losas", ccw([(-9.4, 24.9), (34.0, 25.1), (34.6, 29.0), (37.5, 31.6), (40.5, 34.0), (32.3, 34.2), (27.6, 33.2), (24.3, 30.2), (-9.4, 29.9)]), -0.1, PAVE)
    A.deck("losas", ccw([(39.3, -8.0), (39.3, 19.2), (43.6, 21.0), (45.8, 23.6), (51.0, 21.0), (50.2, 16.8), (42.6, 12.2), (47.0, -4.0)]), 1.15, PAVE * 0.97)
    for x0, x1, z0, z1, y in ((40.2, 45.6, -4.4, 9.0, 3.9),):                              # the low tiled house against the wall
        A.bx(M_, x0, x1, 0.0, y, z0, z1, RUB, "xXzZ")
        A.up("teja", [(x0 - 0.3, y + 1.5, z0 - 0.3), (x0 - 0.3, y + 1.5, z1 + 0.3), (x1 + 0.4, y, z1 + 0.3), (x1 + 0.4, y, z0 - 0.3)], ROOF)
        for z, n in ((z0, -1), (z1, 1)):
            A.add(M_, [(x0, y, z), (x1, y, z), (x0, y + 1.42, z)], RUB, (0, 0, n))


def town():
    broken(TOWN_S, [7.0, 3.6, 3.4, 3.4, 3.4, 3.6, 4.2, 4.2, 3.4], 2.2, amp=0.2, crenel=True)
    broken([TOWN_N[0], TOWN_N[1], TOWN_N[2], TOWN_N[3], TOWN_N[4], TOWN_N[5]][::-1], [4.6, 3.6, 3.6, 4.4, 6.8, 9.0], 2.4, amp=0.2, crenel=True)
    for (a, b), t in (((TOWN_N[1], TOWN_N[2]), 0.45), ((TOWN_N[2], TOWN_N[3]), 0.6)):       # its square towers
        p = arr(a) + (arr(b) - arr(a)) * t
        ang = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) - 90
        with A.at(ang, *p):
            y = 6.4
            g = low([tuple(p)], 2.0) - 1.0
            A.bx(M_, -2.6, 2.6, g, y, -3.9, 1.0, RUB * 1.01, "xXzZY")
            for k in range(4):
                with A.at(90 * k, 0.0, -1.45):
                    for u in (-1.7, 0.0, 1.7):
                        A.bx(M_, u - 0.5, u + 0.5, y, y + 0.9, 2.0, 2.45, RUB, "xXzZY")


def court():
    P = ccw([(-5.4, 19.2), (-3.4, -15.7), (28.2, -11.1), (36.6, -13.1), (36.6, 19.6), (31.0, 24.9), (31.0, 18.9)])
    A.deck("losas", P, Y_COURT, PAVE)
    A.deck("jardin", ccw([(28.0, -8.6), (36.4, -10.0), (36.4, 18.4), (28.0, 18.4)]), Y_COURT + 0.04, LAWN)
    A.bx("losas", 24.0, 25.4, Y_COURT, Y_COURT + 0.03, -8.0, 18.0, DRESS, "Y")
    A.lat(D_, [(1.15, Y_COURT), (1.15, Y_COURT + 0.85), (0.85, Y_COURT + 0.85), (0.85, Y_COURT)], DRESS, 12, 12.0, 4.0)


def trees():
    C = arr((0.27, 0.36, 0.20))
    r = np.random.default_rng(3)
    for i, (x, z, h, q) in enumerate(((-29.0, 13.5, 6.0, 1.8), (-31.0, 9.0, 7.0, 2.0), (-28.6, 30.4, 3.4, 1.2), (-33.0, -2.0, 8.0, 2.4), (-32.0, -14.0, 8.0, 2.5))):
        y = gy(x, z)
        A.limb("madera", (x, y - 0.4, z), (x, y + h * 0.8, z), 0.18, 0.05, (0.42, 0.34, 0.28), 6)
        for k in range(8):
            t = k / 7
            a, d = r.uniform(0, 6.28), 0.35 * q * (1 - t)
            A.clump(x + d * math.cos(a), y + h * (0.12 + 0.8 * t), z + d * math.sin(a), q * (0.75 * (1 - t) + 0.18), C * r.uniform(0.9, 1.15), 50 * i + k, 5, 1.1)
    for i, (x, z) in enumerate(((2.0, 37.5), (4.6, 38.6), (-1.0, 38.2), (33.5, 39.5), (-27.5, 6.0), (-28.4, 18.6), (-27.8, -6.0))):
        for k in range(3):
            A.clump(x + r.normal(0, 0.8), gy(x, z) + 0.45, z + r.normal(0, 0.6), r.uniform(0.7, 1.1), C * r.uniform(0.95, 1.25), 700 + 9 * i + k, 6, 0.8)


def main():
    palace()
    armoury()
    service()
    gate_tower()
    keep()
    santo_domingo()
    north_wall()
    barbican()
    town()
    court()
    trees()
    A.save(QID, vary=0.08, freq=0.2)


if __name__ == "__main__":
    main()
