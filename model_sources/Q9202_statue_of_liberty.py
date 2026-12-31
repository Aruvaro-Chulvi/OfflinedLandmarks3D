"""
Statue of Liberty (Q9202), Liberty Island, New York — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: "Liberty Enlightening the World", copper statue by Frédéric Auguste Bartholdi (1834–1904) on an
iron frame by Gustave Eiffel (1832–1923) after Eugène Viollet-le-Duc (1814–1879); granite pedestal by Richard
Morris Hunt (1827–1895) on a concrete foundation by Charles P. Stone, inside the 11-pointed star of Fort Wood
(1808–1811). Dedicated 28 October 1886. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 32965412 (the monument, Q9202): the star of Fort Wood (33 points, 96 × 94 m) and its
  building:parts — squares of the lower terrace (39.7 × 40.1 m), the upper terrace (25.2 × 25.5 m), the
  pedestal base (17.9 × 18.9 m), shaft (15.0 × 15.8 m) and balcony (16.4 × 17.3 m). All the squares share one
  centre and one orientation: their faces look 146.9° / 56.9° / 326.9° / 236.9°. The statue faces the
  harbour entrance (south-east): heading 146.9°. The ferry pier and the fort's entrance are behind her (NW).
- HAER NY-138 (Historic American Engineering Record, 2011), sheet 15 (the four elevations at 1:384) and
  sheets 20–21 (south fort and pedestal elevations at 1:128). Levels above the entrance ground level: top of
  the fort 8.69 m, terrace walls 13.17 and 16.21 m, top of the pedestal 41.83 m, bottom of the statue 43.49 m,
  top of the head 77.31 m, bottom of the torch 79.34 m, top of the flame 88.42 m. Every step of the pedestal
  (cornices, disc frieze, loggia, balcony, attic, plinth) measured on sheet 21; the four loggia columns, ten
  discs, eight little gables and the corner posts of the balcony counted there.
- The statue: horizontal extents of the figure measured every 0.6 m on the front (south) and side elevations
  of sheet 15 (silhouettes traced at 10.95 px/m): they give the body sections below (x across, z front/back,
  both from the centre of the pedestal). Arm, head, crown, tablet and torch placed on the same drawings, with
  the NPS/Wikipedia figures: head 5.26 m chin to cranium, 3.05 m ear to ear, eye 0.76 m, nose 1.48 m, mouth
  0.91 m; right arm 12.8 m, 3.66 m thick; tablet 7.19 × 4.14 × 0.61 m; crown with seven rays (~2.7 m) and 25
  windows. Colours: verdigris copper, gilded flame, Stony Creek granite pedestal, grey concrete terraces and
  granite fort walls, from photos (Wikimedia Commons).
- The drapery: a robe lofted from those sections, on which the hems of the mantle, its thrown-back end and the main
  folds are laid as they are drawn on the four elevations of sheet 15 (each stroke acts on the side it was drawn from).
  The face, the hair, the diadem and its seven rays, the sleeves, the hands, the tablet with its keystone corners and
  the raised right heel follow the same sheet and HAER photographs NY-138-3 to 6.

Axes (docs/MODEL_SPEC.md): +Y up, the statue faces +Z (heading 146.9°), +X is her left. Origin on the ground
(the entrance level of the fort) at the centre of the pedestal.

    python model_sources/Q9202_statue_of_liberty.py   -> models/Q9202/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from archkit import op, wall  # noqa: E402
from meshkit import Mesh, cap, fbm, offset, ring_area, sstep  # noqa: E402

CU, GO, GR, FW, CO, PV, DK = "patina", "gilt", "sillares", "mamposteria", "hormigon", "suelo", "glass"
COPPER = np.array((0.56, 0.74, 0.665))
GOLD = (0.88, 0.68, 0.24)
GRAN, GRAN_L, GRAN_D = (0.76, 0.715, 0.65), (0.82, 0.78, 0.715), (0.62, 0.58, 0.525)
CONC, CONC_L, PAVE = (0.76, 0.735, 0.69), (0.82, 0.80, 0.755), (0.66, 0.635, 0.585)
FORT, COPE = (0.70, 0.665, 0.61), (0.77, 0.745, 0.70)
DARK, GRASS = (0.09, 0.09, 0.10), (0.30, 0.38, 0.20)
FOUND = -3.0

# Levels (HAER NY-138, metres above the entrance ground level)
Y_FORT, Y_TER1, Y_TER2, Y_ST = 8.69, 13.17, 16.21, 43.49
H_TER1, H_TER2 = 20.2, 13.0                             # half widths of the two terraces

# Fort Wood, OSM way 32965412 in model x/z (heading 146.9, origin 40.689253, -74.0445321)
STAR = [(-35.33, -18.85), (-35.09, -35.14), (-18.34, -34.23), (-13.99, -44.41), (-13.23, -46.09), (-12.83, -46.98),
        (-12.58, -47.53), (-4.33, -39.27), (-1.19, -39.38), (1.5, -39.41), (9.36, -48.05), (9.78, -47.06),
        (16.18, -34.64), (32.93, -34.35), (32.73, -29.59), (32.63, -21.84), (32.57, -18.07), (45.32, -12.51),
        (34.67, -0.98), (46.62, 9.96), (32.95, 17.25), (33.25, 36.97), (19.38, 34.08), (18.16, 33.79), (17.52, 33.64),
        (16.0, 35.18), (-0.6, 52.2), (-19.15, 33.3), (-35.49, 36.27), (-35.51, 16.94), (-49.18, 10.19),
        (-37.78, -0.65), (-49.21, -12.77)]


# Sections of the robe: y above the foot of the statue, x right/left (her right is -x), z back/front
BODY = [(-0.1, -5.0, 5.75, -4.3, 5.3), (0.8, -4.75, 5.45, -4.2, 5.0), (2.0, -4.6, 5.3, -4.2, 4.85), (3.2, -4.45, 5.25, -4.1, 4.8),
        (4.6, -4.35, 5.25, -3.75, 4.85), (6.0, -4.35, 5.35, -3.5, 5.0), (7.6, -4.3, 5.5, -3.25, 5.3), (9.2, -4.05, 5.65, -3.1, 5.5),
        (11.0, -3.75, 5.65, -3.15, 5.6), (13.0, -3.85, 5.55, -3.25, 5.65), (15.0, -4.15, 5.35, -3.2, 5.65), (17.0, -3.85, 5.15, -3.2, 5.6),
        (19.0, -3.95, 5.0, -3.35, 5.45), (21.0, -3.85, 4.8, -3.55, 5.3), (23.0, -3.8, 4.55, -3.3, 4.95), (24.6, -4.0, 4.3, -2.8, 4.6),
        (25.8, -4.0, 4.0, -2.45, 4.15), (26.6, -3.85, 3.65, -2.05, 3.7), (27.2, -3.5, 3.2, -1.65, 3.2), (27.7, -2.6, 2.5, -1.15, 2.75),
        (28.05, -1.5, 1.95, -0.65, 2.35), (28.35, -0.75, 1.65, -0.3, 2.1)]

# The drawing, read in metres on each elevation of sheet 15 (h across the sheet from the axis, y): S front, N back, E her
# right, W her left. h is model x on S and N, model z on E and W.
VIEW = {"S": (0, 1, 0), "N": (0, -1, 0), "E": (-1, 0, 2), "W": (1, 0, 2)}     # outward x, z; axis of h
HEM = {"S": [(-4.8, 3.0), (-2.9, 2.8), (-1.3, 4.2), (0.6, 5.0), (2.6, 6.5), (2.75, 8.3), (5.4, 9.9), (6.3, 9.7)],
       "E": [(-5.0, 3.8), (-3.5, 2.2), (-1.5, 1.8), (0.5, 2.2), (4.0, 4.0), (5.6, 4.7)],
       "N": [(-4.7, 4.2), (-3.5, 3.6), (-1.9, 2.4), (0.3, 3.8), (1.9, 5.0), (3.75, 2.9), (4.2, 4.4), (5.8, 4.9)],
       "W": [(-4.6, 3.4), (-3.3, 2.9), (-1.05, 4.3), (-1.0, 5.7), (0.8, 4.1), (2.5, 6.0), (4.7, 9.5), (6.0, 8.0)]}
TOP = {"S": [(-4.6, 21.0), (-3.6, 21.9), (2.3, 27.5), (3.0, 40.0)], "E": [(-3.5, 40.0), (-2.2, 27.0), (-1.5, 23.0), (-0.3, 20.5), (2.0, 20.7), (4.0, 23.0), (5.2, 26.0)],
       "N": [(-4.6, 21.3), (0.4, 28.0), (1.2, 40.0)], "W": [(-5, 40.0), (6, 40.0)]}
# pieces lying over the mantle: (view, outline, thickness)
OVER = [("S", [(2.0, 25.5), (1.95, 18.0), (1.6, 7.4), (2.75, 8.3), (5.4, 9.9), (7.0, 10.2), (7.0, 25.5)], 0.30),
        ("N", [(1.0, 28.5), (2.6, 27.3), (1.75, 17.0), (1.75, 11.6), (-1.35, 13.0), (-1.1, 19.0), (-0.2, 25.0)], 0.34),
        ("N", [(1.75, 17.0), (4.0, 17.0), (6.5, 14.0), (6.5, 9.6), (4.0, 8.9), (2.6, 9.5), (0.9, 10.5)], 0.22),
        ("W", [(2.6, 19.0), (2.7, 12.9), (0.5, 11.0), (-0.6, 9.6), (-0.9, 19.0)], 0.30),
        ("W", [(-1.0, 16.0), (-1.0, 8.3), (-3.3, 7.0), (-4.5, 9.5), (-4.5, 16.0)], 0.26)]
# folds: (view, height, half width, stroke)
FOLD = [("S", .34, .42, [(2.2, 27.2), (-0.5, 24.7), (-3.3, 22.2), (-4.2, 20.4)]), ("S", .36, .44, [(2.3, 26.8), (0.0, 23.4), (-2.4, 20.5), (-4.4, 18.8)]),
        ("S", .28, .36, [(2.3, 26.5), (0.3, 22.5), (-1.5, 19.5), (-4.0, 17.0)]), ("S", .32, .42, [(2.4, 26.0), (1.0, 22.0), (-1.0, 18.0), (-4.3, 15.3)]),
        ("S", .22, .36, [(2.2, 24.5), (1.0, 19.0), (-1.0, 14.6), (-3.8, 12.7)]), ("S", .20, .34, [(1.5, 20.0), (0.4, 16.0), (-1.0, 12.4), (-3.7, 10.9)]),
        ("S", .30, .42, [(1.8, 15.0), (0.2, 12.0), (-1.6, 9.9), (-4.3, 9.2)]), ("S", .24, .36, [(0.5, 12.5), (-0.6, 8.5), (-2.0, 5.6), (-4.2, 4.0)]),
        ("S", .20, .34, [(0.0, 10.5), (-1.6, 7.6), (-4.3, 6.4)]), ("S", .16, .30, [(1.0, 12.5), (0.6, 8.5), (-0.6, 5.4)]), ("S", .2, .32, [(1.5, 13.5), (1.4, 9.0), (1.2, 6.2)]),
        ("S", .22, .34, [(-1.2, 5.0), (-2.8, 3.8), (-4.6, 3.6)]), ("S", .22, .34, [(3.1, 24.0), (3.1, 14.0), (3.0, 9.2)]), ("S", .22, .36, [(4.1, 23.0), (4.6, 16.0), (4.8, 10.2)]),
        ("S", .16, .24, [(-0.2, 27.3), (-1.3, 25.0), (-2.0, 23.8)]), ("S", .16, .24, [(-1.6, 27.8), (-2.5, 25.0), (-3.2, 22.8)]), ("S", .15, .24, [(-0.9, 27.7), (-1.9, 24.8), (-2.6, 23.2)]),
        ("S", .15, .24, [(0.7, 27.4), (0.0, 26.0), (-0.6, 25.0)]), ("S", .16, .22, [(-1.6, 28.0), (0.5, 27.35), (2.2, 27.8)]),
        ("E", .36, .44, [(-2.3, 26.0), (-1.7, 22.0), (0.0, 19.8), (2.5, 19.7), (5.0, 22.8)]), ("E", .36, .46, [(-3.0, 24.0), (-2.0, 20.5), (-0.3, 18.5), (2.6, 18.5), (5.4, 21.5)]),
        ("E", .30, .42, [(-2.6, 20.0), (-1.0, 16.8), (1.3, 15.2), (3.5, 16.5), (5.6, 20.0)]), ("E", .24, .38, [(-2.2, 17.0), (-0.5, 12.6), (0.3, 11.2), (2.3, 13.0), (5.2, 17.5)]),
        ("E", .22, .36, [(-1.8, 14.0), (0.0, 13.6), (2.5, 14.8), (5.0, 18.6)]), ("E", .34, .42, [(-3.0, 9.4), (-1.0, 9.1), (1.5, 9.1), (3.3, 9.5), (5.5, 11.2)]),
        ("E", .20, .36, [(-3.2, 7.4), (-1.0, 7.0), (2.0, 8.0), (4.5, 10.0)]), ("E", .26, .38, [(-3.7, 5.0), (-1.0, 4.6), (1.5, 5.8), (4.5, 8.8)]),
        ("E", .28, .38, [(-4.2, 4.0), (-2.5, 2.9), (-0.5, 2.6), (2.0, 4.2), (4.5, 8.0)]), ("E", .15, .24, [(-1.0, 25.0), (0.0, 23.0), (0.6, 21.0)]), ("E", .15, .24, [(1.5, 24.4), (1.8, 22.6), (2.0, 21.2)]),
        ("N", .34, .42, [(1.6, 27.5), (-1.5, 23.7), (-4.4, 19.6)]), ("N", .32, .42, [(0.5, 25.5), (-1.6, 21.0), (-3.6, 18.4), (-4.6, 18.6)]), ("N", .28, .40, [(-1.0, 21.0), (-2.8, 17.6), (-4.6, 15.4)]),
        ("N", .24, .34, [(0.9, 26.0), (0.6, 20.0), (0.5, 12.6)]), ("N", .26, .34, [(-0.2, 24.0), (-0.7, 18.0), (-0.9, 13.0)]), ("N", .22, .34, [(1.5, 24.0), (1.4, 18.0), (1.4, 11.8)]),
        ("N", .26, .36, [(3.0, 17.0), (3.0, 12.0), (3.1, 9.2)]), ("N", .24, .36, [(4.1, 16.5), (4.4, 11.0), (4.5, 9.0)]), ("N", .22, .32, [(2.1, 16.0), (2.0, 11.5), (2.0, 9.8)]),
        ("N", .30, .40, [(-1.3, 12.6), (-2.0, 9.7), (-4.4, 9.2)]), ("N", .24, .38, [(-0.8, 9.0), (-2.6, 7.0), (-4.8, 6.6)]), ("N", .24, .36, [(-0.4, 8.0), (-1.9, 5.2), (-4.6, 5.0)]), ("N", .26, .36, [(0.0, 5.6), (-1.8, 3.4), (-4.7, 4.2)]),
        ("N", .28, .36, [(0.8, 9.6), (0.9, 7.0), (0.8, 4.8)]), ("N", .28, .36, [(2.2, 9.0), (2.3, 6.8), (2.6, 4.6)]), ("N", .24, .34, [(3.5, 8.8), (3.7, 5.6), (3.8, 3.4)]),
        ("W", .24, .36, [(4.6, 26.0), (5.2, 20.0), (5.3, 9.0)]), ("W", .24, .36, [(3.6, 25.0), (3.7, 17.0), (3.5, 8.8)]), ("W", .26, .36, [(2.2, 18.0), (2.3, 13.2)]), ("W", .26, .36, [(1.0, 18.0), (0.9, 11.8)]),
        ("W", .22, .34, [(-0.2, 18.0), (-0.3, 10.2)]), ("W", .24, .36, [(-1.6, 16.0), (-1.6, 8.6)]), ("W", .24, .36, [(-2.8, 16.0), (-3.0, 7.6)]), ("W", .26, .34, [(1.6, 11.8), (1.6, 5.4)]), ("W", .26, .34, [(0.3, 10.4), (0.2, 4.8)]),
        ("W", .22, .32, [(-1.9, 7.8), (-2.2, 3.9)]), ("W", .22, .34, [(1.5, 27.0), (3.8, 23.6), (5.4, 18.0)]), ("W", .22, .34, [(0.2, 27.0), (-2.8, 24.2)])]
SWELL = [("S", -1.6, 24.8, 1.15, .30), ("S", 1.7, 24.6, 1.2, .28), ("S", -2.3, 10.6, 1.9, .35), ("E", 3.6, 11.0, 2.2, .30), ("N", -2.6, 14.0, 1.9, .30), ("N", 1.4, 14.2, 1.9, .22)]


def poly_dist(P, h, y):
    d = np.full(h.shape, 1e9)
    for (a, b), (c, e) in zip(P, P[1:]):
        L = (c - a) ** 2 + (e - b) ** 2
        t = np.clip(((h - a) * (c - a) + (y - b) * (e - b)) / L, 0, 1)
        d = np.minimum(d, np.hypot(h - a - t * (c - a), y - b - t * (e - b)))
    return d


def in_poly(P, h, y):
    c = np.zeros(h.shape, bool)
    for i in range(len(P)):
        (a, b), (d, e) = P[i - 1], P[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            c ^= ((e > y) != (b > y)) & (h < (a - d) * (y - e) / ((b - e) if b != e else 1e-9) + d)
    return c


def robe(N=116, dy=0.33):
    T = np.array(BODY)
    ys = np.linspace(T[0, 0], T[-1, 0], int((T[-1, 0] - T[0, 0]) / dy) + 1)
    cols = [np.interp(ys, T[:, 0], T[:, k]) for k in range(1, 5)]
    cols = [np.concatenate([c[:1], np.convolve(c, [0.25, 0.5, 0.25], "valid"), c[-1:]]) for c in cols]
    t = np.linspace(0, 2 * math.pi, N, endpoint=False)
    S = lambda u, p: np.sign(u) * np.abs(u) ** (2 / p)
    xl, xr, zb, zf = (c[:, None] for c in cols)
    X = (xl + xr) / 2 + (xr - xl) / 2 * S(np.sin(t), 2.35)[None]
    Z = (zb + zf) / 2 + (zf - zb) / 2 * S(np.cos(t), 2.35)[None]
    Y = np.repeat(ys[:, None], N, 1)
    tx, tz = np.roll(X, -1, 1) - np.roll(X, 1, 1), np.roll(Z, -1, 1) - np.roll(Z, 1, 1)
    nx, nz = -tz, tx
    ln = np.hypot(nx, nz) + 1e-9
    nx, nz = nx / ln, nz / ln
    W = {v: np.maximum(nx * a + nz * b, 0) ** 3 for v, (a, b, _) in VIEW.items()}
    tot = sum(W.values())
    H = {v: X if k == 0 else Z for v, (_, _, k) in VIEW.items()}
    hem = sum(W[v] * np.interp(H[v], *zip(*HEM[v])) for v in VIEW) / tot
    top = sum(W[v] * np.minimum(np.interp(H[v], *zip(*TOP[v])), 31.0) for v in VIEW) / tot
    D = 0.0
    for v, a, w, P in FOLD:                                            # a crest with a hollow on each side
        d = poly_dist(P, H[v], Y) / w
        D = D + W[v] ** 0.6 * a * (1.30 * np.exp(-d ** 2) - 0.42 * np.exp(-(d / 2.1) ** 2))
    for v, h, y, r, a in SWELL:
        D = D + W[v] * a * np.exp(-((H[v] - h) ** 2 + (Y - y) ** 2) / r ** 2)
    for v, P, a in OVER:
        d = poly_dist(P + P[:1], H[v], Y) * np.where(in_poly(P, H[v], Y), 1, -1)
        D = D + a * sstep(-0.10, 0.14, d) * sstep(0.25, 0.6, W[v])
    low, high = sstep(hem + 0.12, hem - 0.12, Y), sstep(top - 0.12, top + 0.12, Y)
    q = fbm(np.stack([X.ravel(), Y.ravel() * 0.4, Z.ravel()], 1), 0.45, 11, 2).reshape(X.shape)
    arc = np.arctan2(X - 0.6, Z - 0.8)
    fine = (np.abs(np.sin(arc * 14.5 + 2.6 * q + 0.10 * Y)) - 0.6)                 # the close folds of the tunic
    D = D * (1 - 0.8 * low) + low * (fine * 0.40 - 0.30 + 0.25 * sstep(2.2, 0.0, Y)) + high * (fine * 0.16 - 0.24)
    D = D * sstep(28.4, 27.6, Y)
    X, Z = X + nx * D, Z + nz * D
    V = np.stack([X, Y, Z], 2).reshape(-1, 3)
    n = len(ys)
    F = []
    for i in range(n - 1):
        for j in range(N):
            k = (j + 1) % N
            a, b = i * N + j, i * N + k
            F += [(a, b, b + N), (a, b + N, a + N)]
    lap = D - (np.roll(D, 2, 1) + np.roll(D, -2, 1)) / 2                 # darker in the hollows, bright on the crests
    s = 0.95 + np.clip(lap * 0.75, -0.30, 0.16) - 0.14 * low
    C = np.clip(COPPER[None, None] * s[:, :, None], 0, 1).reshape(-1, 3)
    st = fbm(V, (0.5, 0.05, 0.5), 5, 3)
    C = np.clip(C * (0.90 + 0.20 * st[:, None]), 0, 1)
    cu(Mesh(V, F, C))


def cu(m):
    m.v = m.v + np.array([0, Y_ST, 0])
    mesh(CU, m)


def tone(k):
    return tuple(np.clip(COPPER * k, 0, 1))


def tube(P, R, k=0.95, seg=12, ends=True, flat_=1.0, folds=None):
    """A round limb through the points P with the radii R."""
    P = [np.array(p, float) for p in P]
    V, C = [], []
    ref = None
    for i, p in enumerate(P):
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        d = d / np.linalg.norm(d)
        a = np.cross(d, (0, 0, 1)) if abs(d[2]) < 0.9 else np.cross(d, (1, 0, 0))
        if ref is not None:
            a = ref - d * np.dot(ref, d)
        a = a / np.linalg.norm(a); ref = a
        b = np.cross(d, a)
        for j in range(seg):
            t = 2 * math.pi * j / seg
            r = R[i] * (1 + (folds[1] * math.sin(folds[0] * t + i) if folds else 0))
            V.append(p + a * math.cos(t) * r + b * math.sin(t) * r * flat_)
            C.append(tone(k * (1 + (0.8 * folds[1] * math.sin(folds[0] * t + i) if folds else 0))))
    F = []
    for i in range(len(P) - 1):
        for j in range(seg):
            q = (j + 1) % seg
            F += [(i * seg + j, i * seg + q, (i + 1) * seg + q), (i * seg + j, (i + 1) * seg + q, (i + 1) * seg + j)]
    if ends:
        n = (len(P) - 1) * seg
        F += [(0, j + 1, j) for j in range(1, seg - 1)] + [(n, n + j, n + j + 1) for j in range(1, seg - 1)]
    cu(Mesh(V, F, C))


def ball(c, r, k=0.95, seg=14, rows=8, R=None):
    V, F = [], []
    for i in range(rows + 1):
        a = math.pi * i / rows
        for j in range(seg):
            t = 2 * math.pi * j / seg
            V.append((r[0] * math.sin(a) * math.sin(t), -r[1] * math.cos(a), r[2] * math.sin(a) * math.cos(t)))
    for i in range(rows):
        for j in range(seg):
            q = (j + 1) % seg
            F += [(i * seg + j, i * seg + q, (i + 1) * seg + q), (i * seg + j, (i + 1) * seg + q, (i + 1) * seg + j)]
    V = np.array(V)
    if R is not None:
        V = V @ np.array(R)
    cu(Mesh(V + np.array(c), F, tone(k)))


HX, HZ = 0.5, 1.15


def head():
    # the face and skull: rings with the profile of the west elevation and the features on top
    prof = [(27.75, 1.75, 1.45, 1.75), (28.15, 1.08, 1.0, 1.3), (28.4, 0.94, 0.86, 1.2), (28.75, 0.94, 1.0, 1.25), (28.95, 0.80, 1.45, 1.3), (29.2, 0.95, 1.62, 1.35), (29.45, 1.14, 1.62, 1.4), (29.62, 1.19, 1.56, 1.4),
            (29.78, 1.23, 1.63, 1.4), (29.92, 1.26, 1.62, 1.4), (30.1, 1.29, 1.60, 1.4), (30.3, 1.33, 1.62, 1.4), (30.5, 1.36, 1.64, 1.4), (30.75, 1.38, 1.65, 1.4), (31.0, 1.40, 1.63, 1.4),
            (31.2, 1.41, 1.66, 1.4), (31.45, 1.42, 1.74, 1.4), (31.8, 1.42, 1.74, 1.4), (32.3, 1.38, 1.66, 1.4), (32.8, 1.2, 1.5, 1.3)]
    ang = np.radians([-180, -140, -110, -90, -75, -62, -50, -40, -31, -23, -16, -10, -5, 0, 5, 10, 16, 23, 31, 40, 50, 62, 75, 90, 110, 140])
    G = lambda u, y, u0, y0, su, sy: math.exp(-((u - u0) / su) ** 2 - ((y - y0) / sy) ** 2)
    V, C, n = [], [], len(ang)
    for y, rx, rf, rb in prof:
        for a in ang:
            s, c = math.sin(a), math.cos(a)
            x, z = rx * s, (rf if c > 0 else rb) * c
            k = 0.98
            if c > 0 and y > 28.8:
                u = x
                nose = math.exp(-(u / (0.13 + 0.10 * max(0, min(1, (31.3 - y) / 1.1)))) ** 2) * max(0.0, min(1, (31.7 - y) / 1.5)) * (0.52 if y > 30.05 else 0.0)
                z += nose + 0.13 * G(u, y, 0, 29.80, 0.40, 0.17) + 0.10 * G(u, y, 0, 29.15, 0.45, 0.22)
                e = G(abs(u), y, 0.62, 31.08, 0.33, 0.24)
                z += -0.36 * e + 0.10 * G(abs(u), y, 0.75, 30.45, 0.4, 0.4) + 0.12 * G(abs(u), y, 0.6, 31.48, 0.55, 0.16)
                k -= 0.38 * e + 0.25 * G(u, y, 0, 29.80, 0.42, 0.10) + 0.12 * G(abs(u), y, 0.25, 30.1, 0.15, 0.12)
            V.append((HX + x, y, HZ + z)); C.append(tone(k))
    F = []
    for i in range(len(prof) - 1):
        for j in range(n):
            q = (j + 1) % n
            F += [(i * n + j, i * n + q, (i + 1) * n + q), (i * n + j, (i + 1) * n + q, (i + 1) * n + j)]
    cu(Mesh(V, F, C))
    # hair: the skull behind the face, waves parted over the brow, the knot and two locks on the shoulders
    ball((HX, 31.75, HZ - 0.45), (1.72, 1.95, 1.72), 0.86, 20, 12)
    for s in (-1, 1):
        tube([(HX - s * 0.06, 32.42, HZ + 1.55), (HX + s * 0.5, 32.32, HZ + 1.48), (HX + s * 1.02, 32.05, HZ + 1.12), (HX + s * 1.38, 31.6, HZ + 0.55), (HX + s * 1.48, 31.05, HZ - 0.1), (HX + s * 1.35, 30.5, HZ - 0.9)],
             [0.30, 0.36, 0.40, 0.42, 0.42, 0.36], 0.90, 12, folds=(6, 0.09))
        tube([(HX + s * 1.35, 30.6, HZ - 0.6), (HX + s * 1.62, 29.4, HZ - 0.75), (HX + s * 1.80, 28.3, HZ - 0.8), (HX + s * 1.95, 27.4, HZ - 0.6)], [0.32, 0.32, 0.27, 0.14], 0.88, 9, folds=(3, 0.10))
        ball((HX + s * 1.36, 30.75, HZ + 0.15), (0.16, 0.36, 0.24), 0.92, 8, 5)
    tube([(HX, 31.3, HZ - 1.7), (HX, 30.6, HZ - 2.25), (HX, 29.7, HZ - 2.05), (HX, 29.2, HZ - 1.5)], [0.95, 1.12, 0.92, 0.5], 0.86, 14, folds=(7, 0.06))


def crown():
    """The diadem, tilted up over the brow, with its 25 windows and seven rays."""
    tilt = math.radians(17)
    cx, cy, cz = HX, 32.25, HZ - 0.12

    def P(a, r, h):
        x, y, z = r * math.sin(a), h, r * math.cos(a)
        return (cx + x, cy + y * math.cos(tilt) + z * math.sin(tilt), cz + z * math.cos(tilt) - y * math.sin(tilt))
    A = np.radians(np.linspace(-112, 112, 33))
    prof = [(1.72, -0.15), (1.98, -0.12), (2.0, 0.10), (2.08, 0.12), (2.26, 0.78), (2.36, 0.82), (2.36, 1.02), (2.12, 1.06), (1.7, 0.95), (1.2, 1.0)]
    V, C, F = [], [], []
    for a in A:
        w = math.cos(min(abs(a), 1.95) * 0.62)                          # lower towards the ears
        for r, h in prof:
            V.append(P(a, r, h * (0.45 + 0.55 * w))); C.append(tone(1.0))
    m = len(prof)
    for i in range(len(A) - 1):
        for j in range(m - 1):
            q = i * m + j
            F += [(q, q + m, q + m + 1), (q, q + m + 1, q + 1)]
    cu(Mesh(V, F, C))
    for i in range(25):
        a = math.radians(-84 + 7 * i)
        w = 0.45 + 0.55 * math.cos(abs(a) * 0.62)
        d = math.radians(2.3)
        o = np.array([0, Y_ST, 0])
        q = [np.array(P(a + s * d, r, h * w)) + o for s, r, h in ((-1, 2.13, 0.17), (1, 2.13, 0.17), (1, 2.27, 0.68), (-1, 2.27, 0.68))]
        add(DK, q, DARK, (math.sin(a), 0.0, math.cos(a)))
    for i in range(7):
        a = math.radians(-81 + 27 * i)
        w = 0.45 + 0.55 * math.cos(abs(a) * 0.62)
        b, e = np.array(P(a, 2.2, 0.92 * w)), np.array(P(a, 5.0, 1.55 * w))
        d = (e - b) / np.linalg.norm(e - b)
        s = np.cross(d, (0, 1, 0)); s /= np.linalg.norm(s)
        u = np.cross(s, d)
        R = [b + s * 0.30, b + u * 0.24, b - s * 0.30, b - u * 0.24]
        cu(Mesh(R + [e], [(j, (j + 1) % 4, 4) for j in range(4)] + [((j + 1) % 4, j, 4) for j in range(0)], tone(1.02)))


def right_arm():
    arm = [(-3.3, 26.5, 1.9), (-3.75, 28.5, 2.75), (-3.95, 30.5, 3.35), (-4.1, 32.2, 3.85), (-4.2, 34.0, 4.35), (-4.35, 35.8, 4.9), (-4.45, 37.1, 5.35), (-4.5, 37.9, 5.6)]
    tube(arm, [1.05, 1.02, 0.98, 0.98, 0.92, 0.78, 0.64, 0.72], 0.98, 16)
    # the gathered sleeve: rings that dip in front of the arm, hanging in swags
    rows = [(24.3, -3.55, 1.5, 0.75, 1.35, 0.0), (25.0, -3.6, 1.55, 1.15, 1.75, 0.15), (25.9, -3.55, 1.75, 1.30, 2.0, 0.35), (26.7, -3.7, 1.95, 1.55, 2.15, 0.55), (27.5, -3.8, 2.2, 1.65, 2.15, 0.75),
            (28.2, -3.85, 2.45, 1.75, 2.1, 0.95), (28.9, -3.85, 2.65, 1.78, 2.0, 1.15), (29.5, -3.85, 2.8, 1.72, 1.85, 1.35), (30.0, -3.85, 2.95, 1.6, 1.7, 1.6), (30.35, -3.88, 3.05, 1.45, 1.5, 1.8), (30.4, -3.92, 3.1, 1.2, 1.2, 1.8), (30.0, -3.95, 3.15, 1.02, 1.02, 1.7)]
    N, V, C, F = 30, [], [], []
    y0 = [r[0] for r in rows]
    fine = np.linspace(0, len(rows) - 1, 30)
    R = np.array([[np.interp(f, range(len(rows)), [r[k] for r in rows]) for k in range(6)] for f in fine])
    for i, (y, x, z, rx, rz, dip) in enumerate(R):
        for j in range(N):
            t = 2 * math.pi * j / N
            s, c = math.sin(t), math.cos(t)
            q = math.sin(fine[i] * 3.3 + 1.6 * math.sin(2 * t + 0.6) + 0.9 * math.sin(3 * t + 0.3 * fine[i])) * (0.55 + 0.45 * math.cos(t - 0.4))
            k = 1 + (0.085 * q if i < 26 else 0)
            V.append((x + rx * s * k, y - dip * c - 0.25 * abs(s) * dip, z + rz * c * k)); C.append(tone(0.93 + 0.13 * q))
    for i in range(len(R) - 1):
        for j in range(N):
            g = (j + 1) % N
            F += [(i * N + j, i * N + g, (i + 1) * N + g), (i * N + j, (i + 1) * N + g, (i + 1) * N + j)]
    F += [(0, j + 1, j) for j in range(1, N - 1)]
    cu(Mesh(V, F, C))
    # the hand round the shaft of the torch
    TXx, TZz = TX, TZ
    ball((TXx + 0.05, 38.6, TZz - 0.62), (0.80, 1.25, 0.55), 0.97, 12, 8)
    for i in range(4):
        y = 39.35 - 0.52 * i
        r = 0.98 - 0.02 * i
        pts = [(TXx + r * math.sin(a), y + 0.12 * math.sin(a), TZz + r * math.cos(a)) for a in np.radians([-150, -105, -60, -15, 25])]
        tube(pts, [0.27, 0.27, 0.26, 0.24, 0.18], 0.98, 7)
    tube([(TXx + 0.75, 38.0, TZz - 0.6), (TXx + 0.98, 38.9, TZz - 0.1), (TXx + 0.80, 39.7, TZz + 0.5)], [0.32, 0.29, 0.19], 0.98, 7)


TX, TZ = -4.75, 6.42                                                   # axis of the torch


def torch():
    o = Y_ST
    lat(CU, [(0.0, o + 35.85), (0.30, o + 35.95), (0.42, o + 36.25), (0.62, o + 36.45), (0.80, o + 37.05), (0.72, o + 37.15), (0.66, o + 37.4), (0.70, o + 39.9), (0.86, o + 40.0), (0.86, o + 40.25),
             (0.72, o + 40.35), (0.80, o + 40.7), (1.15, o + 41.05), (1.62, o + 41.25), (1.62, o + 41.40), (1.55, o + 41.42)], tone(1.0), 18, TX, TZ)
    lat(CU, [(1.72, o + 41.35), (1.78, o + 42.15), (1.90, o + 42.2), (1.90, o + 42.32), (1.66, o + 42.32), (1.60, o + 41.45), (0.0, o + 41.45)], tone(1.02), 20, TX, TZ)
    for i in range(16):                                                # openings of the gallery
        with at(22.5 * i, TX, TZ):
            rect(DK, -0.15, 0.15, o + 41.52, o + 42.02, DARK, 1.79)
    lat(CU, [(0.80, o + 41.45), (0.70, o + 41.9), (0.95, o + 42.3), (1.05, o + 42.5), (0.0, o + 42.5)], tone(0.98), 14, TX, TZ)
    prof = [(0.55, 42.45), (0.95, 42.6), (1.12, 42.95), (1.10, 43.35), (0.88, 43.8), (0.58, 44.2), (0.28, 44.6), (0.0, 44.93)]
    N, V, C, F = 14, [], [], []
    for r, y in prof:
        k = (y - 42.45) / 2.48
        for j in range(N):
            t = 2 * math.pi * j / N
            q = r * (1 + 0.16 * math.sin(4 * t + 5 * k) * min(1, 2 * k))
            V.append((TX + q * math.sin(t) + 0.35 * math.sin(3 * k) * k, o + y + 0.22 * math.sin(4 * t + 5 * k) * k * (1 - k), TZ + q * math.cos(t) - 0.75 * k ** 2)); C.append(np.array(GOLD) * (0.86 + 0.2 * k))
    for i in range(len(prof) - 1):
        for j in range(N):
            g = (j + 1) % N
            F += [(i * N + j, i * N + g, (i + 1) * N + g), (i * N + j, (i + 1) * N + g, (i + 1) * N + j)]
    mesh(GO, Mesh(V, F, C))


def tablet_and_left_arm():
    # corners read on the south and west elevations
    A, B = np.array((6.9, 24.5, -0.4)), np.array((9.55, 22.8, 2.2))
    U = np.array((3.65, 6.1, 0.5)); U = U / np.linalg.norm(U)
    W = B - A; W = W - U * np.dot(W, U); W = W / np.linalg.norm(W)
    n = np.cross(W, U)
    c0 = (A + B) / 2 - U * 3.6
    P = lambda u, v, w: c0 + W * u + U * v + n * w
    hw, hh = 2.07, 3.6
    ring = [(-hw, -hh), (hw, -hh), (hw, hh - 0.75), (hw - 0.28, hh - 0.75), (hw - 0.28, hh - 0.38), (hw, hh - 0.38), (hw, hh), (-hw, hh), (-hw, hh - 0.38), (-hw + 0.28, hh - 0.38), (-hw + 0.28, hh - 0.75), (-hw, hh - 0.75)]
    o = np.array((0, Y_ST, 0))
    for w, s in ((0.3, 1), (-0.3, -1)):
        for q in ([(-hw, -hh), (hw, -hh), (hw, hh - 0.75), (-hw, hh - 0.75)], [(-hw + 0.28, hh - 0.75), (hw - 0.28, hh - 0.75), (hw - 0.28, hh - 0.38), (-hw + 0.28, hh - 0.38)], [(-hw, hh - 0.38), (hw, hh - 0.38), (hw, hh), (-hw, hh)]):
            add(CU, [P(u, v, w) + o for u, v in q], tone(1.0), n * s)
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        m = W * (d - b) - U * (c - a)
        add(CU, [P(a, b, -0.3) + o, P(c, d, -0.3) + o, P(c, d, 0.3) + o, P(a, b, 0.3) + o], tone(0.92), m)
    # JULY IV MDCCLXXVI
    for v, h, marks in ((1.9, 0.62, (-0.75, -0.25, 0.25, 0.75)), (0.75, 0.62, (-0.28, 0.12, 0.36)), (-0.45, 0.62, (-1.55, -1.15, -0.78, -0.42, -0.06, 0.30, 0.66, 1.02, 1.36))):
        for u in marks:
            add(CU, [P(x, y, 0.33) + o for x, y in ((u - 0.10, v), (u + 0.10, v), (u + 0.10, v + h), (u - 0.10, v + h))], tone(0.55), n)
    edge = lambda y: P(hw, (y - c0[1]) / U[1] - 0, 0)
    e = P(hw, 0.0, 0.0)
    # forearm, palm behind the tablet and the fingers over its outer edge
    tube([(4.9, 21.0, -2.0), (5.7, 20.0, -1.6), (6.6, 19.6, -0.6), tuple(P(hw - 0.9, -0.55, -0.85))], [1.0, 0.98, 0.80, 0.62], 0.97, 12)
    ball(P(hw - 0.35, -0.35, -0.62), (0.75, 0.95, 0.42), 0.97, 10, 7, R=[W, U, n])
    for i in range(4):
        v = 0.45 - 0.46 * i
        tube([P(hw - 0.35, v, -0.62), P(hw + 0.30, v + 0.05, -0.35), P(hw + 0.36, v + 0.08, 0.25), P(hw - 0.15, v + 0.05, 0.55), P(hw - 0.75, v - 0.02, 0.48)], [0.25, 0.25, 0.24, 0.22, 0.16], 0.98, 7)
    tube([P(hw - 0.6, 0.4, -0.7), P(hw - 0.5, 1.1, -0.55), P(hw - 0.62, 1.55, -0.45)], [0.28, 0.26, 0.17], 0.98, 7)
    # the wide sleeve hanging from the elbow
    N, V, C, F = 22, [], [], []
    rows = [(16.1, 4.75, -1.7, 0.55, 0.9), (16.8, 4.95, -1.8, 1.05, 1.45), (17.8, 5.1, -1.9, 1.4, 1.8), (18.8, 5.15, -1.95, 1.6, 1.9), (19.8, 5.1, -1.95, 1.7, 1.95), (20.8, 4.95, -1.8, 1.65, 1.95), (21.8, 4.6, -1.5, 1.5, 1.9),
            (22.8, 4.1, -1.1, 1.25, 1.8), (24.0, 3.5, -0.6, 0.9, 1.6), (25.2, 3.0, -0.2, 0.5, 1.2)]
    f2 = np.linspace(0, len(rows) - 1, 24)
    for i, f in enumerate(f2):
        y, x, z, rx, rz = (np.interp(f, range(len(rows)), [r[k] for r in rows]) for k in range(5))
        for j in range(N):
            t = 2 * math.pi * j / N
            q = math.sin(f * 3.1 + 2.4 * math.cos(t - 0.9) + 1.0 * math.sin(2 * t + 0.4 * f)) * (0.7 + 0.3 * math.sin(3 * t + f))
            k = 1 + 0.075 * q
            V.append((x + rx * math.sin(t) * k, y - 0.35 * math.cos(t - 1.2), z + rz * math.cos(t) * k)); C.append(tone(0.92 + 0.12 * q))
    for i in range(len(f2) - 1):
        for j in range(N):
            g = (j + 1) % N
            F += [(i * N + j, i * N + g, (i + 1) * N + g), (i * N + j, (i + 1) * N + g, (i + 1) * N + j)]
    F += [(0, j + 1, j) for j in range(1, N - 1)]
    cu(Mesh(V, F, C))


def feet():
    # her right foot, the heel raised behind, on its sandal
    tube([(-4.0, 0.45, -1.4), (-4.35, 0.75, -2.6), (-4.65, 1.6, -3.7), (-4.75, 2.5, -4.5), (-4.65, 3.1, -4.6), (-4.5, 3.4, -4.3)], [0.45, 0.72, 0.80, 0.72, 0.5, 0.1], 0.94, 10)
    S = [(-3.0, 0.08, -1.0), (-4.9, 0.08, -1.0), (-5.35, 1.0, -3.6), (-5.6, 3.0, -5.7), (-4.4, 3.0, -5.7), (-3.7, 1.0, -3.6)]
    o = np.array((0, Y_ST, 0))
    for q in ((0, 1, 2, 5), (5, 2, 3, 4)):
        P = [np.array(S[i]) + o for i in q]
        add(CU, P, tone(0.80), (0, 1, 1)); add(CU, [x - np.array((0, 0.32, 0.25)) for x in P], tone(0.7), (0, -1, -1))
    for i, (x, z) in enumerate(((2.0, 5.35), (-3.6, 4.4))):            # the toes under the hem in front
        ball((x, 0.35, z), (0.95, 0.42, 1.0), 0.95, 10, 6)
        for k in range(4):
            ball((x - 0.6 + 0.4 * k, 0.28, z + 0.85 - 0.06 * k), (0.21, 0.24, 0.34), 0.98, 6, 4)
    for x, z in ((0.6, 5.55), (1.3, 5.75), (3.6, 5.35), (4.3, 5.2)):   # the broken chain
        ball((x, 0.16, z), (0.42, 0.16, 0.2), 0.72, 6, 4)


# ── The pedestal and the fort ──────────────────────────────────────────────
def square(h, ch=0.0):
    if not ch:
        return [(-h, -h), (h, -h), (h, h), (-h, h)]
    return [(-h + ch, -h), (h - ch, -h), (h, -h + ch), (h, h - ch), (h - ch, h), (-h + ch, h), (-h, h - ch), (-h, -h + ch)]


def block(mat, h, y0, y1, c, ch=0.0, h1=None, top=None):
    """A square storey (or a sloped one, when h1 is given), open below."""
    for (a, b, L), (a1, b1, _) in zip(sides(square(h, ch)), sides(square(h1 or h, ch))):
        n = (a[1] + b[1], 0, a[0] + b[0])
        m = ((a[0] + b[0]) / 2, 0.0, (a[1] + b[1]) / 2)
        add(mat, [(a[0], y0, a[1]), (b[0], y0, b[1]), (b1[0], y1, b1[1]), (a1[0], y1, a1[1])], c, m)
    if top is not None:
        deck(mat, square(h1 or h, ch), y1, top)


def pedestal():
    # stack read on sheet 21
    block(GR, 9.75, Y_TER2 - 1.2, 19.30, GRAN)
    block(GR, 9.75, 19.30, 19.84, GRAN_L, 0, 9.05)
    block(GR, 8.70, 19.7, 21.77, GRAN)
    block(GR, 8.95, 21.77, 22.35, GRAN_L, top=GRAN_L)
    block(GR, 8.35, 22.3, 23.92, GRAN)
    block(GR, 8.35, 23.92, 24.5, GRAN_L, 0, 8.0)
    block(GR, 8.0, 24.5, 25.6, GRAN)
    block(GR, 8.0, 25.6, 25.96, GRAN_L, 0, 7.5)
    block(GR, 7.60, 34.40, 35.20, GRAN)
    block(GR, 7.95, 35.20, 35.60, GRAN_L)
    block(GR, 7.95, 35.60, 36.05, GRAN_L, 0, 8.22)
    block(GR, 8.22, 36.05, 36.95, GRAN)
    deck(PV, square(8.2), 36.95, GRAN_D)
    block(GR, 6.75, 36.9, 41.1, GRAN, 1.35)
    block(GR, 6.95, 41.1, 41.45, GRAN_L, 1.4, top=GRAN_L)
    block(GR, 6.95, 41.45, 42.15, GRAN_D, 1.4, 6.05, top=GRAN_D)
    block(CU, 6.10, 42.1, Y_ST, tone(0.98), 1.25, top=tone(1.0))
    for a, b, L in sides(square(7.5)):
        with side(a, b):
            # the loggia between the rusticated corners: four pillars before a deep dark porch
            rect(GR, -4.95, 4.95, 25.96, 30.45, GRAN)
            rect(GR, -4.95, 4.95, 26.6, 28.4, GRAN_D, 0.05)
            bx(GR, -4.95, 4.95, 28.95, 29.4, 0, 0.24, GRAN_L, "ZYy")
            rect(DK, -4.95, 4.95, 30.4, 34.42, DARK, -1.6)
            add(GR, [(-4.95, 30.45, -1.6), (4.95, 30.45, -1.6), (4.95, 30.45, 0), (-4.95, 30.45, 0)], GRAN_L, (0, 1, 0))
            add(GR, [(-4.95, 34.42, -1.6), (4.95, 34.42, -1.6), (4.95, 34.42, 0.1), (-4.95, 34.42, 0.1)], GRAN_D, (0, -1, 0))
            for u in (-4.35, -1.45, 1.45, 4.35):
                bx(GR, u - 0.52, u + 0.52, 30.45, 33.85, -0.9, 0.12, GRAN_L, "xXZ")
                bx(GR, u - 0.66, u + 0.66, 33.85, 34.42, -0.9, 0.28, GRAN_L, "xXZy")
                for s in (-0.24, 0.0, 0.24):
                    rect(GR, u + s - 0.05, u + s + 0.05, 30.8, 33.6, GRAN_D, 0.135)
                bx(GR, u - 0.62, u + 0.62, 30.45, 30.75, -0.9, 0.22, GRAN_L, "xXZY")
            for u in (-2.9, 0.0, 2.9):
                bx(GR, u - 0.93, u + 0.93, 30.45, 31.25, -0.6, -0.3, GRAN, "ZY")
            for s in (-1, 1):                                          # corner piers in rough courses
                for i in range(14):
                    y = 25.96 + i * 0.603
                    j = i % 2
                    u0, u1 = 4.95 + (0.22 if j else 0.0), 7.5 + 0.14
                    q = GRAN if j else tuple(np.array(GRAN) * 0.90)
                    bx(GR, *sorted((s * u0, s * u1)), y + 0.05, y + 0.56, 0, 0.14 + 0.07 * j, q, "xXZYy")
                rect(GR, *sorted((s * 4.95, s * 7.5)), 25.96, 34.42, GRAN_D)
                add(GR, [(s * 4.95, 30.4, -1.6), (s * 4.95, 30.4, 0), (s * 4.95, 34.42, 0), (s * 4.95, 34.42, -1.6)], GRAN_D, (-s, 0, 0))
    for a, b, L in sides(square(8.95)):
        with side(a, b):
            for i in range(8):                                         # the little hoods over the disc frieze
                u = -7.35 + 2.1 * i
                slab(GR, [(u - 0.55, 22.35), (u + 0.55, 22.35), (u + 0.55, 22.75), (u, 23.25), (u - 0.55, 22.75)], -0.62, 0.05, GRAN_L, back=False, skip=(0,))
    for a, b, L in sides(square(8.70)):
        with side(a, b):
            for i in range(10):
                u = -7.74 + 1.72 * i
                P = [(u + 0.68 * math.cos(t), 20.74 + 0.68 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 14, endpoint=False)]
                slab(GR, P, 0.0, 0.16, GRAN_L, back=False)
    for a, b, L in sides(square(9.75)):                                # the four doors with their pediments
        with side(a, b):
            slab(GR, [(-2.2, 15.0), (2.2, 15.0), (2.2, 18.3), (2.5, 18.3), (0, 19.6), (-2.5, 18.3), (-2.2, 18.3)], 0, 0.55, GRAN_L, back=False, skip=(0,))
            rect(DK, -0.75, 0.75, 15.1, 17.7, DARK, 0.57)
            for s in (-1, 1):
                bx(GR, *sorted((s * 0.95, s * 1.6)), 15.1, 17.9, 0.55, 0.8, GRAN, "xXZY")
    for a, b, L in sides(square(8.22)):                                # parapet of the balcony with its round-headed posts
        with side(a, b):
            bx(GR, -8.22, 8.22, 36.9, 38.15, -0.42, 0.0, GRAN, "zZY")
            for i in range(6):
                u = -7.9 + 3.16 * i
                P = [(u - 0.32, 36.95), (u + 0.32, 36.95), (u + 0.32, 38.35)] + [(u + 0.32 * math.cos(t), 38.35 + 0.32 * math.sin(t)) for t in np.linspace(0, math.pi, 6)[1:-1]] + [(u - 0.32, 38.35)]
                slab(GR, P, -0.52, 0.10, GRAN_L, skip=(0,))
    for a, b, L in sides(square(6.75)):
        with side(a, b):
            slab(GR, [(-1.2, 36.9), (1.2, 36.9), (1.2, 39.6), (1.4, 39.6), (0, 40.5), (-1.4, 39.6), (-1.2, 39.6)], 0, 0.32, GRAN_L, back=False, skip=(0,))
            rect(DK, -0.6, 0.6, 36.95, 39.2, DARK, 0.35)
            for y in (37.9, 39.0, 40.1):
                rect(GR, -5.4, -1.45, y, y + 0.06, GRAN_D, 0.03); rect(GR, 1.45, 5.4, y, y + 0.06, GRAN_D, 0.03)


def terraces():
    for h, y0, y1, th in ((H_TER1, 8.0, Y_TER1, 0.5), (H_TER2, 11.9, Y_TER2, 0.45)):
        fl = y1 - 1.05
        for a, b, L in sides(square(h)):
            with side(a, b):
                rect(CO, -h, h, y0, y1 - 0.25, CONC)
                bx(CO, -h - 0.1, h + 0.1, y1 - 0.25, y1, -th, 0.1, CONC_L, "zZYy")
                rect(CO, -h, h, y0, y0 + 0.9, tuple(np.array(CONC) * 0.88), 0.04)
                add(CO, [(-h + th, fl, -th), (h - th, fl, -th), (h - th, y1 - 0.25, -th), (-h + th, y1 - 0.25, -th)], CONC, (0, 0, -1))
                if h > 15:
                    for s in (-1, 1):
                        for u in (14.4, 16.1):
                            rect(DK, *sorted((s * (u - 0.55), s * (u + 0.55))), 9.2, 10.9, DARK, 0.06)
                else:
                    for s in (-1, 1):
                        rect(DK, *sorted((s * 11.6, s * 11.9)), 13.4, 14.3, DARK, 0.05)
        deck(PV, square(h - th), fl, PAVE)
    # the plaza behind the back terraces: the great double stair (north elevation)
    for s in (-1, 1):
        for i in range(12):
            u = s * (13.2 - i * 0.72)
            y = 8.4 + (i + 1) * 0.40
            bx(CO, *sorted((u, u - s * 0.74)), 8.2, y, -23.4, -H_TER1 + 0.1, CONC, "xXzY")
        slab(CO, [(s * 13.6, 8.2), (s * 13.6, 9.6), (s * 4.6, 14.2), (s * 3.6, 14.2), (s * 3.6, 8.2)], -23.75, -23.4, CONC_L, skip=(4,))
        for i in range(8):
            u = s * (8.2 - i * 0.6)
            bx(CO, *sorted((u, u - s * 0.62)), 12.0, 12.5 + i * 0.36, -15.6, -H_TER2 + 0.1, CONC, "xXzY")
    bx(CO, -4.6, 4.6, 8.2, 13.2, -23.6, -H_TER1 + 0.1, CONC, "xXzY")
    rect_back = [(-2.4, 8.3), (2.4, 8.3), (2.4, 11.2), (-2.4, 11.2)]
    add(DK, [(x, y, -23.66) for x, y in rect_back], DARK, (0, 0, -1))
    bx(CO, -3.2, 3.2, 12.0, 15.2, -15.6, -H_TER2 + 0.1, CONC, "xXzY")


def fort():
    R = STAR if ring_area(STAR) > 0 else STAR[::-1]
    I = offset(R, -1.25)
    I2 = offset(R, 0.35)
    fl = Y_FORT - 0.75
    for a, b, L in sides(R):                                           # battered granite walls
        with side(a, b):
            P = [(-L / 2, FOUND, 0.0), (L / 2, FOUND, 0.0), (L / 2, Y_FORT - 0.45, 0.0), (-L / 2, Y_FORT - 0.45, 0.0)]
            add(FW, P, FORT, (0, 0, 1))
            bx(FW, -L / 2 - 0.12, L / 2 + 0.12, Y_FORT - 0.45, Y_FORT - 0.12, -0.3, 0.16, COPE, "ZYy")
            rect(FW, -L / 2, L / 2, 0.0, 0.8, tuple(np.array(FORT) * 0.85), 0.05)
    n = len(R)
    for i in range(n):                                                 # sloping coping and the inner face of the parapet
        j = (i + 1) % n
        a, b, c, d = R[i], R[j], I[j], I[i]
        add(FW, [(a[0], Y_FORT - 0.12, a[1]), (b[0], Y_FORT - 0.12, b[1]), (c[0], Y_FORT, c[1]), (d[0], Y_FORT, d[1])], COPE, (0, 1, 0))
        m = ((a[0] + b[0]) / 2 - (c[0] + d[0]) / 2, 0, (a[1] + b[1]) / 2 - (c[1] + d[1]) / 2)
        add(FW, [(d[0], fl, d[1]), (c[0], fl, c[1]), (c[0], Y_FORT, c[1]), (d[0], Y_FORT, d[1])], FORT, (-m[0], 0, -m[2]))
    deck(PV, I, fl, PAVE)
    # planted beds in the points of the star and along the terrace
    for i in range(n):
        p, q, r = np.array(I[i - 1]), np.array(I[i]), np.array(I[(i + 1) % n])
        u, v = p - q, r - q
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if u[0] * v[1] - u[1] * v[0] < 0 and lu > 7 and lv > 7 and np.dot(u, v) / lu / lv > -0.35:
            k = min(7.5, lu * 0.6, lv * 0.6)
            T = [tuple(q + (u / lu + v / lv) * 0.45), tuple(q + u / lu * k + v / lv * 0.45), tuple(q + v / lv * k + u / lu * 0.45)]
            if ring_area(T) < 0:
                T = T[::-1]
            deck("jardin", T, fl + 0.5, GRASS)
            for a, b, L in sides(T):
                with side(a, b):
                    rect(CO, -L / 2, L / 2, fl, fl + 0.55, CONC_L)
    for a, b, L in sides(square(H_TER1)):
        with side(a, b):
            if (a[1] + b[1]) < -20:
                continue
            for s in (-1, 1):
                bx(CO, *sorted((s * 6.5, s * 12.5)), fl, fl + 0.6, 0.0, 3.2, CONC_L, "xXZ")
                u0, u1 = sorted((s * 6.5, s * 12.5))
                add("jardin", [(u0, fl + 0.6, 0), (u1, fl + 0.6, 0), (u1, fl + 0.6, 3.2), (u0, fl + 0.6, 3.2)], GRASS, (0, 1, 0))
            for x in (-3.3, 0.0, 3.3):
                bx(CO, x - 1.2, x + 1.2, fl, fl + 0.45, 0.4, 1.0, CONC_L, "xXZY")
    # the entrance at the back, with the bronze doors of the old fort, and its two outer stairs
    zs = min(p[1] for p in R if abs(p[0]) < 3)
    add(FW, [(-2.0, 0, zs - 0.2), (2.0, 0, zs - 0.2), (2.0, 5.4, zs - 0.2), (-2.0, 5.4, zs - 0.2)], COPE, (0, 0, -1))
    add("bronce", [(-1.35, 0.05, zs - 0.26), (1.35, 0.05, zs - 0.26), (1.35, 4.5, zs - 0.26), (-1.35, 4.5, zs - 0.26)], (0.22, 0.19, 0.14), (0, 0, -1))


def main():
    for f in (fort, terraces, pedestal, robe, head, crown, right_arm, torch, tablet_and_left_arm, feet):
        f()
    R = STAR if ring_area(STAR) > 0 else STAR[::-1]
    save("Q9202", [[round(x, 1), round(z, 1)] for x, z in offset(R, 1.0)], vary=0.06, freq=0.05, look={"patina": {"metallic": 0.15, "roughness": 0.65}, "gilt": {"metallic": 0.8, "roughness": 0.32}})


if __name__ == "__main__":
    main()
