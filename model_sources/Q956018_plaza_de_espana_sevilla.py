"""
Plaza de España, Seville (Q956018) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The work: Aníbal González (1876–1929), 1914–1929, for the Ibero-American Exposition of 1929; the ceramic decoration
of the benches and the central fountain by Vicente Traver (1888–1966), who directed the Exposition works from 1926.
Public domain (see meta.json).

Measurements (see meta.json for the sources), in the model axes (origin on the centre of the fountain):
- OpenStreetMap relation 4468922 (the building, with 70 building:parts): the two towers at x = ±122.4, z = 53.6,
  symmetric about the axis through the fountain to 0.2 m, so the axis of the square points to 244.3° (WSW, «hacia
  poniente y abierta al parque»): that is the heading, the inner façades look to +Z.
- The half-ellipse wings, fitted to the OSM outline (±1.3 m): inner face (the arcade) a = 136.1, b = 119.5 m,
  outer face a = 163.0, b = 145.2 m, both centred 27.75 m in front of the fountain. Central building x ±44,
  z −84 … −173; the Puertas de Aragón and Navarra half way along each wing; the towers on the 20 × 20 m blocks at
  the ends, and the end buildings (the old Museums) 30 × 27 m beyond them.
- Heights: digital surface model of the IGN (MDS05, lidar), above the square: terrace over the gallery 10 m, eaves of
  the wings 15.6 m towards the square and 13 m outside, ridge 21.3 m, Puertas 24–30 m, end buildings 23.4 m with a
  sunken courtyard, central building 18–23 m, portal 25.3 m, back body 19.6 m with its octagon to 27.6 m. Towers 74 m
  (OSM), their stages in proportion to photographs. Roofs (terraces, tiles, flat red roofs) from the orthophoto.
- The canal (OSM way 40670356, water=basin): 15 m wide, its edges fitted by ellipses (outer a = 107.3, b = 87.8;
  inner a = 93.5, b = 73.0, centres 26 and 25 m in front of the fountain), with its two straight arms along the open
  side; the four humpbacked bridges from OSM (ways 670452050/51/58/61), 8.2–8.8 m wide, 15 steps up each side.
- The Traver fountain (OSM way 1269126342): 23 m across, basin of 15 m.
Brick and terracotta, white marble columns, blue, yellow and white ceramic, grey glazed tiles. The 48 tiled benches of
the provinces (four runs of 12) stand in front of the arcade, with a panel of Seville at the ends of each run.

Axes (docs/MODEL_SPEC.md): +Y up, the square opens to +Z (heading 244.3°), +X to 154.3°; origin on the ground at
the centre of the fountain.

    python model_sources/Q956018_plaza_de_espana_sevilla.py   -> models/Q956018/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import granadakit as G  # noqa: E402
import toledokit as T  # noqa: E402
from granadakit import BRICK, COBBLE, DARK, IRON, TILE, WATER, WHITE, WOOD, arr, rect_ring  # noqa: E402

from meshkit import offset, walls  # noqa: E402

rng = np.random.default_rng(1929)
IRON = arr(IRON)
PAVE = (0.80, 0.645, 0.545)
FOUND = -3.8
PL = 1.3                         # the square stands this much above the lowest ground of the footprint (MDT05)
CB = 27.75                       # centre of the building ellipses (z)
IN_A, IN_B = 136.1, 119.5        # inner face of the wings (arcade)
OUT_A, OUT_B = 163.0, 145.2      # outer face
CO_A, CO_B, CO_C = 107.3, 87.8, 26.0   # canal, edge on the building side
CI_A, CI_B, CI_C = 93.5, 73.0, 25.0    # canal, edge on the square side
PLINTH = 1.5
FOOT = [[172.0, 68.0], [172.0, 39.0], [163.4, 40.0], [163.8, 19.8], [161.0, -0.2], [155.2, -19.4], [146.7, -37.5], 
        [135.9, -54.1], [123.1, -68.8], [108.7, -81.7], [93.2, -92.6], [76.7, -101.5], [59.6, -108.5], [42.0, -113.6], 
        [42.0, -141.3], [18.0, -141.3], [18.0, -173.5], [-18.0, -173.5], [-18.0, -141.3], [-42.0, -141.3], [-42.0, -113.6], 
        [-59.6, -108.5], [-76.7, -101.5], [-93.2, -92.6], [-108.7, -81.7], [-123.1, -68.8], [-135.9, -54.1], [-146.7, -37.5], 
        [-155.2, -19.4], [-161.0, -0.2], [-163.8, 19.8], [-163.4, 40.0], [-172.0, 39.0], [-172.0, 68.0]]


def r_ell(phi, a, b):
    return a * b / math.hypot(b * math.cos(phi), a * math.sin(phi))


def P_ell(phi, a, b, c=CB):
    r = r_ell(phi, a, b)
    return np.array([r * math.cos(phi), c - r * math.sin(phi)])


def phi_at_x(x, a, b, c=CB):
    lo, hi = 0.0, math.pi / 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if P_ell(mid, a, b, c)[0] > x:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def phi_at_z(z, a, b, c=CB):
    lo, hi = -0.5, 0.2
    for _ in range(60):
        mid = (lo + hi) / 2
        if P_ell(mid, a, b, c)[1] > z:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def arc(a, b, c, p0, p1, n):
    return [tuple(P_ell(p, a, b, c)) for p in np.linspace(p0, p1, n)]


def canal_outer_pts(n=90):
    pts = arc(CO_A, CO_B, CO_C, 0.0, math.pi, n)
    return [(x, max(z, -60.4)) for x, z in pts]


def canal_poly():
    o = canal_outer_pts()
    i = arc(CI_A, CI_B, CI_C, math.pi, 0.0, 80)
    P = [(15.5, 60.6), (88.9, 60.6), (88.9, 65.6), (112.4, 65.6), (112.4, 41.8), (107.3, 41.8)]
    P += o
    P += [(-107.3, 41.8), (-112.4, 41.8), (-112.4, 65.6), (-88.9, 65.6), (-88.9, 60.6), (-15.5, 60.6),
          (-15.5, 46.4), (-88.5, 46.4), (-88.5, 41.7), (-93.5, 41.7)]
    P += i
    P += [(93.5, 41.7), (88.5, 41.7), (88.5, 46.4), (15.5, 46.4)]
    return P


def canal_region():
    """Everything inside the canal's outer edge (the canal and the square it encloses)."""
    o = canal_outer_pts()
    return ([(107.3, 41.8)] + o + [(-107.3, 41.8), (-112.4, 41.8), (-112.4, 65.6), (-88.9, 65.6), (-88.9, 60.6),
                                    (-15.5, 60.6), (15.5, 60.6), (88.9, 60.6), (88.9, 65.6), (112.4, 65.6), (112.4, 41.8)])


def inner_square():
    i = arc(CI_A, CI_B, CI_C, 0.0, math.pi, 80)
    return ([(93.5, 41.7)] + i + [(-93.5, 41.7), (-88.5, 41.7), (-88.5, 46.4), (-15.5, 46.4), (-15.5, 60.6),
                                   (15.5, 60.6), (15.5, 46.4), (88.5, 46.4), (88.5, 41.7)])


def base_poly():
    p_end = phi_at_z(40.0, OUT_A - 1, OUT_B - 1)
    p_c = phi_at_x(40.0, OUT_A - 1, OUT_B - 1)
    right = arc(OUT_A - 1, OUT_B - 1, CB, p_end, p_c, 50)
    P = [(170.5, 67.3), (170.5, 40.0)] + right + [(40.0, -140.0), (16.5, -140.0), (16.5, -172.0)]
    left = [(-x, z) for x, z in reversed(P)]
    return P + left

BRIDGES = [  # centre x, z, axis (unit, from the building side to the square), length, width
    (12.35, -52.9, (0.0, 1.0), 19.0, 8.2),
    (-12.35, -52.9, (0.0, 1.0), 19.0, 8.2),
    (82.55, -17.9, (-0.786, 0.615), 18.7, 8.8),
    (-82.55, -17.9, (0.786, 0.615), 18.7, 8.8),
]


def in_bridge(x, z, grow=0.7):
    for bx, bz, (ax, az), L, W in BRIDGES:
        dx, dz = x - bx, z - bz
        s = dx * ax + dz * az; w = -dx * az + dz * ax
        if abs(s) <= L / 2 + grow and abs(w) <= W / 2 + grow:
            return True
    return False


def densify(P, step=2.5, closed=True):
    out = []
    n = len(P)
    for i in range(n if closed else n - 1):
        p, q = np.asarray(P[i], float), np.asarray(P[(i + 1) % n], float)
        L = np.linalg.norm(q - p)
        k = max(1, int(math.ceil(L / step)))
        for j in range(k):
            out.append(tuple(p + (q - p) * j / k))
    if not closed:
        out.append(tuple(P[-1]))
    return out


def canal_runs():
    ring = offset(canal_poly(), 0.45)
    pts = densify(ring, 2.5)
    keep = [not in_bridge(x, z) and not (abs(x) < 9.2 and z < -58.5) for x, z in pts]
    # runs of kept points (the ring is closed: rotate so that it starts at a gap)
    n = len(pts)
    start = next(i for i in range(n) if not keep[i])
    pts = pts[start:] + pts[:start]; keep = keep[start:] + keep[:start]
    runs, cur, cur_f = [], [], None
    for p, k in zip(pts, keep):
        f = p[1] > 59.5
        if k and (cur_f is None or f == cur_f or not cur):
            cur.append(p); cur_f = f
        elif k:                                  # front / inside changes: close the run, start a new one here
            runs.append((cur, cur_f)); cur = [cur[-1], p]; cur_f = f
        elif cur:
            runs.append((cur, cur_f)); cur = []; cur_f = None
    if cur:
        runs.append((cur, cur_f))
    return [(r, f) for r, f in runs if len(r) > 1]


# ── Architecture ─────────────────────────────────────────────────────────────
at, side, sides = A.at, A.side, A.sides
BR = arr((0.94, 0.78, 0.645))                               # the pinkish-golden brick
BL = arr((0.95, 0.835, 0.705))                                # carved brick and terracotta trim
BD = arr((0.79, 0.635, 0.52))
MA = arr((0.93, 0.915, 0.87))
AZ = arr((0.36, 0.47, 0.64))
AZG = arr((0.42, 0.55, 0.56))
TE = arr((0.62, 0.56, 0.485))
TER = arr((0.84, 0.63, 0.49))
RED = arr((0.70, 0.44, 0.37))
GL = arr((0.16, 0.15, 0.16))
TERR, EAVE_F, RIDGE, EAVE_O = 9.4, 15.6, 21.3, 13.0          # gallery terrace, eaves and ridge of the wings


def win(u, y, w, h, arched=True, w0=0.0, fr=0.2, c=BR, bal=False, fc=BL):
    o = A.op(u, w, y, y + h, w / 2 if arched else 0)
    A.flat("arenisca", A.shape(o, fr, 3, fr), fc, w0 + 0.05)
    A.flat("stone", A.shape(o, 0, 3), GL, w0 + 0.1)
    if bal:
        A.bx("hierro", u - w / 2 - 0.3, u + w / 2 + 0.3, y - 0.12, y, w0, w0 + 0.6, IRON * 1.5, "xXZYy")
        A.rect("hierro", u - w / 2 - 0.3, u + w / 2 + 0.3, y + 0.85, y + 0.95, IRON * 1.5, w0 + 0.6)
        for k in np.linspace(-w / 2 - 0.25, w / 2 + 0.25, 4):
            A.rect("hierro", u + k - 0.03, u + k + 0.03, y, y + 0.9, IRON * 1.5, w0 + 0.6)


def col(u, w, y0, y1, r=0.17, seg=6):
    """A white marble column with its capital."""
    h = y1 - y0
    A.prism("marmol", r * 1.35, r * 1.1, y0, y0 + 0.18, MA, 4, u, w, "")
    A.prism("marmol", r, r * 0.86, y0 + 0.18, y1 - 0.42, MA, seg, u, w, "")
    A.prism("marmol", r * 0.9, r * 1.7, y1 - 0.42, y1, MA, 4, u, w, "")


def vase(x, z, y, h=1.5, c=None, mat="arenisca", seg=5):
    A.lat(mat, [(0.24, 0), (0.12, h * 0.25), (0.34, h * 0.52), (0.07, h * 0.78), (0.0, h)], BL if c is None else c, seg, x, z, y)


def crown(L, y, w=0.0, h=0.55, d=0.45, blue=True, u=0.0):
    A.cornice("arenisca", u - L / 2, u + L / 2, y - h, h, d, BL, w, ends=True)
    if blue:
        A.rect("azulejo", u - L / 2, u + L / 2, y - h - 0.5, y - h - 0.12, AZ, w + 0.04)


def block(x0, x1, z0, z1, y1, faces, roof=None, y0=None, c=None):
    """The walls of a rectangular body; faces = {angle: function(L)} to dress each side."""
    y0 = FOUND if y0 is None else y0
    c = BR * rng.uniform(0.98, 1.02) if c is None else c
    cx, cz, w, d = (x0 + x1) / 2, (z0 + z1) / 2, x1 - x0, z1 - z0
    for a in (0, 90, 180, -90):
        L, off = (w, d / 2) if a in (0, 180) else (d, w / 2)
        with at(a, cx + (off if a == 90 else -off if a == -90 else 0), cz + (off if a == 0 else -off if a == 180 else 0)):
            A.rect("ladrill", -L / 2, L / 2, y0, y1, c)
            if a in faces and faces[a]:
                faces[a](L)
    if roof is not None:
        A.deck("hormigon_claro" if roof is RED else "suelo", [(x0, z1), (x1, z1), (x1, z0), (x0, z0)], y1 - 0.02, roof)


def parapet(L, y, step=4.0, h=1.0, vases=True, w=0.0):
    """An open parapet with its piers and vases."""
    crown(L, y, w)
    A.balustrade("arenisca", -L / 2, L / 2, y, h, BL, w - 0.05, step=1.0, th=0.2)
    n = max(1, round(L / step))
    for k in range(n + 1):
        u = -L / 2 + 0.25 + k * (L - 0.5) / n
        A.bx("ladrill", u - 0.28, u + 0.28, y, y + h + 0.12, w - 0.45, w + 0.1, BR, "xXzZY")
        if vases:
            vase(u, w - 0.17, y + h + 0.1, 1.4)


def arcade(L, n, y0, ys, top, d=0.9, pier=0.62, twin=True, bal=True, col_r=0.17, wall_c=None):
    """n round arches on marble columns; ys = springing."""
    g = L / n
    c = BR if wall_c is None else wall_c
    w = g - 2 * pier
    for k in range(n):
        u = -L / 2 + (k + 0.5) * g
        o = A.op(u, w, ys - 0.35, ys + w / 2, w / 2)
        A.wall("ladrill", u - g / 2, u + g / 2, ys - 0.35, top, c, 0, [o], n=5)
        A.recess("ladrill", o, d, c, GL, pane=False, n=5)
        A.band("arenisca", o, 0.3, BL, 0.1, n=5)
        A.add("arenisca", [(u - g / 2, ys - 0.35, 0), (u - g / 2, ys - 0.35, -d), (u - w / 2, ys - 0.35, -d), (u - w / 2, ys - 0.35, 0)], BL, (0, -1, 0))
        A.add("arenisca", [(u + g / 2, ys - 0.35, 0), (u + g / 2, ys - 0.35, -d), (u + w / 2, ys - 0.35, -d), (u + w / 2, ys - 0.35, 0)], BL, (0, -1, 0))
        for q in ((-0.3, 0.3) if twin else (0,)):
            col(u - g / 2 + q, -d / 2, y0, ys - 0.35, col_r)
        A.flat("azulejo", [(u - g / 2, ys + w * 0.25), (u - g / 2 + 0.42, ys + w * 0.25 + 0.62), (u - g / 2, ys + w * 0.25 + 1.25), (u - g / 2 - 0.42, ys + w * 0.25 + 0.62)], AZ, 0.05)
        if bal:
            A.balustrade("arenisca", u - g / 2 + 0.5, u + g / 2 - 0.5, y0, 0.95, BL, -d / 2 + 0.1, step=0.8, th=0.16)
    for q in ((-0.3, 0.3) if twin else (0,)):
        col(L / 2 + q, -d / 2, y0, ys - 0.35, col_r)


# ── Wings ──
PANELS = [(0.42, 0.53, 0.66), (0.78, 0.68, 0.42), (0.50, 0.60, 0.50), (0.74, 0.56, 0.42), (0.80, 0.77, 0.68), (0.45, 0.56, 0.60)]


def bench(k, seville=False):
    """The tiled bench of a province: dado, picture with its frame, bookcases, seat and the map on the floor."""
    c = arr(PANELS[k % len(PANELS)])
    A.bx("azulejo", -1.9, 1.9, 0, 2.3, 0.02, 0.16, (0.80, 0.78, 0.70), "xXZY")
    A.rect("azulejo", -1.55, 1.55, 0.95, 2.1, c, 0.2)
    A.flat("azulejo", [(-0.5, 2.3), (0.5, 2.3), (0.42, 2.85), (0, 3.15), (-0.42, 2.85)], (0.80, 0.66, 0.38), 0.12)
    if seville:
        return
    for s in (-1, 1):
        A.bx("azulejo", s * 2.0 - 0.22, s * 2.0 + 0.22, 0, 1.0, 0.16, 2.4, AZ * 1.1, "xXZY")
        A.prism("azulejo", 0.26, 0.26, 1.0, 1.75, (0.80, 0.77, 0.66), 4, s * 2.0, 2.1)
        A.prism("azulejo", 0.28, 0.0, 1.75, 2.2, AZ, 4, s * 2.0, 2.1, "")
    A.bx("azulejo", -1.75, 1.75, 0, 0.5, 0.16, 0.75, (0.80, 0.77, 0.66), "ZY")
    A.up("azulejo", [(-1.75, 0.07, 0.75), (-1.75, 0.07, 2.4), (1.75, 0.07, 2.4), (1.75, 0.07, 0.75)], c * 0.9)


def wing(pin0, pin1, pout0, pout1, nb):
    P = [P_ell(p, IN_A, IN_B) for p in np.linspace(pin0, pin1, nb + 1)]
    Q = [P_ell(p, OUT_A, OUT_B) for p in np.linspace(pout0, pout1, nb + 1)]
    lerp = lambda a, b, d: a + (b - a) * d / np.linalg.norm(b - a)
    S = [lerp(p, q, 5.6) for p, q in zip(P, Q)]              # the wall of the upper floor
    E = [lerp(p, q, 5.0) for p, q in zip(P, Q)]
    R_ = [(s + q) / 2 for s, q in zip(S, Q)]
    X = [lerp(q, p, -0.6) for p, q in zip(P, Q)]
    pt = lambda p, y: (p[0], y, p[1])
    for i in range(nb):
        a, b = P[i], P[i + 1]
        L = float(np.linalg.norm(b - a))
        c = BR * rng.uniform(0.97, 1.03)
        with side(a, b):
            A.rect("ladrill", -L / 2, L / 2, FOUND, PLINTH, BD)
            A.rect("azulejo", -L / 2, L / 2, 0.05, PLINTH - 0.25, (0.62, 0.66, 0.66), 0.015)
            A.bx("arenisca", -L / 2, L / 2, PLINTH - 0.2, PLINTH, 0, 0.15, BL, "ZYy")
            bench(i + int(pin0 * 10), i in (0, nb - 1))
            arcade(L, 1, PLINTH, 5.6, TERR, wall_c=c)
            crown(L, TERR, d=0.5)
            A.bx("arenisca", -L / 2, L / 2, TERR, TERR + 0.75, -0.3, 0.1, BL, "zZY")
            A.bx("ladrill", -L / 2 - 0.25, -L / 2 + 0.25, TERR, TERR + 0.95, -0.4, 0.18, BR, "xXzZY")
            vase(-L / 2, -0.1, TERR + 0.9, 1.35)
        A.up("suelo", [pt(a, TERR), pt(b, TERR), pt(S[i + 1], TERR), pt(S[i], TERR)], TER)
        A.up("losas", [pt(a, PLINTH), pt(b, PLINTH), pt(S[i + 1], PLINTH), pt(S[i], PLINTH)], PAVE)
        A.add("madera", [pt(a, TERR - 0.8), pt(b, TERR - 0.8), pt(S[i + 1], TERR - 0.8), pt(S[i], TERR - 0.8)], (0.42, 0.33, 0.26), (0, -1, 0))
        with side(S[i], S[i + 1]):
            l = float(np.linalg.norm(S[i + 1] - S[i]))
            A.rect("ladrill", -l / 2, l / 2, PLINTH, TERR - 0.8, c * 0.86)
            A.rect("azulejo", -l / 2, l / 2, PLINTH, PLINTH + 1.3, AZG * 1.1, 0.03)
            win(0, PLINTH + (0 if i % 3 == 1 else 1.4), 1.5, 3.6 if i % 3 == 1 else 2.2, i % 3 == 1, 0.03)
            A.rect("ladrill", -l / 2, l / 2, TERR, EAVE_F, c)
            A.bx("arenisca", -l / 2, l / 2, TERR + 1.9, TERR + 2.1, 0, 0.16, BL, "ZYy")
            for k in range(4):                               # the little arcade under the eave
                u = -l / 2 + (k + 0.5) * l / 4
                win(u, TERR + 2.3, 0.7, 2.3, True, fr=0.13)
                A.prism("marmol", 0.09, 0.09, TERR + 2.2, TERR + 4.0, MA, 4, u - l / 8, 0.12, "")
            crown(l, EAVE_F, h=0.45, d=0.55)
        for u_, y_, v_, z_, n_ in ((E, EAVE_F, R_, RIDGE, 1), (X, EAVE_O, R_, RIDGE, 1)):
            A.up("teja", [pt(u_[i], y_), pt(u_[i + 1], y_), pt(v_[i + 1], z_), pt(v_[i], z_)], TE * rng.uniform(0.98, 1.02))
        A.limb("teja", pt(R_[i], RIDGE + 0.02), pt(R_[i + 1], RIDGE + 0.02), 0.17, 0.17, (0.78, 0.75, 0.68), 4)
        m = E[i] + (R_[i] - E[i]) * 0.1                      # brick stubs along the eave
        A.prism("ladrill", 0.32, 0.32, EAVE_F, EAVE_F + 1.5, BR, 4, *m, "")
        A.prism("arenisca", 0.42, 0.0, EAVE_F + 1.5, EAVE_F + 2.4, BL, 4, *m, "")
        with side(Q[i + 1], Q[i]):
            l = float(np.linalg.norm(Q[i + 1] - Q[i]))
            A.rect("ladrill", -l / 2, l / 2, FOUND, EAVE_O, c)
            for k in (-1, 1):
                win(k * l / 4, 1.6, 1.3, 2.8, False)
                win(k * l / 4, 6.2, 1.2, 2.6, False)
            for k in range(5):
                win(-l / 2 + (k + 0.5) * l / 5, 10.3, 0.6, 1.5, True, fr=0.1)
            for y in (5.4, 9.7):
                A.bx("arenisca", -l / 2, l / 2, y, y + 0.25, 0, 0.14, BL, "ZYy")
            crown(l, EAVE_O, h=0.4, d=0.5, blue=False)
            if i % 3 == 1:                                   # dormer on the outer slope
                D_ = float(np.linalg.norm(R_[i] - X[i]))
                k = (RIDGE - EAVE_O) / D_
                y0, w0 = EAVE_O + 2.6 * k, -2.0
                A.bx("ladrill", -0.95, 0.95, y0 - 0.4, y0 + 1.9, w0 - 2.4, w0, BR, "xXZ")
                A.slab("ladrill", [(-0.95, y0 + 1.9), (0.95, y0 + 1.9), (0, y0 + 2.7)], w0 - 2.4, w0, BR, back=False)
                for s in (-1, 1):
                    A.add("teja", [(0, y0 + 2.8, w0 + 0.2), (s * 1.15, y0 + 1.8, w0 + 0.2), (s * 1.15, y0 + 1.8, w0 - 2.6), (0, y0 + 2.8, w0 - 4.4)], TE, (s, 1, 0))
                with at(0, 0, w0):
                    win(0, y0 + 0.3, 0.75, 1.3)
    for k, s in ((0, -1), (nb, 1)):                          # the ends
        p, q, sw = P[k], Q[k], S[k]
        n = (P[1] - P[0]) * -1 if k == 0 else P[nb] - P[nb - 1]
        A.add("ladrill", [pt(sw, FOUND), pt(q, FOUND), pt(q, EAVE_O), pt(R_[k], RIDGE), pt(sw, EAVE_F)], BR, (n[0], 0, n[1]))
        A.add("ladrill", [pt(p, TERR - 0.8), pt(sw, TERR - 0.8), pt(sw, TERR), pt(p, TERR)], BR, (n[0], 0, n[1]))


# ── Puertas de Aragón and Navarra ──
PHI_P = math.radians(31.7)
DPHI_P = math.radians(3.9)


def turret(x, z, y, r=1.0, h=4.4):
    """A small open turret: brick base, white columns, ball and spike."""
    A.bx("ladrill", x - r, x + r, y, y + 0.9, z - r, z + r, BR, "xXzZY")
    for sx in (-1, 1):
        for sz in (-1, 1):
            A.prism("marmol", 0.17, 0.15, y + 0.9, y + 0.62 * h, MA, 5, x + sx * r * 0.68, z + sz * r * 0.68, "")
    A.prism("ladrill", r * 0.5, r * 0.5, y + 0.9, y + 0.62 * h, BD, 4, x, z, "")
    A.bx("arenisca", x - r, x + r, y + 0.62 * h, y + 0.74 * h, z - r, z + r, BL, "xXzZYy")
    A.lat("azulejo", [(r * 0.75, 0), (r * 0.7, h * 0.12), (r * 0.3, h * 0.26), (0.1, h * 0.32), (0.22, h * 0.4), (0, h * 0.62)], AZG, 8, x, z, y + 0.74 * h)


def puerta():
    u = np.array([math.cos(PHI_P), -math.sin(PHI_P)])
    o = np.array([0.0, CB]) + u * r_ell(PHI_P, IN_A, IN_B)
    T_ = np.array([-u[1], u[0]])
    a, b = o - T_ * 5, o + T_ * 5
    if a[0] > b[0]:
        a, b = b, a
    with side(a, b):
        def front(L):
            A.rect("arenisca", -L / 2, L / 2, 0, 1.2, BL, 0.05)
            for k in (-1, 0, 1):
                q = A.op(k * 4.4, 3.2, 0.6, 8.2, 1.6)
                A.flat("ladrill", A.shape(q, 0, 6), GL, 0.03); A.band("arenisca", q, 0.35, BL, 0.12, n=6)
                for s in (-1, 1):
                    col(k * 4.4 + s * 1.35, 0.25, 0.6, 6.4, 0.16)
                q = A.op(k * 4.4, 3.0, 10.2, 15.8, 1.5)
                A.flat("ladrill", A.shape(q, 0, 6), GL, 0.03); A.band("arenisca", q, 0.3, BL, 0.12, n=6)
                for s in (-1, 1):
                    col(k * 4.4 + s * 1.25, 0.25, 10.2, 14.1, 0.15)
                for s in (-1, 0, 1):
                    win(k * 4.4 + s * 1.05, 18.6, 0.75, 2.9, True, fr=0.14)
                    col(k * 4.4 + s * 1.05 + 0.52, 0.16, 18.6, 21.0, 0.1, 5)
            A.bx("arenisca", -L / 2, L / 2, 9.4, 9.9, 0, 1.1, BL, "xXZYy")
            A.balustrade("arenisca", -L / 2, L / 2, 9.9, 0.95, BL, 0.95, step=0.7, th=0.18)
            for y in (16.8, 17.9):
                A.bx("arenisca", -L / 2, L / 2, y, y + 0.35, 0, 0.3, BL, "ZYy")
            A.rect("azulejo", -L / 2, L / 2, 17.15, 17.9, AZ, 0.05)
            for s in (-1, 1):
                for x in (s * 2.2, s * 6.6):
                    A.pilaster("arenisca", x, 10.4, 16.8, 0.5, 0.2, BL, 0, "tuscan"); A.pilaster("arenisca", x, 18.2, 23.4, 0.5, 0.2, BL, 0, "tuscan")
            parapet(L, 24.4, 4.4, 0.9)

        def flank(L):
            for y, h in ((3, 3.4), (10.6, 4.4), (18.8, 2.8)):
                win(0, y, 1.5, h)
            crown(L, 24.4)
        block(-8.6, 8.6, -6.0, 0.4, 24.4, {0: front, 90: flank, -90: flank}, RED)
        for s in (-1, 1):
            block(s * 8.4 - 1.7, s * 8.4 + 1.7, -3.2, 0.9, 25.0, {k: (lambda L: (win(0, 3, 1.1, 3), win(0, 11, 1.1, 3.4), win(0, 19, 0.9, 2.6), crown(L, 25.0, d=0.35), [A.bx("arenisca", -L / 2, L / 2, y, y + 0.3, 0, 0.18, BL, "ZYy") for y in (9.4, 17.4)])) for k in (0, 90, -90)}, RED)
            turret(s * 8.4, -1.1, 25.0, 1.25, 6.0)

        def flank2(L):
            for k in range(3):
                for y, h in ((14.8, 2.2), (19.6, 2.4)):
                    win((k - 1) * L / 3.2, y, 1.2, h)
            for y in (18.0,):
                A.bx("arenisca", -L / 2, L / 2, y, y + 0.3, 0, 0.18, BL, "ZYy")
            crown(L, 24.0)
        block(-10, 10, -21.5, -6.0, 24.0, {0: lambda L: crown(L, 24.0), 90: flank2, 180: flank2, -90: flank2})
        A.hip("teja", [(-10.7, -22.2), (10.7, -22.2), (10.7, -5.3), (-10.7, -5.3)], 24.0, 5.8, TE, inset=(7.5, 7.5))
        for x in (-2.8, 2.8):
            vase(x, -13.75, 29.6, 2.0)

        def back(L):
            for k in range(5):
                for y, h in ((2.2, 2.8), (6.6, 2.8), (11.6, 3.0)):
                    win((k - 2) * L / 5.4, y, 1.3, h, y > 11)
            for y in (5.7, 10.4):
                A.bx("arenisca", -L / 2, L / 2, y, y + 0.3, 0, 0.18, BL, "ZYy")
            crown(L, 16.0)
        block(-10, 10, -27.3, -21.5, 16.0, {180: back, 90: lambda L: crown(L, 16.0), -90: lambda L: crown(L, 16.0)}, RED)


# ── The towers, 74 m ──
TX, TZ = 122.25, 53.3


def balus4(h, y, c=None, step=0.8, H=0.9):
    for k in range(4):
        with at(90 * k, (0, h, 0, -h)[k], (h, 0, -h, 0)[k]):
            A.balustrade("arenisca", -h, h, y, H, BL, 0, step=step, th=0.2)
            A.bx("ladrill", -h - 0.25, -h + 0.25, y, y + H + 0.15, -0.25, 0.25, BR, "xXzZY")
            vase(-h, 0, y + H + 0.1, 1.5)


def tower():
    with at(0, TX, TZ):
        def base(L):
            q = A.op(0, 4.2, 0, 7.4, 2.1)
            A.flat("ladrill", A.shape(q, 0, 6), GL, 0.03); A.band("arenisca", q, 0.5, BL, 0.16, n=6)
            for s in (-1, 1):
                win(s * L * 0.33, 1.2, 1.6, 3.4, False, fr=0.3)
                for x in (0.17, 0.235, 0.43, 0.485):
                    A.pilaster("arenisca", s * L * x, 0, 9.0, 0.6, 0.25, BL, 0, "tuscan")
                    A.rect("azulejo", s * L * x - 0.16, s * L * x + 0.16, 1.2, 7.6, AZG, 0.27)
            parapet(L, 10.3, 4.9)
        block(-9.75, 9.75, -10.2, 10.2, 10.3, {0: base, 90: base, 180: base, -90: base}, TER)

        def shaft(L):
            for s in (-1, 1):
                col(s * 1.5, 0.3, 11.5, 17.3, 0.24)
            q = A.op(0, 1.9, 11.4, 16.6, 0.95)
            A.flat("ladrill", A.shape(q, 0, 5), GL, 0.03); A.band("arenisca", q, 0.3, BL, 0.12, n=5)
            A.bx("arenisca", -2.1, 2.1, 17.3, 17.9, 0, 0.6, BL, "xXZYy")
            crown(L, 19.6, h=0.6, d=0.9)
            A.balustrade("arenisca", -3.6, 3.6, 19.6, 0.9, BL, 0.75, step=0.6, th=0.18)
            win(0, 20.4, 1.4, 3.6, False, fr=0.4)
            A.slab("arenisca", [(-1.5, 24.6), (1.5, 24.6), (0, 25.6)], 0, 0.4, BL, back=False)
            win(0, 27.4, 1.5, 3.4, False, fr=0.35, bal=True)
            A.slab("arenisca", [(-1.4, 31.3), (1.4, 31.3), (0, 32.4)], 0, 0.4, BL, back=False)
            for s in (-1, 1):
                A.rect("azulejo", s * 2.7 - 0.45, s * 2.7 + 0.45, 21.5, 26.0, AZ, 0.05)
                A.pilaster("arenisca", s * (L / 2 - 0.55), 29.0, 34.0, 0.8, 0.22, BL, 0, "tuscan")
            A.rect("azulejo", -L / 2, L / 2, 33.9, 34.5, AZ, 0.05)
            crown(L, 35.6, h=0.9, d=0.9, blue=False)
        block(-5.7, 5.7, -5.7, 5.7, 35.6, {k: shaft for k in (0, 90, 180, -90)}, TER, y0=10.2, c=BR)
        for sx in (-1, 1):
            for sz in (-1, 1):                               # round corner turrets with their domes
                x, z = sx * 5.7, sz * 5.7
                A.prism("ladrill", 1.95, 1.95, 10.2, 26.0, BR, 10, x, z)
                for y in (12.0, 18.8, 25.4):
                    A.prism("arenisca", 2.3, 2.3, y, y + 0.55, BL, 10, x, z, "tb")
                for k in range(8):
                    t = 2 * math.pi * k / 8
                    A.prism("arenisca", 0.12, 0.12, 19.35, 20.3, BL, 4, x + 2.15 * math.sin(t), z + 2.15 * math.cos(t), "")
                A.prism("arenisca", 2.25, 2.25, 20.2, 20.35, BL, 10, x, z, "tb")
                for k in range(3):
                    with at(math.degrees(math.atan2(sx, sz)) + 60 * (k - 1), x, z):
                        with at(0, 0, 1.87):
                            win(0, 21.3, 0.7, 2.6, True, fr=0.15)
                A.lat("azulejo", [(1.85, 0), (1.75, 0.8), (1.25, 1.7), (0.45, 2.3), (0.4, 2.9), (0.6, 3.1), (0.15, 3.6), (0.3, 4.0), (0, 5.0)], AZG, 10, x, z, 25.95)
        # belfry with white columns
        balus4(6.1, 35.6)
        for k in range(4):
            with at(90 * k):
                with at(0, 0, 4.4):
                    al = [A.op(s * 2.35, 1.6, 36.0, 42.3, 0.8) for s in (-1, 0, 1)]
                    A.wall("ladrill", -4.4, 4.4, 35.6, 44.2, BR, 0, al)
                    for q in al:
                        A.recess("ladrill", q, 0.9, BR, GL, n=5); A.band("arenisca", q, 0.2, BL, 0.08, n=5)
                    for u in (-3.5, -1.18, 1.18, 3.5):
                        col(u, 0.45, 36.2, 42.4, 0.27, 8)
                        A.bx("arenisca", u - 0.4, u + 0.4, 42.4, 44.0, 0, 0.9, BL, "xXZ")
                    A.cornice("arenisca", -4.7, 4.7, 43.6, 0.7, 1.0, BL, 0, ends=True)
        A.deck("suelo", [(-5.2, 5.2), (5.2, 5.2), (5.2, -5.2), (-5.2, -5.2)], 44.3, TER)
        for k in range(4):                                   # the stage of the volutes
            with at(90 * k):
                for u in (-4.3, -1.5, 1.5, 4.3):
                    A.bx("ladrill", u - 0.3, u + 0.3, 44.3, 45.7, 4.2, 4.8, BR, "xXzZY"); vase(u, 4.5, 45.7, 1.6)
                with at(0, 0, 3.3):
                    A.rect("ladrill", -3.3, 3.3, 44.3, 49.0, BR); win(0, 45.0, 1.3, 2.8, False, fr=0.3)
                    A.cornice("arenisca", -3.3, 3.3, 48.5, 0.5, 0.4, BL, 0, ends=True)
            with at(90 * k + 45):
                A.slab("arenisca", [(3.0, 44.3), (6.0, 44.3), (5.8, 45.6), (4.6, 46.4), (4.2, 48.6), (3.0, 49.6)], -0.35, 0.35, BL)
        A.deck("suelo", [(-3.3, 3.3), (3.3, 3.3), (3.3, -3.3), (-3.3, -3.3)], 49.0, TER)
        A.prism("ladrill", 3.0, 2.9, 49.0, 51.2, BR, 12)
        A.lat("arenisca", [(2.9, 0), (3.6, 0.5), (3.6, 0.8), (2.7, 0.8)], BL, 14, 0, 0, 51.0)
        for k in range(14):
            t = 2 * math.pi * k / 14
            A.prism("arenisca", 0.1, 0.1, 51.8, 52.6, BL, 4, 3.4 * math.sin(t), 3.4 * math.cos(t), "")
        A.lat("arenisca", [(3.5, 0), (3.5, 0.16), (3.28, 0.16), (3.28, 0)], BL, 14, 0, 0, 52.6)
        A.prism("ladrill", 2.65, 2.55, 51.8, 58.6, BR, 14)
        for k in range(6):
            with at(60 * k + 30):
                with at(0, 0, 2.58):
                    win(0, 53.0, 0.95, 3.9, True, fr=0.24)
        for k in range(6):
            t = math.radians(60 * k)
            A.prism("arenisca", 0.28, 0.26, 52.6, 57.4, BL, 5, 2.65 * math.sin(t), 2.65 * math.cos(t), "")
        A.lat("arenisca", [(2.6, 0), (2.8, 0.4), (3.5, 0.9), (3.5, 1.2), (2.7, 1.25)], BL, 14, 0, 0, 57.4)
        A.lat("azulejo", [(2.65, 0), (2.8, 0.9), (2.65, 2.0), (2.1, 3.3), (1.3, 4.3), (1.05, 4.8), (1.25, 5.0)], (0.56, 0.62, 0.56), 16, 0, 0, 58.6)
        for k in range(8):
            t = 2 * math.pi * k / 8
            A.prism("marmol", 0.15, 0.13, 63.6, 66.4, MA, 5, 0.95 * math.sin(t), 0.95 * math.cos(t), "")
        A.prism("ladrill", 0.55, 0.55, 63.6, 66.4, BD, 6)
        A.lat("arenisca", [(1.0, 0), (1.35, 0.3), (1.3, 0.5), (0.0, 0.5)], BL, 10, 0, 0, 66.3)
        A.lat("azulejo", [(1.1, 0), (1.05, 0.6), (0.6, 1.3), (0.25, 1.6), (0.35, 1.9), (0.12, 2.4)], (0.56, 0.62, 0.56), 10, 0, 0, 66.8)
        A.lat("hierro", [(0.13, 0), (0.1, 2.0), (0.24, 2.3), (0.06, 2.6), (0.03, 4.7), (0, 4.8)], IRON * 2, 6, 0, 0, 69.2)


def cupola(x, z, y, r, h):
    """The small domed turrets of the end buildings and of the central building."""
    A.prism("ladrill", r, r, y, y + h * 0.42, BR, 8, x, z)
    for k in range(4):
        with at(90 * k, x, z):
            with at(0, 0, r * 0.93):
                win(0, y + h * 0.08, r * 0.5, h * 0.27, True, fr=0.14)
    A.lat("arenisca", [(r, 0), (r * 1.25, h * 0.03), (r * 1.25, h * 0.06), (r * 0.9, h * 0.07)], BL, 10, x, z, y + h * 0.40)
    A.lat("azulejo", [(r * 0.95, 0), (r * 0.98, h * 0.08), (r * 0.7, h * 0.2), (r * 0.3, h * 0.27), (r * 0.26, h * 0.36), (r * 0.36, h * 0.38), (0.08, h * 0.44), (0, h * 0.54)], AZG, 10, x, z, y + h * 0.46)


def end_building():
    # the low body between the tower and the end building, with its terrace
    low = lambda L: ([win((k - 1) * L / 3.2, 1.4, 1.5, 3.6, False, fr=0.28) for k in range(3)], parapet(L, 10.3, 4.5))
    block(131.9, 141.2, 41.0, 66.2, 10.3, {0: low, 180: lambda L: parapet(L, 10.3, 4.5)}, TER)
    x0, x1, z0, z1 = 141.0, 170.6, 40.3, 66.8
    H = 23.4

    def f(L):
        n = 5 if L > 28 else 4
        for k in range(n):
            u = (k - (n - 1) / 2) * (L - 11) / n
            win(u, 1.6, 1.5, 3.6, False, fr=0.28); win(u, 7.0, 1.4, 3.2, True, fr=0.24)
            win(u, 12.6, 1.4, 3.6, False, fr=0.26, bal=True)
            for s in (-0.55, 0.55):
                win(u + s, 18.4, 0.75, 2.4, True, fr=0.14)
        for y in (6.1, 11.4, 17.4):
            A.bx("arenisca", -L / 2, L / 2, y, y + 0.35, 0, 0.22, BL, "ZYy")
        A.rect("azulejo", -L / 2, L / 2, 16.8, 17.35, AZ, 0.05)
        parapet(L, H, 4.6)
    court = [(150.2, 47.5), (161.6, 47.5), (161.6, 58.4), (150.2, 58.4)]
    block(x0, x1, z0, z1, H, {0: f, 90: f, 180: f, -90: f})
    A.deck("hormigon_claro", [(x0, z1), (x1, z1), (x1, z0), (x0, z0)], H - 0.02, RED, holes=[court])
    A.deck("hormigon_claro", court, 12.0, RED * 1.05)
    for a, b, L in sides(court):
        with side(b, a):
            A.rect("ladrill", -L / 2, L / 2, 12.0, H, BR)
            for k in (-1, 0, 1):
                win(k * L / 3.3, 13.4, 1.3, 2.6); win(k * L / 3.3, 18.6, 1.2, 2.6)
    for cx in (143.2, 168.4):
        for cz in (42.5, 64.6):
            g = lambda L: (win(0, 19.0, 1.1, 3.0, True), win(0, 12.6, 1.2, 3.4, False, bal=True), win(0, 7, 1.1, 3), crown(L, 25.2, d=0.4), [A.bx("arenisca", -L / 2, L / 2, y, y + 0.35, 0, 0.22, BL, "ZYy") for y in (11.4, 17.4)])
            block(cx - 2.5, cx + 2.5, cz - 2.5, cz + 2.5, 25.2, {k: g for k in (0, 90, 180, -90)}, TER, c=BR * 1.02)
            for sx in (-1, 1):
                for sz in (-1, 1):
                    vase(cx + sx * 2.1, cz + sz * 2.1, 25.2, 1.5)
            cupola(cx, cz, 25.2, 1.6, 8.5)


# ── Central building ──
def central_half():
    # gallery in front, with its terrace
    with at(0, 24.2, -85.0):
        L = 30.6
        A.rect("ladrill", -L / 2, L / 2, FOUND, PLINTH, BD)
        arcade(L, 7, PLINTH, 5.6, TERR + 0.6)
        parapet(L, TERR + 0.6, L / 7)
    T1 = TERR + 0.6
    A.up("suelo", [(8.5, T1, -85), (40.5, T1, -85), (40.5, T1, -91.2), (8.5, T1, -91.2)], TER)
    A.up("losas", [(8.5, PLINTH, -85), (40.5, PLINTH, -85), (40.5, PLINTH, -91.2), (8.5, PLINTH, -91.2)], PAVE)
    A.add("madera", [(8.5, T1 - 0.7, -85), (40.5, T1 - 0.7, -85), (40.5, T1 - 0.7, -91.2), (8.5, T1 - 0.7, -91.2)], (0.42, 0.33, 0.26), (0, -1, 0))
    A.add("ladrill", [(40.5, FOUND, -85), (40.5, FOUND, -92), (40.5, T1, -92), (40.5, T1, -85)], BR, (1, 0, 0))
    for y in (0,):
        A.bx("ladrill", 39.3, 40.5, FOUND, T1, -86.2, -84.9, BR, "xXZ")

    def front(L):
        for k in range(3):
            win((k - 1) * 5.4 - 0.5, 1.6, 1.8, 4.6)
            win((k - 1) * 5.4 - 0.5, T1 + 0.4, 1.5, 3.8, False, fr=0.35)
        for k in range(6):                                   # the loggia of the top floor
            u = -L / 2 + 2.6 + k * 2.6
            q = A.op(u, 1.7, 17.2, 20.9, 0.85)
            A.flat("ladrill", A.shape(q, 0, 5), GL, 0.02); A.band("arenisca", q, 0.3, BL, 0.14, n=5)
            col(u + 1.3, 0.25, 17.2, 19.9, 0.13, 5)
        A.bx("arenisca", -L / 2, L / 2, 16.4, 16.8, 0, 0.35, BL, "ZYy")
        A.rect("azulejo", -L / 2, L / 2, 15.6, 16.3, AZ, 0.05)
        parapet(L, 23.0, 5.0, 0.8)
    block(8.5, 31.5, -104.5, -91.2, 23.0, {0: front, 180: lambda L: crown(L, 23.0)}, RED)

    def flank(L):
        n = 6
        for k in range(n):
            u = (k - (n - 1) / 2) * L / n
            win(u, 2.0, 1.4, 3.2, False); win(u, 7.6, 1.4, 3.2, False); win(u, 13.2, 1.3, 3.0); win(u, 18.6, 1.1, 2.4)
        for y in (6.4, 12.2, 17.6):
            A.bx("arenisca", -L / 2, L / 2, y, y + 0.35, 0, 0.22, BL, "ZYy")
        parapet(L, 23.6, 6.0, 0.8)
    back = lambda L: ([[win((k - (int(L / 4) - 1) / 2) * 4, y, 1.4, 3.0, y > 12) for k in range(int(L / 4))] for y in (2.0, 7.6, 13.2)], [A.bx("arenisca", -L / 2, L / 2, y, y + 0.35, 0, 0.22, BL, "ZYy") for y in (6.4, 12.2)])
    block(31.5, 41.0, -140.3, -91.4, 23.6, {90: flank, 180: lambda L: (back(L), parapet(L, 23.6, 5)), -90: lambda L: crown(L, 23.6)}, RED)
    block(9.3, 31.5, -140.3, -128.0, 18.0, {180: lambda L: (back(L), parapet(L, 18.0, 5))}, RED)
    # tower at the corner
    cx, cz = 35.6, -92.4

    def tw(L):
        win(0, 12.4, 1.3, 3.2, False, fr=0.3); win(0, 18.6, 1.4, 3.4, False, fr=0.35, bal=True)
        A.slab("arenisca", [(-1.2, 22.5), (1.2, 22.5), (0, 23.5)], 0, 0.35, BL, back=False)
        for s in (-1, 1):
            A.pilaster("arenisca", s * (L / 2 - 0.5), T1, 25.0, 0.8, 0.22, BL, 0, "tuscan")
        A.rect("azulejo", -L / 2, L / 2, 25.0, 25.7, AZ, 0.05)
        crown(L, 26.8, d=0.7, blue=False)
    block(cx - 3.6, cx + 3.6, cz - 3.6, cz + 3.6, 26.8, {k: tw for k in (0, 90, 180, -90)}, TER, c=BR * 1.02)
    with at(0, cx, cz):
        for sx in (-1, 1):
            for sz in (-1, 1):
                A.bx("ladrill", sx * 3.2 - 0.35, sx * 3.2 + 0.35, 26.8, 28.4, sz * 3.2 - 0.35, sz * 3.2 + 0.35, BR, "xXzZY"); vase(sx * 3.2, sz * 3.2, 28.4, 1.8)
        for k in range(4):
            with at(90 * k):
                with at(0, 0, 2.4):
                    al = [A.op(s * 0.95, 1.1, 27.6, 31.0, 0.55) for s in (-1, 1)]
                    A.wall("ladrill", -2.4, 2.4, 26.8, 32.2, BR, 0, al)
                    for q in al:
                        A.recess("ladrill", q, 0.6, BR, GL, n=4)
                    for u in (-2.0, 0, 2.0):
                        col(u, 0.3, 27.4, 31.2, 0.17)
                    A.cornice("arenisca", -2.6, 2.6, 31.7, 0.6, 0.6, BL, 0, ends=True)
                for u in (-2.2, 0, 2.2):
                    vase(u, 2.6, 32.3, 1.3)
        A.deck("suelo", [(-2.9, 2.9), (2.9, 2.9), (2.9, -2.9), (-2.9, -2.9)], 32.2, TER)
        cupola(0, 0, 32.2, 1.8, 11.2)


def central():
    def portal(L):
        q = A.op(0, 4.6, T1_ + 0.2, 16.4, 2.3)
        A.flat("ladrill", A.shape(q, 0, 8), GL, 0.03); A.band("arenisca", q, 0.5, BL, 0.25, n=8)
        for s in (-1, 1):
            q = A.op(s * 5.9, 2.4, T1_ + 0.2, 15.4, 1.2)
            A.flat("ladrill", A.shape(q, 0, 6), GL, 0.03); A.band("arenisca", q, 0.35, BL, 0.2, n=6)
            win(s * 5.9, 19.0, 1.6, 3.2, False, fr=0.35, bal=True)
            for x in (3.3, 4.0, 8.0, 8.7):
                col(s * x, 0.45, T1_ + 0.6, 16.6, 0.24, 8); col(s * x, 0.45, 18.4, 24.2, 0.2, 8)
                A.bx("arenisca", s * x - 0.35, s * x + 0.35, T1_, T1_ + 0.6, 0, 0.8, BL, "xXZY")
        A.bx("arenisca", -L / 2, L / 2, 16.8, 18.2, 0, 0.85, BL, "xXZYy")
        A.rect("azulejo", -L / 2, L / 2, 17.1, 17.8, AZ, 0.88)
        A.disc("azulejo", 0, 21.6, 1.9, (0.80, 0.77, 0.66), 0.1); A.ring("arenisca", 0, 21.6, 1.7, 2.3, BL, 0.2, 20); A.disc("azulejo", 0, 21.6, 0.9, AZ, 0.14)
        A.cornice("arenisca", -L / 2, L / 2, 24.4, 0.9, 0.95, BL, 0, ends=True)
        for s in (-1, 1):
            A.balustrade("arenisca", s * 6.1 - 2.6, s * 6.1 + 2.6, 25.3, 1.0, BL, 0.3, step=0.7, th=0.2)
            for x in (3.6, 8.7):
                A.bx("ladrill", s * x - 0.35, s * x + 0.35, 25.3, 26.6, -0.3, 0.5, BR, "xXzZY"); vase(s * x, 0.1, 26.6, 2.2)
        A.slab("ladrill", [(-3.3, 25.3), (3.3, 25.3), (3.3, 28.0), (-3.3, 28.0)], -1.2, 0.35, BR)
        A.slab("arenisca", [(-3.9, 28.0), (3.9, 28.0), (3.9, 28.4), (2.2, 29.7), (0, 30.6), (-2.2, 29.7), (-3.9, 28.4)], -1.3, 0.7, BL)
        A.rect("azulejo", -1.2, 1.2, 25.7, 27.7, (0.76, 0.64, 0.38), 0.4)
        for x, y in ((-3.6, 28.4), (0, 30.5), (3.6, 28.4)):
            vase(x, 0, y, 1.9)
        A.prism("hierro", 0.07, 0.05, 30.4, 36.6, IRON * 2, 5, 0, -0.8, "")
        A.add("tela", [(0, 36.4, -0.8), (2.6, 36.2, -0.6), (2.6, 34.6, -0.6), (0, 34.8, -0.8)], (0.78, 0.60, 0.22), (0, 0, 1))
        A.add("tela", [(0, 36.4, -0.8), (2.6, 36.2, -0.6), (2.6, 34.6, -0.6), (0, 34.8, -0.8)], (0.78, 0.60, 0.22), (0, 0, -1))
    T1_ = TERR + 0.6
    fl = lambda L: (win(0, T1_ + 0.3, 3.0, 5.2, True, fr=0.35), win(0, 19.2, 1.6, 3.0, False, fr=0.3), A.bx("arenisca", -L / 2, L / 2, 16.8, 18.2, 0, 0.5, BL, "ZYy"), parapet(L, 25.3, 4))
    block(-9.1, 9.1, -92.6, -84.0, 25.3, {0: portal, 90: fl, -90: fl, 180: lambda L: parapet(L, 25.3, 4.5)}, RED)
    block(-8.5, 8.5, -104.5, -92.6, 20.5, {})
    A.hip("teja", [(-8.5, -104.5), (8.5, -104.5), (8.5, -92.6), (-8.5, -92.6)], 20.5, 3.4, TE, inset=(3, 3))
    # the main body round its courtyard
    court = [(-8.4, -123.0), (8.4, -123.0), (8.4, -109.0), (-8.4, -109.0)]
    small = [[(s * 24 - 3, -119.5), (s * 24 + 3, -119.5), (s * 24 + 3, -113.5), (s * 24 - 3, -113.5)] for s in (-1, 1)]
    A.deck("hormigon_claro", [(-31.5, -104.5), (31.5, -104.5), (31.5, -128.0), (-31.5, -128.0)], 18.0, RED, holes=[court] + small)
    for q, y in [(court, 5.5)] + [(s, 1.0) for s in small]:
        A.deck("losas", q, y, (0.80, 0.72, 0.60))
        for a, b, L in sides(q):
            with side(b, a):
                A.rect("ladrill", -L / 2, L / 2, y, 18.0, BR)
                n = int(L / 2.8)
                for k in range(n):
                    win((k - (n - 1) / 2) * 2.8, 7.4, 1.5, 3.6); win((k - (n - 1) / 2) * 2.8, 12.8, 1.4, 3.0, False)
    block(-9.3, 9.3, -140.3, -128.0, 19.6, {k: (lambda L: crown(L, 19.6)) for k in (0, 90, -90)})
    A.hip("teja", [(-9.9, -140.6), (9.9, -140.6), (9.9, -127.4), (-9.9, -127.4)], 19.6, 5.4, TE, inset=(6.3, 6.3))

    def rear(L):
        n = max(3, int(L / 4.2))
        for k in range(n):
            u = (k - (n - 1) / 2) * L / n
            win(u, 2.0, 1.5, 3.4, True); win(u, 8.0, 1.5, 3.8, True, fr=0.28); win(u, 14.2, 1.3, 2.8, False)
        for y in (6.6, 13.0):
            A.bx("arenisca", -L / 2, L / 2, y, y + 0.35, 0, 0.22, BL, "ZYy")
        parapet(L, 19.6, 5)
    block(-12.6, 12.6, -172.5, -140.3, 19.6, {90: rear, 180: rear, -90: rear}, RED)
    for s in (-1, 1):
        for z in (-169.6, -143.2):
            block(s * 10.6 - 1.9, s * 10.6 + 1.9, z - 1.9, z + 1.9, 22.4, {k: (lambda L: crown(L, 22.4, d=0.35)) for k in (0, 90, 180, -90)}, TER, y0=19.5)
            cupola(s * 10.6, z, 22.4, 1.4, 6.4)
    with at(22.5, 0, -158.0):
        A.prism("ladrill", 8.6, 8.6, 19.5, 22.6, BR, 8)
        A.prism("arenisca", 9.0, 9.0, 22.3, 22.7, BL, 8, caps="tb")
        A.prism("zinc", 9.2, 0.0, 22.7, 27.6, (0.60, 0.62, 0.64), 8, caps="")
        for k in range(8):
            t = 2 * math.pi * k / 8
            A.limb("zinc", (9.2 * math.sin(t), 22.75, 9.2 * math.cos(t)), (0, 27.7, 0), 0.12, 0.1, (0.72, 0.73, 0.74), 4)
        vase(0, 0, 27.4, 2.0)
    # the loggia in front of the portal, between the two central bridges
    Z0, Z1 = -84.0, -60.6
    H = T1_
    for s in (-1, 1):
        with at(90 * s, s * 8.3, (Z0 + Z1) / 2):
            L = Z1 - Z0
            for k in range(6):
                A.bx("ladrill", -L / 2 + k * L / 5 - 0.55, -L / 2 + k * L / 5 + 0.55, FOUND, 1.6, -1.0, 0.1, BR, "xXzZY")
            arcade(L, 5, 1.6, 6.0, H, 0.9, 0.5, True, False, 0.22)
            parapet(L, H, L / 5)
        with at(-90 * s, s * 7.4, (Z0 + Z1) / 2):            # the inner face of the same arches
            al = [A.op(-L / 2 + (k + 0.5) * L / 5, L / 5 - 1.0, 5.65, 6.0 + (L / 5 - 1) / 2, (L / 5 - 1) / 2) for k in range(5)]
            A.wall("ladrill", -L / 2, L / 2, 5.65, H - 0.6, BR * 0.92, 0, al, n=5)
    with at(0, 0, Z1):
        al = [A.op(0, 5.0, 0, 8.0, 2.5)] + [A.op(s * 5.3, 2.4, 0, 7.0, 1.2) for s in (-1, 1)]
        A.wall("ladrill", -8.4, 8.4, 0, H, BR, 0.1, al)
        for q in al:
            A.recess("ladrill", q, 1.0, BR, GL, 0.1, pane=False, n=6); A.band("arenisca", q, 0.35, BL, 0.2, n=6)
        for u in (-7.6, -3.3, 3.3, 7.6):
            col(u, 0.4, 0.6, 7.6, 0.24, 8)
            A.bx("arenisca", u - 0.4, u + 0.4, FOUND, 0.6, 0, 0.85, BL, "xXZY")
        parapet(16.8, H, 4.2, w=0.1)
        for s in (-1, 1):
            turret(s * 7.4, -0.6, H, 1.0, 4.6)
    A.up("suelo", [(-8.3, H, Z0), (8.3, H, Z0), (8.3, H, Z1), (-8.3, H, Z1)], TER)
    A.add("madera", [(-7.4, H - 0.6, Z0), (7.4, H - 0.6, Z0), (7.4, H - 0.6, Z1), (-7.4, H - 0.6, Z1)], (0.42, 0.33, 0.26), (0, -1, 0))


# ── The square ──
def square():
    bp = base_poly()
    A.deck("losas", bp, 0.0, (0.80, 0.645, 0.545), holes=[canal_region()])
    A.mesh("sillares", walls(bp, FOUND, 0.0, tuple(BL)))
    A.deck("losas", inner_square(), 0.0, (0.80, 0.765, 0.70))
    cp = canal_poly()
    A.deck("water", cp, -1.2, (0.17, 0.25, 0.22))
    A.mesh("sillares", walls(cp, -1.9, 0.0, (0.72, 0.655, 0.565), hole=True))
    CR = (0.87, 0.80, 0.70)
    for k in range(27):                                      # pale bands of the paving, radial
        p = math.radians(6 + 168 * k / 26)
        if abs(p - math.pi / 2) < 0.16:
            continue
        a, b = P_ell(p, CO_A + 1.5, CO_B + 1.5, CO_C), P_ell(p, IN_A - 3.4, IN_B - 3.4)
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * 0.6
        A.up("losas", [((a - n)[0], 0.05, (a - n)[1]), ((a + n)[0], 0.05, (a + n)[1]), ((b + n)[0], 0.05, (b + n)[1]), ((b - n)[0], 0.05, (b - n)[1])], CR)
    for (a0, b0, c0), (a1, b1, c1) in (((CO_A + 0.9, CO_B + 0.9, CO_C), (CO_A + 2.6, CO_B + 2.6, CO_C)), ((IN_A - 5.2, IN_B - 5.2, CB), (IN_A - 3.8, IN_B - 3.8, CB))):
        T_ = np.linspace(0.02, math.pi - 0.02, 61)
        for s, t in zip(T_, T_[1:]):
            if abs((s + t) / 2 - math.pi / 2) < (0.19 if a0 < 110 else 0.33):
                continue
            q = [P_ell(s, a0, b0, c0), P_ell(t, a0, b0, c0), P_ell(t, a1, b1, c1), P_ell(s, a1, b1, c1)]
            A.up("losas", [(x, 0.05, z) for x, z in q], CR)
    # the ellipse of the central pavement and its net of lozenges
    E = lambda a, b, t: (a * math.cos(t), b * math.sin(t) + 3.0)
    T_ = np.linspace(0, 2 * math.pi, 73)
    for (a0, b0, a1, b1, c) in ((60, 27.5, 62.0, 29.3, (0.60, 0.56, 0.51)), (62.0, 29.3, 69, 35.5, (0.70, 0.68, 0.655))):
        for s, t in zip(T_, T_[1:]):
            A.up("losas", [(p[0], 0.05, p[1]) for p in (E(a0, b0, s), E(a0, b0, t), E(a1, b1, t), E(a1, b1, s))], c)
    for i in range(-24, 25):
        for j in range(-11, 12):
            if (i + j) % 2 == 0:
                x, z = i * 2.5, 3.0 + j * 2.5
                if (abs(x) + 1.3) ** 2 / 3600 + (abs(z - 3) + 1.3) ** 2 / 756 < 1 and math.hypot(x, z) > 14:
                    A.up("losas", [(x - 1.25, 0.05, z), (x, 0.05, z + 1.25), (x + 1.25, 0.05, z), (x, 0.05, z - 1.25)], (0.60, 0.555, 0.50))


def rail(run, c, post_mat, post_c, mat):
    """A balustrade along a polyline: rails, turned balusters and tiled posts."""
    acc = 0.0
    for k, (p, q) in enumerate(zip(run, run[1:])):
        L = math.dist(p, q)
        if L < 1e-6:
            continue
        with side(p, q):
            A.bx(mat, -L / 2, L / 2, 0, 0.2, -0.17, 0.17, c, "zZ")
            A.bx(mat, -L / 2, L / 2, 0.86, 1.0, -0.15, 0.15, c, "zZY")
            n = max(1, round(L / 1.5))
            for j in range(n):
                A.prism(mat, 0.13, 0.08, 0.2, 0.86, c, 3, -L / 2 + (j + 0.5) * L / n, 0, "")
            if k % 2 == 0:
                A.bx(post_mat, -L / 2 - 0.22, -L / 2 + 0.22, 0, 1.15, -0.22, 0.22, post_c, "xXzZY")
                if k % 4 == 0:
                    vase(-L / 2, 0, 1.15, 0.8, post_c, post_mat, 5)


def lamp(x, z, y=0.0):
    c = IRON * 1.6
    A.prism("hierro", 0.3, 0.22, y, y + 1.1, c, 6, x, z)
    A.prism("hierro", 0.11, 0.07, y + 1.1, y + 5.2, c, 5, x, z, "")
    A.prism("hierro", 0.2, 0.34, y + 5.2, y + 6.0, (0.80, 0.78, 0.68), 6, x, z, "")
    A.prism("hierro", 0.42, 0.0, y + 6.0, y + 6.7, c, 6, x, z, "b")


def canal_rails():
    for r, front in canal_runs():
        rail(r, *(((0.80, 0.80, 0.76), "azulejo", AZ * 1.15, "azulejo") if front else ((0.86, 0.755, 0.66), "ladrill", BR, "arenisca")))
    for k in range(17):
        p = math.radians(8 + 164 * k / 16)
        for a, b, c in ((CO_A + 1.4, CO_B + 1.4, CO_C), (CI_A - 1.6, CI_B - 1.6, CI_C)):
            x, z = P_ell(p, a, b, c)
            if not in_bridge(x, z, 1.5) and abs(x) > 18:
                lamp(x, z)
    for x in range(22, 90, 16):
        for s in (-1, 1):
            lamp(s * x, 45.0); lamp(s * x, 62.2)


def bridge(bx, bz, axis, L, W):
    H, S = 2.3, 12.0
    U = np.array(axis)
    f = lambda s: H * (1 - (2 * s / L) ** 2)
    top = [(s, f(s)) for s in np.linspace(-L / 2, L / 2, 17)]
    arch = [(S / 2 * math.cos(a), -1.9 + 3.2 * math.sin(a)) for a in np.linspace(math.pi, 0, 15)]
    V = np.array([-U[1], U[0]])
    for q in (-1, 1):
        n = V * q * W / 2
        a, b = np.array([bx, bz]) - U * L / 2 + n, np.array([bx, bz]) + U * L / 2 + n
        d = b - a
        if np.dot((-d[1], d[0]), n) < 0:
            a, b = b, a
        with side(tuple(a), tuple(b)):
            poly = [(-L / 2, -1.9)] + arch + [(L / 2, -1.9)] + top[::-1]
            A.flat("azulejo", poly, (0.70, 0.68, 0.55))
            A.strip("ladrill", [(x, y) for x, y in arch], [(x * 1.07, -1.9 + (y + 1.9) * 1.1) for x, y in arch], BL, 0.08)
            A.strip("azulejo", [(x * 1.07, -1.9 + (y + 1.9) * 1.1) for x, y in arch], [(x * 1.11, -1.9 + (y + 1.9) * 1.16) for x, y in arch], AZ, 0.06)
            A.strip("azulejo", [(x, y - 0.42) for x, y in top], [(x, y - 0.2) for x, y in top], AZ, 0.06)
            for x in np.linspace(-L / 2 + 0.9, -S / 2 - 0.2, 3):  # blue figures of the spandrels
                for s in (-1, 1):
                    y = f(x) - 1.35
                    A.flat("azulejo", [(s * x - 0.45, y), (s * x, y - 0.5), (s * x + 0.45, y), (s * x, y + 0.5)], AZ * 1.1, 0.04)
            A.strip("ladrill", [(x, y - 0.2) for x, y in top], top, BL, 0.12)
            for (x0, y0), (x1, y1) in zip(top, top[1:]):
                g = math.hypot(x1 - x0, y1 - y0)
                with at(0, (x0 + x1) / 2, -0.3, 0):
                    ym, sl = (y0 + y1) / 2, (y1 - y0) / (x1 - x0)
                    h = (x1 - x0) / 2
                    for w in (0.12, -0.12):
                        for lo, hi, c in ((0, 0.16, (0.86, 0.85, 0.80)), (0.86, 1.02, AZ * 1.2)):
                            A.add("azulejo", [(-h, ym - sl * h + lo, w), (h, ym + sl * h + lo, w), (h, ym + sl * h + hi, w), (-h, ym - sl * h + hi, w)], c, (0, 0, w))
                    A.up("azulejo", [(-h, ym - sl * h + 1.02, -0.12), (h, ym + sl * h + 1.02, -0.12), (h, ym + sl * h + 1.02, 0.12), (-h, ym - sl * h + 1.02, 0.12)], (0.86, 0.85, 0.80))
                    for k in (-0.33, 0, 0.33):
                        x = k * 2 * h
                        A.prism("azulejo", 0.14, 0.08, ym + sl * x + 0.12, ym + sl * x + 0.88, (0.74, 0.78, 0.84), 4, x, 0, "")
            for x in (-L / 2, -L / 4, 0, L / 4, L / 2):
                y = f(x)
                A.bx("azulejo", x - 0.25, x + 0.25, y, y + 1.2, -0.55, -0.05, (0.72, 0.66, 0.45), "xXzZY")
                if abs(x) < L / 2:
                    vase(x, -0.3, y + 1.2, 1.3, AZ * 1.2, "azulejo")
            for x in (-L / 2, L / 2):
                lamp(x, -0.3, 1.2)
    cw = lambda s, w, y: (bx + U[0] * s + V[0] * w, y, bz + U[1] * s + V[1] * w)
    for (x0, y0), (x1, y1) in zip(top, top[1:]):
        A.up("losas", [cw(x0, -W / 2, y0), cw(x1, -W / 2, y1), cw(x1, W / 2, y1), cw(x0, W / 2, y0)], (0.80, 0.665, 0.565))
    for (x0, y0), (x1, y1) in zip(arch, arch[1:]):
        A.add("ladrill", [cw(x0, -W / 2, y0), cw(x1, -W / 2, y1), cw(x1, W / 2, y1), cw(x0, W / 2, y0)], BD, (-(x0 + x1) * U[0], -2, -(x0 + x1) * U[1]))


def fountain():
    A.lat("azulejo", [(11.6, 0.0), (11.6, 0.35), (10.9, 0.35), (10.9, 0.12)], AZ, 48)
    A.lat("losas", [(10.9, 0.12), (8.6, 0.12)], (0.83, 0.79, 0.69), 48)
    A.lat("azulejo", [(8.6, 0.12), (8.5, 0.9), (7.6, 0.95), (7.5, 0.4)], (0.72, 0.72, 0.62), 48)
    A.prism("water", 7.6, 7.6, 0.3, 0.6, (0.33, 0.45, 0.43), 40)
    for k in range(24):
        t = 2 * math.pi * k / 24
        with at(math.degrees(t), 9.75 * math.sin(t), 9.75 * math.cos(t)):
            A.up("azulejo", [(-0.6, 0.18, 0), (0, 0.18, 0.7), (0.6, 0.18, 0), (0, 0.18, -0.7)], AZ if k % 2 else (0.78, 0.66, 0.40))
    for k in range(12):
        t = 2 * math.pi * k / 12
        x, z = 11.9 * math.sin(t), 11.9 * math.cos(t)
        A.prism("arenisca", 0.3, 0.25, 0, 0.9, BL, 6, x, z)
    A.lat("arenisca", [(2.6, 0.5), (2.5, 1.1), (1.2, 1.3), (0.7, 1.9), (0.7, 2.2)], BL, 14)
    A.lat("azulejo", [(0.7, 2.1), (1.7, 2.5), (1.75, 2.75), (0, 2.6)], AZG, 14)
    J = (1.0, 1.0, 1.0)
    for k in range(18):                                      # jets
        t = 2 * math.pi * k / 18
        d = np.array([math.sin(t), 0, math.cos(t)])
        P = [d * r + np.array([0, y, 0]) for r, y in ((6.4, 0.6), (5.0, 3.2), (3.4, 4.0), (2.0, 2.8))]
        for p, q, a, b in zip(P, P[1:], (0.07, 0.11, 0.15), (0.11, 0.15, 0.2)):
            A.limb("plaster", tuple(p), tuple(q), a * 0.6, b * 0.6, J, 3)
    for r, h in ((0.0, 9.0), (0.5, 7.0), (0.5, 6.0), (0.5, 6.6)):
        t = h * 2.1
        A.lat("plaster", [(0.1, 0), (0.17, h * 0.5), (0.24, h * 0.8), (0.0, h)], J, 5, r * math.sin(t), r * math.cos(t), 2.6)


# ── Trees, where the orthophoto shows them ──
def tree(x, z, h, r, s, y=0.0, c=(0.27, 0.37, 0.20)):
    c = arr(c) * rng.uniform(0.88, 1.12)
    A.limb("madera", (x, y - 1.5, z), (x, y + h * 0.5, z), 0.28, 0.16, (0.42, 0.35, 0.28), 5)
    if r < 2.6:
        A.clump(x, y + h * 0.38, z, r, c, s, 6, h * 0.62 / r / 1.6)
        return
    for k in range(3):
        a = 2.1 * k + s
        A.clump(x + 0.45 * r * math.cos(a), y + h * (0.4 + 0.08 * k), z + 0.45 * r * math.sin(a), r * 0.72, c * (0.92 + 0.08 * k), s + k, 5, 0.95)
    A.clump(x, y + h * 0.7, z, r * 0.6, c * 1.12, s + 5, 5, 0.9)


def trees():
    for i, x in enumerate((-82, -68, -55, -40, 25, 40, 54, 68)):
        tree(x, 44.6, 5.0, 2.1, 40 + i, PL)
    for i, d in enumerate((14, 27, 41, 58, 68, 112, 122, 139, 153, 166)):
        x, z = P_ell(math.radians(d), CI_A - 3.4, CI_B - 3.4, CI_C)
        if not in_bridge(x, z, 3.5):
            tree(x, z, 5.5 + i % 3, 2.3 + 0.5 * (i % 2), 60 + i, PL)
    rr = np.random.default_rng(7)
    for i, (x, z, r) in enumerate([(-122, 78, 6), (-108, 66, 5), (-100, 80, 6), (-92, 90, 6), (-80, 82, 6), (-68, 70, 5), (-57, 68, 5), (-46, 69, 5), (-36, 68, 5), (-27, 72, 5),
                                   (-26, 86, 6), (-40, 92, 5), (18, 72, 5.5), (22, 84, 6), (32, 70, 5), (36, 88, 6), (57, 67, 4), (68, 68, 4.5), (70, 84, 5.5), (84, 80, 6), (92, 70, 5), (100, 84, 6), (112, 80, 5),
                                   (124, 79, 6.5), (134, 84, 6), (146, 82, 7), (-134, 82, 6), (-146, 80, 6), (30, 100, 7), (48, 102, 7), (66, 100, 7), (88, 98, 7), (-60, 98, 7), (-84, 102, 7), (-104, 98, 7), (-30, 104, 7),
                                   (-112, -78, 6), (-124, -84, 6), (-102, -100, 5), (-136, -78, 6), (-150, -62, 6), (-128, -100, 7), (100, -106, 5.5), (66, -148, 6), (52, -136, 5), (86, -120, 5), (128, -88, 5), (-55, -150, 5), (-140, -112, 7), (-150, -136, 7)]):
        tree(x, z, 7 + r * 0.9 + rr.uniform(0, 2), r, 200 + 11 * i)


def both(*fs):
    """Build the right half and its mirror image."""
    keep = dict(A.D)
    A.D.clear()
    for f in fs:
        f()
    half = {k: tuple(list(x) for x in v) for k, v in A.D.items()}
    A.D.clear(); A.D.update(keep)
    for k, (V, F, C) in half.items():
        d = A.D.setdefault(k, ([], [], []))
        d[0].extend(V); d[1].extend(F); d[2].extend(C)
        d[0].extend(v * (-1, 1, 1) for v in V); d[1].extend(np.asarray(f)[:, ::-1] for f in F); d[2].extend(C)


def wings():
    a, b = PHI_P + DPHI_P, PHI_P - DPHI_P
    wing(phi_at_x(39.5, IN_A, IN_B), a, phi_at_x(39.5, OUT_A, OUT_B), a, 14)
    wing(b, phi_at_z(41.5, IN_A, IN_B), b, phi_at_z(41.5, OUT_A, OUT_B), 14)


def main():
    with at(0, 0, 0, PL):
        both(wings, puerta, tower, end_building, central_half)
        for f in (central, square, canal_rails, fountain):
            f()
        for b in BRIDGES:
            bridge(*b)
    trees()
    A.save("Q956018", FOOT, vary=0.06,
           join=dict(suelo="hormigon_claro", zinc="hormigon_claro", sillares="arenisca", plaster="marmol", madera="ladrill", tela="azulejo"))


if __name__ == "__main__":
    main()
