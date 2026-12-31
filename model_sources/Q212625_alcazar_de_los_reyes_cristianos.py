"""
Alcázar de los Reyes Cristianos (Q212625), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the fortress-palace that Alfonso XI finished in 1328; its towers and walls, the Patio Morisco with its
white galleries, the Hall of Mosaics and the excavated Patio de las Mujeres. Public domain.

Plan: OpenStreetMap relation 19024092 and its parts (© OpenStreetMap contributors, ODbL), checked on the PNOA
orthophoto. Heights: IGN terrain model and lidar surface, and photographs (Wikimedia Commons; see meta.json).
Axes: +Y up, the front with the Torre de los Leones faces +Z (326.9°), the gardens +X; y = 0 is the Patio Morisco.

    python model_sources/Q212625_alcazar_de_los_reyes_cristianos.py   -> models/Q212625/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402

QID = "Q212625"
arr = np.array
SAND = arr((0.90, 0.81, 0.665))
PALE = arr((0.92, 0.85, 0.72))
WORN = arr((0.82, 0.74, 0.62))
OCHRE = arr((0.92, 0.80, 0.61))
WHITE = arr((0.95, 0.945, 0.92))
TILE = arr((0.68, 0.55, 0.44))
SLAB = arr((0.62, 0.59, 0.53))
MARBLE = arr((0.88, 0.87, 0.83))
EARTH = arr((0.70, 0.62, 0.50))
BRICK = arr((0.86, 0.71, 0.56))
HEDGE = arr((0.20, 0.33, 0.15))
BED = arr((0.36, 0.38, 0.22))
WATER = arr((0.26, 0.47, 0.44))
DARK = arr((0.13, 0.11, 0.10))
WOOD = arr((0.36, 0.26, 0.18))
IRON = arr((0.16, 0.15, 0.15))
S_, C_, T_, P_, M_ = "sillares", "arenisca", "teja", "plaster", "mamposter"
FOUND, PIT = -5.0, -2.0
R = np.random.default_rng(1328)


# ── OpenStreetMap (© OpenStreetMap contributors, ODbL), in model metres, heading 326.9 ──────────────────────
OUTLINE = [(27.93, 34.94), (16.88, 34.22), (16.64, 35.15), (9.96, 34.47), (9.96, 33.53), (-3.76, 32.03),
           (-3.93, 32.87), (-9.92, 32.4), (-9.86, 31.36), (-19.97, 30.19), (-22.84, 29.87), (-26.3, 29.48),
           (-29.71, 29.1), (-30.03, 32.47), (-33.68, 35.43), (-37.8, 35.35), (-40.91, 32.45), (-40.46, 27.61),
           (-36.27, 24.55), (-32.72, 24.9), (-30.67, -3.39), (-30.76, -30.45), (-34.64, -30.41), (-34.25, -37.87),
           (-29.16, -37.97), (-28.81, -33.14), (-26.61, -33.05), (-26.45, -34.16), (27.86, -32.55), (28.65, -36.01),
           (31.78, -37.87), (34.92, -36.81), (36.66, -33.75), (35.29, -30.35), (32.49, -29.01), (31.57, -29.02),
           (31.4, -17.88), (30.69, 28.34), (32.75, 28.39), (37.15, 28.5), (36.37, 35.49), (32.53, 35.28)]
# the Patio de las Mujeres, with the one-storey room (way 1380140119) taken into the solid part
MUJERES = [(-5.55, 9.69), (-1.85, 10.12), (-0.86, 1.47), (0.57, -15.36), (-5.57, -15.88), (-4.63, -27.02),
           (-14.92, -27.89), (-14.81, -31.42), (-28.95, -31.89), (-29.4, -2.28), (-28.26, -2.18), (-29.22, 9.27),
           (-28.1, 9.37), (-28.72, 16.73), (-6.3, 18.62)]
ROOM = [(-0.86, 1.47), (-1.85, 10.12), (-5.55, 9.69), (-5.06, 3.89), (-4.83, 1.14)]
MORISCO = [(28.75, 24.39), (29.6, -17.88), (29.7, -21.39), (9.56, -23.36), (8.55, -12.85), (7.09, 1.47),
           (6.84, 3.47), (5.76, 16.53), (5.11, 22.07)]
LEONES = [(30.69, 28.34), (32.75, 28.39), (37.15, 28.5), (36.37, 35.49), (32.53, 35.28), (27.93, 34.94),
          (28.1, 32.48), (30.46, 32.74)]
BELFRY = [(-22.84, 29.87), (-26.3, 29.48), (-25.95, 26.27), (-22.49, 26.65)]
WING106 = [(-25.95, 26.27), (-26.3, 29.48), (-29.71, 29.1), (-29.36, 25.89)]
HOMENAJE_C, HOMENAJE_R = (-35.6, 30.0), 5.4                  # octagon round the OSM outline
INQ_C, INQ_R = (32.3, -33.3), 4.45                            # round tower
PALOMA = [(-28.85, -30.4), (-34.64, -30.41), (-34.25, -37.87), (-29.16, -37.97)]
PONDS = [[(19.07, -8.68), (13.4, -8.73), (13.51, -12.58), (19.07, -12.46)],
         [(18.45, 16.95), (18.5, 13.14), (12.88, 13.06), (12.83, 16.86)]]
FOUNTAIN = (15.44, 2.26)
PARTERRES = [
    [(26.31, 16.71), (20.48, 16.7), (20.75, 10.96), (16.61, 10.91), (16.3, 3.79), (17.65, 2.78), (26.8, 2.7)],
    [(5.76, 16.53), (10.57, 16.6), (10.42, 11.0), (14.84, 10.93), (14.62, 4.26), (13.61, 3.32), (6.84, 3.47)],
    [(16.55, 0.12), (17.66, 1.33), (26.38, 1.22), (26.84, -12.95), (20.95, -12.84), (20.88, -6.72), (16.84, -6.77)],
    [(8.56, -12.85), (11.1, -12.95), (11.06, -6.73), (14.41, -6.81), (14.32, -0.02), (13.24, 1.33), (7.09, 1.47)],
]
RUINS = [  # the walls of the Almohad palace in the Patio de las Mujeres
    [(-13.45, 13.28), (-17.17, 12.95), (-16.44, 8.8)], [(-13.2, 10.63), (-13.45, 13.28), (-10.01, 13.42)],
    [(-10.36, 8.6), (-10.37, 10.73), (-13.2, 10.63), (-13.17, 8.69)],
    [(-16.54, 5.29), (-16.44, 8.8), (-13.17, 8.69), (-10.36, 8.6), (-6.13, 8.46)],
    [(-6.39, 5.6), (-16.54, 5.29), (-20.62, 5.16), (-20.7, 6.79), (-25.98, 6.37), (-25.89, 0.61)],
    [(-24.84, 0.5), (-20.92, 0.59), (-11.91, 1.1)],
    [(-20.46, -16.97), (-9.1, -16.08), (-9.34, -9.64), (-9.62, -5.33), (-15.93, -5.59)],
    [(-20.58, -10.33), (-9.34, -9.64)],
    [(-24.96, -11.7), (-24.94, -8.27), (-24.84, 0.5), (-24.81, 3.07), (-20.98, 3.11), (-20.92, 0.59), (-20.81, -4.7)],
    [(-20.43, -18.75), (-29.84, -19.03)], [(-20.56, -11.69), (-24.96, -11.7), (-29.91, -11.7)],
    [(-29.81, -23.82), (-21.11, -23.38), (-20.35, -23.33), (-20.43, -18.75), (-20.46, -16.97), (-20.56, -11.69),
     (-20.58, -10.33), (-20.62, -8.23), (-24.94, -8.27), (-29.93, -8.32)],
]

def ngon(cx, cz, r, n, a0=0.0):
    return [(cx + r * math.cos(a0 + 2 * math.pi * k / n), cz + r * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]


def mix(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def merlons(a, b, y, wd=0.95, gap=0.6, h=1.05, cap_h=0.75, th=0.6, c=PALE, step=0.0):
    """Merlons with their pyramids on the edge a -> b."""
    L = math.dist(a, b)
    if L < 1.0:
        return
    with A.side(a, b):
        A.merlons(C_, -L / 2, L / 2, y, h, wd, gap, th, c * R.uniform(0.95, 1.03), 0.0, cap_h)


def walls(ring, y0, y1, c, mat=C_, ops=None, skip=()):
    """The outer faces of a ring; ops[i] = the openings of side i, [(op, depth, colour of the pane)]."""
    for i, (a, b, L) in enumerate(A.sides(ring)):
        if i in skip:
            continue
        with A.side(a, b):
            al = (ops or {}).get(i, [])
            A.wall(mat, -L / 2, L / 2, y0, y1, c, 0, [o[0] for o in al])
            for o, d, pane in al:
                A.recess(mat, o, d, c * 0.93, pane, 0)


def find(ring, p):
    """The side of the ring (as A.sides numbers them) nearest to the point p, and where p falls on it."""
    best = None
    for i, (a, b, L) in enumerate(A.sides(ring)):
        t = min(1, max(0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / L ** 2))
        d = math.dist(p, mix(a, b, t))
        if best is None or d < best[0]:
            best = (d, i, a, b, L, (t - 0.5) * L)
    return best[1:]


# ── The curtain walls ────────────────────────────────────────────────────────────────────────────────────────
OCT = ngon(-35.6, 30.0, 5.4, 8, math.pi / 8)
INQ = ngon(32.3, -33.3, 4.35, 16)
TURRET = [(27.93, 34.94), (28.1, 32.3), (31.6, 32.4), (31.4, 35.2)]
NORTH = [(28.0, 34.9), (16.88, 34.22), (16.64, 35.15), (9.96, 34.47), (9.96, 33.53), (-3.76, 32.03), (-3.93, 32.87),
         (-9.92, 32.4), (-9.86, 31.36), (-19.97, 30.19), (-22.8, 29.87)][::-1]
WEST = [(31.45, -29.0), (31.4, -17.88), (30.69, 28.34)]                      # towards the gardens
EAST = [(-32.72, 24.9), (-31.9, 12.0), (-30.67, -3.39), (-30.7, -17.0), (-30.76, -30.45)]    # the street
SOUTH = [(28.2, -32.55), (-16.0, -33.8), (-26.45, -34.16), (-26.61, -33.05), (-29.0, -33.1)]


def curtain(line, tops, th, low, c, parapet=None, step=False, mat=S_):
    """A wall along a line (its outside on the right as A.side sees it), th thick, with its walk behind the merlons."""
    n = len(line) - 1
    for i, (p, q) in enumerate(zip(line, line[1:])):
        L = math.dist(p, q)
        t0, t1 = tops[i], tops[i + 1]
        with A.side(p, q):
            cc = c * R.uniform(0.96, 1.03)
            if step:                                   # it goes down in steps, as the street does
                k = max(1, round(abs(t0 - t1) / 0.7)) if abs(t0 - t1) > 0.3 else 1
                for j in range(k):
                    u0, u1 = -L / 2 + L * j / k, -L / 2 + L * (j + 1) / k
                    t = t0 + (t1 - t0) * (j + 0.5) / k
                    A.rect(mat, u0, u1, FOUND, t, cc)
                    A.bx(C_, u0, u1, low, t, -th, 0, cc * 0.96, "xXzY")
            else:
                A.wall(mat, -L / 2, L / 2, FOUND, t0, cc)
                A.bx(C_, -L / 2, L / 2, low, t0, -th, 0, cc * 0.96, "z" + ("x" if i == 0 else "") + ("X" if i == n - 1 else ""))
                A.up("losas", [(-L / 2, t0, -th), (L / 2, t0, -th), (L / 2, t0, 0), (-L / 2, t0, 0)], cc * 0.92)
                if L > 2:
                    A.bx(C_, -L / 2, L / 2, t0 - 0.35, t0 - 0.12, 0, 0.1, PALE, "ZYy")
        if parapet and L > 2:
            merlons(p, q, t0)


def enclosure():
    curtain(NORTH, [11.0] * len(NORTH), 2.6, 0.0, SAND, True)
    # the slits and the wide buttresses of the front, and the band of ochre behind the walk
    for x, z in ((23.0, 34.6), (13.3, 34.9), (3.0, 32.8), (-7.0, 32.7)):
        i = min(range(len(NORTH) - 1), key=lambda k: math.dist(mix(NORTH[k], NORTH[k + 1], 0.5), (x, z)))
        with A.side(NORTH[i], NORTH[i + 1]):
            A.rect("stone", -0.1, 0.1, 8.2, 9.3, DARK, 0.03)
    curtain(WEST[::-1], [7.8, 7.8, 7.8], 1.9, 0.0, WORN * (1.06, 1.05, 1.03), True, mat=M_)
    a, b = WEST[2], WEST[1]
    L = math.dist(a, b)
    for s, (p, q) in enumerate(((a, b), (b, a))):       # the small door of the garden and the walled-up arch beside it
        with A.side(p, q):
            w = 0.0 if s == 0 else 1.9
            for u, wd, ap, c in ((6.0, 1.2, 4.4, DARK), (10.0, 3.2, 5.6, SAND * 0.93)):
                u = u if s == 0 else -u
                if s and wd > 2:
                    continue
                g = [(u - wd / 2, 1.6 if s == 0 else 0.1), (u + wd / 2, 1.6 if s == 0 else 0.1)]
                h = [(u + wd / 2 * math.cos(t), ap - wd / 2 + wd / 2 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
                A.flat(C_, g + h, c, w + 0.03)
                k = 1 + 0.5 / wd
                A.strip(C_, h, [(u + wd / 2 * k * math.cos(t), ap - wd / 2 + wd / 2 * k * math.sin(t)) for t in np.linspace(0, math.pi, 9)], PALE, w + 0.05)
    curtain(EAST[::-1], [6.6, 8.6, 10.4, 12.6, 13.4], 1.7, PIT - 0.5, SAND * (0.97, 0.965, 0.96), step=True, mat=M_)
    curtain(SOUTH[1:], [7.4, 6.8, 6.2, 5.6], 1.5, PIT - 0.5, WORN, step=True, mat=M_)
    a, b = SOUTH[0], SOUTH[1]                            # the south front of the range, with the Baroque door
    L = math.dist(a, b)
    with A.side(a, b):
        A.rect(M_, -L / 2, L / 2, FOUND, 6.0, SAND * 0.97)
        A.bx(C_, -L / 2, L / 2, 5.85, 6.1, 0, 0.12, PALE, "ZYyxX")
        wins = [A.op(u, 0.9, 7.0, 8.4, 0) for u in (8.0, 1.0, -6.5, -14.0)]
        A.wall(P_, -L / 2, L / 2 - 12.5, 6.0, 10.2, PALE * (0.97, 0.97, 0.97), 0, wins)
        for o in wins:
            A.recess(P_, o, 0.4, PALE * 0.85, DARK, 0)
        A.rect(P_, L / 2 - 12.5, L / 2, 6.0, 10.2, PALE * 1.02, 0.0)
        A.bx(T_, -L / 2, L / 2, 10.05, 10.25, 0, 0.45, TILE, "ZYyxX")
        # the door: two columns on pedestals, entablature with its urns, a balcony over it
        d = L / 2 - 6.6
        A.rect(P_, d - 2.7, d + 2.7, -2.0, 6.0, PALE * 0.97, 0.06)
        A.rect("madera", d - 1.15, d + 1.15, -2.0, 2.5, arr((0.33, 0.33, 0.32)), 0.12)
        for s in (-1, 1):
            A.bx(C_, d + s * 1.95 - 0.45, d + s * 1.95 + 0.45, -2.0, -0.7, 0.06, 0.95, PALE, "xXZY")
            A.lat("stone", [(0.34, -0.7), (0.34, -0.55), (0.27, -0.5), (0.24, 2.6), (0.36, 2.75), (0.36, 2.95)], arr((0.72, 0.67, 0.60)), 10, d + s * 1.95, 0.52)
            A.bx(C_, d + s * 1.95 - 0.35, d + s * 1.95 + 0.35, 4.0, 4.6, 0.1, 0.8, PALE, "xXZY")
            A.lat(C_, [(0.16, 4.6), (0.26, 4.85), (0.1, 5.1), (0.13, 5.25), (0, 5.4)], PALE, 8, d + s * 1.95, 0.45)
        A.bx(C_, d - 2.5, d + 2.5, 2.95, 3.55, 0.06, 0.95, PALE * 0.98, "xXZYy")
        A.bx(C_, d - 2.75, d + 2.75, 3.55, 3.95, 0.06, 1.15, PALE * 1.03, "xXZYy")
        A.rect("vidrio", d - 0.8, d + 0.8, 4.0, 6.6, DARK * 1.3, 0.1)
        for y in (4.05, 4.95):
            A.bx("hierro", d - 1.55, d + 1.55, y, y + 0.05, 1.0, 1.05, IRON, "ZzYy")
        for k in range(15):
            A.bx("hierro", d - 1.5 + k * 0.214, d - 1.47 + k * 0.214, 4.1, 4.95, 1.01, 1.04, IRON, "xXZz")
        # the round niche beside the door, once a gate
        n = L / 2 - 1.7
        A.flat(M_, [(n - 1.1, -1.6), (n + 1.1, -1.6)] + [(n + 1.1 * math.cos(t), 1.6 + 1.1 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], SAND * 0.75, 0.04)


# ── The towers ───────────────────────────────────────────────────────────────────────────────────────────────
def towers():
    L0 = [(28.15, 28.34), (37.15, 28.5), (36.37, 35.49), (28.0, 34.95)]
    top, hi = 18.4, 21.2
    i, a, b, L, u = find(L0, (33.2, 35.4))
    walls(L0, FOUND, top, SAND, ops={i: [(A.op(u, 2.6, 3.0, 6.9, 1.7), 1.1, DARK * 1.2)]})
    with A.side(a, b):                                   # the pointed door towards the square, in its frame
        o = A.op(u, 2.6, 3.0, 6.9, 1.7)
        A.band(C_, o, 0.55, PALE * 1.02, 0.06)
        A.rect("stone", u - 0.12, u + 0.12, 13.0, 14.2, DARK, 0.03)
    A.deck("losas", A.grow(L0, -0.1), top, SAND * 0.9)
    walls(TURRET, top, hi, SAND * 1.01)
    A.deck("losas", TURRET, hi, SAND * 0.9)
    for ring, y in ((L0, 15.6), (L0, top - 0.7), (TURRET, hi - 0.7)):
        for a, b, L in A.sides(ring):
            with A.side(a, b):
                A.bx(C_, -L / 2 - 0.2, L / 2 + 0.2, y, y + 0.28, 0, 0.2, PALE, "xXZYy")
    for a, b, L in A.sides(L0):
        merlons(a, b, top, 0.9, 0.62, 0.95, 0.75)
    for a, b, L in A.sides(TURRET):
        merlons(a, b, hi, 0.8, 0.5, 0.95, 0.75, 0.5)
    for a, b, L in A.sides(L0):
        with A.side(a, b):
            for v, y in ((-1.4, 12.2), (1.9, 14.0)):
                A.rect("stone", v - 0.11, v + 0.11, y, y + 1.1, DARK, 0.03)
            for s in (-1, 1):                            # the lions that give the tower its name
                A.bx(C_, s * (L / 2 - 0.25) - 0.17, s * (L / 2 - 0.25) + 0.17, top - 0.55, top - 0.15, 0.1, 1.0, WORN, "xXZYy")
    # Torre del Homenaje: eight faces, crosses of light, spouts under the merlons
    top = 19.6
    walls(OCT, FOUND, top, SAND * 1.0)
    A.deck("losas", OCT, top, SAND * 0.88)
    for k, (a, b, L) in enumerate(A.sides(OCT)):
        with A.side(a, b):
            A.bx(C_, -L / 2, L / 2, top - 0.55, top - 0.3, 0, 0.16, PALE, "ZYy")
            A.bx(C_, -0.12, 0.12, top - 1.1, top - 0.8, 0, 0.6, WORN, "xXZYy")
            for y in (7.2, 13.8):
                A.rect("stone", -0.1, 0.1, y, y + 1.3, DARK, 0.03)
                if y < 8:
                    A.rect("stone", -0.35, 0.35, y + 0.75, y + 0.93, DARK, 0.035)
        merlons(a, b, top, 0.85, 0.6, 0.95, 0.0, 0.55)
    # Torre de la Inquisición: round, its top corbelled out in eight worn faces
    walls(INQ, FOUND, 11.6, WORN * 1.04, S_)
    up = ngon(32.3, -33.3, 4.95, 8, math.pi / 8)
    lo = ngon(32.3, -33.3, 4.36, 8, math.pi / 8)
    for (a, b), (e, f) in zip(zip(lo, lo[1:] + lo[:1]), zip(up, up[1:] + up[:1])):
        m = arr(((a[0] + b[0]) / 2 - 32.3, 0, (a[1] + b[1]) / 2 + 33.3))
        A.add(C_, [(a[0], 11.2, a[1]), (b[0], 11.2, b[1]), (f[0], 12.1, f[1]), (e[0], 12.1, e[1])], WORN * 0.85, m - (0, 3, 0))
    walls(up, 12.1, 14.4, WORN * 1.02, S_)
    inn = ngon(32.3, -33.3, 4.2, 8, math.pi / 8)
    for a, b, L in A.sides(inn):
        with A.side(b, a):
            A.rect(C_, -L / 2, L / 2, 13.2, 14.4, WORN * 0.9)
    A.deck("losas", inn, 13.2, SAND * 0.88)
    A.deck(C_, up, 14.4, WORN * 1.05, [inn])
    for a, b, L in A.sides(up):
        with A.side(a, b):
            for v in (-0.9, 0.9):
                A.rect("stone", v - 0.09, v + 0.09, 13.0, 14.0, DARK, 0.03)
    # Torre de la Paloma: plain and square, open above
    walls(PALOMA, FOUND, 11.2, PALE * 0.98, S_)
    pin = A.grow(PALOMA, -0.8)
    A.deck(C_, PALOMA, 11.2, PALE * 1.02, [pin])
    for a, b, L in A.sides(pin):
        with A.side(b, a):
            A.rect(C_, -L / 2, L / 2, 9.6, 11.2, PALE * 0.9)
    A.deck("losas", pin, 9.6, SAND * 0.85)


def belfry():
    B = [(-22.6, 29.9), (-26.4, 29.5), (-26.0, 25.7), (-22.2, 26.1)]
    cx, cz = (sum(p[k] for p in B) / 4 for k in (0, 1))
    walls(B, FOUND, 17.2, WORN * 1.03)
    A.deck(C_, B, 17.2, PALE)
    with A.side(B[0], B[1]):                             # the rose
        A.disc("stone", 0, 12.3, 0.55, DARK, 0.03, 14)
        for k in range(4):
            t = k * math.pi / 4
            A.bar(C_, (-0.5 * math.cos(t), 12.3 - 0.5 * math.sin(t)), (0.5 * math.cos(t), 12.3 + 0.5 * math.sin(t)), 0.1, PALE, 0.06)
    U = [(cx + (x - cx) * 0.86, cz + (z - cz) * 0.86) for x, z in B]
    for a, b, L in A.sides(U):                           # the bell chamber, an arch on each side
        with A.side(a, b):
            o = A.op(0, 1.7, 18.2, 20.8, 0.85)
            A.wall("ladrill", -L / 2, L / 2, 17.2, 21.6, BRICK, 0, [o])
            A.recess("ladrill", o, 0.5, BRICK * 0.9, DARK, 0, pane=False)
            A.band("ladrill", o, 0.2, BRICK * 1.05, 0.05)
            A.bx(C_, -L / 2 - 0.15, L / 2 + 0.15, 21.35, 21.6, 0, 0.18, PALE, "xXZYy")
            for k in range(8):
                A.bx("hierro", -0.75 + k * 0.21, -0.72 + k * 0.21, 18.2, 19.0, -0.3, -0.27, IRON, "xXZz")
    A.deck(C_, U, 18.2, PALE * 0.8)
    A.prism("bronce", 0.5, 0.32, 19.1, 19.9, arr((0.30, 0.30, 0.24)), 10, cx, cz)
    E = A.grow(U, 0.4)
    for a, b, L in A.sides(E):
        m = arr(((a[0] + b[0]) / 2 - cx, 2.4, (a[1] + b[1]) / 2 - cz))
        A.add(T_, [(a[0], 21.6, a[1]), (b[0], 21.6, b[1]), (cx, 23.3, cz)], TILE, m)
    A.limb("hierro", (cx, 23.2, cz), (cx, 25.0, cz), 0.05, 0.03, IRON, 4)
    A.ball("hierro", cx, 23.5, cz, 0.16, IRON)
    # the lantern dome of the chapel behind it
    x, z = -25.3, 19.6
    A.prism(P_, 1.35, 1.35, 9.0, 17.0, PALE, 8, x, z)
    A.lat(C_, [(1.5, 17.0), (1.62, 17.2), (1.5, 17.35), (1.4, 17.4), (1.25, 18.1), (0.85, 18.7), (0.3, 19.05), (0.22, 19.5), (0, 19.8)], PALE * 1.02, 14, x, z)
    for k in range(8):
        with A.at(k * 45, x=x, z=z):
            A.rect("vidrio", -0.22, 0.22, 15.0, 16.3, DARK, 1.37)


# ── The ranges ───────────────────────────────────────────────────────────────────────────────────────────────
def roof(q, y, h, ends=(0, 0), wall=None, c=TILE, over=0.4):
    """A gabled or hipped roof on a quad, with its ridge and its gables."""
    r0, r1 = A.hip(T_, q, y, h, c * R.uniform(0.96, 1.04), ends)
    A.limb(T_, (r0[0], y + h, r0[1]), (r1[0], y + h, r1[1]), 0.18, 0.18, c * 1.08, 4)
    for e, p, s, r in ((ends[0], q[0], q[3], r0), (ends[1], q[1], q[2], r1)):
        if e == 0 and wall is not None:
            o = arr((r[0] - (r0[0] + r1[0]) / 2, 0, r[1] - (r0[1] + r1[1]) / 2))
            A.add(P_, [(p[0], y, p[1]), (s[0], y, s[1]), (r[0], y + h, r[1])], wall, o)


def slopes(e0, e1, r0, r1, y, yr, c=TILE):
    """One slope between an eave e0-e1 and a ridge r0-r1."""
    A.up(T_, [(e0[0], y, e0[1]), (e1[0], y, e1[1]), (r1[0], yr, r1[1]), (r0[0], yr, r0[1])], c * R.uniform(0.95, 1.04))


def hall():
    """The chapel, now Hall of Mosaics: two storeys over the Patio de las Mujeres, with its gabled roof."""
    H = [(-21.0, 16.6), (-3.4, 18.4), (-3.4, 29.3), (-21.0, 27.4)]
    i, a, b, L, _ = find(H, (-12, 17.5))
    ar = [(A.op(-L / 2 + (k + 0.5) * L / 5, 2.3, PIT, 3.9, 0.95), 1.4, DARK * 1.6) for k in range(5)]
    j = find(H, (-3.4, 24))[0]
    walls(H, PIT - 0.5, 7.0, OCHRE * (1.0, 1.05, 1.18), P_, {i: ar})
    wins = [(A.op(-L / 2 + (k + 0.5) * L / 5, 1.3, 8.0, 10.6, 0), 0.35, DARK * 1.5) for k in range(5)]
    walls(H, 7.0, 13.0, OCHRE * (1.0, 1.05, 1.18), P_, {i: wins, j: [(A.op(0.8, 1.2, 11.2, 12.7, 0), 0.3, DARK)]})
    with A.side(a, b):
        A.bx(P_, -L / 2, L / 2, 6.7, 7.0, 0, 0.18, PALE, "xXZYy")
        A.bx(P_, -L / 2, L / 2, 12.75, 13.0, 0, 0.3, PALE, "xXZYy")
        for k in range(5):
            u = -L / 2 + (k + 0.5) * L / 5
            A.band(P_, ar[k][0], 0.3, WHITE, 0.05)
            A.bx(P_, u - 0.9, u + 0.9, 10.7, 10.95, 0, 0.14, WHITE, "xXZYy")
            A.disc("vidrio", u, 11.9, 0.42, DARK * 1.4, 0.03, 12)
            A.ring(P_, u, 11.9, 0.42, 0.6, WHITE, 0.05)
            for g in range(6):
                A.bx("hierro", u - 0.6 + g * 0.23, u - 0.57 + g * 0.23, 8.0, 8.95, 0.05, 0.08, IRON, "xXZ")
            A.bx("hierro", u - 0.65, u + 0.65, 8.93, 8.98, 0.04, 0.09, IRON, "ZYy")
    roof([(-21.35, 16.2), (-3.05, 18.0), (-3.05, 29.7), (-21.35, 27.8)], 13.0, 3.6, (0, 0), OCHRE * (1.0, 1.05, 1.18))
    with A.side(H[2], H[1]):
        for v in (-0.8, 0.8):
            A.rect("vidrio", v - 0.3, v + 0.3, 14.0, 14.9, DARK, 0.42)
    # the low house between it and the tower
    G = [(-30.9, 16.2), (-21.0, 16.7), (-21.0, 25.6), (-31.2, 25.2)]
    walls(G, PIT - 0.5, 9.0, SAND, C_)
    A.deck("losas", G, 9.0, SLAB)


def ranges():
    # the front range of the Patio Morisco: white wall, a roof of slabs sloping up to the walk behind the merlons
    fr = [(29.0, 24.39), (5.0, 22.07), (4.6, 30.6), (28.6, 32.4)]
    pa, pb = fr[0], fr[1]
    i, a, b, L, _ = find(fr, mix(pa, pb, 0.5))
    n = 7
    ar = [(A.op(-L / 2 + (k + 0.5) * L / n, 2.0, 0, 3.1, 1.0), 2.6, DARK * 1.7) for k in range(n)]
    up = [(A.op(-L / 2 + t * L, w, y0, y1, r), 0.4, pane) for t, w, y0, y1, r, pane in ((0.22, 0.95, 4.6, 6.4, 0, WOOD), (0.55, 1.1, 4.4, 6.9, 0.45, DARK), (0.85, 0.8, 5.2, 6.4, 0, DARK))]
    with A.side(a, b):
        A.wall(P_, -L / 2, L / 2, 0, 3.9, WHITE, 0, [o[0] for o in ar])
        A.wall(P_, -L / 2, L / 2, 3.9, 7.8, WHITE, 0, [o[0] for o in up])
        for o, d, c in ar + up:
            A.recess(P_, o, d, WHITE * 0.82, c, 0)
        A.bx(T_, -L / 2, L / 2, 7.7, 7.9, 0, 0.3, TILE, "ZYy")
    A.up("losas", [(fr[0][0], 7.9, fr[0][1]), (fr[1][0], 7.9, fr[1][1]), (fr[2][0], 9.2, fr[2][1]), (fr[3][0], 9.2, fr[3][1])], SLAB)
    with A.side(fr[3], fr[2]):
        W = math.dist(fr[2], fr[3])
        A.rect(P_, -W / 2, W / 2, 9.1, 11.0, OCHRE)
    A.bx(P_, -3.4, 4.9, 6.0, 11.0, 19.0, 31.0, OCHRE * (1, 1.04, 1.12), "xXzY")
    # the range between the two courtyards
    w0, w1 = (5.11, 22.07), (9.56, -23.36)
    e = [(-1.2, 21.0), (-0.9, 1.47), (0.57, -15.36), (0.6, -27.5)]
    L = math.dist(w0, w1)
    n = 11
    with A.side(*orient(w0, w1, (30, 0))):
        ar = [(A.op(-L / 2 + (k + 0.5) * L / n, 2.7, 0, 3.4, 1.35), 2.6, DARK * 1.8) for k in range(n)]
        up = [(A.op(-L / 2 + (k + 0.5) * L / 6, 0.95, 4.6, 7.4, 0.475), 0.4, DARK * 1.3) for k in range(6)]
        sm = [(A.op(-L / 2 + (k + 1) * L / 6, 0.5, 6.4, 7.0, 0), 0.3, DARK) for k in range(5)]
        A.wall(P_, -L / 2, L / 2, 0, 4.0, WHITE, 0, [o[0] for o in ar])
        A.wall(P_, -L / 2, L / 2, 4.0, 8.6, WHITE, 0, [o[0] for o in up + sm])
        for o, d, c in ar + up + sm:
            A.recess(P_, o, d, WHITE * 0.82, c, 0)
        A.bx(T_, -L / 2, L / 2, 8.45, 8.65, 0, 0.35, TILE, "ZYy")
    for p, q in zip(e, e[1:]):
        l = math.dist(p, q)
        with A.side(*orient(p, q, (-30, 0))):
            o = [A.op(u, 0.8, 5.0, 6.6, 0) for u in np.arange(-l / 2 + 2.5, l / 2 - 1.5, 4.2)]
            A.wall(C_, -l / 2, l / 2, PIT - 0.5, 8.6, SAND * 1.02, 0, o)
            for k in o:
                A.recess(C_, k, 0.35, SAND * 0.8, DARK, 0)
    rg = [(1.9, 21.4), (2.9, 1.5), (4.3, -15.0), (5.1, -28.6)]
    ed = [(-1.6, 21.0), (-1.3, 1.47), (0.2, -15.4), (0.5, -28.0)]
    wd = [(5.5, 22.0), (7.45, 1.5), (9.1, -15.0), (9.9, -23.3)]
    for k in range(3):
        slopes(ed[k], ed[k + 1], rg[k], rg[k + 1], 8.6, 11.6)
        slopes(wd[k], wd[k + 1], rg[k], rg[k + 1], 8.6, 11.6)
    A.limb(T_, (*rg[0][:1], 11.6, rg[0][1]), (rg[1][0], 11.6, rg[1][1]), 0.18, 0.18, TILE * 1.08, 4)
    A.limb(T_, (rg[1][0], 11.6, rg[1][1]), (rg[3][0], 11.6, rg[3][1]), 0.18, 0.18, TILE * 1.08, 4)
    # the room of one storey that stands into the excavation, and the paved terrace at its south end
    walls(ROOM, PIT - 0.5, 6.4, SAND * 1.03, M_)
    m = [(-0.9, 1.3), (-1.7, 10.2), (-5.75, 9.8), (-5.0, 1.0)]
    A.up(T_, [(m[0][0], 7.7, m[0][1]), (m[1][0], 7.7, m[1][1]), (m[2][0], 6.4, m[2][1]), (m[3][0], 6.4, m[3][1])], TILE)
    for p, q in ((m[1], m[2]), (m[3], m[0])):
        hi, lo = (p, q) if p[0] > q[0] else (q, p)
        A.add(M_, [(hi[0], 6.4, hi[1]), (lo[0], 6.4, lo[1]), (hi[0], 7.7, hi[1])], SAND, (0, 0, 1 if p is m[1] else -1))
    # the range of the south front
    s0, s1 = (9.56, -23.36), (29.7, -21.39)
    L = math.dist(s0, s1)
    with A.side(*orient(s0, s1, (20, 0))):
        ar = [(A.op(u, 2.5, 0, 3.6, 1.25), 2.8, DARK * 1.8) for u in (-7.4, 0.0, 6.4)]
        up = [(A.op(-0.6, 1.2, 4.4, 7.6, 0.6), 0.4, DARK * 1.3)] + [(A.op(u, 0.55, 6.6, 7.2, 0), 0.3, DARK) for u in (-7.5, -4.0, 3.4, 7.2)]
        A.wall(P_, -L / 2, L / 2, 0, 4.1, WHITE, 0, [o[0] for o in ar])
        A.wall(P_, -L / 2, L / 2, 4.1, 8.6, WHITE, 0, [o[0] for o in up])
        for o, d, c in ar + up:
            A.recess(P_, o, d, WHITE * 0.82, c, 0)
        A.bx(T_, -L / 2, L / 2, 8.45, 8.65, 0, 0.35, TILE, "ZYy")
    r0, r1 = (-15.9, -30.6), (29.4, -29.4)
    slopes((9.5, -23.0), (30.0, -21.0), (5.1, -30.1), r1, 8.6, 12.2)
    slopes((-15.9, -34.2), (29.6, -32.9), r0, r1, 10.2, 12.2)
    slopes((-15.9, -27.6), (0.5, -27.2), r0, (5.1, -30.1), 8.6, 12.2)
    A.up(T_, [(0.5, 8.6, -28.0), (5.1, 11.6, -28.6), (5.1, 12.2, -30.1), (0.5, 8.6, -27.2)], TILE)
    A.up(T_, [(9.7, 8.6, -23.1), (5.1, 11.6, -28.6), (5.1, 12.2, -30.1)], TILE)
    A.limb(T_, (r0[0], 12.2, r0[1]), (r1[0], 12.2, r1[1]), 0.18, 0.18, TILE * 1.08, 4)
    with A.side(*orient((-15.9, -33.8), (-15.9, -27.8), (-30, -30))):
        A.rect(P_, -3.0, 3.0, PIT - 0.5, 8.6, PALE)
    A.add(P_, [(-15.9, 8.6, -27.6), (-15.9, 8.6, -34.0), (-15.9, 10.2, -34.0), (-15.9, 12.2, -30.6)], PALE, (-1, 0, 0))
    with A.side(*orient((-15.9, -27.9), (0.6, -27.4), (-5, 0))):
        o = [A.op(u, 2.2, 1.2, 4.2, 1.1) for u in (-6.0, -2.2, 1.6, 5.4)]
        A.wall("ladrill", -8.25, 8.25, PIT - 0.5, 8.6, BRICK, 0, o)
        for k in o:
            A.recess("ladrill", k, 1.0, BRICK * 0.85, DARK * 1.6, 0)
    with A.side(*orient((29.5, -33.0), (30.0, -21.2), (60, -27))):
        A.rect(M_, -5.9, 5.9, 0, 8.6, WORN)
        A.flat(M_, [(-5.9, 8.6), (5.9, 8.6), (5.9, 10.2), (2.3, 12.2)], WORN)
    A.deck("losas", [(28.8, -20.5), (31.4, -20.5), (31.4, -33.0), (28.8, -33.0)][::-1], 7.7, SLAB)


def orient(p, q, to):
    """p, q in the order that makes A.side look towards the point 'to'."""
    n = (-(q[1] - p[1]), q[0] - p[0])
    m = mix(p, q, 0.5)
    return (p, q) if n[0] * (to[0] - m[0]) + n[1] * (to[1] - m[1]) > 0 else (q, p)


# ── The courtyards ───────────────────────────────────────────────────────────────────────────────────────────
def patio_mujeres():
    ring = [(-0.9, 1.4), (0.57, -15.36), (0.6, -27.4), (-15.9, -27.9), (-15.9, -33.8), (-26.4, -33.6), (-30.4, -33.0), (-30.7, -3.4), (-32.0, 12.0), (-31.6, 16.5), (-3.4, 18.7), (-1.2, 18.7)]
    A.deck("suelo", ring if A.ring_area(ring) > 0 else ring[::-1], PIT, EARTH)
    for P in RUINS:                                      # the walls of the Almohad palace, left at uneven heights
        for a, b in zip(P, P[1:]):
            L = math.dist(a, b)
            n = max(1, round(L / 2.4))
            with A.side(a, b):
                for k in range(n):
                    h = PIT + R.uniform(0.6, 1.7)
                    A.bx(M_, -L / 2 + k * L / n, -L / 2 + (k + 1) * L / n, PIT, h, -0.45, 0.45, WORN * R.uniform(0.92, 1.05), "xXzZY")
    # the terrace of the visit and the footbridge along the excavation
    t = [(-20.5, -17.3), (-20.5, -23.0), (-15.0, -27.8), (0.5, -27.3), (0.5, -16.9), (-5.9, -16.5)]
    y = 1.2
    A.deck("hormigon", t if A.ring_area(t) > 0 else t[::-1], y, arr((0.74, 0.72, 0.68)))
    for a, b, L in A.sides(t):
        with A.side(a, b):
            A.rect("ladrill", -L / 2, L / 2, PIT, y, BRICK * 0.95)
            if a[1] > -20 or b[1] > -20:
                A.bx("hierro", -L / 2, L / 2, y + 0.95, y + 1.0, -0.12, -0.07, IRON, "ZzYy")
                for u in np.arange(-L / 2, L / 2, 1.6):
                    A.bx("hierro", u, u + 0.04, y, y + 0.95, -0.12, -0.08, IRON, "xXZz")
    A.bx("hormigon", -9.3, -6.1, y - 0.3, y - 0.02, -16.7, 5.0, arr((0.74, 0.72, 0.68)), "xXzZYy")
    for z in np.arange(-14, 5, 4.5):
        A.bx("hormigon", -7.9, -7.5, PIT, y - 0.3, z, z + 0.4, SLAB, "xXzZ")
    for x in (-9.25, -6.15):
        A.bx("hierro", x - 0.03, x + 0.03, y + 0.93, y + 0.98, -16.7, 5.0, IRON, "xXY")
        for z in np.arange(-16, 5, 1.8):
            A.bx("hierro", x - 0.02, x + 0.02, y, y + 0.93, z, z + 0.04, IRON, "xXzZ")
    for k in range(14):
        A.clump(R.uniform(-28, -8), PIT + 0.05, R.uniform(-14, 13), R.uniform(0.35, 0.8), HEDGE * (1.3, 1.15, 1.1), 300 + k, 5, 0.6)


def orange(x, z, y, seed):
    r = np.random.default_rng(seed)
    h = r.uniform(2.0, 2.5)
    A.limb("madera", (x, y - 0.1, z), (x, y + h * 0.75, z), 0.13, 0.09, (0.40, 0.33, 0.26), 5)
    A.clump(x, y + h, z, r.uniform(1.5, 1.95), HEDGE * (1.05, 1.08, 1.0), seed, 6, 0.75)


def inside(p, P):
    c = False
    for (x0, z0), (x1, z1) in zip(P, P[1:] + P[:1]):
        if (z0 > p[1]) != (z1 > p[1]) and p[0] < (x1 - x0) * (p[1] - z0) / (z1 - z0) + x0:
            c = not c
    return c


def patio_morisco():
    ring = [(28.95, 24.39), (29.7, -21.39), (9.56, -23.36), (7.09, 1.47), (5.11, 22.07)]
    ring = ring if A.ring_area(ring) > 0 else ring[::-1]
    pads = [q if A.ring_area(q) > 0 else q[::-1] for q in PARTERRES]
    A.deck("losas", ring, 0.0, MARBLE)
    for k, P in enumerate(pads):
        A.deck("jardin", A.grow(P, -0.35), 0.16, BED)
        for i, (a, b, L) in enumerate(A.sides(P)):
            with A.side(a, b):
                A.bx("jardin", -L / 2, L / 2, 0, 0.75, -0.6, -0.1, HEDGE * R.uniform(0.9, 1.1), "xXzZY")
        x = [p[0] for p in P]; z = [p[1] for p in P]
        n = 0
        for i, u in enumerate(np.arange(min(x) + 1.6, max(x) - 1.0, 3.5)):
            for j, w in enumerate(np.arange(min(z) + 1.5, max(z) - 0.8, 3.7)):
                p = (u + R.normal(0, 0.25), w + R.normal(0, 0.25))
                if all(inside((p[0] + g, p[1] + h), P) for g in (-0.9, 0.9) for h in (-0.9, 0.9)):
                    orange(*p, 0.15, 1000 * k + 40 * i + j)
    for P in PONDS:
        P = P if A.ring_area(P) > 0 else P[::-1]
        A.deck("water", P, 0.02, WATER)
        for a, b, L in A.sides(P):
            with A.side(a, b):
                A.bx("marmol", -L / 2 - 0.3, L / 2 + 0.3, 0, 0.09, 0, 0.3, MARBLE * 1.05, "xXzZY")
            for t in (0.0, 0.5):                          # the painted pots round the pond
                x, z = mix(a, b, t)
                cx, cz = (sum(p[i] for p in P) / 4 for i in (0, 1))
                x, z = cx + (x - cx) * 1.25, cz + (z - cz) * 1.35
                A.lat(P_, [(0.2, 0), (0.34, 0.4), (0.36, 0.5), (0, 0.5)], arr((0.82, 0.85, 0.88)), 8, x, z)
                A.clump(x, 0.5, z, 0.36, (0.42, 0.30, 0.18), int(abs(x * 31 + z * 7) * 10), 5, 0.7)
    x, z = FOUNTAIN
    A.lat("marmol", [(1.35, 0), (1.35, 0.45), (1.1, 0.45), (1.05, 0.25)], MARBLE, 16, x, z)
    A.prism("water", 1.06, 1.06, 0.2, 0.3, WATER, 16, x, z)
    A.lat("marmol", [(0.2, 0.2), (0.14, 1.0), (0.55, 1.25), (0.55, 1.33), (0, 1.33)], MARBLE, 10, x, z)


def main():
    enclosure()
    towers()
    belfry()
    hall()
    ranges()
    patio_mujeres()
    patio_morisco()
    A.save(QID, OUTLINE, vary=0.12, freq=0.09)


if __name__ == "__main__":
    main()
