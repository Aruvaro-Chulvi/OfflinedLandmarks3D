"""
Catedral Primada de Toledo (Q1123180). Plans: OpenStreetMap relation 1605452 and its building:parts (ODbL). Heights: measured on
two photographs whose cameras were solved with the plan and the IGN surface model (MDS05): tower 92 m to the cross, shaft 49.6,
octagon 70.5; ridges of nave and transept 32, eaves 28.5. Everything else is drawn from photographs.

    python model_sources/Q1123180_catedral_de_toledo.py && python tools/seat.py Q1123180 && python tools/validate.py models/Q1123180
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as ak  # noqa: E402
from archkit import at, side, sides, op, wall, recess, window, band, rect, flat, slab, bx, prism, lat, deck, pinnacle, flyer, balustrade, cornice, merlons, up, hip, fan, bar, ring as circ, disc, strip  # noqa: E402

# ── Colours ──
W = (0.89, 0.82, 0.73)          # white stone of Olihuelas, weathered
WL = (0.93, 0.88, 0.80)         # mouldings, tracery, pinnacles
WD = (0.77, 0.70, 0.62)         # recesses
TC = (0.77, 0.70, 0.62)         # the tower and the rough masonry: darker
TL = (0.85, 0.79, 0.71)
TILE = (0.66, 0.54, 0.45)
SLATE = (0.36, 0.39, 0.43)
LEAD = (0.55, 0.58, 0.60)
GL = (0.17, 0.18, 0.22)
DK = (0.16, 0.14, 0.13)
OCRE = (0.85, 0.75, 0.58)
STAT = (0.90, 0.87, 0.81)
WOOD = (0.36, 0.26, 0.19)
IRON = (0.14, 0.14, 0.15)

# ── Levels (m above the plaza in front of the west front) ──
F0 = -9.0
EAVE, RIDGE = 28.5, 32.2
IN_TOP, IN_H = 19.2, 17.4
OUT_S, OUT_N = 12.8, 16.2
BAYS = [7.5 + 7.9 * k for k in range(8)]
AC = (-1.5, -19.0)
R_MID, R_OUT = 16.5, 25.2
S = "sillares"

# ── OpenStreetMap plans (model x/z, heading 268.5°, © OpenStreetMap contributors, ODbL) ──
HIGH = [  # way/1552164151: nave, transept and choir with the apse, 37 m
    (-28.26, -7.52), (-28.28, -6.66), (-28.24, 0.18), (-28.21, 7.63), (-10.10, 7.51), (-8.44, 7.47),
    (-7.59, 55.68), (-7.42, 62.11), (-7.44, 62.88), (7.67, 62.42), (7.69, 61.73), (7.51, 55.91), (6.78, 7.44),
    (26.23, 7.00), (26.14, 6.32), (26.72, 5.39), (26.94, 5.31), (26.75, -0.00), (26.48, -6.86), (25.93, -7.21),
    (25.94, -7.47), (6.17, -7.39), (5.95, -7.39), (5.98, -17.15), (5.69, -18.70), (5.03, -23.25), (1.00, -26.44),
    (-4.11, -26.40), (-8.07, -23.34), (-8.64, -18.65), (-8.80, -16.94), (-8.49, -7.60)]
CLOISTER = [  # relation/21278403: cloister ranges
    (-59.01, 4.60), (-58.87, 11.79), (-58.89, 12.65), (-58.92, 13.76), (-58.79, 17.28), (-83.02, 18.10),
    (-83.89, 17.39), (-83.16, 35.98), (-83.09, 46.26), (-84.09, 46.40), (-86.77, 46.85), (-85.71, 48.67),
    (-85.71, 48.76), (-85.72, 49.01), (-85.97, 54.57), (-85.76, 71.70), (-85.80, 73.24), (-83.40, 74.92),
    (-34.17, 73.99), (-33.50, 74.01), (-33.63, 66.21), (-33.65, 64.66), (-33.68, 55.34), (-33.90, 21.35),
    (-34.13, 4.48), (-49.68, 4.50)]
MOZ = [  # way/1552164154: dome of the Mozarabic Chapel, 39 m
    (20.04, 73.70), (24.26, 73.72), (27.22, 70.80), (27.22, 66.69), (24.30, 63.71), (20.19, 63.69),
    (19.74, 64.10), (17.23, 66.60), (17.23, 70.71)]
ILDEFONSO = [  # way/1552164146: Chapel of San Ildefonso, 23 m
    (-9.04, -50.16), (-8.95, -49.30), (-4.83, -45.51), (0.29, -45.81), (0.73, -45.88), (0.96, -45.87),
    (4.62, -49.97), (4.32, -55.63), (0.20, -59.33), (-5.47, -59.14), (-9.25, -54.96), (-9.01, -51.10),
    (-8.91, -50.76), (-8.92, -50.50), (-9.04, -50.24)]
SANTIAGO = [  # way/1552164147: Chapel of Santiago (Alvaro de Luna), 23 m
    (-17.96, -40.38), (-14.35, -42.59), (-12.36, -50.50), (-15.89, -55.82), (-22.18, -57.27), (-27.49, -53.81),
    (-28.88, -47.51), (-25.46, -42.12)]
OCHAVO = [  # way/1552164144: Ochavo (Relicario), 42 m
    (-57.53, -5.20), (-53.44, -8.69), (-52.97, -14.07), (-56.52, -18.19), (-61.85, -18.59), (-65.94, -15.01),
    (-66.41, -9.72), (-62.85, -5.60)]
SAGRARIO = [  # way/1552164142: Chapel of the Sagrario, 37 m
    (-49.89, -4.41), (-35.90, -4.21), (-35.97, -5.92), (-36.01, -17.05), (-36.06, -19.37), (-36.50, -19.38),
    (-37.50, -19.32), (-50.06, -19.13), (-49.96, -18.70), (-49.97, -18.45), (-50.00, -4.41)]
SACRISTY = [  # way/1552164138: Sacristy
    (-49.97, -18.45), (-49.96, -18.70), (-50.06, -19.13), (-37.50, -19.32), (-37.48, -24.28), (-37.45, -29.93),
    (-40.45, -29.92), (-41.33, -29.95), (-56.89, -29.84), (-62.66, -29.82), (-64.11, -29.86), (-65.22, -29.89),
    (-65.40, -18.68), (-62.62, -18.78), (-62.05, -19.19), (-56.18, -18.78), (-55.85, -18.34)]
B130 = [  # way/1552164130: 4 levels
    (-89.09, 8.26), (-90.20, 8.23), (-90.14, 9.86), (-90.05, 10.98), (-89.72, 15.27), (-87.05, 15.08),
    (-84.16, 14.81), (-83.89, 17.39), (-83.02, 18.10), (-58.79, 17.28), (-58.92, 13.76), (-58.89, 12.65),
    (-58.87, 11.79), (-59.01, 4.60), (-75.67, 4.42), (-75.69, 5.19), (-79.84, 6.97), (-80.17, 6.96),
    (-81.29, 7.01), (-84.29, 7.19), (-84.63, 7.27), (-84.21, 8.22), (-87.54, 8.39), (-88.10, 8.38)]
B131 = [  # way/1552164131: 3 levels
    (9.85, -67.21), (10.28, -58.30), (10.74, -46.05), (11.51, -45.85), (15.28, -45.84), (21.17, -45.86),
    (20.41, -67.79), (19.90, -69.35), (19.58, -70.04), (10.07, -67.29)]
B132 = [  # way/1552164132: 3 levels
    (-65.17, -35.88), (-62.61, -35.90), (-56.84, -35.83), (-55.84, -35.80), (-55.68, -37.77), (-55.03, -49.65),
    (-54.74, -52.55), (-54.61, -53.24), (-53.83, -61.69), (-53.81, -62.29), (-62.35, -63.03), (-63.12, -63.13)]
B133 = [  # way/1552164133: 2 levels
    (-53.81, -62.29), (-53.83, -61.69), (-54.61, -53.24), (-54.74, -52.55), (-40.30, -52.43), (-39.74, -52.42),
    (-38.52, -52.39), (-38.38, -53.50), (-38.37, -53.92), (-37.90, -59.30), (-37.09, -60.65), (-37.31, -60.74),
    (-38.96, -61.30), (-40.40, -61.42), (-40.84, -61.44), (-42.06, -61.47), (-42.51, -61.56), (-53.70, -62.29)]
B136 = [  # way/1552164136: 1 level
    (21.17, -45.86), (15.28, -45.84), (11.51, -45.85), (10.30, -42.12), (12.60, -40.95), (14.44, -43.38),
    (14.67, -43.63), (15.43, -43.10), (13.25, -40.33), (17.06, -37.15), (19.46, -39.83), (19.50, -41.62),
    (18.97, -42.49), (18.21, -43.11), (18.54, -43.10), (21.21, -43.20), (21.26, -45.00), (21.27, -45.34)]
B137 = [  # way/1552164137: 1 level
    (21.26, -45.00), (21.21, -43.20), (18.54, -43.10), (18.21, -43.11), (18.97, -42.49), (19.50, -41.62),
    (19.46, -39.83), (20.11, -39.30), (17.82, -36.62), (19.33, -34.78), (22.04, -36.76), (22.69, -35.98),
    (19.86, -33.91), (22.31, -29.91), (25.90, -31.44), (26.22, -30.75), (22.62, -29.13), (23.90, -26.95),
    (27.80, -27.71), (27.89, -26.77), (25.21, -26.24), (32.09, -25.80), (32.15, -28.19), (33.26, -28.25),
    (26.85, -33.81), (26.64, -34.07), (25.77, -35.04), (25.24, -35.82), (25.24, -35.91), (25.49, -36.93)]
B139 = [  # way/1552164139: 1 level
    (32.09, -25.80), (25.21, -26.24), (24.43, -26.09), (24.21, -26.09), (26.01, -18.68), (26.23, -18.68),
    (27.79, -18.72), (27.88, -18.03), (31.66, -18.19)]
B150 = [  # way/1552164150: 1 level
    (-91.62, 36.79), (-83.94, 36.05), (-83.16, 35.98), (-83.89, 17.39), (-84.16, 14.81), (-87.05, 15.08),
    (-89.72, 15.27), (-92.28, 15.46), (-92.24, 14.00), (-95.38, 14.95), (-95.29, 15.72), (-96.88, 16.96),
    (-96.66, 21.51), (-96.60, 23.48), (-96.31, 29.13), (-96.20, 29.31), (-94.53, 29.35)]
B405 = [  # relation/21278405: 1 level
    (-86.77, 46.85), (-84.09, 46.40), (-83.09, 46.26), (-83.16, 35.98), (-83.94, 36.05), (-91.62, 36.79),
    (-91.51, 36.88), (-88.72, 40.80)]

def figure(x, y, z, h, c=STAT, mat="stone"):
    lat(mat, [(0.16 * h, 0.0), (0.13 * h, 0.45 * h), (0.15 * h, 0.72 * h), (0.05 * h, 0.83 * h), (0.075 * h, 0.92 * h), (0.0, h)], c, 5, x, z, y)


def body_wall(ring, y0, y1, c, mat=S, al=None, skip=None):
    """The outer walls of a plan; al(L) gives the openings of a wall of that length."""
    for a, b, L in sides(ring):
        if skip and skip(a, b):
            continue
        with side(a, b):
            o = al(L) if al and L > 4 else []
            wall(mat, -L / 2, L / 2, y0, y1, c, 0.0, o)
            for q in o:
                recess(mat, q, 0.35, np.array(c) * 0.92, DK, pmat="glass", n=2)


def rows(ys, w, h, step):
    def f(L):
        n = int(L / step)
        return [op((i + 0.5) * L / n - L / 2, w, y, y + h, 0) for i in range(n) for y in ys]
    return f


def obb(ring):
    """Oriented bounding box of a plan, long sides first."""
    A = np.asarray(ring, float)
    best = None
    for a, b, L in sides(ring):
        d = np.subtract(b, a) / L
        n = np.array((-d[1], d[0]))
        u, v = A @ d, A @ n
        s = np.ptp(u) * np.ptp(v)
        if best is None or s < best[0]:
            best = (s, d, n, u.min(), u.max(), v.min(), v.max())
    _, d, n, u0, u1, v0, v1 = best
    if u1 - u0 < v1 - v0:
        d, n, u0, u1, v0, v1 = n, d, v0, v1, u0, u1
    return [tuple(d * u + n * v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]


def house(ring, eave, rise, c, roof=TILE, rmat="teja", ys=(), mat=S, step=3.8):
    body_wall(ring, F0, eave, c, mat, rows(ys, 1.0, 1.7, step) if ys else None)
    for a, b, L in sides(ring):
        if L > 1.5:
            with side(a, b):
                cornice(mat, -L / 2, L / 2, eave - 0.45, 0.45, 0.3, np.array(c) * 1.04)
    P = obb(ring)
    deck(rmat, ring, eave + 0.02, np.array(roof) * 0.9)
    hip(rmat, P, eave + 0.03, rise, roof)


# ── The high cross ──
def gothic(L, w, sill, top, y0, y1, lights=2, c=W, w0=0.0, d=0.8):
    o = op(0, w, sill, top, 0.62 * w)
    wall(S, -L / 2, L / 2, y0, y1, c, w0, [o])
    window(S, o, d, c, GL, lights=lights, t=0.26, mould=0.4, k=0.9, w0=w0, cm=WL)


def eaves(L, y=EAVE, w=0.0):
    cornice(S, -L / 2, L / 2, y - 0.7, 0.7, 0.5, WL, w)


def bay_buttress(u, d=1.1, top=EAVE, pin=6.0, y0=IN_TOP):
    bx(S, u - 0.55, u + 0.55, y0 - 2, top + 0.4, 0, d, W, "xXZY")
    pinnacle(S, u, d - 0.55, top + 0.4, 0.5, pin, WL, shaft=0.3, crock=1)


NX = lambda s: -8.2 if s < 0 else 7.0                                     # noqa: E731  nave walls


def nave():
    for s in (-1, 1):
        x = NX(s)
        out, top_o = (-31.0, OUT_N) if s < 0 else (29.6, OUT_S)
        xa = -19.7 if s < 0 else 18.9
        for i in range(7):
            z0, z1 = BAYS[i], min(BAYS[i + 1], 61.5)
            zm, L = (z0 + z1) / 2, z1 - z0
            hidden = s < 0 and i == 6                                         # behind the tower
            with at(90 * s, x, zm):
                if hidden:
                    rect(S, -L / 2, L / 2, IN_TOP - 1, EAVE, W)
                else:
                    gothic(L, 5.4, IN_TOP + 0.5, 26.9, IN_TOP - 1, EAVE, lights=4)
                eaves(L)
                w1, w2 = abs(xa - x), abs(out - x)
                hi = (top_o + 1.4) if s > 0 else IN_H - 0.4
                add_roof(-L / 2, L / 2, 0.0, IN_TOP, w1 + 0.4, IN_H)          # inner aisle
                add_roof(-L / 2, L / 2, w1, hi, w2, top_o)                    # outer aisle
                bx(S, -L / 2, L / 2, hi - 0.4, IN_H, w1 - 0.6, w1, W, "Z")
                if s > 0:
                    ring_window(0, (hi + IN_H) / 2, 0.75, w1 + 0.02)
                balustrade(S, -L / 2, L / 2, top_o - 0.1, 1.0, WL, w2 + 0.1, step=1.3)
                if s > 0:
                    o = op(0, 2.6, 4.5, 11.0)
                    wall(S, -L / 2, L / 2, F0, top_o, W, w2, [o])
                    window(S, o, 0.7, W, GL, mould=0.3, w0=w2, cm=WL)
                else:
                    rect(S, -L / 2, L / 2, 8, top_o, W, w2)
        for z in BAYS[:7]:
            with at(90 * s, x, z):
                bay_buttress(0)
                if z == BAYS[0]:
                    continue
                w1, w2 = abs(xa - x), abs(out - x)
                bx(S, -0.75, 0.75, top_o - 1, 21.2, w1 - 0.8, w1 + 0.8, W, "xXzZY")
                pinnacle(S, 0, w1, 21.2, 0.55, 4.6, WL, crock=1)
                flyer(S, 0, (w1 - 0.7, 21.0), (1.0, 26.0), 0.32, W, th=0.8, sag=0.3, n=5)
                bx(S, -0.8, 0.8, F0 if s > 0 else 8, 17.0 if s > 0 else 18.0, w2 - 0.8, w2 + 1.5, W, "xXzZY")
                pinnacle(S, 0, w2 + 0.6, 17.0 if s > 0 else 18.0, 0.6, 5.0, WL, crock=1)
                flyer(S, 0, (w2 - 0.7, 16.7 if s > 0 else 17.8), (w1 + 0.7, 20.2), 0.3, W, th=0.7, sag=0.25, n=5)
    cx = (NX(-1) + NX(1)) / 2
    for s in (-1, 1):
        x = NX(s) + 0.5 * s
        up("teja", [(x, EAVE, -17), (x, EAVE, 63.4), (cx, RIDGE, 63.4), (cx, RIDGE, -17)], TILE)
    bx("teja", cx - 0.22, cx + 0.22, RIDGE - 0.1, RIDGE + 0.22, -17, 63.4, np.array(TILE) * 1.1, "xXY")


def add_roof(u0, u1, w0, y0, w1, y1, c=TILE):
    up("teja", [(u0, y0, w0), (u1, y0, w0), (u1, y1, w1), (u0, y1, w1)], c)


def ring_window(u, y, r, w):
    disc("glass", u, y, r, GL, w + 0.02, 12)
    circ(S, u, y, r, r * 1.35, WL, w + 0.06, 12)
    for k in range(3):
        a = k * math.pi / 3
        bar(S, (u - r * math.cos(a), y - r * math.sin(a)), (u + r * math.cos(a), y + r * math.sin(a)), 0.12, WL, w + 0.05)


def transept():
    for s in (-1, 1):                                                        # its east and west walls
        for x0, x1 in ((-28.3, -8.2), (7.0, 26.8)):
            L = (x1 - x0) / 2
            for k in range(2):
                with at(0 if s > 0 else 180, x0 + (k + 0.5) * L, 7.4 * s):
                    gothic(L, 6.2, IN_TOP + 0.2, 26.6, 12, EAVE, lights=4)
                    eaves(L)
            with at(0 if s > 0 else 180, (x0 + x1) / 2, 7.4 * s):
                bay_buttress(0)
        up("teja", [(-28.6, EAVE, 7.9 * s), (27.2, EAVE, 7.9 * s), (27.2, RIDGE, 0), (-28.6, RIDGE, 0)], TILE)
    bx("teja", -28.6, 27.2, RIDGE - 0.1, RIDGE + 0.22, -0.22, 0.22, np.array(TILE) * 1.1, "zZY")
    for s, x in ((-1, -28.4), (1, 26.9)):
        with at(90 * s, x, 0):
            slab("plaster", [(-7.6, EAVE - 0.5), (7.6, EAVE - 0.5), (7.6, EAVE + 0.3), (0, RIDGE + 0.5), (-7.6, EAVE + 0.3)], -0.3, 0.3, OCRE)
    # straight bay of the choir: aisles on both sides
    for s in (-1, 1):
        x = -8.6 if s < 0 else 6.0
        with at(90 * s, x, -12.3):
            gothic(9.6, 4.6, IN_TOP + 0.4, 26.6, 12, EAVE, lights=2)
            eaves(9.6)
            w1, w2 = abs(AC[0] + s * R_MID - x), abs(AC[0] + s * R_OUT - x)
            add_roof(-4.9, 6.8 if s < 0 else 4.9, 0, IN_TOP, w1 + 0.4, IN_H) if False else add_roof(-6.8, 6.8, 0, IN_TOP, w1 + 0.4, IN_H)
            add_roof(-6.8, 6.8, w1, 14.6, w2, OUT_S)
            rect(S, -6.8, 6.8, 14.0, IN_H, W, w1)
            rect(S, -6.8, 6.8, F0, OUT_S, W, w2)


# ── The apse and the double ambulatory ──
TEETH = [4.517, 4.352, 4.156, 4.010, 3.735, 3.460, 3.185, 2.910, 2.704, 2.551, 2.339, 2.200, 1.984, 1.845]


def polar(a, r):
    return (AC[0] + r * math.sin(a), AC[1] + r * math.cos(a))


def apse():
    Rk = 7.55
    A = np.linspace(math.radians(270), math.radians(90), 8)                    # seven sides, from north (270°) round the east
    for a0, a1 in zip(A, A[1:]):
        p, q = polar(a0, Rk), polar(a1, Rk)
        L = math.dist(p, q)
        with side(q, p):
            gothic(L, 2.1, IN_TOP + 0.6, 26.2, 12, EAVE, lights=2, d=0.6)
            eaves(L)
            balustrade(S, -L / 2, L / 2, EAVE, 1.0, WL, 0.4, step=0.9)
    top = ((NX(-1) + NX(1)) / 2, RIDGE, -17.0)
    for s in (-1, 1):                                                         # the straight stretch between choir and apse
        p = polar(math.radians(90 * s), Rk + 0.4)
        up("teja", [(NX(s) + 0.6 * s, EAVE, -16.9), (p[0], EAVE + 0.1, p[1]), top], TILE)
    fan("teja", [polar(a, Rk + 0.4) for a in A], EAVE + 0.1, ((NX(-1) + NX(1)) / 2, RIDGE, -17.0), TILE)
    n = 24
    T = np.linspace(math.radians(270), math.radians(90), n + 1)
    for a0, a1 in zip(T, T[1:]):
        q = lambda r, y: [(polar(a, r)[0], y, polar(a, r)[1]) for a in (a0, a1)]   # noqa: E731
        m = (a0 + a1) / 2
        nn = (math.sin(m), 0, math.cos(m))
        up("teja", q(6.9, IN_TOP) + q(R_MID + 0.4, IN_H)[::-1], TILE)
        ak.add(S, q(R_MID, 14.0) + q(R_MID, IN_H)[::-1], W, nn)
        up("teja", q(R_MID - 0.2, 14.6) + q(R_OUT, OUT_S)[::-1], TILE)
    for t0, t1 in zip([math.pi * 1.5] + TEETH, TEETH + [math.pi / 2]):          # chapels between the radial buttresses
        p, q = polar(t0, R_OUT), polar(t1, R_OUT)
        L = math.dist(p, q)
        m = (t0 + t1) / 2
        with side(q, p):
            o = [] if L < 3.6 or 2.6 < m < 4.1 else [op(0, 1.7, 4.6, 10.6)]
            wall(S, -L / 2, L / 2, F0, OUT_S, W, 0.0, o)
            for w in o:
                window(S, w, 0.6, W, GL, mould=0.25, cm=WL)
            cornice(S, -L / 2, L / 2, OUT_S - 0.5, 0.5, 0.35, WL)
            balustrade(S, -L / 2, L / 2, OUT_S, 0.95, WL, 0.2, step=1.2)
            ring_window(0, 15.9, 0.6, -(R_OUT - R_MID) + 0.05) if False else None
    for t in TEETH:
        with at(math.degrees(t), AC[0], AC[1]):
            bx(S, -0.6, 0.6, F0, 15.6, R_OUT - 1.2, 29.6, W, "xXzZY")
            pinnacle(S, 0, 28.9, 15.6, 0.58, 5.4, WL, crock=1)
            pinnacle(S, 0, R_OUT - 0.4, 15.6, 0.45, 3.6, WL)
            bx(S, -0.65, 0.65, 13, 20.6, R_MID - 0.8, R_MID + 0.7, W, "xXzZY")
            pinnacle(S, 0, R_MID, 20.6, 0.5, 4.4, WL, crock=1)
            flyer(S, 0, (R_OUT - 0.6, 15.5), (R_MID + 0.6, 19.4), 0.28, W, th=0.65, sag=0.25, n=4)
            flyer(S, 0, (R_MID - 0.7, 20.4), (Rk + 0.3, 25.4), 0.28, W, th=0.75, sag=0.3, n=5)
            bx(S, -0.4, 0.4, IN_TOP - 1, EAVE + 0.5, Rk - 0.4, Rk + 0.7, W, "xXZY")
            pinnacle(S, 0, Rk + 0.2, EAVE + 0.5, 0.42, 5.2, WL, crock=1)
    # the Transparente: Narciso Tomé's skylight over the ambulatory, with its slate roof
    with at(180, AC[0], AC[1] - 11.8):
        for k in range(4):
            with at(90 * k):
                o = [op(0, 4.0, 15.0, 21.2, 2.0)] if k in (0, 1, 3) else []
                wall(S, -2.9, 2.9, 12.5, 22.2, W, 2.9, o)
                for w in o:
                    recess(S, w, 0.5, WL, GL, 2.9, pmat="glass")
                    for u in (-1.0, 0, 1.0):
                        bar("hierro", (u, 15), (u, 20.6), 0.09, IRON, 2.46)
                    for y in (16.6, 18.2, 19.8):
                        bar("hierro", (-2, y), (2, y), 0.09, IRON, 2.47)
                cornice(S, -3.2, 3.2, 21.8, 0.5, 0.3, WL, 2.9)
                ak.add("pizarra", [(-3.3, 22.3, 3.3), (3.3, 22.3, 3.3), (1.4, 24.8, 1.4), (-1.4, 24.8, 1.4)], SLATE, (0, 1, 1))
                ak.add("pizarra", [(-1.4, 24.8, 1.4), (1.4, 24.8, 1.4), (0, 28.0, 0)], SLATE, (0, 1, 1))
        lat("lead", [(0.5, 26.6), (0.75, 27.2), (0.5, 27.7), (0.15, 28.2), (0.05, 30.1), (0, 30.1)], LEAD, 8)


# ── Transept fronts ──
def leones():
    """Puerta de los Leones (Hanequin of Brussels, c. 1460; the upper part redone in 1785)."""
    H = 14.6
    with at(90, 32.0, -1.1):
        o = op(0, 7.6, 0.4, 12.6, 5.4)
        wall(S, -4.6, 4.6, F0, 17.2, W, 0.0, [o])
        b = o
        for k in range(4):                                                    # the stepped archivolts, with their figures
            b = recess(S, b, 0.55, (WL, W)[k % 2], WD, -0.55 * k, k=0.9, pane=False)
        flat(S, ak.shape(b), W, -2.2)
        for u in (-1.2, 1.2):
            rect("madera", u - 0.95, u + 0.95, 0.4, 5.4, WOOD, -2.12)
            band(S, op(u, 2.0, 0.4, 7.2, 1.4), 0.22, WL, -2.1)
        bx(S, -0.22, 0.22, 0.4, 5.6, -2.2, -1.9, WL, "xXZY")
        figure(0, 2.4, -1.75, 2.2)
        figure(0, 7.4, -1.9, 2.0)
        for q in (-1, 1):
            for k in range(3):
                figure(q * (3.7 - 0.36 * k), 3.0, -0.3 - 0.55 * k, 2.0)
        for k in range(9):                                                    # medallions over the arch
            a = math.radians(25 + 16.25 * k)
            u, y = 4.9 * math.cos(a) * 0.86, 7.8 + 6.9 * math.sin(a)
            if abs(u) < 4.3:
                disc("stone", u, y, 0.42, STAT, 0.1, 8)
        cornice(S, -4.6, 4.6, 15.0, 0.5, 0.35, WL)
        flat(S, [(-4.6, 17.2), (4.6, 17.2), (0, 20.2)], W, 0.1)                # the pediment
        for q in (-1, 1):
            slab(S, [(4.8 * q, 17.0), (4.8 * q, 17.6), (0, 20.8), (0, 20.2)], -0.4, 0.5, WL)
        disc("stone", 0, 18.4, 0.6, STAT, 0.16, 10)
        bx(S, -4.6, 4.6, 17.0, 17.3, -2.6, 0.0, WL, "Y")
        figure(0, 20.7, 0.0, 2.2)
        v = op(0, 8.2, 17.4, 26.6, 4.1)                                       # the great window behind
        wall(S, -4.6, 4.6, 17.0, H + 13.4, W, -2.5, [v])
        c = recess(S, v, 0.9, WL, GL, -2.5, k=0.95, pmat="glass")
        circ(S, 0, 21.8, 2.6, 2.95, WL, -3.25, 20)
        circ(S, 0, 21.8, 0.8, 1.05, WL, -3.25, 10)
        for k in range(12):
            a = k * math.pi / 6
            bar(S, (1.0 * math.cos(a), 21.8 + math.sin(a)), (2.7 * math.cos(a), 21.8 + 2.7 * math.sin(a)), 0.18, WL, -3.27)
        for u in (-2.6, -1.3, 0, 1.3, 2.6):
            bar(S, (u, 17.4), (u, 19.4 if abs(u) < 2 else 20.8), 0.2, WL, -3.26)
        band(S, v, 0.5, WL, -2.4)
        cornice(S, -4.6, 4.6, 27.4, 0.7, 0.5, WL, -2.5)
        balustrade(S, -4.6, 4.6, 28.1, 1.1, WL, -2.1)
        up(S, [(-4.6, 28.1, -2.0), (4.6, 28.1, -2.0), (4.6, 28.1, -5.6), (-4.6, 28.1, -5.6)], W)
        for q in (-1, 1):                                                     # the two square towers with their stone cones
            with at(0, 6.4 * q, -2.6):
                for y0, y1, r in ((F0, 14.6, 1.9), (15.0, 24.2, 1.75), (24.7, 28.4, 1.6)):
                    bx(S, -r, r, y0, y1, -r - 1.2, r, W, "xXzZY")
                for y, r in ((14.6, 1.9), (24.2, 1.75), (28.4, 1.6)):
                    for k in range(4):
                        with at(90 * k):
                            e = r + (1.2 if k == 2 else 0)
                            cornice(S, -r - 0.2, r + 0.2, y - 0.2, 0.6, 0.35, WL, e)
                for u in (-1.2, -0.4, 0.4, 1.2):
                    for y0, y1 in ((16.2, 23.6),):
                        bx(S, u - 0.11, u + 0.11, y0, y1, 1.75, 1.9, WL, "xXZ")
                with at(90 * q):
                    for u in (-1.2, -0.4, 0.4, 1.2):
                        bx(S, u - 0.11, u + 0.11, 16.2, 23.6, 1.75, 1.9, WL, "xXZ")
                prism(S, 1.15, 1.05, 28.9, 30.6, W, 8)
                prism(S, 1.35, 1.35, 30.6, 30.9, WL, 8)
                prism(S, 1.2, 0.0, 30.9, 34.6, WL, 8)
                figure(0, 15.2, 2.0, 2.2)
    # the forecourt: columns crowned by lions, and the railing
    bx("empedrado", 32.0, 37.4, F0, 0.35, -8.4, 6.2, W, "xXzZY")
    for z in np.linspace(-8.0, 5.8, 6):
        bx(S, 36.75, 37.35, 0.35, 1.2, z - 0.3, z + 0.3, W, "xXzZY")
        prism(S, 0.2, 0.17, 1.2, 3.4, WL, 8, 37.05, z)
        bx("stone", 36.75, 37.35, 3.4, 3.6, z - 0.25, z + 0.25, WL)
        bx("stone", 36.8, 37.25, 3.6, 4.1, z - 0.16, z + 0.16, STAT)
        lat("stone", [(0.0, 0.0), (0.2, 0.2), (0.0, 0.45)], STAT, 6, 37.25, z, 3.95)
    rail(37.05, -8.0, 37.05, 5.8, 0.35, 3.0)


def rail(x0, z0, x1, z1, y, h, step=0.42):
    L = math.dist((x0, z0), (x1, z1))
    with side((x0, z0), (x1, z1)):
        for t in (y + 0.25, y + h - 0.25):
            bx("hierro", -L / 2, L / 2, t, t + 0.07, -0.03, 0.03, IRON, "zZY")
        for i in range(int(L / step)):
            u = -L / 2 + (i + 0.5) * L / int(L / step)
            rect("hierro", u - 0.03, u + 0.03, y, y + h, IRON, 0.0)
            with at(180):
                rect("hierro", -u - 0.03, -u + 0.03, y, y + h, IRON, 0.0)


def reloj():
    """Puerta del Reloj: the north front, in its little court, with the rose of the 13th c."""
    with at(-90, -33.4, -0.6):
        o = op(0, 5.6, 0.6, 9.6)
        wall(S, -4.4, 4.4, F0, 16.4, W, 0.0, [o])
        b = o
        for k in range(3):
            b = recess(S, b, 0.5, (WL, W)[k % 2], WD, -0.5 * k, k=0.9, pane=False)
        flat(S, ak.shape(b), WL, -1.5)
        for u in (-0.95, 0.95):
            rect("madera", u - 0.85, u + 0.85, 0.6, 4.6, WOOD, -1.42)
        circ(S, 0, 12.6, 1.0, 1.3, WL, 0.1, 16)
        disc("stone", 0, 12.6, 1.0, STAT, 0.08, 16)
        cornice(S, -4.4, 4.4, 15.7, 0.7, 0.4, WL)
        up(S, [(-4.4, 16.4, 0.0), (4.4, 16.4, 0.0), (4.4, 17.2, -3.2), (-4.4, 17.2, -3.2)], W)
        v = op(0, 7.6, 17.2, 26.2, 5.0)
        wall(S, -4.4, 4.4, 16.4, EAVE, W, -3.0, [v])
        recess(S, v, 0.9, WL, GL, -3.0, k=0.95, pmat="glass")
        band(S, v, 0.45, WL, -2.9)
        circ(S, 0, 21.6, 2.75, 3.1, WL, -3.75, 24)
        circ(S, 0, 21.6, 0.9, 1.15, WL, -3.75, 10)
        for k in range(12):
            a = k * math.pi / 6
            bar(S, (math.cos(a), 21.6 + math.sin(a)), (2.0 * math.cos(a), 21.6 + 2.0 * math.sin(a)), 0.18, WL, -3.77)
            a += math.pi / 12
            circ(S, 2.3 * math.cos(a), 21.6 + 2.3 * math.sin(a), 0.3, 0.44, WL, -3.76, 6)
        cornice(S, -4.4, 4.4, EAVE - 0.7, 0.7, 0.4, WL, -3.0)
        for q in (-1, 1):
            bx(S, *sorted((4.3 * q, 7.3 * q)), F0, 26.6, -5.0, 0.2 if q > 0 else 0.0, W, "xXzZY")
            for k in range(4):
                with at(90 * k, 5.8 * q, -2.4):
                    cornice(S, -2.2, 2.2, 26.4, 0.6, 0.35, WL, 1.5 if k % 2 else 2.5)
            prism(S, 1.3, 1.25, 26.9, 29.4, W, 10, 5.8 * q, -2.4)
            prism(S, 1.5, 1.5, 29.4, 29.7, WL, 10, 5.8 * q, -2.4)
            lat("teja", [(1.45, 29.7), (1.2, 30.4), (0.6, 31.0), (0, 31.5)], TILE, 10, 5.8 * q, -2.4)


# ── West front ──
def west():
    # the two piers with their galleries of statues
    for x in (-6.7, 6.95):
        bx(S, x - 1.25, x + 1.25, F0, 25.0, 60.0, 68.5, W, "xXzZ")
        with at(0, x, 68.5):
            for y in (9.6, 17.6, 24.4):
                cornice(S, -1.45, 1.45, y, 0.6, 0.35, WL, 0.0, ends=True)
            balustrade(S, -1.3, 1.3, 25.0, 1.1, WL, 0.1, step=0.6)
            for y in (10.3, 18.3):
                for u in (-0.75, 0.0, 0.75):
                    figure(u, y, 0.25, 2.1)
                    band(S, op(u, 0.62, y, y + 3.0, 0.6), 0.1, WL, 0.04, n=2)
            for u in (-0.8, 0, 0.8):
                bx(S, u - 0.1, u + 0.1, 1.0, 9.0, 0, 0.12, WL, "xXZ")
                bx(S, u - 0.1, u + 0.1, 14.0, 17.4, 0, 0.12, WL, "xXZ")
        for k in (-1, 1):
            with at(90 * k, x + 1.25 * k, 64.5):
                balustrade(S, -4, 4, 25.0, 1.1, WL, 0.0, step=0.9)
                cornice(S, -4, 4, 24.4, 0.6, 0.3, WL)
        deck(S, [(x - 1.25, 60), (x + 1.25, 60), (x + 1.25, 68.5), (x - 1.25, 68.5)], 25.05, W)
        prism(S, 0.95, 0.9, 25.0, 27.0, W, 10, x, 65.4)
        prism(S, 1.1, 1.1, 27.0, 27.25, WL, 10, x, 65.4)
        lat(S, [(1.05, 27.25), (0.95, 27.9), (0.45, 28.6), (0.2, 28.8), (0.2, 29.3), (0, 30.8)], WL, 8, x, 65.4)
    with at(0, 0.12, 66.8):                                                   # Puerta del Perdón
        o = op(0, 9.6, 0.4, 15.0, 6.6)
        wall(S, -5.6, 5.6, F0, 17.6, W, 0.0, [o])
        b = o
        for k in range(6):
            b = recess(S, b, 0.5, (WL, W)[k % 2], WD, -0.5 * k, k=0.925, pane=False)
        flat(S, ak.shape(b), W, -3.0)
        y0 = 7.0
        flat("stone", [(-2.6, y0), (2.6, y0), (2.6, 7.6), (2.0, 9.2), (1.1, 10.4), (0, 11.4), (-1.1, 10.4), (-2.0, 9.2), (-2.6, 7.6)], STAT, -2.9)
        for u in (-1.45, 1.45):
            rect("madera", u - 1.15, u + 1.15, 0.4, 6.6, WOOD, -2.92)
            for y in (0.4, 2.4, 4.5):
                bx("madera", u - 0.9, u + 0.9, y + 0.25, y + 1.75, -2.92, -2.85, np.array(WOOD) * 1.25, "xXZY")
        bx(S, -0.28, 0.28, 0.4, 7.0, -3.0, -2.65, WL, "xXZY")
        bx(S, -2.7, 2.7, 6.6, 7.0, -3.0, -2.75, WL, "xXZYy")
        figure(0, 2.6, -2.4, 2.4)
        for q in (-1, 1):
            for k in range(6):
                figure(q * (4.62 - 0.33 * k), 2.6, -0.3 - 0.5 * k, 2.1)
        for q in (-1, 1):                                                     # the gablet over the arch
            slab(S, [(5.4 * q, 9.6), (5.4 * q, 10.5), (0, 17.7), (0, 16.7)], 0.0, 0.45, WL)
        circ(S, 0, 15.95, 0.35, 0.6, WL, 0.2, 10)
        for k in range(-7, 8):                                                # blind tracery behind it
            u = k * 0.72
            y1 = 10.6 + (5.4 - abs(u)) * 1.32
            if y1 < 17.0:
                bx(S, u - 0.07, u + 0.07, y1 + 0.1, 17.2, 0, 0.12, WL, "xXZ")
        cornice(S, -5.6, 5.6, 17.2, 0.6, 0.45, WL)
        bx(S, -5.5, 5.5, 17.8, 18.3, -0.9, 0.35, WL, "ZY")                     # the Last Supper
        rect(S, -5.5, 5.5, 17.8, 20.2, WD, -0.9)
        bx("stone", -4.9, 4.9, 18.3, 18.9, -0.25, 0.2, STAT, "xXZY")
        for k in range(13):
            figure(-4.5 + 0.75 * k, 18.4, -0.5, 1.5)
        for k in range(12):
            u = -5.5 + k
            band(S, op(u, 0.85, 18.4, 20.6, 0.7), 0.08, WL, -0.84, n=2)
        cornice(S, -5.5, 5.5, 20.1, 0.4, 0.4, WL, -0.9)
        balustrade(S, -5.5, 5.5, 20.5, 0.9, WL, -0.55, step=0.8)
        al = [op(u, 4.1, 20.5, 25.6, 2.05) for u in (-2.6, 2.6)]               # the two great arches
        wall(S, -5.6, 5.6, 20.2, 27.2, W, -1.3, al)
        for a in al:
            recess(S, a, 1.3, WL, DK, -1.3, pane=False)
            band(S, a, 0.4, WL, -1.2)
        rect(S, -5.6, 5.6, 20.2, 27.0, WD, -4.6)
        circ("glass", 0, 24.2, 0.0, 2.2, GL, -4.5, 16)
        circ(S, 0, 24.2, 2.2, 2.6, WL, -4.45, 20)
        for k in range(6):
            a = k * math.pi / 6
            bar(S, (-2.2 * math.cos(a), 24.2 - 2.2 * math.sin(a)), (2.2 * math.cos(a), 24.2 + 2.2 * math.sin(a)), 0.14, WL, -4.44)
        bx(S, -5.6, 5.6, 20.3, 20.4, -4.6, -1.3, W, "Y")
        prism(S, 0.42, 0.42, 20.5, 26.6, WL, 8, 0, -1.1)
        figure(0, 27.4, -0.9, 2.2)
        cornice(S, -5.6, 5.6, 26.6, 0.6, 0.45, WL, -1.3)
        balustrade(S, -5.6, 5.6, 27.2, 1.1, WL, -0.9, step=0.8)
        bx(S, -5.6, 5.6, 27.1, 27.2, -4.6, -1.3, W, "Yy")
    with at(0, (NX(-1) + NX(1)) / 2, 63.2):                                   # the gable of the nave, set back
        flat(S, [(-8.4, 24.0), (8.4, 24.0), (8.4, EAVE + 0.4), (0, RIDGE + 0.6), (-8.4, EAVE + 0.4)], W, 0.0)
        for q in (-1, 1):
            slab(S, [(8.8 * q, EAVE + 0.2), (8.8 * q, EAVE + 0.9), (0, RIDGE + 1.3), (0, RIDGE + 0.6)], -0.4, 0.5, WL)
            lat(S, [(0.32, 29.4), (0.32, 30.0), (0.2, 30.2), (0.06, 32.6), (0.28, 32.9), (0, 33.2)], WL, 6, 8.2 * q, 0)
        circ(S, 0, 30.4, 0.0, 0.95, STAT, 0.15, 10)
        lat(S, [(0.35, RIDGE + 1.0), (0.3, RIDGE + 1.6), (0.07, RIDGE + 4.0), (0.3, RIDGE + 4.3), (0, RIDGE + 4.6)], WL, 6, 0, 0)
    # the side bays: Puerta del Infierno and Puerta del Juicio, their niches and the galleries over them
    for x0, x1, n in ((-17.3, -7.95, 5), (8.2, 15.5, 5)):
        x, L = (x0 + x1) / 2, x1 - x0
        with at(0, x, 66.4):
            o = op(0, 5.0, 0.4, 10.6, 3.9)
            wall(S, -L / 2, L / 2, F0, 14.4, W, 0.0, [o])
            b = o
            for k in range(4):
                b = recess(S, b, 0.5, (WL, W)[k % 2], WD, -0.5 * k, k=0.89, pane=False)
            flat("stone", ak.shape(b), WL, -2.0)
            rect("madera", -b[1] / 2 + 0.1, b[1] / 2 - 0.1, 0.4, 5.2, WOOD, -1.9)
            bx(S, -b[1] / 2, b[1] / 2, 5.2, 5.5, -2.0, -1.8, WL, "ZYy")
            band(S, o, 0.45, WL, 0.12)
            cornice(S, -L / 2, L / 2, 11.0, 0.35, 0.25, WL)
            for k in range(n):
                u = (k - (n - 1) / 2) * L / (n + 0.4)
                a = op(u, 0.9, 11.5, 14.0, 0.7)
                flat(S, ak.shape(a, n=2), WD, 0.03)
                band(S, a, 0.12, WL, 0.1, n=2)
                figure(u, 11.5, 0.3, 1.9)
            cornice(S, -L / 2, L / 2, 14.0, 0.5, 0.45, WL)
            balustrade(S, -L / 2, L / 2, 14.5, 0.9, WL, 0.2, step=0.7)
            al = [op((k - 2) * L / 5.2, 1.0, 14.5, 17.4, 0.5) for k in range(5)]
            wall(S, -L / 2, L / 2, 14.4, 18.2, W, -0.3, al, n=2)
            for a in al:
                recess(S, a, 0.4, WL, DK, -0.3, pane=False, n=2)
            rect(S, -L / 2, L / 2, 14.4, 18.2, WD, -3.0)
            bx(S, -L / 2, L / 2, 14.3, 14.45, -3.0, -0.3, W, "Y")
            add_roof(-L / 2 - 0.1, L / 2 + 0.1, -4.2, 19.6, 0.4, 18.1, LEAD)
            wall(S, -L / 2, L / 2, 18.0, 22.0, W, -4.0)
            for k in range(12):
                u = -L / 2 + (k + 0.5) * L / 12
                bx(S, u - 0.08, u + 0.08, 19.6, 21.4, -4.0, -3.86, WL, "xXZ")
            cornice(S, -L / 2, L / 2, 21.4, 0.6, 0.4, WL, -4.0)
            balustrade(S, -L / 2, L / 2, 22.0, 1.0, WL, -3.7, step=0.8)
            deck(S, [(-L / 2, -7), (L / 2, -7), (L / 2, -3.7), (-L / 2, -3.7)], 22.05, W)
            rect(S, -L / 2, L / 2, 16, 22, W, -7) if False else None
    # the forecourt: posts with urns and the railing
    bx("empedrado", -17.6, 15.6, F0, 0.4, 60.0, 73.8, W, "xXzZY")
    xs = np.linspace(-16.6, 15.0, 11)
    for x in xs:
        bx(S, x - 0.36, x + 0.36, 0.4, 3.6, 73.0, 73.72, WL, "xXzZY")
        lat("stone", [(0.12, 0), (0.42, 0.25), (0.42, 0.75), (0.2, 1.0), (0.0, 1.45)], STAT, 6, x, 73.36, 3.6)
    for a, b in zip(xs, xs[1:]):
        bx(S, a + 0.36, b - 0.36, 0.4, 0.9, 73.15, 73.55, WL, "zZY")
        rail(a + 0.36, 73.35, b - 0.36, 73.35, 0.9, 2.5)


# ── The tower ──
def ribs(us, y0, y1, w, c, arch=True, wid=0.22, d=0.16):
    """A blind arcade: shafts and the little pointed heads between them."""
    for u in us:
        bx(S, u - wid / 2, u + wid / 2, y0, y1, w, w + d, c, "xXZ")
    if arch:
        for a, b in zip(us, us[1:]):
            g = b - a
            q = ak.curve(g - wid, y1, 0.75 * g, (a + b) / 2, 2)
            flat(S, [(b, y1 - 0.75 * g), (b, y1 + 0.02), (a, y1 + 0.02), (a, y1 - 0.75 * g)] + q[::-1], c, w + d)


def tower():
    """Alvar Martínez's square shaft and Hanequin of Brussels' octagon, with the slate spire and its three crowns."""
    cx, cz, h = -25.0, 68.2, 6.7
    TOP = 48.3
    with at(0, cx, cz):
        for k in range(4):
            with at(90 * k):
                al = [op(u, 2.5, 40.0, 44.7, 1.25) for u in (-1.75, 1.75)]
                wall(S, -h, h, 39.5, TOP, TC, h, al)
                for a in al:
                    recess(S, a, 1.2, TL, DK, h, pane=False)
                    with at(180):
                        pass
                    band(S, a, 0.3, TL, h + 0.08)
                    lat("bronce", [(0.95, 41.2), (0.7, 41.9), (0.5, 42.9), (0.2, 43.4), (0, 43.4)], (0.42, 0.47, 0.40), 8, a[0], h - 1.0)
                    bx("madera", a[0] - 1.2, a[0] + 1.2, 43.4, 43.7, h - 1.15, h - 0.85, WOOD, "zZYy")
                rect(S, -h, h, F0, 39.5, TC, h)
                rect(S, -4.4, 4.4, 39.6, 46.0, (0.24, 0.21, 0.19), h - 2.6)
                bx(S, 0.0 - 0.45, 0.45, 40.0, 41.6, h, h + 0.45, TL, "xXZY")
                figure(0, 41.6, h + 0.25, 2.2)
                for q in (-1, 1):                                            # corner piers with chamfered edges
                    prism(S, 1.55, 1.55, F0, TOP, TC, 8, 6.3, 6.3) if q > 0 else None
                    ribs([q * 3.75, q * 4.55], 40.2, 44.8, h, TL)
                for y, e in ((19.2, 0.5), (24.3, 0.35), (27.2, 0.45), (32.0, 0.3), (34.0, 0.45), (39.2, 0.45), (45.4, 0.5)):
                    cornice(S, -5.3, 5.3, y, 0.5, e, TL, h)
                    for a in (0, 45):
                        with at(a, 6.3 if a == 0 or True else 0, 6.3):
                            cornice(S, -0.66, 0.66, y, 0.5, e * 0.9, TL, 1.55)
                    with at(-45, 6.3, 6.3):
                        cornice(S, -0.66, 0.66, y, 0.5, e * 0.9, TL, 1.55)
                    with at(90, 6.3, 6.3):
                        cornice(S, -0.66, 0.66, y, 0.5, e * 0.9, TL, 1.55)
                n5 = np.linspace(-4.5, 4.5, 6)
                ribs(n5, 14.0, 19.0, h, TL, arch=False)
                ribs(np.linspace(-4.6, 4.6, 8), 19.8, 24.2, h, TL)
                ribs(np.linspace(-4.6, 4.6, 8), 27.8, 31.9, h, TL)
                ribs(np.linspace(-4.6, 4.6, 12), 32.5, 33.9, h, TL)
                ribs(np.linspace(-4.6, 4.6, 8), 34.6, 39.0, h, TL)
                rect("pizarra", -4.7, 4.7, 25.0, 27.0, (0.27, 0.26, 0.26), h + 0.05)    # the frieze of shields
                for u in np.linspace(-4.2, 4.2, 7):
                    flat("stone", [(u - 0.42, 26.7), (u - 0.42, 25.9), (u, 25.3), (u + 0.42, 25.9), (u + 0.42, 26.7)], STAT, h + 0.1)
                ribs(np.linspace(-4.6, 4.6, 10), 46.1, 47.8, h, TL, arch=False)
                cornice(S, -7.9, 7.9, TOP - 0.5, 0.5, 0.45, TL, 7.85)
                rect(S, -7.85, 7.85, 46.0 + 1.8, TOP, TC, 7.85)
                balustrade(S, -8.2, 8.2, TOP, 1.25, TL, 8.2, step=0.8, th=0.25)
        rect_deck = [(-8.2, -8.2), (8.2, -8.2), (8.2, 8.2), (-8.2, 8.2)]
        deck(S, rect_deck, TOP + 0.02, TC)
        with at(0, 0, 0):
            mesh_down(rect_deck, TOP - 0.45, TC)
        # the octagon: open windows on its eight sides
        R, T = 4.7, 0.9
        L = 2 * R * math.tan(math.pi / 8)
        Li = 2 * (R - T) * math.tan(math.pi / 8)
        o = op(0, 1.9, 50.2, 60.8, 1.9)
        for k in range(8):
            with at(45 * k):
                wall(S, -L / 2, L / 2, TOP, 69.4, TL, R, [o])
                recess(S, o, T, TC, DK, R, pane=False)
                bx(S, -0.1, 0.1, 50.2, 59.6, R - 0.5, R - 0.3, TL, "xXzZ")
                bx(S, -0.95, 0.95, 54.6, 54.9, R - 0.5, R - 0.3, TL, "zZYy")
                with at(180):
                    wall(S, -Li / 2, Li / 2, TOP, 61.5, TC, -(R - T), [op(0, 1.9, 50.2, 60.8, 1.9)])
                for q in (-1, 1):                                            # the gablet over each window
                    slab(S, [(1.5 * q, 59.6), (1.5 * q, 60.1), (0, 64.3), (0, 63.3)], R - 0.1, R + 0.35, TL)
                prism(S, 0.12, 0.0, 64.2, 65.6, TL, 4, 0, R + 0.15)
                ribs([-1.0, 0.0, 1.0], 64.8, 68.6, R, TL, arch=False, wid=0.16)
                cornice(S, -L / 2 - 0.15, L / 2 + 0.15, 69.0, 0.45, 0.4, TL, R)
                balustrade(S, -L / 2 - 0.12, L / 2 + 0.12, 69.4, 1.1, TL, R + 0.3, step=0.7)
            with at(45 * k + 22.5):                                          # buttress and pinnacle on each edge
                e = R / math.cos(math.pi / 8)
                bx(S, -0.42, 0.42, TOP, 59.8, e - 0.4, e + 0.75, TL, "xXZY")
                pinnacle(S, 0, e + 0.3, 59.8, 0.4, 5.0, TL, shaft=0.35, crock=2)
                pinnacle(S, 0, e + 0.05, 69.6, 0.2, 2.0, TL, gab=False, fin=False)
        prism(S, R - 0.02, R - 0.02, 69.4, 69.45, TC, 8)
        mesh_down([(R * 1.04 * math.sin(a), R * 1.04 * math.cos(a)) for a in np.arange(8) * math.pi / 4 + math.pi / 8], 61.5, TC)
        for k in range(4):                                                   # the corner piers, tied by small flyers
            with at(45 + 90 * k):
                bx(S, -0.7, 0.7, TOP, 54.6, 8.4, 9.8, TL, "xXzZY")
                pinnacle(S, 0, 9.1, 54.6, 0.62, 7.2, TL, shaft=0.4, crock=2)
                for q in (-1, 1):
                    pinnacle(S, q * 1.0, 8.6, TOP, 0.34, 7.0, TL, shaft=0.6)
                flyer(S, 0, (8.5, 56.2), (5.6, 58.6), 0.2, TL, th=0.5, sag=0.3, n=4)
            with at(90 * k, 0, 0):
                if k in (0, 2, 3):
                    prism(S, 0.85, 0.85, TOP, 50.6, TL, 8, 0 if k != 3 else 0.0, 6.9)
                    prism("pizarra", 1.0, 0.0, 50.6, 54.8, SLATE, 8, 0, 6.9)
        # the spire
        for (r0, y0), (r1, y1) in zip([(3.35, 69.45), (2.45, 74.1), (1.65, 78.0), (0.95, 81.7)], [(2.7, 74.1), (1.85, 78.0), (1.15, 81.7), (0.12, 86.2)]):
            prism("pizarra", r0, r1, y0, y1, SLATE, 8)
        for y, r, n, l in ((74.1, 2.7, 20, 1.5), (78.0, 1.85, 16, 1.25), (81.7, 1.15, 12, 1.0)):
            prism("lead", r + 0.1, r + 0.35, y - 0.1, y + 0.3, LEAD, 8, caps="tb")
            for i in range(n):
                with at(360 * i / n):
                    for q in (-1, 1):
                        ak.add("lead", [(-0.13 * 0, y + 0.02, r + 0.1), (0.13 * q, y + 0.28, r + 0.1), (0, y + 0.75, r + 0.35 + l)], LEAD, (q, 0.2, 0))
                    ak.add("lead", [(-0.13, y + 0.28, r + 0.1), (0.13, y + 0.28, r + 0.1), (0, y + 0.75, r + 0.35 + l)], LEAD, (0, 1, 0))
        prism("hierro", 0.09, 0.05, 86.0, 92.9, IRON, 4)
        for y, r in ((86.9, 0.42), (87.9, 0.34), (88.7, 0.26)):
            lat("lead", [(0, y - r), (r * 0.87, y - r / 2), (r * 0.87, y + r / 2), (0, y + r)], LEAD, 8)
        bx("hierro", -0.9, 0.9, 91.6, 91.75, -0.05, 0.05, IRON, "zZYy")
        bx("hierro", -0.05, 0.05, 90.2, 90.35, -0.8, 0.8, IRON, "xXYy")
        bx("hierro", -0.8, 0.8, 90.2, 90.35, -0.05, 0.05, IRON, "zZYy")
        # the square stair turret between the tower and the front
        bx(S, 5.6, 8.9, F0, 28.2, 1.2, 5.0, TC, "xXzZ")
        for k, (u0, u1, w) in enumerate(((-1.65, 1.65, 1.9),)):
            with at(0, 7.25, 3.1):
                for j in range(4):
                    with at(90 * j):
                        a, b = (1.65, 1.9) if j % 2 == 0 else (1.9, 1.65)
                        cornice(S, -a - 0.2, a + 0.2, 27.7, 0.5, 0.3, TL, b)
                        ak.add("lead", [(-a - 0.3, 28.2, b + 0.3), (a + 0.3, 28.2, b + 0.3), (0, 30.0, 0)], LEAD, (0, 1, 1))


def mesh_down(ring, y, c):
    P = [(x, y, z) for x, z in ring]
    ak.add(S, P, np.array(c) * 0.8, (0, -1, 0))


# ── The Mozarabic Chapel ──
def mozarabic():
    x0, x1, z0, z1 = 15.5, 29.8, 59.6, 75.0
    T = 14.4
    body_wall([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], F0, T - 1.0, TC)
    for (x, z, a) in ((x0 + 1.3, z1, 0), (x1 - 1.3, z1, 0), (x1, z1 - 1.3, 90), (x1, z0 + 1.3, 90)):
        with at(a, x, z):
            bx(S, -1.3, 1.3, F0, T, 0, 1.2, TC, "xXZY")
    with at(0, (x0 + x1) / 2, z1):
        o = op(0.4, 1.7, 2.2, 5.6, 0.85)
        flat(S, ak.shape(o), W, 0.06)
        band(S, o, 0.25, TL, 0.14)
        cornice(S, -5.8, 5.8, 2.0, 0.3, 0.3, TL)
        balustrade(S, -4.5, 4.5, 11.2, 1.2, TL, 0.3, step=1.0)
        disc("stone", 0, 10.2, 0.55, STAT, 0.12, 8)
    for a, x, z, L in ((0, (x0 + x1) / 2, z1 + 1.2, x1 - x0 + 2.4), (90, x1 + 1.2, (z0 + z1) / 2, z1 - z0 + 1.2)):
        with at(a, x, z):
            cornice(S, -L / 2, L / 2, T - 1.0, 0.5, 0.3, TL, -1.0)
            rect(S, -L / 2 + 1.1, L / 2 - 1.1, T - 1.0, T - 0.4, TC, -1.0)
            balustrade(S, -L / 2 + 1.0, L / 2 - 1.0, T - 0.45, 1.1, TL, -0.8, step=0.9)
    deck(S, [(x0 - 0.2, z0), (x1 + 0.2, z0), (x1 + 0.2, z1 + 0.2), (x0 - 0.2, z1 + 0.2)], T - 0.44, TC)
    pinnacle(S, x1 - 0.2, z1 - 0.2, T, 0.8, 6.8, TL, crock=2)
    with at(0, 22.2, 68.7):
        R = 6.1
        L = 2 * R * math.tan(math.pi / 8)
        for k in range(8):
            with at(45 * k):
                al = [op(u, 1.25, 16.4, 20.2, 1.0) for u in (-1.15, 1.15)]
                wall(S, -L / 2, L / 2, T - 0.5, 23.2, W, R, al, n=3)
                for a in al:
                    window(S, a, 0.45, W, GL, lights=2, t=0.14, mould=0.2, k=0.9, w0=R, eye=False, n=3, cm=WL)
                    flat("stone", [(a[0] - 0.4, 22.2), (a[0] - 0.4, 21.4), (a[0], 21.0), (a[0] + 0.4, 21.4), (a[0] + 0.4, 22.2)], STAT, R + 0.08)
                cornice(S, -L / 2 - 0.1, L / 2 + 0.1, 15.4, 0.5, 0.3, WL, R)
                cornice(S, -L / 2 - 0.2, L / 2 + 0.2, 22.8, 0.6, 0.5, WL, R)
                balustrade(S, -L / 2 - 0.1, L / 2 + 0.1, 23.4, 1.1, WL, R + 0.35, step=0.8)
                bx(S, -0.09, 0.09, 15.9, 22.8, R, R + 0.18, WL, "xXZ")
                l2 = 2 * 5.0 * math.tan(math.pi / 8)
                rect(S, -l2 / 2, l2 / 2, 23.3, 26.0, W, 5.0)
                bx(S, -1.2, 1.2, 23.8, 25.4, 5.0, 5.1, WL, "xXZYy")
                cornice(S, -l2 / 2 - 0.15, l2 / 2 + 0.15, 25.7, 0.6, 0.4, WL, 5.0)
                disc("stone", 0, 27.6, 0.45, STAT, 5.06, 8)
            with at(45 * k + 22.5):
                e = R / math.cos(math.pi / 8)
                bx(S, -0.4, 0.4, T - 0.5, 24.6, e - 0.3, e + 0.4, WL, "xXZY")
                pinnacle(S, 0, e + 0.05, 24.6, 0.36, 3.0, WL, crock=1)
        prism(S, R + 0.3, R + 0.3, 23.2, 23.42, W, 8)
        prof = [(5.1 * math.cos(t), 26.3 + 6.2 * math.sin(t)) for t in np.linspace(0, math.radians(76), 8)]
        lat(S, prof, W, 24)
        for k in range(8):                                                   # the ribs and the dormers
            with at(45 * k + 22.5):
                for (r0, y0), (r1, y1) in zip(prof, prof[1:]):
                    ak.add(S, [(-0.3, y0, r0 + 0.12), (0.3, y0, r0 + 0.12), (0.3, y1, r1 + 0.12), (-0.3, y1, r1 + 0.12)], WL, (0, 0.6, 1))
            if k % 2 == 0:
                with at(45 * k):
                    bx(S, -0.55, 0.55, 29.4, 31.0, 2.4, 4.75, WL, "xXZ")
                    rect("glass", -0.32, 0.32, 29.7, 30.7, DK, 4.78)
                    ak.up(S, [(-0.75, 30.9, 4.9), (0.0, 31.6, 4.9), (0.0, 31.6, 2.4), (-0.75, 30.9, 2.4)], WL)
                    ak.up(S, [(0.75, 30.9, 4.9), (0.0, 31.6, 4.9), (0.0, 31.6, 2.4), (0.75, 30.9, 2.4)], WL)
                    flat(S, [(-0.6, 30.9), (0.6, 30.9), (0, 31.55)], WL, 4.76)
        lantern(32.2, 1.0, 2.9, 38.2)


def lantern(y, r, h, top, c=WL, cap_c=W, cap_m=S):
    prism(S, r + 0.35, r + 0.35, y, y + 0.35, c, 8)
    prism("glass", r * 0.7, r * 0.7, y + 0.3, y + h, DK, 8)
    for k in range(8):
        with at(45 * k + 22.5):
            bx(S, -0.17, 0.17, y + 0.35, y + h, r * 0.68, r + 0.05, c, "xXZ")
    prism(S, r + 0.25, r + 0.25, y + h, y + h + 0.25, c, 8, caps="tb")
    e = y + h + 0.25
    lat(cap_m, [(r, e), (r * 0.8, e + 0.6 * r), (r * 0.3, e + 0.95 * r), (0.16, e + 1.1 * r), (0.12, top - 1.7)], cap_c, 8)
    lat("gilt", [(0, top - 1.9), (0.28, top - 1.6), (0, top - 1.3)], (0.50, 0.44, 0.30), 6)
    prism("hierro", 0.05, 0.04, top - 1.4, top, IRON, 4)
    bx("hierro", -0.4, 0.4, top - 0.55, top - 0.45, -0.04, 0.04, IRON, "zZYy")


# ── North and east: Sagrario, Ochavo, sacristy, the octagonal chapels, the houses of the chapter ──
def north():
    # chapel of the Sagrario
    xa, xb, za, zb = -50.0, -36.4, -19.0, -4.8
    for a, b, L in sides([(xa, za), (xb, za), (xb, zb), (xa, zb)]):
        with side(a, b):
            rect(S, -L / 2, L / 2, F0, 20.0, W)
            cornice(S, -L / 2 - 0.3, L / 2 + 0.3, 19.5, 0.7, 0.6, WL)
            cornice(S, -L / 2, L / 2, 14.4, 0.4, 0.3, WL)
            for u in (-L / 4, L / 4):
                ring_window(u, 17.2, 0.7, 0.0) if u > 0 else None
    c = ((xa + xb) / 2, (za + zb) / 2)
    with at(0, *c):
        hx, hz = (xb - xa) / 2 + 0.7, (zb - za) / 2 + 0.7
        P = [(1.0, 20.2), (0.72, 21.6), (0.42, 23.9), (0.13, 26.6)]
        for (f0, y0), (f1, y1) in zip(P, P[1:]):
            for sx, sz in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                if sz:
                    q = [(-hx * f0, y0, sz * hz * f0), (hx * f0, y0, sz * hz * f0), (hx * f1, y1, sz * hz * f1), (-hx * f1, y1, sz * hz * f1)]
                else:
                    q = [(sx * hx * f0, y0, -hz * f0), (sx * hx * f0, y0, hz * f0), (sx * hx * f1, y1, hz * f1), (sx * hx * f1, y1, -hz * f1)]
                up("lead", q, LEAD)
        lantern(26.4, 0.75, 1.8, 31.7, c=LEAD, cap_c=LEAD, cap_m="lead")
    # the Ochavo
    ox, oz = -59.6, -11.9
    with at(0, ox, oz):
        R = 6.7
        L = 2 * R * math.tan(math.pi / 8)
        for k in range(8):
            with at(45 * k):
                o = [op(0, 1.5, 12.6, 15.6, 0)]
                wall(S, -L / 2, L / 2, F0, 17.4, W, R, o)
                recess(S, o[0], 0.4, WL, GL, R, pmat="glass")
                band(S, o[0], 0.3, WL, R + 0.08, foot=True)
                cornice(S, -L / 2 - 0.2, L / 2 + 0.2, 17.0, 0.7, 0.55, WL, R)
                cornice(S, -L / 2 - 0.1, L / 2 + 0.1, 11.0, 0.4, 0.3, WL, R)
                bx(S, -L / 2, -L / 2 + 0.5, F0, 17.0, R, R + 0.16, WL, "xXZ")
                bx(S, L / 2 - 0.5, L / 2, F0, 17.0, R, R + 0.16, WL, "xXZ")
        prism(S, R + 0.4, R + 0.4, 17.4, 17.72, W, 8)
        prof = [(6.2 * math.cos(t), 17.7 + 6.6 * math.sin(t)) for t in np.linspace(0, math.radians(77), 8)]
        for (r0, y0), (r1, y1) in zip(prof, prof[1:]):
            prism("lead", r0, r1, y0, y1, (0.66, 0.65, 0.61), 8, caps="")
        for k in range(8):
            with at(45 * k + 22.5):
                e = 1 / math.cos(math.pi / 8)
                for (r0, y0), (r1, y1) in zip(prof, prof[1:]):
                    ak.add(S, [(-0.28, y0, r0 * e + 0.08), (0.28, y0, r0 * e + 0.08), (0.28, y1, r1 * e + 0.08), (-0.28, y1, r1 * e + 0.08)], WL, (0, 0.6, 1))
        lantern(24.0, 1.55, 4.0, 35.0)
    # sacristy: the long hall with its slate roof
    P = [(-65.2, -29.9), (-37.5, -29.9), (-37.5, -19.2), (-65.2, -19.2)]
    house(P, 13.0, 5.0, W, SLATE, "pizarra", ys=(8.8,), step=5.4)
    house(B132, 12.0, 4.4, W, ys=(2.0, 7.6))
    house(B133, 9.4, 3.0, TC, ys=(1.0, 5.4))
    house(B131, 10.4, 6.4, OCRE, mat="plaster", ys=(-3.0, 1.2, 5.8), step=4.4)
    house(B136, 8.6, 2.2, TC, ys=(2.0,))
    house(B137, 7.6, 2.4, TC, ys=(1.0,))
    house(B139, 8.4, 2.0, TC)
    house(B130, 16.6, 3.0, TC, ys=(6.0, 11.0))
    house(B150, 10.0, 2.2, TC, ys=(6.0,))
    house(B405, 10.5, 2.0, TC)
    # the low courts between them
    deck("empedrado", [(-55.0, -52.5), (-38.5, -52.5), (-37.5, -30), (-56.5, -30)], -1.0, W)
    # San Ildefonso and Santiago
    for ring_, h, war in ((ILDEFONSO, 14.6, False), (SANTIAGO, 18.2, True)):
        A = np.asarray(ring_)
        c = A.mean(0)
        R0 = np.linalg.norm(A - c, axis=1).mean()
        a0 = math.degrees(math.atan2(*(np.subtract(ring_[3], c) if war else np.subtract(ring_[7], c))))
        V = [(c[0] + R0 * math.sin(math.radians(a0 + 45 * k)), c[1] + R0 * math.cos(math.radians(a0 + 45 * k))) for k in range(8)]
        for a, b, L in sides(V):
            m = (np.add(a, b) / 2 - c)
            out = m @ (c - np.array(AC)) > -0.2 * np.linalg.norm(m) * np.linalg.norm(c - np.array(AC))
            with side(a, b):
                if war:                                                       # Santiago: Don Álvaro de Luna's castle-like chapel
                    rect(S, -L / 2, L / 2, F0, h, TL)
                    if out:
                        circ(S, 0, 12.2, 1.35, 2.5, WL, 0.05, 20)
                        circ(S, 0, 12.2, 2.5, 2.75, W, 0.18, 20)
                        disc("glass", 0, 12.2, 1.35, GL, 0.03, 16)
                        for k in range(8):
                            t = k * math.pi / 4
                            circ(S, 0.8 * math.cos(t), 12.2 + 0.8 * math.sin(t), 0.26, 0.4, WL, 0.07, 6)
                    cornice(S, -L / 2, L / 2, h - 0.9, 0.5, 0.35, WL)
                    merlons(S, -L / 2 + 1.2, L / 2 - 1.2, h, 1.7, 1.1, 1.1, 0.55, TL, 0.2, cap_h=0.7)
                    rect(S, -L / 2, L / 2, h - 0.5, h, TL, 0.2)
                else:
                    o = [op(0, 3.0, 4.0, 11.4)] if out else []
                    wall(S, -L / 2, L / 2, F0, h, W, 0.0, o)
                    for w in o:
                        window(S, w, 0.7, W, GL, mould=0.45, cm=WL)
                    cornice(S, -L / 2, L / 2, h - 0.6, 0.6, 0.4, WL)
                    balustrade(S, -L / 2, L / 2, h, 1.1, WL, 0.25, step=1.0)
        for v in V:
            if war:
                prism(S, 1.15, 1.15, F0, h - 1.6, TL, 8, *v)
                prism(S, 1.15, 1.55, h - 1.6, h - 0.6, WL, 8, *v)
                prism(S, 1.5, 1.5, h - 0.6, h + 2.4, TL, 8, *v)
                prism(S, 1.65, 1.65, h + 2.2, h + 2.5, WL, 8, *v)
                for k in range(8):
                    with at(45 * k, *v):
                        if k % 2 == 0:
                            bx(S, -0.45, 0.45, h + 2.5, h + 3.7, 1.05, 1.5, TL, "xXzZY")
                            pinnacle(S, 0, 1.28, h + 3.7, 0.2, 0.9, WL, gab=False, fin=False)
            else:
                d = np.subtract(v, c) / np.linalg.norm(np.subtract(v, c))
                with at(math.degrees(math.atan2(d[0], d[1])), *v):
                    bx(S, -0.8, 0.8, F0, h - 1.0, -0.6, 1.4, W, "xXZY")
                    pinnacle(S, 0, 0.4, h - 1.0, 0.55, 5.0, WL, crock=1)
        deck("teja", V, h - 0.05, TILE)
        fan("teja", V + V[:1], h, (c[0], h + (1.6 if war else 1.0), c[1]), TILE)


# ── The cloister ──
COURT = [(-74.3, 26.7), (-38.7, 26.2), (-38.45, 61.9), (-74.15, 62.8)]


def cloister():
    """Gothic arcades (1389–1425); over them the wooden gallery with its tiled slope, and the upper storey set back."""
    C = np.array(COURT)
    c0 = C.mean(0)
    grow = lambda d: [tuple(np.array(p) + np.sign(np.array(p) - c0) * d) for p in COURT]     # noqa: E731
    fl = 0.6
    body_wall(CLOISTER, F0, 14.6, TL, al=lambda L: rows((9.2,), 1.2, 1.9, 5.2)(L) if L > 9 else [], skip=lambda a, b: a[0] > -36 and b[0] > -36)
    for a, b, L in sides(CLOISTER):
        if L > 3 and not (a[0] > -36 and b[0] > -36):
            with side(a, b):
                cornice(S, -L / 2, L / 2, 14.1, 0.55, 0.4, WL)
                if L > 20 and (a[1] > 70 or a[0] < -80):                          # the urns along the street front
                    n = int(L / 7)
                    for k in range(n + 1):
                        u = -L / 2 + k * L / n
                        bx(S, u - 0.45, u + 0.45, F0, 14.6, 0, 0.55, TL, "xXZ")
                        lat("stone", [(0.25, 0), (0.55, 0.45), (0.5, 0.95), (0.25, 1.2), (0.0, 1.8)], STAT, 6, u, -0.1, 14.6)
    for a, b in ((-58.87, 0),):
        pass
    # outer roof slope up to the ridge, and the inner one down to the upper storey
    O = [(-83.2, 17.8), (-34.3, 16.4), (-34.1, 73.9), (-85.8, 73.6)]
    ridge, upper, gal = grow(6.4), grow(3.6), grow(-0.9)
    for i in range(4):
        j = (i + 1) % 4
        q = lambda R, y: [(R[i][0], y, R[i][1]), (R[j][0], y, R[j][1])]          # noqa: E731
        up("teja", q(O, 14.65) + q(ridge, 17.6)[::-1], TILE)
        up("teja", q(ridge, 17.6) + q(upper, 16.4)[::-1], TILE)
        up("teja", q(upper, 13.8) + q(gal, 11.8)[::-1], TILE)
    deck("teja", CLOISTER, 14.62, TILE, holes=[grow(3.0)])
    for a, b, L in sides(upper):                                              # the yellow upper storey, seen from the court
        with side(b, a):
            n = 9
            al = [op((k - 4) * L / n, 0.9, 14.5, 15.7, 0) for k in range(n)]
            wall("plaster", -L / 2, L / 2, 13.6, 16.4, OCRE, 0.0, al)
            for w in al:
                recess("plaster", w, 0.25, OCRE, DK, pmat="glass")
    for a, b, L in sides(COURT):
        with side(b, a):
            n = 8
            g = L / n
            al = [op((k - 3.5) * g, g - 1.3, fl, 6.2, 0.62 * (g - 1.3)) for k in range(n)]
            wall(S, -L / 2, L / 2, F0, 7.2, W, 0.0, al)
            for w in al:
                recess(S, w, 0.8, WL, DK, pane=False)
                band(S, w, 0.28, WL, 0.07)
            rect(S, -L / 2 - 4, L / 2 + 4, fl, 7.2, WD, -4.4)                     # the painted wall of the gallery
            add_floor(-L / 2 - 4.4, L / 2 + 4.4, -4.4, 0.0, fl)
            for k in range(n + 1):
                with at(0, (k - n / 2) * g, 0):
                    bx(S, -0.4, 0.4, F0, 6.6, 0, 1.0, W, "xXZ")
                    ak.add(S, [(-0.4, 6.6, 1.0), (0.4, 6.6, 1.0), (0.4, 7.2, 0), (-0.4, 7.2, 0)], WL, (0, 1, 1))
            cornice(S, -L / 2, L / 2, 6.9, 0.5, 0.35, WL)
            balustrade("hierro", -L / 2, L / 2, 7.4, 1.0, WOOD, 0.1, step=1.1, th=0.1)     # the wooden gallery
            rect("plaster", -L / 2 - 3, L / 2 + 3, 7.4, 12.6, OCRE, -3.4)
            for k in range(2 * n + 1):
                u = (k / 2 - n / 2) * g
                bx("madera", u - 0.12, u + 0.12, 7.4, 11.7, -0.14, 0.1, WOOD, "xXzZ")
            bx("madera", -L / 2, L / 2, 11.4, 11.8, -0.15, 0.12, WOOD, "zZy")
            for k in range(n):
                rect("madera", (k - 3.5) * g - 0.5, (k - 3.5) * g + 0.5, 7.4, 9.7, WOOD, -3.35)
    # the garden
    deck("cesped", grow(0.0), fl - 0.1, (0.42, 0.48, 0.30))
    for s in (-1, 1):
        for x, z in ((c0[0], c0[1] + 9.6 * s), (c0[0] + 9.6 * s, c0[1])):
            pass
    bx("suelo", c0[0] - 1.3, c0[0] + 1.3, fl - 0.1, fl + 0.02, 27.6, 61.2, W, "Y")
    bx("suelo", -73.2, -39.6, fl - 0.1, fl + 0.05, c0[1] - 1.3, c0[1] + 1.3, W, "Y")
    rng = np.random.default_rng(1226)
    for i in (-1.5, -0.5, 0.5, 1.5):
        for j in (-1.5, -0.5, 0.5, 1.5):
            x, z = c0[0] + i * 8.3, c0[1] + j * 8.3
            for q in (-1, 1):
                bx("jardin", x - 3.1, x + 3.1, fl - 0.1, fl + 0.75, z + q * 3.1 - 0.3, z + q * 3.1 + 0.3, (0.25, 0.34, 0.20), "xXzZY")
                bx("jardin", x + q * 3.1 - 0.3, x + q * 3.1 + 0.3, fl - 0.1, fl + 0.73, z - 2.8, z + 2.8, (0.25, 0.34, 0.20), "xXY")
            for k in range(2):
                a, b, r = rng.uniform(-1.6, 1.6), rng.uniform(-1.6, 1.6), rng.uniform(0.9, 1.6)
                hh = rng.uniform(1.6, 4.6)
                lat("jardin", [(0.15, 0), (r, hh * 0.35), (r * 0.8, hh * 0.75), (0, hh)], (0.27, 0.37, 0.21), 7, x + a, z + b, fl - 0.1)
    lat("jardin", [(0.3, 0), (1.0, 1.4), (0.9, 5), (0.45, 10), (0, 13.0)], (0.20, 0.30, 0.18), 8, c0[0] + 15, c0[1] - 14, fl)
    prism(S, 1.1, 1.1, fl, fl + 0.9, WL, 8, *c0)


def add_floor(u0, u1, w0, w1, y):
    up("empedrado", [(u0, y, w0), (u1, y, w0), (u1, y, w1), (u0, y, w1)], W)


def core():
    """Closing walls between the bodies, so that no gap shows."""
    bx(S, -31.0, -8.2, 8, 16.0, 7.4, 60.0, W, "z")
    bx(S, -36.4, -28.3, F0, 14.0, -30.0, 7.5, W, "xXzZY")
    bx(S, 4.0, 6.05, 12, EAVE, -19.3, -17.0, W, "X")                          # between the choir and the apse
    bx(S, -9.05, -7.0, 12, EAVE, -19.3, -17.0, W, "xZ")
    bx(S, 26.0, 31.4, F0, OUT_S, -19.0, -8.6, W, "xXzZY")


def main():
    nave(); transept(); apse(); leones(); reloj(); west(); tower(); mozarabic(); north(); cloister(); core()
    ak.save("Q1123180", None, vary=0.12, freq=0.07)


if __name__ == "__main__":
    main()
