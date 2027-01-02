"""
Convento de San Marcos (Q744455), León — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The house of the Order of Santiago on the bridge of the pilgrims, from 1515 on: a hundred metres of Plateresque front in two storeys, with the
Baroque gate and its openwork crest, the river tower, the late Gothic church with its deep porch, and the two courts.

Plan: OpenStreetMap way 45660587 (church) and the IGN orthophoto. Heights: IGN lidar. Axes: the front faces +Z (153.8°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q744455"
K.meta(Q, "Convento de San Marcos", 42.601693, -5.5820746, 153.8, "https://www.openstreetmap.org/way/45660587 (the line of the front)", [("Pedro de Larrea", 1522), ("Juan de Orozco", 1540), ("Martín de Villarreal", 1560)], 1716,
       [("OpenStreetMap way 45660587 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/45660587"),
        ("Convento de San Marcos (León) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Convento_de_San_Marcos_(León)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The modern wing of the hotel behind is modelled as a plain volume. Uncertain: the reliefs of the front, drawn simpler.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TI, GL = np.array((0.78, 0.68, 0.52)), np.array((0.86, 0.78, 0.64)), np.array((0.68, 0.48, 0.37)), np.array((0.22, 0.25, 0.32))
M = "sillares"
E = 14.6


def bays(u0, u1, n):
    """n bays of the Plateresque front between u0 and u1."""
    b = (u1 - u0) / n
    al, hi = [], []
    for i in range(n):
        u = round(u0 + b * (i + 0.5), 4)
        al.append(A.op(u, 2.0, 2.6, 6.4, 1.0))
        hi.append(A.op(u, 1.7, 8.7, 12.0, 0))
    A.wall(M, u0, u1, -2.5, 7.6, ST, 0, al)
    A.wall(M, u0, u1, 7.6, E, ST, 0, hi)
    for o in al:
        A.recess("arenisca", o, 0.5, LT, K.GLASS, pmat="glass")
        A.band("arenisca", o, 0.3, LT, 0.1, foot=True)
    for o in hi:
        A.recess("arenisca", o, 0.5, LT, K.GLASS, pmat="glass")
        A.band("arenisca", o, 0.25, LT, 0.1, foot=True)
        u = o[0]
        A.bx("arenisca", u - 1.25, u + 1.25, 12.35, 12.6, 0, 0.35, LT, "xXZYy")
        A.slab("arenisca", [(u - 1.0, 12.6), (u + 1.0, 12.6), (u, 13.4)], 0, 0.2, LT, back=False)
        for s in (-1, 1):
            A.column("arenisca", u + s * 1.12, 0.25, 8.3, 12.35, 0.13, LT, "ionic", 6)
        A.bx("hierro", u - 0.85, u + 0.85, 9.55, 9.63, 0.0, 0.08, K.IRON, "ZYy")
    for i in range(n + 1):
        u = u0 + b * i
        A.bx("arenisca", u - 0.38, u + 0.38, 0, 7.2, 0, 0.3, LT, "xXZ")       # pilaster below, baluster column above
        A.column("arenisca", u, 0.28, 8.2, 13.3, 0.24, LT * 1.02, "corinthian", 8)
        A.pinnacle("arenisca", u, 0.0, E, 0.24, 1.9, LT, gab=False)
    A.bx(M, u0, u1, -2.5, 1.5, 0, 0.4, ST * 0.97, "xXZY")
    for i in range(n * 2):                                     # the medallions of the plinth
        A.disc("arenisca", u0 + b * (i / 2 + 0.25), 0.75, 0.42, LT, 0.46, 10)
    A.cornice("arenisca", u0, u1, 7.2, 0.6, 0.5, LT)
    A.cornice("arenisca", u0, u1, 13.5, 1.0, 0.7, LT)
    A.balustrade("arenisca", u0, u1, E, 1.2, LT, 0.1, step=1.5)


# ── The palace front ──────────────────────────────────────────────────────────
bays(-30.6, -5.4, 7)
bays(3.4, 40.4, 10)
GX = -1.0                                                     # the gate
with A.at(0, GX, 0.9):
    o = A.op(0, 3.6, 0.1, 6.4, 1.8)
    A.wall(M, -4.4, 4.4, -2.5, 16.0, LT, 0, [o])
    A.recess(M, o, 1.0, LT, K.WOOD * 0.9, pmat="madera")
    A.band("arenisca", o, 0.5, LT * 1.04, 0.2, foot=True)
    for y0, y1 in ((0.0, 7.2), (8.2, 13.2)):
        for u in (-3.8, -2.7, 2.7, 3.8):
            A.bx("arenisca", u - 0.4, u + 0.4, y0, y0 + 1.1, 0, 1.0, LT, "xXZY")
            A.column("arenisca", u, 0.55, y0 + 1.1, y1, 0.3, LT * 1.03, "corinthian", 10)
    for y in (7.2, 13.2):
        A.cornice("arenisca", -4.5, 4.5, y, 1.0, 1.1, LT)
    o = A.op(0, 2.0, 8.9, 12.2, 1.0)
    A.flat("glass", A.shape(o), K.GLASS, 0.05)
    A.band("arenisca", o, 0.35, LT, 0.2, foot=True)
    A.slab("arenisca", [(-4.0, 14.2), (4.0, 14.2), (3.4, 18.2), (2.6, 20.6), (1.2, 22.4), (0, 23.0), (-1.2, 22.4), (-2.6, 20.6), (-3.4, 18.2)], -0.5, 0.3, LT)
    A.ring("arenisca", 0, 18.0, 1.5, 2.0, LT * 1.05, 0.5, 20)
    A.disc("stone", 0, 18.0, 1.5, (0.42, 0.48, 0.56), 0.38, 20)
    for u in (-3.9, 3.9):
        A.pinnacle("arenisca", u, -0.1, 14.2, 0.45, 4.2, LT)
    A.person("arenisca", 0, 22.9, -0.1, 3.0, LT * 1.04, wings=True)
for s in (-1, 1):
    with A.at(90 * s, GX + 4.4 * s, 0):
        A.rect(M, -0.95, 0.95, -2.5, 16, LT)

# ── Ranges round the two courts ───────────────────────────────────────────────
OUT = [(-40.5, -55.5), (40.0, -55.5), (40.0, -0.4), (-30.6, -0.4), (-30.6, -10), (-41.0, -10)]
C1, C2 = K.rc(10.0, 33.0, -42.0, -17.0), K.rc(-31.0, -8.0, -46.0, -12.0)
W2 = [K.row(2.4, 1.2, 2.0, 4.0), K.row(8.0, 1.2, 2.4, 4.0)]
K.block(OUT, E, W2, ST, M, LT, roof=3.0, rcol=TI, over=0.2, skip=(2, 3), quoin=False, plinth=0.8, holes=[C1, C2], no=None, slope=None)
# the arcades of the cloister
for a, b, L in A.sides(C1):
    with A.side(b, a):
        n = int(round(L / 4.0))
        al = [A.op(round(-L / 2 + L / n * (i + 0.5), 4), L / n * 0.72, 1.0, 5.4, L / n * 0.36) for i in range(n)]
        for o in al:
            A.flat("stone", A.shape(o), K.DARK * 1.3, 0.14)
            A.band("arenisca", o, 0.3, LT, 0.3, foot=True)
        for i in range(n + 1):
            A.buttress(M, -L / 2 + L / n * i, 0.4, [(1.0, 0, 7.0), (0.6, 7.0, 12.0)], LT)
A.deck("suelo", C1, 0.4, (0.33, 0.42, 0.24))
CXX, CZZ = 21.5, -29.5
for a in range(4):
    with A.at(90 * a, CXX, CZZ):
        A.up("grava", [(-0.9, 0.48, 1), (0.9, 0.48, 1), (0.9, 0.48, 11), (-0.9, 0.48, 11)], K.PAVE)
A.prism("arenisca", 2.0, 2.0, 0.4, 1.3, LT, 12, CXX, CZZ)
A.deck("water", K.octagon(CXX, CZZ, 1.7, n=12), 1.34, (0.2, 0.33, 0.34))
A.column("arenisca", CXX, CZZ, 1.3, 3.0, 0.2, LT, "ionic", 8)
for x, z in ((14, -37), (29, -37), (14, -22), (29, -22)):
    A.leafy(x, z, 0.4, 4.0, 1.8, (0.20, 0.30, 0.16), seed=int(x * 3 - z), n=10)
A.deck("losas", C2, 11.0, K.PAVE)                             # the covered court of the hotel
A.deck("glass", K.rc(-26.5, -10.5, -34, -17), 11.3, (0.38, 0.48, 0.55))
for x in np.linspace(-26.5, -10.5, 7):
    A.bx("hierro", x - 0.08, x + 0.08, 11, 11.5, -34, -17, (0.6, 0.62, 0.64), "xXY")
for z in np.linspace(-34, -17, 7):
    A.bx("hierro", -26.5, -10.5, 11, 11.5, z - 0.08, z + 0.08, (0.6, 0.62, 0.64), "zZY")
K.block(K.rc(30.6, 41.6, -90.0, -55.5), 13.2, W2, ST, M, LT, roof=2.8, rcol=TI, over=0.3)
K.block([(-6.6, -140.0), (13.5, -140.0), (14.2, -62.8), (-6.6, -62.0)], 19.0, [K.row(2 + 3.4 * i, 1.6, 1.9, 3.4, frame=0) for i in range(5)], (0.80, 0.74, 0.64), "plaster", LT, roof=0, quoin=False, plinth=0, corn=0) if False else None
# the river tower
T = K.rc(-41.2, -30.4, -11.0, 0.3)
K.block(T, 20.0, [K.row(2.6, 1.5, 3.2, 5.0, "round"), K.row(8.6, 1.5, 3.0, 5.0), K.row(15.0, 1.6, 3.0, 3.4, "round")], ST, M, LT, y0=-5, roof=2.6, rcol=TI, over=0.5, bands=(7.2, 13.6), corn=0.8)
for p in T:
    A.pinnacle("arenisca", p[0], p[1], 20.0, 0.35, 2.4, LT, gab=False)

# ── The church ────────────────────────────────────────────────────────────────
H = 22.2
for s, x in ((1, 60.4), (-1, 46.0)):
    with A.side((x, -4.5), (x, -40.5)) if s > 0 else A.side((x, -40.5), (x, -4.5)):
        K.gothic_side(36.0, 5, 8.0, H, ST, GL, sill=14.5, head=20.6, ww=0.34, but=(1.6, 1.1), lights=2, pin=3.0)
        A.balustrade("arenisca", -18, 18, H, 1.1, LT, 0.15, step=1.4)
    x2 = x + 4.9 * s
    with A.side((x2, -7.5), (x2, -40.5)) if s > 0 else A.side((x2, -40.5), (x2, -7.5)):
        K.gothic_side(33.0, 5, -2, 11.0, ST, GL, sill=5.0, head=9.4, ww=0.3, but=(0.9, 1.1), lights=2)
    P = sorted((x, x2))
    hi, lo = 12.6, 11.0
    A.up("teja", [(P[0], hi if s > 0 else lo, -40.5), (P[1], lo if s > 0 else hi, -40.5), (P[1], lo if s > 0 else hi, -5), (P[0], hi if s > 0 else lo, -5)], TI)
K.gable_roof(46.0, 60.4, -53.0, -3.0, H, 2.8, TI, "teja", "z", 0.1, ends=ST)
K.block([(40.0, -52.5), (66.0, -52.5), (66.0, -40.0), (40.0, -40.0)], H, [K.row(13.5, 2.2, 6.0, 9.0, "pt")], ST, M, LT, roof=2.8, rcol=TI, over=0.2)
K.block([(46.5, -52.5), (59.5, -52.5), (57.6, -60.0), (48.4, -60.0)][::-1], H, [K.row(12.5, 1.6, 7.0, 6.0, "pt")], ST, M, LT, roof=2.4, rcol=TI, over=0.2)
for x, z in ((40.0, -52.5), (66.0, -52.5), (66, -40), (48.4, -60.0), (57.6, -60.0), (46, -53.3), (60, -53.3)):
    A.bx(M, x - 0.9, x + 0.9, -2, 19.5, z - 0.9, z + 0.9, ST, "xXzZY")
    A.pinnacle("arenisca", x, z, 19.5, 0.6, 5.5, LT)
# front: a great arch between two towers
with A.at(0, 53.2, -3.0):
    w = 6.3
    A.wall(M, -w, w, -2, H + 1.0, ST)
    o = A.op(0, 3.4, 11.0, 17.2, 1.7)
    A.flat("glass", A.shape(o), GL, 0.05)
    A.band("arenisca", o, 0.5, LT, 0.25, foot=True)
    K.door(0, 2.8, 5.4, LT, y=0.1, frame=0.6, kind="round", out=0.3)
    for u in (-1.6, 1.6):
        A.person("arenisca", u * 1.9, 5.8, 0.4, 2.0, LT)
    for v in np.linspace(-5.4, 5.4, 9):                       # shells of Santiago over the walls
        for y in (8.4, 9.9, 18.6, 20.0):
            A.disc("arenisca", v, y, 0.28, LT * 1.05, 0.1, 6)
    o = A.op(0, 10.6, -1, 21.0, 5.3)
    A.wall(M, -w, w, -2, H + 1.0, ST, 2.6, [(0, 10.6, -1.999, 21.0, 5.3)])
    A.recess(M, (0, 10.6, -1.999, 21.0, 5.3), 2.6, ST, K.DARK, 2.6, pane=False)
    A.band("arenisca", (0, 10.6, -1.999, 21.0, 5.3), 0.6, LT, 2.85)
    A.up(M, [(-w, H + 1, 0), (w, H + 1, 0), (w, H + 1, 2.6), (-w, H + 1, 2.6)], ST)
    A.balustrade("arenisca", -w, w, H + 1.0, 1.3, LT, 2.4, step=1.2)
K.tower(K.rc(59.5, 69.0, -8.6, 0.4), 24.0, ST, M, y0=-2, merl=None, para=0.2, roof=2.6, rcol=TI, wins=[(s, 0, y, 1.7, h, "round") for s in range(4) for y, h in ((18.4, 3.6), (9.5, 2.4))], bands=(7.2, 14.0, 17.0, 23.2), quoin=LT)
K.tower(K.rc(40.3, 47.0, -8.6, 0.4), 19.0, ST, M, y0=-2, merl=None, para=0.2, roof=2.0, rcol=TI, wins=[(s, 0, y, 1.2, 2.2, "round") for s in range(4) for y in (9.5, 15.0)], bands=(7.2, 14.0), quoin=LT)
for x in (59.5, 69.0):
    A.pinnacle("arenisca", x, 0.4, 24.0, 0.4, 2.6, LT)
A.deck("losas", K.rc(46.5, 60, -3.0, 0.5), 0.3, K.PAVE)
A.save(Q, footprint=[(-42, -56), (30.2, -56), (30.2, -90.5), (42, -90.5), (42, -61), (67.5, -61), (67.5, -10), (70.5, -9), (70.5, 2.0), (-42, 2.0)])
