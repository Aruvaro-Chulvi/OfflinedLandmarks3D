"""
Catedral de Valencia, Santa María (Q1466926) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The cathedral on the three squares of old Valencia: the smooth octagon of the Miguelete, the two-storey Gothic lantern with its alabaster windows,
the Baroque Iron Gate, the Gothic gate of the Apostles, the Romanesque gate of the Palace and the Renaissance arcades round the apse.

Plan: OpenStreetMap building parts. Heights: IGN lidar. Axes: +Z = the main front on Plaza de la Reina (220.5°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1466926"
K.meta(Q, "Catedral de Valencia y el Miguelete", 39.4757762, -0.3749419, 220.5, "https://www.openstreetmap.org/way/135630267", [("Arnau Vidal", 1300), ("Andreu Julià", 1420), ("Pere Balaguer", 1424), ("Conrad Rudolf", 1732)], 1482,
       [("OpenStreetMap way 135630267 and its parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/135630267"),
        ("Catedral de Valencia — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_de_Valencia"), ("Miguelete — Wikipedia (es)", "https://es.wikipedia.org/wiki/Miguelete")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TE = np.array((0.80, 0.72, 0.59)), np.array((0.88, 0.81, 0.69)), np.array((0.77, 0.67, 0.55))
AL, GL, BL = np.array((0.46, 0.46, 0.47)), np.array((0.27, 0.27, 0.31)), np.array((0.17, 0.25, 0.42))
M = "arenisca"
kw = dict(c=ST, mat="sillares", tc=LT, quoin=False, plinth=0)


def flat_block(R, y, rows=(), par=1.0, bal=False, **k):
    """A body with the flat paved roof and parapet of the cathedral."""
    K.block(R, y, rows, roof=0, **{**kw, **k})
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.cornice(M, -L / 2, L / 2, y - 0.5, 0.5, 0.35, LT)
            if bal:
                A.balustrade(M, -L / 2, L / 2, y, par, LT, 0.1, step=1.2)
            else:
                A.bx("sillares", -L / 2, L / 2, y, y + par, -0.4, 0, ST, "zZY")
    A.deck("losas", A.grow(R, -0.3), y + 0.06, TE)


# ── Nave, transept, aisles and chapels ────────────────────────────────────────
flat_block(K.rc(-6.9, 7.8, 8.9, 62.8), 19.2, par=0.7)
for s, x in ((1, 7.8), (-1, -6.9)):
    with A.side((x, 62.8), (x, 8.9)) if s > 0 else A.side((x, 8.9), (x, 62.8)):
        for i in range(4):
            u = -26.9 + 13.5 * (i + 0.5)
            K.lights((u,), 14.6, 2.2, 3.8, LT, 0.8, 0.22, glass=GL)
        for i in range(5):
            A.buttress(M, max(-26.2, min(26.2, -26.9 + 13.5 * i)), 1.3, [(1.5, 12, 18.0)], ST)
flat_block([(-28.2, -7.7), (29.5, -7.8), (29.6, 9.3), (-28.2, 9.3)], 19.6, par=0.8)
flat_block([(-14.8, 9.3), (-6.9, 9.3), (-6.9, 62.5), (-21.0, 62.5), (-22.6, 47.2), (-15.4, 47)], 13.6)
flat_block([(-25.3, 9.3), (-14.8, 9.3), (-14.8, 47.0), (-25.4, 46.8), (-25.4, 37.5), (-22.7, 37.4), (-24.2, 30.7), (-22.7, 19.7), (-25.1, 19.7)], 11.0, [K.row(3.0, 1.0, 2.0, 7.0, "round")])
flat_block([(7.8, 9.3), (19.1, 9.3), (19.1, 64.0), (9.7, 66.0), (7.8, 62.5)], 13.6)
flat_block([(19.1, 9.3), (29.8, 9.3), (30.9, 27.2), (40.0, 46.5), (26.0, 47.2), (26.0, 64.5), (19.1, 64.5)], 10.6, [K.row(3.0, 1.0, 2.0, 7.0, "round")])
# the chapel of the Holy Grail (the old chapter house)
flat_block([(26.2, 47.2), (43.2, 46.4), (43.9, 64.1), (26.9, 64.9)], 20.4, [K.row(12.0, 1.4, 4.2, 7.0, "pt")], par=1.1)
for a, b, L in A.sides([(26.2, 47.2), (43.2, 46.4), (43.9, 64.1), (26.9, 64.9)]):
    with A.side(a, b):
        for u in (-L / 2 + 0.8, 0, L / 2 - 0.8):
            A.buttress(M, u, 1.2, [(1.1, -1, 9), (0.7, 9, 18.6)], ST)
# the blue domes of the chapels
for x, z in ((-19.4, 28.2), (-19.8, 14.4), (21, 28.7), (21.7, 14.7), (21.2, 42.4), (21, 54.5), (-19.0, 42.0), (-19.0, 54.4)):
    O = K.octagon(x, z, 4.2)
    K.block(O, 13.4, [K.row(11.2, 1.1, 1.6, 9.0, "round", 0.18)], roof=0, **kw)
    K.dome(x, z, 13.4, 4.1, 3.4, BL, "tejas_vidriadas", 8, LT, 16, 1.0, LT)
# ── Choir, ambulatory and the Renaissance arcades ─────────────────────────────
flat_block([(8.3, -7.8), (-6.9, -7.8), (-6.9, -13.6), (-2.4, -18.0), (3.6, -18.0), (8.3, -13.4)], 19.0, par=0.7)
flat_block([(20.5, -7.8), (-19.9, -7.8), (-16.0, -15.0), (-11, -21.0), (-5, -24.5), (1.5, -25.6), (7.6, -24.6), (13.5, -20.8), (17.4, -14.5)], 13.4, par=0.5)
OB = [(-28.2, -7.7), (-27.1, -16.4), (-22.1, -22.2), (-15.6, -26.6), (-9.8, -29.4), (-0.5, -32.3), (9.9, -34.0)]
IN = [(9.9, -24.0), (-5, -23.5), (-12, -19), (-17, -12), (-18.5, -7.7)]
A.deck("losas", OB + IN, 11.6, TE)


def arcade(L, i):
    A.wall("sillares", -L / 2, L / 2, -1, 4.2, ST)
    n = max(2, round(L / 2.6))
    p = L / n
    us = [-L / 2 + p * (j + 0.5) for j in range(n)]
    for y, h in ((4.2, 3.5), (8.1, 3.5)):
        o = [A.op(u, p * 0.72, y + 0.9, y + h - p * 0.36 - 0.25, p * 0.36) for u in us]
        A.wall(M, -L / 2, L / 2, y, y + h + 0.1, LT, 0, o)
        for q in o:
            A.recess(M, q, 1.6, LT * 0.9, K.DARK * 1.3, pmat="stone")
            A.band(M, q, 0.14, LT * 1.05, 0.08)
        A.balustrade(M, -L / 2, L / 2, y, 0.9, LT, -0.1, step=1.2)
        for u in [-L / 2 + p * j for j in range(n + 1)]:
            A.bx(M, u - 0.14, u + 0.14, y, y + h, 0, 0.18, LT * 1.04, "xXZ")
        A.cornice(M, -L / 2, L / 2, y + h, 0.35, 0.45, LT)
    for u in us[::2]:
        A.flat("glass", A.shape(A.op(u, 1.0, 1.0, 2.6, 0.5)), K.DARK, 0.03)
        A.band(M, A.op(u, 1.0, 1.0, 2.6, 0.5), 0.16, LT, 0.1, foot=True)
    A.balustrade(M, -L / 2, L / 2, 11.9, 1.0, LT, 0.2, step=1.2)


for a, b in zip(OB, OB[1:]):
    with A.side(b, a):
        arcade(np.hypot(b[0] - a[0], b[1] - a[1]), 0)
flat_block([(9.9, -34.0), (21.9, -33.9), (29.3, -21.0), (29.4, -7.8), (17.5, -7.8), (17.3, -14.5), (11.0, -24.0)], 14.8, [K.row(3.0, 1.0, 1.8, 5.0), K.row(9.0, 1.0, 1.8, 5.0)])
# ── The lantern ───────────────────────────────────────────────────────────────
CX, CZ = 0.6, 0.5
for y0, y1, r in ((19.0, 29.4, 7.9), (29.4, 39.0, 7.7)):
    O = K.octagon(CX, CZ, r)
    for a, b, L in A.sides(O):
        with A.side(a, b):
            q = A.op(0, 3.9, y0 + 1.5, y1 - 3.6, 2.7)
            A.wall(M, -L / 2, L / 2, y0, y1, ST, 0, [q])
            A.window(M, q, 0.45, LT, AL, lights=4, t=0.17, tmat=M, n=4)
            A.band(M, q, 0.25, LT, 0.16, foot=True)
            A.cornice(M, -L / 2, L / 2, y1 - 0.45, 0.45, 0.4, LT)
            A.flat(M, [(-2.3, y1 - 1.9), (0, y1 - 0.5), (2.3, y1 - 1.9), (2.1, y1 - 1.9), (0, y1 - 0.75), (-2.1, y1 - 1.9)], LT, 0.12)
    for x, z in O:
        A.prism(M, 0.55, 0.55, y0, y1, LT, 8, x, z)
        A.pinnacle(M, x, z, y1, 0.36, 3.2 if y1 > 35 else 1.6, LT)
O = K.octagon(CX, CZ, 7.7)
for a, b, L in A.sides(O):
    with A.side(a, b):
        A.balustrade(M, -L / 2, L / 2, 39.0, 0.9, LT, 0, step=1.1)
K.hip_roof(O, 39.0, 1.3, TE, "losas", 0)
# ── The Miguelete ─────────────────────────────────────────────────────────────
MX, MZ, R = -11.6, 76.6, 8.3
O = [(MX + R * np.cos(t), MZ + R * np.sin(t)) for t in np.radians(np.arange(8) * 45 + 16)]
TOP = 50.6
for a, b, L in A.sides(O):
    with A.side(a, b):
        q = A.op(0, 1.9, 36.4, 41.6, 1.3)
        A.wall("sillares", -L / 2, L / 2, -1.6, TOP, ST, 0, [q])
        A.recess(M, q, 1.3, LT, K.DARK, pmat="stone")
        A.band(M, q, 0.35, LT, 0.16, foot=True)
        A.lat("hierro", [(0.0, 37.0), (0.62, 37.1), (0.5, 37.7), (0.3, 38.5), (0.0, 38.7)], (0.33, 0.36, 0.30), 8, 0, -0.5)
        A.flat(M, [(-1.7, 43.3), (0, 46.0), (1.7, 43.3), (1.45, 43.3), (0, 45.5), (-1.45, 43.3)], LT, 0.1)
        for y in (11.5, 23.0, 33.8, 47.0):
            A.cornice(M, -L / 2, L / 2, y, 0.45, 0.28, LT)
        A.rect(M, -L / 2 + 0.5, L / 2 - 0.5, 47.6, 50.0, LT * 0.95, 0.04)             # the band of blind tracery
        for j in range(5):
            u = (j - 2) * 1.02
            A.band(M, A.op(u, 0.72, 47.7, 49.0, 0.5), 0.1, LT * 1.04, 0.12)
        A.cornice(M, -L / 2, L / 2, TOP - 0.5, 0.5, 0.45, LT)
        A.balustrade(M, -L / 2, L / 2, TOP, 1.15, LT, 0.2, step=1.1)
        for y in (14.0, 26.0):
            K.slit(0, y, h=1.5) if a[0] > MX else None
for x, z in O:
    A.prism(M, 0.55, 0.55, -1.6, TOP, LT, 8, x, z)
    A.pinnacle(M, x, z, TOP, 0.35, 2.0, LT, gab=False)
A.deck("losas", A.grow(O, 0.2), TOP + 0.02, TE)
with A.at(0, MX, MZ):                                         # the belfry of the great bell
    for w in (-1.5, 1.5):
        for d in (-1.5, 1.5):
            A.bx(M, w - 0.45, w + 0.45, TOP, TOP + 5.0, d - 0.45, d + 0.45, LT, "xXzZ")
    for k in range(4):
        with A.at(90 * k):
            A.wall(M, -1.95, 1.95, TOP + 4.0, TOP + 6.4, LT, 1.95, [A.op(0, 2.1, TOP + 3.9, TOP + 4.6, 1.05)])
            A.cornice(M, -1.95, 1.95, TOP + 6.0, 0.4, 0.35, LT, w=1.95)
            A.pinnacle(M, 1.8, 1.8, TOP + 6.4, 0.25, 1.9, LT, gab=False)
    A.lat("hierro", [(0.0, TOP + 1.9), (1.25, TOP + 2.0), (1.05, TOP + 2.9), (0.65, TOP + 4.1), (0.0, TOP + 4.4)], (0.33, 0.36, 0.30), 12)
    K.block(K.rc(-1.3, 1.3, -1.3, 1.3), TOP + 8.2, [K.row(TOP + 6.7, 0.7, 1.0, 9, "round", 0.1)], y0=TOP + 6.3, roof=0, **{**kw, "mat": M})
    K.dome(0, 0, TOP + 8.2, 1.3, 1.2, BL, "tejas_vidriadas", 8, LT, 12)
    K.cross(0, 0, TOP + 9.5, 1.8)
flat_block([(-20.5, 62.5), (-6.9, 62.5), (-7.5, 69.5), (-18.3, 70.5)], 13.4, par=0.5)
# ── The Iron Gate: the concave Baroque front ──────────────────────────────────
F = [(-4.6, 69.0), (-3.4, 66.2), (-1.4, 64.9), (3.4, 64.9), (5.6, 66.2), (7.2, 69.2)]
for i, (a, b) in enumerate(zip(F, F[1:])):
    L = np.hypot(b[0] - a[0], b[1] - a[1])
    mid = i == 2
    with A.side(a, b):
        top = (24.0, 21.5, 19.5)[abs(i - 2)]
        A.wall(M, -L / 2, L / 2, -1.5, top, LT)
        for y, h, d in ((9.2, 0.9, 0.7), (16.6, 0.8, 0.6)):
            A.cornice(M, -L / 2, L / 2, y, h, d, LT * 1.04)
        A.cornice(M, -L / 2, L / 2, top - 0.5, 0.5, 0.6, LT * 1.04)
        if mid:
            K.door(0, 2.9, 4.8, LT, y=-0.9, out=0.1)
            A.ring(M, 0, 13.2, 1.5, 1.95, LT * 1.05, 0.35, 20)
            A.disc("glass", 0, 13.2, 1.5, GL, 0.08, 20)
            A.slab(M, [(-2.4, top), (2.4, top), (1.7, top + 1.5), (0, top + 2.6), (-1.7, top + 1.5)], -0.6, 0.3, LT)
            A.ring(M, 0, 20.3, 1.0, 1.5, LT * 1.05, 0.5, 14)
            A.person(M, 0, 19.2, 0.5, 2.0, LT * 1.08)
            for s in (-1, 1):
                A.person(M, s * 1.9, top, 0.1, 2.0, LT * 1.08, wings=True)
        else:
            A.person(M, 0, 11.3, 0.7, 2.2, LT * 1.08)
            A.flat(M, A.shape(A.op(0, min(1.5, L - 0.8), 11.1, 13.6, 0.6)), LT * 0.7, 0.03)
            A.flat(M, A.shape(A.op(0, min(1.4, L - 0.8), 2.2, 5.4, 0.6)), LT * 0.7, 0.03)
            A.pinnacle(M, 0, -0.1, top, 0.4, 2.2, LT, gab=False)
for x, z in F:
    A.column(M, x, z + 0.5, 0.6, 9.3, 0.45, LT * 1.05, "corinthian", 10)
    A.bx(M, x - 0.6, x + 0.6, -1.5, 0.6, z - 0.2, z + 1.1, LT, "xXzZY")
    A.column(M, x, z + 0.4, 10.1, 16.7, 0.36, LT * 1.05, "corinthian", 8)
# ── The gate of the Apostles (north) and of the Palace (south) ────────────────
with A.at(-90, -28.2, 0.3):
    A.bx("sillares", -5.9, 5.9, -1, 10.0, -0.5, 2.2, ST, "xXZY")
    for k in range(5):
        w = 7.6 - 0.95 * k
        A.band(M, A.op(0, w, -0.4, 4.6, w * 0.72), 0.46, LT * (1 - 0.05 * (k % 2)), 2.55 - 0.3 * k - 0.01, drop=0.0)
    A.flat(M, A.shape(A.op(0, 3.8, -0.4, 4.6, 2.8)), LT * 0.9, 2.23)
    for u in (-0.95, 0.95):
        A.flat("madera", A.shape(A.op(u, 1.6, -0.3, 3.0, 0.7)), K.WOOD, 2.26)
    A.person(M, 0, 4.4, 2.4, 1.6, LT * 1.06)
    for s in (-1, 1):
        for u in (4.5, 5.4):
            A.person(M, s * u, 2.0, 2.4, 2.0, LT * 1.06)
        A.pinnacle(M, s * 5.9, 1.9, 0, 0.5, 14.5, LT, crock=3)
    A.slab(M, [(-4.9, 8.2), (4.9, 8.2), (0, 14.0)], 2.2, 2.5, LT)
    A.rose(M, 0, 14.2, 3.0, LT, GL, 0.1, petals=6, seg=24)
    A.band(M, A.op(0, 7.6, 10.2, 15.4, 3.6), 0.4, LT, 0.3)
    for u in (-7.6, 7.6):
        A.buttress(M, u, 1.5, [(1.6, -1, 9), (1.1, 9, 18)], ST)
with A.at(90, 29.6, 0.7):
    A.bx("sillares", -5.2, 5.2, -1, 8.6, -0.5, 1.4, ST, "xXZY")
    for k in range(5):
        w = 7.0 - 0.95 * k
        A.band(M, A.op(0, w, -0.6, 3.6, w / 2), 0.46, LT * (1 - 0.05 * (k % 2)), 1.75 - 0.3 * k + 0.9)
    A.flat("madera", A.shape(A.op(0, 2.6, -0.5, 3.4, 1.3)), K.WOOD, 1.45)
    A.cornice(M, -5.2, 5.2, 8.0, 0.6, 0.5, LT, w=1.4)
    K.lights((0,), 11.6, 2.2, 5.0, LT, 0.7, 0.3, glass=GL)
A.save(Q, footprint=[(-30.8, 6.5), (-26.5, 10.5), (-26, 48), (-22.5, 62), (-20.5, 69), (-21.5, 78), (-17.5, 85), (-11, 86.5), (-4, 83), (-1.5, 75), (-4.5, 71), (-3, 67.5), (1, 66.5), (5, 67.5), (7.5, 71), (20, 67), (27, 66.5), (45.5, 65.3), (44.7, 45.5), (41, 45.5), (32, 27), (31.5, -6), (30.5, -21), (22.8, -35), (9.9, -35.2), (-10.5, -30.6), (-23, -23.2), (-28.4, -16.8), (-29.5, -6)])
