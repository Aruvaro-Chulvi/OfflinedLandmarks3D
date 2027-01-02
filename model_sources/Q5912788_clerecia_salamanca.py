"""
La Clerecía de Salamanca (Q5912788) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Jesuit college and church of the Holy Spirit (1617-1754): the Baroque front with its two towers and the bell gable between them,
the great dome, the court of studies and the long wings of the college.

Plan and heights: OpenStreetMap building parts and IGN lidar. Axes: +Z = the front on the Calle de la Compañía (78°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q5912788"
K.meta(Q, "La Clerecía de Salamanca", 40.9627649, -5.6665376, 78, "https://www.openstreetmap.org/way/466919455", [("Juan Gómez de Mora", 1648), ("Andrés García de Quiñones", 1784)], 1754,
       [("OpenStreetMap way 466919455, relation 550350 and their parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/466919455"),
        ("La Clerecía — Wikipedia (es)", "https://es.wikipedia.org/wiki/La_Clerec%C3%ADa_(Salamanca)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TI = np.array((0.83, 0.69, 0.49)), np.array((0.90, 0.78, 0.59)), np.array((0.70, 0.49, 0.36))
GL, LD = np.array((0.22, 0.23, 0.28)), np.array((0.42, 0.41, 0.42))
M, LOW = "arenisca", -7.0
kw = dict(c=ST, mat=M, tc=LT, quoin=False, plinth=0)

# ── The church ────────────────────────────────────────────────────────────────
K.block(K.rc(-20.8, 10.9, 3.6, 24.0), 19.6, [], roof=0, **kw)
K.block(K.rc(-13.4, 3.1, 3.6, 31.6), 26.6, [], y0=18, roof=3.2, rcol=TI, **kw)
K.block(K.rc(-20.8, 10.9, -13.5, 3.6), 26.6, [], roof=3.0, rcol=TI, **kw)
K.block(K.rc(-13.4, 3.1, -22.9, -13.5), 26.6, [], roof=2.6, rcol=TI, **kw)
A.up("teja", [(-13.2, 22.4, 3.6), (-21.0, 19.8, 3.6), (-21.0, 19.8, 24.0), (-13.2, 22.4, 24.0)], TI)
A.up("teja", [(2.9, 22.4, 3.6), (11.1, 19.8, 3.6), (11.1, 19.8, 24.0), (2.9, 22.4, 24.0)], TI)
with A.side((-20.8, -13.5), (-20.8, 24.0)):                   # the side on the street
    for u in np.arange(-18, 19, 6.0):
        A.pilaster(M, u, 1.0, 17.8, 1.0, 0.35, LT, order="tuscan")
    A.cornice(M, -18.7, 18.7, 18.2, 1.4, 0.9, LT)
    K.lights((-9, 3, 9, 15), 11.0, 1.8, 3.6, LT, 0.5, 0.3, glass=GL)
    K.lights((-9, 3, 9, 15), 4.0, 1.4, 2.2, LT, 0, 0.25, glass=GL)
for s, x in ((1, 3.1), (-1, -13.4)):
    with A.side((x, 24.0), (x, 3.6)) if s > 0 else A.side((x, 3.6), (x, 24.0)):
        K.lights((-6.5, 0, 6.5), 22.6, 2.4, 2.6, LT, 0.5, 0.25, glass=GL)
        A.cornice(M, -10.2, 10.2, 25.8, 0.8, 0.5, LT)
with A.side((-20.8, -13.5), (-20.8, 3.6)):
    K.lights((0,), 20.0, 3.0, 4.6, LT, 0.5, 0.3, glass=GL)
    A.cornice(M, -8.5, 8.5, 25.6, 1.0, 0.7, LT)
# ── The dome ──────────────────────────────────────────────────────────────────
CX, CZ = -5.1, -5.1
K.block(K.rc(-13.4, 3.1, -13.4, 3.4), 30.0, [], y0=25, roof=0, **kw)
O = K.octagon(CX, CZ, 8.1)
for a, b, L in A.sides(O):
    with A.side(a, b):
        q = A.op(0, 2.2, 32.4, 36.2, 1.1)
        A.wall(M, -L / 2, L / 2, 29.8, 41.0, ST, 0, [q])
        A.window(M, q, 0.5, LT, GL, lights=1, t=0.2, tmat=M)
        A.band(M, q, 0.35, LT, 0.2, foot=True)
        for u in (-L / 2 + 0.55, -2.0, 2.0, L / 2 - 0.55):
            A.pilaster(M, u, 31.0, 39.4, 0.65, 0.35, LT, order="corinthian")
        A.cornice(M, -L / 2, L / 2, 39.4, 1.6, 1.0, LT)
        A.cornice(M, -L / 2, L / 2, 30.2, 0.8, 0.5, LT)
        A.balustrade(M, -L / 2, L / 2, 41.0, 1.1, LT, 0.5, step=1.1)
for x, z in A.grow(O, 0.6):
    A.pinnacle(M, x, z, 41.0, 0.36, 2.4, LT, gab=False)
K.dome(CX, CZ, 41.0, 7.9, 8.4, LD, "lead", 16, np.array((0.56, 0.55, 0.55)), 32, 4.6, LT, fin=0)
K.cross(CX, CZ, 55.2, 2.8)

# ── The front ─────────────────────────────────────────────────────────────────
ZF = 33.0
US = (-20.2, -15.9, -11.6, -7.4, -2.8, 1.5, 5.8, 10.1)
with A.at(0, 0, ZF):
    doors = [A.op(-5.1, 3.4, 0.2, 6.2, 0), A.op(-13.6, 2.3, 0.2, 4.8, 0), A.op(3.6, 2.3, 0.2, 4.8, 0)]
    A.wall(M, -21.1, 11.0, -1.5, 28.5, ST, 0, doors)
    for q in doors:
        A.recess("madera", q, 0.9, LT, K.WOOD, pmat="madera")
        A.band(M, q, 0.5, LT, 0.3, foot=True)
    A.pediment(M, 3.0, 7.4, 9.0, LT, out=0.9) if False else A.slab(M, [(-7.9, 7.4), (-2.3, 7.4), (-5.1, 9.2)], 0, 0.9, LT)
    for u in US:                                              # the giant half-columns of the lower order
        A.bx(M, u - 0.95, u + 0.95, -1.2, 2.2, 0, 1.5, LT, "xXZY")
        A.column(M, u, 0.75, 2.2, 15.6, 0.72, LT, "corinthian", 12)
        A.bx(M, u - 0.9, u + 0.9, 15.6, 17.0, 0, 1.45, LT, "xXZ")
        A.pilaster(M, u, 19.4, 26.8, 1.0, 0.55, LT, order="corinthian")
    A.cornice(M, -21.1, 11.0, 15.6, 1.4, 0.35, LT)
    A.cornice(M, -21.1, 11.0, 17.0, 1.1, 1.6, LT, ends=True)
    A.cornice(M, -21.1, 11.0, 26.8, 1.7, 1.2, LT, ends=True)
    A.balustrade(M, -21.1, 11.0, 18.1, 1.1, LT, 0.9, step=1.3)
    for u in (-18.05, -13.75, 3.65, 7.95):
        K.lights((u,), 9.6, 1.7, 3.2, LT, 0, 0.35, glass=GL)
        K.lights((u,), 20.4, 1.5, 3.4, LT, 0.5, 0.3, glass=GL)
    for u in (-18.05, 7.95):
        A.person(M, u, 3.4, 0.5, 2.3, LT * 1.05)
    A.flat(M, A.shape(A.op(-5.1, 3.4, 9.6, 13.0, 1.7)), ST * 0.7, 0.04)      # Saint Ignatius over the door, the Assumption above
    A.band(M, A.op(-5.1, 3.4, 9.6, 13.0, 1.7), 0.5, LT, 0.5, foot=True)
    for du, h in ((0, 3.0), (-1.1, 1.8), (1.1, 1.8)):
        A.person(M, -5.1 + du, 9.8, 0.5, h, LT * 1.06)
    A.flat(M, A.shape(A.op(-5.1, 4.4, 19.6, 23.6, 2.2)), ST * 0.7, 0.04)
    A.band(M, A.op(-5.1, 4.4, 19.6, 23.6, 2.2), 0.5, LT, 0.5, foot=True)
    A.person(M, -5.1, 20.6, 0.6, 3.4, LT * 1.06, wings=True)
    for du in (-1.5, 1.5):
        A.person(M, -5.1 + du, 19.9, 0.5, 2.2, LT * 1.06, wings=True)
    A.balustrade(M, -11.0, 0.8, 28.5, 1.1, LT, 0.3, step=1.1)
# the bell gable between the towers
with A.at(0, 0, 32.6):
    for u0, u1, y0, y1, us in ((-10.4, -0.3, 28.5, 36.5, (-7.6, -2.9)), (-8.2, -2.4, 36.5, 41.4, (-5.3,))):
        o = [A.op(u, 2.1, y0 + 1.6, y1 - 2.7, 1.05) for u in us]
        A.wall(M, u0, u1, y0, y1, ST, 0, o)
        with A.at(180, 0, -1.3):
            A.wall(M, -u1, -u0, y0, y1, ST, 0, [A.op(-u, 2.1, y0 + 1.6, y1 - 2.7, 1.05) for u in us])
        A.bx(M, u0, u1, y0, y1, -1.3, 0, ST, "xXY")
        for q in o:
            A.band(M, q, 0.3, LT, 0.2, foot=True)
            A.lat("hierro", [(0, y0 + 3.3), (0.7, y0 + 3.35), (0.5, y0 + 4.3), (0.3, y0 + 4.9), (0, y0 + 5.1)], (0.34, 0.36, 0.28), 8, q[0], -0.65)
        for u in sorted({u0 + 0.6, u1 - 0.6, (u0 + u1) / 2} if len(us) > 1 else {u0 + 0.6, u1 - 0.6}):
            A.pilaster(M, u, y0 + 0.4, y1 - 1.0, 0.8, 0.35, LT, order="corinthian")
        A.cornice(M, u0, u1, y1 - 1.0, 1.0, 0.8, LT, ends=True)
    A.slab(M, [(-8.2, 41.4), (-2.4, 41.4), (-4.0, 43.0), (-5.3, 44.2), (-6.6, 43.0)], -1.2, 0.3, LT)
    K.cross(-5.3, -0.5, 44.0, 2.2)
    for u in (-9.6, -1.0):
        A.pinnacle(M, u, -0.6, 36.5, 0.45, 5.0, LT, gab=False)

# ── The two towers ────────────────────────────────────────────────────────────
for cx, cz in ((5.75, 28.2), (-16.05, 28.1)):
    R = K.rc(cx - 4.9, cx + 4.9, cz - 4.7, cz + 4.9)
    K.block(R, 28.5, [], y0=18, roof=0, **kw)
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.cornice(M, -L / 2, L / 2, 26.8, 1.7, 1.2, LT)
            A.balustrade(M, -L / 2, L / 2, 28.5, 1.1, LT, 0.5, step=1.1)
    for y0, y1, r, ds in ((28.5, 36.5, 3.9, 4.9), (36.5, 46.5, 3.45, 4.0)):
        O = K.octagon(cx, cz, r)
        for i, (a, b, L) in enumerate(A.sides(O)):
            with A.side(a, b):
                q = A.op(0, 1.6, y0 + 1.4, y1 - 3.0 - 0.8, 0.8)
                A.wall(M, -L / 2, L / 2, y0, y1, ST, 0, [q])
                A.recess(M, q, 0.9, LT, K.DARK, pmat="stone")
                A.band(M, q, 0.26, LT, 0.15, foot=True)
                A.lat("hierro", [(0, y0 + 2.6), (0.55, y0 + 2.65), (0.4, y0 + 3.4), (0.25, y0 + 3.9), (0, y0 + 4.0)], (0.34, 0.36, 0.28), 8, 0, -0.5)
                A.cornice(M, -L / 2, L / 2, y1 - 1.1, 1.1, 0.8, LT)
                A.balustrade(M, -L / 2, L / 2, y1, 0.9, LT, 0.4, step=1.1)
                A.cornice(M, -L / 2, L / 2, y0 + 0.3, 0.4, 0.3, LT)
        for x, z in O:
            A.column(M, x + (x - cx) * 0.06, z + (z - cz) * 0.06, y0 + 0.4, y1 - 1.0, 0.33, LT, "corinthian", 8)
            A.pinnacle(M, x, z, y1, 0.25, 1.9, LT, gab=False)
    for sx in (-1, 1):                                        # the corner turrets with their tall pinnacles
        for sz in (-1, 1):
            x, z = cx + sx * 3.75, cz + sz * 3.75
            A.bx(M, x - 0.75, x + 0.75, 28.5, 36.5, z - 0.75, z + 0.75, LT, "xXzZY")
            for y in (29.0, 35.6):
                A.bx(M, x - 0.95, x + 0.95, y, y + 0.6, z - 0.95, z + 0.95, LT, "xXzZY")
            A.prism(M, 0.55, 0.45, 36.5, 41.0, LT, 8, x, z)
            A.prism(M, 0.75, 0.75, 40.6, 41.1, LT, 8, x, z)
            A.spire(M, x, z, 41.1, 0.55, 7.0, LT, 8)
    K.dome(cx, cz, 46.5, 3.5, 5.0, ST, M, 8, LT, 24, 3.6, LT, fin=0)
    K.cross(cx, cz, 55.6, 2.6)

# ── The college: the court of studies and the long wings ──────────────────────
IN = K.rc(20.0, 48.2, -13.0, 15.0)
W = [K.row(0.8, 1.2, 1.8, 5.0), K.row(6.0, 1.3, 2.6, 5.0, balcony=False), K.row(11.6, 1.2, 2.0, 5.0)]
K.block([(10.9, -19.3), (48.3, -19.3), (48.2, 20.8), (10.9, 20.8)], 15.6, [], roof=2.2, rcol=TI, holes=[IN], slope=0.35, **kw)
for a, b, L in A.sides(IN):                                   # giant columns, Baroque windows and a balustrade
    with A.side(b, a):
        n = 6
        p = L / n
        for i in range(n + 1):
            u = -L / 2 + p * i
            A.bx(M, u - 0.85, u + 0.85, -6, -3.4, 0, 1.2, LT, "xXZY")
            A.column(M, u, 0.6, -3.4, 12.4, 0.62, LT, "corinthian", 10)
            A.pinnacle(M, u, 0.6, 15.6, 0.4, 2.6, LT, gab=False)
        us = [-L / 2 + p * (i + 0.5) for i in range(n)]
        K.lights(us, -4.7, 2.2, 4.6, LT, 0.5, 0.35, glass=K.DARK)
        K.lights(us, 1.6, 1.7, 3.0, LT, 0, 0.4, glass=GL)
        K.lights(us, 7.6, 1.5, 2.6, LT, 0.5, 0.35, glass=GL)
        for u in us:
            A.slab(M, [(u - 1.3, 5.0), (u + 1.3, 5.0), (u, 6.0)], 0, 0.35, LT)
            A.ring(M, u, 11.6, 0.45, 0.75, LT, 0.25, 12)
        A.cornice(M, -L / 2, L / 2, 12.4, 1.0, 0.5, LT)
        A.cornice(M, -L / 2, L / 2, 13.4, 1.0, 1.4, LT)
        A.balustrade(M, -L / 2, L / 2, 15.6, 1.1, LT, 0.4, step=1.3)
A.deck("losas", IN, K.gy(34, 1) + 0.15, np.array((0.74, 0.69, 0.60)))
K.block([(10.9, 20.8), (46.7, 20.8), (46.7, 33.35), (10.9, 33.0)], 18.2, W + [K.row(15.0, 0.9, 1.4, 5.0)], roof=3.4, rcol=TI, bands=(4.6,), **kw)
K.block(K.rc(5.5, 55.2, -32.2, -19.3), 18.6, W + [K.row(15.2, 0.9, 1.4, 5.0)], roof=5.6, rcol=TI, **kw)
K.block(K.rc(46.6, 55.0, -54.0, 33.4), 21.0, [K.row(-4.0, 1.2, 1.8, 5.2)] + W + [K.row(16.8, 1.1, 1.8, 5.2)], roof=2.6, rcol=TI, **kw)
K.block(K.rc(55.0, 64.2, -53.4, 33.5), 25.6, [K.row(-2.0, 1.4, 2.4, 5.2), K.row(5.0, 1.4, 2.6, 5.2), K.row(12.0, 1.3, 2.4, 5.2), K.row(21.2, 1.1, 1.6, 5.2)], roof=3.4, rcol=TI, **kw)
K.block(K.rc(64.2, 73.3, -52.8, 33.5), 17.6, [K.row(-4.0, 1.3, 2.0, 4.6), K.row(1.4, 1.3, 2.4, 4.6, balcony=False), K.row(7.2, 1.3, 2.4, 4.6), K.row(13.0, 1.2, 2.0, 4.6)], roof=2.6, rcol=TI, bands=(0.4,), **kw)
K.block([(-20.7, -92.9), (-12.4, -88.8), (-12.4, -23.0), (-20.7, -13.5)], 18.6, [K.row(-1.0, 1.3, 2.0, 5.0), K.row(4.6, 1.3, 2.6, 5.0), K.row(10.0, 1.3, 2.4, 5.0), K.row(15.0, 1.1, 1.8, 5.0)], roof=2.4, rcol=TI, bands=(3.6,), **kw)
K.block([(-12.4, -88.8), (-2.4, -84.0), (-2.4, -22.9), (-12.4, -22.9)], 25.4, [K.row(20.6, 1.2, 1.9, 5.0)], roof=3.6, rcol=TI, **kw)
K.block([(-2.4, -84.0), (5.7, -80.1), (5.5, -32.2), (1.7, -25.0), (3.1, -22.9), (-2.4, -22.9)], 17.0, [K.row(-4.0, 1.3, 2.0, 5.0), K.row(2.0, 1.3, 2.6, 5.0), K.row(8.0, 1.3, 2.4, 5.0), K.row(13.4, 1.1, 1.8, 5.0)], roof=2.4, rcol=TI, **kw)
K.block([(3.1, -22.9), (10.9, -19.3), (10.9, -13.5), (3.1, -13.5)], 16.0, [], roof=1.4, rcol=TI, **kw)
K.block(K.rc(-25.4, -20.7, -36.9, -30.8), 5.4, [K.row(1.0, 1.2, 2.4, 3.0)], roof=1.2, rcol=TI, **kw)
A.save(Q, footprint=[(-22, -94.8), (7, -80.8), (6.8, -33.5), (45.4, -33.3), (45.6, -55.3), (74.5, -54), (74.5, 34.8), (11.2, 35.6), (-21.9, 35.6), (-22, -29.5), (-26.6, -29.5), (-26.6, -38.2), (-22, -38.2)])
