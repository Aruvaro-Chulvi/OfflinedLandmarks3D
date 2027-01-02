"""
Convento de San Esteban, Salamanca (Q1742828) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Dominican church and convent (1524-1610): the Plateresque front carved like an altarpiece under its great arch, the portico of the
convent at its side, the long nave with its rows of buttresses, the square lantern and the Cloister of the Kings.

Plan: OpenStreetMap relation 1591543. Heights: IGN lidar. Axes: +Z = the front (266°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1742828"
K.meta(Q, "Convento de San Esteban", 40.9605941, -5.6625193, 266, "https://www.openstreetmap.org/relation/1591543", [("Juan de Álava", 1537), ("Rodrigo Gil de Hontañón", 1577), ("Juan Antonio Ceroni", 1640)], 1610,
       [("OpenStreetMap relation 1591543 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/relation/1591543"),
        ("Convento de San Esteban (Salamanca) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Convento_de_San_Esteban_(Salamanca)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the service wings at the back, drawn as plain volumes.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TI = np.array((0.84, 0.70, 0.49)), np.array((0.91, 0.79, 0.59)), np.array((0.69, 0.49, 0.36))
GL = np.array((0.22, 0.23, 0.28))
M, LOW = "arenisca", -5.0
kw = dict(c=ST, mat=M, tc=LT, quoin=False, plinth=0)


def side(a, b, ys=(LOW, 27.0), us=(), sill=15.0, w=2.2, h=7.0, but=(1.0, 2.6), par=True, every=None):
    """A flank of the church between two points, with its buttresses at us and a window in the middle of every bay."""
    with A.side(a, b):
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        U = list(us)
        A.wall(M, -L / 2, L / 2, ys[0], ys[1], ST)
        K.lights([(p + q) / 2 for p, q in zip(U, U[1:])], sill, w, h, LT, 0.5, 0.3, glass=GL)
        for u in U:
            A.buttress(M, u, but[0], [(but[1], ys[0], 12.0), (but[1] * 0.7, 12.0, ys[1] - 2.0)], ST)
            A.pinnacle(M, u, but[1] * 0.35, ys[1] - 0.4, 0.5, 4.0, LT, crock=2)
        A.cornice(M, -L / 2, L / 2, ys[1] - 0.8, 0.8, 0.6, LT)
        if par:
            A.balustrade(M, -L / 2, L / 2, ys[1], 1.0, LT, 0.2, step=1.4)


# ── The church ────────────────────────────────────────────────────────────────
U5 = np.linspace(-20.8, 20.8, 6)
side((7.0, 49.8), (7.0, 7.6), us=U5)
side((-10.6, 7.6), (-10.6, 49.8), us=U5)
K.gable_roof(-10.6, 7.0, 7.6, 49.8, 27.0, 4.2, TI, "teja", "z", 0.1, ends=ST)
for s, x0, x1 in ((1, 7.0, 13.9), (-1, -18.0, -10.6)):        # the chapels between the buttresses
    R = K.rc(x0, x1, 7.6, 49.8)
    K.block(R, 15.4 if s > 0 else 14.0, [K.row(8.0, 1.5, 3.4, 8.4, "round", 0.28)], roof=0, **kw)
    with A.side((x1, 49.8), (x1, 7.6)) if s > 0 else A.side((x0, 7.6), (x0, 49.8)):
        for u in U5:
            A.buttress(M, u, 0.9, [(0.8, LOW, 13.0)], ST)
            A.pinnacle(M, u, 0, 15.4 if s > 0 else 14.0, 0.5, 4.0, LT, crock=2)
K.block(K.rc(-22.0, 12.4, -11.2, 7.6), 27.6, [K.row(15.0, 2.4, 7.6, 9.0, "round", 0.3)], roof=3.6, rcol=TI, **kw)
K.block([(-10.9, -11.2), (7.2, -11.2), (7.4, -33.6), (-5.8, -33.6), (-10.3, -29.7)], 27.4, [K.row(15.0, 2.2, 7.4, 8.0, "round", 0.3)], roof=4.0, rcol=TI, **kw)
K.block([(-10.9, -18.7), (-17.5, -18.7), (-17.7, -10.5), (-10.9, -10.5)], 20.5, [K.row(9.0, 1.4, 3.0, 6.0, "round")], roof=2.6, rcol=TI, **kw)
T = np.linspace(-np.pi / 2 - 0.5, -np.pi / 2 - np.pi + 0.5, 7)
P = [(-18.5 + 5.3 * np.sin(t), -2.8 + 7.0 * np.cos(t)) for t in T]
for a, b in zip(P, P[1:]):
    pass
for x, z in ((-21.6, -10.8), (12.0, -10.8), (-21.6, 7.2), (12.0, 7.2), (7.0, -33.2), (-10.2, -29.6), (-6.0, -33.4)):
    A.prism(M, 1.1, 1.1, LOW, 28.4, ST, 8, x, z)
    A.pinnacle(M, x, z, 28.4, 0.75, 6.0, LT, crock=3)
for a, b in (((12.4, 7.6), (12.4, -11.2)), ((-22.0, -11.2), (-22.0, 7.6)), ((7.3, -11.2), (7.4, -33.6))):
    with A.side(a, b):
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        A.balustrade(M, -L / 2, L / 2, 27.6, 1.0, LT, 0.3, step=1.4)
# the square lantern
R = K.rc(-10.4, 7.8, -10.6, 6.2)
for a, b, L in A.sides(R):
    with A.side(a, b):
        o = [A.op(u, 2.2, 33.0, 39.0, 1.1) for u in (-5.2, 0, 5.2)]
        A.wall(M, -L / 2, L / 2, 26.0, 43.6, ST, 0, o)
        for q in o:
            A.window(M, q, 0.5, LT, GL, lights=2, t=0.2, tmat=M)
            A.band(M, q, 0.3, LT, 0.18, foot=True)
        for u in (-2.6, 2.6):
            A.buttress(M, u, 0.7, [(0.9, 27, 41.0)], ST)
        A.cornice(M, -L / 2, L / 2, 31.4, 0.5, 0.35, LT)
        A.cornice(M, -L / 2, L / 2, 42.6, 1.0, 0.8, LT)
        A.balustrade(M, -L / 2, L / 2, 43.6, 1.1, LT, 0.3, step=1.3)
K.hip_roof(R, 43.6, 4.6, TI, "teja", 0)
for x, z in R:
    A.prism(M, 1.25, 1.25, 26, 44.4, ST, 8, x, z)
    A.pinnacle(M, x, z, 44.4, 0.85, 6.4, LT, crock=3)

# ── The great front ───────────────────────────────────────────────────────────
ZF, CX = 50.0, -1.8
with A.at(0, CX, ZF):
    for s in (-1, 1):                                         # the two piers that carry the arch
        R = K.rc(*sorted((s * 6.6, s * 9.6)), -2.0, 4.2)
        for a, b, L in A.sides(R):
            with A.side(a, b):
                A.wall(M, -L / 2, L / 2, -1.5, 29.0, ST)
                for y in (9.8, 18.6):
                    A.cornice(M, -L / 2, L / 2, y, 0.7, 0.45, LT)
                A.cornice(M, -L / 2, L / 2, 28.2, 0.8, 0.6, LT)
        with A.at(0, s * 8.1, 4.2):
            for y, h in ((1.0, 2.3), (5.6, 2.3), (11.4, 2.3), (20.2, 2.4)):
                A.flat(M, A.shape(A.op(0, 1.3, y, y + h * 1.05, 0.65)), ST * 0.68, 0.03)
                A.band(M, A.op(0, 1.3, y, y + h * 1.05, 0.65), 0.18, LT, 0.25, foot=True)
                A.person(M, 0, y + 0.1, 0.3, h, LT * 1.05)
            for u in (-1.2, 1.2):
                A.pilaster(M, u, 0.4, 9.6, 0.4, 0.22, LT, order="corinthian")
                A.pilaster(M, u, 10.8, 18.4, 0.4, 0.22, LT, order="corinthian")
        A.pinnacle(M, s * 8.1, 1.2, 29.0, 1.0, 6.6, LT, crock=3)
    q = A.op(0, 13.2, 0, 20.6, 6.6)
    A.wall(M, -6.6, 6.6, 20.0, 31.0, ST, 4.0, [q], n=10)
    A.recess(M, q, 3.6, LT, ST, w0=4.0, pane=True, pmat=M, n=10)
    for t, w in ((0.9, 4.25), (0.5, 4.5)):
        A.band(M, q, t, LT, w, n=10)
    A.cornice(M, -6.8, 6.8, 30.2, 0.8, 0.6, LT, w=4.0)
    A.balustrade(M, -7, 7, 31.0, 1.2, LT, 4.0, step=1.2)
    A.deck("losas", K.rc(-7, 7, -1, 4.0), 31.0, K.PAVE)
    with A.at(0, 0, 0.45):                                    # the stone altarpiece in three storeys
        K.door(0, 3.2, 5.4, LT, y=0.0, frame=0.5, kind="round", out=0.15)
        for k in range(3):
            A.band(M, A.op(0, 4.0 + k, 0, 3.8 + k * 0.5, 2.0 + k * 0.5), 0.45, LT * (1 - 0.05 * (k % 2)), 0.3 + 0.25 * k, foot=True)
        for y0, y1 in ((0.2, 8.6), (9.6, 16.6), (17.4, 21.6)):
            A.cornice(M, -6.5, 6.5, y1, 0.8, 0.7, LT)
            for u in (-6.1, -3.9, 3.9, 6.1):
                A.pilaster(M, u, y0, y1, 0.55, 0.45, LT, order="corinthian")
            for u in (-5.0, 5.0):
                for y in ((y0 + 1.4, y0 + 4.9) if y1 < 20 else (y0 + 0.6,)):
                    A.flat(M, A.shape(A.op(u, 1.2, y, y + 2.0, 0.6)), ST * 0.66, 0.04)
                    A.band(M, A.op(u, 1.2, y, y + 2.0, 0.6), 0.14, LT, 0.25, foot=True)
                    A.person(M, u, y + 0.05, 0.3, 1.9, LT * 1.06)
        A.flat(M, [(-3.3, 10.2), (3.3, 10.2), (3.3, 16.0), (-3.3, 16.0)], ST * 0.72, 0.04)       # the stoning of Saint Stephen
        for u, h, y in ((-2.4, 2.9, 10.3), (-1.4, 2.5, 11.4), (0.1, 2.1, 10.3), (1.3, 2.8, 10.9), (2.4, 3.0, 10.3), (0.4, 2.2, 13.4), (-0.9, 1.9, 13.6)):
            A.person(M, u, y, 0.45, h, LT * 1.06)
        A.band(M, A.op(0, 6.6, 10.2, 13.0, 3.0), 0.3, LT, 0.5, foot=True)
        A.bx(M, -0.16, 0.16, 18.2, 23.4, 0.2, 0.6, LT, "xXZY")                                    # the Calvary on top
        A.bx(M, -1.4, 1.4, 21.6, 21.95, 0.2, 0.6, LT, "xXZYy")
        A.person(M, 0, 18.9, 0.65, 2.9, LT * 1.08)
        for u in (-2.2, 2.2):
            A.person(M, u, 18.2, 0.4, 2.3, LT * 1.06)
for x0, x1, s in ((-17.9, -11.4, -1), (7.8, 13.9, 1)):
    pass
with A.at(0, CX, 45.0):                                       # the gable of the nave behind the arch, with its bell gable
    A.slab(M, [(-8.8, 27.0), (8.8, 27.0), (0, 33.0)], -0.6, 0, ST)
with A.at(0, CX, 49.0):
    o = [A.op(u, 1.5, 33.0, 35.4, 0.75) for u in (-1.5, 1.5)]
    A.wall(M, -3.2, 3.2, 31.0, 37.4, ST, 0, o)
    with A.at(180, 0, -0.9):
        A.wall(M, -3.2, 3.2, 31.0, 37.4, ST, 0, o)
    A.bx(M, -3.2, 3.2, 31.0, 37.4, -0.9, 0, ST, "xXY")
    for q in o:
        A.band(M, q, 0.2, LT, 0.12, foot=True)
        A.lat("hierro", [(0, 33.9), (0.5, 33.95), (0.35, 34.7), (0.2, 35.2), (0, 35.3)], (0.34, 0.36, 0.28), 8, q[0], -0.45)
    A.slab(M, [(-3.4, 37.4), (3.4, 37.4), (0, 39.6)], -0.9, 0.2, LT)
    K.cross(0, -0.4, 39.4, 1.8)

# ── The portico of the convent ────────────────────────────────────────────────
K.block(K.rc(7.2, 22.2, 50.2, 81.4), 13.4, [K.row(8.0, 1.5, 2.6, 4.8, "sq", 0.3)], roof=3.6, rcol=TI, **kw)
with A.side((6.95, 81.4), (6.95, 54.0)):
    n = 9
    p = 27.4 / n
    o = [A.op(-13.7 + p * (i + 0.5), 2.2, 0.0, 4.4, 1.1) for i in range(n)]
    A.wall(M, -13.7, 13.7, -3, 7.0, LT, 2.2, o)
    for q in o:
        A.recess(M, q, 2.0, LT, ST * 0.62, w0=2.2, pmat=M)
        A.band(M, q, 0.28, LT, 2.35)
        A.person(M, q[0] + p / 2, 5.0, 2.3, 1.1, LT * 1.05) if q is not o[-1] else None
    for i in range(n + 1):
        A.pilaster(M, max(-13.4, min(13.4, -13.7 + p * i)), 0.0, 6.0, 0.4, 0.2, LT, w=2.2, order="ionic")
    A.cornice(M, -13.7, 13.7, 6.2, 0.8, 0.6, LT, w=2.2)
    A.up("losas", [(-13.7, 7.05, 0), (-13.7, 7.0, 2.8), (13.7, 7.0, 2.8), (13.7, 7.05, 0)], K.PAVE)
A.bx(M, 4.8, 7.2, -3, 7.0, 81.3, 81.5, ST, "xXZ")
A.deck("losas", [(-8, 54.5), (4.7, 54.5), (4.7, 81.0), (-20, 81.0), (-20, 60)], 0.35, np.array((0.70, 0.66, 0.58)))

# ── The Cloister of the Kings and the wings of the convent ────────────────────
CO = K.rc(20.0, 43.8, 6.6, 31.0)
K.block([(13.9, 1.0), (52.0, 0.5), (52.0, 47.6), (13.9, 47.5)], 13.8, [K.row(1.0, 1.1, 1.8, 5.0), K.row(8.0, 1.2, 2.0, 5.0)], roof=3.0, rcol=TI, holes=[CO], slope=0.34, **kw)
for a, b, L in A.sides(CO):
    with A.side(b, a):
        n = 5
        p = L / n
        us = [-L / 2 + p * (i + 0.5) for i in range(n)]
        for u in us:
            K.lights((u,), 1.1, 3.4, 5.2, LT, 0.5, 0.3, glass=K.DARK)
            for j in (-0.85, 0, 0.85):
                A.bx(M, u + j - 0.08, u + j + 0.08, 1.1, 5.4, 0.05, 0.25, LT, "xXZ")
            for j in (-1.1, 1.1):
                K.lights((u + j,), 9.0, 1.5, 3.4, LT, 0.5, 0.22, glass=K.DARK)
        for i in range(n + 1):
            A.buttress(M, -L / 2 + p * i, 0.6, [(1.0, -1, 7.0), (0.5, 7.0, 13.0)], ST)
        A.cornice(M, -L / 2, L / 2, 7.4, 0.5, 0.4, LT)
        A.cornice(M, -L / 2, L / 2, 13.2, 0.6, 0.5, LT)
A.deck("suelo", CO, K.gy(32, 18) + 0.25, np.array((0.40, 0.46, 0.27)))
A.prism(M, 1.5, 1.5, 0.5, 4.2, LT, 6, 32, 18.8)
K.hip_roof(K.octagon(32, 18.8, 1.7, n=6), 4.2, 1.4, TI, "teja", 0.1)
K.block([(12.4, -42.0), (51.9, -36.4), (51.9, -14.0), (48, 1.0), (13.9, 1.0), (12.4, -11.2)], 20.6, [K.row(3.0, 1.2, 2.2, 5.6), K.row(9.0, 1.4, 3.0, 5.6), K.row(15.6, 1.1, 1.8, 5.6)], roof=4.0, rcol=TI, **kw)
W = [K.row(-1.5, 1.1, 1.8, 4.2), K.row(3.4, 1.2, 2.0, 4.2), K.row(8.4, 1.2, 2.0, 4.2)]
K.block([(51.9, -36.1), (108.4, -36.6), (107.8, -53.6), (61.8, -52.7), (43.4, -54.1), (42.2, -42.8), (51.9, -42)], 13.0, W, roof=3.4, rcol=TI, **kw)
K.block([(35.9, -45.4), (42.2, -45.5), (43.4, -54.1), (39.7, -79.3), (30.7, -78.2)], 12.0, W[1:], roof=3.0, rcol=TI, **kw)
K.block([(52.0, -28.5), (64.8, -28.2), (65.5, 41.8), (52.0, 41.5)], 13.0, W, roof=3.0, rcol=TI, **kw)
K.block([(65.5, 15.2), (85.5, 13.1), (86.4, 3.5), (77.1, -0.2), (65.5, 1.2)], 8.0, W[:2], roof=2.4, rcol=TI, **kw)
K.block([(22.2, 74.7), (56.5, 74.3), (56.5, 80.1), (22.4, 80.0)], 4.6, [K.row(1.0, 1.1, 1.7, 4.0)], roof=1.6, rcol=TI, **kw)
K.block([(56.5, 47.6), (60.9, 46.5), (61.0, 41.8), (52.0, 41.5), (52.0, 47.6)], 12.0, [], roof=1.6, rcol=TI, **kw)
A.save(Q, footprint=[(-19.5, 8.0), (-19.3, 51), (-12.5, 51), (-12.5, 56), (3.6, 56), (3.6, 82.7), (23.5, 83.2), (57.8, 81.4), (57.8, 73), (23.5, 73.4), (23.5, 48.8), (57.5, 48.9), (62.2, 47.5), (62.3, 43), (67, 43), (66.8, 16.3), (86.7, 14.2), (87.6, 2.6), (78.3, -1.4), (66.7, 0), (66.1, -29.5), (53.2, -29.8), (53.2, -34.9), (109.7, -35.3), (109, -54.9), (62, -54), (44.8, -55.4), (40.8, -80.8), (29.3, -79.4), (34.6, -44.1), (11, -43.2), (10.8, -12.4), (8.7, -12.4), (8.7, -35), (-6.3, -35), (-11.6, -30.3), (-12.4, -20), (-18.8, -20), (-19, -12.4), (-23.3, -12.2), (-23.3, 8.0)])
