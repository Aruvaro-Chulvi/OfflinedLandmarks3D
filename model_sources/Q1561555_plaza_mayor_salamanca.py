"""
Plaza Mayor de Salamanca (Q1561555) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Baroque square of Alberto de Churriguera (1729-1755): eighty-eight arches on granite floor, three storeys of balconies, medallions of kings
and captains, a balustrade with pinnacles all round, the Town Hall on the north side and the Royal Pavilion on the east.

Plan: OpenStreetMap way 78180390 and the buildings round it. Heights: IGN lidar. Axes: -Z = the Town Hall (194.5°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1561555"
K.meta(Q, "Plaza Mayor de Salamanca", 40.965, -5.6640475, 194.5, "https://www.openstreetmap.org/way/78180390", [("Alberto de Churriguera", 1750), ("Andrés García de Quiñones", 1784)], 1755,
       [("OpenStreetMap way 78180390 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/78180390"),
        ("Plaza Mayor de Salamanca — Wikipedia (es)", "https://es.wikipedia.org/wiki/Plaza_Mayor_de_Salamanca")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the backs of the houses and the church of San Martín, drawn as plain volumes.", keep=True, ground_at=[0, 0], seat_plinth=False, seat_steps=False)
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TI = np.array((0.83, 0.68, 0.47)), np.array((0.91, 0.78, 0.58)), np.array((0.70, 0.48, 0.35))
GL, WH = np.array((0.24, 0.25, 0.28)), np.array((0.86, 0.84, 0.78))
M = "arenisca"
kw = dict(c=ST, mat="sillares", tc=LT, quoin=False, plinth=0)
NW, NE, SE, SW = (-43.0, -40.6), (40.5, -39.7), (35.4, 41.0), (-40.6, 40.6)
HA, HB = -16.1, 13.6                                          # the Town Hall on the north side
T0 = 15.6


def houses(a, b, n, gates=(), royal=None):
    """One side of the square seen from it: a to b left to right, n arches; gates = arches that open to a street."""
    with A.side(a, b):
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        p = L / n
        us = [-L / 2 + p * (i + 0.5) for i in range(n)]
        roy = [i for i in range(n) if royal and royal[0] <= i <= royal[1]]
        o = [A.op(u, p - 0.95, 0.0, 5.2 if i in gates else 4.1, (p - 0.95) / 2) for i, u in enumerate(us)]
        A.wall(M, -L / 2, L / 2, -0.6, 6.6, ST, 0, o)
        for i, q in enumerate(o):
            A.recess(M, q, 4.2, LT, ST * (0.42 if i in gates else 0.62), pmat="stone" if i in gates else M)
            A.band(M, q, 0.28, LT, 0.12)
        for i in range(n + 1):                                # the medallions over the pillars
            u = max(-L / 2 + 0.5, min(L / 2 - 0.5, -L / 2 + p * i))
            A.ring(M, u, 5.3, 0.36, 0.56, LT, 0.16, 12)
            A.disc(M, u, 5.3, 0.36, LT * 0.92, 0.10, 10)
            A.bx(M, u - 0.42, u + 0.42, -0.6, 0.5, 0, 0.1, LT, "xXZY")
        A.cornice(M, -L / 2, L / 2, 6.3, 0.35, 0.3, LT)
        o = [A.op(u, 1.15, y, y + 2.15, 0.0) for y in (6.95, 9.95, 12.55) for u in us]
        for y0, y1, y in ((6.6, 9.6, 6.95), (9.6, 12.4, 9.95), (12.4, T0, 12.55)):
            A.wall("sillares", -L / 2, L / 2, y0, y1, ST, 0, [A.op(u, 1.15, y + 0.05, y + 2.15, 0) for u in us])
        for q in o:
            A.recess("glass", q, 0.3, LT, GL, pmat="glass")
            A.band(M, q, 0.2, LT, 0.09, foot=True)
            u, y = q[0], q[2] if len(q) > 2 else 0
        for y in (6.95, 9.95, 12.55):
            for u in us:
                A.bx("madera", u - 0.04, u + 0.04, y, y + 2.1, -0.28, -0.2, WH, "xXZ")
                A.slab(M, [(u - 0.85, y + 2.36), (u + 0.85, y + 2.36), (u, y + 2.62)], 0, 0.2, LT)
            A.bx(M, -L / 2, L / 2, y - 0.22, y - 0.02, 0, 0.75, LT, "ZYy")         # the running iron balconies
            A.add("hierro", [(-L / 2, y + 0.92, 0.72), (L / 2, y + 0.92, 0.72), (L / 2, y + 0.98, 0.72), (-L / 2, y + 0.98, 0.72)], K.IRON if hasattr(K, "IRON") else np.array((0.16, 0.16, 0.17)), (0, 0, 1))
            for w in np.arange(-L / 2 + 0.3, L / 2, 0.45):
                A.add("hierro", [(w - 0.03, y, 0.72), (w + 0.03, y, 0.72), (w + 0.03, y + 0.95, 0.72), (w - 0.03, y + 0.95, 0.72)], np.array((0.16, 0.16, 0.17)), (0, 0, 1))
        for i in range(n + 1):
            u = max(-L / 2 + 0.3, min(L / 2 - 0.3, -L / 2 + p * i))
            A.bx(M, u - 0.28, u + 0.28, 6.6, T0 - 0.6, 0, 0.14, LT, "xXZ")
            if not (roy and roy[0] < i <= roy[-1]):
                A.pinnacle(M, u, -0.2, T0 + 1.0, 0.22, 2.5, LT, gab=False)
        A.cornice(M, -L / 2, L / 2, T0 - 0.6, 0.6, 0.7, LT)
        A.balustrade(M, -L / 2, L / 2, T0, 1.0, LT, 0.1, step=0.95)
        if roy:                                               # the Royal Pavilion and its gable with Ferdinand III
            u0, u1 = us[roy[0]] - p / 2, us[roy[-1]] + p / 2
            c = (u0 + u1) / 2
            A.bx(M, u0, u1, T0 - 0.1, T0 + 2.6, -0.8, 0.3, ST, "xXzZY")
            A.cornice(M, u0, u1, T0 + 2.1, 0.5, 0.5, LT, w=0.3, ends=True)
            A.slab(M, [(c - 3.4, T0 + 2.6), (c + 3.4, T0 + 2.6), (c + 2.0, T0 + 4.6), (c, T0 + 5.8), (c - 2.0, T0 + 4.6)], -0.7, 0.3, LT)
            A.flat(M, [(c - 1.3, T0 + 2.9), (c + 1.3, T0 + 2.9), (c + 1.0, T0 + 4.6), (c, T0 + 5.1), (c - 1.0, T0 + 4.6)], LT * 1.05, 0.42)
            for u in (u0 + 0.5, c - 3.6, c + 3.6, u1 - 0.5):
                A.pinnacle(M, u, -0.2, T0 + 2.6, 0.3, 3.0, LT, gab=False)
            for u in (u0 + 0.35, c - p, c + p, u1 - 0.35):
                A.pilaster(M, u, 0.2, 6.2, 0.6, 0.35, LT, order="tuscan")


houses(SW, NW, 21, gates=(10,)) if False else None
with A.at(0, 0, 0):
    pass
houses((-43.0, -40.6), (HA, -40.3), 7)
houses((HB, -39.9), (40.5, -39.7), 7, gates=(5,))
houses(NE, SE, 21, gates=(10,), royal=(8, 12)) if False else None
houses((SW[0], SW[1]), (NW[0], NW[1]), 21, gates=(11,))       # west: its outside looks to +X
houses((NE[0], NE[1]), (SE[0], SE[1]), 21, gates=(10,), royal=(8, 12))
houses((SE[0], SE[1]), (SW[0], SW[1]), 20, gates=(3, 17))

# ── The Town Hall ─────────────────────────────────────────────────────────────
with A.at(0, (HA + HB) / 2, -39.0):
    W = (HB - HA) / 2
    us = [-11.2, -5.9, 0, 5.9, 11.2]
    o = [A.op(u, 4.6 if u else 5.0, 0.0, 4.4, 2.3 if u else 2.5) for u in us]
    A.wall(M, -W, W, -0.6, 8.2, ST, 0, o)
    for q in o:
        A.recess(M, q, 4.6, LT, ST * 0.55, pmat=M)
        A.band(M, q, 0.4, LT, 0.2)
        A.ring(M, q[0], 7.55, 0.0, 0.45, LT, 0.25, 8)
    rows = ((8.2, 14.0, 9.2, 3.2), (14.0, 19.4, 14.9, 2.9))
    for y0, y1, y, h in rows:
        oo = [A.op(u, 1.7, y, y + h, 0) for u in us]
        A.wall(M, -W, W, y0, y1, ST, 0, oo)
        for q in oo:
            A.recess("glass", q, 0.4, LT, GL, pmat="glass")
            A.band(M, q, 0.4, LT, 0.25, foot=True)
            A.slab(M, [(q[0] - 1.6, y + h + 0.5), (q[0] + 1.6, y + h + 0.5), (q[0], y + h + 1.5)], 0, 0.5, LT)
            A.bx(M, q[0] - 1.6, q[0] + 1.6, y - 0.35, y - 0.05, 0, 1.1, LT, "xXZYy")
            A.balustrade("hierro", q[0] - 1.5, q[0] + 1.5, y - 0.05, 0.95, np.array((0.17, 0.17, 0.18)), 1.0, step=0.4)
    for u in (-14.2, -8.6, -3.0, 3.0, 8.6, 14.2):
        for d in (0,):
            A.bx(M, u - 0.55, u + 0.55, -0.6, 1.2, 0, 0.9, LT, "xXZY")
            A.column(M, u, 0.5, 1.2, 7.4, 0.36, LT, "ionic", 10)
            A.column(M, u, 0.45, 8.9, 18.2, 0.36, LT, "corinthian", 10)
        A.pinnacle(M, u, 0.0, 20.6, 0.34, 3.2, LT, gab=False)
    A.cornice(M, -W, W, 7.4, 0.8, 1.0, LT, ends=True)
    A.cornice(M, -W, W, 18.2, 1.2, 1.1, LT, ends=True)
    A.balustrade(M, -W, W, 19.4, 1.1, LT, 0.5, step=1.0)
    # the bell gable with its allegories and the clock
    A.bx(M, -7.0, 7.0, 19.4, 22.6, -1.6, 0.1, ST, "xXzZY")
    A.ring(M, 0, 21.0, 0.95, 1.3, LT, 0.25, 20)
    A.disc("stone", 0, 21.0, 0.95, np.array((0.93, 0.92, 0.88)), 0.2, 20)
    for a, l in ((60, 0.6), (-40, 0.8)):
        t = np.radians(a)
        A.add("hierro", [(-0.05 * np.cos(t), 21.0 + 0.05 * np.sin(t), 0.27), (0.05 * np.cos(t), 21.0 - 0.05 * np.sin(t), 0.27), (l * np.sin(t) + 0.03, 21.0 + l * np.cos(t), 0.27), (l * np.sin(t) - 0.03, 21.0 + l * np.cos(t), 0.27)], np.array((0.12, 0.12, 0.13)), (0, 0, 1))
    A.cornice(M, -7.0, 7.0, 22.1, 0.5, 0.5, LT, w=0.1, ends=True)
    for y0, y1, w, bs in ((22.6, 27.6, 4.4, (-2.6, 0, 2.6)), (27.6, 31.0, 1.7, (0,))):
        oo = [A.op(u, 1.5, y0 + 0.9, y1 - 1.8, 0.75) for u in bs]
        A.wall(M, -w, w, y0, y1, ST, 0, oo)
        with A.at(180, 0, -1.3):
            A.wall(M, -w, w, y0, y1, ST, 0, oo)
        A.bx(M, -w, w, y0, y1, -1.3, 0, ST, "xXY")
        for q in oo:
            A.band(M, q, 0.2, LT, 0.12, foot=True)
            A.lat("hierro", [(0, y0 + 1.7), (0.5, y0 + 1.75), (0.35, y0 + 2.4), (0.2, y0 + 2.8), (0, y0 + 2.9)], (0.34, 0.36, 0.28), 8, q[0], -0.65)
        A.cornice(M, -w, w, y1 - 0.5, 0.5, 0.45, LT, ends=True)
    A.slab(M, [(-1.8, 31.0), (1.8, 31.0), (0, 32.4)], -1.2, 0.2, LT)
    K.cross(0, -0.5, 32.2, 1.8)
    for u in (-6.2, -5.0, 5.0, 6.2):
        A.person(M, u, 22.6, -0.6, 2.7, LT * 1.05)
for u in (HA, HB):
    with A.at(90 if u > 0 else -90, u, -39.3):
        A.rect(M, -0.35, 0.35, -0.6, 19.4, ST)

# ── The houses behind, with their backs to the streets ────────────────────────
BR = [K.row(1.0, 1.3, 2.4, 3.4), K.row(5.0, 1.1, 2.0, 3.4, balcony=True), K.row(8.6, 1.1, 2.0, 3.4, balcony=True), K.row(12.2, 1.1, 1.8, 3.4)]
RO = dict(roof=3.0, rcol=TI)


def front(ring, p):
    """The side of the ring whose middle is nearest to p: the one already drawn as a front of the square."""
    d = [np.hypot((a[0] + b[0]) / 2 - p[0], (a[1] + b[1]) / 2 - p[1]) for a, b, _ in A.sides(ring)]
    return (int(np.argmin(d)),)


def back(ring, y, p, rows=BR, c=ST, **k):
    K.block(ring, y, rows, **{**kw, "c": c, **RO, **k}, skip=front(ring, p))


K.block([(HA, -50.0), (HB, -50.0), (HB, -39.6), (HA, -39.6)], 19.4, [K.row(2.0, 1.2, 2.4, 4.0), K.row(8.4, 1.2, 2.4, 4.0), K.row(14.0, 1.2, 2.4, 4.0)], roof=2.6, rcol=TI, skip=front([(HA, -50.0), (HB, -50.0), (HB, -39.6), (HA, -39.6)], (-1.2, -39.6)), **kw)
e = 0.25
back([(-55.0, -48.8), (HA, -49.0), (HA, -40.3 - e), (-43.0 - e, -40.6 - e), (-55.0, -40.6)], 15.4, (-29, -40.6))
back([(HB, -48.0), (47.0, -45.2), (47.0, -39.7), (40.5, -39.7 - e), (HB, -39.9 - e)], 15.4, (27, -40.0))
back([(-54.5, -40.6), (-43.0 - e, -40.6), (-40.6 - e, 40.6), (-52.0, 47.0)], 15.4, (-42, 0))
back([(40.5 + e, -39.7), (48.0, -40.0), (45.0, 42.0), (35.4 + e, 41.0)], 15.4, (38, 0), roof=2.2)
back([(47.2, -24.0), (57.9, -21.0), (56.6, 1.5), (54.4, 30.0), (52.5, 41.0), (45.0, 42.0)], 19.0, (46, 9), roof=1.8)
back([(35.4, 41.0 + e), (36.0, 56.4), (8.6, 56.4), (8.6, 41.0 + e)], 15.4, (22, 41), roof=3.6)
back([(8.6, 41.0 + e), (8.6, 56.4), (1.5, 58.0), (-8.0, 50.4), (-28.0, 52.0), (-31.0, 46.0), (-52.0, 47.0), (-40.6, 40.6 + e)], 15.4, (-16, 40.8))
# San Martín, the Romanesque church wrapped by the houses of the square
SM = [(-27.8, 53.4), (-25.5, 60.4), (-39.3, 66.4), (-36.7, 74.8), (-42.5, 76.7), (-40.9, 84.1), (-35.7, 83.3), (-32.4, 92.0), (-25.0, 89.2), (-20.3, 96.3), (-8.2, 91.2), (-11.2, 84.9), (1.6, 76.5), (6.7, 64.9), (5.1, 59.5), (-8.0, 51.4)]
K.block(SM[::-1], 13.0, [K.row(6.0, 1.0, 2.6, 6.0, "round", 0.25)], roof=2.4, rcol=TI, **kw)
K.block([(-37.5, 70.0), (4.6, 61.0), (6.2, 69.0), (-35.6, 79.5)], 17.0, [K.row(13.8, 1.0, 2.0, 6.5, "round", 0.25)], y0=10, roof=2.6, rcol=TI, **kw)
# ── The granite floor of the square ───────────────────────────────────────────
PV = np.array((0.68, 0.66, 0.62))
F = [NW, NE, SE, SW]
c = np.mean(F, 0)
I1 = [tuple(c + (np.array(p) - c) * 0.62) for p in F]
I2 = [tuple(c + (np.array(p) - c) * 0.585) for p in F]
EX = [(-47.5, -45), (45, -44), (40, 45.4), (-45, 45)]
A.deck("losas", EX, 0.12, PV, holes=[I1])
A.deck("losas", I1, 0.12, PV * 0.84, holes=[I2])
A.deck("losas", I2, 0.12, PV * 1.05)
for x in (-22, 16):                                           # the four great lamp posts
    for z in (-20, 19):
        A.prism("hierro", 0.5, 0.35, 0.1, 0.9, (0.2, 0.2, 0.2), 8, x, z)
        A.prism("hierro", 0.1, 0.07, 0.9, 5.2, (0.2, 0.2, 0.2), 6, x, z)
        for k in range(4):
            t = np.radians(90 * k)
            A.limb("hierro", (x, 4.6, z), (x + 0.8 * np.sin(t), 5.0, z + 0.8 * np.cos(t)), 0.05, 0.04, (0.2, 0.2, 0.2), 4)
            A.ball("glass", x + 0.8 * np.sin(t), 5.3, z + 0.8 * np.cos(t), 0.24, (0.92, 0.90, 0.80), 6)
A.save(Q, footprint=[(-56.5, -50.3), (-16, -51.5), (14, -51.5), (48.5, -46.5), (49.3, -25), (59.4, -22), (58, 2), (55.8, 30.5), (54, 42.5), (37.4, 44.5), (37.4, 57.8), (8, 58.2), (8.2, 65.5), (2.8, 77.5), (-9.5, 85.5), (-6.5, 92), (-21, 98), (-25.8, 91), (-33.2, 93.8), (-36.6, 85), (-42, 85.6), (-44.2, 75.8), (-38.5, 73.5), (-41, 65.5), (-27.3, 59.6), (-29.5, 53), (-32, 47.6), (-53, 48.6)])
