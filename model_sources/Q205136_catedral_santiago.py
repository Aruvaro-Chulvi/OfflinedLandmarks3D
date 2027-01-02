"""
Catedral de Santiago de Compostela (Q205136) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The goal of the Way of Saint James: the Romanesque cross-shaped church under the Baroque front of the Obradoiro (1738-1750), the clock tower of
the Berenguela, the dome of the crossing, the Renaissance cloister and the palace of Gelmírez.

Plan: OpenStreetMap building parts. Heights: IGN lidar. Axes: +Z = the front of the Obradoiro (262.5°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q205136"
K.meta(Q, "Catedral de Santiago de Compostela", 42.8806006, -8.544371, 262.5, "https://www.openstreetmap.org/?mlat=42.8806&mlon=-8.54437 (the crossing)", [("Maestro Mateo", 1217), ("Domingo de Andrade", 1712), ("Fernando de Casas Novoa", 1750)], 1750,
       [("OpenStreetMap building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/?mlat=42.8806&mlon=-8.54437"),
        ("Catedral de Santiago de Compostela — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_de_Santiago_de_Compostela")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the chapels on the north side, drawn as plain volumes.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT = np.array((0.70, 0.66, 0.57)), np.array((0.80, 0.76, 0.66))
RF, TI, GL = np.array((0.66, 0.63, 0.56)), np.array((0.66, 0.46, 0.35)), np.array((0.21, 0.23, 0.27))
M = "arenisca"
kw = dict(c=ST, mat="sillares", tc=LT, quoin=False, plinth=0)
SL = dict(rcol=RF, rmat="losas")


def crest(a, b, y, step=3.0, pin=2.6):
    """Balustrade and pinnacles along the top of a wall."""
    with A.side(a, b):
        L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        A.cornice(M, -L / 2, L / 2, y - 0.6, 0.6, 0.6, LT)
        A.balustrade(M, -L / 2, L / 2, y, 1.1, LT, 0.15, step=1.3)
        n = max(1, round(L / step))
        for i in range(n + 1):
            A.pinnacle(M, -L / 2 + L / n * i, 0.0, y, 0.3, pin, LT, gab=False)


# ── The Romanesque cross ──────────────────────────────────────────────────────
K.block(K.rc(-11.8, 11.2, 12, 57), 19.0, [], roof=None, **kw)
K.gable_roof(-11.8, 11.2, 12, 64, 19.0, 4.0, RF, "losas", "z", 0.4, ends=ST)
K.block(K.rc(-27.2, 30.4, -6.6, 14.5), 19.0, [], roof=None, **kw)
K.gable_roof(-27.2, 30.4, -6.6, 14.5, 19.0, 4.0, RF, "losas", "x", 0.4, ends=ST)
for a, b, n in (((11.2, 57), (11.2, 14.5), 8), ((-11.8, 14.5), (-11.8, 57), 8), ((-27.2, 14.5), (-11.8, 14.5), 3), ((11.2, 14.5), (30.4, 14.5), 3), ((-11.8, -6.6), (-27.2, -6.6), 3), ((30.4, -6.6), (11.2, -6.6), 3)):
    with A.side(a, b):
        L = abs(b[0] - a[0]) + abs(b[1] - a[1])
        p = L / n
        for i in range(n):
            u = -L / 2 + p * (i + 0.5)
            A.band(M, A.op(u, p - 1.7, 2.0, 15.4, (p - 1.7) / 2), 0.4, LT, 0.3)
            K.lights((u,), 12.2, 1.3, 2.8, LT, 0.5, 0.3, glass=GL)
            K.lights((u,), 5.0, 1.2, 3.4, LT, 0.5, 0.3, glass=GL)
        for i in range(n + 1):
            A.buttress(M, max(-L / 2 + 0.6, min(L / 2 - 0.6, -L / 2 + p * i)), 0.6, [(0.9, -7, 17.4)], ST)
        A.cornice(M, -L / 2, L / 2, 18.4, 0.6, 0.5, LT)
        A.merlons(M, -L / 2, L / 2, 19.0, 1.0, 0.9, 0.8, 0.45, LT, w=0.3)
# ── The dome of the crossing ──────────────────────────────────────────────────
O = K.octagon(-0.2, -0.6, 5.7)
for a, b, L in A.sides(O):
    with A.side(a, b):
        q = A.op(0, 1.9, 24.0, 28.4, 0.95)
        A.wall(M, -L / 2, L / 2, 18, 31.0, ST, 0, [q])
        A.window(M, q, 0.4, LT, GL, lights=2, t=0.18, tmat=M)
        A.band(M, q, 0.3, LT, 0.16, foot=True)
        A.cornice(M, -L / 2, L / 2, 30.2, 0.8, 0.7, LT)
        A.balustrade(M, -L / 2, L / 2, 31.0, 1.0, LT, 0.3, step=1.1)
for x, z in A.grow(O, 0.3):
    A.prism(M, 0.6, 0.6, 18, 31.4, LT, 8, x, z)
    A.pinnacle(M, x, z, 31.4, 0.36, 3.4, LT)
K.dome(-0.2, -0.6, 31.0, 5.5, 4.6, RF, "losas", 8, LT, 24, 2.8, LT, fin=0)
K.cross(-0.2, -0.6, 39.4, 2.0)

# ── The front of the Obradoiro ────────────────────────────────────────────────
TOW = ((-14.2, 59.9), (12.3, 59.9))
Y0 = -8.5
with A.at(0, -0.9, 64.4):                                     # the "mirror": the great window between the towers
    q = A.op(0, 5.6, 9.2, 19.4, 2.8)
    A.wall(M, -6.2, 6.2, Y0, 30.4, ST, 0, [q])
    A.recess("glass", q, 0.7, LT, GL, pmat="glass")
    for u in np.linspace(-2.0, 2.0, 5):
        A.bx(M, u - 0.07, u + 0.07, 9.2, 21.2, -0.55, -0.35, LT, "xXZ")
    for y in (11.6, 14, 16.4, 18.8):
        A.bx(M, -2.8, 2.8, y - 0.07, y + 0.07, -0.55, -0.35, LT, "ZYy")
    A.band(M, q, 0.7, LT, 0.35, foot=True)
    for u in (-1.5, 1.5):
        K.door(u, 2.3, 5.0, LT, y=-0.4, frame=0.45, out=0.1, kind="round")
    K.lights((-4.7, 4.7), 1.0, 1.1, 2.6, LT, 0.5, 0.25, glass=GL)
    for s in (-1, 1):
        A.column(M, s * 3.7, 0.7, 0, 7.2, 0.42, LT, "corinthian", 10)
        A.column(M, s * 5.5, 0.7, 0, 7.2, 0.42, LT, "corinthian", 10)
        A.column(M, s * 3.9, 0.7, 9.0, 21.6, 0.5, LT, "corinthian", 10)
        A.column(M, s * 5.5, 0.7, 9.0, 21.6, 0.5, LT, "corinthian", 10)
        A.pilaster(M, s * 5.2, 24.0, 29.2, 0.9, 0.5, LT, order="corinthian")
    for y, h, d in ((7.2, 1.2, 1.3), (21.6, 1.5, 1.4), (29.2, 1.2, 1.2)):
        A.cornice(M, -6.2, 6.2, y, h, d, LT, ends=True)
    A.balustrade(M, -6.2, 6.2, 8.4, 0.9, LT, 1.1, step=1.1)
    q = A.op(0, 3.0, 24.0, 27.0, 1.5)
    A.flat("glass", A.shape(q), GL, 0.04)
    A.band(M, q, 0.5, LT, 0.3, foot=True)
    A.slab(M, [(-4.6, 30.4), (4.6, 30.4), (4.6, 36.4), (3.2, 38.4), (2.6, 41.4), (-2.6, 41.4), (-3.2, 38.4), (-4.6, 36.4)], -1.4, 0.2, ST)      # the crest with Saint James the pilgrim
    A.flat(M, A.shape(A.op(0, 3.4, 31.2, 36.6, 1.7)), ST * 0.62, 0.24)
    A.band(M, A.op(0, 3.4, 31.2, 36.6, 1.7), 0.5, LT, 0.65, foot=True)
    A.person(M, 0, 31.6, 0.75, 4.6, LT * 1.06)
    A.cornice(M, -4.6, 4.6, 35.8, 0.7, 0.6, LT, w=0.2)
    for s in (-1, 1):
        A.column(M, s * 2.8, 0.7, 30.8, 35.8, 0.36, LT, "corinthian", 8)
        A.pinnacle(M, s * 4.2, -0.5, 36.4, 0.5, 4.6, LT, crock=2)
        A.pinnacle(M, s * 5.7, 0.0, 30.4, 0.55, 5.4, LT, crock=2)
        A.person(M, s * 2.0, 36.7, 0.5, 2.2, LT * 1.05, wings=True)
        A.pinnacle(M, s * 2.2, -0.5, 41.4, 0.3, 2.6, LT, gab=False)
    A.slab(M, [(-2.2, 41.4), (2.2, 41.4), (0, 43.6)], -1.2, 0.3, LT)
    K.cross(0, -0.4, 43.4, 3.0)
for cx, cz in TOW:
    R = K.rc(cx - 4.4, cx + 4.4, cz - 4.6, cz + 4.6)
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.wall(M, -L / 2, L / 2, Y0, 31.0, ST)
            for u in (-L / 2 + 0.7, L / 2 - 0.7):
                A.pilaster(M, u, 0.0, 7.2, 1.1, 0.45, LT, order="tuscan")
                A.pilaster(M, u, 9.0, 21.4, 1.1, 0.45, LT, order="corinthian")
                A.pilaster(M, u, 23.6, 29.4, 1.1, 0.45, LT, order="tuscan")
            for y, h in ((7.2, 1.2), (21.6, 1.4), (29.6, 1.4)):
                A.cornice(M, -L / 2, L / 2, y, h, 1.0, LT, ends=True)
            for y, h in ((1.8, 2.6), (11.0, 3.4), (16.6, 2.6), (24.6, 2.8)):
                K.lights((0,), y, 1.3, h, LT, 0.5, 0.35, glass=GL)
            A.balustrade(M, -L / 2, L / 2, 31.0, 1.1, LT, 0.7, step=1.1)
    A.deck("losas", A.grow(R, 0.6), 31.0, K.PAVE)
    for x, z in A.grow(R, 0.2):
        A.pinnacle(M, x, z, 31.0, 0.5, 4.2, LT, gab=False)
    for y0, y1, r, k in ((31.0, 40.4, 3.7, 1), (40.4, 48.6, 3.1, 1)):           # two storeys of bells
        R = K.rc(cx - r, cx + r, cz - r, cz + r)
        for a, b, L in A.sides(R):
            with A.side(a, b):
                q = A.op(0, r * 0.62, y0 + 1.5, y1 - 2.9 - r * 0.31, r * 0.31)
                A.wall(M, -L / 2, L / 2, y0, y1, ST, 0, [q])
                A.recess(M, q, 1.0, LT, K.DARK, pmat="stone")
                A.band(M, q, 0.35, LT, 0.25, foot=True)
                A.lat("hierro", [(0, y0 + 3.0), (0.75, y0 + 3.05), (0.55, y0 + 4.0), (0.3, y0 + 4.7), (0, y0 + 4.9)], (0.34, 0.36, 0.28), 8, 0, -0.6)
                for u in (-L / 2 + 0.5, -L / 2 + 1.5, L / 2 - 1.5, L / 2 - 0.5):
                    A.pilaster(M, u, y0 + 0.5, y1 - 1.3, 0.6, 0.4, LT, order="corinthian")
                A.cornice(M, -L / 2, L / 2, y1 - 1.3, 1.3, 0.9, LT, ends=True)
                A.balustrade(M, -L / 2, L / 2, y1, 1.0, LT, 0.5, step=1.0)
        A.deck("losas", A.grow(R, 0.5), y1, K.PAVE)
        for x, z in R:
            A.pinnacle(M, x, z, y1, 0.42, 4.0, LT, crock=2)
    for a, b, L in A.sides(K.octagon(cx, cz, 2.3)):
        with A.side(a, b):
            A.wall(M, -L / 2, L / 2, 48.6, 54.0, ST)
            K.lights((0,), 49.8, 0.8, 2.8, LT, 0.5, 0.15, glass=K.DARK)
            A.cornice(M, -L / 2, L / 2, 53.2, 0.8, 0.6, LT)
    for x, z in K.octagon(cx, cz, 2.6):
        A.pinnacle(M, x, z, 54.0, 0.22, 2.0, LT, gab=False)
    K.dome(cx, cz, 54.0, 2.3, 2.8, ST, M, 8, LT, 16, 2.6, LT, fin=0)
    K.cross(cx, cz, 60.2, 3.6)
# the wings of the front and the double stairs to the square
for x0, x1 in ((-28.0, -18.6), (16.7, 30.7)):
    with A.side((x0, 64.4), (x1, 64.4)):
        L = x1 - x0
        A.wall(M, -L / 2, L / 2, Y0, 14.0, ST)
        for y in (-0.6, 6.6, 13.2):
            A.cornice(M, -L / 2, L / 2, y, 0.7, 0.6, LT)
        K.lights([-L / 4, L / 4], 0.8, 1.4, 3.6, LT, 0.5, 0.3, glass=GL)
        K.lights([-L / 4, L / 4], 8.2, 1.4, 3.2, LT, 0, 0.3, glass=GL)
        for u in (-L / 2 + 0.5, 0, L / 2 - 0.5):
            A.pilaster(M, u, 0.4, 6.4, 0.9, 0.4, LT, order="tuscan")
            A.pinnacle(M, u, 0, 14.0, 0.4, 3.2, LT, gab=False)
        A.balustrade(M, -L / 2, L / 2, 14.0, 1.1, LT, 0.3, step=1.2)
    K.block(K.rc(x0, x1, 50.0, 64.3), 14.0, [], roof=0, **kw)
PL = K.rc(-12.4, 10.6, 64.4, 73.0)
A.deck("losas", PL, -0.5, K.PAVE)
for a, b in ((PL[3], PL[2]), (PL[2], PL[1]), (PL[0], PL[3])):
    with A.side(a, b):
        L = abs(b[0] - a[0]) + abs(b[1] - a[1])
        A.wall(M, -L / 2, L / 2, Y0 - 0.5, -0.5, ST)
        A.balustrade(M, -L / 2, L / 2, -0.5, 1.0, LT, -0.1, step=1.1)
        if b[1] == a[1]:
            A.band(M, A.op(0, 2.6, -8.3, -5.2, 1.3), 0.5, LT, 0.15, foot=True)
            A.flat("madera", A.shape(A.op(0, 2.6, -8.3, -5.2, 1.3)), K.WOOD, 0.04)
for s in (-1, 1):                                             # two flights that open and close like a diamond
    for k in range(12):
        t0, t1 = k / 12, (k + 1) / 12
        y = -0.6 - 7.4 * t1
        u = lambda t: -0.9 + s * (1.5 + (9.4 * (1 - abs(2 * t - 1))))
        x = sorted((u((t0 + t1) / 2) - 2.0, u((t0 + t1) / 2) + 2.0))
        A.bx("losas", x[0], x[1], Y0 - 0.6, y + 0.3, 73.0 + 11.0 * t0, 73.0 + 11.0 * t1, K.PAVE * 1.04, "xXZY")
    A.pinnacle(M, -0.9 + s * 4.4, 84.0, Y0, 0.6, 3.4, LT, gab=False)

# ── The tower of the clock (Berenguela) ───────────────────────────────────────
BX, BZ = 37.0, -9.4
R = K.rc(BX - 4.6, BX + 4.6, BZ - 4.6, BZ + 4.6)
for a, b, L in A.sides(R):
    with A.side(a, b):
        A.wall("sillares", -L / 2, L / 2, -3.5, 33.0, ST)
        for u in (-L / 2 + 0.6, L / 2 - 0.6):
            A.pilaster(M, u, 17.5, 31.4, 1.0, 0.35, LT, order="tuscan")
        A.cornice(M, -L / 2, L / 2, 16.6, 0.8, 0.6, LT)
        A.cornice(M, -L / 2, L / 2, 31.6, 1.4, 1.1, LT, ends=True)
        A.ring(M, 0, 28.0, 1.75, 2.3, LT, 0.35, 24)                      # the clock with its single hand
        A.disc("stone", 0, 28.0, 1.75, np.array((0.90, 0.88, 0.82)), 0.2, 24)
        A.add("hierro", [(-0.1, 27.7, 0.3), (0.1, 27.7, 0.3), (0.75, 29.3, 0.3), (0.6, 29.4, 0.3)], np.array((0.15, 0.13, 0.12)), (0, 0, 1))
        K.lights((0,), 20.0, 1.5, 3.6, LT, 0.5, 0.3, glass=K.DARK)
        A.balustrade(M, -L / 2, L / 2, 33.0, 1.1, LT, 0.8, step=1.1)
A.deck("losas", A.grow(R, 0.8), 33.0, K.PAVE)
for x, z in A.grow(R, 0.2):
    A.pinnacle(M, x, z, 33.0, 0.6, 5.0, LT, crock=2)
r = 3.7
R = K.rc(BX - r, BX + r, BZ - r, BZ + r)
for a, b, L in A.sides(R):
    with A.side(a, b):
        o = [A.op(u, 1.5, 34.6, 40.4, 0.75) for u in (-1.45, 1.45)]
        A.wall(M, -L / 2, L / 2, 33.0, 46.0, ST, 0, o)
        for q in o:
            A.recess(M, q, 1.0, LT, K.DARK, pmat="stone")
            A.band(M, q, 0.28, LT, 0.2, foot=True)
        for u in (-3.3, 0, 3.3):
            A.pilaster(M, u, 33.6, 43.6, 0.65, 0.4, LT, order="corinthian")
        A.cornice(M, -L / 2, L / 2, 43.8, 1.6, 1.0, LT, ends=True)
        A.balustrade(M, -L / 2, L / 2, 46.0, 1.1, LT, 0.5, step=1.0)
A.deck("losas", A.grow(R, 0.5), 46.0, K.PAVE)
for x, z in R:                                                # the four little temples of its corners
    A.prism(M, 0.75, 0.75, 46.0, 50.0, LT, 8, x, z)
    A.spire(M, x, z, 50.0, 0.85, 4.6, LT, 8)
for a, b, L in A.sides(K.octagon(BX, BZ, 2.8)):
    with A.side(a, b):
        q = A.op(0, 1.1, 47.4, 52.0, 0.55)
        A.wall(M, -L / 2, L / 2, 46.0, 55.4, ST, 0, [q])
        A.recess(M, q, 0.7, LT, K.DARK, pmat="stone")
        A.band(M, q, 0.22, LT, 0.15, foot=True)
        A.cornice(M, -L / 2, L / 2, 54.4, 1.0, 0.7, LT)
for x, z in K.octagon(BX, BZ, 3.1):
    A.column(M, x, z, 46.6, 54.4, 0.25, LT, "corinthian", 8)
    A.pinnacle(M, x, z, 55.4, 0.24, 2.4, LT, gab=False)
K.dome(BX, BZ, 55.4, 2.8, 3.8, ST, M, 8, LT, 16, 4.2, LT, fin=0)
K.cross(BX, BZ, 64.2, 3.4)

# ── Platerías (south), Azabachería (north) ────────────────────────────────────
with A.at(90, 30.45, 4.2):
    A.wall(M, -10.4, 10.4, -3.5, 20.0, ST)
    for u in (-3.4, 3.4):
        for k in range(4):
            A.band(M, A.op(u, 5.8 - 0.9 * k, -2.0, 2.8 - 0.1 * k, 2.9 - 0.45 * k), 0.45, LT * (1 - 0.05 * (k % 2)), 0.85 - 0.18 * k, foot=True)
            A.band(M, A.op(u, 5.2 - 0.8 * k, 9.0, 12.4, 2.6 - 0.4 * k), 0.4, LT * (1 - 0.05 * (k % 2)), 0.7 - 0.16 * k, foot=True)
        K.door(u, 2.2, 3.4, LT, y=-2.0, frame=0.3, kind="sq", out=0.05)
        A.flat(M, A.shape(A.op(u, 2.6, 1.7, 2.9, 1.3)), LT * 1.04, 0.12)
        K.lights((u,), 9.2, 1.6, 4.4, LT, 0.5, 0.2, glass=GL)
    for i, u in enumerate(np.linspace(-6.4, 6.4, 13)):
        A.person(M, u, 6.2, 0.35, 1.9, LT * (1.04 if i % 2 else 1.08))
    A.cornice(M, -10.4, 10.4, 8.2, 0.6, 0.8, LT)
    A.cornice(M, -10.4, 10.4, 19.4, 0.6, 0.6, LT)
    A.balustrade(M, -10.4, 10.4, 20.0, 1.1, LT, 0.1, step=1.2)
    for u in (-10, -6.8, 0, 6.8, 10):
        A.pinnacle(M, u, 0, 20.0, 0.4, 3.4, LT, gab=False)
    for k in range(8):
        A.bx("losas", -8.4, 7.4, -4.0, -2.0 - 0.16 * k, 0.6 + 0.5 * k, 1.1 + 0.5 * k, K.PAVE, "xXZY")
with A.at(-90, -27.4, 4.0):
    g = 1.0
    A.wall(M, -11.0, 11.0, -1.0, 21.0, ST)
    for u in (-2.9, 2.9):
        K.door(u, 2.5, 4.8, LT, y=g, frame=0.5, kind="sq")
        A.slab(M, [(u - 2.0, g + 5.6), (u + 2.0, g + 5.6), (u, g + 6.9)], 0, 0.6, LT)
        K.lights((u,), 11.4, 1.7, 3.8, LT, 0.5, 0.35, glass=GL)
    K.lights((-8.0, 8.0), 11.4, 1.5, 3.4, LT, 0, 0.3, glass=GL)
    for u in (-10.2, -5.6, 0, 5.6, 10.2):
        A.column(M, u, 0.6, g, 8.4, 0.5, LT, "ionic", 10)
        A.column(M, u, 0.55, 10.2, 18.0, 0.42, LT, "corinthian", 10)
    A.cornice(M, -11, 11, 8.6, 1.2, 1.2, LT, ends=True)
    A.cornice(M, -11, 11, 18.0, 1.1, 1.1, LT, ends=True)
    A.pediment(M, 3.6, 19.1, 22.4, LT) if False else A.slab(M, [(-4.4, 19.1), (4.4, 19.1), (3.0, 22.0), (0, 23.6), (-3.0, 22.0)], -0.6, 0.5, LT)
    A.person(M, 0, 23.4, 0.0, 2.8, LT * 1.06)
    for u in (-10, 10, -6, 6):
        A.pinnacle(M, u, 0, 21.0, 0.45, 3.2, LT, gab=False)

# ── The east end wrapped by the Baroque walls of the Quintana ─────────────────
QU = [(-28.2, -34.2), (19.8, -33.4), (19.8, -19.8), (43.6, -19.8), (43.6, -6.0), (32.4, -4.8), (-32.0, -6.6), (-31.8, -18.0), (-30.0, -28.0)]
K.block(QU, 14.6, [K.row(5.0, 1.5, 3.2, 6.4, "sq", 0.3)], roof=0, **kw)
for a, b in (((19.8, -33.4), (-28.2, -34.2)), ((43.6, -19.8), (19.8, -19.8)), ((43.6, -6.0), (43.6, -19.8)), ((19.8, -19.8), (19.8, -33.4)), ((-30.0, -28.0), (-31.8, -18.0))):
    crest(a, b, 14.6, 4.0, 3.4)
with A.side((19.8, -33.5), (-28.2, -34.3)):                   # the wall with giant pilasters, the Holy Door and the Royal Door
    for u in np.linspace(-23.4, 23.4, 11):
        A.pilaster(M, u, 1.0, 13.4, 1.0, 0.45, LT, order="tuscan")
    for u in (7.0,):
        A.bx(M, u - 4.0, u + 4.0, -1, 7.4, 0, 0.9, LT, "xXZY")
        K.door(u, 2.0, 3.6, LT, y=0.3, frame=0.4, kind="sq", out=0.9)
        for i in range(6):
            for j in (-1, 1):
                A.person(M, u + j * (1.9 if i % 2 else 3.0), 0.6 + 2.1 * (i // 2), 1.0, 1.7, LT * 1.07)
        for d in (-1.8, 0, 1.8):
            A.person(M, u + d, 7.4, 0.5, 2.4, LT * 1.07)
with A.side((43.6, -19.9), (19.8, -19.9)):
    for u in (-9.5, -4.0, 1.5):
        A.column(M, u, 0.8, 0.0, 9.0, 0.6, LT, "tuscan", 10)
    K.door(-6.8, 2.6, 5.4, LT, y=0, frame=0.5, kind="sq")
    A.cornice(M, -11, 3, 9.0, 1.0, 1.4, LT, ends=True)
K.block(K.octagon(0, -19.5, 10.4, n=12), 20.6, [K.row(16.0, 1.3, 2.8, 5.0, "round", 0.25)], y0=12, roof=3.0, **SL, **kw)
for x, z in K.octagon(0, -19.5, 10.4, n=12):
    A.pinnacle(M, x, z, 20.6, 0.42, 3.6, LT, gab=False)
K.block(K.rc(-11.8, 11.2, -19.0, -6.0), 19.0, [], y0=12, roof=3.2, **SL, **kw)
K.block(K.rc(11.4, 24.0, -19.0, -6.6), 20.0, [K.row(15.6, 1.2, 2.2, 4.4, "round")], y0=12, roof=2.6, rcol=TI, **kw)
K.block(K.octagon(-20.9, 18.9, 7.8), 20.0, [K.row(8.0, 1.4, 3.6, 6.0, "round", 0.3)], roof=3.6, rcol=TI, **kw)
K.block([(-32.2, 15.1), (-12.0, 15.1), (-12.0, 57), (-24.7, 57), (-24.7, 28), (-32.2, 28)], 12.0, [K.row(5.0, 1.2, 2.4, 6.0)], roof=0, **kw)
K.block([(-50.4, 18.0), (-36.0, 16.9), (-25.8, 20.1), (-25.8, 54.0), (-46.4, 54.3)], 18.0, [K.row(6.2, 1.1, 1.8, 5.0), K.row(12.0, 1.1, 1.8, 5.0)], roof=3.0, rcol=TI, **kw)
# ── The cloister ──────────────────────────────────────────────────────────────
CO = K.rc(37.8, 61.8, 26.0, 55.6)
K.block([(37.5, 12.0), (69.9, 11.8), (75.6, 25.0), (75.2, 74.4), (18.6, 73.0), (30.7, 64.2), (30.7, 16.4), (37.5, 16.4)], 15.6, [K.row(-5.0, 1.2, 2.4, 5.0), K.row(1.0, 1.4, 2.8, 5.0), K.row(8.4, 1.3, 2.4, 5.0)], roof=0, holes=[CO], bands=(-1.0, 6.6), **kw)
for a, b, L in A.sides(CO):
    with A.side(b, a):
        n = 5 if L < 27 else 6
        p = L / n
        us = [-L / 2 + p * (i + 0.5) for i in range(n)]
        A.wall(M, -L / 2, L / 2, -6, 8.6, ST, 0.3, [])
        for u in us:
            K.lights((u,), 0.0, p - 1.6, 6.4, LT, 0.5, 0.4, w0=0.3, glass=K.DARK)
            for j in (-0.9, 0, 0.9):
                A.bx(M, u + j - 0.08, u + j + 0.08, 0.0, 5.4, 0.36, 0.55, LT, "xXZ")
            K.lights((u - 0.9, u + 0.9), 10.4, 1.0, 2.4, LT, 0, 0.22, glass=GL)
        for i in range(n + 1):
            A.buttress(M, -L / 2 + p * i, 0.55, [(1.2, -6, 8.0)], ST, w0=0.3)
            A.pinnacle(M, -L / 2 + p * i, 0.8, 8.6, 0.3, 3.0, LT, gab=False)
        A.balustrade(M, -L / 2, L / 2, 8.6, 1.0, LT, 0.4, step=1.3)
        A.balustrade(M, -L / 2, L / 2, 15.6, 1.1, LT, 0.1, step=1.3)
A.deck("losas", CO, -0.3, K.PAVE)
A.prism(M, 1.8, 1.6, -0.3, 0.7, LT, 8, 49.8, 40.8)
with A.side((20.4, 73.2), (75.2, 74.5)):                      # the long gallery over the square
    A.bx(M, -23, 27.0, 8.0, 15.0, 0, 0.35, LT, "xXYy")
    o = [A.op(-21.2 + 3.15 * i, 2.3, 9.2, 11.8, 1.1) for i in range(16)]
    A.wall(M, -23, 27.0, 8.0, 15.0, LT, 0.35, o)
    for q in o:
        A.recess(M, q, 0.33, LT, K.DARK, w0=0.35, pmat="stone")
    A.balustrade(M, -23, 27.0, 9.2, 0.8, LT, 0.4, step=1.1)
    A.cornice(M, -27, 27.4, 15.0, 0.8, 0.9, LT)
    A.balustrade(M, -27, 27.4, 15.8, 1.1, LT, 0.6, step=1.3)
K.tower(K.rc(65.2, 71.0, 62.2, 67.0), 24.0, c=ST, mat="sillares", merl=None, roof=5.0, rcol=RF, rmat="losas", wins=[(i, 0, 19.0, 1.3, 3.0, "round") for i in range(4)])
# ── The palace of Gelmírez and its neighbours ─────────────────────────────────
WR = [K.row(-4.6, 1.3, 2.6, 4.6, "round"), K.row(1.2, 1.3, 2.4, 4.6), K.row(6.6, 1.3, 2.4, 4.6)]
K.block([(-45.4, 54.6), (-20.6, 54.0), (-20.5, 73.6), (-45.4, 74.4)], 13.6, WR, roof=2.6, rcol=TI, **kw)
K.block([(-84.8, 46.0), (-71.6, 45.4), (-58.2, 54.0), (-58.2, 46.5), (-45.4, 47.0), (-45.4, 70.4), (-84.8, 69.4)], 14.4, WR, roof=3.0, rcol=TI, **kw)
A.save(Q, footprint=[(-29, -35.6), (21.2, -34.8), (21.2, -21.2), (45, -21.2), (45, 10.6), (71, 10.5), (77, 24.6), (76.6, 76), (19, 74.6), (10.8, 74.5), (8, 85.5), (-10, 85.5), (-12.6, 74.5), (-46.8, 75.8), (-46.8, 71.8), (-86.2, 70.8), (-86.2, 44.6), (-51.5, 44), (-52, 16.6), (-33.4, 14), (-33.4, -18.6)])
