"""
Catedral de Mallorca y Palacio de la Almudaina (Q1298819) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
La Seu over the sea wall of Palma: the double row of buttresses of its south side, one of the highest Gothic naves, the two great gables with
their roses, the square bell tower; and beside it the royal palace of the Almudaina with its towers and its loggia.

Plan: OpenStreetMap way 25883629 and relation 2424202. Heights: IGN lidar. Axes: +Z = the side on the sea (212.4°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1298819"
K.meta(Q, "Catedral de Mallorca y La Almudaina", 39.5675, 2.64765, 212.4, "https://www.openstreetmap.org/way/25883629", [("Ponç Descoll", 1330), ("Guillem Sagrera", 1454), ("Juan Bautista Peyronnet", 1879)], 1601,
       [("OpenStreetMap way 25883629 and relation 2424202 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/25883629"),
        ("Catedral de Santa María de Palma de Mallorca — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_de_Santa_Mar%C3%ADa_de_Palma_de_Mallorca"),
        ("Palacio Real de La Almudaina — Wikipedia (es)", "https://es.wikipedia.org/wiki/Palacio_Real_de_La_Almudaina")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the inner courts of the Almudaina.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TE = np.array((0.84, 0.71, 0.52)), np.array((0.90, 0.79, 0.61)), np.array((0.74, 0.63, 0.49))
GL, TI = np.array((0.23, 0.24, 0.30)), np.array((0.70, 0.56, 0.42))
M = "arenisca"
kw = dict(c=ST, mat="sillares", tc=LT, quoin=False, plinth=0)
X0, X1, N = 3.6, 76.6, 8
BAY = (X1 - X0) / N
ZS, ZN = 5.0, -50.4                                           # the outer faces to the sea and to the town
NS, NN = -12.6, -31.6                                         # the nave

# ── Nave and aisles ───────────────────────────────────────────────────────────
for s, zo, zn in ((1, ZS, NS), (-1, ZN, NN)):
    f = (lambda z: A.side((X0, z), (X1, z))) if s > 0 else (lambda z: A.side((X1, z), (X0, z)))
    L = X1 - X0
    mid = [-L / 2 + BAY * (i + 0.5) for i in range(N)]
    pier = [-L / 2 + BAY * i for i in range(N + 1)]
    with f(zn):                                               # clerestory
        A.wall(M, -L / 2, L / 2, 26.0, 45.0, ST)
        K.lights(mid, 33.0, 2.3, 9.0, LT, 0.9, 0.3, glass=GL)
        A.cornice(M, -L / 2, L / 2, 44.2, 0.8, 0.5, LT)
        A.balustrade(M, -L / 2, L / 2, 45.0, 1.1, LT, 0.1, step=1.6)
        for u in pier:
            A.buttress(M, u, 0.7, [(1.0, 27, 44.0)], ST)
            A.pinnacle(M, u, 0.4, 45.0, 0.5, 5.2, LT, crock=2)
    za = zo - s * 6.4
    with f(za):                                               # aisle wall, set back over the chapels
        A.wall(M, -L / 2, L / 2, 12.0, 29.4, ST)
        K.lights(mid, 18.0, 2.0, 8.6, LT, 0.9, 0.3, glass=GL)
        A.cornice(M, -L / 2, L / 2, 28.8, 0.6, 0.4, LT)
    a, b = sorted((za, zn))
    A.up("losas", [(X0, 29.2 + (1.6 if s < 0 else 0) * 0 + (0 if a == za else 1.6), a), (X1, 29.2 + (0 if a == za else 1.6), a), (X1, 29.2 + (1.6 if a == za else 0), b), (X0, 29.2 + (1.6 if a == za else 0), b)], TE)
    with f(zo - s * 1.9):                                     # the chapels behind the screen of buttresses
        A.wall(M, -L / 2, L / 2, -2.0, 19.4, ST)
        K.lights(mid, 6.6, 1.5, 8.6, LT, 0.9, 0.3, glass=GL)
        K.lights([u + d for u in mid for d in (-2.9, 2.9)], 6.6, 1.1, 9.6, LT, 0.9, 0.2, glass=ST * 0.72, mat=M)
        A.cornice(M, -L / 2, L / 2, 18.8, 0.6, 0.4, LT)
    A.deck("losas", K.rc(X0, X1, *sorted((za, zo - s * 1.9))), 19.4, TE)
    with f(zo):
        A.bx(M, -L / 2, L / 2, -2.0, 4.4, -1.9, 0, ST, "ZYxX")     # the plinth that ties them
        A.cornice(M, -L / 2, L / 2, 4.0, 0.45, 0.3, LT)
        for i, u in enumerate(pier):                          # great piers with two flyers each
            A.bx(M, u - 0.95, u + 0.95, 4.4, 29.6, -6.3, 0.0, ST, "xXzZY")
            for y in (12.0, 20.4, 26.0):
                A.bx(M, u - 1.1, u + 1.1, y, y + 0.45, -6.3, 0.18, LT, "xXZYy")
            A.bx(M, u - 0.8, u + 0.8, 29.6, 35.6, -5.4, -1.0, ST, "xXzZY")
            A.pinnacle(M, u, -1.6, 35.6, 0.62, 6.6, LT, crock=3)
            A.pinnacle(M, u, -0.5, 29.6, 0.45, 4.2, LT, gab=False)
            reach = abs(zo - zn)
            for y in (28.6, 37.0):
                A.flyer(M, u, (-5.0, y - 1.6), (-reach + 0.9, y + 4.2), 0.55, ST, th=1.1, sag=1.3, n=6)
        for u in mid:                                         # and two thin ones between every pair
            for d in (-1.55, 1.55):
                A.bx(M, u + d - 0.48, u + d + 0.48, 4.4, 22.4, -1.9, -0.1, ST, "xXZY")
                A.bx(M, u + d - 0.58, u + d + 0.58, 12.0, 12.4, -1.9, 0.02, LT, "xXZYy")
                A.slab(M, [(u + d - 0.48, 22.4), (u + d + 0.48, 22.4), (u + d, 23.6)], -1.9, -0.1, LT)
                A.pinnacle(M, u + d, -1.0, 22.6, 0.3, 3.4, LT, gab=False)
K.gable_roof(X0 - 2, X1, NN, NS, 45.0, 2.4, TE, "losas", "x", -0.3, ends=ST)

# ── The west front, rebuilt in the nineteenth century ─────────────────────────
ZC = (NS + NN) / 2
with A.at(-90, -1.0, ZC):                                     # its +u goes towards +Z
    A.wall(M, -9.5, 9.5, -1.0, 46.0, ST)
    for k in range(5):                                        # the Renaissance main gate under its deep arch
        A.band(M, A.op(0, 8.0 + k * 1.1, 0, 9.0, 4.0 + k * 0.55), 0.6, LT * (1 - 0.05 * (k % 2)), 0.5 + 0.55 * k, foot=True)
    A.flat(M, A.shape(A.op(0, 8.0, 0, 9.0, 4.0)), ST * 0.8, 0.1)
    for u in (-1.35, 1.35):
        K.door(u, 2.2, 5.6, LT, y=0, frame=0.3, kind="sq", out=0.12)
    A.cornice(M, -4, 4, 6.4, 0.5, 0.4, LT, w=0.1)
    A.person(M, 0, 7.0, 0.5, 3.0, LT * 1.06)
    for u in (-2, 2):
        A.person(M, u, 7.0, 0.4, 2.0, LT * 1.05)
    for u in (-7.6, 7.6):
        for y in (1.2, 7.6):
            A.person(M, u, y, 0.5, 2.4, LT * 1.05)
            A.band(M, A.op(u, 1.5, y, y + 2.3, 0.8), 0.25, LT, 0.4, foot=True)
    A.balustrade(M, -9.5, 9.5, 17.0, 1.2, LT, 0.5, step=1.3)
    A.cornice(M, -9.5, 9.5, 16.2, 0.8, 0.7, LT)
    A.rose(M, 0, 26.0, 5.6, LT, GL, 0.15, petals=12, seg=32)
    A.cornice(M, -9.5, 9.5, 34.6, 0.6, 0.6, LT)
    for i in range(9):                                        # the blind arcade under the gable
        K.lights((-8 + 2 * i,), 36.0, 1.1, 5.6, LT, 0.9, 0.2, glass=ST * 0.7, mat=M)
    A.cornice(M, -9.5, 9.5, 43.6, 0.6, 0.6, LT)
    A.slab(M, [(-9.5, 46.0), (9.5, 46.0), (0, 57.0)], -1.2, 0, ST)
    for t in np.linspace(0.08, 0.92, 7):
        for s in (-1, 1):
            A.pinnacle(M, s * 9.5 * (1 - t), -0.5, 46.0 + 11 * t, 0.24, 2.0, LT, gab=False)
    A.rose(M, 0, 49.6, 1.7, LT, GL, 0.1, petals=6, seg=20)
    A.person(M, 0, 57.0, -0.6, 3.0, LT * 1.05)
with A.at(90, -2.2, ZC):
    A.slab(M, [(-9.5, 44.0), (9.5, 44.0), (0, 57.0)], -0.1, 0, ST)
for z, top, sp in ((NS + 0.6, 50.0, 14.0), (NN - 0.6, 50.0, 14.0)):    # the two high turrets with openwork spires
    A.prism(M, 2.9, 2.9, -1.5, top - 9, ST, 8, -2.4, z)
    A.prism(M, 2.4, 2.4, top - 9, top, ST, 8, -2.4, z)
    for y in (16, 30, top - 9.2, top - 0.6):
        A.prism(M, 3.15 if y < top - 9 else 2.75, 3.15 if y < top - 9 else 2.75, y, y + 0.6, LT, 8, -2.4, z)
    for a, b, L in A.sides(K.octagon(-2.4, z, 2.4)):
        with A.side(a, b):
            K.lights((0,), top - 7.6, 0.9, 5.6, LT, 0.9, 0.16, glass=K.DARK)
    for x, w in K.octagon(-2.4, z, 2.4):
        A.pinnacle(M, x, w, top, 0.25, 3.4, LT, gab=False)
    K.lace_spire(-2.4, z, 2.1, top, top + sp, LT, rows=6, top=0.8)
    K.cross(-2.4, z, top + sp, 1.6)
for z, d in ((3.4, 1), (-48.8, -1)):                          # the corner turrets and the ends of the aisles
    R = K.rc(-3.0, 3.6, *sorted((z + 4.0 * d, z - 2.6 * d)))
    A.prism(M, 2.7, 2.7, -1.5, 36.0, ST, 8, -0.4, z)
    for y in (4, 17, 27, 35.4):
        A.prism(M, 2.95, 2.95, y, y + 0.6, LT, 8, -0.4, z)
    for x, w in K.octagon(-0.4, z, 2.5):
        A.pinnacle(M, x, w, 36.0, 0.25, 3.0, LT, gab=False)
    K.lace_spire(-0.4, z, 2.1, 36.0, 48.0, LT, rows=5, top=0.8)
for a, b in (((-1.0, -50.0), (-1.0, NN)), ((-1.0, NS), (-1.0, 4.6))):
    with A.side(a, b):
        L = abs(b[1] - a[1])
        A.wall(M, -L / 2, L / 2, -1.5, 30.0, ST)
        K.lights((-1.5, 1.5), 9.0, 1.8, 9.0, LT, 0.9, 0.3, glass=GL)
        A.cornice(M, -L / 2, L / 2, 20.4, 0.6, 0.5, LT)
        A.balustrade(M, -L / 2, L / 2, 30.0, 1.2, LT, 0.1, step=1.4)
A.deck("losas", K.rc(-1, 4, ZN, ZS), 29.3, TE)

# ── The east end: the great rose, the Royal Chapel and the two apses ──────────
with A.at(90, X1, ZC):
    A.wall(M, -9.5, 9.5, 24.0, 45.4, ST)
    A.slab(M, [(-9.5, 45.4), (9.5, 45.4), (0, 52.0)], -1.0, 0, ST)
    A.rose(M, 0, 37.6, 6.2, LT, GL, 0.15, petals=12, seg=32)
    for s in (-1, 1):
        A.pinnacle(M, s * 9.6, -0.5, 45.4, 0.9, 8.0, LT, crock=3)
        for t in (0.3, 0.6):
            A.pinnacle(M, s * 9.5 * (1 - t), -0.5, 45.4 + 6.6 * t, 0.26, 2.2, LT, gab=False)
CH = [(X1, -32.0), (X1, -12.2), (96.0, -12.4), (101.6, -15.2), (104.4, -20.0), (104.4, -24.6), (101.6, -29.2), (96.0, -32.0)]
K.block(CH[::-1], 29.0, [K.row(11.0, 1.8, 14.0, 5.4, "pt", 0.32)], roof=0, **{**kw, "mat": M})
for a, b, L in A.sides(CH[::-1]):
    with A.side(a, b):
        A.balustrade(M, -L / 2, L / 2, 29.0, 1.1, LT, 0.1, step=1.6)
        for u in ([-L / 2] + [-L / 2 + 5.4 * i for i in range(1, int(L / 5.4) + 1)] if a[0] > X1 - 1 or b[0] > X1 + 1 else []):
            A.buttress(M, u, 0.9, [(2.6, -5, 12), (1.7, 12, 26)], ST)
            A.pinnacle(M, u, 0.6, 29.0, 0.5, 5.0, LT, crock=2)
K.block([(104.4, -25.5), (111.0, -30.0), (114.0, -25.9), (114.0, -18.6), (110.0, -12.0), (104.4, -18)], 20.0, [K.row(9.0, 1.4, 6.0, 5.0, "pt", 0.3)], roof=0, **kw)
for z0, z1, zc in ((-12.4, 4.6, -4.5), (-44.2, -32.0, -38.4)):
    r = min((z1 - z0) / 2, 7.0)
    P = [(X1, z1), (86.0, z1), (91.5, zc + r * 0.45), (91.5, zc - r * 0.45), (86.0, z0), (X1, z0)]
    K.block(P[::-1], 19.0, [K.row(8.0, 1.5, 7.0, 5.0, "pt", 0.3)], roof=0, **kw)
    for x, z in P[1:-1]:
        A.pinnacle(M, x, z, 19.0, 0.6, 5.0, LT, crock=2)
K.block([(91.5, 0.0), (109.0, -10.6), (104.4, -14), (96.0, -12.4), (91.5, -6.0)], 9.0, [K.row(2.0, 1.2, 3.0, 5.0, "pt")], roof=0, **kw)
K.block([(80.1, 4.6), (91.5, 0.0), (91.5, -4), (80.1, -4)], 13.0, [K.row(4.0, 1.2, 4.0, 5.0, "pt")], roof=0, **kw)
# ── The bell tower and the buildings of the chapter ───────────────────────────
R = [(40.2, -66.8), (37.9, -52.6), (52.0, -50.4), (54.4, -64.4)]
R = [R[1], R[2], R[3], R[0]] if False else [(40.2, -66.8), (54.4, -64.5), (52.1, -50.4), (37.9, -52.7)]
for a, b, L in A.sides(R):
    with A.side(a, b):
        A.wall("sillares", -L / 2, L / 2, -1, 47.0, ST)
        for y in (9, 19, 28.5, 38.0):
            A.cornice(M, -L / 2, L / 2, y, 0.55, 0.35, LT)
        K.lights((-3.6, 0, 3.6), 39.4, 1.7, 5.6, LT, 0.9, 0.25, glass=K.DARK)
        K.lights((-2.4, 2.4), 30.2, 1.7, 5.8, LT, 0.9, 0.25, glass=K.DARK)
        K.lights((0,), 21.0, 1.4, 5.0, LT, 0.9, 0.25, glass=K.DARK)
        A.cornice(M, -L / 2, L / 2, 46.2, 0.8, 0.7, LT)
        A.balustrade(M, -L / 2, L / 2, 47.0, 1.6, LT, 0.4, step=1.2)
        for u in (-L / 2, -L / 6, L / 6):
            A.pinnacle(M, u, 0.0, 47.0, 0.45, 4.4, LT, crock=2)
A.deck("losas", A.grow(R, 0.4), 47.0, TE)
K.block([(54.4, -72.6), (57.3, -72.2), (56.4, -78.0), (75.4, -80.3), (79.1, -55.7), (76.2, -55.3), (76.6, -50.4), (52.1, -50.4)], 12.0, [K.row(2.5, 1.2, 2.2, 5.0), K.row(7.6, 1.2, 2.0, 5.0)], roof=2.0, rcol=TI, **kw)
K.block([(76.6, -50.2), (81.5, -50.1), (81.3, -44.5), (89.2, -44.2), (91.0, -36.0), (76.6, -36.0)], 14.0, [K.row(4.5, 1.3, 2.6, 5.0)], roof=0, **kw)
# ── The terrace over the sea wall ─────────────────────────────────────────────
W = [(2.2, 28.0), (23, 25.3), (44.5, 23.2), (64, 15.6), (84, 7.6), (103.6, -0.6), (118.0, -4.5)]
A.deck("losas", [(-3.0, 8.0), (79, 7.0), (108, -9.0), (118.0, -10.0)] + W[::-1] + [(-3, 27.0)], -0.45, np.array((0.78, 0.71, 0.60)))
K.curtain(W, [0.6] * len(W), th=1.0, c=ST, merl=None, inner=False, slits=0)

# ── The Almudaina ─────────────────────────────────────────────────────────────
C1, C2, C3 = [(-55.9, -18.9), (-34.6, -20.5), (-29.3, 20.0), (-54.0, 20.5)], [(-78.1, -11.7), (-67.9, -12.4), (-66.7, 5.0), (-77.0, 5.1)], [(-97.1, -36.1), (-108.1, -67.1), (-103.6, -74.3), (-46.4, -75.6), (-41.4, -43.0), (-45.9, -36.4)]
MER = dict(merl=(0.9, 0.9, 0.7), para=0.9)
main = [(-97.8, -36.0), (-27.0, -36.5), (-20.2, -2.3), (-13.4, 34.3), (-50.2, 37.8), (-50.2, 40.0), (-86.6, 39.1), (-88.2, 12.0), (-92.0, -6.5)]
K.block(main, 14.4, [K.row(-4.0, 1.1, 1.8, 5.5), K.row(2.6, 1.2, 2.2, 5.5), K.row(8.6, 1.3, 2.6, 5.5, "round")], roof=0, **kw, holes=[C1, C2])
for a, b, L in A.sides(main):
    with A.side(a, b):
        A.merlons("sillares", -L / 2, L / 2, 14.4, 1.5, 1.0, 0.7, 0.5, ST)
for c in (C1, C2):
    for a, b, L in A.sides(c):
        with A.side(b, a):
            A.merlons("sillares", -L / 2, L / 2, 14.4, 0.9, 0.9, 0.8, 0.5, ST)
            if L > 12 and c is C1:
                n = int(L / 4.2)
                K.lights([-L / 2 + L / n * (i + 0.5) for i in range(n)], 1.6, 2.8, 4.6, LT, 0.5, 0.25, glass=K.DARK)
    A.deck("losas", c, 2.0, K.PAVE)
for x, z in ((-46, -10), (-38, 12)):                          # palms in the court
    A.leafy(x, z, 2.0, 6.0, 2.0, (0.30, 0.40, 0.20), n=10)
SOUTH = [(-50.2, 37.9), (-13.4, 34.4)]                        # the loggia over the sea
with A.side(*SOUTH):
    L = 37
    o = [A.op(-14.6 + 4.2 * i, 3.1, 6.2, 9.6, 1.5) for i in range(8)]
    A.wall(M, -17, 17, 5.0, 13.4, LT, 0.5, o)
    A.bx(M, -17, 17, 5.0, 13.4, 0, 0.5, LT, "xXYy")
    for q in o:
        A.recess(M, q, 0.45, LT, K.DARK, w0=0.5, pmat="stone")
        A.band(M, q, 0.2, LT, 0.62)
    A.balustrade(M, -17, 17, 6.2, 0.9, LT, 0.5, step=1.2)
K.block([(-86.6, 39.4), (-50.2, 40.2), (-50.2, 23.5), (-86.0, 23.5)], 19.0, [K.row(6.0, 1.2, 2.6, 5.0, "round"), K.row(12.5, 1.2, 2.6, 5.0, "round")], y0=12, roof=0, **kw)
with A.side((-86.6, 39.45), (-50.2, 40.25)):
    K.lights(np.linspace(-15, 15, 7), 5.5, 1.5, 3.6, LT, 0.5, 0.25, glass=GL)
    K.lights(np.linspace(-15, 15, 7), 12.8, 1.5, 3.6, LT, 0.5, 0.25, glass=GL)
    A.rect("sillares", -18.2, 18.2, -10, 12.2, ST, 0.02)
K.crown([(-86.6, 39.4), (-50.2, 40.2), (-50.2, 23.5), (-86.0, 23.5)], 19.0, ST, **MER)
TW = dict(c=ST, mat="sillares", **MER)
K.tower(K.rc(-72.5, -62.5, 12.5, 23.0), 27.5, **TW, machi=0.5, wins=[(i, 0, 20.6, 1.6, 3.0, "round") for i in range(4)])    # the tower of the Angel
A.person("hierro", -67.5, 28.4, 17.8, 3.4, (0.30, 0.36, 0.30), wings=True)
for ring, y in ((K.rc(-22.5, -15.5, 27.0, 35.0), 17.4), (K.rc(-92.5, -85.5, 31.5, 40.0), 21.0), (K.rc(-95.0, -87.8, 12.2, 19.0), 18.4), (K.rc(-98.0, -90.6, -6.6, -0.4), 18.6), (K.rc(-102.0, -94.4, -26.0, -18.0), 19.4), (K.rc(-103.0, -94.8, -40.0, -31.5), 19.0),
                (K.rc(-30.0, -22.6, -42.4, -34.5), 17.6), (K.rc(-26.0, -19.0, -7.4, 0.6), 17.0), (K.rc(-55.0, -46.6, 31.0, 41.0), 21.4)):
    K.tower(ring, y, **TW, machi=0.25, wins=[(i, 0, y - 4.4, 1.2, 2.4, "round") for i in range(4)])
P = [(-97.5, -36.2), (-110.9, -47.5), (-117.0, -72.9), (-112.3, -78.8), (-34.2, -79.5), (-32.4, -77.9), (-27.0, -40.0)]
K.curtain(P, [11.5, 12.0, 13.0, 13.0, 9.0, 15.0, 15.0], th=4.5, c=ST, merl=(0.9, 0.9, 0.7), step=14, slits=9.0)
K.block([(-46.4, -75.6), (-36.0, -75.6), (-29.5, -41.0), (-41.4, -41.0)], 15.0, [K.row(3.6, 1.1, 1.8, 4.6), K.row(9.0, 1.1, 1.8, 4.6)], roof=1.8, rcol=TI, **kw)
for x, z in ((-112.0, -75.0), (-34.5, -77.0)):
    K.tower(K.rc(x - 4, x + 4, z - 4, z + 4), 15.6, **TW, machi=0.25)
A.save(Q, footprint=[(-6.5, 9), (-4, 29.3), (3, 29.3), (45, 24.6), (84.5, 8.8), (119.5, -3.5), (119.5, -11.2), (115.3, -12), (115.3, -27), (111, -34.5), (93, -35), (90, -45.5), (82.7, -45.5), (82.7, -51.5), (77.7, -51.5), (80.5, -56), (76.5, -81.7), (55, -79.3), (55.8, -73.7), (53, -73.7), (52.7, -68), (36, -66), (36.8, -52), (5, -52), (4, -55), (-4, -55), (-5.5, -50), (-8.5, -36), (-18.5, -33), (-21.5, -43.7), (-28.5, -43.7), (-31.5, -81), (-113, -81.5), (-118.5, -76), (-112.3, -47), (-104.3, -39), (-103.3, -17), (-96.2, -15), (-99.3, -7.5), (-96.3, 1), (-96.3, 20), (-90, 21), (-93.8, 30), (-93.8, 41.4), (-45, 42.4), (-45, 38.7), (-14, 36.4), (-14, 26), (-18.6, 1)])
