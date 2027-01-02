"""
Catedrales Nueva y Vieja de Salamanca (Q2462558) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The two cathedrals side by side in the golden stone of Villamayor: the late Gothic New Cathedral (1513-1733) with its forest of pinnacles,
the Baroque dome and the great bell tower, and the Romanesque Old Cathedral with the Torre del Gallo.

Plan and heights: OpenStreetMap building parts and IGN lidar. Axes: +Z = the west front (289°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2462558"
K.meta(Q, "Catedrales de Salamanca", 40.960681, -5.6659762, 289, "https://www.openstreetmap.org/way/297723030 (the crossing)", [("Juan Gil de Hontañón", 1526), ("Rodrigo Gil de Hontañón", 1577), ("Joaquín de Churriguera", 1724)], 1733,
       [("OpenStreetMap ways 297723030 and 59010501 and their parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/297723030"),
        ("Catedral Nueva de Salamanca — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_Nueva_de_Salamanca"), ("Catedral Vieja de Salamanca — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_Vieja_de_Salamanca")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TI = np.array((0.83, 0.70, 0.50)), np.array((0.90, 0.79, 0.60)), np.array((0.68, 0.50, 0.38))
GL, LD = np.array((0.22, 0.23, 0.28)), np.array((0.60, 0.58, 0.53))
M, LOW = "arenisca", -7.0
kw = dict(c=ST, mat=M, tc=LT, quoin=False, plinth=0)


def face(x, za, zb, s):
    """Frame of the wall on x = const from za to zb that looks to the side s."""
    return A.side((x, zb), (x, za)) if s > 0 else A.side((x, za), (x, zb))


def tier(x, za, zb, s, n, y0, y1, sill, ww=0.45, lights=2, but=(0.7, 0.7), pin=3.6, k=0.55):
    """One storey of the long sides: windows between buttresses, openwork parapet and a pinnacle on every buttress."""
    L, b = zb - za, (zb - za) / n
    with face(x, za, zb, s):
        o = [A.op(-L / 2 + b * (i + 0.5), b * ww, sill, y1 - 1.2 - b * ww * k, b * ww * k) for i in range(n)]
        A.wall(M, -L / 2, L / 2, y0, y1, ST, 0, o)
        for q in o:
            A.window(M, q, 0.5, LT, GL, lights=lights, t=0.18, tmat=M, n=3)
            A.band(M, q, 0.25, LT, 0.14, foot=True)
        A.cornice(M, -L / 2, L / 2, y1 - 0.5, 0.5, 0.4, LT)
        A.balustrade(M, -L / 2, L / 2, y1, 1.2, LT, 0.15, step=1.6)
        for i in range(n + 1):
            u = -L / 2 + b * i
            if but:
                A.buttress(M, u, but[0], [(but[1] + 0.4, y0, (y0 + y1) / 2), (but[1], (y0 + y1) / 2, y1 - 0.6)], ST)
            A.pinnacle(M, u, 0.5, y1, 0.42, pin, LT, crock=2)


# ── New Cathedral: nave, aisles and chapels in three steps ────────────────────
for s, xn, xa, xc in ((1, 7.9, 17.3, 27.1), (-1, -8.5, -16.6, -25.4)):
    tier(xn, 7.9, 58.6, s, 5, 29.0, 40.6, 32.0, lights=3)
    tier(xn, -29.7, -8.3, s, 2, 29.0, 40.6, 32.0, lights=3)
    tier(xa, 7.9, 58.6, s, 5, 18.0, 28.6, 20.6, ww=0.36)
    tier(xa, -39.0, -8.3, s, 3, 18.0, 28.6, 20.6, ww=0.36)
    tier(xc, 7.9, 58.6, s, 5, LOW if s < 0 else 12.0, 18.2, 9.0 if s < 0 else 13.6, ww=0.30, but=(1.0, 1.6), pin=5.6)
    tier(xc, -39.0, -8.3, s, 3, LOW, 18.2, 9.0, ww=0.30, but=(1.0, 1.6), pin=5.6)
    for za, zb, n in ((7.9, 58.6, 5), (-29.7, -8.3, 2)):      # the flying buttresses over the aisles
        with face(xn, za, zb, s):
            for i in range(1, n):
                u = (zb - za) * (i / n - 0.5)
                A.flyer(M, u, (8.0, 30.6), (0.7, 36.0), 0.36, ST, th=0.9, sag=0.7, n=5)
    for za, zb in ((7.9, 58.6), (-39.0, -8.3)):
        for p, q, y in ((xn, xa, 28.8), (xa, xc, 18.4)):
            w = [(p, y + 2.2, za), (q, y, za), (q, y, zb), (p, y + 2.2, zb)]
            A.up("teja", w, TI)
K.gable_roof(-8.5, 7.9, -29.7, 60.2, 40.6, 4.4, TI, "teja", "z", -0.2, ends=ST)
K.gable_roof(-26.6, 27.6, -8.3, 8.0, 40.6, 4.4, TI, "teja", "x", -0.1, ends=ST)
for a, b in (((7.9, 8.0), (28.0, 8.0)), ((-27.0, 8.0), (-8.5, 8.0)), ((28.0, -8.3), (7.9, -8.3)), ((-8.5, -8.3), (-27.0, -8.3))):   # the side walls of the transept
    with A.side(a, b):
        A.wall(M, -abs(b[0] - a[0]) / 2, abs(b[0] - a[0]) / 2, 12.0, 40.6, ST)
        K.lights((-4.6, 4.2), 32.0, 3.0, 6.6, LT, 0.5, 0.25, glass=GL)
        A.cornice(M, -abs(b[0] - a[0]) / 2, abs(b[0] - a[0]) / 2, 40.1, 0.5, 0.4, LT)
        A.balustrade(M, -abs(b[0] - a[0]) / 2, abs(b[0] - a[0]) / 2, 40.6, 1.2, LT, 0.15, step=1.6)
with A.at(180, 0, -29.7):
    A.wall(M, -7.9, 8.5, 26.0, 40.6, ST, 0, [])
    K.lights((-3.6, 0.3, 4.2), 32.0, 2.4, 6.4, LT, 0.5, 0.25, glass=GL)
    A.balustrade(M, -7.9, 8.5, 40.6, 1.2, LT, 0.1, step=1.6)
# ── The flat east end with its two square towers ──────────────────────────────
K.block(K.rc(-16.6, 17.2, -39.0, -29.7), 28.6, [], roof=2.2, rcol=TI, **kw)
with A.at(180, 0, -39.0):
    K.lights((-12, -4, 4, 12), 20.6, 3.0, 6.4, LT, 0.5, 0.25, glass=GL)
    A.balustrade(M, -17, 16.6, 28.6, 1.2, LT, 0.4, step=1.6)
A.up("teja", [(-16.8, 20.6, -39.0), (-16.8, 18.4, -50.0), (17.2, 18.4, -50.0), (17.2, 20.6, -39.0)], TI)
with A.at(180, 0, -50.1):
    A.wall(M, -17.0, 16.7, LOW, 18.4, ST)
    K.lights((-11.2, -3.6, 4.0, 11.6), 8.6, 2.6, 6.6, LT, 0.5, 0.3, glass=GL)
    A.cornice(M, -17, 16.7, 4.0, 0.5, 0.4, LT)
    A.cornice(M, -17, 16.7, 17.9, 0.5, 0.5, LT)
    A.balustrade(M, -17, 16.7, 18.4, 1.3, LT, 0.1, step=1.6)
    for u in (-15, -7.4, 0.2, 7.8, 15.2):
        A.buttress(M, u, 1.0, [(2.0, LOW, 7.0), (1.3, 7.0, 17.0)], ST)
        A.pinnacle(M, u, 0.7, 18.4, 0.5, 5.6, LT, crock=2)
for x0, x1 in ((-27.4, -16.7), (17.1, 27.2)):
    R = K.rc(x0, x1, -50.1, -39.0)
    K.block(R, 27.4, [K.row(9.0, 1.8, 5.4, 9.0, "round", 0.3), K.row(20.0, 1.8, 4.4, 9.0, "round", 0.3)], roof=4.4, rcol=TI, bands=(4.0, 18.2), **kw)
    for p in R:
        A.pinnacle(M, p[0], p[1], 27.4, 0.55, 5.6, LT, crock=2)

# ── The dome of the crossing ──────────────────────────────────────────────────
K.block(K.rc(-8.6, 8.0, -8.4, 8.0), 44.6, [], y0=39, roof=0, **kw)
O = K.octagon(-0.25, -0.15, 7.6)
for a, b, L in A.sides(O):
    with A.side(a, b):
        q = A.op(0, 2.1, 47.4, 53.4, 1.05)
        A.wall(M, -L / 2, L / 2, 44.4, 57.0, ST, 0, [q])
        A.window(M, q, 0.5, LT, GL, lights=1, t=0.2, tmat=M)
        A.band(M, q, 0.35, LT, 0.2, foot=True)
        for u in (-L / 2 + 0.5, -1.75, 1.75, L / 2 - 0.5):
            A.pilaster(M, u, 46.0, 55.6, 0.55, 0.3, LT, order="corinthian")
        A.cornice(M, -L / 2, L / 2, 55.6, 1.4, 0.9, LT)
        A.cornice(M, -L / 2, L / 2, 45.2, 0.8, 0.4, LT)
        A.balustrade(M, -L / 2, L / 2, 57.0, 1.2, LT, 0.4, step=1.1)
for x, z in A.grow(O, 0.5):
    A.pinnacle(M, x, z, 57.0, 0.34, 2.8, LT, gab=False)
K.dome(-0.25, -0.15, 57.0, 7.5, 8.6, LD, M, 16, LT, 32, 5.6, LT, fin=2.4)
for x, z in ((6.5, -6.6), (6.5, 6.4), (-7.0, 6.2), (-7.0, -6.8)):   # the four turrets round the drum
    A.prism(M, 1.15, 1.15, 40, 50.0, ST, 8, x, z)
    A.prism(M, 1.35, 1.35, 49.6, 50.1, LT, 8, x, z)
    K.dome(x, z, 50.0, 1.15, 1.4, LT, M, 8, LT, 12, 0, LT, fin=2.0)

# ── The west front: three great arches full of carving between the buttresses ─
ZF = 64.0
with A.at(0, 0, 60.0):
    A.wall(M, -27.0, 17.4, 0, 26.0, ST)
    A.slab(M, [(-8.6, 26.0), (7.9, 26.0), (7.9, 41.0), (-0.3, 46.6), (-8.6, 41.0)], -1.0, 0, ST)
    K.lights((-4.6, -0.3, 4.0), 30.2, 2.2, 6.6, LT, 0.5, 0.35, glass=GL)
    A.rose(M, -0.3, 41.0, 1.7, LT, GL, 0.1, petals=8, seg=20)
    for u in np.linspace(-8.2, 7.6, 9):
        A.pinnacle(M, u, 0.2, 41.0 + 5.2 * (1 - abs(u + 0.3) / 8.2), 0.26, 2.2, LT, gab=False)
    A.cornice(M, -8.6, 7.9, 28.0, 0.5, 0.5, LT)
B = [(-26.6, -18.4), (-16.0, -9.0), (-7.0, 6.2), (8.4, 16.2)]
for j, (u0, u1) in enumerate(B):
    c, w = (u0 + u1) / 2, u1 - u0
    top = 26.0 if j == 2 else 24.0
    with A.at(0, 0, ZF):
        q = A.op(c, w - 0.4, 2.6, top - 3.0 - w * 0.28, w * 0.30)
        A.wall(M, u0 - 0.7, u1 + 0.7, 0.5, top, ST, 0, [q])
        A.recess(M, q, 3.4, LT, ST, pane=True, pmat=M, k=1.0)
        for e, t, w_ in ((0.0, 0.5, 0.25), (-0.0, 0.25, 0.5)):
            A.band(M, q, t, LT, w_, foot=True)
        A.cornice(M, u0 - 0.7, u1 + 0.7, top - 0.5, 0.5, 0.5, LT)
        A.balustrade(M, u0 - 0.7, u1 + 0.7, top, 1.3, LT, 0.2, step=1.3)
    with A.at(0, c, ZF - 3.35):                               # portal, tympanum and the carved reredos over it
        if j:
            d = 2.5 if j != 2 else 2.2
            for v in ((0,) if j != 2 else (-2.9, 2.9)):
                K.door(v, d, 4.2, LT, y=2.6, frame=0.4, kind="round")
                for k in range(3):
                    A.band(M, A.op(v, d + 1.0 + k * 0.8, 2.6, 5.9 + k * 0.5, d / 2 + 0.4 + k * 0.3), 0.36, LT * (1 - 0.05 * (k % 2)), 0.2 + 0.2 * k, foot=True)
            for y in (9.6, 14.4):
                A.cornice(M, -w / 2 + 0.3, w / 2 - 0.3, y, 0.4, 0.45, LT)
            n = 7 if j == 2 else 4
            for y, h in ((10.0, 3.6), (14.8, 3.0)):
                for i in range(n):
                    u = (i - (n - 1) / 2) * (w - 1.6) / n
                    if y > 14 and abs(u) > w * 0.36:
                        continue
                    A.flat(M, A.shape(A.op(u, 1.15, y + 0.2, y + h - 0.6, 0.55)), ST * 0.70, 0.04)
                    A.band(M, A.op(u, 1.15, y + 0.2, y + h - 0.6, 0.55), 0.13, LT, 0.2)
                    A.person(M, u, y + 0.1, 0.3, h * 0.66, LT * 1.04)
            if j == 2:                                        # the Crucifixion over the two doors
                A.bx(M, -0.14, 0.14, 15.4, 20.2, 0.1, 0.5, LT, "xXZY")
                A.bx(M, -1.2, 1.2, 18.4, 18.7, 0.1, 0.5, LT, "xXZYy")
        else:
            K.lights((0,), 9.0, 2.0, 6.0, LT, 0.5, 0.3, glass=GL)
for u in (-27.4, -17.2, -8.0, 7.3, 17.1):
    with A.at(0, 0, ZF):
        A.buttress(M, u, 1.5, [(1.6, 0, 9.0), (1.2, 9.0, 18.0), (0.8, 18.0, 25.5)], ST)
        for y, e in ((9.4, 1.4), (15.0, 1.0)):
            A.person(M, u, y, e, 2.0, LT * 1.04)
        A.pinnacle(M, u, 0.0, 26.0, 0.8, 8.0, LT, crock=3)
A.deck("losas", K.rc(-27.0, 17.4, 60.0, ZF), 26.0, K.PAVE)
A.prism(M, 1.9, 1.9, 0, 29.0, ST, 12, -26.0, 56.7)
K.hip_roof(K.octagon(-26, 56.7, 1.9, n=12), 29.0, 1.0, LD, M, 0.2)
# ── The fronts of the transept ────────────────────────────────────────────────
for s, x in ((-1, -28.4), (1, 29.6)):
    with A.at(90 * s, x, 0):
        A.bx(M, -8.0, 8.3, LOW, 26.0, -3.0, 0, ST, "xXZ")
        A.slab(M, [(-8.1, 26.0), (8.1, 26.0), (8.1, 41.0), (0, 46.6), (-8.1, 41.0)], -3.0, -2.0, ST)
        with A.at(0, 0, -1.95):
            K.lights((-3.0, 3.0), 30.5, 2.6, 7.4, LT, 0.5, 0.35, glass=GL)
            A.rose(M, 0, 41.0, 1.6, LT, GL, 0.05, petals=8, seg=20)
            A.cornice(M, -8.1, 8.1, 28.6, 0.5, 0.4, LT)
            A.balustrade(M, -8.1, 8.1, 26.0, 1.2, LT, 1.6, step=1.4)
        g = K.gy(x + 1.5 * s, 0)
        for k in range(5):
            A.band(M, A.op(0, 12.6 - k * 1.5, g, g + 9.0 - k * 0.5, 4.6 - k * 0.55), 0.7, LT * (1 - 0.05 * (k % 2)), 1.0 - 0.2 * k, foot=True)
        K.door(0, 3.2, 4.0, LT, y=g, frame=0.4, kind="sq", out=0.05)
        A.flat(M, A.shape(A.op(0, 5.0, g + 4.8, g + 7.0, 2.4)), LT * 1.03, 0.1)
        for u in (-1.5, 0, 1.5):
            A.person(M, u, g + 5.0, 0.25, 2.2, LT * 1.08)
        for y in (17.0, 25.4):
            A.cornice(M, -8.1, 8.3, y, 0.6, 0.5, LT)
        K.lights((-4.6, 0, 4.6), 18.6, 1.9, 5.4, LT, 0.5, 0.3, glass=GL)
        for u in (-8.1, 8.1):
            A.buttress(M, u, 1.5, [(1.3, LOW, 13.0), (0.9, 13.0, 25.0)], ST)
            A.bx(M, u - 0.8, u + 0.8, 25, 40.0, -2.4, -0.8, ST, "xXzZY")
            A.pinnacle(M, u, -1.6, 40.0, 0.8, 8.4, LT, crock=3)
            A.pinnacle(M, u, 0.3, 25.4, 0.5, 4.6, LT, crock=2)
K.block(K.rc(27.2, 46.1, -19.1, -8.6), 9.4, [K.row(-1, 1.1, 2.0, 5.0), K.row(4.4, 1.1, 2.0, 5.0)], roof=0, **kw)
K.block(K.rc(27.2, 46.2, -54.2, -19.1), 18.6, [K.row(1.0, 1.4, 3.0, 7.0, "sq", 0.3), K.row(10.0, 1.6, 3.6, 7.0, "round", 0.3)], roof=4.6, rcol=TI, bands=(7.6,), **kw)
for x, z in K.rc(27.6, 45.8, -53.8, -19.5):
    A.pinnacle(M, x, z, 18.6, 0.5, 4.6, LT, crock=2)

# ── The bell tower ────────────────────────────────────────────────────────────
TX, TZ = 25.85, 70.4
R = K.rc(TX - 8.7, TX + 8.7, TZ - 8.7, TZ + 8.7)
for a, b, L in A.sides(R):
    with A.side(a, b):
        A.wall(M, -L / 2, L / 2, 0, 45.0, ST)
        A.bx(M, -L / 2 - 0.5, L / 2 + 0.5, 0, 6.0, -0.5, 0.5, ST, "xXZY")
        for y in (16.0, 30.0):
            A.cornice(M, -L / 2, L / 2, y, 0.5, 0.3, LT)
        A.cornice(M, -L / 2, L / 2, 43.6, 1.4, 1.1, LT)
        for y in (11, 24, 36):
            K.slit(0, y, h=1.8, t=0.5)
            A.band(M, A.op(0, 0.5, y, y + 1.8, 0), 0.25, LT, 0.1)
        A.balustrade(M, -L / 2 - 0.5, L / 2 + 0.5, 45.0, 1.4, LT, 0.7, step=1.1)
    A.pinnacle(M, a[0], a[1], 45.0, 0.7, 4.2, LT, gab=False)
A.deck("losas", A.grow(R, 0.8), 45.0, K.PAVE)
with A.at(45, TX, TZ):
    pass
R = K.rc(TX - 7.0, TX + 7.0, TZ - 7.0, TZ + 7.0)
for a, b, L in A.sides(R):                                    # the square belfry: bells between giant pilasters
    with A.side(a, b):
        o = [A.op(u, 2.0, 47.6, 52.2, 1.0) for u in (-3.9, 0, 3.9)]
        A.wall(M, -L / 2, L / 2, 45.0, 57.0, ST, 0, o)
        for q in o:
            A.recess(M, q, 1.1, LT, K.DARK, pmat="stone")
            A.band(M, q, 0.3, LT, 0.16, foot=True)
            A.lat("hierro", [(0, 50.0), (0.68, 50.05), (0.55, 50.7), (0.35, 51.6), (0, 51.8)], (0.34, 0.36, 0.28), 8, q[0], -0.6)
        for u in (-6.4, -2.0, 2.0, 6.4):
            A.pilaster(M, u, 45.6, 55.2, 0.7, 0.4, LT, order="corinthian")
        A.cornice(M, -L / 2, L / 2, 55.2, 1.8, 1.0, LT)
        A.balustrade(M, -L / 2 - 0.5, L / 2 + 0.5, 57.0, 1.3, LT, 0.6, step=1.1)
A.deck("losas", A.grow(R, 0.8), 57.0, K.PAVE)
for x, z in K.rc(TX - 5.5, TX + 5.5, TZ - 5.5, TZ + 5.5):     # the four pinnacle turrets
    A.prism(M, 1.1, 1.1, 57.0, 64.6, ST, 8, x, z)
    for y in (60.4, 64.4):
        A.prism(M, 1.35, 1.35, y, y + 0.5, LT, 8, x, z)
    A.spire(M, x, z, 64.9, 1.1, 9.4, LT, 8)
    A.ball("gilt", x, 74.4, z, 0.25, (0.8, 0.62, 0.25), 6)
O = K.octagon(TX, TZ, 5.4)
for a, b, L in A.sides(O):
    with A.side(a, b):
        q = A.op(0, 1.9, 59.0, 64.6, 0.95)
        A.wall(M, -L / 2, L / 2, 57.0, 69.0, ST, 0, [q])
        A.recess(M, q, 1.0, LT, K.DARK, pmat="stone")
        A.band(M, q, 0.3, LT, 0.16, foot=True)
        for u in (-1.75, 1.75):
            A.pilaster(M, u, 57.6, 67.4, 0.5, 0.3, LT, order="corinthian")
        A.cornice(M, -L / 2, L / 2, 67.4, 1.6, 0.9, LT)
        A.balustrade(M, -L / 2, L / 2, 69.0, 1.1, LT, 0.5, step=1.1)
for x, z in A.grow(O, 0.5):
    A.pinnacle(M, x, z, 69.0, 0.3, 2.4, LT, gab=False)
K.dome(TX, TZ, 69.0, 5.2, 9.6, LD, M, 8, LT, 24, 0, LT, fin=0)
A.prism(M, 2.0, 2.0, 77.4, 84.0, ST, 8, TX, TZ)
for a, b, L in A.sides(K.octagon(TX, TZ, 1.9)):
    with A.side(a, b):
        K.lights((0,), 79.2, 0.8, 3.4, LT, 0.5, 0.12, glass=K.DARK)
A.prism(M, 2.35, 2.35, 83.5, 84.1, LT, 8, TX, TZ)
K.dome(TX, TZ, 84.1, 1.9, 2.4, LD, M, 8, LT, 16, 1.6, LT, fin=0)
K.cross(TX, TZ, 88.6, 4.4)

# ── Old Cathedral ─────────────────────────────────────────────────────────────
K.block(K.rc(32.4, 42.6, 27.4, 62.0), 17.6, [K.row(13.4, 1.0, 2.6, 6.8, "round", 0.25)], roof=3.2, rcol=LD, rmat=M, **kw)
K.block([(42.6, 28.2), (48.5, 28.2), (48.4, 48.1), (51.2, 48.6), (51.8, 61.8), (42.6, 62.0)], 12.4, [K.row(7.6, 0.9, 2.2, 6.8, "round", 0.22)], roof=1.6, rcol=LD, rmat=M, **kw)
K.block(K.rc(27.2, 32.4, 28.2, 60.6), 11.8, [], roof=0.6, rcol=LD, rmat=M, **kw)
with A.side((32.4, 62), (32.4, 28.2)):
    A.merlons(M, -16, 16, 17.9, 0.9, 0.8, 0.7, 0.5, LT)
with A.side((42.6, 62), (42.6, 28.2)):
    A.merlons(M, -16, 16, 17.9, 0.9, 0.8, 0.7, 0.5, LT)
K.block([(34.5, 62.0), (42.7, 61.9), (43.0, 69.4), (34.5, 69.6)], 17.0, [K.row(5, 1.2, 3.0, 6, "round", 0.3)], roof=2.0, rcol=TI, **kw)
K.block(K.rc(42.5, 57.3, 17.8, 28.2), 18.0, [K.row(11.0, 1.1, 3.2, 5.0, "round", 0.28)], roof=3.4, rcol=LD, rmat=M, **kw)
K.block(K.rc(27.2, 32.4, 11.2, 28.2), 17.4, [], roof=2.0, rcol=LD, rmat=M, **kw)
K.block(K.octagon(50.7, 17.5, 2.0, n=12), 26.0, [K.row(21.0, 0.5, 2.6, 1.0, "round", 0.1)], roof=6.4, rcol=LD, rmat=M, **kw)
for cx, cz, r, top, zi in ((37.3, 15.0, 5.0, 17.8, 17.9), (45.6, 15.9, 3.2, 11.0, 17.9)):   # the apses
    T = np.radians(np.linspace(0, 180, 10))
    P = [(cx + r * np.cos(t), cz - (r * 0.9) * np.sin(t)) for t in T]
    P = [(cx + r, zi)] + P + [(cx - r, zi)]

    def ap(L, i, top=top):
        A.wall(M, -L / 2, L / 2, -3, top, ST)
        A.cornice(M, -L / 2, L / 2, top - 0.45, 0.45, 0.4, LT)
        A.cornice(M, -L / 2, L / 2, top * 0.42, 0.25, 0.15, LT)
        if i in (2, 5, 8):
            K.lights((0,), top * 0.5, 0.8, 3.0, LT, 0.5, 0.3, glass=K.DARK)

    K.path(P, ap)
    A.fan(M, P, top, (cx, top + 2.4, zi), LD)
    for t in T[1::3]:
        with A.at(90 + np.degrees(t), cx, cz):
            A.prism(M, 0.28, 0.28, -3, top - 0.4, LT, 6, 0, r * 0.97)
# the Torre del Gallo: two tiers of arcades, four turrets, four gabled dormers and the scaled stone cone
GX, GZ = 37.3, 23.0
K.block(K.rc(GX - 5.1, GX + 5.1, GZ - 5.1, GZ + 5.1), 20.0, [], y0=15, roof=0, **kw)
O = K.octagon(GX, GZ, 4.7, n=16)
for i, (a, b, L) in enumerate(A.sides(O)):
    with A.side(a, b):
        A.wall(M, -L / 2, L / 2, 19.5, 29.0, ST)
        for y, h in ((21.0, 2.8), (25.0, 2.9)):
            K.lights((0,), y, 0.85, h, LT, 0.5, 0.22, glass=K.DARK)
        for y in (20.2, 24.3, 28.4):
            A.cornice(M, -L / 2, L / 2, y, 0.35, 0.3, LT)
    A.prism(M, 0.2, 0.2, 20, 28.4, LT, 6, *a)
G = lambda y, r: [(GX + r * np.sin(t), y, GZ + r * np.cos(t)) for t in np.linspace(0, 2 * np.pi, 17)]
PR = [(28.9, 4.8), (31.0, 4.45), (33.2, 3.7), (35.2, 2.5), (36.8, 1.1), (37.6, 0.25)]
for j, ((y0, r0), (y1, r1)) in enumerate(zip(PR, PR[1:])):
    K.skin(M, [G(y0, r0), G(y1, r1)], LD * (1.0 if j % 2 else 0.9), (GX, 25, GZ))
for t in np.linspace(0, 2 * np.pi, 9)[:-1]:
    for (y0, r0), (y1, r1) in zip(PR[:-1], PR[1:-1]):
        A.limb(M, (GX + r0 * np.sin(t), y0, GZ + r0 * np.cos(t)), (GX + r1 * np.sin(t), y1, GZ + r1 * np.cos(t)), 0.16, 0.16, LT, 4)
A.ball("gilt", GX, 38.0, GZ, 0.4, (0.8, 0.62, 0.25), 6)
K.cross(GX, GZ, 38.3, 2.0)
for k in range(4):
    with A.at(90 * k + 45, GX, GZ):
        A.prism(M, 1.25, 1.25, 17.5, 27.6, ST, 10, 0, 5.4)
        for y in (21.0, 24.6):
            K.lights((0,), y, 0.55, 2.2, LT, 0.5, 0.15, w0=6.66, glass=K.DARK)
        A.prism(M, 1.45, 1.45, 27.3, 27.8, LT, 10, 0, 5.4)
        A.spire(M, 0, 5.4, 27.8, 1.3, 4.6, LD, 10)
    with A.at(90 * k, GX, GZ):
        A.wall(M, -1.5, 1.5, 20, 29.6, LT, 5.3, [])
        A.bx(M, -1.5, 1.5, 20, 29.6, 4.0, 5.29, ST, "xX")
        for y in (21.0, 25.0):
            K.lights((0,), y, 1.0, 3.0, LT, 0.5, 0.22, w0=5.3, glass=K.DARK)
        A.slab(M, [(-1.6, 29.6), (1.6, 29.6), (0, 32.0)], 3.0, 5.4, LT)
# cloister range behind, by the Patio Chico
K.block([(48.6, 28.2), (57.1, 28.2), (55.0, 49.2), (48.4, 48.1)], 12.0, [K.row(5.5, 1.0, 1.6, 4.0)], roof=1.6, rcol=TI, **kw)
K.block([(58.4, 17.8), (60.6, 8.5), (81.1, 13.0), (79.7, 22.1)], 10.4, [K.row(1, 1.0, 1.6, 4.0), K.row(6, 1.0, 1.6, 4.0)], roof=2.4, rcol=TI, **kw)
A.save(Q, footprint=[(-31.5, 9.5), (-28.5, 10.5), (-28.5, 54), (-29, 67), (15.5, 67), (16, 80.2), (35.8, 80.2), (43.8, 70.3), (52.8, 62.5), (53, 49.6), (56, 50), (58.4, 29), (58.6, 19), (80, 23), (82.2, 12.3), (60, 7.5), (52, 14), (46, 9.5), (46.9, -8), (46.9, -55.2), (27, -55.2), (17, -53.5), (-28.4, -51.6), (-28.4, -10)])
