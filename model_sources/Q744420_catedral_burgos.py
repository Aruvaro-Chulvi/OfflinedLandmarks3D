"""
Catedral de Burgos, Santa María (Q744420) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The first great Gothic cathedral of Castile, begun in 1221, on its steep hillside: the front with the two openwork spires of Juan de Colonia, the
lantern of the crossing with its forest of pinnacles, the chapel of the Constables behind the apse, the cloister and the chapels around.

Plan: OpenStreetMap building parts. Heights: IGN lidar and OpenStreetMap. Axes: the west front faces +Z (222°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q744420"
K.meta(Q, "Catedral de Burgos", 42.3407714, -3.7044516, 222, "https://www.openstreetmap.org/?mlat=42.34077&mlon=-3.70445 (the crossing)", [("Juan de Colonia", 1481), ("Simón de Colonia", 1511), ("Juan de Vallejo", 1569)], 1567,
       [("OpenStreetMap building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/?mlat=42.34077&mlon=-3.70445"),
        ("Catedral de Burgos — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_de_Burgos")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the smaller chapels, drawn as plain volumes.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT = np.array((0.80, 0.76, 0.67)), np.array((0.89, 0.86, 0.78))
TI, GL, LD = np.array((0.66, 0.50, 0.40)), np.array((0.20, 0.23, 0.31)), np.array((0.62, 0.62, 0.60))
M, E, AI = "arenisca", 22.4, 11.5
LOW = -11.0


def bays(x, za, zb, n, s):
    """High wall, aisle and flyers of nave or choir on the side s."""
    X = x + 7.4 * s
    with A.side((x, zb), (x, za)) if s > 0 else A.side((x, za), (x, zb)):
        L, b = zb - za, (zb - za) / n
        K.gothic_side(L, n, AI, E, ST, GL, sill=AI + 3.8, head=E - 1.2, ww=0.58, but=(0.6, 0.8), lights=2)
        A.balustrade(M, -L / 2, L / 2, E, 1.2, LT, 0.15, step=2.2)
        for i in range(n + 1):
            u = -L / 2 + b * i
            A.bx(M, u - 0.5, u + 0.5, 4, 19.0, 6.9, 8.4, ST, "xXzZY")
            A.pinnacle(M, u, 7.6, 19.0, 0.55, 5.0, LT, crock=2)
            for y in (16.6, 21.0):
                A.flyer(M, u, (7.1, y - 2.8), (0.4, y), 0.3, ST, th=0.75, sag=0.5, n=4)
            A.pinnacle(M, u, 0.4, E, 0.32, 3.2, LT)
    with A.side((X, zb), (X, za)) if s > 0 else A.side((X, za), (X, zb)):
        K.gothic_side(zb - za, n, LOW, AI, ST, GL, sill=4.0, head=AI - 1.6, ww=0.5, but=None, lights=2)
        A.balustrade(M, -(zb - za) / 2, (zb - za) / 2, AI, 1.0, LT, 0.1, step=2.2)
    P = sorted((x, X))
    A.up("lead", [(P[0], AI + (1.4 if s > 0 else 0), za), (P[1], AI + (0 if s > 0 else 1.4), za), (P[1], AI + (0 if s > 0 else 1.4), zb), (P[0], AI + (1.4 if s > 0 else 0), zb)], LD)


for s in (1, -1):
    bays(6.2 * s, 7.0, 37.8, 5, s)
    bays(6.2 * s, -24.0, -7.0, 3, s)
K.gable_roof(-6.2, 6.2, -24.0, 47.0, E, 2.2, TI, "teja", "z", 0.05, ends=ST)
K.gable_roof(-30.6, 28.6, -6.9, 6.9, E, 2.2, TI, "teja", "x", -0.1, ends=ST)

# ── Apse, ambulatory and its chapels ──────────────────────────────────────────
T = np.linspace(0, np.pi, 6)
P = [(6.2 * np.cos(t), -24.0 - 6.2 * np.sin(t)) for t in T]


def apse(L, i):
    K.gothic_side(L, 1, AI, E, ST, GL, sill=AI + 3.8, head=E - 1.2, ww=0.5, but=None, lights=2)
    A.balustrade(M, -L / 2, L / 2, E, 1.2, LT, 0.15, step=2.2)


K.path(P, apse)
A.fan("teja", P, E, (0, E + 2.2, -24.0), TI)
for t in T[1:-1]:
    with A.at(90 + np.degrees(t), 0, -24.0):
        A.pinnacle(M, 0, 6.3, E, 0.35, 3.4, LT)
        A.bx(M, -0.5, 0.5, 4, 19.0, 12.4, 13.8, ST, "xXzZY")
        A.pinnacle(M, 0, 13.1, 19.0, 0.55, 5.0, LT, crock=2)
        for y in (16.6, 21.0):
            A.flyer(M, 0, (12.6, y - 2.8), (6.2, y), 0.3, ST, th=0.75, sag=0.5, n=4)
P = [(14.2, -23.0), (13.4, -30.5), (8.0, -37.0), (4.0, -40.5), (-4.0, -40.5), (-10.0, -37.0), (-14.6, -30.5), (-14.6, -23.0)]
K.path(P, lambda L, i: (K.gothic_side(L, 1, LOW, AI - 1.0, ST, GL, sill=3.0, head=AI - 2.6, ww=0.34, but=None, lights=2), A.buttress(M, -L / 2, 0.5, [(1.0, LOW, 6), (0.6, 6, AI - 1.4)], ST)))
A.fan("lead", P, AI - 1.0, (0, AI + 1.6, -24.0), LD)

# ── The lantern of the crossing ───────────────────────────────────────────────
O = K.octagon(0, 0, 6.2)
for y0, y1, r in ((21.0, 33.0, 6.2), (33.0, 43.6, 5.9)):
    for a, b, L in A.sides(K.octagon(0, 0, r)):
        with A.side(a, b):
            o = [A.op(u, 1.5, y0 + 4.0, y1 - 1.8, 0.75) for u in (-1.05, 1.05)]
            A.wall(M, -L / 2, L / 2, y0, y1, ST, 0, o)
            for q in o:
                A.window(M, q, 0.6, LT, GL, lights=2, t=0.16, tmat=M, n=3)
                A.band(M, q, 0.22, LT, 0.15, foot=True)
            A.cornice(M, -L / 2, L / 2, y1 - 0.6, 0.6, 0.6, LT)
            A.balustrade(M, -L / 2, L / 2, y1, 1.3, LT, 0.4, step=1.5)
            A.balustrade(M, -L / 2, L / 2, y0 + 2.6, 0.9, LT, 0.1, step=1.5)
            for u in (-0.0,):
                A.person(M, u, y0 + 4.2, 0.4, 2.0, LT)
A.deck("lead", O, 43.4, LD)
K.hip_roof(K.octagon(0, 0, 5.4), 43.5, 2.2, LD, "lead", 0)
for x, z in K.octagon(0, 0, 6.5):                             # the eight turrets with their statues and pinnacles
    for y0, y1, r in ((21, 33.6, 1.15), (33.6, 44.4, 1.0)):
        A.prism(M, r, r, y0, y1, ST, 8, x, z)
        A.prism(M, r + 0.2, r + 0.2, y1 - 0.4, y1, LT, 8, x, z)
    d = np.hypot(x, z)
    for y in (27, 38):
        A.person(M, x + x / d * 1.1, y, z + z / d * 1.1, 1.9, LT, ang=np.degrees(np.arctan2(x, z)))
    A.spire(M, x, z, 44.4, 1.05, 9.0, LT, 8)
    for k in range(4):
        with A.at(90 * k + 45, x, z):
            A.pinnacle(M, 0.9, 0, 43.6, 0.2, 3.6, LT, gab=False)
for a, b, L in A.sides(K.octagon(0, 0, 6.3)):
    with A.side(a, b):
        A.pinnacle(M, 0, 0.1, 43.6, 0.35, 4.6, LT)

# ── The west front ────────────────────────────────────────────────────────────
ZF = 48.3
with A.at(0, 0, ZF):
    A.wall(M, -4.6, 4.6, LOW, 30.4, ST)
    for u in (0,):
        K.door(0, 3.2, 3.4, LT, y=-4.0, frame=0.6, kind="sq", out=0.2)
        for k in range(4):
            A.band(M, A.op(0, 4.2 + k * 1.0, -4.2, 4.6 + k * 0.8, 3.0 + k * 0.5), 0.45, LT * (1 - 0.04 * (k % 2)), 0.25 + 0.3 * k, foot=True)
    A.balustrade(M, -4.6, 4.6, 7.6, 1.2, LT, 0.6, step=1.5)
    A.rose(M, 0, 13.6, 3.3, LT, GL, 0.1, petals=6, seg=24)
    A.band(M, A.op(0, 7.6, 9.0, 18.4, 4.6), 0.4, LT, 0.3, foot=True)
    A.cornice(M, -4.6, 4.6, 19.0, 0.5, 0.5, LT)
    for c in (-2.2, 2.2):                                     # the gallery of the kings
        A.window_ = None
        o = A.op(c, 3.8, 19.8, 27.6, 2.6)
        A.flat("glass", A.shape(o), GL * 0.9, 0.05)
        A.band(M, o, 0.35, LT, 0.3, foot=True)
        for j in range(4):
            u = c + (j - 1.5) * 0.95
            A.person(M, u, 20.2, 0.3, 2.4, LT * 1.02)
            A.bx(M, u + 0.4, u + 0.52, 19.8, 24.6, 0.05, 0.25, LT, "xXZ") if j < 3 else None
        A.ring(M, c, 25.6, 0.5, 0.8, LT, 0.2, 12)
    A.cornice(M, -4.6, 4.6, 29.6, 0.6, 0.7, LT)
    A.balustrade(M, -4.6, 4.6, 30.2, 2.0, LT, 0.4, step=1.5)
    A.person(M, 0, 30.2, 0.3, 3.0, LT * 1.03)
A.deck("losas", K.rc(-4.6, 4.6, 44.5, ZF), 30.2, K.PAVE)
with A.at(180, 0, 44.5):
    A.rect(M, -4.6, 4.6, E, 32.0, ST)
for s in (-1, 1):
    cx, cz = 9.45 * s, 43.3
    R = K.rc(cx - 5.0, cx + 5.0, 38.2, 48.4)
    top = 44.0
    for a, b, L in A.sides(R):
        with A.side(a, b):
            o = [A.op(u, 1.9, 33.0, 41.0, 1.5) for u in (-1.5, 1.5)]
            A.wall(M, -L / 2, L / 2, LOW, top, ST, 0, o)
            for q in o:
                A.window(M, q, 0.8, LT, K.DARK, lights=2, t=0.2, tmat=M, n=3)
                A.band(M, q, 0.3, LT, 0.18, foot=True)
            K.lights((-1.5, 1.5), 21.6, 1.9, 7.4, LT, 0.8, 0.28, glass=K.DARK)
            K.lights((0,), 9.6, 2.4, 7.0, LT, 0.9, 0.3, glass=GL)
            K.lights((0,), -4.0, 2.8, 7.6, LT, 0.9, 0.5, glass=K.WOOD)
            for y in (7.0, 18.8, 30.4):
                A.cornice(M, -L / 2, L / 2, y, 0.6, 0.55, LT)
                A.balustrade(M, -L / 2, L / 2, y + 0.6, 0.9, LT, 0.35, step=2.2) if a[1] > 48 and b[1] > 48 else None
            A.cornice(M, -L / 2 - 0.3, L / 2 + 0.3, top - 0.7, 0.7, 0.9, LT)
            A.balustrade(M, -L / 2 - 0.2, L / 2 + 0.2, top, 1.5, LT, 0.6, step=1.5)
            for g in (-1, 1):
                A.buttress(M, g * (L / 2 - 0.65), 0.75, [(1.5, LOW, 18.0), (1.15, 18.0, 30.0), (0.8, 30.0, top - 1.2)], ST)
                for y, e in ((18.0, 1.1), (30.0, 0.8)):
                    A.pinnacle(M, g * (L / 2 - 0.65), e, y, 0.28, 3.0, LT)
    A.deck("losas", A.grow(R, 0.7), top, K.PAVE)
    for px, pz in R:
        q = (cx + (px - cx) * 0.95, cz + (pz - cz) * 0.95)
        A.pinnacle(M, q[0], q[1], top, 0.75, 7.5, LT, crock=3)
    K.lace_spire(cx, cz, 4.1, top, 78.5, LT, rows=10, top=0.78)
    for a, b, L in A.sides(K.octagon(cx, cz, 4.15)):
        with A.side(a, b):
            A.slab(M, [(-1.5, top), (1.5, top), (0, top + 4.0)], -0.2, 0.25, LT)
    A.balustrade(M, -1, 1, 70, 0.1, LT, 0) if False else A.prism(M, 1.5, 1.7, 72.0, 72.9, LT, 8, cx, cz)
    A.ball(M, cx, 78.6, cz, 0.5, LT, 6)
    K.cross(cx, cz, 78.8, 1.8)

# ── The fronts of the transept: Sarmental (south) and Coronería (north) ───────
for s, x, g in ((1, 29.0, -5.0), (-1, -31.0, 1.5)):
    for a, b in (((x - 13 * s, 6.9), (x, 6.9)), ((x, -6.9), (x - 13 * s, -6.9))):
        with A.side(a, b) if s > 0 else A.side((b[0], a[1]), (a[0], a[1])):
            K.gothic_side(13, 2, LOW, E, ST, GL, sill=14.5, head=E - 1.4, ww=0.42, but=None, lights=2)
            A.balustrade(M, -6.5, 6.5, E, 1.2, LT, 0.1, step=2.2)
    for a, b in (((6.5, 6.9), (x - 13 * s, 6.9)), ((x - 13 * s, -6.9), (6.5, -6.9))):
        with A.side((min(a[0] * s, b[0] * s) if s > 0 else -max(abs(a[0]), abs(b[0])), a[1]), (max(a[0], b[0]) if s > 0 else -6.5, a[1])) if a[1] > 0 else A.side((max(a[0], b[0]) if s > 0 else -6.5, a[1]), (min(abs(a[0]), abs(b[0])) if s > 0 else -max(abs(a[0]), abs(b[0])), a[1])):
            L = abs(x - 13 * s) - 6.5
            K.gothic_side(L, 1, AI, E, ST, GL, sill=14.5, head=E - 1.4, ww=0.4, but=None, lights=2)
            A.balustrade(M, -L / 2, L / 2, E, 1.2, LT, 0.1, step=2.2)
    with A.at(90 * s, x, 0):
        A.wall(M, -6.9, 6.9, LOW, 27.0, ST)
        K.door(0, 2.8, 3.2, LT, y=g, frame=0.5, kind="sq", out=0.2)
        for k in range(4):
            A.band(M, A.op(0, 3.6 + k * 1.0, g, g + 6.6 + k * 0.8, 2.6 + k * 0.5), 0.45, LT * (1 - 0.04 * (k % 2)), 0.25 + 0.3 * k, foot=True)
        A.flat(M, [(-1.8, g + 3.4), (1.8, g + 3.4), (1.3, g + 5.2), (0, g + 6.5), (-1.3, g + 5.2)], LT * 1.03, 0.12)
        if s > 0:
            A.rose(M, 0, 12.4, 3.6, LT, GL, 0.1, petals=10, seg=24)
        else:
            K.lights((-2.2, 0, 2.2), 11.0, 1.5, 7.0, LT, 0.9, 0.25, glass=GL)
        A.cornice(M, -6.9, 6.9, 7.4 if s > 0 else 10, 0.5, 0.5, LT)
        A.cornice(M, -6.9, 6.9, 18.6, 0.5, 0.5, LT)
        K.lights(np.linspace(-4.2, 4.2, 3), 19.6, 2.3, 6.0, LT, 0.9, 0.25, glass=K.DARK)
        for u in np.linspace(-4.9, 4.9, 8):
            A.person(M, u, 19.6, 0.35, 1.8, LT)
        A.balustrade(M, -6.9, 6.9, 27.0, 1.6, LT, 0, step=1.5)
        for u in (-7.0, 7.0):
            A.bx(M, u - 1.2, u + 1.2, LOW, 27.0, -1.2, 1.3, ST, "xXzZY")
            A.pinnacle(M, u, 0, 27.0, 0.9, 8.5, LT, crock=3)
    with A.at(-90 * s, x - 0.6 * s, 0):
        A.rect(M, -6.9, 6.9, E, 28.4, ST)

# ── The chapel of the Constables ──────────────────────────────────────────────
CX, CZ = -4.3, -54.0
O = K.octagon(CX, CZ, 8.4)
for a, b, L in A.sides(O):
    with A.side(a, b):
        A.wall(M, -L / 2, L / 2, LOW, 27.0, ST)
        K.lights((-1.3, 1.3), 18.2, 1.7, 6.4, LT, 0.9, 0.25, glass=GL)
        K.lights((0,), 8.0, 2.0, 6.0, LT, 0.9, 0.25, glass=GL)
        A.flat(M, [(-1.7, 1.0), (1.7, 1.0), (1.7, 5.6), (-1.7, 5.6)], LT * 1.03, 0.12)        # the great coats of arms
        A.ring(M, 0, 3.3, 0.9, 1.3, LT, 0.25, 12)
        for y in (-0.5, 6.6, 16.4):
            A.cornice(M, -L / 2, L / 2, y, 0.5, 0.4, LT)
        A.cornice(M, -L / 2, L / 2, 26.4, 0.6, 0.6, LT)
        A.balustrade(M, -L / 2, L / 2, 27.0, 1.5, LT, 0.3, step=1.5)
K.hip_roof(O, 27.0, 1.8, LD, "lead", 0)
for x, z in O:
    A.prism(M, 1.05, 1.05, LOW, 28.4, ST, 8, x, z)
    for y in (6.6, 16.4, 26.4):
        A.prism(M, 1.25, 1.25, y, y + 0.5, LT, 8, x, z)
    A.spire(M, x, z, 28.4, 1.0, 7.6, LT, 8)
    for k in range(4):
        with A.at(90 * k, x, z):
            A.pinnacle(M, 0.95, 0, 27.0, 0.18, 3.4, LT, gab=False)
K.block([(-15.3, -46.0), (4.0, -46.0), (4.0, -40.0), (-15.0, -40.0)], 12.0, [], ST, M, LT, roof=0, quoin=False, plinth=0)

# ── Cloister ──────────────────────────────────────────────────────────────────
kw = dict(c=ST, mat=M, tc=LT, quoin=False, plinth=0)
OUT, COURT = [(20.0, -46.0), (57.5, -45.5), (59.0, -9.3), (24.5, -9.3), (20.4, -24)], K.rc(27.2, 51.6, -39.5, -15.0)
K.block(OUT, 13.2, [K.row(-5.6, 1.6, 2.6, 5.0, "pt", 0.3), K.row(4.0, 2.6, 6.0, 5.0, "pt", 0.3)], roof=1.6, rcol=LD, rmat="lead", slope=0.22, **kw, holes=[COURT])
for a, b, L in A.sides(COURT):
    with A.side(b, a):
        n = 6
        for i in range(n + 1):
            u = -L / 2 + L / n * i
            A.buttress(M, u, 0.5, [(1.1, -10, 3.0), (0.8, 3.0, 12.0)], ST)
            A.pinnacle(M, u, 0.3, 13.2, 0.3, 3.0, LT)
        K.lights([-L / 2 + L / n * (i + 0.5) for i in range(n)], 3.0, 2.7, 7.6, LT, 0.9, 0.3, glass=GL, w0=0.1)
        K.lights([-L / 2 + L / n * (i + 0.5) for i in range(n)], -8.6, 2.5, 5.4, LT, 0.8, 0.3, glass=K.DARK, w0=0.1)
        A.balustrade(M, -L / 2, L / 2, 13.2, 1.1, LT, 0.1, step=2.2)
A.deck("suelo", COURT, K.gy(39, -27) + 0.3, (0.36, 0.44, 0.25))
for p in ((58.5, -9.8), (57.3, -45.2)):
    A.prism(M, 1.3, 1.3, -11, 16.0, ST, 8, *p)
    A.spire(M, p[0], p[1], 16.0, 1.3, 7.0, LT, 8)
K.block([(6.2, -62.5), (42.8, -60.4), (42.8, -46.3), (20.0, -46.0), (20.4, -35.5), (12.0, -33.0), (5.0, -38.0)], 15.2, [K.row(1.0, 1.4, 2.6, 5.5, "pt"), K.row(8.5, 1.4, 2.6, 5.5, "pt")], roof=3.0, rcol=TI, **kw)
K.block([(42.8, -60.4), (59.0, -59.5), (57.5, -46.0), (42.8, -46.3)], 11.0, [K.row(0.0, 1.3, 2.2, 5.0), K.row(6.0, 1.3, 2.2, 5.0)], roof=2.4, rcol=TI, **kw)
# ── Chapels to the south ──────────────────────────────────────────────────────
K.block(K.rc(13.2, 29.0, 6.9, 17.6), 13.0, [K.row(4.0, 1.5, 4.4, 6.0, "pt")], roof=1.4, rcol=LD, rmat="lead", **kw)
K.block(K.rc(13.2, 36.0, 17.6, 40.0), 7.0, [K.row(1.0, 1.2, 2.4, 5.0, "pt")], roof=1.4, rcol=LD, rmat="lead", **kw)
K.block(K.octagon(18.1, 27.5, 6.8), 17.6, [K.row(10.6, 1.5, 4.8, 9.0, "pt", 0.3)], roof=2.6, rcol=LD, rmat="lead", **kw)
for p in K.octagon(18.1, 27.5, 6.9):
    A.pinnacle(M, p[0], p[1], 17.6, 0.45, 4.2, LT)
K.block(K.rc(36.0, 40.5, 4.4, 38.6), 4.8, [K.row(-4.0, 1.4, 2.8, 4.6, "round"), K.row(0.8, 1.2, 2.2, 4.6)], roof=1.2, rcol=LD, rmat="lead", **kw)
K.block([(40.5, 4.4), (50.4, 4.4), (50.0, 17.0), (46.8, 40.0), (40.5, 40.4)], -3.6, [], roof=0, **kw)
K.block(K.octagon(18.3, -13.6, 4.2), 15.0, [K.row(9.0, 1.2, 4.0, 9.0, "pt")], roof=2.0, rcol=LD, rmat="lead", **kw)
K.block(K.rc(13.0, 22.5, -24.0, -6.9), 10.0, [], roof=1.0, rcol=LD, rmat="lead", **kw)
# ── Chapels to the north: Santa Tecla and its neighbours ──────────────────────
K.block(K.rc(-33.2, -14.5, 20.4, 47.2), 16.4, [K.row(7.0, 1.8, 4.6, 8.0, "round", 0.3)], roof=4.0, rcol=TI, bands=(4.0,), **kw)
K.block(K.rc(-33.0, -13.6, 7.0, 20.4), 13.4, [K.row(7.0, 1.4, 3.4, 6.0, "round")], roof=2.8, rcol=TI, **kw)
K.block(K.rc(-34.8, -26.4, 47.2, 62.4), 11.0, [K.row(1.0, 1.1, 1.8, 3.6), K.row(5.6, 1.1, 1.8, 3.6)], roof=2.2, rcol=TI, **kw)
K.block(K.rc(-24.0, -13.6, -13.6, -6.9), 14.0, [K.row(8.0, 1.3, 3.4, 6.0, "pt")], roof=2.0, rcol=TI, **kw)
K.block(K.rc(-24.0, -13.6, -36.0, -13.6), 9.6, [K.row(3.5, 1.3, 3.4, 6.0, "pt")], roof=1.4, rcol=LD, rmat="lead", **kw)
A.prism(M, 1.7, 1.7, 8, 15.4, ST, 6, -18.0, -19.0)
K.hip_roof(K.octagon(-18.0, -19.0, 1.8, n=6), 15.4, 1.6, LD, "lead", 0.2)
# ── The stairs of the Sarmental ───────────────────────────────────────────────
for i in range(9):
    A.bx("losas", 29.0, 32.5 + i * 1.1, LOW, -5.0 - 0.36 * i, -6.0 - 0.0 * i, 4.2, K.PAVE, "XzZY")
A.save(Q, footprint=[(-36, 63), (-25.5, 63), (-25.5, 50.5), (-16.5, 50.5), (16.5, 50.5), (17, 41.5), (47.5, 41.5), (51, 17), (51, 3), (45, 3), (45, -7), (60.5, -7.8), (59.8, -60.5), (43, -61.5), (5, -64.2), (-9, -64), (-15, -58.5), (-16.8, -46), (-16.8, -37), (-25, -37), (-25, -8.5), (-33.5, -8.5), (-34.2, 20)])
