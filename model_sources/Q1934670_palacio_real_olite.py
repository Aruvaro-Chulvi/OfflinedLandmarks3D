"""
Palacio Real de Olite (Q1934670) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The palace of the kings of Navarre, enlarged by Charles III from 1402 and rebuilt by José and Javier Yárnoz from 1937. What is
modelled: the great block and its keep, the towers (Tres Coronas, Cuatro Vientos, Atalaya and the round ones with slate cones), the
walls and their gardens, the church of Santa María and the Old Palace.

Plan: drawn on the IGN orthophoto and the lidar surface, corrected for the lean of the towers. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1934670"
K.meta(Q, "Palacio Real de Olite", 42.481731, -1.649563, 180, "IGN orthophoto (centre of the south front)",
       [], 1420,
       [("Palacio Real de Olite — Wikipedia (es)", "https://es.wikipedia.org/wiki/Palacio_Real_de_Olite")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The medieval palace is in the public domain; the towers follow the restoration that José and Javier Yárnoz began in 1937. Uncertain: the smaller walls and windows.",
       keep=True, ground_at=[0, 24])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST = np.array((0.78, 0.69, 0.54))
PA = np.array((0.84, 0.77, 0.63))
SL = np.array((0.36, 0.40, 0.45))
TL = np.array((0.72, 0.60, 0.47))
M = "sillares"
ANG = -38.0
t = K.turned
MER = (1.1, 0.95, 0.65)


def cone(x, z, r, y1, h, **k):
    K.round_tower(x, z, r, y1, ST, M, machi=0.35, roof=h, rcol=SL, seg=18, slits=3, **k)
    A.limb("hierro", (x, y1 + h - 0.1, z), (x, y1 + h + 1.3, z), 0.06, 0.03, K.IRON)


# ── The great block and the keep ──────────────────────────────────────────────
W2 = [(s, u, y, 1.2, 2.3, "pt") for s in range(4) for u in (-6.0, -2.0, 2.0, 6.0) for y in (4.0, 11.5)]
K.tower(t(13.0, -6.0, 11.0, 8.2, ANG), 18.0, ST, M, merl=MER, machi=0.4, wins=W2, bands=(9.5,))
KEEP = t(23.2, -2.6, 4.6, 4.2, ANG)
K.tower(KEEP, 26.0, ST * 1.03, M, merl=MER, machi=0.4, wins=[(s, u, y, 0.9, 1.9, "pt") for s in range(4) for u in (-1.5, 1.5) for y in (13, 20)])
for x, z in KEEP:
    A.lat(M, [(0.1, 21.0), (1.15, 23.6), (1.15, 29.0)], ST, 10, x, z)
    K.round_tower(x, z, 1.15, 29.0, ST, M, y0=28.9, seg=10, slits=0, merl=(0.7, 0.45, 0.35), para=0.5)
# the gallery of the king round its hanging garden
GA = t(27.0, 7.5, 6.0, 5.6, ANG)
GI = t(27.0, 7.5, 3.6, 3.4, ANG)
for a, b, L in A.sides(GA):
    with A.side(a, b):
        g = K.low(a, b)
        al = [A.op(round(u, 3), 1.15, 8.6, 12.0, 0.95) for u in np.linspace(-L / 2 + 1.3, L / 2 - 1.3, 6)]
        A.wall(M, -L / 2, L / 2, g, 13.6, PA, 0, al)
        for o in al:
            A.window("arenisca", o, 0.4, PA, K.DARK * 1.6, lights=2, t=0.12, n=3)
        A.cornice("arenisca", -L / 2, L / 2, 13.2, 0.4, 0.3, PA)
for (a, b, L), (c, d, _) in zip(A.sides(GA), A.sides(GI)):
    A.add("teja", [(a[0], 13.6, a[1]), (b[0], 13.6, b[1]), (d[0], 14.6, d[1]), (c[0], 14.6, c[1])], TL, (0, 1, 0))
    with A.side(d, c):
        A.rect("arenisca", -_ / 2, _ / 2, 7.0, 14.6, PA, 0)
A.deck("jardin", GI, 7.2, (0.33, 0.44, 0.24))

# ── The towers ────────────────────────────────────────────────────────────────
x, z = 9.3, -22.5                                             # Tres Coronas: three octagons, one on another
g = K.gy(x, z) - 2
for r, y0, y1 in ((4.1, g, 10.0), (3.1, 10.0, 14.0), (2.1, 14.0, 17.6)):
    R = K.octagon(x, z, r)
    K.tower(R, y1, ST, M, y0=y0, machi=0.4, merl=(0.9, 0.6, 0.4), para=0.7, slits=4.5 if r > 4 else 0, wins=[(s, 0, y1 - 2.9, 0.6, 1.4, "pt") for s in range(8)] if r < 4 else ())
K.curtain([(12.0, -20.0), (9.0, -17.0)], top=9.5, th=2.2, c=ST, mat=M, merl=None, walk=0)
K.tower(t(35.5, -7.0, 3.4, 3.2, ANG), 14.8, ST, M, machi=0.45, merl=MER, slits=0, wins=[(s, 0, y, 1.1, 2.2, "pt") for s in range(4) for y in (2.5, 9.5)])
K.tower(t(39.8, 10.0, 3.6, 3.4, ANG), 14.2, ST * 1.02, M, machi=0.45, merl=MER, wins=[(s, 0, y, 1.1, 2.2, "pt") for s in range(4) for y in (2.5, 9.0)])
K.tower([(27.5, -9.5), (34.0, -12.5), (41.8, -5.5), (37.0, 1.5), (31.5, 2.5)], 11.2, ST * 0.98, M, merl=MER, wins=[(1, u, 4.5, 1.2, 2.4, "pt") for u in (-2.5, 2.5)] + [(2, 0, 4.5, 1.2, 2.4, "pt")])
K.curtain([(42.0, -5.0), (41.5, 7.0)][::-1], top=5.0, th=1.4, c=ST, mat=M, merl=MER)
cone(18.6, 7.6, 2.9, 17.0, 6.5)
cone(29.3, 0.8, 1.9, 18.6, 4.6)
cone(0.9, 17.8, 2.9, 4.2, 6.8)
cone(-23.4, 17.6, 2.7, 2.2, 6.0)
cone(25.4, 17.6, 2.8, 4.6, 6.4)
cone(-8.0, 10.0, 2.4, 3.6, 0.01) if False else K.round_tower(-8.0, 9.6, 2.6, 4.6, ST, M, merl=(0.9, 0.8, 0.6), seg=16)

# ── Walls, galleries and gardens ──────────────────────────────────────────────
F = [(-23.4, 17.6), (-9.0, 11.5), (0.9, 17.8), (17.0, 10.8), (25.4, 17.6), (36.5, 10.5)]
K.curtain(F, top=[3.4, 4.2, 4.2, 4.6, 4.6, 5.0], th=1.5, c=ST, mat=M, merl=MER, slits=6, step=30)
K.tower([(-10.0, -21.5), (7.5, -19.5), (5.5, -11.5), (0.5, -7.5), (-1.5, -15.5), (-11.0, -17.5)], 10.8, ST * 0.97, M, roof=2.0, rcol=TL,
        wins=[(0, u, 6.5, 1.1, 2.2, "pt") for u in (-6, -3, 0, 3, 6)])
K.curtain([(-4.5, 9.5), (-6.5, 3.5), (0.5, -7.0)][::-1], top=4.2, th=1.3, c=ST, mat=M, merl=MER)
A.deck("jardin", [(-5.5, 3.6), (1.0, -5.0), (9.5, 2.0), (17.0, 9.6), (0.9, 16.5), (-6.5, 11.9)], K.gy(2, 5) + 0.35, (0.30, 0.41, 0.23))
A.deck("empedrado", [(-23.0, 16.2), (-9.0, 10.2), (-5.5, 3.6), (-1.0, -4.5), (-3, -12.5), (-12.0, -7.0), (-20, 4)], K.gy(-10, 2) + 0.2, K.PAVE)
K.curtain([(-11.5, -19.5), (-33.5, -32.5)], top=[3.0, 3.4], th=1.2, c=ST, mat=M, merl=MER, step=40, slits=5)

# ── Santa María la Real ───────────────────────────────────────────────────────
NAVE = [(-43.0, -15.2), (-13.5, -15.6), (-9.8, -11.0), (-13.5, -5.8), (-18.5, -1.0), (-43.0, 0.4)]
K.block(NAVE, 11.0, [], PA, M, PA, "arenisca", roof=2.6, rcol=TL, plinth=0, corn=0.4)
for a, b, L in list(A.sides(NAVE)):
    if L > 20:
        with A.side(a, b):
            for i in range(6):
                u = -L / 2 + L * i / 5
                A.buttress(M, np.clip(u, -L / 2 + 0.5, L / 2 - 0.5), 0.55, [(1.1, -3, 6.5), (0.6, 6.5, 9.8)], PA)
                if i < 5:
                    o = A.op(round(u + L / 10, 3), 1.5, 4.5, 9.3, 1.1)
                    A.flat("glass", A.shape(o), K.GLASS, 0.05)
                    A.band("arenisca", o, 0.28, PA * 1.05, 0.1, foot=True)
with A.side(NAVE[5], NAVE[0]):
    A.ring("arenisca", 0, 7.2, 1.9, 2.4, PA * 1.05, 0.12)
    A.rose("arenisca", 0, 7.2, 1.9, PA, K.GLASS, 0.06, petals=10)
    for d in (0, 0.45, 0.9):
        A.band("arenisca", A.op(0, 2.4 + 2 * d, -0.8, 3.0 + d, 1.9 + d * 0.6), 0.4, PA * (1.06 - d * 0.06), 0.16 + 0.05 * d)
    A.flat("madera", A.shape(A.op(0, 2.4, -0.8, 3.0, 1.9)), K.WOOD, 0.08)
TW = K.rc(-27.6, -19.6, -1.4, 6.2)
K.tower(TW, 21.5, PA, M, merl=None, para=1.3, bands=(8, 14.3, 21.4), wins=[(s, u, 15.2, 1.3, 3.2, "pt") for s in range(4) for u in (-1.5, 1.5)] + [(s, 0, 9.5, 1.3, 3.2, "pt") for s in range(4)])
for x, z in TW:
    A.pinnacle("arenisca", x + (0.5 if x < -23 else -0.5), z + (0.5 if z < 2 else -0.5), 22.4, 0.5, 2.6, PA)

# ── The Old Palace ────────────────────────────────────────────────────────────
OP = [(-61.0, -65.0), (-37.5, -38.5), (-53.5, -19.5), (-76.0, -49.0)]
K.block(OP, 9.6, [K.row(1.6, 1.0, 1.9, 4.2, "round"), K.row(5.8, 1.1, 2.0, 4.2, "pt")], ST, M, PA, roof=0, plinth=0, holes=[[(-61.5, -52.5), (-50.5, -40.5), (-56.5, -33.5), (-67.0, -46.0)]])
K.crown(OP, 9.6, ST, M, MER, 0.8, floor=None)
for a, b, L in A.sides(OP):
    with A.side(a, b):
        A.rect(M, -L / 2, L / 2, 9.55, 10.4, ST)
K.tower(t(-37.5, -35.5, 3.9, 3.9, -48), 16.2, ST, M, machi=0.4, merl=MER, slits=5)
K.tower(t(-52.0, -25.0, 4.2, 4.0, -50), 16.6, ST, M, machi=0.4, merl=MER, slits=5)
K.tower(t(-60.0, -62.5, 3.0, 3.0, -48), 12.4, ST, M, merl=MER, slits=5)
A.save(Q, footprint=[(-62, -67), (-36, -38), (-11, -24), (10, -28), (43, -13), (45, 12), (26, 21), (1, 21.5), (-24, 21), (-44, 1), (-54, -18), (-78, -49)])
