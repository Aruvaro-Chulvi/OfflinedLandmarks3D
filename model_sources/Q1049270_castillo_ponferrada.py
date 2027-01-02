"""
Castillo de Ponferrada (Q1049270) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The castle of the Templars over the Sil, 12th to 15th century: the gate between two round towers, the great double wall to the town, the palaces
with their slate roofs, the old castle with its keep to the north and the wide ward above the river.

Plan: OpenStreetMap ways 47131623, 617258100, 85332873 and the named towers. Heights: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1049270"
K.meta(Q, "Castillo de Ponferrada", 42.5441667, -6.5936111, 180, "https://www.openstreetmap.org/way/47131623", [], 1282,
       [("OpenStreetMap ways 47131623, 617258100 and 85332873 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/47131623"),
        ("Castillo de Ponferrada — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Ponferrada")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The new palace, rebuilt as a library, follows the orthophoto.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, SL = np.array((0.66, 0.58, 0.47)), np.array((0.77, 0.69, 0.57)), np.array((0.36, 0.40, 0.45))
M, MER = "mamposteria", (1.2, 1.3, 0.9)


def wall(P, top=None, h=None, th=1.8, merl=MER, walk=0.9, **k):
    K.curtain(P, top=top, h=h, th=th, c=ST, mat=M, merl=merl, walk=walk, step=12, **k)


def tw(R, h, **k):
    K.tower(R, max(K.gy(*p) for p in R) + h, LT, M, merl=MER, **k)


# ── West and north walls over the river ───────────────────────────────────────
wall([(-71.0, 51.2), (-46, 20), (-21, -11), (11.1, -50.2), (18.9, -49.6)], h=5.0)
for x, z, a in ((-50, 25, 51), (-29, -1, 51), (-5, -30.5, 51)):
    R = K.turned(x, z, 3.0, 2.0, a)
    tw(R, 5.8)
# ── The tower of Moclín ───────────────────────────────────────────────────────
MO = [(-68.3, 47.8), (-59.1, 57.2), (-65.4, 63.5), (-76.0, 59.5), (-75.5, 51.0)]
K.tower(MO, K.gy(-66, 54) + 8.5, LT, M, merl=None, para=0.1, roof=3.2, rcol=SL, rmat="slate", wins=[(0, 0, K.gy(-66, 54) + 4.5, 0.9, 1.6, "round"), (1, 0, K.gy(-66, 54) + 4.5, 0.9, 1.6, "round")])
# ── South walls and the gate ──────────────────────────────────────────────────
wall([(-71.0, 62.0), (-53.3, 82.4), (-42, 89.5), (-31.6, 94.3)], h=6.5)
wall([(-61, 59), (-45, 76), (-36, 80)], h=6.0, th=1.4, walk=0)
wall([(-36, 80), (-29, 78)], h=7.0, th=1.4, walk=0)
for x, z in ((-41.0, 83.0), (-33.5, 79.5)):
    K.round_tower(x, z, 2.2, K.gy(x, z) + 10.5, LT, M, merl=MER)
for x, z in ((-28.2, 100.0), (-16.6, 99.6)):                  # the two round towers of the entrance
    g = K.gy(x, z)
    K.round_tower(x, z, 3.1, g + 12.5, LT, M, merl=MER, machi=0.3, bands=(g + 6.5,), seg=18)
with A.side((-25.6, 101.0), (-19.3, 101.0)):
    g = K.gy(-22.4, 102)
    o = A.op(0, 3.6, g + 0.1, g + 6.4, 1.8)
    for w0 in (0.0,):
        A.wall(M, -3.4, 3.4, g - 2, g + 11.0, LT, w0, [(0, 3.6, g - 1.99, g + 6.4, 1.8)])
    A.recess(M, (0, 3.6, g - 1.99, g + 6.4, 1.8), 2.6, ST, K.DARK, pmat="stone")
    A.band("dovelas", o, 0.6, LT * 1.05, 0.12)
    A.band("dovelas", A.op(0, 5.6, g + 6.6, g + 9.6, 2.8), 0.5, LT * 1.05, 0.2)
    A.flat("arenisca", [(-0.7, g + 7.2), (0.7, g + 7.2), (0.7, g + 8.6), (-0.7, g + 8.6)], LT * 1.1, 0.12)
    A.merlons(M, -3.4, 3.4, g + 11.0, 1.2, 1.1, 0.8, 0.5, LT)
A.deck("losas", K.rc(-25.8, -19.0, 97.0, 101.0), K.gy(-22.4, 102) + 10.9, K.PAVE)
wall([(-31.6, 94.3), (-30.5, 97.5)], h=7.0)
wall([(-14.0, 100.5), (-3.0, 103.0)], h=7.0)
# the wooden bridge over the ditch
yb = K.gy(-22.4, 103) + 0.4
A.bx("madera", -24.2, -20.6, yb - 0.35, yb, 101.5, 113.0, (0.58, 0.51, 0.42), "xXzZY")
for s in (-24.1, -20.7):
    A.bx("madera", s - 0.06, s + 0.06, yb + 0.9, yb + 1.05, 101.5, 113.0, (0.58, 0.51, 0.42))
    for z in np.arange(102, 113, 2.2):
        A.bx("madera", s - 0.07, s + 0.07, yb - 6, yb + 1.0, z - 0.07, z + 0.07, (0.58, 0.51, 0.42), "xXzZ")
# ── Tower of Cabrera and the double wall to the town ──────────────────────────
CA = [(4.9, 89.6), (7.0, 101.9), (-1.4, 103.3), (-3.3, 91.2)]
K.tower(CA, 4.2, LT, M, merl=None, para=0.1, roof=3.0, rcol=SL, rmat="slate", wins=[(s, 0, 0.4, 1.0, 1.8, "round") for s in range(4)] + [(1, 0, -5, 0.8, 1.5, "round")])
IN = [(6.0, 92.0), (17.5, 77.0), (30.0, 62.0), (42.0, 47.0), (53.0, 34.0), (56.5, 26.0), (59.0, 6.0), (59.0, -8.0)]
OU = [(8.0, 97.5), (21.0, 81.0), (34.0, 65.5), (46.0, 51.0), (54.9, 38.3)]
wall(IN, h=8.0)
wall(OU, h=6.5, merl=(1.1, 1.2, 1.0), walk=0)
wall([(60.3, 28.8), (62.9, 10.0), (62.9, -4.2)], h=6.0, merl=(1.1, 1.2, 1.0), walk=0)
wall([(-17.0, 111.2), (2.2, 113.8), (13.9, 112.0), (62.4, 52.3), (72.1, 44.8), (76.0, 27.7), (61.0, 23.0)], h=1.4, th=0.8, merl=None, walk=0)
K.round_tower(58.3, 36.0, 4.6, K.gy(56, 34) + 12.0, LT, M, merl=MER, machi=0.4, bands=(K.gy(56, 34) + 7.5,))
tw(K.rc(60.0, 67.4, -11.5, -4.4), 8.0)
# ── The new palace round its court ────────────────────────────────────────────
W2 = [K.row(2.2, 1.1, 1.8, 4.2), K.row(6.4, 1.2, 2.0, 4.2)]
kw = dict(c=LT, mat=M, tc=LT * 1.08, rcol=SL, rmat="slate", quoin=True)
K.block([(-29.9, 77.8), (-27.0, 70.7), (-4.7, 35.1), (-0.5, 37.6), (18.3, 49.0), (13.5, 56.5), (-5.5, 45.0), (-19.5, 68.5), (4.5, 78.0), (1.5, 88.5)], 8.8, W2, roof=2.4, **kw)
K.block([(-5.5, 45.0), (13.5, 56.5), (22.5, 62.0), (17.9, 71.5), (-2.6, 59.0), (-10.0, 53.0)], 8.8, W2, roof=2.0, **kw)
K.block([(18.0, 62.0), (34.8, 33.4), (41.7, 38.8), (23.0, 67.0)], 10.0, W2, roof=3.0, **kw)
A.deck("suelo", [(-2.6, 59.0), (17.9, 71.5), (8.5, 80.0), (-10.6, 71.3)], 0.6, (0.44, 0.52, 0.36))
# ── The old castle to the north ───────────────────────────────────────────────
wall([(21.0, -49.0), (25.8, -49.6), (34, -35), (41.4, -20.7)], top=[6.5, 6.5, 6.5, 8.5])
wall([(59.0, -12.5), (58.8, -30), (58.5, -47.0), (53.5, -58.5)], top=[5.5, 5.5, 6.5, 8])
wall([(48.0, -69.0), (34, -63), (23.0, -57.0)], top=[7, 6.5, 6.5])
K.block([(27.5, -54.0), (47.0, -62.5), (51.5, -52.0), (44.5, -34.0), (36.0, -34.5)], 4.6, [], roof=0, c=ST, mat=M, tc=LT, quoin=False, plinth=0)
SQ = [(40.6, -21.5), (52.5, -20.0), (52.0, -7.0), (39.8, -8.3)]
K.tower(SQ, 12.0, LT, M, merl=MER, wins=[(s, 0, y, 1.0, 1.9, "round") for s in range(4) for y in (4.5, 8.4)], bands=(7.6,))
K.round_tower(52.0, -64.3, 5.4, 12.5, LT, M, merl=MER, machi=0.4, bands=(4.0,))                       # the keep
K.round_tower(21.6, -53.3, 4.2, 9.0, LT, M, merl=MER, machi=0.3, bands=(4.0,))
for x, z in ((41.4, -20.7), (59.0, -47.0), (59.0, -12.5)):
    K.round_tower(x, z, 2.4, 10.5 if z > -30 else 8.5, LT, M, merl=MER)
A.save(Q, footprint=[(-73, 48), (-20, -16), (10, -54), (18, -58), (33, -67), (47, -73), (59, -68), (57, -58), (63, -47), (64, -14), (69, -13), (69, -3), (65, 0), (64, 30), (64, 42), (57, 43), (26, 82), (10, 105), (-2, 105), (-15, 104), (-16, 114), (-28, 114), (-30, 104), (-34, 96), (-55, 85), (-79, 60)])
