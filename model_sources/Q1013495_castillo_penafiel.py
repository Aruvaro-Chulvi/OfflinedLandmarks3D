"""
Castillo de Peñafiel (Q1013495) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The ship of stone over the vineyards of the Duero (15th century): two hundred metres of crenellated wall with round towers along a narrow
ridge, and the square keep with its eight turrets amidships.

Plan: OpenStreetMap way 34415137 and its walls. Heights: IGN lidar. Axes: +Z = south.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1013495"
K.meta(Q, "Castillo de Peñafiel", 41.5966667, -4.1143056, 180, "https://www.openstreetmap.org/way/34415137", [], 1460,
       [("OpenStreetMap way 34415137 and its walls (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/34415137"),
        ("Castillo de Peñafiel — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Pe%C3%B1afiel")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT = np.array((0.88, 0.83, 0.71)), np.array((0.93, 0.89, 0.79))
ROOF = np.array((0.55, 0.55, 0.54))
KW = dict(c=ST, mat="sillares")
EAST = [(-68.0, -72.5), (-57.0, -68.0), (-43.0, -60.5), (-30.0, -51.0), (-25.0, -47.5), (-19.5, -39.5), (-12.0, -41.5), (-2.0, -32.0), (3.0, -20.2), (-2.0, -15.5), (4.0, -8.5), (8.0, -0.5), (12.5, 3.0), (13.0, 7.2), (21.0, 18.0), (30.0, 29.5), (32.0, 34.0), (41.0, 45.0), (48.5, 54.5), (47.0, 62.5)]
WEST = [(47.0, 62.5), (39.0, 63.5), (30.0, 52.5), (19.0, 42.0), (18.5, 38.5), (9.0, 27.0), (0.5, 15.5), (-2.5, 11.0), (-9.7, -0.3), (-18.9, -8.8), (-25.1, -23.0), (-33.5, -35.0), (-37.2, -39.4), (-51.0, -51.2), (-61.0, -63.0), (-68.0, -72.5)]


def top(x, z):
    """The level of the walk: it follows the ridge, as the lidar shows."""
    return float(np.interp(z, [-73, -45, -25, 0, 30, 64], [3.6, 4.4, 5.2, 6.4, 7.0, 7.4]))


for P in (EAST, WEST):
    K.curtain(P, [top(*p) for p in P], th=2.0, merl=(1.0, 1.0, 0.7), step=8, slits=8.0, **KW)
    Lg = np.cumsum([0] + [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(P, P[1:])])
    for s in np.arange(9.0, Lg[-1] - 6, 10.5):                # the small round turrets, one every ten metres
        x, z = np.interp(s, Lg, [p[0] for p in P]), np.interp(s, Lg, [p[1] for p in P])
        if min(np.hypot(x - c[0], z - c[1]) for c in ((-67.5, -70.5), (-27.3, -48.5), (-37.0, -36.5), (12.0, 4.0), (-0.8, 13.5), (31.0, 30.5), (19.6, 41.5), (45.0, 60.5), (-16, -16), (-25, -22))) > 4.5:
            K.round_tower(x, z, 1.45, top(x, z) + 1.9, merl=(0.8, 0.7, 0.55), para=0.7, machi=0.25, seg=10, slits=0, y0=K.gy(x, z) - 3.0, **KW)
for x, z, r, d in ((-67.5, -70.5, 3.3, 3.0), (-27.3, -48.5, 3.3, 2.6), (-37.0, -36.5, 2.9, 2.2), (12.0, 4.0, 2.7, 3.2), (-0.8, 13.5, 2.6, 2.4), (31.0, 30.5, 2.7, 2.4), (19.6, 41.5, 2.5, 2.2), (45.0, 60.5, 4.3, 3.4)):
    K.round_tower(x, z, r, top(x, z) + d, merl=(0.95, 0.9, 0.7), para=0.9, machi=0.4, seg=16, slits=3, y0=K.gy(x, z) - 4.0, **KW)
# ── The keep ──────────────────────────────────────────────────────────────────
R = [(-24.9, -22.6), (-12.2, -32.0), (-4.0, -20.6), (-16.7, -11.0)]
TOPK = 23.0
K.tower(R, TOPK, merl=(1.0, 0.9, 0.7), para=1.0, machi=0.6, y0=-9.0, slits=0, bands=(-1.0, 12.5), **KW,
        wins=[(i, u, y, 1.1, 2.0, "round") for i in range(4) for u, y in ((0, 15.4), (0, 7.0))] + [(i, u, 9.6, 0.5, 1.4, "sq") for i in range(4) for u in (-4.0, 4.0)])
c = np.mean(R, 0)
Rs = [(a, b) for a, b, _ in A.sides(R)]
for p in [a for a, _ in Rs] + [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in Rs]:
    d = (np.array(p) - c) / np.hypot(*(np.array(p) - c))
    x, z = np.array(p) + d * 0.35
    A.prism("sillares", 0.25, 1.55, 13.6, 17.6, ST, 12, x, z)
    K.round_tower(x, z, 1.55, TOPK + 2.7, merl=(0.9, 0.7, 0.5), para=0.8, machi=0.28, seg=12, slits=0, y0=17.6, **KW)
# ── Inside: the two wards, the cross walls and the wine museum ────────────────
for a, b in (((-25.0, -23.0), (-33.0, -35.0)), ((-12.0, -32.2), (-19.5, -39.5)), ((-16.5, -10.9), (-9.9, -0.6)), ((-4.0, -20.6), (-2.0, -15.5))):
    K.curtain([a, b], h=7.0, th=1.4, merl=None, slits=0, **KW)
K.block([(1.5, 13.8), (11.0, 7.6), (19.6, 20.0), (29.4, 32.6), (38.6, 44.0), (45.4, 54.4), (39.0, 60.0), (30.8, 50.0), (20.8, 39.0), (10.6, 26.4)], 4.6, [], c=LT, mat="sillares", tc=LT, quoin=False, plinth=0, roof=1.0, rcol=ROOF, rmat="lead", over=0.1)
A.deck("grava", [(-64, -66), (-44, -57), (-28, -48), (-22, -38), (-13, -32.5), (-25, -23.5), (-35.5, -37.5), (-52, -49.5)], -3.4, np.array((0.80, 0.74, 0.62)))
A.deck("losas", [(-9.0, -0.8), (-4.2, -19.0), (2.6, -8.0), (11.0, 5.4), (1.6, 12.6)], -0.2, K.PAVE)
K.block([(3.0, -11.6), (5.0, -13.4), (7.4, -10.6), (5.4, -8.8)], 2.6, [K.row(0.2, 1.2, 1.6, 3.0)], c=LT, mat="sillares", tc=LT, quoin=False, plinth=0, roof=0.8)
# ── The lower wall round the foot ─────────────────────────────────────────────
K.curtain([(-64.2, -57.2), (-45.7, -39.3), (-30, -16.5), (-17, 3.4), (-2.4, 24.8), (16, 46), (37.2, 69.0), (51.0, 68.5), (55.4, 55.8), (49.9, 46.1), (38, 31), (24.5, 14.0), (25.0, 4.5), (19.6, 0.4), (8.5, -12.5), (9.6, -17.3), (0, -37.0), (-22.5, -59.5)], h=2.9, th=0.9, merl=None, slits=0, step=8, walk=0.5, **KW)
A.save(Q)
