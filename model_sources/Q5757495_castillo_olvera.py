"""
Castillo de Olvera (Q5757495) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Nasrid castle on the highest crag of the white town, part of the line of forts of Granada's frontier: the narrow enclosure that follows
the rock and the keep.

Plan: OpenStreetMap way 255816129. Heights and rock: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q5757495"
K.meta(Q, "Castillo de Olvera", 36.93576812, -5.26735689, 180, "https://www.openstreetmap.org/way/255816129", [], 1300,
       [("OpenStreetMap ways 255816129 and 782814830 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/255816129"),
        ("Castillo de Olvera — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Olvera")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The rock comes from the lidar surface.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
S = K.surface(Q)
ST, PA = np.array((0.72, 0.62, 0.48)), np.array((0.80, 0.71, 0.56))
GR, RO = np.array((0.42, 0.44, 0.27)), np.array((0.66, 0.60, 0.50))
M = "mamposteria"
RING = [(8.5, 19.3), (16.9, 15.3), (18.0, -0.9), (20.9, -6.9), (22.8, -6.7), (23.7, -8.5), (23.4, -10.5), (21.7, -11.0), (29.5, -31.5), (31.7, -32.9), (35.9, -31.8), (39.4, -38.0), (38.8, -39.8), (33.1, -42.2), (30.3, -41.4),
        (23.5, -29.0), (18.6, -24.3), (12.0, -22.6), (8.1, -17.2), (4.3, -18.3), (6.5, -13.6), (2.9, -7.8), (-3.6, -2.3), (-12.0, 11), (-8.0, 20), (0, 22)]


def colour(u, p):
    t = np.clip((u - 0.66) / 0.2, 0, 1)
    return RO * (1 - t) + GR * t


K.rock(S, [(20, -54), (45, -56), (47, -14), (43, 14), (34, 32), (10, 33), (-8, 29), (-17, 17), (-14, 4), (-4, -6), (1, -12), (2, -24), (14, -28), (22, -36)], 4.0, colour,
       cap=lambda x, z: 20.3 if K.inside(RING, x, z) else 23.5, over=0.6, jit=0.2)
TOP = [25.5, 27.2, 27.2, 27.2, 27.4, 27.4, 27.4, 27, 26.5, 26.5, 26.5, 26.5, 26.5, 26.5, 26, 24.5, 24, 23.5, 22.5, 22.5, 22.5, 23, 23.5, 24, 24.5, 25]
K.curtain(RING, top=TOP, th=1.1, c=ST, mat=M, merl=None, closed=False, walk=0, yin=20.5, worn=0.5)
K.curtain([RING[-1], RING[0]], top=[25, 25.5], th=1.1, c=ST, mat=M, merl=None, walk=0, yin=20.5)
K.curtain(RING[8:16], top=27.6, th=0.9, c=ST, mat=M, merl=(1.0, 0.9, 0.7), walk=0, yin=24)
A.deck("losas", RING, 21.5, K.PAVE * 0.92)
A.deck("losas", [(21.7, -11.0), (29.5, -31.5), (35.9, -31.8), (39, -38.5), (33.1, -42.2), (30.3, -41.4), (23.5, -29.0), (17.5, -12)], 25.0, K.PAVE * 0.92)
# inner walls and cisterns
K.curtain([(18, -1), (11, -2), (10, -12), (6, -14)], top=24.5, th=0.8, c=ST, mat=M, merl=None, walk=0, yin=21, worn=0.4)
K.tower([(11.5, 9.5), (17, 8.5), (16.8, 15), (9.2, 18.5)], 28.5, ST, M, y0=18, merl=None)
# the keep, with its rounded corners
KP = [(-1.5, -1.1), (10.7, 1.8), (9.0, 9.0), (-3.2, 6.1)]
c0 = np.mean(KP, 0)
R = []
for i in range(4):
    p, a, b = np.array(KP[i]), np.array(KP[i - 1]), np.array(KP[(i + 1) % 4])
    u, v = (a - p) / np.hypot(*(a - p)), (b - p) / np.hypot(*(b - p))
    R += [tuple(p + u * 1.7), tuple(p + (u + v) * 0.5), tuple(p + v * 1.7)]
K.tower(R, 37.0, PA, M, y0=10, merl=(1.1, 1.0, 0.8), para=0.3, bands=(25.0,),
        wins=[(s, u, y, 0.7, 1.5, "round") for s, L in ((2, 1), (8, 1)) for u in (-2.6, 2.6) for y in (27.5, 32.5)] + [(5, 0, 29, 0.7, 1.5, "round"), (11, 0, 29, 0.7, 1.5, "round")])
A.limb("hierro", (3.7, 37, 4), (3.7, 42.5, 4), 0.06, 0.04, K.IRON)
# the stair up from the town
P = [(-9, 27), (-3, 27.5), (1, 25), (6, 21)]
A.save(Q, footprint=[(20, -50), (40, -52), (43, -14), (38, 12), (30, 28), (10, 30), (-8, 26), (-15, 15), (-12, 4), (1, -10), (2, -20), (13, -26), (22, -34)])
