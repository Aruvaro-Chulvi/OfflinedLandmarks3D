"""
Castillo ducal de Arcos de la Frontera (Q2503255) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The castle of the Dukes of Arcos on the edge of the cliff over the Guadalete: four wings of the 15th century round a garden court, with
merlons along their flat tops and towers on the corners.

Plan: OpenStreetMap way 481451963. Heights: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2503255"
K.meta(Q, "Castillo de Arcos de la Frontera", 36.74820339, -5.80729246, 180, "https://www.openstreetmap.org/way/481451963", [], 1450,
       [("OpenStreetMap way 481451963 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/481451963"),
        ("Castillo de Arcos de la Frontera — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Arcos_(Arcos_de_la_Frontera)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The castle is private and its court is not open: its garden is read from the orthophoto.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, PA, TI = np.array((0.76, 0.66, 0.50)), np.array((0.83, 0.75, 0.60)), np.array((0.60, 0.42, 0.32))
M = "sillares"
MER = (1.2, 1.2, 0.9)
YC = 11.5
w = lambda sides, us, y, k="round": [(s, u, y, 0.9, 1.6, k) for s in sides for u in us]
# the court
CO = [(-20, -24), (-4, -26), (6, -20), (30, 0), (26, 12), (18, 29), (-12, 6), (-22, -6)]
A.deck("losas", CO, YC, K.PAVE)
# south-west wing over the cliff, south-east wing, north-east wing, north-west wing
K.tower([(-15.4, 11.3), (-10.2, 3.6), (19.6, 24.2), (17.5, 32.8)], 22.6, ST, M, merl=MER, wins=[(0, 0, 16, 0.9, 1.6, "round")] + w((2, 3), (), 18), slits=0)
K.tower([(18.6, 23.4), (30.5, 5.0), (37.5, 11.0), (27.2, 27.4)], 18.6, ST, M, merl=MER, wins=w((0, 2), (-4, 4), 14))
K.tower([(1.0, -23.5), (5.9, -20.8), (31.4, -0.1), (27.8, 6.0), (0.0, -16.0)], 16.4, ST, M, merl=None, roof=2.4, rcol=TI, rmat="teja", wins=w((3,), (-8, -3, 2, 7), 12.4))
K.tower([(-31.8, -7.3), (-34.2, -14.5), (-30.8, -23.5), (-20.0, -26.5), (-17.5, -22.0), (-23.0, -10.0), (-15.0, 0.5), (-15.4, 8.8)], 20.6, ST, M, merl=MER, wins=w((7,), (-6, 0, 6), 15))
K.tower([(-16.5, -14.5), (-3.0, -22.0), (0.5, -16.0), (-13.5, -8.0)], 15.6, ST, M, y0=YC - 2, merl=None, roof=2.4, rcol=TI, rmat="teja", wins=w((1, 2), (-3, 3), 12.4))
K.tower([(-22.0, -7.0), (-15.0, -12.0), (-7.0, -2.0), (-13.5, 2.5)], 18.0, ST, M, y0=YC - 2, merl=None, roof=2.0, rcol=TI, rmat="teja")
# the towers
for c, h, a, top in (((-28.6, -26.6), 3.0, 20, 18.0), ((4.9, -25.6), 3.1, 30, 17.5), ((-17.0, 7.0), 3.9, -36, 25.5), ((0.4, 24.0), 2.2, -33, 24.4), ((20.4, 29.2), 4.2, -31, 26.5), ((34.2, 4.6), 4.2, 40, 21.5), ((-31.5, -12), 3.4, 12, 24.0)):
    K.tower(K.turned(c[0], c[1], h, h, a), top, PA * 0.97, M, machi=0.35 if top > 24 else 0, merl=MER, wins=[(s, 0, top - 5.5, 0.9, 1.7, "round") for s in range(4)])
# the outer wall to the north, over the lanes
K.curtain([(-28.4, -30.4), (-20.3, -28.0), (-11.2, -30.4), (-2.5, -27.5), (1.4, -24.8)], top=[14, 14, 13.6, 14, 15], th=1.2, c=ST, mat=M, merl=MER, walk=0)
K.curtain([(7.8, -22.5), (16.6, -12.6), (23.0, -10.4), (31.4, -1.6)], top=9.5, th=1.0, c=ST, mat=M, merl=MER, walk=0)
K.curtain([(-15.2, 12.6), (-4, 21.0), (2, 27.0), (17, 35.6)], top=12.0, th=1.2, c=ST * 0.95, mat="mamposteria", merl=None, walk=0)
with A.side((28.4, 10.8), (19.4, 24.8)):
    pass
for x, z, r, h in ((4, -6, 3.0, 5.5), (11, 4, 3.0, 5.5), (-5, 1, 2.6, 4.5), (18, 7, 2.8, 5.0), (12, 14, 2.6, 4.5), (1, 6, 2.2, 4.0)):
    A.leafy(x, z, YC, h, r, (0.24, 0.33, 0.17), seed=int(x + 40), n=12)
A.save(Q, footprint=[(35.3, 13.9), (27.5, 27.4), (20.0, 36.4), (3.2, 28.9), (-16.4, 13.3), (-33, -7), (-35.5, -14.5), (-33, -30), (-20, -30), (-11, -31.5), (-2, -29), (7, -30), (17, -14), (31.4, -2.5), (40, 0), (38, 9)])
