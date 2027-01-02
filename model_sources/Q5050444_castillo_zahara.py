"""
Castillo de Zahara de la Sierra (Q5050444) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The keep of the Nasrid fortress whose loss in 1481 set off the war of Granada, alone on its crag over the white town and the reservoir,
with what is left of its walls.

Plan: OpenStreetMap way 117208253 and the IGN orthophoto. Heights and rock: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q5050444"
K.meta(Q, "Castillo de Zahara de la Sierra", 36.840055, -5.389354, 180, "https://www.openstreetmap.org/way/117208253", [], 1300,
       [("OpenStreetMap way 117208253 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/117208253"),
        ("Castillo de Zahara de la Sierra — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Zahara_de_la_Sierra")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The rock comes from the lidar surface. Uncertain: the height of the keep and the course of the ruined walls.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
S = K.surface(Q)
ST, PA = np.array((0.74, 0.65, 0.52)), np.array((0.82, 0.74, 0.61))
GR, RO = np.array((0.36, 0.40, 0.24)), np.array((0.64, 0.60, 0.53))
M = "mamposteria"


def colour(u, p):
    t = np.clip((u - 0.6) / 0.2, 0, 1)
    return RO * (1 - t) + GR * t


K.rock(S, [(-88, -24), (-72, -42), (-50, -50), (-34, -46), (-30, -30), (-40, -14), (-44, 0), (-40, 16), (-44, 40), (-52, 70), (-70, 78), (-88, 76)], 4.5, colour, over=0.4, jit=0.22)
# the keep: two offset bodies, rounded corners of dressed stone, a flat roof with its parapet
KP = [(-2.9, -11.8), (7.3, -6.7), (4.3, -0.8), (7.8, 0.9), (2.1, 12.2), (-7.2, 7.6), (-3.6, 0.3), (-7.9, -1.9)]
K.tower(KP, 15.5, PA, M, merl=None, para=1.1, quoin=PA * 1.08, bands=(8.2,),
        wins=[(0, 0, 10.2, 0.9, 1.8, "round"), (1, 0, 10.2, 0.9, 1.8, "round"), (3, -2.5, 10.2, 0.9, 1.8, "round"), (3, 2.5, 4.2, 0.7, 1.5, "round"), (4, 0, 10.2, 1.0, 1.9, "round"), (5, 0, 10.2, 0.9, 1.8, "round"), (7, 0, 10.2, 0.9, 1.8, "round")])
with A.side(KP[5], KP[4]) if A.ring_area(KP) < 0 else A.side(KP[4], KP[5]):
    K.door(0, 1.3, 2.4, PA, y=max(K.gy(-2, 10), 0) + 0.3, kind="round")
# the cistern at its north foot
K.block([(3.0, -23.5), (10.0, -20.5), (9.0, -12.0), (4.0, -14.5)], K.gy(7, -18) + 1.4, [], ST, M, PA, roof=0, rcol=K.GLASS, rmat="glass", plinth=0, quoin=False)
# what is left of the enclosure
W = dict(th=1.0, c=ST, mat=M, merl=None, walk=0, step=5)
K.curtain([(-24, -49), (-34, -34), (-45.0, -15.1), (-41.6, -7.0), (-45.3, 3.4), (-50, 8.5)], h=2.6, worn=0.8, **W)
K.curtain([(-50, 8.5), (-62, 14), (-61, 20), (-50, 25)], h=1.6, worn=0.5, **W)
K.curtain([(10, 14), (5, 27), (-4, 31), (-8, 18)], h=2.0, worn=0.7, **W)
K.curtain([(26, -28), (28, -8), (27.5, 10), (25, 26)], h=1.8, worn=0.6, **W)
K.curtain([(9.5, 57), (14.5, 46), (18, 47.5), (13, 58.5)], h=2.6, worn=0.9, closed=True, **W)
K.tower(K.turned(28, -30, 2.8, 2.8, 30), K.gy(28, -30) + 5.5, ST, M, merl=None, para=0.6)
A.save(Q, footprint=[(-3, -25), (10, -25), (12, -8), (9, 3), (3, 14), (-9, 9), (-9, -3), (-5, -13)])
