"""
Castillo de Butrón (Q5002745), Gatika — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The storybook castle that the Marquis of Cubas raised in 1878 over the tower of the Butrón family. What is modelled: the tall block
with its bartizans and the slender turrets, the four drum towers, the wings and walls between them and the bridge.

Plan: OpenStreetMap way 42253870 and its parts. Heights: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q5002745"
K.meta(Q, "Castillo de Butrón", 43.37168, -2.91445, 180, "https://www.openstreetmap.org/way/42253870",
       [("Francisco de Cubas", 1899)], 1878,
       [("OpenStreetMap way 42253870 and its building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/42253870"),
        ("Castillo de Butrón — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Butrón")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the windows and the exact place of the smallest turrets.",
       keep=True, ground_at=[30, 12])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST = np.array((0.67, 0.61, 0.51))
PA = np.array((0.80, 0.74, 0.62))
M = "mamposteria"
MER = (1.1, 1.0, 0.75)


def pt(y, us=(0,), sides=range(4), w=1.0, h=2.2):
    return [(s, u, y, w, h, "pt") for s in sides for u in us]


# ── The four drums ────────────────────────────────────────────────────────────
for x, z, r, y in ((37.9, -12.3, 7.1, 15.6), (7.0, -22.4, 7.1, 9.6), (-6.0, 3.0, 7.1, 9.0), (23.2, 15.8, 7.1, 9.2)):
    K.round_tower(x, z, r, y, ST, M, machi=0.7, merl=(1.2, 1.1, 0.8), seg=24, slits=7, bands=(y - 4.6,))
K.round_tower(34.4, -7.6, 1.5, 19.5, ST, M, y0=15, machi=0.25, merl=(0.7, 0.5, 0.4), para=0.6, seg=12, slits=2)
K.round_tower(23.6, 20.6, 1.4, 13.0, ST, M, y0=9, machi=0.25, merl=(0.7, 0.5, 0.4), para=0.6, seg=12, slits=2)
K.round_tower(-1.5, 7.2, 1.7, 15.5, ST, M, machi=0.25, roof=3.4, seg=12, slits=2)

# ── The wings and walls between them ──────────────────────────────────────────
K.tower([(14.2, -21.5), (30.8, -14.2), (31.8, -8.0), (11.7, -16.9)], 7.6, ST, M, merl=MER, wins=pt(3.2, (-5, 0, 5), (0,)))
K.tower([(1.5, -17.2), (7.6, -14.4), (5.5, -9.8), (-0.6, -12.6)], 14.0, ST, M, merl=MER, wins=pt(9, (-1.4, 1.4)))
K.tower([(-0.6, -12.6), (6.3, -9.4), (2.2, -1.6), (-4.0, -4.6)], 16.5, ST * 1.03, M, machi=0.4, merl=MER, wins=pt(11, (-2, 2)) + pt(5, (-2, 2)))
K.tower([(10.1, -14.0), (12.3, -14.6), (26.2, -8.0), (26.8, -6.0), (19.4, 11.4), (17.1, 12.3), (3.2, 5.6), (2.4, 3.4)], 20.0, ST, M, machi=0.5, merl=MER,
        wins=[(s, u, y, 1.2, 2.6, "pt") for s in (1, 3, 5, 7) for u in (-5.4, -1.8, 1.8, 5.4) for y in (5.5, 13.2)], bands=(10.6,))
K.tower([(31.8, -8.0), (34.4, -5.6), (30.1, 2.7), (26.4, 1.4)], 9.6, ST, M, merl=MER, wins=pt(5, (0,)))
K.tower([(25.8, 0.6), (30.1, 2.7), (26.8, 9.4), (22.5, 7.3)], 22.6, ST * 1.04, M, machi=0.45, merl=MER, wins=pt(17, (0,)) + pt(8, (0,)))
K.curtain([(0.9, 6.4), (16.4, 13.6)], top=8.6, th=1.6, c=ST, mat=M, merl=MER, slits=5)

# ── The great tower ───────────────────────────────────────────────────────────
T = [(13.5, -8.6), (22.1, -4.6), (16.0, 9.0), (7.2, 4.9)]
K.tower(T, 33.4, ST * 1.05, M, machi=0.55, merl=(1.3, 1.1, 0.8), bands=(26.4,), quoin=PA,
        wins=pt(21.6, (-3.4, 0, 3.4), (1, 3), 1.2, 2.8) + pt(28.2, (-3.4, 0, 3.4), (1, 3), 1.2, 2.8) + pt(21.6, (-2, 2), (0, 2), 1.2, 2.8) + pt(28.2, (-2, 2), (0, 2), 1.2, 2.8))
for i, (x, z) in enumerate(T):                                # corbelled bartizans, one of them a tall watchtower
    top = 42.0 if i == 2 else 37.4
    A.lat(M, [(0.15, 27.2), (1.7, 30.2)], ST, 14, x, z)
    K.round_tower(x, z, 1.7, top, ST * 1.03, M, y0=30.2, machi=0.3, merl=(0.9, 0.6, 0.45), para=0.7, seg=14, slits=3)
A.limb("hierro", (T[2][0], 42.6, T[2][1]), (T[2][0], 47.0, T[2][1]), 0.08, 0.05, K.IRON)
K.tower([(13.0, -4.6), (18.6, -2.0), (16.6, 2.4), (11.0, -0.2)], 36.6, ST, M, y0=33, merl=MER, wins=pt(34.2, (0,), range(4), 0.9, 1.7))

# ── The gate and the bridge over the moat ─────────────────────────────────────
K.tower(K.turned(33.8, 5.4, 2.6, 2.2, 25), 9.4, ST, M, machi=0.35, merl=MER)
with A.at(65, 35.6, 4.6):
    y = K.gy(38, 6) + 0.4
    K.door(0, 2.2, 3.4, PA, y=y, kind="pt", out=0.6)
    A.bx(M, -1.9, 1.9, y - 3.5, y, 0.4, 9.5, ST * 0.95, "xXZ")
    A.bx("empedrado", -1.9, 1.9, y - 0.1, y, 0.4, 9.5, K.PAVE * 0.9, "Y")
    for s in (-1, 1):
        A.bx(M, s * 1.9 - 0.2, s * 1.9 + 0.2, y - 0.5, y + 1.0, 0.4, 9.5, ST, "xXzZY")
K.curtain([(28.0, 23.0), (36.0, 16.5), (41.0, 7.5)], h=1.6, th=0.8, c=ST * 0.95, mat=M, merl=(0.8, 1.0, 0.7), walk=0)
A.save(Q, footprint=[(-13, -3), (-4, -14), (0, -28), (9, -30), (15, -23), (32, -18), (41, -20), (45.5, -13), (36, -3), (37, 8), (31, 20), (20, 23.5), (14, 14), (-6, 11)])
