"""
Castillo de Morella (Q4896127) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The fortress of Morella round its great crag: three rings of walls climbing the rock, the ruined palaces on the summit and the Franciscan convent at
its foot.

Plan: OpenStreetMap ways. Heights and rock: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q4896127"
K.meta(Q, "Castillo de Morella", 40.6198403, -0.1020045, 180, "https://www.openstreetmap.org/?mlat=40.61984&mlon=-0.10200", [], 1270,
       [("OpenStreetMap walls and ruins (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/?mlat=40.61984&mlon=-0.10200"), ("IGN orthophoto and lidar (PNOA, CC BY 4.0 scne.es)", "https://pnoa.ign.es/"),
        ("Castillo de Morella — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Morella")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The rock comes from the lidar surface.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
S = K.surface(Q)
ST, LT = np.array((0.73, 0.65, 0.53)), np.array((0.81, 0.73, 0.61))
GR, RO = np.array((0.47, 0.47, 0.31)), np.array((0.70, 0.64, 0.54))
M, MER = "mamposteria", (1.0, 1.0, 0.8)


def colour(u, p):
    t = np.clip((u - 0.72) / 0.2, 0, 1)
    return RO * (1 - t) + GR * t


TOPR = [(-14.1, -40), (-16.9, -48), (-8.5, -52), (5.1, -37.1), (13.1, -19.0), (15.9, -9.1), (19.8, -5.3), (16.8, -2.6), (21.5, 9.0), (23.5, 15.5), (-5.5, 32), (-11, 27), (-19.5, 17.5), (-24.7, 7.0), (-16, -3), (-22.8, -22.1), (-18.8, -24.8), (-12.5, -36.4)]
POLY = [(-2, -95), (-14, -82), (-32, -55), (-46, -42), (-48, -24), (-44, 0), (-48, 10), (-52, 18), (-48, 30), (-38, 40), (-14, 53), (5, 57), (16, 53), (16, 43), (32, 29), (45, 11), (45, 4), (52, -8), (58, -35), (48, -66), (40, -84), (20, -92)]
K.rock(S, POLY, 4.0, colour, cap=lambda x, z: 46.5 if K.inside(TOPR, x, z) else 47.5, over=1.2, jit=0.2)


def wall(P, add=0.5, least=4.0, most=99, **k):
    R, T = K.along(S, P, 9, add, least, 2.0, most)
    K.curtain(R, top=T, th=1.2, c=ST, mat=M, **{**dict(merl=None, walk=0, worn=0.3), **k})


# the crown of the rock
N = len(TOPR)
K.curtain(TOPR + TOPR[:1], top=[49.5] * (N + 1), th=1.1, c=ST, mat=M, merl=None, walk=0, yin=46, worn=0.5)
A.deck("grava", TOPR, 46.6, RO * 1.02)
for R, y, w in (([(-10.7, -0.3), (-22.8, -22.1), (-17.7, -25.5), (-5.8, -2.5)], 54.0, 1), ([(-2.2, 0.4), (12.3, -10.5), (18.3, -4.9), (3.2, 6.4)], 53.0, 0), ([(-13.6, 2.9), (-8.9, -0.4), (-1.6, 5.6), (-6.5, 10.7)], 54.8, 0),
                ([(-14.5, 17.4), (-7.9, 9.6), (-2.4, 14.2), (-8.0, 22.3)], 52.4, 1), ([(-24.7, 7.0), (-18.6, 3.2), (-15.0, 11.5), (-18.7, 16.6)], 53.4, 0)):
    K.curtain(R + R[:1], top=y, th=0.9, c=LT, mat=M, merl=MER if w else None, walk=0, yin=46, worn=0.3)
    A.deck("losas", A.grow(R, -0.5), y - 1.4, K.PAVE)
    for a, b, L in A.sides(R):
        with A.side(a, b):
            for u in np.arange(-L / 2 + 2.5, L / 2 - 1.5, 4.0):
                K.lights((u,), y - 4.0, 0.9, 1.7, LT, 0.5, 0.18, glass=K.DARK)
K.round_tower(21.5, 11.5, 3.4, 51.0, LT, M, merl=MER, y0=24)
K.round_tower(-12.5, -48.0, 3.2, 52.0, LT, M, merl=MER, y0=24)
# the middle ring
W2 = [(44.4, -67.8), (48.3, -66.3), (58.9, -35.3), (47.4, -27.3), (53.2, -11.9), (52.4, -7.3), (45.0, 4.0), (45.7, 11.7), (32.0, 29.3), (24.2, 29.6), (15.5, 43.0), (16.1, 53.6), (4.6, 57.8), (1.9, 51.6), (-14.4, 52.5), (-38.7, 40.3), (-48.7, 30.4), (-46.4, 27.6), (-53.6, 18.1)]
wall(W2[::-1], 1.0, 5.0, merl=MER, walk=0.8)
wall([(38.2, -63.0), (26, -74), (12, -88), (3, -96)], 0.6, 3.0)
wall([(28, -46), (38, -27)], 0.6, 3.0)
wall([(44.4, -67.8), (36, -59)], 1.0, 4.0)
for x, z in ((58.5, -33), (46, 8), (15.8, 50), (-40, 39)):
    K.round_tower(x, z, 3.0, max(S(x, z), K.gy(x, z)) + 7.5, LT, M, merl=MER)
# the ruined range on the terrace
R = [(25.8, 17.2), (21.5, 10.7), (33.0, -1.9), (37.3, 2.4), (36.5, 7.5)]
K.curtain(R + R[:1], top=27.0, th=0.8, c=LT, mat=M, merl=None, walk=0, yin=18, worn=0.6)
# the outer ring
W3 = [(-96.4, 102.2), (-82, 69), (-68.6, 38.3), (-62.7, 35.4), (-56.8, 26.0), (-52.0, 13.3), (-45.9, 0.4), (-50.0, -24.4), (-47.9, -41.8), (-38.6, -56.4), (-33.6, -55.9), (-15.4, -83.2), (-8.0, -82.5), (-2.4, -95.9), (46.2, -102.7)]
wall(W3[2:], 0.8, 5.5, merl=MER, walk=0.8)
K.curtain([(-96.4, 102.2), (-82, 69), (-68.6, 38.3)], h=5.5, th=1.2, c=ST, mat=M, merl=MER, walk=0.8)
E3 = [(-10.3, 79.2), (4.8, 84.5), (29.7, 69.7), (36.5, 69.4), (36.0, 62.3), (80.3, 5.8), (91.1, 1.3), (83.1, -6.0), (76.0, -55.8), (44.1, -85.7), (46.2, -102.7)]
K.curtain(E3, h=6.0, th=1.3, c=ST, mat=M, merl=MER, walk=0.9, slits=9)
for x, z in ((36.0, 66.0), (88.0, 0.5), (76.0, -55.8), (45.5, -101), (4.8, 83)):
    K.round_tower(x, z, 3.2, K.gy(x, z) + 9.0, LT, M, merl=MER)
# ── The convent of Saint Francis at the foot ──────────────────────────────────
kw = dict(c=LT, mat=M, tc=LT * 1.08)
CH = [(-26.5, 88), (-25, 79), (-18.5, 74.5), (-12.5, 79), (-10, 88), (-4.5, 122), (-22.5, 125.5)]
K.block(CH, K.gy(-16, 100) + 11.5, [K.row(K.gy(-16, 100) + 5.0, 1.0, 3.6, 7.0, "pt")], roof=3.4, **kw)
for a, b, L in A.sides(CH):
    with A.side(a, b):
        for u in np.arange(-L / 2 + 0.5, L / 2, 7.4):
            A.buttress(M, u, 1.1, [(1.5, K.gy(-16, 100) - 3, K.gy(-16, 100) + 7.5)], LT)
K.block([(-37.8, 90.7), (-27, 91), (-25, 103), (-38.2, 102.1)], K.gy(-32, 97) + 5.5, [], roof=1.8, **kw)
CL = [(-78, 89.5), (-38, 90.7), (-38.2, 102.1), (-71, 100)]
g = K.gy(-55, 101)
with A.side(CL[3], CL[2]):                                    # the arches of the cloister, open to the sky
    L = np.hypot(CL[2][0] - CL[3][0], CL[2][1] - CL[3][1])
    o = [A.op(-L / 2 + 2.0 + 2.9 * i, 1.9, g + 1.0, g + 3.2, 1.3) for i in range(11)]
    A.wall(M, -L / 2, L / 2, g - 2, g + 5.0, LT, 0, o)
    for q in o:
        A.band(M, q, 0.2, LT * 1.08, 0.1, foot=True)
K.curtain([CL[0], CL[1]], h=5.0, th=0.9, c=LT, mat=M, merl=None, walk=0)
K.curtain([CL[3], CL[0]], h=5.0, th=0.9, c=LT, mat=M, merl=None, walk=0)
A.save(Q, footprint=[(-76, 60), (-60, 20), (-54, 0), (-54, -44), (-40, -60), (-18, -87), (-4, -100), (48, -107), (50, -88), (80, -58), (88, -8), (95, 1), (82, 10), (40, 66), (6, 88), (-2, 88), (0, 125), (-24, 129), (-28, 106), (-80, 104), (-86, 92)])
