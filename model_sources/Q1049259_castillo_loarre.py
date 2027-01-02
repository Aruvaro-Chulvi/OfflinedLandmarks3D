"""
Castillo de Loarre (Q1049259) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Romanesque castle-abbey that Sancho III and Sancho Ramírez of Aragon raised on the rock in the 11th century. What is modelled: the
church of San Pedro with its apse and dome, the two great towers, the walls of the upper castle on their rock, the albarrana tower
and the outer wall with its round towers.

Plan: OpenStreetMap (ways 377019308 and 1356919511–1356919585). Ground, rock and heights: IGN relief and lidar.
Axes: +Z is south, +X is east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1049259"
K.meta(Q, "Castillo de Loarre", 42.3255556, -0.6119444, 180, "https://www.openstreetmap.org/way/377019308 and the walls around it",
       [], 1080,
       [("OpenStreetMap ways 377019308 and 1356919511–1356919585 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/377019308"),
        ("Castillo de Loarre — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Loarre")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The rock comes from the lidar surface. Uncertain: the heights of the ruined inner walls.",
       keep=True, ground_at=[-60, 10])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST = np.array((0.74, 0.65, 0.51))
PA = np.array((0.80, 0.71, 0.56))
SL = np.array((0.66, 0.60, 0.50))
M = "sillares"

# ── The rock ──────────────────────────────────────────────────────────────────
S = K.surface(Q)
IN = [(-75, 0), (-70, -2), (-55, -12), (-43, -19), (-27, -14), (-27, 5), (-31, 12), (-32, 19), (-60, 24), (-74, 27)]
n = K.rock(S, [(-88, -14), (-60, -24), (-40, -30), (-18, -24), (-15, 10), (-20, 26), (-40, 34), (-60, 40), (-88, 42)], 4.0, (0.66, 0.61, 0.52), cap=lambda x, z: 19.5 if K.inside(IN, x, z) else K.gy(x, z) + (10 if x < -62 else 6), jit=0.2)
print("rock", n)

# ── The upper castle ──────────────────────────────────────────────────────────
UP = [(-61.0, 28.3), (-76.1, 31.3), (-77.7, 19.6), (-79.1, -1.2), (-76.2, -9.6), (-70.6, -4.9), (-55.4, -16.4), (-43.8, -22.7), (-35.9, -21.2), (-22.3, -16.1), (-23.2, -11.6), (-24.9, -11.8), (-21.6, 5.9), (-25.0, 12.9)]
K.curtain(UP[::-1], top=[20.5, 20.5, 23, 23, 24, 24.5, 24.0, 21, 20.5, 18, 23.5, 24, 26, 25][::1], th=1.3, c=ST, mat=M, merl=None, walk=0, yin=17.0, worn=0.0)
A.deck("empedrado", UP + [(-27, 13), (-49.5, 12), (-50, 26)], 20.4, K.PAVE * 0.93)
for P, y in (([(-69.9, 0.7), (-68.5, 22.4), (-63.1, 22.2)], 23.0), ([(-72.5, 1.0), (-73.2, 20.2)], 22.0), ([(-51.2, -9.6), (-42.6, -0.6)], 24.2), ([(-44.8, -17.8), (-36.7, -14.8), (-34.0, -19.6)], 24.5),
             ([(-43.5, -21.8), (-45.5, -17.9)], 24.5), ([(-28.0, 3.0), (-28.6, 9.8)], 23.0), ([(-27.0, -3.6), (-24.2, -3.4)], 23.0), ([(-66.9, 1.1), (-50.4, -10.4)], 23.5)):
    K.curtain(P, top=y, th=0.8, c=ST * 0.98, mat=M, merl=None, walk=0, yin=20.0)
# loopholes of the north and east walls
for a, b in ((UP[10], UP[9]), (UP[9], UP[8]), (UP[7], UP[6]), (UP[12], UP[11])):
    with A.side(*((a, b) if (b[0] - a[0]) * (a[1]) >= 0 else (a, b))):
        for u in (-3, 0, 3):
            K.slit(u, 20.0, 0.02, 1.2)
# the lookout chapel and the two towers
K.tower([(-58.2, -3.9), (-52.9, 0.3), (-58.3, 5.4), (-64.6, 1.4)], 25.0, ST, M, y0=15, roof=1.6, rcol=SL, rmat="losas", wins=[(s, 0, 22.0, 0.9, 1.5, "round") for s in range(4)])
H = [(-45.3, 2.5), (-38.3, -1.0), (-36.4, 3.1), (-42.6, 6.6)]
K.tower(H, 38.0, PA, M, y0=8, merl=(1.3, 1.5, 1.2), para=0.4,
        wins=[(s, u, y, 0.8, 1.5, "round") for s in (0, 2) for u in (-1.6, 1.6) for y in (28.5, 34.5)] + [(s, 0, y, 0.8, 1.5, "round") for s in (1, 3) for y in (24, 31)])
R = [(-35.9, -5.3), (-32.9, -13.0), (-27.6, -11.3), (-30.6, -3.4)]
K.tower(R, 34.0, PA * 1.02, M, y0=8, roof=1.9, rcol=SL, rmat="losas", over=0.5,
        wins=[(s, u, y, 0.75, 1.9, "round") for s in (1, 3) for u in (-0.9, 0.9) for y in (25.0, 30.0)] + [(s, u, 30.0, 0.75, 1.9, "round") for s in (0, 2) for u in (-2, 0, 2)])

# ── The church of San Pedro ───────────────────────────────────────────────────
NV = [(-52.4, 20.5), (-49.3, 23.1), (-31.0, 22.5), (-31.0, 10.6), (-49.1, 11.2)]
K.tower(NV, 28.0, PA, M, roof=2.4, rcol=SL, rmat="losas", over=0.5, wins=[(s, u, 21.0, 1.1, 2.9, "round") for s in (1, 2, 3, 4) for u in (-5, 0, 5) if s in (1, 4) or False])
with A.side((-49.3, 23.1), (-31.0, 22.5)):                    # the south front over the valley
    for u in (-6.4, -2.2, 2.2, 6.4):
        o = A.op(u, 1.2, 20.0, 23.4, 0.6)
        A.flat("glass", A.shape(o), K.DARK, 0.06)
        A.band("arenisca", o, 0.32, PA * 1.06, 0.1, foot=True)
    for u in (-5.5, 0, 5.5):
        o = A.op(u, 0.8, 9.5, 12.0, 0.4)
        A.flat("stone", A.shape(o), K.DARK, 0.06)
        A.band("arenisca", o, 0.25, PA * 1.05, 0.1, foot=True)
    for u in np.arange(-8.6, 8.7, 0.86):
        A.bx("arenisca", u - 0.14, u + 0.14, 27.3, 27.8, 0, 0.35, PA * 1.05, "xXZy")
for a, b, L in A.sides(K.octagon(-40.0, 16.8, 5.3)):          # the dome shows outside as an octagonal lantern
    with A.side(a, b):
        A.rect(M, -L / 2, L / 2, 27, 32.0, PA)
        K.slit(0, 29.5, 0.0, 1.2, 0.4)
        A.cornice("arenisca", -L / 2 - 0.2, L / 2 + 0.2, 31.5, 0.5, 0.4, PA * 1.05)
A.lat("losas", [(6.3, 32.0), (0.0, 34.6)], SL, 8, -40.0, 16.8)
AX, AZ, AR = -30.8, 16.4, 6.1                                 # the apse, half round, standing on the rock
g = min(K.gy(AX + AR * np.cos(t), AZ + AR * np.sin(t)) for t in np.linspace(-1.5, 1.5, 7)) - 1.5
A.prism(M, AR + 0.25, AR, g, 25.0, PA, 20, AX, AZ, caps="")
A.lat("losas", [(AR + 0.5, 24.9), (0.0, 27.9)], SL, 20, AX, AZ)
A.prism("arenisca", AR + 0.16, AR + 0.16, 18.6, 18.9, PA * 1.05, 20, AX, AZ, caps="tb")
for k in range(-4, 5):
    with A.at(90 + 20 * k, AX, AZ):
        A.column("arenisca", 0.0, AR + 0.14, 18.9, 24.4, 0.16, PA * 1.05, "tuscan", 6)
        for s in (-1, 1):
            A.bx("arenisca", s * 0.55 - 0.14, s * 0.55 + 0.14, 24.3, 24.8, AR - 0.1, AR + 0.35, PA * 1.05, "xXZy")
    if k in (-3, -1, 1, 3) or k == 0:
        with A.at(90 + 20 * k + 10, AX, AZ):
            for y, h in ((19.6, 3.0), (12.8, 2.0)):
                o = A.op(0, 0.8, y, y + h, 0.4)
                A.flat("stone", A.shape(o), K.DARK, AR + 0.1)
                A.band("arenisca", o, 0.28, PA * 1.08, AR + 0.16, foot=True)
with A.at(90, -25.2, 11.5):
    K.door(0, 1.8, 3.0, PA, y=K.gy(-24, 11.5) + 0.6, frame=0.7, out=0.4)

# the albarrana tower
K.tower([(-21.0, 31.6), (-16.2, 29.9), (-14.4, 35.0), (-19.2, 36.7)], 5.0, ST, M, merl=None, para=0.6, wins=[(s, 0, y, 0.9, 1.9, "round") for s in range(4) for y in (-3.0, 1.5)])

# ── The outer wall ────────────────────────────────────────────────────────────
W = [(-41.0, 79.5), (-34.0, 78.5), (-25.6, 75.2), (-16.5, 75.5), (-3.8, 64.7), (-0.5, 64.5), (38.1, 42.9), (41.4, 43.0), (47.0, 28.0), (47.4, 26.0), (42.5, 11.5), (41.3, 8.5), (35.0, -2.0), (33.0, -4.6),
     (27.0, -12.5), (17.0, -22.0), (1.0, -32.5), (-3.0, -32.0), (-21.6, -24.4)]
K.curtain(W, h=5.6, th=1.5, c=ST * 0.98, mat=M, merl=(1.0, 1.3, 0.9), slits=7, step=7)
for x, z, r, sq in ((-34.0, 78.4, 2.3, 0), (-16.0, 76.0, 3.3, 1), (-0.9, 65.3, 2.7, 0), (41.0, 43.6, 2.9, 0), (47.6, 26.0, 2.7, 0), (42.2, 9.4, 2.4, 0), (34.5, -4.5, 2.4, 0), (27.0, -11.8, 2.9, 0), (16.6, -21.4, 2.5, 0), (0.0, -32.4, 2.9, 0)):
    top = max(K.gy(x + i, z + j) for i in (-3, 0, 3) for j in (-3, 0, 3)) + 8.3
    if sq:
        K.tower(K.turned(x, z, r, r, 22), top, ST, M, merl=(1.0, 1.1, 0.8), slits=3.2)
    else:
        K.round_tower(x, z, r, top, ST, M, merl=(1.0, 1.0, 0.7), seg=14, slits=3)
A.save(Q, footprint=[(-82, -3), (-77, -12), (-56, -19), (-44, -25), (-21, -18), (-19, 6), (-22, 20), (-30, 25), (-60, 30), (-79, 34)])
