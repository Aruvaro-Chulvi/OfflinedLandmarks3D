"""
Castillo de Javier (Q112738) and its basilica — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The birthplace of Saint Francis Xavier (10th–15th centuries, rebuilt in 1892 and 1952) and the neo-Romanesque basilica of 1901.
What is modelled: the keep of San Miguel inside its polygonal belt, the palace wings, the gate, the outer wall and the basilica.

Plan: OpenStreetMap ways 96311715, 225569766–225569768 set on the IGN orthophoto. Heights: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q112738"
K.meta(Q, "Castillo de Javier", 42.5940278, -1.2158333, 180, "https://www.openstreetmap.org/way/96311715 and the IGN orthophoto",
       [("Ángel Goicoechea", 1920)], 1901,
       [("OpenStreetMap ways 96311715 and 225569766–225569768 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/96311715"),
        ("Castillo de Javier — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Javier")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the number and place of the small windows.",
       keep=True, ground_at=[0, 30])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST = np.array((0.72, 0.61, 0.50))
PA = np.array((0.73, 0.61, 0.52))
TL = np.array((0.66, 0.58, 0.49))
M = "sillares"

# ── The castle ────────────────────────────────────────────────────────────────
CORE = [(-5.0, -4.0), (-6.5, -0.8), (-5.5, 6.2), (6.5, 10.4), (13.2, 7.7), (16.0, -2.2), (5.0, -8.6), (2.8, -5.1), (1.0, -6.5), (-1.6, -3.0)]
K.tower(CORE, 12.5, ST, M, merl=(1.1, 1.1, 0.8), slits=4.0)
K.tower([(5.0, -7.2), (11.8, -3.3), (8.6, 2.2), (2.2, -1.6)], 24.6, ST * 1.04, M, merl=(1.1, 1.0, 0.7), slits=5.0,
        wins=[(s, 0, 17.0, 1.0, 1.9, "round") for s in range(4)])
K.tower([(-5.2, 1.0), (-0.6, 2.6), (-1.8, 6.6), (-5.6, 5.4)], 15.5, ST * 0.97, M, merl=(1.0, 1.0, 0.7), slits=4)
# the palace wing to the east with its tower
K.tower([(14.4, 0.6), (22.0, 5.6), (18.6, 11.2), (11.0, 6.0)], 12.2, ST, M, roof=2.6, rcol=TL, wins=[(s, u, y, 1.0, 1.7, "round") for s in (0, 2) for u in (-2.5, 2.5) for y in (3.5, 7.8)])
K.tower([(21.8, 5.4), (27.8, 9.4), (24.6, 15.0), (18.4, 11.0)], 15.2, ST * 1.02, M, merl=(1.1, 1.1, 0.8), machi=0.45, slits=4.5, wins=[(s, 0, 9.0, 1.0, 1.8, "round") for s in (1, 2)])
K.tower([(-1.0, 8.2), (6.4, 10.6), (11.2, 9.4), (16.4, 13.0), (14.0, 17.4), (10.2, 17.6), (4.0, 14.0)], 7.4, ST * 0.97, M, merl=(1.0, 1.1, 0.8))
# the gate between two towers, and its steps to the south
for a, b in ((9.4, 17.0), (16.2, 15.6)):
    K.tower(K.turned(a, b, 1.9, 1.9, 8), 9.8, ST, M, merl=(1.0, 0.95, 0.7), slits=4)
with A.at(10, 12.8, 17.8):
    y = K.gy(12.8, 18.5) + 0.3
    K.door(0, 2.1, 3.3, PA, y=y, kind="pt")
    A.bx("arenisca", -0.8, 0.8, y + 3.9, y + 5.2, -0.4, 0.22, PA * 1.05, "xXZYy")

# ── The outer wall ────────────────────────────────────────────────────────────
OUT = [(-9.0, 12.6), (4.6, 24.0), (6.6, 30.6), (19.4, 26.8), (21.0, 23.4), (27.0, 18.4), (30.2, 18.0), (32.6, 14.8), (32.8, 8.6), (31.2, 5.2), (32.0, 0.2), (31.7, -9.6), (24.6, -20.0), (12.0, -28.8), (1.0, -31.2)]
K.curtain(OUT, h=3.0, th=1.3, c=ST * 0.96, mat=M, merl=(0.9, 1.1, 0.8), step=8)
INN = [(8.0, -25.8), (21.5, -16.6), (27.4, -7.4), (25.4, 7.0)]
K.curtain(INN[::-1], h=3.6, th=1.0, c=ST, mat=M, merl=(0.9, 1.1, 0.8), step=8)

# ── The basilica ──────────────────────────────────────────────────────────────
with A.at(141.0, -12.6, -17.0):                               # +w = its front, towards the south-west… the nave runs along u
    pass
ang = np.degrees(np.arctan2(21, -26 * -1))                    # the nave runs from (-24, -6) to (-4, -31)
with A.at(38.5, -13.4, -18.0):                                # here +z looks to the lower left of the plan: the west front
    pass
d = np.array((20.0, -25.0)) / np.hypot(20, 25)                # from the front to the apse
with A.at(np.degrees(np.arctan2(-d[0], -d[1])), -13.6, -18.2):   # +Z = towards the front
    hw, L0, L1 = 7.6, -15.0, 15.5
    g = -3.6
    for s in (-1, 1):
        with A.at(90 * s, 0, 0):
            a, b = (-L1, -L0) if s > 0 else (L0, L1)
            us = [round(a + (b - a) * (i + 0.5) / 6, 3) for i in range(6)]
            al = [A.op(u, 1.5, 9.5, 14.0, 0.75) for u in us]
            A.wall(M, a, b, g, 17.4, PA, hw, al)
            for o in al:
                A.recess("arenisca", o, 0.5, PA, K.GLASS, hw, pmat="glass")
                A.band("arenisca", o, 0.3, PA * 1.05, hw + 0.06)
            for i in range(7):
                u = a + (b - a) * i / 6
                A.bx(M, u - 0.5, u + 0.5, g, 16.4, hw, hw + 0.7, PA * 0.97, "xXZY")
            for i in range(28):                               # the corbel table
                u = a + (b - a) * (i + 0.5) / 28
                A.bx("arenisca", u - 0.2, u + 0.2, 16.7, 17.2, hw, hw + 0.35, PA * 1.05, "xXZy")
    K.gable_roof(-hw, hw, L0, L1, 17.4, 4.6, TL, "teja", "z", 0.45, ends=PA, emat=M)
    A.rect(M, -hw, hw, g, 17.4, PA, L1)
    for d in (0, 1, 2):                                       # the deep portal, the rose, the corner turrets and the arcaded gable
        A.band("arenisca", A.op(0, 4.4 + 1.1 * d, 1.2, 6.6 + 0.5 * d, 2.2 + 0.55 * d), 0.5, PA * (1.12 - 0.05 * d), L1 + 0.30 - 0.1 * d)
    A.flat("stone", A.shape(A.op(0, 4.4, 1.2, 6.6, 2.2)), K.DARK * 1.3, L1 + 0.06)
    A.flat("madera", A.shape(A.op(0, 2.2, 1.2, 4.6, 1.1)), K.WOOD, L1 + 0.1)
    A.bx("arenisca", -5.0, 5.0, 8.6, 9.0, L1, L1 + 0.5, PA * 1.1, "xXZYy")
    A.rose("arenisca", 0, 12.4, 2.0, PA * 1.1, K.GLASS, L1 + 0.1, petals=12)
    A.ring("arenisca", 0, 12.4, 2.05, 2.6, PA * 1.1, L1 + 0.2)
    for i in range(-3, 4):
        o = A.op(i * 1.15, 0.6, 16.6, 18.9 - abs(i) * 0.45, 0.3)
        A.flat("stone", A.shape(o), K.DARK, L1 + 0.05)
        A.band("arenisca", o, 0.16, PA * 1.1, L1 + 0.1, foot=True)
    for s in (-1, 1):
        A.bx(M, s * 6.6 - 1.3, s * 6.6 + 1.3, g, 17.0, L1 - 1.4, L1 + 1.2, PA * 0.97, "xXZY")
        A.prism(M, 1.15, 1.15, 17.0, 20.2, PA, 8, s * 6.6, L1)
        A.lat("arenisca", [(1.4, 20.2), (1.4, 20.5), (0.5, 22.2), (0.0, 23.0)], PA * 1.05, 8, s * 6.6, L1)
    A.bx("arenisca", -0.45, 0.45, 21.6, 23.4, L1 - 0.4, L1 + 0.4, PA)
    K.cross(0, L1, 23.4, 1.6)
    with A.at(180):
        A.rect(M, -hw, hw, g, 17.4, PA, -L0)
    A.prism(M, 5.2, 5.2, g, 15.2, PA, 14, 0, L0, caps="")     # the apse
    A.lat("teja", [(5.7, 15.1), (0.0, 18.0)], TL, 14, 0, L0)
    for k in range(-2, 3):
        with A.at(180 + 36 * k, 0, L0):
            A.flat("glass", A.shape(A.op(0, 1.1, 8.5, 12.0, 0.55)), K.GLASS, 5.25)
            A.band("arenisca", A.op(0, 1.1, 8.5, 12.0, 0.55), 0.25, PA * 1.05, 5.28, foot=True)
K.tower(K.turned(-27.0, -18.4, 4.0, 4.0, 38.5), 17.6, PA, M, roof=3.2, rcol=(0.72, 0.68, 0.60), rmat="losas", bands=(6.5, 12.0),
        wins=[(s, u, 13.0, 1.0, 2.8, "round") for s in range(4) for u in (-1.3, 1.3)] + [(s, 0, 8.0, 1.0, 2.2, "round") for s in range(4)])
K.cross(-27.0, -18.4, 20.7, 2.2)
A.save(Q, footprint=[(-34, -15), (-28, -27), (-10, -36), (1.5, -32.5), (13, -30), (26, -21), (33, -10), (33.6, 15), (28, 20), (20.5, 28), (6, 32), (-11, 13.5)])
