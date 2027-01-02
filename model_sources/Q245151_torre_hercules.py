"""
Torre de Hércules (Q245151) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Roman lighthouse of Brigantium, still working: the square tower restored in 1788-1790 by Eustaquio Giannini, with the slanting band that
recalls the old ramp, the octagonal top, and its round platform on the headland.

Plan and heights: OpenStreetMap building parts. Axes: +Z = 148.2°.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q245151"
K.meta(Q, "Torre de Hércules", 43.3859413, -8.4065246, 148.2, "https://www.openstreetmap.org/way/255916025", [("Gaius Sevius Lupus", 120), ("Eustaquio Giannini", 1814)], 1790,
       [("OpenStreetMap way 255916025 and its parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/255916025"),
        ("Torre de Hércules — Wikipedia (es)", "https://es.wikipedia.org/wiki/Torre_de_H%C3%A9rcules")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Heights from OpenStreetMap: there is no lidar of the tower itself.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT = np.array((0.74, 0.68, 0.57)), np.array((0.83, 0.78, 0.67))
M, H, TOP = "sillares", 6.05, 33.5
R = K.rc(-H, H, -H, H)
for i, (a, b, L) in enumerate(A.sides(R)):
    with A.side(a, b):
        wins = [(-2.9, 4.6), (2.9, 7.2), (-2.9, 13.4), (2.9, 16.0), (-2.9, 22.2), (2.9, 24.8)]
        if i == 2:
            wins = wins[1:]
        o = [A.op(u, 1.25, y, y + 2.3, 0) for u, y in wins]
        A.wall(M, -L / 2, L / 2, -0.6, TOP, ST, 0, o)
        for q in o:
            A.recess("stone", q, 0.8, LT, K.DARK, pmat="stone")
            A.band("arenisca", q, 0.28, LT, 0.12, foot=True)
        for k in range(4):                                    # the slanting band, one turn after another round the tower
            y = -1.0 + 8.8 * k + 2.2 * (i % 4)
            y0, y1 = y, y + 2.9
            for dy in (0.0, 1.3):
                P = [(-L / 2, y0 + dy), (L / 2, y1 + dy), (L / 2, y1 + dy + 0.5), (-L / 2, y0 + dy + 0.5)]
                if min(p[1] for p in P) > 0.3 and max(p[1] for p in P) < TOP - 3.4:
                    A.slab("arenisca", P, 0, 0.16, LT)
        for u in (-L / 2 + 0.55, L / 2 - 0.55):
            A.bx("arenisca", u - 0.55, u + 0.55, -0.6, TOP - 2.6, 0, 0.2, LT, "xXZ")
        A.bx("arenisca", -L / 2 - 0.3, L / 2 + 0.3, -0.6, 1.2, -0.3, 0.45, LT, "xXZY")
        A.cornice("arenisca", -L / 2, L / 2, TOP - 2.9, 0.6, 0.35, LT)
        A.cornice("arenisca", -L / 2, L / 2, TOP - 0.9, 0.9, 1.0, LT, ends=True)
        K.lights((0,), TOP - 2.1, 0.9, 1.0, LT, 0, 0.15, glass=K.DARK)
        if i == 2:
            K.door(-2.9, 1.5, 2.6, LT, y=3.3, frame=0.35, kind="sq")
            A.letters("MDCCLXXXX", TOP - 2.0, 0.05, 0.05) if False else None
A.deck("losas", A.grow(R, 0.95), TOP, LT)
K.hip_roof(A.grow(R, 0.4), TOP, 2.2, LT, "losas", 0)
O = K.octagon(0, 0, 4.75)
for i, (a, b, L) in enumerate(A.sides(O)):
    with A.side(a, b):
        A.wall(M, -L / 2, L / 2, TOP + 0.6, 40.2, ST)
        for u in (-L / 2 + 0.25, L / 2 - 0.25):
            A.bx("arenisca", u - 0.25, u + 0.25, TOP + 0.6, 39.4, 0, 0.14, LT, "xXZ")
        K.lights((0,), 36.0, 1.1, 2.0, LT, 0 if i % 2 else 0.5, 0.25, glass=K.DARK)
        A.cornice("arenisca", -L / 2, L / 2, 39.3, 0.9, 0.55, LT)
        A.bx("arenisca", -L / 2 * 0.98, L / 2 * 0.98, 40.2, 41.2, 0.2, 0.45, LT, "zZY")
A.deck("losas", A.grow(O, 0.45), 40.2, LT)
K.block(K.octagon(0, 0, 3.1), 45.2, [K.row(41.4, 0.9, 1.9, 3.0, "sq", 0.2)], y0=40.2, roof=0, c=ST, mat=M, tc=LT, quoin=False, plinth=0)
for a, b, L in A.sides(K.octagon(0, 0, 3.3)):
    with A.side(a, b):
        A.balustrade("hierro", -L / 2, L / 2, 45.2, 1.0, (0.25, 0.25, 0.26), 0, step=0.5)
IR = np.array((0.22, 0.24, 0.25))
A.prism("glass", 1.9, 1.9, 45.4, 48.4, (0.55, 0.66, 0.70), 12)
for x, z in K.octagon(0, 0, 1.9, n=12):
    A.prism("hierro", 0.06, 0.06, 45.2, 48.5, IR, 4, x, z)
A.prism("hierro", 2.05, 2.05, 45.2, 45.7, IR, 12)
A.lat("hierro", [(2.25, 48.4), (2.2, 48.6), (1.6, 49.4), (0.7, 49.9), (0.0, 50.1)], IR, 12)
A.ball("hierro", 0, 50.3, 0, 0.35, IR, 8)
A.prism("hierro", 0.05, 0.03, 50.5, 53.0, IR, 4)
A.prism(M, 0.95, 0.95, 40.2, 43.4, ST, 10, -3.6, -0.3)
K.dome(-3.6, -0.3, 43.4, 0.95, 0.8, LT, "arenisca", 0 or 4, LT, 10, 0, LT, fin=0.6)
# ── The round platform with its bench, the steps and the door of the Roman remains
N = 36
OUT, INN = K.octagon(0, 0, 19.2, n=N), K.octagon(0, 0, 18.4, n=N)
for (a, b, L), (a1, b1, _) in zip(A.sides(OUT), A.sides(INN)):
    with A.side(a, b):
        A.rect(M, -L / 2, L / 2, K.low(a, b) - 1.0, 0.85, ST)
        A.cornice("arenisca", -L / 2, L / 2, -0.1, 0.25, 0.15, LT)
    with A.side(b1, a1):
        A.rect(M, -L / 2, L / 2, 0.0, 0.85, ST)
    A.up("arenisca", [(a[0], 0.85, a[1]), (b[0], 0.85, b[1]), (b1[0], 0.85, b1[1]), (a1[0], 0.85, a1[1])], LT)
A.deck("losas", INN, 0.05, np.array((0.78, 0.74, 0.64)))
for k in range(17):                                           # steps to the door
    A.bx("losas", -5.6, -0.2, 0.0, 3.3 - 0.2 * k, 6.2 + (0 if k == 0 else 1.2 + 0.36 * k), 7.7 + 0.36 * k, LT, "xXZY")
for s in (18.0, 21.8):
    pass
for k in range(14):                                           # the stairs up to the platform on the east
    A.bx("losas", 18.4, 19.6 + 0.42 * k, -7.5, 0.0 - 0.4 * k, -2.4, 3.8, LT, "XzZY")
for z in (-3.0, 3.9):
    A.bx(M, 18.4, 25.6, -7.5, -2.0, z, z + 0.6, ST, "xXzZY")
A.save(Q, footprint=[(-20, -8), (-15, -15), (-8, -20), (0, -21), (9, -19), (16, -14), (20.5, -4.5), (26.5, -4.5), (26.5, 5.6), (20, 6), (16, 14), (9, 19), (0, 21), (-9, 19), (-16, 14), (-20, 7)])
