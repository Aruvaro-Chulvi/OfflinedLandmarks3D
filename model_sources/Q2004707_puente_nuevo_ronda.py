"""
Puente Nuevo de Ronda (Q2004707) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The bridge that José Martín de Aldehuela finished in 1793 across the Tajo of Ronda: 98 m of masonry from the bed of the Guadalevín to the
street, a low arch under a tall one, the chamber over it with its window, and a smaller arch on each side.

Plan: OpenStreetMap way 910570368. Heights: IGN lidar. Axes: +Z looks down the gorge (238°); the bridge runs along X.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2004707"
K.meta(Q, "Puente Nuevo de Ronda", 36.7407186, -5.165881, 238, "https://www.openstreetmap.org/way/910570368 (middle of the bridge)", [("José Martín de Aldehuela", 1802)], 1793,
       [("OpenStreetMap way 910570368 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/910570368"),
        ("Puente Nuevo (Ronda) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Puente_Nuevo_(Ronda)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the exact springing of the side arches on the rock.",
       keep=True, ground_at=[0, 0], ground_fit=False, seat_plinth=False, seat_steps=False)
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, CT, DK = np.array((0.72, 0.60, 0.45)), np.array((0.80, 0.70, 0.55)), np.array((0.60, 0.50, 0.38))
M = "mamposteria"
Y, W, B = 77.0, 6.0, -26.0
X0, X1 = -36.0, 38.0
LOW = A.op(0, 13.0, B, 13.0, 6.5)                             # the low arch over the river
TALL = A.op(0, 14.5, 17.0, 60.0, 7.25)
WINDOW = A.op(0, 2.4, 64.6, 69.0, 0)
SIDE = [A.op(u, 9.4, 38.0, 64.0, 4.7) for u in (-24.2, 24.6)]
for s in (1, -1):
    with A.at(0 if s > 0 else 180):
        m = lambda o: (o[0] * s, *o[1:])
        A.wall(M, *sorted((X0 * s, X1 * s)), B, 15.0, ST, W, [m(LOW)], n=8)
        A.wall(M, *sorted((X0 * s, X1 * s)), 15.0, Y, ST, W, sorted([m(TALL), m(SIDE[0]), m(SIDE[1])], key=lambda o: o[0]), n=8)
        for o, d in ((LOW, 0.9), (TALL, 1.1), (SIDE[0], 0.8), (SIDE[1], 0.8)):
            A.recess(M, m(o), W, DK, K.DARK, W, pane=False, n=8)
            A.band("dovelas", m(o), d, CT, W + 0.08, n=8)
        A.bx(M, -7.25, 7.25, 15.0, 17.0, W - 0.3, W + 0.3, CT, "ZYy")
        # the two great pillars, a little proud of the wall, and the courses that tie them
        for u0, u1 in ((-17.6, -7.25), (7.25, 17.6)):
            A.bx(M, u0, u1, B, 62.0, W, W + 1.3, ST * 1.03, "xXZ")
            A.up("arenisca", [(u0, 62.0, W + 1.3), (u1, 62.0, W + 1.3), (u1, 63.6, W), (u0, 63.6, W)], CT)
            for y in (17.0, 38.0):
                A.bx("arenisca", u0 - 0.2, u1 + 0.2, y, y + 0.9, W, W + 1.6, CT, "xXZYy")
        # the chamber, once a prison: window, frame and balcony
        A.flat("stone", A.shape(WINDOW), K.DARK, W + 0.04)
        A.band("arenisca", WINDOW, 0.5, CT, W + 0.2)
        A.bx("arenisca", -2.4, 2.4, 64.0, 64.5, W, W + 1.2, CT, "xXZYy")
        A.slab("arenisca", [(-2.2, 69.7), (2.2, 69.7), (0, 71.2)], W, W + 0.35, CT)
        for u in np.linspace(-2.2, 2.2, 9):
            A.limb("hierro", (u, 64.5, W + 1.1), (u, 65.5, W + 1.1), 0.03, 0.03, K.IRON, 3)
        # cornice and parapet with its stone benches and iron grilles
        A.cornice("arenisca", *sorted((X0 * s, X1 * s)), Y - 0.9, 0.9, 0.8, CT, W)
        A.bx(M, *sorted((X0 * s, X1 * s)), Y, Y + 1.25, W - 0.1, W + 0.45, CT, "zZY")
        for u in np.arange(-32, 35, 8.0):
            A.bx("arenisca", u - 0.6, u + 0.6, Y, Y + 1.7, W - 0.25, W + 0.6, CT * 1.03, "xXzZY")
A.up("adoquines", [(X0, Y, -4.0), (X1, Y, -4.0), (X1, Y, 4.0), (X0, Y, 4.0)], K.PAVE * 0.75)
for s in (-1, 1):
    A.bx("losas", X0, X1, Y - 0.2, Y + 0.14, *sorted((s * 4.0, s * 5.9)), K.PAVE, "zZY")
for x, s in ((X0, -1), (X1, 1)):
    with A.at(90 * s, x, 0):
        A.rect(M, -W, W, B + 60, Y + 1.2, ST, 0)
A.save(Q, footprint=K.rc(X0, X1, -W - 1, W + 1))
