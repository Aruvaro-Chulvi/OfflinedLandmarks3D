"""
La Lonja de Palma, Sa Llotja (Q1866881) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The merchants' hall of Guillem Sagrera (1420-1452): a Gothic hall with four octagonal towers at the corners, ten slimmer turrets along the
walls, an openwork crown of battlements and great traceried windows.

Plan: OpenStreetMap way 23282751. Heights: IGN lidar. Axes: +Z = the main door with the guardian angel (133°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1866881"
K.meta(Q, "La Lonja de Palma", 39.568373, 2.6443127, 133, "https://www.openstreetmap.org/way/23282751", [("Guillem Sagrera", 1454)], 1452,
       [("OpenStreetMap way 23282751 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/23282751"),
        ("Lonja de Palma — Wikipedia (es)", "https://es.wikipedia.org/wiki/Lonja_de_Palma")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TE = np.array((0.83, 0.71, 0.53)), np.array((0.90, 0.80, 0.62)), np.array((0.73, 0.64, 0.51))
GL = np.array((0.20, 0.22, 0.27))
M = "arenisca"
X, Z0, Z1, E = 13.6, -19.4, 19.8, 14.6
R = K.rc(-X, X, Z0, Z1)


def turret(x, z, r, top, n=8):
    """A solid octagonal turret with its mouldings and its own little crown."""
    A.prism(M, r + 0.3, r + 0.2, -1.2, 1.2, LT, n, x, z)
    A.prism(M, r, r, 1.2, top, ST, n, x, z)
    for y in (5.4, 10.2, E - 0.5, top - 0.5):
        A.prism(M, r + 0.16, r + 0.16, y, y + 0.35, LT, n, x, z)
    for a, b, L in A.sides(K.octagon(x, z, r)):
        with A.side(a, b):
            A.merlons(M, -L / 2, L / 2, top, 1.0, L * 0.5, L * 0.5, 0.3, LT, w=0.05)


for i, (a, b, L) in enumerate(A.sides(R)):
    with A.side(a, b):
        long = L > 30
        n = 4 if long else 3
        p = L / n
        us = [-L / 2 + p * (j + 0.5) for j in range(n)]
        main = i == 2                                         # the side of +Z
        o = []
        for j, u in enumerate(us):
            if not long and j == 1:
                o.append(A.op(u, 3.0, 0.15, 4.4, 2.5))
            else:
                o.append(A.op(u, 3.9, 3.4, 8.6, 3.1))
        A.wall("sillares", -L / 2, L / 2, -1.2, E, ST, 0, o)
        for j, q in enumerate(o):
            if not long and j == 1:
                A.recess(M, q, 1.0, LT, K.WOOD, pmat="madera")
                for k in range(3):
                    A.band(M, A.op(q[0], 3.0 + 0.7 * k, 0.15, 4.4 + 0.1 * k, 2.5 + 0.5 * k), 0.32, LT * (1 - 0.05 * (k % 2)), 0.15 + 0.16 * k, foot=True)
                A.slab(M, [(q[0] - 2.9, 6.3), (q[0] + 2.9, 6.3), (q[0], 11.4)], 0, 0.28, LT)
                A.person(M, q[0], 4.3, 0.3, 2.6, LT * 1.06, wings=True)
                A.ring(M, q[0], 12.4, 0.5, 0.8, LT, 0.2, 12)
            else:
                A.window(M, q, 0.55, LT, GL, lights=4 if long else 3, t=0.2, tmat=M, n=4)
                A.band(M, q, 0.35, LT, 0.25, foot=True)
                A.bx(M, q[0] - 2.5, q[0] + 2.5, 2.7, 3.2, 0, 0.3, LT, "xXZYy")
        for y in (1.1, 12.9):
            A.cornice(M, -L / 2, L / 2, y, 0.35, 0.2, LT)
        A.cornice(M, -L / 2, L / 2, E - 0.5, 0.5, 0.45, LT)
        for u in np.arange(-L / 2 + 0.8, L / 2 - 0.5, 1.0):
            A.bx(M, u - 0.16, u + 0.16, E - 1.2, E - 0.5, 0, 0.3, LT, "xXZy")
        m = round(L / 1.9)                                    # the crown: pierced arches under stepped battlements
        q_ = L / m
        cr = [A.op(-L / 2 + q_ * (k + 0.5), q_ * 0.52, E + 0.35, E + 1.0, q_ * 0.26) for k in range(m)]
        A.wall(M, -L / 2, L / 2, E, E + 1.7, LT, 0.25, cr)
        with A.at(180, 0, -0.05):
            A.wall(M, -L / 2, L / 2, E, E + 1.7, LT, 0, [A.op(-c[0], q_ * 0.52, E + 0.35, E + 1.0, q_ * 0.26) for c in cr])
        for k in range(m):
            u = -L / 2 + q_ * (k + 0.5)
            A.bx(M, u - q_ * 0.33, u + q_ * 0.33, E + 1.7, E + 2.5, -0.05, 0.25, LT, "xXzZY")
            A.slab(M, [(u - q_ * 0.33, E + 2.5), (u + q_ * 0.33, E + 2.5), (u, E + 3.0)], -0.05, 0.25, LT)
        for j in range(1, n):
            turret(-L / 2 + p * j, 0.15, 0.95, E + 3.4)
A.deck("losas", R, E + 0.3, TE)
K.hip_roof(A.grow(R, -1.4), E + 0.3, 1.3, TE, "losas", 0)
for x, z in R:
    s, t = np.sign(x), np.sign(z)
    turret(x + 0.1 * s, z + 0.1 * t, 2.25, E + 4.6)
for k in range(4):
    A.bx("losas", -3.4 - 0.4 * k, 3.4 + 0.4 * k, -1.0, 0.15 - 0.17 * k, Z1, Z1 + 1.3 + 0.4 * k, K.PAVE, "xXZY")
A.save(Q, footprint=[(-16.6, -22.2), (16.6, -22.2), (16.6, 22.6), (-16.6, 22.6)])
