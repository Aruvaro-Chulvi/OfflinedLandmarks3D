"""
Anfiteatro de Itálica (Q648075), Santiponce — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the amphitheatre of Hadrian's city, about AD 117–138, for some 25,000 people. Public domain.

As it stands today. Plan from the PNOA orthophoto (IGN) and OpenStreetMap (© OpenStreetMap contributors, ODbL): the long
axis is turned 2.1° from the heading. The heights of the ruin are those of the lidar surface model of the IGN
(MDS, 5 m grid, © Instituto Geográfico Nacional de España, CC BY 4.0), the colours of the ruin those of the orthophoto
and the fallen blocks stand where the orthophoto shows their shadows. y = 0 is the sand of the arena (9.9 m).

    python model_sources/Q648075_anfiteatro_de_italica.py   -> models/Q648075/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import granadakit as G  # noqa: E402
import toledokit as T  # noqa: E402
from granadakit import BRICK, COBBLE, DARK, IRON, TILE, WATER, WHITE, WOOD, arr, rect_ring  # noqa: E402

from ground_fill import pnoa_colour, terrain_height  # noqa: E402
from meshkit import noise3  # noqa: E402

R = np.random.default_rng(648075)
SAND = arr((0.93, 0.81, 0.60))
CONC = arr((0.83, 0.775, 0.685))
ASHL = arr((0.88, 0.80, 0.665))
BRK = arr((0.84, 0.72, 0.58))
BLACK = arr((0.62, 0.585, 0.53))
PAVE = arr((0.86, 0.80, 0.71))
EA, EB = 74.5, 63.5                                          # semi-axes of the outer face: long (z), short (x)
D_AR = 40.0                                                  # the wall of the arena, from the outer face
D_ST = 38.9                                                  # the first row
D_P1, D_P2 = 32.6, 18.4                                      # the two walks between the stands
Y_POD = 2.85
GAL = 2.35
TILT = 2.1
CT, ST_ = math.cos(math.radians(TILT)), math.sin(math.radians(TILT))
DSM = """
22.1 17.3 20.9 17.4 17.2 16.1 15.1 15.1 16.7 11.6 9.7 9.8 6.3 4.3 3.5 2.7 2.2 2.0 2.6 2.9 2.8 2.7 4.8 6.9 9.9 12.0 13.9 13.6 18.7 20.0 17.9 16.1 20.7 18.7 19.0
17.2 18.8 23.6 18.7 16.0 14.5 15.2 17.2 18.4 13.2 8.1 8.0 5.1 3.1 1.4 1.4 1.8 1.1 1.6 1.5 1.8 1.3 4.2 7.1 11.8 12.1 11.7 13.1 15.7 19.6 21.1 18.8 23.4 20.3 17.3
17.9 22.0 21.8 19.3 15.8 14.0 14.0 15.2 15.4 11.1 8.3 7.9 6.1 5.8 4.6 4.8 3.9 2.4 4.0 3.9 2.3 3.1 5.4 8.3 11.2 11.3 11.9 13.1 13.4 18.7 22.6 19.1 21.5 20.0 18.1
18.1 20.9 19.6 15.2 14.4 16.4 16.2 13.9 11.5 9.9 9.0 8.1 7.2 7.2 7.7 7.7 6.9 4.4 7.1 7.2 6.0 6.3 6.3 7.4 9.4 10.6 12.3 13.1 13.8 18.5 19.8 16.7 19.0 20.0 20.7
17.6 17.9 15.9 15.3 16.8 18.4 16.3 13.3 10.5 10.2 9.8 9.9 9.4 9.9 9.5 9.1 8.5 5.9 7.9 8.6 8.4 7.2 6.5 7.6 9.1 10.0 12.3 13.1 13.9 16.8 17.2 17.5 17.9 17.3 17.8
16.6 16.2 16.0 18.4 19.0 17.5 14.7 11.9 11.5 11.4 11.3 10.8 10.5 10.7 10.0 9.9 8.6 6.3 7.4 9.5 10.4 9.3 8.1 8.5 10.9 11.2 12.4 13.3 14.3 16.4 18.1 18.5 18.6 19.9 21.9
17.4 16.6 16.1 17.9 19.1 16.3 13.1 11.9 12.3 12.2 12.1 11.5 11.1 10.6 10.5 10.5 7.9 5.3 5.5 8.8 12.0 12.1 11.7 11.5 12.4 12.8 12.6 13.2 14.3 16.7 19.9 19.9 19.9 22.3 23.6
19.0 17.9 17.0 14.6 14.7 13.7 12.0 12.2 13.1 12.8 12.2 10.4 9.7 10.1 10.2 9.4 6.3 3.7 2.9 6.8 10.9 11.5 11.8 12.1 12.6 13.1 12.9 13.1 14.1 17.2 20.4 20.4 20.0 22.1 22.2
18.0 19.5 17.2 13.9 12.1 11.6 11.9 13.1 13.4 13.0 12.2 11.2 10.4 9.5 8.2 7.1 5.0 2.4 3.1 6.3 8.3 8.4 8.7 11.0 12.7 13.1 13.1 12.7 13.8 17.4 20.1 19.3 19.4 21.9 20.8
16.9 16.3 17.7 14.0 11.5 11.6 12.9 13.1 11.8 11.5 11.1 9.5 10.6 9.5 7.6 6.3 4.1 1.7 4.5 6.5 7.0 8.7 8.5 11.0 12.2 12.9 13.6 13.0 13.7 16.7 18.8 19.2 20.6 21.8 20.7
14.9 18.6 14.8 13.3 11.3 12.6 13.9 12.7 11.0 10.2 9.8 9.4 10.0 7.7 5.8 4.2 2.2 0.8 2.9 4.8 6.4 9.1 10.1 9.3 11.6 12.9 13.9 14.3 14.5 15.4 16.6 18.1 21.2 22.0 19.1
12.4 12.1 15.9 12.3 11.1 13.1 14.1 13.1 12.5 10.7 8.5 10.9 8.2 6.3 3.6 1.8 1.1 -0.8 1.0 2.3 4.5 6.8 9.7 10.1 10.3 12.1 13.3 14.9 15.1 15.1 16.0 16.1 19.3 18.3 18.1
14.4 11.2 12.3 11.3 11.9 13.2 14.0 13.1 12.6 11.5 10.3 9.8 6.9 4.2 1.5 1.1 1.0 -0.8 1.1 1.1 2.7 5.8 8.1 11.1 10.1 12.1 13.1 14.5 15.1 15.1 16.1 16.3 17.1 18.0 20.8
11.8 11.1 11.2 11.3 12.4 13.7 13.5 12.8 11.1 9.8 10.8 8.6 5.7 2.9 1.1 1.1 0.9 -0.2 1.1 1.1 1.4 4.1 7.3 10.1 10.1 10.7 12.6 14.2 15.1 15.1 15.9 17.1 17.1 17.5 25.1
11.2 11.1 11.1 11.4 12.7 13.8 13.1 12.5 10.1 8.9 10.3 7.4 4.4 1.9 1.1 1.1 0.5 -0.9 1.1 1.1 1.3 2.6 5.7 8.7 10.6 9.8 12.5 14.3 15.1 15.1 15.4 17.0 17.2 17.6 21.7
12.0 11.1 11.1 11.5 12.3 12.9 13.1 12.7 10.7 9.1 10.0 7.1 3.8 1.2 1.1 0.4 -1.1 -1.4 0.1 0.9 1.1 2.2 5.6 8.3 10.3 9.4 12.3 13.4 14.7 15.1 15.4 16.5 18.3 20.1 20.0
14.3 11.6 11.1 11.6 12.1 12.0 11.8 11.3 9.7 8.9 9.1 6.8 3.4 1.1 1.1 -0.4 -1.8 -1.1 -1.2 0.1 1.1 2.3 4.9 7.7 9.8 10.1 12.6 13.8 14.8 15.1 15.4 16.2 16.8 17.8 19.2
15.0 12.0 11.1 11.2 12.2 12.2 11.1 10.2 9.1 9.0 8.3 6.1 3.0 1.1 1.1 -0.9 -1.7 -0.9 -1.6 -0.4 1.1 2.5 5.0 7.1 9.1 10.5 12.7 14.6 15.1 15.1 15.5 16.9 19.9 23.9 22.6
12.5 11.4 11.1 11.1 11.9 12.2 11.8 11.3 10.0 10.3 9.3 6.3 3.2 1.4 1.1 -0.9 -1.8 -1.7 -1.7 -0.0 1.1 2.3 4.8 8.3 10.0 10.7 12.8 14.6 15.4 15.3 15.5 16.6 17.1 20.8 25.8
12.6 11.1 10.4 10.9 11.8 12.1 12.1 11.4 10.4 9.9 9.2 7.0 3.9 1.0 0.9 -0.0 -0.3 -0.8 -0.4 0.7 1.1 3.1 5.4 8.7 9.6 10.5 13.0 14.4 15.3 15.3 15.3 17.4 17.7 19.6 21.6
16.5 11.8 10.3 10.9 11.4 11.5 11.6 11.5 10.3 9.1 8.5 7.4 4.7 0.9 0.3 0.7 1.0 0.3 0.9 1.1 1.1 3.5 6.4 8.6 8.5 9.8 12.2 13.8 14.5 15.0 15.6 19.1 19.6 17.7 19.4
16.9 12.4 10.2 10.3 11.1 11.7 11.6 12.1 10.9 9.4 10.2 8.3 5.4 2.2 0.3 0.4 0.5 0.2 0.6 0.8 1.4 4.6 7.7 10.5 8.5 9.8 11.2 13.7 13.7 14.6 15.1 16.9 18.9 17.5 20.2
13.1 10.2 10.1 10.1 10.4 11.5 11.6 12.1 12.1 12.9 12.2 9.2 7.0 4.7 0.9 0.1 0.1 0.1 0.1 0.7 3.4 6.1 8.9 11.0 9.8 11.4 12.3 14.0 12.8 14.0 15.0 17.5 20.7 19.3 18.5
14.6 10.1 10.1 10.8 14.6 12.2 11.2 11.7 11.4 11.5 12.5 10.0 7.9 5.8 3.2 1.4 0.6 0.2 1.0 2.8 5.4 7.4 9.1 8.4 10.2 12.1 13.1 13.5 12.6 14.1 14.8 16.3 20.1 18.1 16.4
16.9 16.6 9.2 10.2 13.1 11.3 11.1 11.0 10.3 9.7 10.3 10.9 9.6 7.3 4.6 3.3 2.0 1.0 3.5 5.2 6.7 9.5 10.7 8.2 9.6 12.0 12.0 13.0 12.8 14.1 14.4 17.3 19.7 17.9 16.9
19.3 16.9 9.7 9.5 10.8 10.6 10.8 11.1 11.2 11.3 10.5 8.8 8.7 8.5 4.8 3.8 2.6 1.7 4.4 6.2 7.9 9.9 8.0 11.0 11.7 11.9 11.3 12.0 12.4 13.8 14.6 16.8 17.0 17.3 18.8
16.3 12.4 8.3 9.7 11.8 11.2 10.0 10.9 11.5 11.7 9.9 7.4 8.6 10.2 6.8 7.0 3.5 1.4 2.3 4.3 7.3 7.1 8.4 11.4 12.1 11.8 11.3 11.8 12.4 13.6 15.0 15.9 16.4 16.8 18.4
16.9 12.5 8.5 9.3 12.5 12.1 9.1 10.0 11.3 11.4 9.3 8.0 10.0 9.4 8.3 9.2 4.6 1.7 2.2 4.3 8.2 7.4 7.3 10.4 11.8 11.3 11.3 11.8 12.5 14.2 17.1 18.5 17.8 19.5 21.1
11.3 8.1 7.3 8.0 10.2 10.7 8.7 8.6 9.8 9.9 9.3 9.6 10.6 8.9 7.9 9.3 4.9 2.7 2.2 4.2 8.6 8.2 7.6 9.3 10.8 10.8 10.8 11.3 13.0 15.7 17.5 20.2 23.2 23.9 22.1
7.4 7.1 10.0 9.0 9.2 9.2 8.1 8.1 8.1 7.3 7.0 7.1 9.2 8.8 8.0 9.0 4.6 3.7 2.5 4.9 8.4 9.0 8.5 7.7 9.2 10.2 10.3 13.0 15.0 17.1 17.8 22.3 25.6 23.0 22.2
7.6 6.4 13.4 14.3 14.9 11.8 8.6 11.0 10.7 7.7 6.4 6.1 6.4 6.6 6.1 5.6 3.2 3.6 3.0 4.6 6.6 7.7 7.4 7.1 8.1 9.2 9.9 15.4 17.2 15.3 14.3 21.0 25.9 24.1 23.0
11.2 7.5 7.6 8.6 11.9 13.6 9.8 14.5 16.0 11.7 8.8 5.6 5.2 4.6 3.8 2.2 1.7 2.8 3.1 4.1 6.4 6.2 5.4 6.0 7.7 8.9 9.4 14.9 17.6 16.4 14.7 15.7 21.8 26.9 25.5
10.0 9.9 8.6 6.2 7.1 9.6 11.4 16.1 14.8 9.6 10.5 5.6 4.3 3.4 2.5 1.2 1.1 2.1 2.4 5.9 11.6 7.1 6.1 7.6 10.1 8.7 9.5 13.0 14.7 14.8 15.4 17.1 17.1 18.5 20.6
9.3 11.9 11.3 6.9 7.9 6.4 13.3 17.0 12.5 5.8 5.2 6.2 13.0 6.3 1.4 1.1 1.1 1.1 1.1 10.9 18.9 12.2 7.2 11.4 9.6 8.2 11.1 13.9 15.8 16.8 17.2 19.2 17.4 15.4 18.2
10.1 11.3 15.8 12.3 8.1 6.8 11.8 14.0 14.8 9.3 7.5 14.2 15.6 11.5 1.1 1.1 1.1 1.1 2.3 15.8 18.8 11.0 7.4 11.1 8.3 8.3 12.2 14.8 19.5 23.2 17.1 14.1 20.0 20.8 24.0
"""
D = np.array([[float(v) for v in l.split()] for l in DSM.strip().splitlines()])
COL = pnoa_colour("Q648075", -85, -85, 85, 85, 0.25)


def world(x, z):
    """From the frame of the ellipse to that of the model."""
    return x * CT + z * ST_, -x * ST_ + z * CT - 1.0


def dsm(x, z):
    fx, fz = np.clip((x + 85) / 5, 0, 33.99), np.clip((z + 85) / 5, 0, 33.99)
    i, j = int(fz), int(fx)
    a, b = fz - i, fx - j
    return D[i, j] * (1 - a) * (1 - b) + D[i + 1, j] * a * (1 - b) + D[i, j + 1] * (1 - a) * b + D[i + 1, j + 1] * a * b


def pt(t, d):
    """d metres inside the outer face at the parameter t (0 = +x, 90° = +z)."""
    nx, nz = EA * math.cos(t), EB * math.sin(t)
    k = math.hypot(nx, nz)
    return EB * math.cos(t) - d * nx / k, EA * math.sin(t) - d * nz / k


def stone(x, z, k=1.0):
    """The colour of the orthophoto there, brought to that of the photographs."""
    c = COL(*world(x, z))
    return np.clip(0.45 * c * 1.32 + 0.55 * CONC, 0.4, 0.95) * k


def hz(x, z):
    """Height of the ruin: the lidar surface, without the trees outside."""
    X, Z = world(x, z)
    r = math.hypot(x / EB, z / EA)
    lim = 15.8 if x > 0 else 13.0
    if abs(z) > 45:
        lim = 12.0
    return min(dsm(X, Z), lim if r < 0.93 else lim - 1.0)


def smooth(t, d, w=0.09):
    return (hz(*pt(t - w, d)) + 2 * hz(*pt(t, d)) + hz(*pt(t + w, d))) / 4


def lims(d):
    """The angles of each half that stay clear of the passages of the long axis."""
    t = math.pi / 2
    while pt(t, d)[0] < GAL + 1.35:
        t -= 0.002
    return t


FOSSA = [(-10.0, -11.6), (-2.45, -11.6), (-2.45, -31.0), (1.85, -31.0), (1.85, -11.6), (9.6, -11.6), (9.6, 10.4), (2.3, 10.4), (2.3, 24.0), (-1.5, 24.0), (-1.5, 10.4), (-10.0, 10.4)]


def arena():
    n = 72
    ring = [pt(2 * math.pi * k / n, D_AR - 0.4) for k in range(n)]
    A.deck("hormigon_tierra", ring, 0.0, SAND, [FOSSA])
    P = FOSSA if A.ring_area(FOSSA) > 0 else FOSSA[::-1]
    A.deck("losas", P, -3.6, PAVE * 0.72)
    for a, b, L in A.sides(P):
        with A.side(b, a):                                   # the brick walls of the pit, with their piers and black copings
            A.rect("ladrill", -L / 2, L / 2, -3.7, -0.35, BRK, 0)
            m = max(1, round(L / 3.4))
            for k in range(1, m):
                u = -L / 2 + L * k / m
                A.bx("ladrill", u - 0.45, u + 0.45, -3.7, -0.35, 0, 0.45, BRK * R.uniform(0.92, 1.05), "xXZ")
                A.bx("mamposter", u - 0.5, u + 0.5, -0.4, R.uniform(0.0, 0.3), -0.1, 0.5, BLACK, "xXzZYy")
            u = -L / 2
            while u < L / 2 - 0.1:
                w = min(R.uniform(0.9, 1.7), L / 2 - u)
                h = R.uniform(0.12, 0.42)
                A.bx("mamposter", u + 0.02, u + w - 0.02, -0.38, h, -R.uniform(0.7, 0.95), R.uniform(0.0, 0.09), BLACK * R.uniform(0.9, 1.25), "xXzZYy")
                u += w
    for x in (-2.3, 2.2):
        for z in (-8.0, -4.2, 0.6, 4.4):
            h = R.uniform(-0.9, -0.45)
            A.bx("ladrill", x - 0.68, x + 0.68, -3.6, h, z - 0.68, z + 0.68, BRK, "xXzZ")
            for s in (-1, 1):
                A.bx("mamposter", x + s * 0.36 - 0.35, x + s * 0.36 + 0.35, h, h + R.uniform(0.55, 0.95), z - 0.74, z + 0.74, BLACK * R.uniform(0.95, 1.2), "xXzZYy")
    A.bx("madera", -2.6, 2.0, 0.02, 0.14, -31.4, -29.2, WOOD * 1.4, "xXzZYy")      # the footbridge over the long arm
    for z in (-31.4, -29.2):
        for x in np.linspace(-2.5, 1.9, 5):
            A.bx("hierro", x - 0.025, x + 0.025, 0.14, 1.1, z - 0.025, z + 0.025, IRON * 3, "xXzZ")
        for y in (0.6, 1.08):
            A.bx("hierro", -2.5, 1.9, y, y + 0.05, z - 0.02, z + 0.02, IRON * 3, "zZYy")


def cave(t, d, y, w, h, deep=1.1, rim=0.4):
    """A broken opening in the stands: a dark mouth in a ragged frame, facing the arena."""
    a, b = pt(t + 0.02, d), pt(t - 0.02, d)
    if math.dist(a, (0, 0)) < 1:
        return
    m = pt(t, d)
    e = np.array(b) - np.array(a)
    e /= np.linalg.norm(e)
    a, b = (m[0] - e[0], m[1] - e[1]), (m[0] + e[0], m[1] + e[1])
    n = (-(b[1] - a[1]), b[0] - a[0])
    if n[0] * m[0] + n[1] * m[1] > 0:
        a, b = b, a
    c = stone(*m)
    with A.side(a, b):
        o = A.op(0, w, y, y + h, w / 2 * 0.8)
        W = w / 2 + rim
        A.wall("mamposter", -W, W, y - 0.4, y + h + rim * 0.8, c, 0.35, [o])
        A.recess("mamposter", o, deep, c * 0.7, (0.10, 0.09, 0.08), 0.35)
        for s in (-1, 1):
            A.add("mamposter", [(s * W, y - 0.4, 0.35), (s * W, y + h + rim * 0.8, 0.35), (s * (W + 0.3), y + h + rim * 0.4, -2.2), (s * (W + 0.3), y - 0.4, -2.2)], c * 0.95, (s, 0, 0))
        A.add("mamposter", [(-W, y + h + rim * 0.8, 0.35), (W, y + h + rim * 0.8, 0.35), (W + 0.3, y + h + rim * 0.4, -2.4), (-W - 0.3, y + h + rim * 0.4, -2.4)], c * 1.05, (0, 1, 0))


def stands(side):
    """One half of the stands: the wall of the arena and the worn rows up to the second walk."""
    n = 64
    tm = lims(D_AR)
    T0 = np.linspace(-tm, tm, n + 1)
    f = (lambda t: t) if side > 0 else (lambda t: math.pi - t)
    doors = {4, 11, 24, 39, 52, 59} if side > 0 else {5, 12, 27, 38, 51, 58}
    for k in range(n):                                       # the wall of the arena, of upright slabs
        a, b = pt(f(T0[k]), D_AR), pt(f(T0[k + 1]), D_AR)
        L = math.dist(a, b)
        p, q = (a, b) if side < 0 else (b, a)
        n_ = (-(q[1] - p[1]), q[0] - p[0])
        if n_[0] * p[0] + n_[1] * p[1] > 0:
            p, q = q, p
        top = Y_POD - R.uniform(0.0, 0.3)
        c = ASHL * R.uniform(0.84, 1.03)
        with A.side(p, q):
            if k in doors:
                o = A.op(0, 1.25, 0, 2.15, 0.35)
                A.wall("arenisca", -L / 2, L / 2, -1.0, top, c, 0, [o])
                A.recess("arenisca", o, 1.3, c * 0.75, (0.10, 0.09, 0.08))
            else:
                A.rect("arenisca", -L / 2, L / 2, -1.0, top, c, 0)
            A.bx("mamposter", -L / 2, L / 2, top - 0.02, top + R.uniform(0.1, 0.3), -1.25, R.uniform(0.02, 0.12), BLACK * R.uniform(1.0, 1.3), "xXZY")
    rows = [("i", i) for i in range(7)] + [("w", 0)] + [("m", i) for i in range(15)]
    tw = lims(D_P2)
    seg = 72
    U = np.linspace(-1, 1, seg + 1)

    def top_at(t):
        return min(max(smooth(t, D_P2 + 0.5), 5.4), 11.8)
    ds = [D_ST - (D_ST - D_P1) * i / 7 for i in range(8)] + [D_P1 - 1.5 - (D_P1 - 1.5 - D_P2) * i / 15 for i in range(16)]
    jit = np.zeros(seg)
    cur = np.full(seg, Y_POD - 0.1)
    for r in range(len(rows)):
        d0, d1 = ds[r], ds[r + 1]
        ta, tb = lims(d0), lims(d1)
        new = 0.72 * jit + R.normal(0, 0.1, seg)
        for k in range(seg):
            t0, t1, s0, s1 = f(U[k] * ta), f(U[k + 1] * ta), f(U[k] * tb), f(U[k + 1] * tb)
            tm_ = (t0 + t1) / 2
            Yt = top_at(tm_)
            def level(i, j):                                 # the surface of row i, worn
                q = Y_POD + 0.1 + (Yt - Y_POD - 0.1) * ((i + 1) / 24) ** 0.96
                return q + max(-0.38, min(0.26, j))
            y0 = cur[k]
            y1 = cur[k] = max(level(r, new[k]), y0 + 0.05)
            a, b, c_, e = pt(t0, d0), pt(t1, d0), pt(s1, d1), pt(s0, d1)
            m = ((a[0] + c_[0]) / 2, (a[1] + c_[1]) / 2)
            c = stone(*m, R.uniform(0.9, 1.08))
            nx = (-m[0], 0.0, -m[1])
            j0, j1 = R.uniform(-0.1, 0.06, 2)
            A.add("rock", [(a[0], y0 - 0.25, a[1]), (b[0], y0 - 0.25, b[1]), (b[0], y1 + j0, b[1]), (a[0], y1 + j1, a[1])], c * 0.86, nx)
            A.add("rock", [(a[0], y1 + j1, a[1]), (b[0], y1 + j0, b[1]), (c_[0], y1 + 0.06, c_[1]), (e[0], y1 + 0.06, e[1])], c, (0, 1, 0))
            if r == len(rows) - 1:
                A.add("rock", [(c_[0], y1 - 0.3, c_[1]), (e[0], y1 - 0.3, e[1]), (e[0], y1 + 1.0, e[1]), (c_[0], y1 + 1.0, c_[1])], c * 0.85, nx)
        jit = new
    for u in (-0.84, -0.6, -0.2, 0.22, 0.62, 0.86):          # the broken mouths of the passages
        t = f(u * lims(D_P1 - 2.5) + R.uniform(-0.02, 0.02))
        Yt = top_at(t)
        cave(t, D_P1 - 1.6, Y_POD + (Yt - Y_POD) * 7.2 / 24, 1.3, 1.7, 0.9, 0.35)
    for u in (-0.9, -0.55, -0.32, 0.05, 0.3, 0.7):
        t = f(u * tw)
        Yt = top_at(t)
        cave(t, D_P2 + 1.2, Yt - 0.9, 1.9, 1.9, 1.2, 0.6)


def ruin(side):
    """The fallen upper stands and their vaults: the lidar surface, broken up as the orthophoto shows."""
    n, nd = 118, 11
    f = (lambda t: t) if side > 0 else (lambda t: math.pi - t)
    V, H, C = [], [], []
    for j in range(nd + 1):
        d = D_P2 + 0.05 - (D_P2 - 0.0) * j / nd
        tm = lims(d)
        for i in range(n + 1):
            t = f(-tm + 2 * tm * i / n)
            x, z = pt(t, d)
            if 0 < j < nd and 0 < i < n:
                x += R.uniform(-0.45, 0.45); z += R.uniform(-0.45, 0.45)
            y = hz(x, z)
            lum = float(np.mean(COL(*world(x, z))))
            if j == 0:
                y = min(max(smooth(t, D_P2 + 0.5), 5.4), 11.8) + R.uniform(0.3, 1.0)
            elif j < nd:
                y += 1.5 * (noise3(np.array([[x, 0.0, z]]), 0.33, 5)[0] - 0.5) + 2.2 * (lum - 0.55) + R.uniform(-0.25, 0.25)
            else:
                y = max(TH(*world(x, z)) - 0.8, -1.5)
            V.append((x, y, z)); C.append(stone(x, z, R.uniform(0.9, 1.06)))
    V, C = np.array(V), np.array(C)
    W = n + 1
    for j in range(nd):
        for i in range(n):
            a = j * W + i
            q = [a, a + 1, a + W + 1, a + W]
            if j == nd - 1:
                m = V[q].mean(0)
                A.add("mamposter", [tuple(V[k]) for k in q], C[q].mean(0) * 0.95, (m[0], 0.4 * abs(m[0]), m[2]))
            else:
                for tr in (([a, a + 1, a + W + 1], [a, a + W + 1, a + W]) if (i + j) % 2 else ([a, a + 1, a + W], [a + 1, a + W + 1, a + W])):
                    A.add("rock", [tuple(V[k]) for k in tr], C[tr].mean(0) * R.uniform(0.93, 1.05), (0, 1, 0))
    # what still stands of the radial walls of the vaults, longer towards the two ends
    for k in range(34):
        u = -0.985 + 1.97 * k / 33
        t = f(u * lims(10))
        end = abs(math.sin(t))
        if side > 0 and end < 0.75 and R.random() < 0.72:
            continue
        d0 = R.uniform(1.5, 5.0)
        d1 = R.uniform(9, 16)
        for q in range(4):
            if R.random() < 0.25:
                continue
            p0, p1 = pt(t, d0 + (d1 - d0) * q / 4), pt(t, d0 + (d1 - d0) * (q + 1) / 4)
            m = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            h = hz(*m)
            c = stone(*m, R.uniform(0.92, 1.08))
            y1 = h + R.uniform(0.3, 1.0) + 1.3 * max(0, end - 0.75) * 4 * R.random()
            L = math.dist(p0, p1)
            with A.side(p0, p1):
                g = R.uniform(-0.25, 0.25, 4)
                A.slab("mamposter", [(-L / 2 - 0.1, h - 2.5), (L / 2 + 0.1, h - 2.5), (L / 2 + 0.1, y1 + g[0]), (L * 0.15, y1 + g[1] * 1.6), (-L / 2 - 0.1, y1 + g[2])], -0.55, 0.55, c)


def blocks():
    """Fallen pieces of the vaults, where the orthophoto shows a shadow; the sun comes from -x and +z."""
    from PIL import Image
    n = 0
    cand = []
    for x in np.arange(-60, 61, 2.4):
        for z in np.arange(-71, 72, 2.4):
            r = math.hypot(x / EB, z / EA)
            if not 0.72 < r < 0.965 or abs(x) < 5.4 and abs(z) > 30:
                continue
            G_ = [float(np.mean(RAW(*world(x + a, z + b)))) for a in (-0.7, 0, 0.7) for b in (-0.7, 0, 0.7)]
            cand.append((float(np.mean(G_)), x, z))
    cand.sort()
    for lum, x, z in cand[:135]:
        x, z = x - 1.0 + R.uniform(-0.4, 0.4), z + 0.9 + R.uniform(-0.4, 0.4)
        end = abs(z) > 38
        r = R.uniform(0.9, 1.9) * (1.2 if end else 0.85)
        c = stone(x, z, R.uniform(0.92, 1.08))
        A.boulder("rock", x, hz(x, z) - 0.25 * r, z, r, c, int(1000 + n), 8, (1.15, R.uniform(0.65, 1.1), 0.95))
        n += 1
    for sx, z, r, k in ((-1, -46, 3.0, 1.5), (1, -48.5, 2.8, 1.25), (-1, -57, 3.1, 1.0), (1, -62, 3.0, 1.2), (-1, 44, 3.2, 1.35), (1, 45, 2.6, 1.3), (-1, 55, 2.9, 1.1), (1, 57, 2.4, 1.0)):
        x = sx * (GAL + 1.6 + r)                             # the great masses on both sides of the gates
        A.boulder("rock", x, hz(x, z) - 0.8, z, r, stone(x, z), int(77 + z), 9, (0.95, 0.75 * k, 1.1))


def gates():
    for e in (-1, 1):
        z0, z1 = e * 33.6, e * 73.6
        A.up("losas", [(-GAL, 0.03, z0), (GAL, 0.03, z0), (GAL, YG[e], z1), (-GAL, YG[e], z1)], PAVE)
        for s in (-1, 1):
            z = z0
            k = 0
            while abs(z) < 73.0:
                w = R.uniform(2.3, 4.2) if k % 2 else R.uniform(1.2, 2.2)                    # piers of ashlar and the walls between them
                zz = z + e * w
                m = (z + zz) / 2
                g = YG[e] * (abs(m) - 33.6) / 40
                h = (R.uniform(2.6, 5.2) if k % 2 == 0 else R.uniform(2.3, 4.2)) * (1 if abs(m) < 62 else 0.62)
                x0 = GAL - (0.45 if k % 2 == 0 else 0.0)
                c = ASHL * R.uniform(0.86, 1.03)
                A.bx("sillares" if k % 2 == 0 else "arenisca", min(s * x0, s * (GAL + 1.5)), max(s * x0, s * (GAL + 1.5)), g - 1.5, g + h, min(z, zz), max(z, zz), c, "xXzZY")
                if k % 2 == 1 and k % 4 == 1 and abs(m) < 60:  # arched doors into the galleries
                    with A.at(-90 if s > 0 else 90, s * GAL, m):
                        o = A.op(0, 1.3, g, g + 2.1, 0.65)
                        A.flat("arenisca", [(-0.65, g), (0.65, g), (0.65, g + 1.45), (0.4, g + 1.95), (0, g + 2.1), (-0.4, g + 1.95), (-0.65, g + 1.45)], (0.11, 0.10, 0.09), 0.02)
                        A.band("arenisca", o, 0.35, c * 1.06, 0.06)
                if k % 2 == 0 and R.random() < 0.45:
                    A.bx("arenisca", min(s * (x0 - .08), s * (GAL + 1.55)), max(s * (x0 - .08), s * (GAL + 1.55)), g + h, g + h + 0.35, min(z, zz) - 0.08, max(z, zz) + 0.08, c * 0.9, "xXzZYy")
                z, k = zz, k + 1


def main():
    global TH, YG, RAW
    TH = terrain_height("Q648075")
    from PIL import Image
    import json
    p = Path(__file__).resolve().parent / "Q648075_pnoa.jpg"
    im = np.asarray(Image.open(p).convert("RGB"), float) / 255.0
    b = json.loads(p.with_suffix(".json").read_text("utf-8"))
    import ground_fill as GF
    meta = GF._meta("Q648075")

    def RAW(x, z):
        la, lo = GF._to_ll(meta, np.asarray(x, float), np.asarray(z, float))
        i = int(np.clip((lo - b["W"]) / (b["E"] - b["W"]) * im.shape[1], 0, im.shape[1] - 1))
        j = int(np.clip((b["N"] - la) / (b["N"] - b["S"]) * im.shape[0], 0, im.shape[0] - 1))
        return im[j, i]
    YG = {e: float(np.clip(TH(*world(0, e * 73.6)), -0.5, 3.0)) for e in (-1, 1)}
    print("gates", YG)
    with A.at(TILT, 0, -1.0):
        arena()
        for s in (1, -1):
            stands(s); ruin(s)
        blocks(); gates()
    ring = [world(*pt(2 * math.pi * k / 40, -0.5)) for k in range(40)]
    A.save("Q648075", ring, vary=0.1, freq=0.2,
           join=dict(sillares="arenisca", losas="mamposter", ladrill="mamposter", madera="hierro"))


if __name__ == "__main__":
    main()
