"""
Capilla Real de Granada (Q429192) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the burial chapel of the Catholic Monarchs, by Enrique Egas (1505–1517). Public domain.

Plan from OpenStreetMap relation 20774141 and its roof parts (© OpenStreetMap contributors, ODbL); the walls shared
with the cathedral, the Lonja and the house behind are the same OSM nodes, so the neighbours fit; roofs from the PNOA
orthophoto (IGN); heights scaled on photographs of Wikimedia Commons (see meta.json). The side of Calle Oficios looks
to +Z (137.2°). The Lonja, the cathedral and the Sagrario are elements of their own and are not modelled here.

    python model_sources/Q429192_capilla_real_de_granada.py   -> models/Q429192/model.glb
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

NAVE = [(-28.89, 1.7), (-29.02, -13.11), (-1.17, -13.23), (-1.21, -17.07), (9.7, -17.21), (9.92, -16.51),
        (10.8, -16.37), (10.76, -14.56), (18.02, -14.74), (20.16, -13.3), (20.84, -10.22), (21.39, 0.66),
        (21.39, 1.89), (14.04, 1.88), (7.87, 1.83), (7.97, 6.29), (-2.7, 6.35), (-2.79, 1.41)]
CHAPELS = [(-2.66, 8.78), (-2.7, 6.35), (-2.79, 1.41), (-28.89, 1.7), (-28.85, 5.97), (-22.53, 5.91), (-19.34, 5.8),
           (-19.25, 9.05)]
SACRISTY = [(-2.4, 21.04), (-2.39, 19.42), (-2.37, 17.11), (-2.66, 8.78), (-2.7, 6.35), (7.97, 6.29), (14.09, 6.26),
            (21.39, 6.3), (21.38, 12.37), (21.38, 17.92), (21.37, 21.14)]
P4440 = [(14.09, 6.26), (14.04, 1.88), (21.39, 1.89), (21.39, 6.3)]
TURRET = [(-4.74, 19.48), (-4.8, 17.17), (-2.37, 17.11), (-2.39, 19.42)]
# the neighbours (their walls touch ours): cathedral, Lonja, the building on the north-east
NEIGHBOURS = [
    [(27.71, -14.89), (20.16, -13.3), (18.02, -14.74), (10.76, -14.56), (10.8, -16.37), (9.92, -16.51), (9.7, -17.21),
     (-1.21, -17.07), (-1.17, -13.23), (-29.02, -13.11), (-37.26, -13.07), (-77.16, -12.64), (-78.24, -77.14),
     (-17.12, -87.02), (47.26, -48.15), (30.7, -16.75)],
    [(-22.53, 5.91), (-22.41, 12.9), (-22.28, 20.13), (-22.23, 23.08), (-36.9, 23.42), (-37.26, -13.07),
     (-29.02, -13.11), (-28.89, 1.7), (-28.85, 5.97)],
    [(20.84, -10.22), (20.16, -13.3), (27.71, -14.89), (43.16, -9.84), (59.95, -3.82), (53.56, 14.63), (28.22, 6.42),
     (29.61, 2.35), (21.39, 0.66)],
]

R = np.random.default_rng(1505)
ST = arr((0.92, 0.865, 0.755))
CARVED = arr((0.93, 0.885, 0.785))
SHADE = arr((0.72, 0.665, 0.57))
C_ = "arenisca"
Y_NAVE, Y_CHAP, Y_SAC, Y_RIDGE = 21.0, 12.6, 14.0, 24.4


def inside(x, z, P):
    c = False
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            c = not c
    return c


def free(a, b, others=()):
    """Whether nothing stands against the outer face of the wall a-b."""
    L = math.dist(a, b)
    n = (-(b[1] - a[1]) / L, (b[0] - a[0]) / L)
    pts = [(a[0] + (b[0] - a[0]) * t + n[0] * 0.7, a[1] + (b[1] - a[1]) * t + n[1] * 0.7) for t in (0.5, 0.2 / L if L > 0.4 else 0.4, 1 - 0.2 / L if L > 0.4 else 0.6)]
    return not any(inside(x, z, N) for x, z in pts for N in list(NEIGHBOURS) + list(others))


def fleuron(u, y, s, w, c):
    """A carved bud: a stalk and three leaves, seen from both sides."""
    P = [(u - 0.1 * s, y), (u + 0.1 * s, y), (u + 0.16 * s, y + 0.3 * s), (u + 0.42 * s, y + 0.42 * s), (u + 0.2 * s, y + 0.62 * s), (u, y + s), (u - 0.2 * s, y + 0.62 * s), (u - 0.42 * s, y + 0.42 * s), (u - 0.16 * s, y + 0.3 * s)]
    A.slab("stone", P, w - 0.12, w, c)


def crest(u0, u1, y, k=1.0, w=0.1):
    """The openwork cresting: moulding with its row of balls, the band of rings with the letters F and Y, the buds."""
    c = CARVED
    A.cornice(C_, u0, u1, y - 0.55 * k, 0.4 * k, 0.32 * k, c, 0.0, True)
    A.bx(C_, u0, u1, y - 0.15 * k, y + 0.12 * k, w - 0.35, w, c, "xXzZY")
    n = max(1, round((u1 - u0) / (0.78 * k)))
    g = (u1 - u0) / n
    y0, y1 = y + 0.12 * k, y + 0.84 * k
    for i in range(n):
        u = u0 + (i + 0.5) * g
        r = 0.36 * k
        A.bx("stone", u - g / 2 - 0.05, u - g / 2 + 0.05, y0, y1, w - 0.22, w - 0.04, c, "xXzZ")
        for s in (1, -1):                                    # a ring with its letter, on both faces
            with A.at(0 if s > 0 else 180, 0, 0 if s > 0 else 2 * w - 0.26):
                A.ring("stone", s * u, (y0 + y1) / 2, r * 0.62, r * 0.98, c * 0.97, w - 0.08, 8)
        A.bx("stone", u - 0.045 * k, u + 0.045 * k, y0, y1, w - 0.17, w - 0.09, c * 0.92, "xXzZ")
        fleuron(u, y1 + 0.1 * k, 0.72 * k, w - 0.05, c * 1.02)
    A.bx("stone", u1 - 0.05, u1 + 0.05, y0, y1, w - 0.22, w - 0.04, c, "xXzZ")
    A.bx("stone", u0, u1, y1, y1 + 0.14 * k, w - 0.3, w + 0.02, c, "xXzZYy")
    for i in range(1, n, 5):                                 # the small pinnacles in it
        u = u0 + i * g
        A.prism("stone", 0.13 * k, 0.11 * k, y - 0.1, y1 + 0.55 * k, c, 4, u, w - 0.1, "t")
        A.prism("stone", 0.17 * k, 0.0, y1 + 0.5 * k, y1 + 1.35 * k, c * 1.03, 4, u, w - 0.1, "")


def big_pinnacle(x, z, y, s, h, ang=0.0):
    A.pinnacle("stone", x, z, y, s, h, CARVED, 0.4, True, 4, ang)
    if s > 0.5:
        for a in (45, 135, 225, 315):
            t = math.radians(a + ang)
            A.pinnacle("stone", x + 1.35 * s * math.cos(t), z + 1.35 * s * math.sin(t), y, 0.3 * s, h * 0.6, CARVED * 0.98, 0.45, False, 2, ang)


def gothic(u, sill, w, ap, y0=None):
    """The opening of a pointed window and its mouldings; returns its op()."""
    o = A.op(u, w, sill, ap)
    A.band(C_, o, 0.16, CARVED, 0.05)
    A.band(C_, A.op(u, w + 0.44, sill, ap + 0.24), 0.16, CARVED * 0.96, 0.16)
    A.bx(C_, u - w / 2 - 0.45, u + w / 2 + 0.45, sill - 0.25, sill, 0, 0.2, CARVED, "xXZYy")
    return o


def close(o, lights=2):
    u, w, y0, ap, _ = o
    A.recess(C_, o, 0.55, SHADE, (0.17, 0.20, 0.24), 0.0, 0.86, pmat="glass")
    w2 = w * 0.86
    for k in range(1, lights):
        x = u - w2 / 2 + k * w2 / lights
        A.bx("stone", x - 0.06, x + 0.06, y0, ap - 0.55 * w, -0.52, -0.4, CARVED * 0.95, "xXZ")
    for k in range(lights):
        x, r = u - w2 / 2 + (k + 0.5) * w2 / lights, w2 / lights / 2
        A.ring("stone", x, ap - 0.8 * w, r * 0.72, r, CARVED * 0.95, -0.42, 10)
    if lights > 1:
        A.ring("stone", u, ap - 0.42 * w, 0.14 * w, 0.21 * w, CARVED * 0.95, -0.42, 10)


def walls(ring, y0, y1, wins, k, crested=True, skip=lambda a, b: False, others=(), band=True):
    """The walls of a body: windows found by the side nearest to (x, z); cresting where they stand free."""
    for a, b, L in A.sides(ring):
        if skip(a, b):
            continue
        n = (-(b[1] - a[1]) / L, (b[0] - a[0]) / L)
        ops, small = [], []
        for x, z, sill, w, ap, li in wins:
            u = (x - (a[0] + b[0]) / 2) * (b[0] - a[0]) / L + (z - (a[1] + b[1]) / 2) * (b[1] - a[1]) / L
            d = (x - a[0]) * n[0] + (z - a[1]) * n[1]
            if abs(d) < 0.7 and abs(u) < L / 2 - w / 2:
                (ops if li else small).append((u, sill, w, ap, li))
        with A.side(a, b):
            Q = [gothic(u, s, w, ap) for u, s, w, ap, li in ops]
            P = [A.op(u, w, s, ap, 0) for u, s, w, ap, li in small]
            A.wall(C_, -L / 2, L / 2, y0, y1, ST, 0, Q + P)
            for o, q in zip(Q, ops):
                close(o, q[4])
            for o in P:
                A.recess(C_, o, 0.4, SHADE, DARK)
            f = free(a, b, others)
            if f and y0 < 0:
                A.bx(C_, -L / 2, L / 2, y0, 1.0, 0, 0.28, ST * 0.96, "xXZ")
                A.add(C_, [(-L / 2, 1.0, 0.28), (L / 2, 1.0, 0.28), (L / 2, 1.3, 0.0), (-L / 2, 1.3, 0.0)], ST, (0, 1, 1))
            if L > 1.2 and crested and (f or y1 > 16):
                crest(-L / 2, L / 2, y1 + 0.35 * k, k)


BUTT = [-21.6, -15.2, -9.0]


def chapel():
    nave = [((xa + xb) / 2, 1.6, 14.4, 2.2, 19.0, 2) for xa, xb in ((-28.4, -21.9), (-21.3, -15.5), (-14.9, -9.3), (-8.7, -3.0))]
    nave += [(x, -13.17, 16.6, 1.9, 19.4, 2) for x in (-25, -18.5, -12, -5.5)]
    nave += [(-28.95, -5.7, 13.2, 2.8, 18.8, 3), (2.6, 6.32, 14.6, 2.9, 19.4, 3), (4.2, -17.14, 15.2, 2.6, 19.4, 3), (21.1, -5.0, 14.6, 2.6, 19.2, 3)]
    walls(NAVE, 5.0, Y_NAVE, nave, 1.15, others=())
    A.deck("teja", G.up_ring(NAVE), Y_NAVE - 0.05, TILE * 0.9)
    walls(CHAPELS, -1.5, Y_CHAP, [(-12.3, 8.93, 5.0, 1.7, 8.2, 2), (-4.3, 8.8, 4.2, 0.95, 6.3, 1), (-15.8, 8.98, 1.6, 0.45, 2.9, 0), (-10.6, 8.9, 9.0, 0.5, 10.4, 0)], 0.95, others=(NAVE, SACRISTY, P4440))
    A.deck("lead", G.up_ring(CHAPELS), Y_CHAP - 0.05, (0.60, 0.585, 0.56))
    sac = [(x, 21.1, 7.0, 1.35, 10.2, 1) for x in (0.5, 6.5, 12.5, 18.2)] + [(x, 21.1, 2.4, 0.55, 3.9, 0) for x in (0.5, 6.5, 12.5, 18.2)]
    sac += [(21.38, 9.0, 7.0, 1.35, 10.2, 1), (21.38, 14.0, 7.0, 1.35, 10.2, 1), (-2.5, 13.0, 6.2, 1.3, 9.0, 1), (-2.6, 10.6, 1.8, 0.45, 3.2, 0)]
    walls(SACRISTY, -1.5, Y_SAC, sac, 1.0, others=(NAVE, CHAPELS))
    A.deck("lead", G.up_ring(SACRISTY), Y_SAC - 0.05, (0.60, 0.585, 0.56))
    walls(P4440, -1.0, Y_SAC - 1.5, [], 1.0, crested=False)
    A.tiled("ladrill", 14.1, 21.35, 1.95, 6.25, Y_SAC - 1.5, BRICK, [(15.3, 17.6, 3.0, 5.2)])
    G.body(TURRET, -1.5, 16.6, C_, ST, CARVED, C_)
    # tiled roofs behind the crestings
    for q, y, h, ins in (([(-28.6, 1.3), (20.6, 1.3), (20.6, -12.9), (-28.6, -12.9)], Y_NAVE + 0.1, 3.2, (0.5, None)),
                         ([(-0.9, -5.8), (-0.9, -16.7), (9.4, -16.7), (9.4, -5.8)], Y_NAVE + 0.1, 3.1, (0, None)),
                         ([(-2.4, 6.0), (-2.4, -5.8), (7.6, -5.8), (7.6, 6.0)], Y_NAVE + 0.1, 3.0, (None, 0)),
                         ([(-1.9, 20.4), (20.9, 20.4), (20.9, 8.0), (-1.9, 8.0)], Y_SAC + 0.1, 3.0, (None, None))):
        G.roof(q, y, h, ins, TILE, over=0.05, eave=False)


def buttresses():
    for x, z in [(x, 1.1) for x in [-28.3] + BUTT + [-3.2]] + [(x, -12.6) for x in [-28.4] + BUTT] + [(-0.6, -16.4), (9.3, -16.5), (-2.1, 5.7), (7.3, 5.7), (19.5, -12.9), (20.3, -9.8), (20.8, 1.2), (14.6, -14.1)]:
        A.bx(C_, x - 0.5, x + 0.5, Y_NAVE - 2.5, Y_NAVE + 1.0, z - 0.5, z + 0.5, ST, "xXzZY")
        big_pinnacle(x, z, Y_NAVE + 1.0, 0.42, 4.6)
    for x, z in ((-19.0, 8.75), (-3.0, 8.45), (-28.4, 5.6), (-12.0, 8.7) ):
        big_pinnacle(x, z, Y_CHAP + 0.9, 0.3, 3.2)
    def butt(x0, x1, z0, z1, y, s=0.62, h=5.2):
        A.bx(C_, x0 - 0.12, x1 + 0.12, -1.5, 1.2, z0 - 0.12, z1 + 0.12, ST * 0.96, "xXzZY")
        A.bx(C_, x0, x1, 1.2, y, z0, z1, ST, "xXzZ")
        for k, d in ((0.0, 0.16), (-0.75, 0.1)):
            A.bx(C_, x0 - d, x1 + d, y + k - 0.22, y + k, z0 - d, z1 + d, CARVED, "xXzZyY")
        big_pinnacle((x0 + x1) / 2, (z0 + z1) / 2, y, s, h)
    for x in (4.0, 9.8, 15.4):
        butt(x - 0.65, x + 0.65, 21.0, 22.2, Y_SAC + 0.9, 0.42, 4.2)
    for z in (11.5, 16.6):
        butt(21.3, 22.4, z - 0.6, z + 0.6, Y_SAC + 0.9, 0.42, 4.2)
    butt(20.4, 22.3, 20.2, 22.1, Y_SAC + 1.2, 0.62, 5.6)      # the corners on the square, with their clusters
    butt(-4.75, -2.95, 17.2, 19.2, 16.8, 0.68, 6.4)
    butt(-2.95, -1.2, 19.9, 21.9, 16.2, 0.62, 5.8)


def portal():
    """The door on the forecourt: arch between columns and statues, entablature, three niches, and the tiled gable."""
    x, z = -7.3, 8.87
    c = CARVED
    with A.at(0, x, z):
        A.bx(C_, -2.75, 2.75, -0.5, 9.0, 0, 0.35, ST * 0.98, "xXZY")
        o = T.op("round", 0.0, 2.3, 0.0, 4.1, 9)
        A.flat("madera", T.outline(o), WOOD * 0.9, 0.38)
        for s in (-1, 1):
            for k in range(2):
                for j in range(6):
                    A.disc("hierro", s * (0.3 + 0.5 * k), 0.5 + 0.48 * j, 0.05, IRON * 2, 0.4, 5)
        A.rect("madera", -0.02, 0.02, 0, 4.0, WOOD * 0.4, 0.39)
        for k, (t, w) in enumerate(((0.2, 0.46), (0.42, 0.55), (0.62, 0.62))):
            T.arch("stone", o, t, c * (1.02 - 0.05 * k), 0.36 + 0.26 - 0.08 * k)
        for s in (-1, 1):
            u = s * 2.2
            A.bx("stone", u - 0.42, u + 0.42, 0, 1.3, 0.35, 1.0, c, "xXZY")
            A.bx("stone", u - 0.36, u + 0.36, 1.3, 4.5, 0.35, 0.6, c * 0.97, "xXZ")
            for d in (-0.3, 0.3):                            # colonnettes round a statue under its canopy
                A.prism("stone", 0.07, 0.07, 1.3, 4.5, c * 1.03, 6, u + d, 0.8, "")
            figure(u, 2.0, 0.75, 1.5)
            A.bx("stone", u - 0.25, u + 0.25, 1.75, 2.0, 0.5, 0.98, c, "xXZYy")
            A.prism("stone", 0.3, 0.05, 3.75, 4.35, c, 6, u, 0.75, "")
            u = s * 1.05                                     # the shields in the corners of the arch
            A.disc("stone", s * 1.35, 4.05, 0.22, c * 0.85, 0.58, 8)
        A.bx("stone", -2.75, 2.75, 4.5, 4.75, 0.35, 0.95, c, "xXZYy")
        A.bx("stone", -2.65, 2.65, 4.75, 5.15, 0.35, 0.8, c * 0.9, "xXZ")
        A.bx("stone", -2.85, 2.85, 5.15, 5.4, 0.35, 1.05, c * 1.03, "xXZYy")
        for k in range(12):
            A.disc("stone", -2.4 + k * 0.437, 4.95, 0.12, c * 1.05, 0.82, 6)
        for u, h in ((-1.35, 1.75), (0, 1.95), (1.35, 1.75)):    # the Virgin between the kings of arms
            A.rect("stone", u - 0.5, u + 0.5, 5.4, 5.4 + h + 0.25, SHADE, 0.38)
            figure(u, 5.65, 0.6, h - 0.45)
            A.bx("stone", u - 0.3, u + 0.3, 5.4, 5.65, 0.36, 0.85, c, "xXZY")
            for d in (-0.6, 0.6):
                A.bx("stone", u + d - 0.09, u + d + 0.09, 5.4, 5.4 + h + 0.25, 0.35, 0.68, c, "xXZ")
        A.bx("stone", -2.2, 2.2, 7.6, 7.85, 0.35, 0.85, c * 1.03, "xXZYy")
        A.flat("stone", [(-0.75, 7.85), (0.75, 7.85), (0.62, 8.6), (0.0, 9.1), (-0.62, 8.6)], c, 0.55)
        figure(0, 7.95, 0.62, 0.75)
        for s in (-1, 1):
            A.pinnacle("stone", s * 2.45, 0.62, 5.4, 0.17, 2.7, c, 0.5, True, 2)
            A.prism("stone", 0.16, 0.0, 7.85, 8.6, c, 5, s * 1.6, 0.6, "")
        # the gable of tiles over it on its wooden frame
        e, a, d = (3.05, 8.55), (0.0, 10.35), 1.75
        for s in (-1, 1):
            A.up("teja", [(s * e[0], e[1], 0), (s * e[0], e[1], d), (0, a[1], d), (0, a[1], 0)], TILE * 0.95)
            A.add("madera", [(s * e[0], e[1] - 0.12, 0), (s * e[0], e[1] - 0.12, d), (0, a[1] - 0.12, d), (0, a[1] - 0.12, 0)], WOOD * 0.8, (0, -1, 0))
            A.bar("madera", (s * e[0], e[1] - 0.05), (0, a[1] - 0.05), 0.24, WOOD * 0.7, d + 0.01)
            for k in range(5):
                f = (k + 0.5) / 5
                u, y = s * e[0] * (1 - f), e[1] + (a[1] - e[1]) * f - 0.2
                A.bx("madera", u - 0.06, u + 0.06, y - 0.1, y + 0.08, 0, d - 0.08, WOOD * 0.65, "xXZy")
        A.bx("losas", -2.6, 2.6, -0.5, 0.12, 0, 2.3, ST * 0.95, "xXZY")


def figure(u, y, w, h):
    c = CARVED * 1.04
    A.prism("stone", 0.2 * h / 1.5 + 0.03, 0.12 * h / 1.5 + 0.03, y, y + h * 0.82, c, 6, u, w)
    A.ball("stone", u, y + h * 0.9, w, 0.1 * h / 1.5 + 0.03, c, 6)


def yard():
    """The iron fence in the corner of the forecourt."""
    for a, b in (((-3.2, 13.4), (-3.2, 9.6)), ((-19.0, 9.6), (-13.5, 9.6))):
        L = math.dist(a, b)
        if L < 1:
            continue
        with A.side(a, b):
            A.bx(C_, -L / 2, L / 2, -0.6, 0.55, -0.15, 0.15, ST * 0.95, "xXzZY")
            for k in range(int(L / 0.22) + 1):
                u = -L / 2 + k * 0.22
                A.bx("hierro", u - 0.018, u + 0.018, 0.55, 2.0 + 0.12 * (k % 2), -0.018, 0.018, IRON, "xXzZ")
            for y in (0.8, 1.75):
                A.bx("hierro", -L / 2, L / 2, y, y + 0.05, -0.02, 0.02, IRON, "zZY")


def main():
    chapel(); buttresses(); portal(); yard()
    m = __import__("json").loads((Path(__file__).resolve().parent.parent / "models/Q429192/meta.json").read_text("utf-8"))
    A.save("Q429192", [tuple(p) for p in m["footprint"]], vary=0.12, freq=0.12)


if __name__ == "__main__":
    main()
