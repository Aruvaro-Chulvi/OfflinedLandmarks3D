"""
Real Basílica de San Francisco el Grande (Q2473884), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Francisco Cabezas (died 1773), continued by Antonio Pló and finished by Francesco Sabatini (died 1797),
1761–1784; public domain.

Measurements (see meta.json for the sources):
- Plan from OpenStreetMap: way 28702618 (the church) and its parts (rotunda of 19.3 m radius, vestibule with the convex front
  of 27.3 m radius, towers), ways 105547723, 253298714 and 253298716 (the convent).
- Heights: the cameras of two photographs («Main facade of the Basilica of San Francisco el Grande, Madrid 20180720.jpg» and
  «Basílica de San Francisco el Grande (Madrid) 02.jpg») solved together from the plan (28 points, 4 px of error), over the
  Plaza de San Francisco: string course 10.3 m, cornice of the front 20.7 m, cornice of the drum 29.8 m, foot of the lantern
  45.4 m, its cornice 53.7 m, ball 60.3 m; towers 38.7 m and 47.2 m with the ball. The IGN surface model (MDS 5 m) gives
  55 m for the cap of the lantern and 46 m for the top of the dome. (Wikipedia's 72 m for the cross are not borne out.)
- Chapel domes, lead buttresses and the roofs of the convent: PNOA orthophoto (IGN, CC BY 4.0) and MDS.
Estimated: windows of the inner sides of the convent, the statues (simplified figures).

Axes (docs/MODEL_SPEC.md): +Y up, the main façade faces +Z, +X to the north-north-west, origin on the ground at the centre of
the rotunda. y = 0 is the Plaza de San Francisco; the ground falls about 5 m to the west.

    python model_sources/Q2473884_san_francisco_el_grande.py   -> models/Q2473884/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, balustrade, ball, band, bx, column, curve, deck, fan, flat, hip, lat, limb, mould, op, pediment, person,  # noqa: E402
                     pilaster, pit, recess, rect, ring, save, side, strip, tiled, up, wall)

G = np.array((0.77, 0.765, 0.74))          # granite
GD = G * 0.9
Y = np.array((0.94, 0.89, 0.765))          # the yellow render
C = np.array((0.92, 0.895, 0.83))          # cream mouldings
W = np.array((0.90, 0.885, 0.84))          # the white ranges
BK = np.array((0.73, 0.635, 0.565))        # bare brick
TI = np.array((0.75, 0.59, 0.50))
LEAD = np.array((0.66, 0.69, 0.715))
SL = np.array((0.38, 0.40, 0.43))
GL = (0.25, 0.29, 0.32)
IRON = (0.17, 0.17, 0.18)
M = (0.86, 0.85, 0.81)
FND = -9.0
RD, E0, E1 = 19.3, 28.4, 31.2              # drum: radius, foot of the cornice, top of the parapet
RT = 12.0                                  # roofs of the chapel ring
P1, P2 = 10.3, 20.7                        # cornices of the front

pol = lambda r, a: (r * math.sin(math.radians(a)), r * math.cos(math.radians(a)))      # noqa: E731   angle from +z to +x


def pane(mat, o, c, w=0.0, d=0.35, bars=(2, 3), n=4):
    u, wd, y0, ap, r = recess(mat, o, d, np.asarray(c) * 0.9, GL, w, 1.0, True, "glass", n=n)
    for i in range(1, bars[0]):
        x = u - wd / 2 + wd * i / bars[0]
        rect("hierro", x - 0.05, x + 0.05, y0, ap, IRON, w - d + 0.04)
    for i in range(1, bars[1]):
        y = y0 + (ap - r - y0) * i / max(1, bars[1] - (0 if r < 0.01 else 1))
        rect("hierro", u - wd / 2, u + wd / 2, y - 0.05, y + 0.05, IRON, w - d + 0.04)


def cross(x, y, z, h):
    limb("hierro", (x, y, z), (x, y + h, z), 0.09, 0.05, IRON, 4)
    bx("hierro", x - 0.3 * h, x + 0.3 * h, y + 0.62 * h, y + 0.68 * h, z - 0.05, z + 0.05, IRON)
    for a, b in ((-0.3, 0.65), (0.3, 0.65), (0, 1.0)):
        ball("hierro", x + a * h, y + b * h, z, 0.07 * h, IRON, 5)


# ── The dome ─────────────────────────────────────────────────────────────────
RAMPS = (52, 72.5, 107.5, 128)             # buttresses, chapels between them; mirrored
CHAP = (56, 90, 124)


def drum():
    n = 72
    A = [360 * k / n for k in range(n + 1)]
    win = [a for q in (1, -1) for a in (q * 56, q * 90, q * 124)]
    for a, b in zip(A, A[1:]):
        m = (a + b) / 2
        if m > 180:
            m -= 360
        if abs(m) > 137 or abs(m) < 24:                         # inside the attic block and behind the front
            continue
        p, q = pol(RD, a), pol(RD, b)
        add("plaster", [(p[0], RT - 0.2, p[1]), (q[0], RT - 0.2, q[1]), (q[0], E0, q[1]), (p[0], E0, p[1])], Y, (math.sin(math.radians(m)), 0, math.cos(math.radians(m))))
    for a in win:
        x, z = pol(RD - 0.06, a)
        with at(a, x, z):
            o = op(0, 2.5, 18.4, 24.3, 1.25)
            strip("glass", [(-1.25, 18.4)] + curve(2.5, 24.3, 1.25, 0, 8)[::-1] + [(1.25, 18.4)], [(0, 18.4)] + [(0, y) for _, y in curve(2.5, 24.3, 1.25, 0, 8)[::-1]] + [(0, 18.4)], GL, 0.1)
            band("plaster", o, 0.35, C, 0.2, n=8)
            for u in (-0.42, 0.42):
                rect("hierro", u - 0.06, u + 0.06, 18.4, 24.1, IRON, 0.15)
            for y in (20.1, 21.7, 23.1):
                rect("hierro", -1.2, 1.2, y - 0.06, y + 0.06, IRON, 0.15)
    R = [pol(RD, 360 * k / n) for k in range(n)]
    mould("plaster", R[::-1] if False else R, [(0.0, E0 - 1.3), (0.15, E0 - 1.25), (0.15, E0 - 0.6), (0.05, E0 - 0.55), (0.05, E0), (0.3, E0 + 0.15), (0.3, E0 + 0.5), (0.85, E0 + 0.8), (0.9, E0 + 1.35), (0.0, E0 + 1.5)], C)
    mould("sillares", R, [(-0.1, E0 + 1.45), (-0.1, E1), (-0.7, E1)], G)
    mould("lead", R, [(-0.65, E1), (-1.6, E1 - 0.1)], LEAD * 0.92)
    # the shell: part of a sphere, with the standing seams of the lead and its darker ribs
    h, Rs = 27.85, 17.98
    T = [math.radians(t) for t in np.linspace(9.8, 74.8, 9)]
    lat("lead", [(Rs * math.cos(t), h + Rs * math.sin(t)) for t in T], LEAD, 64)
    for k in range(32):
        a = 360 * k / 32
        w = 0.1 if k % 4 else 0.2
        for t0, t1 in zip(T, T[1:]):
            P = []
            for t, s in ((t0, -1), (t0, 1), (t1, 1), (t1, -1)):
                r = (Rs + 0.1) * math.cos(t)
                x, z = pol(r, a)
                e = s * w * (0.5 + 0.5 * math.cos(t))
                P.append((x + e * math.cos(math.radians(a)), h + (Rs + 0.1) * math.sin(t), z - e * math.sin(math.radians(a))))
            x, z = pol(1, a)
            add("lead", P, LEAD * (0.84 if k % 4 else 0.7), (x, math.tan(t0), z))
    lat("sillares", [(17.75, E1 - 0.15), (17.75, 31.55), (17.2, 31.6)], GD, 64)
    # lantern
    y0 = 45.1
    lat("sillares", [(4.9, y0 - 0.3), (5.0, y0 + 0.25), (3.7, y0 + 0.3)], GD, 24)
    for k in range(24):
        x, z = pol(4.85, 15 * k)
        limb("hierro", (x, y0 + 0.25, z), (x, y0 + 1.25, z), 0.04, 0.04, IRON, 3)
    lat("hierro", [(4.85, y0 + 1.2), (4.9, y0 + 1.25), (4.85, y0 + 1.3)], IRON, 24)
    lat("glass", [(3.0, y0), (3.0, 52.0)], GL, 16)
    for k in range(8):
        a = 45 * k
        with at(a + 22.5):
            bx("plaster", -0.72, 0.72, y0, 52.2, 2.7, 3.55, Y, "xXZ"); bx("plaster", -0.36, 0.36, y0 + 0.3, 51.6, 3.5, 3.75, C, "xXZ"); bx("plaster", -0.45, 0.45, 51.6, 52.0, 3.5, 3.85, C, "xXZy")
        with at(a):
            for y in (47.4, 49.6):
                rect("hierro", -0.75, 0.75, y - 0.05, y + 0.05, IRON, 3.05)
            rect("hierro", -0.05, 0.05, y0, 52, IRON, 3.05)
    lat("plaster", [(3.5, 52.0), (3.75, 52.0), (3.75, 52.6), (3.85, 52.8), (4.3, 53.2), (4.35, 53.7), (3.3, 53.8), (3.3, 54.1)], C, 32)
    lat("lead", [(3.55, 54.0), (3.4, 55.0), (2.8, 56.0), (1.9, 56.7), (1.0, 57.0), (0.75, 57.6), (0.4, 58.6), (0.3, 59.4)], LEAD * 0.95, 24)
    ball("lead", 0, 60.1, 0, 0.72, LEAD * 0.6, 10); cross(0, 60.8, 0, 2.9)


def ramps():
    """The lead buttresses that sweep down from the drum to the chapel ring."""
    prof = [(RD, 28.0), (RD + 0.35, 26.6), (RD + 0.9, 24.6), (RD + 1.7, 22.6), (RD + 2.8, 20.8), (RD + 4.1, 19.6), (RD + 5.2, 18.9), (RD + 5.7, 18.0)]
    for q in (1, -1):
        for a in RAMPS:
            with at(q * a):
                w = 1.8
                e = [(z, y) for z, y in prof]
                for (z0, y0), (z1, y1) in zip(e, e[1:]):
                    add("lead", [(-w, y0, z0), (w, y0, z0), (w, y1, z1), (-w, y1, z1)], LEAD, (0, z1 - z0, y0 - y1))
                    for s in (-1, 1):
                        add("plaster", [(s * w * 0.94, RT - 0.2, z0), (s * w * 0.94, RT - 0.2, z1), (s * w * 0.94, y1 - 0.12, z1), (s * w * 0.94, y0 - 0.12, z0)], Y, (s, 0, 0))
                        add("lead", [(s * w, y0, z0), (s * w, y1, z1), (s * w, y1 - 0.4, z1), (s * w, y0 - 0.4, z0)], LEAD * 0.85, (s, 0, 0))
                bx("plaster", -w * 0.94, w * 0.94, RT - 0.2, 17.7, RD + 5.3, RD + 5.4, Y, "Z"); bx("plaster", -w, w, 17.6, 18.0, RD + 5.2, RD + 5.75, C, "xXZy")


def chapels():
    for q in (1, -1):
        for a in CHAP:
            x, z = pol(24.5, q * a)
            lat("plaster", [(4.95, RT - 0.3), (4.95, RT + 0.5), (4.7, RT + 0.55)], C, 24, x, z)
            T = [math.radians(t) for t in (0, 14, 28, 42, 56, 68)]
            lat("lead", [(4.75 * math.cos(t), RT + 0.5 + 4.75 * math.sin(t)) for t in T], LEAD, 24, x, z)
            for k in range(8):
                b = math.radians(45 * k + 22.5)
                Q = [(x + 4.8 * math.cos(t) * math.sin(b), RT + 0.52 + 4.8 * math.sin(t), z + 4.8 * math.cos(t) * math.cos(b)) for t in T]
                for p, r in zip(Q, Q[1:]):
                    limb("lead", p, r, 0.1, 0.1, LEAD * 0.78, 3)
            y0 = RT + 4.8
            lat("sillares", [(1.95, y0 - 0.1), (1.95, y0 + 0.4), (1.6, y0 + 0.45)], GD, 16, x, z); lat("glass", [(1.2, y0), (1.2, 20.6)], GL, 8, x, z)
            for k in range(8):
                with at(45 * k + q * a + 22.5, x, z):
                    bx("plaster", -0.3, 0.3, y0 + 0.4, 20.5, 1.05, 1.55, C, "xXZ")
            lat("plaster", [(1.5, 20.4), (1.6, 20.45), (1.6, 20.8), (2.0, 21.0), (2.0, 21.3), (1.5, 21.35)], C, 16, x, z)
            lat("lead", [(1.65, 21.3), (1.5, 22.0), (1.05, 22.6), (0.45, 22.9), (0.22, 23.4), (0.15, 24.3)], LEAD, 16, x, z); ball("lead", x, 24.5, z, 0.33, LEAD * 0.6, 8); cross(x, 24.8, z, 1.6)


# ── Front and towers ─────────────────────────────────────────────────────────
ZC, RF = 8.08, 27.32
NODES = [(-13.95, 31.55)] + [(RF * math.sin(math.radians(a)), ZC + RF * math.cos(math.radians(a))) for a in (-25.6, -8.4, 8.4, 25.6)] + [(13.95, 31.55)]


def front():
    for i, (a, b) in enumerate(zip(NODES, NODES[1:])):
        L = math.dist(a, b)
        with side(a, b):
            if L < 4:
                wall("sillares", -L / 2, L / 2, FND, 8.5, G); wall("sillares", -L / 2, L / 2, 8.5, 19.0, G)
                for y0, y1 in ((1.6, 7.0), (12.2, 17.8)):
                    bx("sillares", -0.35, 0.55, y0, y1, 0, 0.08, G * 1.05, "xXZYy")
                continue
            o, h = op(0, 4.3, FND, 7.1, 2.15), op(0, 2.5, 12.0, 16.6, 0)
            wall("sillares", -L / 2, L / 2, FND, 8.5, G, 0, [o], n=8); wall("sillares", -L / 2, L / 2, 8.5, 19.0, G, 0, [h])
            recess("sillares", o, 1.1, GD, (0.16, 0.17, 0.18), 0, 1.0, True, "glass", n=8)
            strip("sillares", curve(4.3, 7.1, 2.15, 0, 8), curve(5.4, 7.65, 2.7, 0, 8), G * 1.06, 0.14); bx("sillares", -0.3, 0.3, 7.0, 7.9, 0, 0.4, G * 1.06, "xXZy")
            for q in (-1, 1):
                bx("sillares", *sorted((q * 2.15, q * 2.85)), FND, 4.75, 0, 0.12, G * 1.03, "xXZ"); bx("sillares", *sorted((q * 2.1, q * 2.95)), 4.75, 5.05, -0.4, 0.28, G * 1.06, "xXZYy")
            for k in range(-8, 9):
                rect("hierro", k * 0.25 - 0.03, k * 0.25 + 0.03, 0, 4.9, IRON, -0.5)
            for y in (0.2, 2.4, 4.9):
                rect("hierro", -2.15, 2.15, y - 0.07, y + 0.07, IRON, -0.48)
            for k in range(1, 12):                              # the fan of the grille
                t = math.pi * k / 12
                x, y = math.cos(t), math.sin(t)
                strip("hierro", [(0.5 * x - 0.03 * y, 4.95 + 0.5 * y + 0.03 * x), (2.1 * x - 0.03 * y, 4.95 + 2.1 * y + 0.03 * x)], [(0.5 * x + 0.03 * y, 4.95 + 0.5 * y - 0.03 * x), (2.1 * x + 0.03 * y, 4.95 + 2.1 * y - 0.03 * x)], IRON, -0.48)
            pane("sillares", h, G, 0, 0.4, (2, 4)); band("sillares", h, 0.45, G * 1.06, 0.12)
            bx("sillares", -1.95, 1.95, 17.2, 17.6, 0, 0.2, G * 1.03, "xXZ"); bx("sillares", -2.25, 2.25, 17.6, 17.95, 0, 0.65, G * 1.06, "xXZYy"); bx("sillares", -2.0, 2.0, 11.6, 12.0, 0, 0.3, G * 1.06, "xXZYy")
            for q in (-1, 1):
                bx("sillares", *sorted((q * 1.75, q * 2.1)), 12.0, 17.2, 0, 0.12, G * 1.03, "xXZ")
    for (x, z), a in zip(NODES, (-28, -25.6, -8.4, 8.4, 25.6, 28)):
        if abs(x) > 13:
            x, z = x * 0.97, z + 0.1
        with at(a, x, z):
            bx("sillares", -0.85, 0.85, FND, 0.9, -0.3, 1.05, G, "xXZY"); column("sillares", 0, 0.22, 0.9, 8.5, 0.62, G * 1.03, "tuscan", 14)
            bx("sillares", -0.8, 0.8, P1, 11.5, -0.3, 0.95, G, "xXZY"); column("sillares", 0, 0.2, 11.5, 19.0, 0.54, G * 1.03, "ionic", 14, "marmol", G * 1.1)
    # cornices: they break forward over the columns
    F = []
    for (x, z), a in zip(NODES[1:-1], (-25.6, -8.4, 8.4, 25.6)):
        s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
        for u, w in ((-0.95, 0.06), (-0.95, 0.55), (0.95, 0.55), (0.95, 0.06)):
            F.append((x + u * c + w * s, z - u * s + w * c))
    B = [(-13.95, 17.5)] + [NODES[0]] + F + [NODES[-1]] + [(13.95, 17.5)]
    n = len(B)
    sk = (n - 1,)
    mould("sillares", B, [(0.0, 8.45), (0.05, 8.5), (0.05, 9.0), (0.12, 9.05), (0.12, 9.45), (0.4, 9.6), (0.95, 9.85), (1.0, P1), (0.0, P1 + 0.08)], G * 1.04, skip=sk)
    mould("sillares", B, [(0.0, 18.95), (0.05, 19.0), (0.05, 19.4), (0.02, 19.42), (0.02, 19.75), (0.35, 19.9), (0.95, 20.2), (1.0, P2), (-0.4, P2 + 0.1)], G * 1.04, skip=sk)
    N = [B[0]] + NODES + [B[-1]]
    for i, (a, b) in enumerate(zip(N, N[1:])):
        L = math.dist(a, b)
        with side(a, b):
            if i in (0, len(N) - 2):                            # the sides: granite return, then yellow
                q = 1 if i == 0 else -1
                rect("sillares", *sorted((q * L / 2, q * (L / 2 - 4.2))), FND, 19.0, G); rect("plaster", *sorted((q * (L / 2 - 4.2), -q * L / 2)), FND, 19.0, Y)
                for y0, y1 in ((0, 8.4), (P1 + 0.1, 19.0)):
                    for u in (0.8, 3.6):
                        pilaster("sillares", q * (L / 2 - u), y0, y1, 1.0, 0.2, G * 1.03, 0, "tuscan")
            if i != 3:
                balustrade("marmol", -L / 2 + 0.6, L / 2 - 0.6, P2 + 0.1, 1.5, G * 1.05, -0.05, 0.45, 0.4)
    for j, (x, z) in enumerate(NODES):                          # posts and statues
        a = (-22, -25.6, -8.4, 8.4, 25.6, 22)[j]
        with at(a, x, z):
            bx("sillares", -0.65, 0.65, P2, P2 + 1.7, -0.85, 0.25, G); bx("sillares", -0.75, 0.75, P2 + 1.7, P2 + 1.9, -0.95, 0.35, G * 1.05)
        s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
        person("marmol", x - 0.3 * s, P2 + 1.9, z - 0.3 * c, 2.9, M, a, "stand", (0, 1, 0, -1, 0, 1)[j])
    z = NODES[2][1] + 0.55
    with at(0, 0, z):                                           # pediment and the royal arms
        bx("sillares", -5.4, 5.4, P2 - 0.05, P2 + 0.12, -1.0, 1.15, G); pediment("sillares", 5.4, P2 + 0.12, 23.7, G * 1.03, 1.0, 0.75, 9)
        for s in (-1, 1):
            up("sillares", [(s * 5.45, P2 + 0.12, 1.02), (0, 23.74, 1.02), (0, 23.74, -1.2), (s * 5.45, P2 + 0.12, -1.2)], G)
            add("sillares", [(-5.4, P2, -1.2), (5.4, P2, -1.2), (0, 23.7, -1.2)], G, (0, 0, -1)) if s > 0 else None
        ring("marmol", 0, 21.85, 0.35, 0.6, G * 1.08, 0.2, 10)
        bx("sillares", -1.1, 1.1, 23.2, 24.1, -0.7, 0.5, G)
        ball("marmol", 0, 25.1, -0.1, 0.95, M, 10, (0.85, 1.05, 0.4)); ball("marmol", 0, 26.35, -0.1, 0.55, M, 8, (1.0, 0.7, 0.7)); cross(0, 26.6, -0.1, 0.7)
        for s in (-1, 1):
            ball("marmol", s * 0.95, 24.7, -0.1, 0.5, M, 8, (0.8, 1.2, 0.6)); ball("marmol", s * 0.85, 25.7, -0.1, 0.35, M, 6)
    # the lead vault over the vestibule
    V = [(-13.95, 19.5)] + NODES + [(13.95, 19.5)]
    mould("lead", V, [(-1.0, P2 + 0.1), (-1.3, 22.4), (-2.1, 24.5), (-3.5, 26.2), (-5.4, 27.4), (-7.0, 27.8)], [LEAD * k for k in (0.9, 0.95, 1.0, 1.03, 1.05)], top=LEAD * 1.05)


def towers():
    for q in (-1, 1):
        x, z, h = q * 10.8, 17.35, 3.35
        S = [(x - h, z - h), (x + h, z - h), (x + h, z + h), (x - h, z + h)]
        for k in range(4):
            with at(90 * k, x, z):
                rect("plaster", -h, h, RT, E0, Y, h)
                for s in (-1, 1):                               # quoins
                    for j in range(17):
                        y = RT + j * 0.97
                        w = 1.15 if j % 2 else 0.75
                        bx("sillares", *sorted((s * h, s * (h - w))), y, y + 0.95, h, h + 0.07, G, "xXZYy")
                rect("glass", -0.3, 0.3, 24.0, 25.6, GL, h + 0.05)
                b = 3.0                                         # belfry
                o = op(0, 1.75, 33.4, 36.9, 0.875)
                wall("plaster", -b, b, 33.0, 37.8, Y, b, [o], n=8); recess("plaster", o, 0.6, Y * 0.92, (0.15, 0.15, 0.16), b, 1.0, True, "glass", n=8); band("plaster", o, 0.25, C, b + 0.1, n=8)
                for u in (-0.55, -0.2, 0.2, 0.55):
                    rect("hierro", u - 0.03, u + 0.03, 33.4, 36.6, IRON, b - 0.2)
                for y in (34.3, 35.3, 36.1):
                    rect("hierro", -0.87, 0.87, y - 0.03, y + 0.03, IRON, b - 0.2)
                for u in (-2.55, -1.65, 1.65, 2.55):
                    pilaster("plaster", u, 33.0, 37.8, 0.62, 0.16, C, b, "tuscan")
        mould("sillares", S, [(0.0, E0 - 0.6), (0.12, E0 - 0.5), (0.12, E0), (0.3, E0 + 0.15), (0.3, E0 + 0.5), (0.85, E0 + 0.8), (0.9, E0 + 1.35), (0.0, E0 + 1.5), (0.0, 31.6), (-0.15, 31.7), (-0.15, 33.0), (-0.4, 33.05)], G)
        mould("plaster", S, [(-0.35, 37.75), (-0.2, 37.8), (-0.2, 38.0), (0.35, 38.25), (0.4, 38.65), (-0.5, 38.8)], C)
        mould("lead", S, [(-0.3, 38.75), (-0.75, 39.2)], LEAD)
        lat("lead", [(2.95, 38.95), (2.75, 39.6), (2.5, 40.6), (2.05, 41.5), (1.3, 42.2), (0.75, 42.5), (0.6, 43.2), (0.35, 44.4), (0.22, 46.2)], LEAD * 0.95, 16, x, z)
        ball("lead", x, 46.65, z, 0.55, LEAD * 0.6, 10); cross(x, 47.1, z, 2.6)
    # the wall between the towers
    bx("plaster", -7.6, 7.6, 20, E0, 17.6, 18.6, Y, "zZ"); bx("sillares", -7.6, 7.6, E0, E0 + 1.4, 17.4, 19.3, G, "zZYy")


# ── Chapel ring, wings, apse ─────────────────────────────────────────────────
def rows(mat, a, b, n, floors, y0, y1, c, w=1.1, trim=None, sur=G, bars=(2, 2)):
    """A wall from a to b with n bays of windows on each floor (sill, head)."""
    L = math.dist(a, b)
    with side(a, b):
        O = [op(-L / 2 + (i + 0.5) * L / n, w, s, t, 0) for i in range(n) for s, t in floors]
        # one band of wall per floor, so that no wall has windows above windows
        cut = [y0] + [(t + s2) / 2 for (_, t), (s2, _) in zip(floors, floors[1:])] + [y1]
        for k in range(len(floors)):
            wall(mat, -L / 2, L / 2, cut[k], cut[k + 1], c, 0, O[k::len(floors)])
        for o in O:
            pane(mat, o, c, 0, 0.25, bars)
            if trim:
                band("sillares", o, 0.22, sur, 0.06, True)
                if trim == "hood":
                    bx("sillares", o[0] - w / 2 - 0.45, o[0] + w / 2 + 0.45, o[3] + 0.4, o[3] + 0.6, 0, 0.35, sur, "xXZYy"); bx("sillares", o[0] - w / 2 - 0.4, o[0] + w / 2 + 0.4, o[2] - 0.4, o[2] - 0.2, 0, 0.3, sur, "xXZYy")


def ringwalls():
    R = [(28.56, 12.27), (29.58, 8.32), (30.3, 3.41), (30.41, -1.82), (29.68, -7.77), (28.31, -13.32), (26.95, -16.72), (25.2, -20.39)]
    for a, b in zip(R, R[1:]):
        L = math.dist(a, b)
        with side(a, b):
            rect("ladrillo", -L / 2, L / 2, FND, RT, BK)
    a, b = (-29.66, -12.9), (-29.66, 12.3)
    L = math.dist(a, b)
    with side(a, b):                                            # the arches of the lost cloister on the south wall
        U = [(-2.5 + i) * 4.1 for i in range(6)]
        ar = [op(u, 3.1, FND, 9.6, 1.55) for u in U]
        wall("ladrillo", -L / 2, L / 2, FND, RT, BK, 0, ar, n=8)
        for u, o in zip(U, ar):
            recess("ladrillo", o, 0.35, BK, (0.80, 0.75, 0.68), 0, 1.0, True, "mamposteria", n=8)
            strip("ladrillo", curve(3.1, 9.6, 1.55, u, 8), curve(3.8, 9.95, 1.9, u, 8), BK * 0.88, 0.05)
    P = [(-29.66, 12.3), (-29.66, -12.9), (-26.5, -15.5), (-23.9, -19.5), (25.2, -20.39), (26.95, -16.72), (28.31, -13.32), (29.68, -7.77), (30.41, -1.82), (30.3, 3.41), (29.58, 8.32), (28.56, 12.27), (26.1, 18.5), (13.95, 18.5), (-13.95, 18.5), (-22, 18.5)]
    deck("lead", P, RT, LEAD * 0.92)
    mould("ladrillo", P, [(0.0, RT - 0.7), (0.25, RT - 0.45), (0.25, RT + 0.1), (-0.3, RT + 0.12)], (0.82, 0.76, 0.69))
    for a, b in (((-29.66, -12.9), (-26.5, -15.5)), ((-26.5, -15.5), (-23.9, -19.5)), ((26.1, 18.5), (28.56, 12.27)), ((-29.66, 12.3), (-22, 18.5))):
        a, b = (b, a) if a[1] < 0 else (a, b)
        with side(a, b):
            l = math.dist(a, b); rect("ladrillo", -l / 2, l / 2, FND, RT, BK)
    # the wings beside the front: three floors of windows with granite frames
    fl = [(0.6, 1.8), (3.9, 5.9), (7.6, 9.6), (11.2, 13.0)]
    for Q, nb in (([(13.95, 18.5), (13.95, 31.5), (17.56, 30.87), (30.61, 27.96), (30.6, 18.6)], 3), ([(-29.7, 18.5), (-29.68, 27.95), (-17.07, 30.81), (-13.95, 31.4), (-13.95, 18.5)], 3)):
        lo, hi = ((17.56, 30.87), (30.61, 27.96)) if Q[0][0] > 0 else ((-29.68, 27.95), (-17.07, 30.81))
        rows("sillares", lo, hi, nb, fl, FND, 14.6, W, 1.25, "hood")
        for a, b in (((30.61, 27.96), (30.6, 18.6)), ((13.95, 31.5), (17.56, 30.87))) if Q[0][0] > 0 else (((-29.7, 18.5), (-29.68, 27.95)), ((-17.07, 30.81), (-13.95, 31.4)), ((-22, 18.5), (-29.7, 18.5))):
            l = math.dist(a, b)
            if l > 8 and abs(a[1] - b[1]) > 3:
                rows("sillares", a, b, 2, fl, FND, 14.6, W, 1.25, "hood")
            else:
                with side(a, b):
                    rect("sillares", -l / 2, l / 2, FND, 14.6, W)
        O = [p for p in Q if abs(p[0]) != 13.95]
        O = [(math.copysign(13.95, Q[0][0]), 18.5), (math.copysign(13.95, Q[0][0]), 31.4)] + (O if Q[0][0] > 0 else O[::-1])
        mould("sillares", O, [(0, 14.2), (0.1, 14.25), (0.45, 14.5), (0.45, 14.8), (-0.2, 14.85)], G * 1.02)
        c = (math.copysign(19.0, Q[0][0]), 16.9, 22.5)
        fan("lead", O + O[:1], 14.85, c, LEAD)


def apse():
    x, z0, z1 = 14.3, -20.2, -9.0                               # the straight block behind the drum, as high as its cornice
    for a, b in (((x, z1), (x, z0)), ((x, z0), (-x, z0)), ((-x, z0), (-x, z1))):
        l = math.dist(a, b)
        with side(a, b):
            rect("plaster", -l / 2, l / 2, RT - 0.3, E0, Y)
            rect("glass", -0.5, 0.5, 23.5, 25.2, GL, 0.05) if l < 20 else None
    R = [(-x, z0), (x, z0), (x, z1), (-x, z1)]
    mould("plaster", R, [(0.0, E0 - 1.3), (0.15, E0 - 1.25), (0.15, E0 - 0.6), (0.05, E0 - 0.55), (0.05, E0), (0.3, E0 + 0.15), (0.3, E0 + 0.5), (0.85, E0 + 0.8), (0.9, E0 + 1.35), (0.0, E0 + 1.5), (0.0, E1 - 0.1)], C, skip=(2,), top=LEAD)
    A = [(-10.6, -38.5), (10.5, -38.5), (10.5, -20.0), (-10.6, -20.0)]
    for k in (0, 1, 3):
        a, b = A[(k + 1) % 4], A[k]
        l = math.dist(a, b)
        with side(a, b):
            rect("plaster", -l / 2, l / 2, FND, 25.4, Y * 0.99 if k else W)
            for u in (-6, 0, 6):
                rect("glass", u - 0.55, u + 0.55, 20.6, 22.8, GL, 0.05)
    mould("plaster", A, [(0, 24.6), (0.1, 24.65), (0.1, 25.2), (0.6, 25.6), (0.65, 26.0), (0.0, 26.1)], C); hip("lead", [(-10.6, -20.0), (-10.6, -38.5), (10.5, -38.5), (10.5, -20.0)], 26.05, 3.2, LEAD, inset=(0.0, 9.0))


# ── The convent ──────────────────────────────────────────────────────────────
def convent():
    # south-west range: bare brick, tile roof
    fl = [(-1.5, 0.2), (3.4, 5.1), (8.2, 10.0), (12.6, 14.4)]
    rows("ladrillo", (-29.6, -51.8), (-29.6, -19.6), 6, fl, FND, 18.0, BK, 0.95)
    rows("ladrillo", (-10.7, -51.8), (-29.6, -51.8), 5, fl, FND, 18.0, BK, 0.95)
    for a, b in (((-29.6, -19.6), (-14.2, -19.3)), ((-10.7, -20), (-10.7, -51.8))):
        l = math.dist(a, b)
        with side(a, b):
            rect("ladrillo", -l / 2, l / 2, FND, 18.0, BK)
    S = [(-29.6, -51.8), (-10.7, -51.8), (-10.7, -19.6), (-29.6, -19.6)]
    mould("ladrillo", S, [(0, 17.6), (0.3, 17.8), (0.3, 18.05), (-0.4, 18.1)], (0.80, 0.72, 0.64)); hip("teja", [(-29.8, -19.4), (-29.8, -52.0), (-10.5, -52.0), (-10.5, -19.4)], 18.0, 3.4, TI)
    bx("lead", -22.6, -17.2, 18.6, 21.0, -38.2, -31.2, SL * 0.7, "xXzZ"); up("glass", [(-22.6, 21.0, -38.2), (-17.2, 21.0, -38.2), (-17.2, 21.0, -31.2), (-22.6, 21.0, -31.2)], (0.2, 0.22, 0.24))
    # west range: white, slate roof with dormers
    fw = [(-3.6, -2.0), (0.3, 2.1), (4.0, 5.8), (7.7, 9.5), (11.4, 13.1)]
    rows("plaster", (40.7, -51.8), (-10.7, -51.8), 13, fw, FND, 14.6, W, 1.0); rows("plaster", (40.6, -26.0), (40.7, -51.8), 7, fw, FND, 14.6, W, 1.0)
    T = [(-10.7, -51.8), (40.7, -51.8), (40.6, -40.5), (-10.7, -40.5)]
    mould("plaster", T, [(0, 14.2), (0.4, 14.5), (0.4, 14.8), (-0.2, 14.85)], C, skip=(2,)); hip("lead", [(-10.9, -40.4), (-10.9, -52.1), (40.9, -52.1), (40.9, -40.4)], 14.8, 4.4, LEAD * 0.97, inset=(0.0, 5.0))
    for k in range(11):
        x = -7.0 + 4.5 * k
        bx("plaster", x - 0.8, x + 0.8, 14.8, 16.7, -51.7, -49.0, W, "xXz"); add("glass", [(x - 0.45, 15.1, -51.75), (x + 0.45, 15.1, -51.75), (x + 0.45, 16.4, -51.75), (x - 0.45, 16.4, -51.75)], GL, (0, 0, -1))
        for s in (-1, 1):
            up("lead", [(x + s * 1.0, 16.65, -52.0), (x, 17.3, -52.0), (x, 17.3, -47.6), (x + s * 1.0, 16.65, -47.6)], LEAD)
        add("plaster", [(x - 0.95, 16.68, -51.72), (x + 0.95, 16.68, -51.72), (x, 17.28, -51.72)], W, (0, 0, -1))
    # north-west block round its courtyard
    H = [pit("plaster", 14.2, 22.9, -39.0, -32.0, -3.0, 16.2, W)]
    tiled("suelo", 10.5, 40.6, -40.5, -26.0, 16.2, (0.76, 0.72, 0.66), H); tiled("lead", 10.5, 30.2, -26.0, -20.2, 16.2, LEAD)
    for a, b in (((40.6, -26.0), (30.2, -26.0)), ((30.2, -20.2), (30.2, -26.0)), ((10.5, -20.2), (30.2, -20.2))):
        a, b = (b, a) if a[0] > b[0] else (a, b)
        l = math.dist(a, b)
        with side(a, b):
            rect("plaster", -l / 2, l / 2, FND, 16.2, W)
    N = [(10.5, -40.5), (40.6, -40.5), (40.6, -26.0), (30.2, -26.0), (30.2, -20.2), (10.5, -20.2)]
    mould("plaster", N, [(0, 15.8), (0.3, 16.0), (0.3, 16.5), (-0.3, 16.5), (-0.3, 16.2)], C, skip=(0,))
    for x, z, w, d, h in ((26.5, -36, 5, 6, 1.6), (35, -33, 7, 6, 2.0), (18.5, -25, 6, 5, 1.8), (26, -24, 4, 5, 1.2)):
        hip("lead", [(x - w / 2, z + d / 2), (x + w / 2, z + d / 2), (x + w / 2, z - d / 2), (x - w / 2, z - d / 2)], 16.25, h, LEAD)
    # the low range beside the church and the chapel of the Third Order with its slate spire
    for a, b, n in (((30.7, 25.5), (40.7, 25.4), 3),):
        rows("sillares", a, b, n, [(1.6, 3.4), (5.6, 7.4)], FND, 10.6, W, 1.1, "hood")
    q = [(30.6, 25.5), (40.7, 25.4), (40.7, 18.6), (34.0, 18.6), (34.1, -25.9), (30.4, -25.9)]
    for a, b in ((q[2], q[1]), (q[4], q[3])):
        with side(b, a):
            l = math.dist(a, b); rect("plaster", -l / 2, l / 2, FND, 10.6, W)
    deck("teja", q, 10.6, TI); mould("plaster", q, [(0, 10.2), (0.3, 10.45), (0.3, 10.75), (-0.2, 10.8)], C)
    PK = np.array((0.86, 0.785, 0.725))
    V = [(38.8, -32.0), (53.9, -32.0), (53.9, 3.5), (50.9, 3.5), (50.9, 23.6), (38.8, 23.6)]
    for a, b, n in ((V[0], V[1], 3), (V[1], V[2], 8), (V[2], V[3], 0), (V[3], V[4], 4), (V[4], V[5], 2), (V[5], V[0], 0)):
        a, b = b, a
        if n:
            rows("plaster", a, b, n, [(1.4, 3.0), (5.2, 6.8), (8.6, 10.0)], FND, 11.4, PK, 1.0, True)
        else:
            with side(a, b):
                l = math.dist(a, b); rect("plaster", -l / 2, l / 2, FND, 11.4, PK)
    mould("plaster", V, [(0, 11.0), (0.35, 11.25), (0.35, 11.55), (-0.2, 11.6)], C)
    hip("teja", [(38.6, 3.6), (38.6, -32.3), (54.2, -32.3), (54.2, 3.6)], 11.5, 4.2, TI, inset=(0.0, 7.0)); hip("teja", [(38.6, 23.9), (38.6, 3.4), (51.2, 3.4), (51.2, 23.9)], 11.5, 3.6, TI, inset=(4.0, 0.0))
    add("plaster", [(38.6, 11.5, 3.6), (54.2, 11.5, 3.6), (46.4, 15.7, 3.6)], PK, (0, 0, 1))
    x, z = 44.5, -5.6
    lat("ladrillo", [(5.4, 12.0), (5.4, 17.6)], PK * 0.96, 8, x, z); lat("plaster", [(5.4, 17.3), (5.8, 17.6), (5.8, 17.9), (5.3, 17.95)], C, 8, x, z)
    lat("pizarra", [(5.75, 17.9), (4.9, 19.4), (3.4, 20.7), (1.9, 21.4), (1.55, 21.6)], SL, 8, x, z); lat("pizarra", [(1.45, 21.5), (1.45, 23.6), (1.95, 23.8), (1.5, 24.6), (0.95, 25.2), (0.75, 26.0), (0.85, 26.2), (0.3, 28.6), (0.08, 30.4)], SL * 0.95, 8, x, z)
    ball("hierro", x, 30.5, z, 0.2, IRON, 6); cross(x, 30.6, z, 1.5)
    for k in range(8):
        with at(45 * k + 22.5, x, z):
            rect("glass", -0.45, 0.45, 13.8, 16.2, GL, 5.4 * math.cos(math.pi / 8) + 0.06)


def fence():
    F = [(-18.6, 37.4), (-14.7, 39.5), (-10.5, 41.1), (-6.2, 42.1), (-1.9, 42.7), (2.6, 42.7), (6.9, 42.1), (11.2, 41.1), (15.4, 39.5), (19.3, 37.4), (18.2, 31.6)]
    F = [(-17.6, 31.6)] + F
    for x, z in F[1:-1]:
        bx("sillares", x - 0.5, x + 0.5, -4.0, 2.1, z - 0.5, z + 0.5, G); bx("sillares", x - 0.62, x + 0.62, 2.1, 2.35, z - 0.62, z + 0.62, G * 1.05); ball("sillares", x, 2.75, z, 0.4, G, 8)
    for i, (a, b) in enumerate(zip(F, F[1:])):
        if i == 5:
            continue                                            # the open gate
        L = math.dist(a, b)
        with side(a, b):
            bx("sillares", -L / 2 + 0.4, L / 2 - 0.4, -4.0, 0.35, -0.2, 0.2, G, "zZY")
            for y in (0.55, 1.9):
                bx("hierro", -L / 2 + 0.5, L / 2 - 0.5, y - 0.035, y + 0.035, -0.03, 0.03, IRON, "zZY")
            n = int((L - 1) / 0.32)
            for k in range(n):
                u = -L / 2 + 0.5 + (k + 0.5) * (L - 1) / n
                rect("hierro", u - 0.025, u + 0.025, 0.35, 2.15, IRON, 0); add("hierro", [(u - 0.025, 0.35, -0.01), (u + 0.025, 0.35, -0.01), (u + 0.025, 2.15, -0.01), (u - 0.025, 2.15, -0.01)], IRON, (0, 0, -1))


drum(); ramps(); chapels(); front(); towers(); ringwalls(); apse(); convent(); fence()
save("Q2473884", vary=0.07, look={"lead": {"roughness": 0.6}})
