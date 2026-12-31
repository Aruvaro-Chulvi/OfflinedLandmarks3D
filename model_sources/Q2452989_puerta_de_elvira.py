"""
Puerta de Elvira (Q2452989), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the main gate of the Moorish city (11th century, widened under Yusuf I, 14th). Public domain.

Plan from OpenStreetMap (way of the gate; © OpenStreetMap contributors, ODbL) and the PNOA orthophoto (IGN); heights
scaled on photographs of Wikimedia Commons (see meta.json). The front looks to +Z (271.8°).

    python model_sources/Q2452989_puerta_de_elvira.py   -> models/Q2452989/model.glb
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

R = np.random.default_rng(1014)
ZF, H = 1.48, 14.3
TAP = arr((0.94, 0.82, 0.70))
OLD = arr((0.87, 0.795, 0.69))
BR = arr((0.86, 0.75, 0.635))
SAND = arr((0.88, 0.82, 0.71))
WALK = arr((0.72, 0.66, 0.57))
P_ = "plaster"


def patches(P, w):
    for u0, u1, y0, y1 in P:
        A.rect("ladrill", u0, u1, y0, y1, BR * R.uniform(0.95, 1.05), w + 0.025)


def front():
    f = T.op("shoe", 0.0, 5.4, 0.0, 10.05, 11)
    b = T.op("round", 0.0, 6.2, 0.0, 10.3, 10)
    with A.at(0, 0, ZF):
        G.face(P_, -11.43, 8.2, -1.5, H, TAP, 0, [f])
        T.reveal("ladrill", f, 1.3, BR * 0.95, None, 0.0, sill=COBBLE)
        T.arch("arenisca", f, 0.78, SAND, 0.1, edge=0.1)
        P = T.outline(f)
        for k in range(23):                                  # the joints of the voussoirs
            t = math.radians(200 - 220 * k / 22)
            c, s = math.cos(t), math.sin(t)
            q = (-s * 0.02, c * 0.02)
            r0, r1, cy = 3.16, 3.88, 10.05 - 3.13
            A.flat("stone", [(r0 * c - q[0], cy + r0 * s - q[1]), (r1 * c - q[0], cy + r1 * s - q[1]), (r1 * c + q[0], cy + r1 * s + q[1]), (r0 * c + q[0], cy + r0 * s + q[1])], SAND * 0.68, 0.115)
        for s in (-1, 1):                                    # the stone jambs
            A.bx("arenisca", *sorted((s * 2.7, s * 3.25)), 0, 5.6, 0, 0.09, SAND * 0.97, "xXZY")
        patches([(-9.6, -8.1, 9.7, 10.4), (-6.3, -4.4, 10.3, 11.1), (-10.7, -6.0, 6.7, 7.5), (-5.6, -3.9, 7.0, 7.5), (-8.6, -6.6, 4.1, 4.6), (4.6, 7.2, 6.4, 7.0), (-11.4, -3.6, 0.0, 1.5), (3.9, 8.2, 0.0, 1.4), (-3.3, 3.2, 11.3, 11.6)], 0)
        for y in np.arange(1.9, H, 0.92):
            for u0, u1 in (((-11.43, -4.1), (4.1, 8.2)) if y < 11 else ((-11.43, 8.2),)):
                A.rect(P_, u0, u1, y, y + 0.04, TAP * 0.86, 0.012)
        for _ in range(46):                                  # the putlog holes
            u, y = R.uniform(-11, 7.8), 1.9 + 0.92 * int(R.integers(0, 13)) + 0.12
            if abs(u) > 4.2 or y > 11.4:
                A.rect("stone", u - 0.07, u + 0.07, y, y + 0.16, DARK * 2, 0.02)
        for u, y in ((-7.4, 11.9), (-5.2, 8.6)):
            A.rect("stone", u - 0.1, u + 0.1, y, y + 0.7, DARK, 0.03)
    with A.at(180, 0, 0.18):                                 # the ledge behind the horseshoe arch
        A.flat("ladrill", T.outline(b), BR * 0.9, 0.0, holes=[[(-u, y + 0.002) for u, y in T.outline(f)][::-1]])
    with A.at(180, 0, -1.48):
        G.face("ladrill", -3.4, 3.1, -1.0, H, OLD, 0, [b])
        T.reveal("ladrill", b, 1.66, BR * 0.9, None, 0.0, sill=COBBLE)
        T.arch("ladrill", b, 0.6, BR * 1.05, 0.04)


def blocks():
    low = [(-11.43, ZF), (-3.1, ZF), (-3.1, -6.0), (-3.35, -7.4), (-4.1, -8.9), (-11.43, -8.9)]
    G.body(low, -1.5, 10.4, "ladrill", OLD, WALK, skip=(0,) if A.ring_area(low) < 0 else ())
    top = [(-11.43, ZF), (-3.1, ZF), (-3.1, -2.6), (-6.2, -2.6), (-6.2, -8.9), (-11.43, -8.9)]
    for i, (a, b, L) in enumerate(A.sides(top)):
        with A.side(a, b):
            if abs(a[1] - ZF) + abs(b[1] - ZF) > 0.01:
                A.rect(P_, -L / 2, L / 2, 10.4, H, TAP * 0.95)
    A.deck("stone", G.up_ring(top), H, WALK)
    s = [(3.1, ZF), (8.2, ZF), (8.2, -4.6), (3.1, -4.6)]
    for a, b, L in A.sides(s):
        with A.side(a, b):
            if abs(a[1] - ZF) + abs(b[1] - ZF) > 0.01:
                A.rect("ladrill", -L / 2, L / 2, -1.5, H, OLD)
    A.deck("stone", G.up_ring(s), H, WALK)
    A.deck("stone", G.up_ring([(-3.1, ZF), (3.1, ZF), (3.1, -1.48), (-3.1, -1.48)]), H, WALK)
    whole = [(-11.43, ZF), (8.2, ZF), (8.2, -4.6), (3.1, -4.6), (3.1, -1.48), (-3.1, -1.48), (-3.1, -2.6), (-6.2, -2.6), (-6.2, -8.9), (-11.43, -8.9)]
    for a, b, L in A.sides(whole):                           # merlons on the outer edges, a parapet on the others
        with A.side(a, b):
            f = abs(a[1] - ZF) + abs(b[1] - ZF) < 0.01
            if f or abs(a[0] - b[0]) < 0.01 and max(abs(a[0]), 0) > 8:
                n = max(2, round((L + 0.55) / 1.52))
                w, g = 0.98, (L - max(2, round((L + 0.55) / 1.52)) * 0.98) / (n - 1)
                for k in range(n):
                    u = -L / 2 + k * (w + g)
                    A.bx(P_, u, u + w, H, H + 0.95, -0.5, 0, TAP * R.uniform(0.94, 1.03), "xXzZ")
                    A.bx("stone", u - 0.04, u + w + 0.04, H + 0.95, H + 1.07, -0.54, 0.04, OLD * 0.95, "xXzZyY")
            else:
                A.bx("ladrill", -L / 2, L / 2, H, H + 0.75, -0.45, 0, OLD, "xXzZY")
    with A.side((-11.43, -8.9), (-11.43, ZF)):
        patches([(-4.6, 4.9, 0, 1.4), (-3, 0.2, 5.1, 5.8), (0.6, 3.2, 9.0, 9.7)], 0)


def wing():
    x0, xm, x1, z0, z1 = -7.0, -4.75, -3.7, -21.15, -8.9
    span = (z1 - z0) / 3
    with A.at(90, x1, (z0 + z1) / 2):                        # its face to the street (u runs towards −z)
        ops = [T.op("round", (k - 1) * span, 3.05, 0.0, (7.3, 8.1, 8.8)[k], 8) for k in range(3)]
        tops = (9.2, 9.9, 10.6)
        for k, o in enumerate(ops):
            u = (k - 1) * span
            G.face("ladrill", u - span / 2, u + span / 2, -1.0, tops[k], BR, 0, [o])
            T.reveal("ladrill", o, x1 - xm, BR * 0.92, OLD * 1.08, 0, pmat=P_, sill=COBBLE)
            T.arch("ladrill", o, 0.42, BR * 1.08, 0.03)
            A.bx("mamposter", u - span / 2, u + span / 2, tops[k] - 0.01, tops[k] + 0.01, x0 - x1, 0, WALK, "Y")
            A.bx("mamposter", u - span / 2, u + span / 2, tops[k], tops[k] + 0.7, x0 - x1, x0 - x1 + 0.7, OLD, "xXzZY")
            if k:
                A.bx("ladrill", u - span / 2, u - span / 2 + 0.01, tops[k - 1], tops[k], x0 - x1, 0, BR, "x")
    A.bx("ladrill", x0, x1, -1, 10.6, z0, z0 + 0.4, BR, "zZxX")
    A.bx("mamposter", x0, x1, 10.6, 10.62, z0, z0 + 0.4, WALK, "Y")
    with A.side((x0, z0), (x0, z1)):
        A.rect("mamposter", -(z1 - z0) / 2, (z1 - z0) / 2, -1, 10.0, OLD * 0.97)


def tower():
    ring = rect_ring(-9.9, -5.07, -26.59, -21.15)
    G.body(ring, -1.0, 12.6, P_, OLD * 1.03, WALK)
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            for s in (-1, 1):                                # brick corners, in long and short work
                for k in range(16):
                    w = 0.75 if k % 2 else 0.45
                    A.rect("ladrill", *sorted((s * L / 2, s * (L / 2 - w))), k * 0.8 - 0.4, k * 0.8 + 0.4 if k < 15 else 12.6, BR, 0.02)
            A.rect("ladrill", -L / 2, L / 2, -1, 1.5, BR * 0.96, 0.03)
            for y in np.arange(2.3, 12, 0.92):
                A.rect(P_, -L / 2, L / 2, y, y + 0.04, OLD * 0.85, 0.012)
        G.ragged(a, b, 12.6, 0.6, OLD, "ladrill", 0.9)


def main():
    front(); blocks(); wing(); tower()
    A.save("Q2452989", [(-11.6, 1.7), (8.4, 1.7), (8.4, -4.8), (3.0, -4.8), (3.0, -1.6), (-3.0, -1.6), (-3.0, -8.9), (-3.6, -21.2), (-4.9, -26.8), (-10.1, -26.8), (-10.1, -21.0), (-7.2, -20.9), (-7.2, -9.1), (-11.6, -9.1)], vary=0.12, freq=0.12)


if __name__ == "__main__":
    main()
