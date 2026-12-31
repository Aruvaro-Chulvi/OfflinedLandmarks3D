"""
Madraza de Granada (Q4115057), Palacio de la Madraza — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the madrasa of Yusuf I (1349), town hall from 1500, given its Baroque front by José de Bada (1722–1729).
Public domain.

Plan from OpenStreetMap way 124074945 and its parts (© OpenStreetMap contributors, ODbL); the roofs, the glazed
courtyard and the glass lantern of the oratory from the PNOA orthophoto (IGN); heights scaled on photographs of
Wikimedia Commons (see meta.json). The front on Calle Oficios looks to +Z (326.4°).

    python model_sources/Q4115057_madraza_de_granada.py   -> models/Q4115057/model.glb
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

import villakit as V  # noqa: E402

R = np.random.default_rng(1349)
GREY = arr((0.50, 0.505, 0.52))
JOINT = arr((0.91, 0.90, 0.86))
STONE = arr((0.90, 0.835, 0.70))
MARB = arr((0.70, 0.70, 0.685))
WALL = arr((0.93, 0.875, 0.76))
LEAF = arr((0.50, 0.30, 0.215))
P_ = "plaster"
H = 12.3


def ashlar(u0, u1, y0, y1, gaps, w=0.0):
    """The painted ashlar: white joints on grey, left out at the openings and their frames."""
    A_ = 0.05
    k, y, h = 0, y0, 0.56
    while y < y1 - 0.1:
        cut = sorted((g[0], g[1]) for g in gaps if g[2] < y + h and g[3] > y)
        free, u = [], u0
        for a, b in cut + [(u1, u1)]:
            if a - u > 0.02:
                free.append((u, min(a, u1)))
            u = max(u, b)
        for a, b in free:
            A.rect(P_, a, b, y - A_ / 2, y + A_ / 2, JOINT, w + 0.02)
        x = u0 + (0.55 if k % 2 else 1.1)
        while x < u1:
            if any(a < x - 0.05 and x + 0.05 < b for a, b in free):
                A.rect(P_, x - A_ / 2, x + A_ / 2, y + A_ / 2, min(y1, y + h - A_ / 2), JOINT, w + 0.02)
            x += 1.1
        y += h; k += 1


def scroll(u, y, s, w, c):
    """A curl of the carved stone: a disc with its eye."""
    A.disc("stone", u, y, s, c, w, 9)
    A.disc("stone", u, y, s * 0.45, c * 0.72, w + 0.02, 7)


def balcony(u, big, arms=None):
    """A bay of the main floor: carved consoles, the balcony with its railing, the window and its baroque frame."""
    k = 1.0 if big else 0.84
    y, w, h = 5.9, 1.75 * k, 3.4
    c = STONE
    for i in range(3):                                       # the moulded slab
        A.bx("stone", u - (1.55 - 0.14 * i) * k, u + (1.55 - 0.14 * i) * k, y - 0.16 * (i + 1), y - 0.16 * i, 0, (0.95 - 0.2 * i) * k, c * (1.03 - 0.03 * i), "xXZYy")
    for s in (-1, -0.33, 0.33, 1):
        A.bx("stone", u + s * 1.1 * k - 0.13, u + s * 1.1 * k + 0.13, y - 0.95, y - 0.48, 0, 0.42, c * 0.94, "xXZy")
        scroll(u + s * 1.1 * k, y - 0.72, 0.15, 0.44, c)
    W = 1.42 * k
    with A.at(0, 0, 0):
        V.rail(u - W, u + W, y, 0.85 * k, 1.0, IRON, 0.17)
        for s in (-1, 1):
            for z in np.linspace(0.12, 0.7 * k, 4):
                A.bx("hierro", u + s * W - 0.015, u + s * W + 0.015, y, y + 1.0, z - 0.015, z + 0.015, IRON, "xXzZ")
            A.bx("hierro", u + s * W - 0.025, u + s * W + 0.025, y + 0.96, y + 1.02, 0, 0.87 * k, IRON, "xXyY")
    for s in (-1, 1):                                        # the frame: jambs with scrolls, broken pediment, crest
        x0, x1 = sorted((u + s * w / 2, u + s * (w / 2 + 0.36)))
        A.bx("stone", x0, x1, y, y + h, 0, 0.16, c, "xXZ")
        for t, r in ((0.35, 0.2), (1.5, 0.24), (2.7, 0.27), (3.4, 0.24)):
            scroll(u + s * (w / 2 + 0.36), y + t, r, 0.19, c * R.uniform(0.95, 1.05))
        A.bx("stone", *sorted((u + s * 0.35, u + s * (w / 2 + 0.55))), y + h + 0.12, y + h + 0.36, 0, 0.36, c * 1.03, "xXZYy")
        scroll(u + s * 0.45, y + h + 0.52, 0.24, 0.3, c)
    A.bx("stone", u - w / 2 - 0.36, u + w / 2 + 0.36, y + h, y + h + 0.13, 0, 0.2, c * 0.96, "xXZYy")
    A.flat("stone", [(u - 0.42, y + h + 0.36), (u + 0.42, y + h + 0.36), (u + 0.5, y + h + 0.9), (u + 0.22, y + h + 1.3), (u, y + h + 1.15), (u - 0.22, y + h + 1.3), (u - 0.5, y + h + 0.9)], c * 1.02, 0.28)
    A.disc("stone", u, y + h + 0.82, 0.24, c * 0.78, 0.31, 10)
    return A.op(u, w, y, y + h, 0)


def coat(u, y, k=1.0):
    """A coat of arms in its cartouche, across the string course."""
    c = STONE * 1.03
    A.flat("stone", [(u - 0.62 * k, y), (u - 0.8 * k, y + 1.0 * k), (u - 0.55 * k, y + 1.9 * k), (u, y + 2.25 * k), (u + 0.55 * k, y + 1.9 * k), (u + 0.8 * k, y + 1.0 * k), (u + 0.62 * k, y), (u + 0.2 * k, y - 0.5 * k), (u, y - 0.85 * k), (u - 0.2 * k, y - 0.5 * k)][::-1], c, 0.22)
    A.flat("stone", [(u - 0.4 * k, y + 0.35 * k), (u - 0.45 * k, y + 1.4 * k), (u + 0.45 * k, y + 1.4 * k), (u + 0.4 * k, y + 0.35 * k), (u, y + 0.05 * k)][::-1], c * 0.8, 0.26)
    for s in (-1, 1):
        for t, r in ((0.1, 0.2), (1.0, 0.22), (1.85, 0.2)):
            scroll(u + s * 0.7 * k, y + t * k, r * k, 0.25, c)
    A.ball("stone", u, y + 2.35 * k, 0.15, 0.2 * k, c, 6)


def leaves(o, d, rows=4):
    """What closes a window: two panelled leaves with small panes."""
    u, w, y0, ap, _ = o
    for s in (-1, 1):
        a, b = sorted((u + s * 0.03, u + s * (w / 2 - 0.05)))
        A.rect("madera", a, b, y0 + 0.05, ap - 0.05, LEAF, d)
        A.rect("madera", a + 0.09, b - 0.09, y0 + 0.14, y0 + (ap - y0) * 0.3, LEAF * 0.72, d + 0.01)
        n = rows
        for k in range(n):
            t0 = y0 + (ap - y0) * (0.34 + 0.62 * k / n)
            t1 = y0 + (ap - y0) * (0.34 + 0.62 * (k + 1) / n) - 0.06
            A.rect("glass", a + 0.09, (a + b) / 2 - 0.025, t0, t1, (0.24, 0.28, 0.32), d + 0.012)
            A.rect("glass", (a + b) / 2 + 0.025, b - 0.09, t0, t1, (0.26, 0.30, 0.34), d + 0.012)


def grille(u, w, y0, y1):
    A.band("stone", A.op(u, w, y0, y1, 0), 0.16, MARB * 0.9, 0.05, foot=True)
    for k in range(7):
        x = u - w / 2 + (k + 0.5) * w / 7
        A.bx("hierro", x - 0.018, x + 0.018, y0, y1, 0.14, 0.18, IRON, "xXZ")
    for y in np.linspace(y0 + 0.1, y1 - 0.1, 4):
        A.bx("hierro", u - w / 2, u + w / 2, y - 0.02, y + 0.02, 0.13, 0.17, IRON, "yYZ")


def street(a, b, bays, portal=None, y1=H, arms=(), doors=()):
    """A front of painted ashlar with its bays [(u, big)], a door and its coats of arms."""
    L = math.dist(a, b)
    with A.side(a, b):
        ops, gaps = [], []
        for u, big in bays:
            ops.append(balcony(u, big))
            k = 1.0 if big else 0.84
            gaps.append((u - 1.35 * k, u + 1.35 * k, 5.9 - 1.0, 10.5))
            if u != portal and u not in doors:
                ops.append(A.op(u, 1.35, 2.35, 4.5, 0)); gaps.append((u - 0.85, u + 0.85, 2.2, 4.65)); grille(u, 1.35, 2.35, 4.5)
                ops.append(A.op(u, 0.8, 0.85, 1.55, 0)); gaps.append((u - 0.4, u + 0.4, 0.85, 1.55))
        for u in doors:
            ops.append(A.op(u, 1.2, 0.0, 2.7, 0)); gaps.append((u - 0.85, u + 0.85, 0, 3.4))
            A.band("stone", ops[-1], 0.24, MARB, 0.1)
            A.bx("stone", u - 1.0, u + 1.0, 2.95, 3.15, 0, 0.28, MARB * 1.05, "xXZYy")
            ops.append(A.op(u, 1.1, 3.4, 4.5, 0)); gaps.append((u - 0.75, u + 0.75, 3.2, 4.65)); grille(u, 1.1, 3.4, 4.5)
        if portal is not None:
            u = portal
            ops.append(A.op(u, 2.1, 0.0, 3.7, 0)); gaps.append((u - 1.9, u + 1.9, 0, 4.9))
            for s in (-1, 1):                                # the grey marble portal: columns, entablature, scrolls
                A.bx("marmol", *sorted((u + s * 1.05, u + s * 1.8)), 0, 3.9, 0, 0.2, MARB * 0.95, "xXZ")
                A.column("marmol", u + s * 1.45, 0.42, 0.5, 3.75, 0.19, MARB * 1.08, "corinthian", 10)
                A.bx("marmol", u + s * 1.45 - 0.3, u + s * 1.45 + 0.3, 0, 0.5, 0, 0.72, MARB, "xXZY")
                scroll(u + s * 0.75, 4.75, 0.26, 0.36, MARB * 1.05)
            A.bx("marmol", u - 1.85, u + 1.85, 3.75, 4.15, 0, 0.62, MARB, "xXZYy")
            A.bx("marmol", u - 2.0, u + 2.0, 4.15, 4.35, 0, 0.8, MARB * 1.08, "xXZYy")
            A.flat("marmol", [(u - 0.6, 4.35), (u + 0.6, 4.35), (u + 0.45, 4.95), (u - 0.45, 4.95)], MARB * 1.05, 0.3)
        for u in arms:
            gaps.append((u - 0.65, u + 0.65, 4.3, 7.6)); coat(u, 5.3)
        gaps.append((-99, 99, 5.02, 5.5))
        A.wall(P_, -L / 2, L / 2, -1.0, y1, GREY, 0, ops)
        for o in ops:
            deep = 0.28
            A.recess("stone", o, deep, STONE * 0.8 if o[2] > 5 else MARB * 0.8, DARK, pmat="madera")
            leaves(o, -deep + 0.02, 5 if o[3] - o[2] > 3 else 2)
        ashlar(-L / 2, L / 2, 1.25, y1 - 0.25, gaps)
        A.bx("stone", -L / 2, L / 2, 5.1, 5.42, 0, 0.14, STONE, "xXZYy")
        A.bx("marmol", -L / 2, L / 2, -1.0, 1.2, 0, 0.06, MARB * 0.92, "xXZY")


def fronts():
    # u of a bay = its x − 6.68 on the long front (from x −9.04 to 22.4)
    m = (-9.04 + 22.39) / 2
    street((-9.04, 12.29), (22.39, 12.18), [(x - m, b) for x, b in ((-6.4, 1), (-1.9, 0), (2.5, 1), (7.0, 0), (11.3, 1), (15.6, 0), (19.9, 1))], portal=2.5 - m,
           arms=(-4.15 - m, 0.3 - m, 4.75 - m, 9.15 - m, 13.45 - m), doors=(-6.4 - m,))
    street((-14.99, 16.32), (-9.08, 16.57), [(0.0, 1)])
    street((-9.08, 16.57), (-9.04, 12.29), [], doors=())
    street((22.39, 12.18), (22.41, 2.09), [])
    with A.side((22.39, 12.18), (22.41, 2.09)):              # the niche with the old arms at the corner
        A.bx("stone", -4.5, -2.7, 7.2, 10.0, 0, 0.18, MARB * 0.95, "xXZYy")
        o = T.op("pointed", -3.6, 1.2, 7.5, 9.6, 6)
        A.flat("stone", T.outline(o), MARB * 0.6, 0.2)
        A.disc("stone", -3.6, 8.4, 0.42, STONE * 0.85, 0.24, 10)


def blocks():
    # way parts of OpenStreetMap: (ring, height)
    P69 = [(1.65, -6.46), (-14.37, -6.58), (-14.3, -15.29), (-2.54, -15.19), (1.72, -15.51)]
    P70 = [(-0.14, -3.72), (-10.09, -3.67), (-11.18, 3.46), (-10.92, -1.1), (-16.45, -1.23), (-16.5, -6.6), (-0.11, -6.47)]
    P68 = [(11.1, -12.69), (11.14, -6.38), (1.65, -6.46), (1.72, -15.51), (4.85, -15.75), (12.52, -15.07), (12.5, -12.87)]
    G.body(P69, -1, 9.6, P_, WALL)
    G.body(P70, -1, 8.2, P_, WALL * 0.98, TILE)
    G.body(P68, -1, 8.0, P_, WALL * 0.97, TILE * 0.98)
    G.body([(-14.99, 16.32), (-14.59, 7.84), (-11.45, 7.97), (-11.2, 3.94), (-10.09, -3.67), (-0.14, -3.72), (-0.2, 4.53), (11.32, 4.63), (11.33, 2.09), (22.41, 2.09)], -1, H, P_, WALL, skip=(9,) )
    # tiled roofs: the street range, the wing on the lane, the ranges round the courtyard, the great hall behind
    G.roof([(-14.8, 12.2), (22.4, 12.2), (22.4, 4.5), (-14.8, 4.5)], H + 0.2, 2.3, (None, None), over=0.75)
    G.roof([(-15.0, 8.0), (-15.0, 16.4), (-9.1, 16.4), (-9.1, 8.0)], H + 0.24, 1.9, (0, None), over=0.75)
    G.roof([(-10.1, -3.7), (-10.1, 6.5), (0.0, 6.5), (0.0, -3.7)], H + 0.18, 2.3, (None, 0), over=0.3)
    G.roof([(-0.4, 6.0), (11.4, 6.0), (11.4, 1.2), (-0.4, 1.2)], H + 0.1, 1.4, (0, 0), over=0.2)
    G.roof([(-14.35, -6.5), (1.7, -6.5), (1.7, -15.3), (-14.35, -15.3)], 9.8, 2.5, (None, None), over=0.4)
    G.body(rect_ring(11.3, 16.9, -6.4, 2.2), -1, 10.6, P_, WALL * 0.98)
    G.roof([(11.3, 2.2), (11.3, -6.4), (16.9, -6.4), (16.9, 2.2)], 10.8, 1.9, (None, None), over=0.35)
    A.bx(P_, 16.9, 22.4, -1, 9.8, -6.4, 2.1, WALL, "xXz")
    A.bx("ladrill", 16.9, 22.4, 9.8, 9.82, -6.4, 2.1, BRICK * 0.95, "Y")
    for x0, x1, z0, z1 in ((16.9, 22.4, -6.4, -6.1), (22.1, 22.4, -6.1, 2.1)):
        A.bx(P_, x0, x1, 9.8, 10.7, z0, z1, WALL, "xXzZY")
    for k in range(3):
        A.bx("zinc", 18.2 + 1.2 * k, 19.0 + 1.2 * k, 9.82, 10.8, -4.6, -3.8, (0.78, 0.79, 0.80), "xXzZY")


def patio():
    """The courtyard, under its pyramid of glass."""
    x0, x1, z0, z1, y = 1.6, 10.2, -5.7, 1.2, 9.6
    A.bx(P_, -0.15, 11.3, 7.9, y, -6.45, 4.6, WALL, "xXzZ")
    A.tiled("teja", -0.15, 11.3, -6.45, 4.6, y, TILE, [(x0, x1, z0, z1)])
    for a, b in (((x0, z1), (x1, z1)), ((x1, z1), (x1, z0)), ((x1, z0), (x0, z0)), ((x0, z0), (x0, z1))):
        L = math.dist(a, b)
        with A.side(a, b):
            A.bx("hierro", -L / 2, L / 2, y, y + 0.6, -0.15, 0, (0.52, 0.40, 0.36), "xXzZY")
    c = ((x0 + x1) / 2, y + 2.3, (z0 + z1) / 2)
    P = [(x0, y + 0.6, z0), (x1, y + 0.6, z0), (x1, y + 0.6, z1), (x0, y + 0.6, z1)]
    for i in range(4):
        a, b = arr(P[i]), arr(P[(i + 1) % 4])
        A.up("glass", [a, b, c], arr((0.42, 0.55, 0.66)) * (1 + 0.05 * i))
        A.limb("hierro", a, c, 0.07, 0.07, (0.60, 0.62, 0.64), 4)
        for f in (0.2, 0.4, 0.6, 0.8):
            q = a + (b - a) * f
            t = 1 - abs(2 * f - 1)
            A.limb("hierro", q, q + (arr(c) - (a + b) / 2) * t, 0.035, 0.035, (0.60, 0.62, 0.64), 4)


def oratory():
    """The oratory of 1349: a square room with its octagonal lantern, now under glass."""
    cx, cz, y = 5.6, -11.0, 9.4
    G.body(rect_ring(cx - 3.7, cx + 3.7, cz - 3.9, cz + 3.9), 7.9, y, P_, WALL, TILE)
    for k in range(8):
        a, b = (math.pi / 8 + k * math.pi / 4), (math.pi / 8 + (k + 1) * math.pi / 4)
        p, q = arr((cx + 3.2 * math.cos(a), 0, cz + 3.2 * math.sin(a))), arr((cx + 3.2 * math.cos(b), 0, cz + 3.2 * math.sin(b)))
        n = (math.cos((a + b) / 2), 0, math.sin((a + b) / 2))
        A.add("glass", [p + (0, y, 0), q + (0, y, 0), q + (0, y + 1.5, 0), p + (0, y + 1.5, 0)], (0.42, 0.52, 0.60), n)
        A.up("glass", [p + (0, y + 1.5, 0), q + (0, y + 1.5, 0), (cx, y + 2.9, cz)], arr((0.45, 0.57, 0.67)) * (1 + 0.04 * (k % 3)))
        A.limb("hierro", p + (0, y, 0), p + (0, y + 1.5, 0), 0.07, 0.07, (0.60, 0.62, 0.64), 4)
        A.limb("hierro", p + (0, y + 1.5, 0), (cx, y + 2.9, cz), 0.06, 0.05, (0.60, 0.62, 0.64), 4)
        A.limb("hierro", p + (0, y + 1.5, 0), q + (0, y + 1.5, 0), 0.06, 0.06, (0.60, 0.62, 0.64), 4)


def main():
    fronts(); blocks(); patio(); oratory()
    A.save("Q4115057", [(2.63, 12.3), (-8.9, 12.4), (-9.0, 16.75), (-15.15, 16.5), (-14.75, 7.84), (-11.45, 7.97), (-10.92, -1.1), (-16.6, -1.1), (-16.6, -6.7), (-14.5, -6.7), (-14.45, -15.4), (4.85, -15.9), (12.65, -15.2), (12.6, -12.8), (11.3, -12.6), (11.3, -6.55), (22.55, -6.55), (22.55, 12.3)], vary=0.08, freq=0.2)


if __name__ == "__main__":
    main()
