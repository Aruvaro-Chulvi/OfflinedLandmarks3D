"""
El Bañuelo (Q97603021), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Bath of the Walnut Tree, 11th century, behind a house of the Carrera del Darro; restored by
Leopoldo Torres Balbás in 1928. Public domain.

Plan from OpenStreetMap way 182781541 and its parts (© OpenStreetMap contributors, ODbL); the roofs from the PNOA
orthophoto (IGN); the house, its courtyard and the star-shaped skylights from photographs of Wikimedia Commons (see
meta.json); ground from the IGN terrain model: the baths are set into the hill. The house looks to +Z (150.5°).

    python model_sources/Q97603021_el_banuelo.py   -> models/Q97603021/model.glb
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

R = np.random.default_rng(1077)
LIME = arr((0.92, 0.88, 0.79))
RUB = arr((0.82, 0.75, 0.655))
CREAM = arr((0.93, 0.89, 0.80))
BR = arr((0.86, 0.73, 0.60))
GLASS = arr((0.62, 0.70, 0.72))
BATHS = [(-5.39, 5.40), (-5.65, -14.04), (5.68, -13.22), (5.62, -12.14), (7.31, -12.17), (6.18, 4.05), (6.07, 5.45)]
ROOF = 6.8                                                   # the lime roof between the vaults; the bath floor lies lower


def skylight(x, y, z, star, tilt=0.0):
    n = 16 if star else 8
    P = [((0.3 if star and i % 2 == 0 else 0.19 if star else 0.24) * math.cos(2 * math.pi * i / n + 0.2),
          (0.3 if star and i % 2 == 0 else 0.19 if star else 0.24) * math.sin(2 * math.pi * i / n + 0.2)) for i in range(n)]
    A.prism("plaster", 0.35, 0.32, y - 0.25, y + 0.14, LIME * 1.02, 8, x, z)
    A.deck("glass", G.up_ring([(x + a, z + b) for a, b in P]), y + 0.17, GLASS)


def barrel(x0, x1, z0, z1, y, h, axis, c=LIME, n=8):
    """The back of a barrel vault under its lime coat, with its two ends."""
    t = np.linspace(0, math.pi, n + 1)
    if axis == "x":
        zc, r = (z0 + z1) / 2, (z1 - z0) / 2
        L = [(zc + r * math.cos(a), y + h * math.sin(a)) for a in t]
        for (a, b), (e, f) in zip(L, L[1:]):
            A.up("plaster", [(x0, b, a), (x1, b, a), (x1, f, e), (x0, f, e)], c)
        for x, s in ((x0, -1), (x1, 1)):
            A.add("plaster", [(x, b, a) for a, b in L], c * 0.96, (s, 0, 0))
    else:
        xc, r = (x0 + x1) / 2, (x1 - x0) / 2
        L = [(xc + r * math.cos(a), y + h * math.sin(a)) for a in t]
        for (a, b), (e, f) in zip(L, L[1:]):
            A.up("plaster", [(a, b, z0), (a, b, z1), (e, f, z1), (e, f, z0)], c)
        for z, s in ((z0, -1), (z1, 1)):
            A.add("plaster", [(a, b, z) for a, b in L], c * 0.96, (0, 0, s))


def baths():
    G.body(BATHS, -1.0, ROOF + 0.35, "mamposter", RUB)
    A.deck("plaster", G.up_ring(BATHS), ROOF, LIME * 0.97)
    for a, b, L in A.sides(BATHS):                           # the kerb of the roof
        with A.side(a, b):
            A.bx("plaster", -L / 2, L / 2, ROOF, ROOF + 0.35, -0.3, 0.0, LIME, "zY")
    x0, x1 = -4.9, 5.7
    barrel(x0, x1, 1.0, 4.7, ROOF, 0.75, "x")                # changing room and cold room
    barrel(x0, x1, -1.9, 0.6, ROOF, 0.55, "x")               # the warm room: galleries on three sides and its middle
    barrel(-4.9, -2.6, -8.2, -2.1, ROOF, 0.55, "z")
    barrel(3.8, 6.1, -8.2, -2.1, ROOF, 0.55, "z")
    A.bx("plaster", -2.3, 3.5, ROOF, ROOF + 0.55, -8.0, -2.3, LIME * 0.98, "xXzZ")
    P = [(-2.3, -8.0), (3.5, -8.0), (3.5, -2.3), (-2.3, -2.3)]
    cx, cz = 0.6, -5.15
    for k in range(4):                                       # the domed vault in the middle
        a, b = P[k], P[(k + 1) % 4]
        for (f0, h0), (f1, h1) in zip(((1, 0), (0.86, 0.5), (0.6, 0.85), (0.3, 1.05)), ((0.86, 0.5), (0.6, 0.85), (0.3, 1.05), (0, 1.12))):
            q = lambda p, f, h: (cx + (p[0] - cx) * f, ROOF + 0.55 + h, cz + (p[1] - cz) * f)      # noqa: E731
            A.up("plaster", [q(a, f0, h0), q(b, f0, h0), q(b, f1, h1), q(a, f1, h1)] if f1 else [q(a, f0, h0), q(b, f0, h0), q(a, 0, h1)], LIME * (1 + 0.012 * k))
    barrel(-3.4, 4.6, -12.0, -8.6, ROOF, 0.7, "x")           # the hot room and its alcoves
    barrel(-5.0, -3.6, -11.6, -9.0, ROOF, 0.4, "z")
    barrel(4.7, 6.3, -11.6, -9.0, ROOF, 0.4, "z")
    for z, h, r, n, rows in ((2.85, 0.75, 1.85, 6, (-0.5, 0.5)), (-0.65, 0.55, 1.25, 6, (0,)), (-10.3, 0.7, 1.7, 5, (-0.5, 0.5))):
        for j, f in enumerate(rows):
            for k in range(n):
                x = (x0 + 0.9 if n == 6 else -2.8) + (9.0 if n == 6 else 6.8) * k / (n - 1)
                skylight(x, ROOF + h * math.sqrt(1 - f * f), z + f * r, (k + j) % 2 == 0)
    for x in (-3.75, 4.95):
        for k in range(4):
            skylight(x, ROOF + 0.55, -7.4 + 1.5 * k, k % 2 == 1)
    for r, n, h in ((1.75, 8, 0.86), (0.95, 6, 1.03)):
        for k in range(n):
            t = 2 * math.pi * (k + 0.5) / n
            skylight(cx + r * math.cos(t), ROOF + 0.5 + h, cz + r * math.sin(t), k % 2 == 0)
    skylight(cx, ROOF + 1.67, cz, True)
    A.bx("ladrill", 2.4, 3.1, ROOF, ROOF + 1.9, -13.2, -12.5, BR, "xXzZ")
    A.bx("ladrill", 2.3, 3.2, ROOF + 1.9, ROOF + 2.05, -13.3, -12.4, BR * 1.05, "xXzZYy")


def court():
    Y = 0.7
    ring = [(-0.75, 5.42), (5.67, 5.42), (5.33, 13.4), (-0.93, 13.4)]
    A.deck("empedrado", G.up_ring(ring), Y, COBBLE * 0.95)
    for a, b, h, c in (((-0.75, 5.42), (6.07, 5.42), ROOF, RUB), ((5.67, 5.42), (5.33, 13.4), 6.6, CREAM), ((-0.93, 13.4), (-0.75, 5.42), 4.6, BR), ((5.33, 13.4), (-0.93, 13.4), 6.2, CREAM)):
        with A.side(a, b):
            L = math.dist(a, b)
            A.rect("ladrill" if c is BR else "mamposter" if c is RUB else "plaster", -L / 2, L / 2, Y - 0.5, h, c)
    with A.side((-0.75, 5.44), (6.07, 5.44)):                # brick piers and the door of the baths, ivy above
        for u in (-2.6, -0.4, 1.8):
            A.bx("ladrill", u - 0.35, u + 0.35, Y, Y + 3.0, 0, 0.4, BR, "xXZY")
        o = T.op("shoe", 0.7, 1.1, Y, Y + 2.2, 5)
        A.flat("stone", T.outline(o), DARK, 0.03)
        T.arch("ladrill", o, 0.28, BR * 1.05, 0.05)
    for k in range(9):
        A.clump(-0.4 + 0.75 * k, 4.6 + 0.8 * R.uniform(-1, 1), 5.75, R.uniform(0.7, 1.0), arr((0.24, 0.36, 0.16)) * R.uniform(0.85, 1.15), 40 + k, 5, 0.8)
    x0, x1, z0, z1 = 0.4, 3.3, 9.2, 12.1
    A.bx("marmol", x0, x1, Y, Y + 0.16, z0, z1, WHITE, "xXzZ")
    A.tiled("marmol", x0, x1, z0, z1, Y + 0.16, WHITE, [(x0 + 0.4, x1 - 0.4, z0 + 0.4, z1 - 0.4)])
    A.deck("water", [(x0 + 0.4, z1 - 0.4), (x1 - 0.4, z1 - 0.4), (x1 - 0.4, z0 + 0.4), (x0 + 0.4, z0 + 0.4)], Y + 0.1, WATER)


def strip():
    """The rooms along the courtyard, under a lean-to roof."""
    ring = [(-5.57, 13.3), (-5.39, 5.40), (-0.75, 5.42), (-0.93, 13.3)]
    G.body(ring, -1, 4.6, "plaster", CREAM * 0.97)
    A.up("teja", [(-0.6, 4.55, 5.42), (-0.75, 4.55, 13.3), (-5.6, 5.9, 13.3), (-5.4, 5.9, 5.42)], TILE)
    with A.side((-5.39, 5.4), (-5.57, 13.3)):
        A.rect("plaster", -3.95, 3.95, 4.6, 5.9, CREAM * 0.97)
    for z in (5.42, 13.3):
        A.add("plaster", [(-5.45, 4.6, z), (-0.8, 4.6, z), (-5.45, 5.9, z)], CREAM * 0.97, (0, 0, -1 if z < 8 else 1))


def house():
    """The house on the Carrera del Darro: courses of brick between lime-washed panels, two floors, tiled roof."""
    x0, x1, z0, z1, H = -5.6, 5.2, 13.3, 17.2, 6.4
    front = [(-3.9, 1.35, 0.75, 1.25), (-1.5, 1.35, 0.75, 1.25), (-4.0, 4.0, 0.85, 1.35), (-1.4, 4.0, 0.85, 1.35), (1.2, 4.0, 0.85, 1.35), (3.6, 4.0, 0.85, 1.35)]
    side = [(-0.3, 0.55, 1.15, 2.2), (0.1, 4.0, 0.95, 1.4)]
    for a, b, wins in (((x0, z1), (x1, z1), front), ((x1, z1), (x1, z0), side), ((x1, z0), (x0, z0), [(0.8, 4.0, 0.9, 1.3), (-2.2, 4.0, 0.9, 1.3)]), ((x0, z0), (x0, z1), [])):
        L = math.dist(a, b)
        with A.side(a, b):
            G.windows("plaster", -L / 2, L / 2, -1.6, H, CREAM, wins, d=0.16, pane=WOOD * 0.8, pmat="madera")
            for u, y, w, h in wins:                          # shutters: rails of the leaves, wooden lintel
                A.bx("madera", u - w / 2 - 0.2, u + w / 2 + 0.2, y + h, y + h + 0.16, 0, 0.03, WOOD, "ZxXyY")
                A.bx("madera", u - 0.03, u + 0.03, y, y + h, -0.16, -0.12, WOOD * 0.6, "xXZ")
            if a[1] != b[1] or a[1] == z1:
                gaps = [(q[0] - q[2] / 2, q[0] + q[2] / 2, q[1], q[1] + q[3] + 0.16) for q in wins]
                def bar(u0, u1, y0, y1, w=0.02):
                    cut = sorted((g[0], g[1]) for g in gaps if g[2] < y1 and g[3] > y0 and g[1] > u0 and g[0] < u1)
                    u = u0
                    for p, q in cut + [(u1, u1)]:
                        if p - u > 0.05:
                            A.rect("ladrill", u, min(p, u1), y0, y1, BR * R.uniform(0.96, 1.05), w)
                        u = max(u, q)
                for y in (0.75, 1.55, 2.35):
                    bar(-L / 2, L / 2, y, y + 0.14)
                bar(-L / 2, L / 2, 3.05, 3.45, 0.05)
                for s in (-1, 1):
                    for k in range(15):
                        w = 0.62 if k % 2 else 0.42
                        bar(*sorted((s * L / 2, s * (L / 2 - w))), 0.3 + k * 0.41, 0.3 + (k + 1) * 0.41, 0.025)
                for q in wins[2:] if len(wins) > 2 else wins[1:]:
                    bar(q[0] - q[2] / 2 - 0.3, q[0] - q[2] / 2, q[1], q[1] + q[3])
                    bar(q[0] + q[2] / 2, q[0] + q[2] / 2 + 0.3, q[1], q[1] + q[3])
                A.rect("mamposter", -L / 2, L / 2 if a[1] == b[1] else -0.9, -1.6, 0.6, RUB, 0.04)
    G.roof([(x0, z1), (x1, z1), (x1, z0), (x0, z0)], H + 0.15, 1.35, (0, None), over=0.55)
    G.gable((x0, z0), (x0, z1), H, 1.35, CREAM)


def main():
    baths(); court(); strip(); house()
    A.save("Q97603021", [(-5.8, 17.4), (5.4, 17.4), (5.5, 13.4), (5.9, 5.6), (6.3, 5.6), (6.4, 4.1), (7.5, -12.3), (5.8, -12.3), (5.8, -13.4), (-5.8, -14.2), (-5.6, 5.4)], vary=0.12, freq=0.15)


if __name__ == "__main__":
    main()
