"""
Corral del Carbón (Q954839), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: al-Funduq al-Jadida, the only Nasrid caravanserai kept whole in the Iberian Peninsula (before 1336).
Public domain.

Plan from OpenStreetMap relation 2788286 and its parts (© OpenStreetMap contributors, ODbL); roofs from the PNOA
orthophoto (IGN); heights of the portal and the galleries scaled on photographs of Wikimedia Commons (see meta.json).
The portal looks to +Z (303.2°).

    python model_sources/Q954839_corral_del_carbon.py   -> models/Q954839/model.glb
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

R = np.random.default_rng(1336)
PLA = arr((0.90, 0.84, 0.735))
BR = arr((0.87, 0.765, 0.655))
STONE = arr((0.86, 0.82, 0.74))
REND = arr((0.93, 0.885, 0.795))
VINE = arr((0.34, 0.45, 0.20))
X0, X1, Z0, Z1 = -14.6, 11.3, -12.35, 18.2
CX0, CX1, CZ0, CZ1 = -6.5, 7.8, -5.6, 10.5                   # the courtyard
GAL, EAVE = 2.3, 10.8
PX0, PX1, PZ, XC = -3.9, 5.2, 20.73, 0.65                    # the portal
F = (0.0, 4.0, 7.2, 10.4)


def wings():
    for a, b, wins in (((X0, Z1), (PX0, Z1), [(-2.4, 5.0, 0.9, 1.3), (1.6, 5.0, 0.9, 1.3), (-2.4, 8.2, 0.9, 1.3), (1.6, 8.2, 0.9, 1.3), (-2.0, 1.6, 0.9, 1.2)]),
                       ((PX1, Z1), (X1, Z1), [(-1.0, 5.0, 0.9, 1.3), (1.6, 8.2, 0.9, 1.3), (-1.0, 8.2, 0.9, 1.3)]),
                       ((X0, Z0), (X0, Z1), [(-9, 5.0, 0.9, 1.3), (-3, 5.0, 0.9, 1.3), (3, 5.0, 0.9, 1.3), (9, 5.0, 0.9, 1.3), (-9, 8.2, 0.9, 1.3), (-3, 8.2, 0.9, 1.3), (3, 8.2, 0.9, 1.3), (9, 8.2, 0.9, 1.3)]),
                       ((X1, Z1), (X1, Z0), [(-11, 8.2, 0.9, 1.3), (-6, 8.2, 0.9, 1.3)]), ((X1, Z0), (X0, Z0), [])):
        L = math.dist(a, b)
        with A.side(a, b):
            G.windows("plaster", -L / 2, L / 2, -1.5, EAVE, REND, wins, frame=PLA, d=0.25, pane=WOOD * 0.7, pmat="madera")
            A.rect("ladrill", -L / 2, L / 2, -1.5, 0.7, BR, 0.03)
    back = [(CX0 - GAL, CZ0 - GAL), (CX1 + GAL, CZ0 - GAL), (CX1 + GAL, CZ1 + GAL), (CX0 - GAL, CZ1 + GAL)]
    for a, b, L in A.sides(back):                            # behind the galleries
        with A.side(b, a):
            n = 6 if L < 19.5 else 7
            A.rect("plaster", -L / 2, L / 2, 0, F[3], WHITE * 0.97)
            for k in range(n):
                u = (k + 0.5 - n / 2) * L / n
                if a[1] == b[1] and a[1] > 0 and abs(u) < 2:
                    continue
                for j, y in enumerate(F[:3]):
                    A.rect("madera", u - 0.5, u + 0.5, y + 0.25, y + 2.45, WOOD * (0.75 if (k + j) % 2 else 0.45), 0.04)
    court = [(CX0, CZ1), (CX1, CZ1), (CX1, CZ0), (CX0, CZ0)]
    o = [(X0 - 0.5, Z1 + 0.5), (X1 + 0.5, Z1 + 0.5), (X1 + 0.5, Z0 - 0.5), (X0 - 0.5, Z0 - 0.5)]
    i = [(CX0 + 0.55, CZ1 - 0.55), (CX1 - 0.55, CZ1 - 0.55), (CX1 - 0.55, CZ0 + 0.55), (CX0 + 0.55, CZ0 + 0.55)]
    r = [((X0 + CX0) / 2, (Z1 + CZ1) / 2), ((X1 + CX1) / 2, (Z1 + CZ1) / 2), ((X1 + CX1) / 2, (Z0 + CZ0) / 2), ((X0 + CX0) / 2, (Z0 + CZ0) / 2)]
    for k in range(4):
        j = (k + 1) % 4
        q = lambda p, y: (p[0], y, p[1])                      # noqa: E731
        A.up("teja", [q(o[k], EAVE), q(o[j], EAVE), q(r[j], 13.25), q(r[k], 13.25)], TILE * (1 + 0.02 * k))
        A.up("teja", [q(r[k], 13.25), q(r[j], 13.25), q(i[j], EAVE - 0.1), q(i[k], EAVE - 0.1)], TILE * (1.03 - 0.02 * k))
        A.limb("teja", q(r[k], 13.25), q(r[j], 13.25), 0.15, 0.15, TILE * 1.07, 4)
        for (p, e), h in (((o[k], o[j]), EAVE), ((i[j], i[k]), EAVE - 0.1)):
            L = math.dist(p, e)
            with A.side(p, e):
                A.bx("madera", -L / 2, L / 2, h - 0.12, h + 0.02, -0.5, 0, WOOD * 0.8, "Zy")
                n = int(L / 0.62)
                for m in range(n + 1):
                    u = -L / 2 + m * L / n
                    A.bx("madera", u - 0.06, u + 0.06, h - 0.27, h - 0.12, -0.5, -0.07, WOOD * 0.7, "xXZy")
    # galleries: pillars of stone below, of brick above, beams on carved brackets, brick parapets
    for a, b, L in A.sides(court):
        n = 7 if L < 15 else 8
        with A.side(b, a):                                   # seen from the courtyard
            for k in range(n + 1):
                u = -L / 2 + k * L / n
                A.bx("stone", u - 0.29, u + 0.29, 0, F[1] - 0.55, -0.29, 0.29, STONE * R.uniform(0.9, 1.05), "xXzZ")
                A.bx("stone", u - 0.36, u + 0.36, 0, 0.35, -0.36, 0.36, STONE * 0.92, "xXzZY")
                for y0, y1 in ((F[1] + 0.25, F[2] - 0.5), (F[2] + 0.25, F[3] - 0.4)):
                    A.bx("ladrill", u - 0.25, u + 0.25, y0, y1, -0.25, 0.25, BR * R.uniform(0.95, 1.05), "xXzZ")
                for y in (F[1] - 0.55, F[2] - 0.5, F[3] - 0.4):
                    A.bx("madera", max(-L / 2, u - 0.8), min(L / 2, u + 0.8), y, y + 0.24, -0.2, 0.2, WOOD, "xXzZy")
            for j, y in enumerate((F[1] - 0.31, F[2] - 0.26, F[3] - 0.16)):
                A.bx("madera", -L / 2, L / 2, y, y + 0.3, -0.2, 0.2, WOOD * 0.95, "zZy")
                m = int(L / 0.5)
                for k in range(m):
                    u = -L / 2 + (k + 0.5) * L / m
                    A.bx("madera", u - 0.07, u + 0.07, y + 0.3, y + 0.46, 0.1, 0.32, WOOD * 0.75, "xXZy")
                if j < 2:
                    A.bx("ladrill", -L / 2, L / 2, F[j + 1] + 0.12, F[j + 1] + 1.12, -0.14, 0.14, BR, "zZ")
                    A.bx("madera", -L / 2, L / 2, F[j + 1] + 1.12, F[j + 1] + 1.22, -0.19, 0.19, WOOD * 1.1, "zZYy")
                    A.up("madera", [(-L / 2 - 2.3, F[j + 1] + 0.12, -2.3), (L / 2 + 2.3, F[j + 1] + 0.12, -2.3), (L / 2, F[j + 1] + 0.12, 0), (-L / 2, F[j + 1] + 0.12, 0)], BR * 0.95)
                    A.add("madera", [(-L / 2 - 2.3, F[j + 1] + 0.05, -2.3), (L / 2 + 2.3, F[j + 1] + 0.05, -2.3), (L / 2, F[j + 1] + 0.05, 0), (-L / 2, F[j + 1] + 0.05, 0)], WOOD * 0.7, (0, -1, 0))
    A.deck("empedrado", G.up_ring([(CX0 - GAL, CZ1 + GAL), (CX1 + GAL, CZ1 + GAL), (CX1 + GAL, CZ0 - GAL), (CX0 - GAL, CZ0 - GAL)]), 0.02, COBBLE * 0.93)
    x, z = (CX0 + CX1) / 2, (CZ0 + CZ1) / 2                   # the trough with its two spouts, cypresses in pots
    A.bx("losas", x - 2.2, x + 2.2, 0, 0.14, z - 1.7, z + 1.7, STONE, "xXzZY")
    A.bx("marmol", x - 1.1, x + 1.1, 0.14, 0.95, z - 0.6, z + 0.6, STONE * 1.03, "xXzZ")
    A.tiled("marmol", x - 1.1, x + 1.1, z - 0.6, z + 0.6, 0.95, STONE * 1.05, [(x - 0.92, x + 0.92, z - 0.42, z + 0.42)])
    A.bx("water", x - 0.92, x + 0.92, 0.8, 0.85, z - 0.42, z + 0.42, WATER, "Y")
    for s in (-1, 1):
        A.bx("marmol", x + s * 1.3 - 0.22, x + s * 1.3 + 0.22, 0.14, 1.2, z - 0.25, z + 0.25, STONE, "xXzZY")
        A.ball("marmol", x + s * 1.3, 1.35, z, 0.2, STONE * 1.03, 6)
        for t in (-1, 1):
            A.prism("ladrill", 0.3, 0.42, 0, 0.65, arr((0.72, 0.47, 0.35)), 8, x + s * 2.7, z + t * 2.3)
            for k, (h, q) in enumerate(((1.1, 0.34), (2.1, 0.3), (3.0, 0.2))):
                A.clump(x + s * 2.7, h, z + t * 2.3, q, arr((0.17, 0.28, 0.15)), 20 + 9 * k + s + 2 * t, 5, 2.2)
    for k, (x, z) in enumerate(((CX0 + 0.5, -3.6), (CX0 + 0.5, 4.5), (CX1 - 0.5, -1.6), (CX1 - 0.5, 6.5), (-2.4, CZ0 + 0.5), (3.7, CZ0 + 0.5), (-2.4, CZ1 - 0.5), (3.7, CZ1 - 0.5))):
        G.pot_vine(x, z, 0, 9.3, VINE, 60 + 8 * k)
        for m in range(4):
            q = np.random.default_rng(500 + 10 * k + m)
            d = arr(((CX0 + CX1) / 2 - x, (CZ0 + CZ1) / 2 - z)); d /= np.linalg.norm(d)
            A.clump(x + d[0] * (0.7 + 0.5 * m) + q.normal(0, 0.8) * abs(d[1]), 9.5 + q.uniform(-0.2, 0.2), z + d[1] * (0.7 + 0.5 * m) + q.normal(0, 0.8) * abs(d[0]), q.uniform(0.5, 0.85), VINE * q.uniform(0.85, 1.2), 700 + 10 * k + m, 4, 0.35)


def portal():
    H, ZB = 14.5, 17.0
    f = T.op("shoe", 0.0, 5.3, 0.0, 9.0, 12)
    with A.at(0, XC, PZ):
        w = (PX1 - PX0) / 2
        G.face("ladrill", -w, w, -1.0, H, BR, 0, [f])
        T.reveal("ladrill", f, 1.0, BR * 0.93, None, 0, sill=STONE)
        for u in (-1, 1):                                    # the corner piers
            A.bx("ladrill", *sorted((u * w, u * (w - 1.0))), -1.0, H, 0, 0.3, BR * 1.02, "xXZY")
        T.arch("ladrill", f, 0.55, BR * 1.07, 0.1, edge=0.1)
        for k in range(17):                                  # its scalloped rim
            t = math.radians(-14 + 208 * k / 16)
            r, cy = 3.07 + 0.66, 9.0 - 3.07
            A.disc("ladrill", r * math.cos(t), cy + r * math.sin(t), 0.3, BR * (1.05 if k % 2 else 0.95), 0.16, 8)
        A.rect("stucco", -3.55, 3.55, 9.95, 10.3, PLA, 0.05)
        for s in (-1, 1):                                    # carved plaster in the corners over the arch
            P = [(s * 3.55, 10.0), (s * 3.55, 5.2)] + [(s * 3.72 * math.cos(math.radians(a)), 5.93 + 3.72 * math.sin(math.radians(a))) for a in (18, 32, 46, 60, 74, 88)] + [(s * 0.1, 10.0)]
            A.flat("stucco", P if s < 0 else P[::-1], PLA * 0.96, 0.05)
            for k in range(12):
                u, y = R.uniform(1.6, 3.4), R.uniform(7.2, 9.9)
                if math.hypot(u, y - 5.93) > 3.95:
                    A.disc("stucco", s * u, y, 0.13, PLA * 0.72, 0.07, 6)
        for x0, x1, y0, y1, c, d, m in ((-3.55, 3.55, 10.3, 10.46, BR * 0.92, 0.2, "ladrill"), (-3.55, 3.55, 11.05, 11.2, BR * 0.92, 0.2, "ladrill"), (-3.55, 3.55, 11.2, 12.0, BR * 1.06, 0.12, "ladrill"), (-3.55, 3.55, 12.0, 12.12, BR, 0.24, "ladrill"), (-3.55, 3.55, 13.95, 14.1, WOOD, 0.2, "madera")):
            A.bx(m, x0, x1, y0, y1, 0, d, c, "ZYyxX")
        A.rect("stucco", -3.55, 3.55, 10.46, 11.05, PLA, 0.07)   # the inscription
        for k in range(26):
            u = -3.35 + k * 0.265
            A.rect("stucco", u, u + 0.09, 10.55, 10.9 if k % 3 else 11.0, PLA * 0.68, 0.085)
            A.rect("stucco", u, u + 0.24, 10.55, 10.62, PLA * 0.68, 0.085)
        for s in (-1, 1):                                    # the twin window between its lattice panels
            o = T.op("round", s * 0.56, 0.86, 12.15, 13.7, 6)
            A.flat("stone", T.outline(o), DARK, 0.03)
            T.arch("stucco", o, 0.14, PLA, 0.06)
            u0, u1 = sorted((s * 1.45, s * 3.4))
            A.rect("stucco", u0, u1, 12.2, 13.9, PLA * 0.95, 0.05)
            for i in range(5):
                for j in range(4):
                    x, y = u0 + (i + 0.5) * (u1 - u0) / 5, 12.2 + (j + 0.5) * 1.7 / 4
                    A.flat("stucco", [(x - 0.15, y), (x, y - 0.16), (x + 0.15, y), (x, y + 0.16)], PLA * (0.66 if (i + j) % 2 else 0.78), 0.065)
        A.prism("marmol", 0.07, 0.07, 12.12, 13.2, WHITE, 6, 0, 0.1)
        # the porch: its back wall, door, twin window, the vault of muqarnas
        A.rect("ladrill", -2.7, 2.7, 0, 3.0, BR * 0.98, ZB - PZ)
        A.rect("stucco", -2.7, 2.7, 3.0, 9.0, PLA * 0.97, ZB - PZ)
        for s in (-1, 1):
            A.add("ladrill", [(s * 2.75, 0, ZB - PZ), (s * 2.75, 0, -1), (s * 2.75, 4.6, -1), (s * 2.75, 4.6, ZB - PZ)], BR * 0.95, (-s, 0, 0))
            A.add("stucco", [(s * 3.0, 4.6, ZB - PZ), (s * 3.0, 4.6, -1), (s * 3.0, 7.2, -1), (s * 3.0, 7.2, ZB - PZ)], PLA * 0.9, (-s, 0, 0))
            o = T.op("shoe", s * 0.58, 0.86, 5.1, 6.9, 5)
            A.flat("madera", T.outline(o), WOOD * 0.5, ZB - PZ + 0.03)
            T.arch("stucco", o, 0.16, PLA * 1.03, ZB - PZ + 0.06)
        A.up("losas", [(-2.75, 0.04, ZB - PZ), (2.75, 0.04, ZB - PZ), (2.75, 0.04, 0.3), (-2.75, 0.04, 0.3)], STONE)
        A.rect("stone", -1.1, 1.1, 0.04, 3.7, DARK, ZB - PZ + 0.04)
        for k in range(9):                                   # the lintel
            A.flat("arenisca", [(-1.7 + k * 0.377 + 0.02, 3.7), (-1.7 + (k + 1) * 0.377 - 0.02, 3.7), (-2.0 + (k + 1) * 0.444 - 0.02, 4.5), (-2.0 + k * 0.444 + 0.02, 4.5)], STONE * (1.05 if k % 2 else 0.95), ZB - PZ + 0.07)
        for tier in range(6):
            y, r = 6.5 + tier * 0.42, 2.85 - tier * 0.45
            z0, z1 = ZB - PZ + 0.12 * tier, -1.0
            n = max(2, round(2 * r / 0.42))
            for k in range(n):
                u = -r + (k + 0.5) * 2 * r / n
                A.prism("stucco", 0.02, 0.21, y, y + 0.42, PLA * (0.82 + 0.05 * ((k + tier) % 3)), 4, u, z0 + 0.25 + 0.18 * tier, "t")
            for s in (-1, 1):
                for k in range(5):
                    A.prism("stucco", 0.02, 0.24, y, y + 0.42, PLA * (0.8 + 0.05 * ((k + tier) % 3)), 4, s * (r - 0.02), z0 + 0.5 + k * 0.45, "t")
                A.add("stucco", [(s * (r + 0.15), y + 0.42, z0), (s * (r + 0.15), y + 0.42, z1), (s * (r - 0.35), y + 0.42, z1), (s * (r - 0.35), y + 0.42, z0)], PLA * 0.74, (0, -1, 0))
                A.add("stucco", [(s * (r - 0.2), y + 0.42, z0), (s * (r - 0.2), y + 0.42, z1), (s * (r - 0.2), y + 0.84, z1), (s * (r - 0.2), y + 0.84, z0)], PLA * 0.8, (-s, 0, 0))
    for a, b in (((PX1, PZ), (PX1, 15.6)), ((PX0, 15.6), (PX0, PZ)), ((PX1, 15.6), (PX0, 15.6))):
        L = math.dist(a, b)
        with A.side(a, b):
            G.windows("ladrill", -L / 2, L / 2, -1, H, BR * 0.98, [(0, 12.2, 0.8, 1.4, 1)] if L < 7 else [], d=0.3)
    G.roof([(PX0, PZ), (PX1, PZ), (PX1, 15.6), (PX0, 15.6)], H + 0.3, 1.9, over=1.35, step=0.42)


def annexes():
    ring = [(-5.54, -12.35), (-5.74, -20.28), (11.49, -20.84), (11.74, -17.19), (11.99, -12.35)]
    G.body(ring, -0.5, 7.4, "plaster", REND)
    G.roof([(-5.7, -12.4), (11.8, -12.4), (11.5, -20.7), (-5.7, -20.3)], 7.5, 1.5, (None, None), over=0.35)
    ring = [(11.3, -13.4), (14.88, -13.4), (15.32, -7.2), (15.88, 1.38), (11.3, 1.3)]
    G.body(ring, -0.5, 10.0, "plaster", REND * 0.98)
    G.roof([(11.4, 1.3), (11.4, -13.4), (14.9, -13.4), (15.8, 1.3)], 10.1, 1.0, (None, None), over=0.3)
    for z, y in ((-9.0, 4.8), (-4.0, 4.8), (-9.0, 7.6), (-4.0, 7.6)):
        A.bx("madera", 15.2, 15.75, y, y + 1.2, z - 0.45, z + 0.45, WOOD * 0.7, "xXzZ")


def main():
    wings(); portal(); annexes()
    A.save("Q954839", [(-14.8, 18.4), (-4.2, 18.4), (-4.2, 21.1), (5.5, 21.1), (5.5, 18.4), (11.5, 18.4), (11.5, 1.6), (16.1, 1.6), (15.5, -7.2), (15.1, -13.6), (12.2, -13.6), (11.7, -21.0), (-5.9, -20.5), (-5.8, -12.6), (-14.8, -12.6)], vary=0.1, freq=0.15)


if __name__ == "__main__":
    main()
