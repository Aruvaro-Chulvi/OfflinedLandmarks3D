"""
Caleido (Torre Caleido, Q22970105), Cuatro Torres Business Area, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Fenwick Iribarren Architects with Serrano-Suñer Arquitectura, 2017–2021 — protected.

Measurements (see meta.json for the sources):
- OpenStreetMap way 762323937 and its building:parts: a podium of 69.6 × 256 m and across it the tower, 69.4 × 16.9 m, 181 m;
  on both broad faces a smooth glass block 52 m wide stands out 5 m.
- IGN terrain (MDT05): the park on the west side lies 12–13 m below the street on the east side, and the podium fills that step:
  its roof garden is level with the street. y = 0 is the low (west) side.
- Photograph from the west with the five towers: podium 12.5 m high above the west side; blocks from 26 to 127 m.
- PNOA orthophoto: gardens, timber decks, pergolas, the open shopping court (south) and the row of skylights (north), the open roof.
- Photographs: black glass with thin vertical fins that rise above the roof as a serrated edge, two columns of small windows on the
  narrow ends, pale panelled boxes under the blocks, dark ribbed podium walls, timber slats round the court.
Estimated: the depth of the court (6 m). Left out: the signs and the sphere in the court.

Axes: +Y up, +Z faces south (191.6°), +X points east (101.6°); origin = centroid of the OSM outline of the whole complex.

    python model_sources/Q22970105_torre_caleido.py   -> models/Q22970105/model.glb
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, rect, save, side, sides  # noqa: E402

FND = -4.0
BLK = np.array((0.11, 0.11, 0.11))
FIN = np.array((0.17, 0.175, 0.19))
BLO = np.array((0.155, 0.165, 0.18))
LINE = np.array((0.30, 0.33, 0.37))
POD = np.array((0.20, 0.20, 0.205))
PAVE = np.array((0.74, 0.73, 0.70))
WOOD = np.array((0.52, 0.42, 0.33))
SLAT = np.array((0.60, 0.42, 0.24))
GRASS = np.array((0.30, 0.42, 0.20))
BED = np.array((0.42, 0.46, 0.28))
DRY = np.array((0.55, 0.50, 0.37))
WHT = np.array((0.84, 0.85, 0.85))
rng = np.random.default_rng(22)

TX, Z0, Z1, H = 34.7, -2.2, 14.65, 181.0
B, D, BY0, BY1 = 26.1, 5.0, 26.0, 127.0
R = 12.5                                                    # podium roof
POD_X, PN, PS = 34.6, -128.1, 128.25
CS = (-12.2, 10.2, 18.2, 92.0)                              # south court: x0, x1, z0, z1
CN = (-11.8, 10.7, -109.3, -14.0)                           # north skylights
YC = 6.5


def flat(mat, x0, x1, z0, z1, y, c):
    add(mat, [(x0, y, z0), (x0, y, z1), (x1, y, z1), (x1, y, z0)], c, (0, 1, 0))


def face(half, y0, y1, w, blocked):
    """One black glass face with its fins; w = distance of the glass from the local origin."""
    n = round((y1 - y0) / 4.0)
    for i in range(n):
        a, b = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n
        for u0, u1 in ((-half, -half / 3), (-half / 3, half / 3), (half / 3, half)):
            rect("glass", u0, u1, a, b, BLK * (1 + rng.choice((-0.12, 0, 0, 0.1, 0.25))), w)
    m = round(2 * half / 1.45)
    for k in range(m + 1):
        u = -half + 0.07 + (2 * half - 0.14) * k / m
        spans = [(y0, H + 1.6)] if not blocked or abs(u) > B else [(y0, BY0), (BY1, H + 1.6)]
        if blocked and abs(u) < 14.0:
            spans = spans[1:]                                # the glazed lobby has no fins
        for a, b in spans:
            bx("steel", u - 0.07, u + 0.07, a, b, w, w + 0.45, FIN, "xXZ")
            if b > H:
                bx("steel", u - 0.07, u + 0.07, H, b, w - 0.3, w, FIN, "zYxX")


def tower():
    for t, w in ((0, Z1), (180, -Z0)):
        with at(t):
            face(TX, FND, H, w, True)
            # the smooth block
            n = 25
            for i in range(n):
                a, b = BY0 + (BY1 - BY0) * i / n, BY0 + (BY1 - BY0) * (i + 1) / n
                for u0, u1 in zip(np.linspace(-B, B, 9), np.linspace(-B, B, 9)[1:]):
                    rect("glass", u0, u1, a, b, BLO * (1 + rng.choice((-0.10, 0, 0, 0.08, 0.2))), w + D)
                rect("steel", -B, B, a - 0.07, a + 0.07, LINE * 0.8, w + D + 0.04)
            for u in np.linspace(-B, B, 36):
                rect("steel", u - 0.035, u + 0.035, BY0, BY1, LINE * 0.55, w + D + 0.06)
            bx("glass", -B, B, BY0, BY1, w, w + D, BLO * 0.8, "xXyY")
            # pale panelled boxes that carry it, and the glazed lobby
            for s in (1, -1):
                for k in range(4):
                    y = R - 0.4 + k * 3.45
                    bx("plaster", s * 18.6 - 3.4, s * 18.6 + 3.4, y, y + 3.05, w + 0.3, w + D - 0.6, WHT, "xXZY")
                    bx("hierro", s * 18.6 - 3.2, s * 18.6 + 3.2, y + 3.05, y + 3.45, w + 0.3, w + D - 0.8, BLK, "xXZ")
            rect("glass", -14, 14, R, 22.0, (0.22, 0.33, 0.42), w + 0.12)
            for u in np.linspace(-14, 14, 15):
                rect("steel", u - 0.05, u + 0.05, R, BY0, LINE * 0.7, w + 0.18)
            for y in (15.8, 19.0, 22.0):
                rect("steel", -14, 14, y - 0.06, y + 0.06, LINE * 0.7, w + 0.17)
    for a, b in (((TX, Z1), (TX, Z0)), ((-TX, Z0), (-TX, Z1))):
        with side(a, b):
            h = (Z1 - Z0) / 2
            face(h, FND, H, 0.0, False)
            for k in range(33):
                y = 26 + k * 4.35
                rect("glass", -3.75, -2.55, y, y + 1.3, (0.40, 0.44, 0.47), 0.2)
                if k > 22:
                    rect("glass", 2.75, 3.95, y - 2.6, y - 1.3, (0.40, 0.44, 0.47), 0.2)
    # the open roof: plant between white beams
    Y = H - 2.6
    flat("lead", -TX, TX, Z0, Z1, Y, (0.16, 0.17, 0.19))
    for x0, x1 in ((-33.8, -26), (-24, -16), (-14, -4), (-2, 8), (10, 20), (22, 32)):
        for z0, z1 in ((-0.2, 5.0), (7.2, 12.4)):
            bx("lead", x0, x1, Y, Y + 1.5, z0, z1, (0.44, 0.46, 0.48), "xXzZY")
    for x in np.linspace(-TX + 0.6, TX - 0.6, 30):
        bx("steel", x - 0.18, x + 0.18, H - 0.5, H, Z0, Z1, (0.62, 0.62, 0.60), "xXY")
    for z in (0.6, 6.2, 11.9):
        bx("steel", -TX, TX, H - 0.55, H + 0.02, z - 0.2, z + 0.2, (0.62, 0.62, 0.60), "zZY")


def roof_ring(x0, x1, z0, z1, hole):
    """Paved roof with a rectangular opening."""
    a0, a1, c0, c1 = hole
    for r in ((x0, a0, z0, z1), (a1, x1, z0, z1), (a0, a1, z0, c0), (a0, a1, c1, z1)):
        if r[1] - r[0] > 0.05 and r[3] - r[2] > 0.05:
            flat("suelo", *r, R, PAVE)


def podium():
    ring = [(-POD_X, PN), (-POD_X, PS), (POD_X, PS), (POD_X, PN)]
    for a, b, L in sides(ring):
        with side(a, b):
            n = round(L / 8)
            for k in range(n):
                u0, u1 = -L / 2 + L * k / n, -L / 2 + L * (k + 1) / n
                glazed = L > 100 and rng.random() < 0.38
                if glazed:                                   # recessed looking glass bays between the ribbed panels
                    rect("steel", u0, u1, FND, 0.4, POD)
                    rect("glass", u0, u1, 0.4, 8.6, (0.15, 0.19, 0.21))
                    rect("steel", u0, u1, 8.6, R + 0.9, POD)
                    for u in np.linspace(u0, u1, 6):
                        bx("steel", u - 0.05, u + 0.05, 0.4, 8.6, 0, 0.12, POD * 1.3, "xXZ")
                    rect("steel", u0, u1, 4.3, 4.6, POD * 1.3, 0.05)
                else:
                    rect("steel", u0, u1, FND, R + 0.9, POD * (1 + rng.uniform(-0.06, 0.06)))
                    for u in np.arange(u0 + 0.6, u1 - 0.2, 1.3):
                        bx("steel", u - 0.06, u + 0.06, FND, R + 0.9, 0, 0.22, POD * 1.25, "xXZ")
            bx("steel", -L / 2, L / 2, R + 0.9, R + 1.0, -0.5, 0.25, PAVE * 0.95, "zZY")
    roof_ring(-POD_X, POD_X, Z1, PS, CS)
    roof_ring(-POD_X, POD_X, PN, Z0, CN)
    for s in (1, -1):                                        # inner side of the parapets
        with at(90 * s):
            for z0, z1 in ((PN, Z0), (Z1, PS)):
                u0, u1 = sorted((-s * z0, -s * z1))
                rect("steel", u0, u1, R, R + 0.95, POD * 1.8, -POD_X + 0.5)
    for t, w in ((0, PN), (180, -PS)):
        with at(t):
            rect("steel", -POD_X, POD_X, R, R + 0.95, POD * 1.8, w + 0.5)


def bed(mat, x0, x1, z0, z1, c, h=0.35):
    bx(mat, x0, x1, R, R + h, z0, z1, c, "xXzZY")


def tree(x, z, y, h):
    g = np.array((0.24, 0.36, 0.16)) * rng.uniform(0.85, 1.15)
    bx("madera", x - 0.1, x + 0.1, y, y + h * 0.5, z - 0.1, z + 0.1, (0.3, 0.24, 0.18), "xXzZ")
    r = h * 0.3
    for a, b, k in ((0.35, 0.7, 1.0), (0.7, 1.0, 0.65)):
        bx("cesped", x - r * k, x + r * k, y + h * a, y + h * b, z - r * k, z + r * k, g, "xXzZY")


def gardens():
    # strips along both sides: planting, timber deck with a pergola, planting (from the orthophoto)
    for z0, z1 in ((-123, -86), (-81, -55), (-49, -17), (31, 43), (45, 78), (81, 99), (102, 124)):
        for xa, xb, dk in ((-28.3, -13.2, (-24.6, -19.6)), (15.2, 30.0, (20.4, 27.4))):
            if xa > 0 and z0 == -49:
                z1 = -8
            zz = np.linspace(z0, z1, 4)
            for a, b in zip(zz, zz[1:]):
                for x0, x1 in ((xa, dk[0] - 0.4), (dk[1] + 0.4, xb)):
                    if x1 - x0 > 1.5 and rng.random() < 0.85:
                        c = (GRASS, BED, BED, DRY)[rng.integers(4)]
                        bed("cesped", x0, x1, a + 0.7, b - 0.7, c)
                        if rng.random() < 0.5:
                            tree((x0 + x1) / 2, (a + b) / 2, R + 0.3, rng.uniform(2.4, 3.6))
            if z1 - z0 > 20:                                  # pergola: a slatted roof on posts, with a dark plant box
                x0, x1 = dk
                bx("madera", x0, x1, R + 2.9, R + 3.15, z0 + 1, z1 - 1, WOOD, "xXzZyY")
                for z in np.arange(z0 + 1.6, z1 - 1, 1.6):
                    bx("madera", x0 - 0.1, x1 + 0.1, R + 3.15, R + 3.3, z - 0.12, z + 0.12, WOOD * 0.72, "xXzZY")
                for z in np.arange(z0 + 1.2, z1, 6):
                    for x in (x0 + 0.15, x1 - 0.15):
                        bx("hierro", x - 0.09, x + 0.09, R, R + 2.9, z - 0.09, z + 0.09, POD, "xXzZ")
                zc = z0 + (z1 - z0) * 0.62
                bx("hierro", x0 + 1, x1 - 1, R + 3.15, R + 4.6, zc - 1.5, zc + 1.5, POD * 0.8, "xXzZY")
            else:
                flat("madera", dk[0], dk[1], z0 + 0.6, z1 - 0.6, R + 0.06, WOOD)
    bed("cesped", -8, 12, -125, -110.5, GRASS, 0.12)
    bed("cesped", -13.5, 14.5, 103, 125, GRASS * 1.05, 0.12)
    for k in range(5):                                       # benches by the lawn
        bx("madera", -9 + k * 3.8, -6.8 + k * 3.8, R, R + 0.5, 97, 98.6, WOOD * 0.8, "xXzZY")


def well(c, y, inner):
    """Inner faces of an opening, seen from inside."""
    x0, x1, z0, z1 = c
    for a, b in (((x1, z1), (x0, z1)), ((x0, z0), (x1, z0)), ((x0, z1), (x0, z0)), ((x1, z0), (x1, z1))):
        with side(a, b):
            inner(np.hypot(a[0] - b[0], a[1] - b[1]) / 2)


def courts():
    # south: the open shopping court with timber slats over the shop windows
    x0, x1, z0, z1 = CS
    flat("suelo", x0, x1, z0, z1, YC, PAVE * 0.98)

    def shops(h):
        rect("glass", -h, h, YC, R - 2.2, (0.20, 0.18, 0.16))
        for u in np.arange(-h + 2.5, h, 5.0):
            bx("hierro", u - 0.15, u + 0.15, YC, R - 2.2, 0, 0.2, POD, "xXZ")
        for k in range(5):
            y = R - 2.2 + k * 0.44
            bx("madera", -h, h, y, y + 0.32, 0, 0.55 + k * 0.12, SLAT * (1 + 0.05 * (k % 2)), "yZY")
        rect("glass", -h, h, R, R + 1.0, (0.50, 0.60, 0.62), 0.4)
    well(CS, YC, shops)
    for x, z in ((-7, 34), (-6, 39.5), (-7.5, 48), (-7, 54), (7, 52), (7.2, 58), (-7, 71), (6.5, 67), (6.5, 73)):
        s = 2.3                                              # sunshades
        c = np.array((0.88, 0.86, 0.80)) * (0.9 if z > 60 else 1)
        bx("tela", x - s, x + s, YC + 2.6, YC + 2.85, z - s, z + s, c, "xXzZyY")
        bx("tela", x - s * 0.45, x + s * 0.45, YC + 2.85, YC + 3.2, z - s * 0.45, z + s * 0.45, c, "xXzZY")
        bx("hierro", x - 0.06, x + 0.06, YC, YC + 2.6, z - 0.06, z + 0.06, POD, "xXzZ")
    for x, z, w in ((-4.5, 85, 4.4), (6.5, 85, 2.4)):         # the two white marquees
        bx("tela", x - w, x + w, YC, YC + 3.2, z - 4, z + 4, WHT, "xXzZY")
        bx("tela", x - w * 0.5, x + w * 0.5, YC + 3.2, YC + 4.0, z - 2, z + 2, WHT, "xXzZY")
    for x, z in ((6.5, 40), (2, 64), (1.5, 76), (7, 45)):
        bx("cesped", x - 1.6, x + 1.6, YC, YC + 0.6, z - 2.5, z + 2.5, BED, "xXzZY")
        tree(x, z, YC + 0.5, 3.2)
    # north: the glazed roof of the hall, saw-tooth skylights with pale louvres between dark strips
    x0, x1, z0, z1 = CN
    Y = R - 1.6
    flat("lead", x0, x1, z0, z1, Y, (0.46, 0.48, 0.49))
    well(CN, Y, lambda h: rect("plaster", -h, h, Y, R, PAVE * 0.95))
    n = 9
    for k in range(n):
        a = z0 + 4 + (z1 - z0 - 6) * k / n
        bx("glass", x0 + 2.6, x1 - 1.2, Y, Y + 1.0, a, a + 3.6, (0.19, 0.24, 0.29), "xXzZY")
        bx("glass", x0 + 2.6, x1 - 1.2, Y, Y + 2.0, a + 3.6, a + 8.6, (0.42, 0.50, 0.52), "xXzZY")
        for j in range(8):
            z = a + 3.8 + j * 0.62
            bx("steel", x0 + 2.5, x1 - 1.1, Y + 2.0, Y + 2.12, z - 0.1, z + 0.1, (0.74, 0.77, 0.76), "zZY")


tower(); podium(); gardens(); courts()
save("Q22970105", vary=0.05, look={"glass": {"roughness": 0.16}, "steel": {"roughness": 0.55}})
