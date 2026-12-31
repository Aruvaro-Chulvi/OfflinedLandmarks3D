"""
Archivo General de Indias (Q477051), Sevilla — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the merchants' exchange designed by Juan de Herrera and built by Juan de Minjares from 1584; archive of the
Indies since 1785. Public domain.

Plan from OpenStreetMap (© OpenStreetMap contributors, ODbL) and the PNOA orthophoto (IGN): a square of 55.2 m on its
steps, with the ring of old columns and chains; heights and details measured on photographs of Wikimedia Commons (see
meta.json). The main door looks to +Z (242.2°); y = 0 is the avenue and the floor of the building stands at 1.2 m.

    python model_sources/Q477051_archivo_general_de_indias.py   -> models/Q477051/model.glb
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

R = np.random.default_rng(1584)
ST = arr((0.92, 0.855, 0.735))
LT = arr((0.94, 0.89, 0.79))
BR = arr((0.86, 0.665, 0.54))
MAR = arr((0.94, 0.925, 0.89))
GLASS = arr((0.15, 0.18, 0.22))
FR = arr((0.36, 0.20, 0.13))
FLAT = arr((0.87, 0.755, 0.61))
FLAT2 = arr((0.80, 0.72, 0.63))
STEP = arr((0.85, 0.815, 0.745))
C_ = "arenisca"
FOOT, Y0 = -3.0, 1.2
H = 27.6
TOP = Y0 + 15.45
COURT = (-10.4, 9.8, -10.4, 9.3)
RING = (-17.7, 16.6, -18.3, 15.6)
BAYS = [-24.2, -20.0, -14.2, -8.4, -4.2, 0.0, 4.2, 8.4, 14.2, 20.0, 24.2]
PH = 1.45
DOORS = (-14.2, 0.0, 14.2)
CHAIN = [(-33.5, 30.7), (-33.4, -28.1), (-32.7, -31.6), (-30.2, -34.0), (-27.0, -34.6), (31.9, -34.5), (31.6, 27.3), (30.4, 30.0), (26.7, 31.1)]


def frame(u, y0, y1, wd, t, d, c, mat=C_, foot=False):
    """A moulded surround of an opening wd wide."""
    h = wd / 2
    A.bx(mat, u - h - t, u - h, y0, y1 + t, 0, d, c, "xXZ")
    A.bx(mat, u + h, u + h + t, y0, y1 + t, 0, d, c, "xXZ")
    A.bx(mat, u - h, u + h, y1, y1 + t, 0, d, c, "Zy")
    A.rect(mat, u - h - t, u + h + t, y1 + t, y1 + t, c, d)
    A.add(mat, [(u - h - t, y1 + t, 0), (u + h + t, y1 + t, 0), (u + h + t, y1 + t, d), (u - h - t, y1 + t, d)], c, (0, 1, 0))
    if foot:
        A.bx(mat, u - h - t - 0.08, u + h + t + 0.08, y0 - 0.2, y0, 0, d + 0.08, c, "xXZYy")


def tablet(u, y0, y1):
    A.bx(C_, u - 0.85, u + 0.85, y0, y1, 0, 0.07, LT * R.uniform(0.95, 1.02), "xXZYy")


def panes(u, y0, y1, wd, w):
    for x in (u - wd / 2, u - 0.035, u + wd / 2 - 0.07):
        A.bx("madera", x, x + 0.07, y0, y1, w, w + 0.05, FR, "xXZ")
    for y in (y0, y0 + 0.62 * (y1 - y0), y1 - 0.07):
        A.bx("madera", u - wd / 2, u + wd / 2, y, y + 0.07, w, w + 0.045, FR, "ZYy")


def facade(main):
    y = Y0
    for u in BAYS:                                           # the brick panels with their openings
        dr = u in DOORS
        o = A.op(u, 2.0, y, y + 4.0, 0) if dr else A.op(u, 1.4, y + 1.3, y + 4.05, 0)
        A.wall("ladrill", u - PH, u + PH, y, y + 6.6, BR * R.uniform(0.96, 1.03), 0, [o])
        if dr:
            A.recess("marmol", o, 0.7, MAR * 0.9, FR * 0.8, pmat="madera")
            frame(u, y, y + 4.0, 2.0, 0.34, 0.14, MAR, "marmol")
            for s in (-1, 1):
                for k in range(3):
                    A.bx("madera", u + s * 0.5 - 0.36, u + s * 0.5 + 0.36, y + 0.3 + 1.22 * k, y + 1.3 + 1.22 * k, -0.7, -0.66, FR * 1.15, "xXZYy")
            A.bx("marmol", u - 1.34, u + 1.34, y + 4.34, y + 4.72, 0, 0.16, MAR, "xXZ")
            A.cornice("marmol", u - 1.6, u + 1.6, y + 4.7, 0.3, 0.38, MAR, 0.0, True)
            if main and u == 0:                              # the tapering tablet over the entrance
                P = [(u - 1.3, y + 5.0), (u + 1.3, y + 5.0), (u + 1.15, y + 5.5), (u + 0.85, y + 6.45), (u - 0.85, y + 6.45), (u - 1.15, y + 5.5)]
                A.slab(C_, P, 0, 0.1, LT)
                A.slab(C_, [(u + (a - u) * 0.72, y + 5.72 + (b - y - 5.72) * 0.72) for a, b in P], 0.1, 0.15, LT * 1.02)
                A.bx(C_, u - 1.05, u + 1.05, y + 6.45, y + 6.62, 0, 0.24, LT, "xXZYy")
                A.letters("ARCHIVO GENERAL DE INDIAS", y + 4.43, 0.17, 0.016)
            else:
                tablet(u, y + 5.25, y + 6.0)
        else:
            A.recess(C_, o, 0.4, ST * 0.85, GLASS, pmat="glass")
            panes(u, y + 1.3, y + 4.05, 1.4, -0.4)
            frame(u, y + 1.3, y + 4.05, 1.4, 0.27, 0.11, MAR * 0.98, "marmol", True)
            for k in range(8):
                A.bx("hierro", u - 0.63 + 0.18 * k - 0.014, u - 0.63 + 0.18 * k + 0.014, y + 1.3, y + 4.05, -0.06, -0.03, IRON, "xXZ")
            for k in range(4):
                A.bx("hierro", u - 0.7, u + 0.7, y + 1.75 + 0.6 * k, y + 1.79 + 0.6 * k, -0.06, -0.025, IRON, "ZYy")
            tablet(u, y + 4.95, y + 5.75)
        o = A.op(u, 1.35, y + 9.05, y + 11.5, 0)
        A.wall("ladrill", u - PH, u + PH, y + 8.9, y + 14.0, BR * R.uniform(0.96, 1.03), 0, [o])
        A.recess(C_, o, 0.4, ST * 0.85, GLASS, pmat="glass")
        panes(u, y + 9.05, y + 11.5, 1.35, -0.4)
        frame(u, y + 9.05, y + 11.5, 1.35, 0.25, 0.12, LT, C_, True)
        A.bx(C_, u - 0.95, u + 0.95, y + 11.75, y + 12.0, 0, 0.08, ST, "xXZ")
        A.cornice(C_, u - 1.22, u + 1.22, y + 11.98, 0.3, 0.34, LT, 0.0, True)
        tablet(u, y + 12.75, y + 13.5)
        for s in (-1, 1):                                    # iron brackets for torches
            A.bx("hierro", u + s * 1.18 - 0.03, u + s * 1.18 + 0.03, y + 9.2, y + 9.95, 0.12, 0.3, IRON, "xXZYy")
    edges = [-H] + [e for u in BAYS for e in (u - PH, u + PH)] + [H]
    ped = []
    for a, b in zip(edges[::2], edges[1::2]):                # the piers: plain ground, pilasters before it
        w0 = 0.06
        for y0, y1 in ((y, y + 6.6), (y + 8.9, y + 14.0)):
            A.bx(C_, a, b, y0, y1, 0, w0, ST * 0.97, "xXZ")
        if b - a < 1.5:
            U = [(a + b) / 2]
        elif a == -H or b == H:
            U = [math.copysign(H - 0.68, a + b)]
        else:
            U = [(a + b) / 2 - 0.95, (a + b) / 2 + 0.95]
            for y0, y1 in ((y + 0.95, y + 6.45), (y + 8.95, y + 13.7)):
                A.bx("ladrill", (a + b) / 2 - 0.4, (a + b) / 2 + 0.4, y0, y1, w0, w0 + 0.02, BR, "Z")
        for u in U:
            hw = 0.62 if abs(u) > 26 else 0.45
            for y0, y1 in ((y, y + 6.7), (y + 8.9, y + 14.0)):
                A.bx(C_, u - hw - 0.08, u + hw + 0.08, y0, y0 + (1.0 if y0 == y else 0.3), w0, 0.3, ST, "xXZY")
                A.bx(C_, u - hw, u + hw, y0 + 0.3, y1 - 0.45, w0, 0.24, ST * R.uniform(0.97, 1.03), "xXZ")
                A.bx(C_, u - hw - 0.05, u + hw + 0.05, y1 - 0.55, y1 - 0.45, w0, 0.29, LT, "xXZYy")
                A.bx(C_, u - hw - 0.1, u + hw + 0.1, y1 - 0.24, y1, w0, 0.35, LT, "xXZYy")
                A.bx(C_, u - hw, u + hw, y1 - 0.45, y1 - 0.24, w0, 0.24, ST, "xXZ")
            A.bx(C_, u - hw - 0.08, u + hw + 0.08, y + 8.0, y + 8.75, 0, 0.32, ST, "xXZ")
            ped.append(u)
    L = H + 0.3
    A.bx(C_, -L, L, FOOT, y + 0.0, 0, 0.3, ST * 0.93, "ZxX")
    for u0, u1 in zip([-L, -13.0, 1.2, 15.4], [-15.4, -1.2, 13.0, L]):     # the plinth, open at the doors
        A.bx(C_, u0, u1, y, y + 0.95, 0, 0.16, ST * 0.95, "ZYxX")
    # the entablature between the storeys and the great cornice
    A.rect(C_, -H, H, y + 6.6, y + 8.9, ST, 0.02)
    A.bx(C_, -L, L, y + 6.7, y + 7.05, 0, 0.3, LT, "ZYy")
    A.bx(C_, -L, L, y + 7.05, y + 7.5, 0, 0.22, ST, "Z")
    A.cornice(C_, -L - 0.3, L + 0.3, y + 7.5, 0.5, 0.42, LT * 0.97, 0.2, True)
    A.bx(C_, -L, L, y + 8.72, y + 8.9, 0, 0.36, LT, "ZYy")
    A.rect(C_, -H, H, y + 14.0, y + 15.0, ST, 0.02)
    A.bx(C_, -L, L, y + 14.0, y + 14.3, 0, 0.3, LT, "ZYy")
    A.bx(C_, -L, L, y + 14.3, y + 14.8, 0, 0.22, ST, "Z")
    A.bx(C_, -L, L, y + 14.8, y + 14.92, 0, 0.36, LT, "ZYy")
    for u in np.arange(-H + 0.5, H - 0.3, 0.78):             # modillions
        A.bx(C_, u - 0.13, u + 0.13, y + 14.92, y + 15.12, 0.2, 0.74, LT, "xXZy")
    A.cornice(C_, -L - 0.55, L + 0.55, y + 15.1, 0.36, 0.85, LT, 0.0, True)
    for u in np.linspace(-22.0, 22.0, 6):
        A.limb("stone", (u, y + 15.25, 0.8), (u, y + 15.2, 1.5), 0.09, 0.08, ST * 0.85, 5)
    balus(-H + 0.9, H - 0.9, TOP, [u for u in ped if abs(u) < 26], 0.05)


def balus(u0, u1, y, ped, w):
    """The balustrade with its pedestals and balls."""
    A.bx("stone", u0, u1, y, y + 0.2, w - 0.42, w, LT, "zZY")
    A.bx("stone", u0, u1, y + 0.82, y + 1.0, w - 0.46, w + 0.04, LT, "zZYy")
    cut = [u0] + [e for p in sorted(ped) for e in (p - 0.33, p + 0.33)] + [u1]
    for a, b in zip(cut[::2], cut[1::2]):
        n = max(1, round((b - a) / 0.36))
        for k in range(n if b - a > 0.3 else 0):
            u = a + (k + 0.5) * (b - a) / n
            A.prism("stone", 0.1, 0.075, y + 0.2, y + 0.82, LT * 0.97, 4, u, w - 0.21, "")
    for u in ped:
        A.bx("stone", u - 0.33, u + 0.33, y, y + 1.05, w - 0.55, w + 0.12, LT, "xXzZ")
        A.bx("stone", u - 0.38, u + 0.38, y + 1.05, y + 1.17, w - 0.6, w + 0.17, LT, "xXzZYy")
        A.prism("stone", 0.13, 0.1, y + 1.17, y + 1.32, LT, 6, u, w - 0.21, "")
        A.ball("stone", u, y + 1.56, w - 0.21, 0.27, LT * R.uniform(0.86, 1.02), 7)


def obelisk(x, z, y):
    A.bx("stone", x - 0.95, x + 0.95, y, y + 1.3, z - 0.95, z + 0.95, LT, "xXzZ")
    A.bx("stone", x - 1.08, x + 1.08, y + 1.3, y + 1.55, z - 1.08, z + 1.08, LT, "xXzZYy")
    y += 1.55
    q = math.sqrt(2)
    r = 0.62
    A.prism("stone", 0.62 * q, 0.5 * q, y, y + 0.35, ST, 4, x, z, "")
    y += 0.35
    for k in range(9):                                       # the courses, each overhanging the one below
        r1 = 0.9 - 0.085 * k
        A.prism("stone", (r1 - 0.13) * q, r1 * q, y, y + 0.16, ST * 0.9, 4, x, z, "")
        A.prism("stone", r1 * q, (r1 - 0.215) * q, y + 0.16, y + 0.72, ST * (1.03 if k % 2 else 0.97), 4, x, z, "t")
        y += 0.66
    A.ball("stone", x, y + 0.1, z, 0.2, LT, 7)
    A.limb("hierro", (x, y + 0.2, z), (x, y + 1.7, z), 0.035, 0.025, IRON, 4)
    A.bx("hierro", x - 0.3, x + 0.3, y + 1.0, y + 1.05, z - 0.02, z + 0.02, IRON, "xXzZYy")
    A.bx("hierro", x, x + 0.6, y + 1.3, y + 1.55, z - 0.015, z + 0.015, IRON, "xXzZYy")


def court_face(L):
    y, n = Y0, 5
    bw = L / n
    cen = [-L / 2 + bw * (i + 0.5) for i in range(n)]
    lo = [A.op(u, bw - 1.35, y, y + 4.3 + (bw - 1.35) / 2, (bw - 1.35) / 2) for u in cen]
    up = [A.op(u, bw - 1.65, y + 7.95, y + 10.8 + (bw - 1.65) / 2, (bw - 1.65) / 2) for u in cen]
    A.wall(C_, -L / 2, L / 2, y, y + 6.9, ST, 0, lo)
    A.wall(C_, -L / 2, L / 2, y + 6.9, TOP, ST, 0, up)
    for q in (lo, up):
        for o in q:
            u, w, y0, ap, r = o
            A.recess(C_, o, 0.8, ST * 0.88, GLASS, pmat="glass")
            A.band(C_, o, 0.2, LT, 0.06)
            A.bx(C_, u - 0.2, u + 0.2, ap - 0.05, ap + 0.42, 0, 0.18, LT, "xXZYy")
            for x in (-w / 4, 0, w / 4):
                A.bx("madera", u + x - 0.035, u + x + 0.035, y0, ap - 0.12 - abs(x) * 0.25, -0.8, -0.75, FR, "xXZ")
            for v in (y0 + 0.4 * (ap - y0), ap - w / 2):
                A.bx("madera", u - w / 2, u + w / 2, v, v + 0.07, -0.8, -0.75, FR, "ZYy")
    for u in cen:
        balus(u - bw / 2 + 0.55, u + bw / 2 - 0.55, y + 7.0, [], 0.3)
    for i in range(n + 1):
        u = -L / 2 + bw * i
        for y0, y1, r, od in ((y, y + 6.0, 0.36, "tuscan"), (y + 7.95, y + 13.0, 0.31, "ionic")):
            if 0 < i < n:
                A.bx(C_, u - 0.5, u + 0.5, y0, y0 + 0.35, 0, 0.55, LT, "xXZY")
                A.column("stone", u, 0.12, y0 + 0.35, y1, r, ST * 1.02, od, 8)
        if 0 < i < n:
            A.bx(C_, u - 0.5, u + 0.5, y + 6.9, y + 7.95, 0, 0.5, ST, "xXZY")
            A.bx(C_, u - 0.45, u + 0.45, y + 6.0, y + 6.7, 0, 0.5, ST, "xXZ")
            A.bx(C_, u - 0.45, u + 0.45, y + 13.0, y + 14.6, 0, 0.48, ST, "xXZ")
    A.bx(C_, -L / 2, L / 2, y + 6.0, y + 6.3, 0, 0.2, LT, "ZYy")
    A.cornice(C_, -L / 2, L / 2, y + 6.55, 0.36, 0.6, LT)
    A.bx(C_, -L / 2, L / 2, y + 7.85, y + 7.98, 0, 0.45, LT, "ZYy")
    A.bx(C_, -L / 2, L / 2, y + 13.0, y + 13.3, 0, 0.2, LT, "ZYy")
    A.cornice(C_, -L / 2, L / 2, y + 14.6, 0.5, 0.8, LT)
    balus(-L / 2, L / 2, TOP, [-L / 2 + bw * i for i in range(1, n)], 0.05)


def court():
    x0, x1, z0, z1 = COURT
    for a, b in (((x0, z0), (x1, z0)), ((x1, z1), (x0, z1)), ((x0, z1), (x0, z0)), ((x1, z0), (x1, z1))):
        with A.side(a, b):
            court_face(math.dist(a, b))
    n = 16
    P, Q = [], []
    for i in range(n):
        for j in range(n):
            g, h = (x1 - x0) / n, (z1 - z0) / n
            q = [(x0 + g * i, Y0 + 0.02, z0 + h * j), (x0 + g * i, Y0 + 0.02, z0 + h * (j + 1)), (x0 + g * (i + 1), Y0 + 0.02, z0 + h * (j + 1)), (x0 + g * (i + 1), Y0 + 0.02, z0 + h * j)]
            A.add("hormigon_claro", q, MAR if (i + j) % 2 else arr((0.42, 0.42, 0.44)), (0, 1, 0))


def dome(x, z, y, r, rise, drum, c):
    A.lat("hormigon_claro", [(r + 0.1, y - 0.1), (r + 0.1, y + drum)] + [(r * math.cos(t), y + drum + rise * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)][:-1] + [(0, y + drum + rise)], c, 24, x, z)


def roofs():
    y = TOP
    x0, x1, z0, z1 = COURT
    a, b, c, d = RING
    A.deck("hormigon_claro", [(-H, -H), (-H, H), (H, H), (H, -H)][::-1], y - 0.02, FLAT2, [rect_ring(x0, x1, z0, z1)])
    # the lower roofs of the galleries, behind their step
    for ring, w in ((rect_ring(a, b, c, d), 0.0),):
        for p, q, L in A.sides(ring):
            with A.side(p, q):
                A.bx(C_, -L / 2, L / 2, y - 0.02, y + 0.6, -0.35, 0, ST, "zZYxX")
    A.tiled("hormigon_claro", a + 0.3, b - 0.3, c + 0.3, d - 0.3, y + 0.03, FLAT, [(x0 - 0.4, x1 + 0.4, z0 - 0.4, z1 + 0.4)])
    for x in np.linspace(-H + 4.6, H - 4.6, 6):              # the vaults swelling through the flat roofs
        dome(x, (-H + c) / 2, y, 4.0, 0.35, 0.0, FLAT2 * 1.04)
    for z in np.linspace(c + 4.4, d - 3.8, 4):
        dome((-H + a) / 2, z, y, 4.1, 0.35, 0.0, FLAT2 * 1.03)
        dome((H + b) / 2, z, y, 4.3, 0.35, 0.0, FLAT2 * 1.03)
    # the front range: higher terrace of the stairs, domes, and the court of the lantern
    A.bx(C_, -18.3, -1.2, y - 0.05, y + 1.1, 15.7, 26.2, FLAT, "xXzZ")
    A.tiled("hormigon_claro", -18.3, -1.2, 15.7, 26.2, y + 1.1, FLAT)
    dome(-6.2, 21.0, y + 1.1, 4.4, 1.5, 0.25, FLAT * 1.03)
    A.bx(C_, -18.3, -11.6, y + 1.1, y + 2.6, 16.2, 22.6, ST, "xXzZ")
    A.tiled("hormigon_claro", -18.3, -11.6, 16.2, 22.6, y + 2.6, FLAT)
    dome(-14.4, 19.4, y + 2.6, 2.1, 1.0, 0.1, FLAT * 1.02)
    dome(-23.2, 21.5, y, 3.7, 0.35, 0.0, FLAT2 * 1.03)
    A.bx(C_, 18.0, 27.0, y - 0.05, y + 0.5, 17.4, 26.4, FLAT, "xXzZ")
    A.tiled("hormigon_claro", 18.0, 27.0, 17.4, 26.4, y + 0.5, FLAT)
    dome(22.5, 21.9, y + 0.5, 4.1, 1.5, 0.2, FLAT * 1.03)
    for p, q, L in A.sides(rect_ring(1.9, 16.6, 16.4, 26.0)):
        with A.side(p, q):
            A.bx(C_, -L / 2, L / 2, y - 0.05, y + 1.0, -0.4, 0, ST, "zZY")
    for x in (2.4, 15.3):
        for z in (17.4, 24.9):
            A.bx("stone", x - 0.35, x + 0.35, y + 1.0, y + 1.5, z - 0.35, z + 0.35, LT, "xXzZY")
            A.ball("stone", x, y + 1.8, z, 0.32, LT, 8)
    x, z = 9.0, 21.6
    P = rect_ring(x - 1.9, x + 1.9, z - 1.9, z + 1.9)
    for p, q, L in A.sides(P):
        with A.side(p, q):
            o = A.op(0, 1.35, y + 1.0, y + 3.2, 0.675)
            A.wall(C_, -1.9, 1.9, y - 0.05, y + 3.9, ST, 0, [o])
            A.recess(C_, o, 0.4, ST * 0.9, DARK)
            A.band(C_, o, 0.16, LT, 0.05)
            for s in (-1, 1):
                A.bx(C_, s * 1.62 - 0.26, s * 1.62 + 0.26, y, y + 3.9, 0, 0.12, LT, "xXZ")
            A.cornice(C_, -2.0, 2.0, y + 3.9, 0.4, 0.4, LT, 0.0, True)
    A.deck("stone", A.ring_area(P) > 0 and P or P[::-1], y + 4.28, LT)
    dome(x, z, y + 4.25, 1.55, 1.0, 0.35, FLAT)
    A.ball("stone", x, y + 5.85, z, 0.2, LT, 7)
    for sx in (-1, 1):
        for sz in (-1, 1):
            A.ball("stone", x + sx * 1.75, y + 4.6, z + sz * 1.75, 0.24, LT, 7)
            obelisk(sx * (H - 0.75), sz * (H - 0.75), y)


def platform():
    top = CHAIN if A.ring_area(CHAIN) > 0 else CHAIN[::-1]
    A.deck("losas", A.grow(top, 0.5), Y0, STEP, [rect_ring(-H, H, -H, H)])
    for k in range(6):
        ring = A.grow(top, 0.5 + 0.36 * k)
        nxt = A.grow(top, 0.5 + 0.36 * (k + 1))
        y = Y0 - 0.2 * k
        for a, b, L in A.sides(ring):
            with A.side(a, b):
                A.rect("stone", -L / 2, L / 2, y - 0.2 if k < 5 else FOOT, y, STEP * (0.95 + 0.03 * (k % 2)), 0)
        if k < 5:
            A.deck("stone", nxt, y - 0.2, STEP * (1.0 if k % 2 else 0.96), [ring])
    P = np.array(CHAIN + [CHAIN[0]], float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = int(s[-1] / 3.65)
    at = lambda t: (np.interp(t % s[-1], s, P[:, 0]), np.interp(t % s[-1], s, P[:, 1]))
    for k in range(n):
        x, z = at(s[-1] * k / n)
        h = R.uniform(1.15, 1.35)
        A.prism("stone", 0.25, 0.22, Y0, Y0 + h, arr((0.86, 0.76, 0.62)) * R.uniform(0.85, 1.05), 7, x, z, "t")
        A.prism("hierro", 0.27, 0.27, Y0 + h - 0.2, Y0 + h - 0.08, IRON * 1.6, 7, x, z, "tb")
        T_ = np.linspace(0, 1, 5)
        x2, z2 = at(s[-1] * (k + 1) / n)
        L = [(x + (x2 - x) * t, Y0 + 1.0 - 0.45 * math.sin(math.pi * t), z + (z2 - z) * t) for t in T_]
        for p, q in zip(L, L[1:]):
            A.limb("hierro", p, q, 0.035, 0.035, IRON * 1.3, 3)


def cross():
    """The Cruz del Juramento behind the building, inside its railing."""
    x, z, y = -4.6, -38.6, 0.6
    for k in range(3):
        g = 1.9 - 0.35 * k
        A.bx("stone", x - g, x + g, y - 1.5 if k == 0 else y + 0.2 * k - 0.05, y + 0.2 * (k + 1), z - g, z + g, STEP, "xXzZY")
    A.bx("stone", x - 0.62, x + 0.62, y + 0.6, y + 2.5, z - 0.62, z + 0.62, LT, "xXzZ")
    A.bx("stone", x - 0.8, x + 0.8, y + 2.5, y + 2.7, z - 0.8, z + 0.8, LT, "xXzZYy")
    A.lat("stone", [(0.7, y + 2.7), (0.6, y + 3.1), (0.3, y + 3.4), (0.22, y + 3.7), (0, y + 3.7)], LT, 10, x, z)
    A.bx("marmol", x - 0.13, x + 0.13, y + 3.6, y + 7.2, z - 0.13, z + 0.13, arr((0.72, 0.42, 0.32)), "xXzZY")
    A.bx("marmol", x - 1.05, x + 1.05, y + 6.2, y + 6.46, z - 0.13, z + 0.13, arr((0.72, 0.42, 0.32)), "xXzZYy")
    for a, b, L in A.sides(rect_ring(x - 1.75, x + 1.75, z - 1.75, z + 1.75)):
        with A.side(a, b):
            for k in range(14):
                u = -L / 2 + (k + 0.5) * L / 14
                A.bx("hierro", u - 0.02, u + 0.02, y + 0.2, y + 1.55, -0.02, 0.02, IRON * 2, "xXzZ")
            A.bx("hierro", -L / 2, L / 2, y + 1.35, y + 1.42, -0.03, 0.03, IRON * 2, "zZYy")


def main():
    for k in range(4):
        P = [(-H, H), (H, H), (H, -H), (-H, -H)]
        with A.side(P[k], P[(k + 1) % 4]):
            facade(k == 0)
    court(); roofs(); platform(); cross()
    A.save("Q477051", None, vary=0.12, freq=0.15)


if __name__ == "__main__":
    main()
