"""
Museo del Prado (Q160112), Madrid — the Villanueva building, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Juan de Villanueva (1739–1811), designed 1785, finished by Antonio López Aguado (1764–1831), opened 1819;
later works by Narciso Pascual y Colomer (apse, 1853), Francisco Jareño (north front, 1880s), Fernando Arbós (east ranges,
1911–1921), Pedro Muguruza (Goya stair) and Chueca Goitia and Lorente (1954–1956). Rafael Moneo's extension is a separate
building in OpenStreetMap and is NOT modelled.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 13046997 (outline and building parts, ±0.5 m): 210.6 × 61.5 m, the west façade faces 260.5°.
- IGN surface model (MDS 5 m and the 2.5 m building heights) over the ground of the west front (634 m): portico block 20 m,
  galleries 14 m at the colonnade and 22.5 m on the ridge, pavilions 25 m, east ranges 19–20 m, basilica 25 m.
- Wikimedia Commons «Museo del Prado 2016 (25185969599).jpg», taken square to the portico: with the pitch of the columns
  (2.72 m on the galleries, 47 px/m on the portico) it gives floor 7.5, colonnade 7.5–12.6, its entablature 14.0, upper
  frieze and modillion cornice 15.4–18.9, Doric columns 10.4, cornice 13.3, relief block 18.3, side blocks 17.6.
- «Puerta de Goya del Museo del Prado.jpg» (north front) and the PNOA orthophoto (IGN, CC BY 4.0) for the roofs.
Estimated: the order of the long brick sides, the court and the south loggia. The sculpture is stylised.

Axes (docs/MODEL_SPEC.md): +Y up, the west façade faces +Z, +X points south (towards the Murillo end), origin on the ground
at the centroid of the OSM outline; y = 0 is the level of the Paseo del Prado front.

    python model_sources/Q160112_museo_del_prado.py   -> models/Q160112/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, band, bar, bx, column, deck, disc, flat, grow, hip, lat, limb, mould, op, person, pilaster,  # noqa: E402
                     recess, rect, ring, save, side, sides, up, wall)

G = np.array((0.84, 0.82, 0.785))         # granite
GD = G * 0.9
S = (0.93, 0.905, 0.85)                   # Colmenar stone
M = (0.96, 0.945, 0.91)
BR = np.array((0.84, 0.60, 0.48))
ROOF = np.array((0.60, 0.625, 0.65))
GL = (0.52, 0.60, 0.66)
SKY = (0.66, 0.73, 0.77)
IRON = (0.27, 0.28, 0.29)
SHUT = (0.80, 0.80, 0.77)
FND = -5.0
Y1, YL, YE, YC = 7.5, 12.6, 14.0, 18.9    # main floor, top of the colonnade, its entablature, the great cornice
YA = 21.2                                 # attic of the pavilions

# OSM relation 13046997 in model x/z (heading 260.5°, origin = centroid 40.4138147, −3.6922155)
OUTLINE = [(-6.50, -21.13), (-11.85, -21.13), (-11.83, -22.34), (-12.75, -22.43), (-12.74, -25.91), (-14.20, -25.88),
           (-14.29, -31.87), (-46.35, -31.75), (-55.36, -31.78), (-55.41, -23.05), (-55.27, -21.04), (-55.26, -15.57),
           (-97.94, -15.43), (-97.95, -12.23), (-107.26, -12.22), (-107.27, -9.24), (-107.26, -6.79), (-103.56, -6.80),
           (-103.57, -2.15), (-103.57, 16.09), (-103.57, 19.93), (-107.30, 19.93), (-107.30, 22.25), (-107.30, 26.07),
           (-98.21, 26.06), (-98.22, 29.32), (-53.31, 29.27), (-53.28, 17.98), (-50.47, 17.98), (-7.09, 17.97),
           (-7.09, 21.64), (-7.09, 27.26), (2.96, 27.25), (13.26, 27.24), (13.26, 21.63), (13.26, 17.71), (58.76, 17.53),
           (58.69, 29.41), (103.31, 29.36), (103.30, 17.56), (103.31, 10.10), (103.32, 6.64), (103.31, 1.94),
           (103.30, -4.04), (103.31, -15.82), (60.06, -15.77), (60.19, -23.31), (60.20, -29.77), (60.20, -32.10),
           (53.83, -32.08), (51.02, -32.07), (19.97, -31.90), (19.92, -25.89), (18.81, -25.94), (18.81, -22.36),
           (17.25, -22.44), (17.22, -21.09), (12.50, -21.11), (11.01, -24.16), (9.58, -25.84), (7.81, -27.15),
           (5.76, -28.04), (3.56, -28.44), (1.56, -28.36), (-0.38, -27.87), (-3.02, -26.42), (-4.30, -25.23),
           (-5.34, -23.84), (-6.04, -22.49)]
COURT = [(75.56, 13.91), (86.78, 14.00), (86.79, 10.11), (86.73, 1.93), (86.70, -0.57), (75.52, -0.56), (75.50, 0.33),
         (75.56, 12.30)]
XN0, XN1, XS0, XS1 = -97.95, -53.30, 58.72, 103.31
PORT = (-7.09, 13.26)
XM = 3.08


def box_ring(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def modillions(u0, u1, y0, y1, d, w, step=1.36):
    n = max(1, int(round((u1 - u0) / step)))
    for i in range(n):
        u = u0 + (i + 0.5) * (u1 - u0) / n
        t = 0.2
        add("marmol", [(u - t, y0, w + 0.12), (u + t, y0, w + 0.12), (u + t, y1, w + d), (u - t, y1, w + d)], S, (0, -0.4, 1))
        for q in (-1, 1):
            add("marmol", [(u + q * t, y0, w), (u + q * t, y0, w + 0.12), (u + q * t, y1, w + d), (u + q * t, y1, w)], S, (q, 0, 0))


def great_cornice(R, skip=(), mod=True, y=YC):
    """The entablature with its modillions, round a plan."""
    mould("sillares", R, [(0.0, y - 2.0), (0.14, y - 1.95), (0.14, y - 1.75), (0.0, y - 1.7), (0.0, y - 0.62), (0.75, y - 0.6), (0.82, y - 0.32), (1.0, y - 0.1), (1.0, y)], G, skip=skip)
    if mod:
        P = [tuple(p) for p in grow(R, 0)]
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            L = math.dist(a, b)
            if i in skip or L < 1.5:
                continue
            with side(a, b):
                modillions(-L / 2, L / 2, y - 1.55, y - 0.62, 0.62, 0.0)


def sash(b, w, shut=False):
    """Glazing bars (or shutters) in an opening b."""
    u, wd, y0, ap, r = b
    if shut:
        rect("madera", u - wd / 2, u - 0.03, y0, ap - r, SHUT, w + 0.02); rect("madera", u + 0.03, u + wd / 2, y0, ap - r, SHUT, w + 0.02)
        return
    for k in (-1 / 6, 1 / 6):
        rect("hierro", u + k * wd - 0.035, u + k * wd + 0.035, y0, ap - 0.05, IRON, w + 0.03)
    for f in (0.3, 0.6, 0.85):
        rect("hierro", u - wd / 2, u + wd / 2, y0 + f * (ap - y0) - 0.035, y0 + f * (ap - y0) + 0.035, IRON, w + 0.03)


def rail(u0, u1, y, h, w, step=0.22):
    rect("hierro", u0, u1, y + h - 0.07, y + h, IRON, w); rect("hierro", u0, u1, y, y + 0.05, IRON, w)
    n = max(2, int((u1 - u0) / step))
    for i in range(n):
        u = u0 + (i + 0.5) * (u1 - u0) / n
        rect("hierro", u - 0.02, u + 0.02, y, y + h, IRON, w)


# ── West galleries ───────────────────────────────────────────────────────────
def gallery(x0, x1, z, flip):
    """Seventeen bays: arches, niches and medallions below, the Ionic loggia above."""
    n, L = 17, x1 - x0
    p = L / n
    with at(0, (x0 + x1) / 2, z):
        c = [-L / 2 + (k + 0.5) * p for k in range(n)]
        al = []
        for k, u in enumerate(c):
            al.append(op(u, 2.2, 0.15, 5.9, 1.1) if k % 2 else op(u, 1.15, 0.95, 3.85, 0))
        wall("sillares", -L / 2, L / 2, FND, 6.15, G, 0, al, n=5)
        for k, o in enumerate(al):
            u = o[0]
            if k % 2:
                b = recess("sillares", o, 0.55, GD, GL, 0, 1.0, True, "glass", n=5)
                rail(u - 1.1, u + 1.1, 0.15, 4.0, -0.12, 0.3)
                rect("hierro", u - 1.1, u + 1.1, 4.6, 4.75, IRON, -0.4)
                for q in (-0.35, 0.35):
                    rect("hierro", u + q - 0.04, u + q + 0.04, 0.2, 5.6, IRON, -0.5)
                band("sillares", o, 0.22, G * 1.04, 0.05, n=5)
            else:
                recess("sillares", o, 0.6, GD, G * 0.8, 0, 1.0)
                bx("marmol", u - 0.45, u + 0.45, 0.95, 1.2, -0.5, 0.02, S, "xXZY")
                if k % 4 == 2:
                    lat("marmol", [(0.2, 1.2), (0.32, 1.45), (0.14, 1.65), (0.44, 2.25), (0.4, 2.6), (0.22, 2.75), (0.3, 2.95), (0.0, 3.3)], M, 9, u, -0.22)
                else:
                    person("marmol", u, 1.2, -0.25, 2.35, M, 0, "stand", (k // 2) % 3 - 1 if k % 8 == 0 else 0)
                rect("ladrillo", u - 0.68, u + 0.68, 4.5, 5.86, BR, 0.02)
                disc("marmol", u, 5.18, 0.6, M, 0.1, 14); ring("marmol", u, 5.18, 0.5, 0.62, S, 0.13, 14)
                ball("marmol", u, 5.2, 0.1, 0.26, M, 6, (0.8, 1.1, 0.7))
        # string course and floor of the loggia
        bx("sillares", -L / 2, L / 2, 6.15, 6.5, 0, 0.16, G * 1.04, "ZYy"); rect("sillares", -L / 2, L / 2, 6.5, 7.3, G, 0.0)
        bx("sillares", -L / 2, L / 2, 7.3, Y1, -2.3, 0.2, G * 1.04, "ZYy")
        # the loggia: glazed wall behind the columns
        w = -1.75
        ops = [op(u, 1.95, Y1 + 0.02, YL - 0.1, 0) for u in c]
        wall("sillares", -L / 2, L / 2, Y1, YL, G * 0.95, w, ops)
        for o in ops:
            u = o[0]
            b = recess("sillares", o, 0.3, GD, GL, w, 1.0, True, "glass")
            sash(b, w - 0.3)
            rail(u - 0.95, u + 0.95, Y1, 1.05, w + 0.1, 0.24)
            add("sillares", [(u - 0.6, 11.0, w - 0.2), (u + 0.6, 11.0, w - 0.2), (u, 11.4, w - 0.2)], G, (0, 0, 1))
        add("sillares", [(-L / 2, YL, w), (L / 2, YL, w), (L / 2, YL, 0), (-L / 2, YL, 0)], GD, (0, -1, 0))
        for k in range(1, n):
            column("sillares", -L / 2 + k * p, -0.55, Y1, YL, 0.36, G, "ionic", 9, "marmol", S)
        for q in (-1, 1):
            bx("sillares", *sorted((q * L / 2, q * (L / 2 - 0.55))), Y1, YL, w, -0.05, G, "xXZ")
        # entablature of the colonnade, its lead top, and the upper wall set back
        bx("sillares", -L / 2, L / 2, YL, 13.35, -0.9, -0.02, G, "Z"); bx("sillares", -L / 2, L / 2, 13.35, 13.6, -0.9, 0.2, G * 0.95, "Zy"); bx("sillares", -L / 2, L / 2, 13.6, YE, -0.9, 0.45, G * 1.04, "Zy")
        up("lead", [(-L / 2, YE, 0.45), (L / 2, YE, 0.45), (L / 2, YE + 0.4, -2.75), (-L / 2, YE + 0.4, -2.75)], ROOF)
        w = -2.75
        rect("sillares", -L / 2, L / 2, YE, 17.0, G, w)
        for k, u in enumerate(c):                              # the frieze: small windows between brick panels
            bx("marmol", u - 0.95, u + 0.95, 15.35, 16.3, w, w + 0.08, S, "xXZYy"); rect("hierro", u - 0.72, u + 0.72, 15.5, 16.12, IRON, w + 0.1)
            if k < n - 1:
                rect("ladrillo", u + p / 2 - 0.36, u + p / 2 + 0.36, 15.35, 16.25, BR, w + 0.03)
    zc = z - 2.75
    R = box_ring(x0, x1, 0.6, zc)
    A = [tuple(q) for q in grow(R, 0)]
    keep = [i for i in range(4) if abs(A[i][1] - zc) < 1e-6 and abs(A[(i + 1) % 4][1] - zc) < 1e-6]
    great_cornice(R, skip=[i for i in range(4) if i not in keep])
    # roof with its two long skylights
    ze, zr, zb, yr = zc + 1.0, 7.2, 0.0, 22.4
    up("lead", [(x0, YC, ze), (x1, YC, ze), (x1, yr, zr), (x0, yr, zr)], ROOF)
    up("lead", [(x0, YC, zb), (x1, YC, zb), (x1, yr, zr), (x0, yr, zr)], ROOF * 0.97)
    rect_ = [(x0, zb), (x1, zb)]
    with side(rect_[1], rect_[0]):
        rect("sillares", -L / 2, L / 2, 15.0, YC, GD)
    s = 1 if flip else -1
    xm = (x0 + x1) / 2
    for a, b in ((-L * 0.40, -L * 0.10), (L * 0.06, L * 0.36)):
        skylight(xm + s * a, xm + s * b, 5.2, 9.2, 22.0, 22.95)


def skylight(xa, xb, z0, z1, y0, y1):
    """A low glazed gable along x with its bars."""
    xa, xb = sorted((xa, xb))
    zm = (z0 + z1) / 2
    for z, n in ((z0, -1), (z1, 1)):
        yb = y0 - 0.9
        add("glass", [(xa, y0, z), (xb, y0, z), (xb, y1, zm), (xa, y1, zm)], SKY, (0, 1, n * 0.3))
        add("lead", [(xa, yb, z), (xb, yb, z), (xb, y0, z), (xa, y0, z)], ROOF * 0.95, (0, 0, n))
        m = int((xb - xa) / 1.6)
        for i in range(m + 1):
            x = xa + (xb - xa) * i / m
            add("lead", [(x - 0.05, y0 + 0.05, z), (x + 0.05, y0 + 0.05, z), (x + 0.05, y1 + 0.05, zm), (x - 0.05, y1 + 0.05, zm)], ROOF * 1.2, (0, 1, n * 0.3))
    for x, n in ((xa, -1), (xb, 1)):
        add("lead", [(x, y0 - 0.9, z0), (x, y0 - 0.9, z1), (x, y0, z1), (x, y1, zm), (x, y0, z0)], ROOF * 0.9, (n, 0, 0))


# ── Brick pavilions ──────────────────────────────────────────────────────────
def brick_wall(L, bays, low=True, attic=True, base=FND, big=True):
    """A pavilion wall L long in the local frame: granite frame, brick panels and one window a bay."""
    p = L / bays
    g = 0.95                                                   # granite strip between bays, half width
    C = [-L / 2 + (k + 0.5) * p for k in range(bays)]
    W = 1.7
    ops = [op(u, W, 8.1, 12.4, 0) for u in C] + ([op(u, 1.5, 4.0, 5.3, 0) for u in C] if low else [])
    wall("sillares", -L / 2, L / 2, base, YC - 2.0, G, 0, ops)
    for u in C:
        a, b = u - p / 2 + g, u + p / 2 - g
        o = op(u, W, 8.1, 12.4, 0)
        sash(recess("sillares", o, 0.35, GD, GL, 0, 1.0, True, "glass"), -0.35, True)
        # brick: beside the window, over the string, below the floor
        for u0, u1 in ((a, u - W / 2 - 0.55), (u + W / 2 + 0.55, b)):
            if u1 - u0 > 0.2:
                rect("ladrillo", u0, u1, 8.0, 14.0, BR, 0.03)
        rect("ladrillo", a, u - 1.35, 14.75, 16.6, BR, 0.03); rect("ladrillo", u + 1.35, b, 14.75, 16.6, BR, 0.03)
        rect("arenisca", u - 1.3, u + 1.3, 14.95, 16.4, (0.80, 0.74, 0.66), 0.05)
        for q in (-1, 1):
            bx("marmol", u + q * (W / 2 + 0.3) - 0.24, u + q * (W / 2 + 0.3) + 0.24, 7.9, 12.6, 0, 0.14, S, "xXZ")
        bx("marmol", u - W / 2 - 0.7, u + W / 2 + 0.7, 12.6, 13.2, 0, 0.18, S, "xXZ"); bx("marmol", u - W / 2 - 0.95, u + W / 2 + 0.95, 13.2, 13.5, 0, 0.5, S, "xXZYy")
        bx("sillares", u - W / 2 - 0.5, u + W / 2 + 0.5, 7.5, 7.75, 0, 0.6, G, "xXZYy"); rail(u - W / 2 - 0.45, u + W / 2 + 0.45, 7.75, 1.05, 0.55, 0.25)
        if low:
            o = op(u, 1.5, 4.0, 5.3, 0)
            recess("sillares", o, 0.3, GD, IRON, 0, 1.0, True, "hierro"); band("marmol", o, 0.3, S, 0.06, True)
            for u0, u1 in ((a, u - 1.2), (u + 1.2, b)):
                rect("ladrillo", u0, u1, 3.0, 6.1, BR, 0.03)
    bx("sillares", -L / 2, L / 2, 6.4, 6.75, 0, 0.12, G * 1.04, "ZYy"); bx("sillares", -L / 2, L / 2, 7.2, Y1, 0, 0.2, G * 1.04, "ZYy")
    bx("sillares", -L / 2, L / 2, 14.15, 14.5, 0, 0.12, G * 1.04, "ZYy")


def attic(R, y0=YC, y1=YA, windows=True):
    """The attic above the cornice, set back: brick panels, small windows, coping."""
    Q = [tuple(q) for q in grow(R, -0.45)]
    for a, b, L in sides(Q):
        with side(a, b):
            rect("sillares", -L / 2, L / 2, y0, y1 - 0.4, G)
            if L < 3:
                continue
            n = max(1, int(round(L / 9)))
            for k in range(n):
                u = (-0.5 + (k + 0.5) / n) * L
                h = L / n / 2 - 0.8
                if windows and h > 2.4:
                    for q in (-1, 1):
                        x = sorted((u + q * 1.1, u + q * h))
                        rect("ladrillo", x[0], x[1], y0 + 0.3, y1 - 0.65, BR, 0.03)
                    bx("marmol", u - 0.95, u + 0.95, y0 + 0.2, y1 - 0.5, 0, 0.08, S, "xXZ"); rect("madera", u - 0.68, u + 0.68, y0 + 0.4, y1 - 0.7, SHUT, 0.1)
                else:
                    rect("ladrillo", u - h, u + h, y0 + 0.3, y1 - 0.65, BR, 0.03)
    mould("sillares", Q, [(0, y1 - 0.4), (0.3, y1 - 0.36), (0.36, y1)], G * 1.03, top=ROOF)


def wing_roof(x0, x1, z0, z1, h=3.4, glass=True):
    """Hipped lead roof with a long glazed lantern on the ridge."""
    d = 0.9
    P = [(x0 + d, z0 + d), (x1 - d, z0 + d), (x1 - d, z1 - d), (x0 + d, z1 - d)]
    hip("lead", P if x1 - x0 > z1 - z0 else P[1:] + P[:1], YA, h, ROOF)
    if not glass:
        return
    if x1 - x0 > z1 - z0:
        zm, w, i = (z0 + z1) / 2, (z1 - z0) / 2 - d, (z1 - z0) / 2 + 0.6
        f = 1.9 / w
        with at(0, 0, zm):
            skylight(x0 + i, x1 - i, -1.9, 1.9, YA + h * (1 - f) + 0.35, YA + h + 0.35)
    else:
        xm, w, i = (x0 + x1) / 2, (x1 - x0) / 2 - d, (x1 - x0) / 2 + 0.6
        f = 1.9 / w
        with at(90, xm, 0):
            skylight(-(z1 - i), -(z0 + i), -1.9, 1.9, YA + h * (1 - f) + 0.35, YA + h + 0.35)


def pavilion_n():
    """The Goya pavilion: two wings, the recessed portico over its terrace, the round hall behind."""
    x0, x1 = XN0, XN1
    za, zb, zc, zd = -15.5, -4.0, 17.4, 29.3
    xr = -92.0                                                 # the recessed front
    R = [(x0, za), (x1, za), (x1, zd), (x0, zd), (x0, zc), (xr, zc), (xr, zb), (x0, zb)]
    for i, (a, b, L) in enumerate(sides(R)):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with side(a, b):
            if abs(m[0] - xr) < 0.1:
                goya(L)
            elif L < 7:
                rect("sillares", -L / 2, L / 2, FND, YC - 2, G)
                rect("ladrillo", -L / 2 + 1, L / 2 - 1, 8.0, 14.0, BR, 0.03); rect("ladrillo", -L / 2 + 1, L / 2 - 1, 14.75, 16.6, BR, 0.03)
            elif abs(m[0] - x1) < 0.1:
                rect("sillares", -L / 2, L / 2, FND, YC - 2, G)
                rect("ladrillo", -L / 2 + 0.9, -L / 2 + 10.6, 7.8, 16.6, BR, 0.03); rect("ladrillo", L / 2 - 14.0, L / 2 - 0.9, 7.8, 16.6, BR, 0.03)
            else:
                brick_wall(L, 1 if L < 14 else 5)
    great_cornice(R)
    deck("lead", grow(R, 1.0), YC, ROOF)
    for z0, z1 in ((za, zb), (zc, zd)):
        attic([(x0, z0), (x1, z0), (x1, z1), (x0, z1)]); wing_roof(x0, x1, z0, z1)
    attic(box_ring(-66.8, x1, zb + 0.9, zc - 0.9)); wing_roof(-66.8, x1, zb, zc, 3.0)
    attic(box_ring(xr + 1.6, -66, zb + 0.9, zc - 0.9), y1=20.9, windows=False)
    cx, cz = -77.6, 7.0
    lat("sillares", [(10.2, 20.9), (10.2, 21.3), (9.8, 21.35)], G, 32, cx, cz)
    lat("lead", [(9.8, 21.35), (4.6, 21.9)], ROOF * 1.05, 32, cx, cz)
    lat("lead", [(4.6, 21.9), (4.4, 22.3), (3.2, 23.2), (2.2, 23.6)], ROOF * 0.9, 24, cx, cz); lat("glass", [(2.2, 23.6), (1.4, 24.2), (0.0, 24.5)], SKY, 16, cx, cz)
    for i in range(8):
        a = math.pi * i / 4
        lat("glass", [(0.75, 21.4), (0.7, 21.95), (0.0, 22.2)], SKY, 8, cx + 7.6 * math.cos(a), cz + 7.6 * math.sin(a))
    # terrace, lower doors and the two double stairs
    xt = -103.57
    A = [(xr, -12.23), (xt, -12.23), (xt, 26.06), (xr, 26.06)]
    for a, b, L in sides(A):
        with side(a, b):
            mx = (a[0] + b[0]) / 2
            if abs(mx - xt) < 0.1:
                ops = [op(u, 2.1, 2.6, 6.2, 0) for u in (-3.6, 0, 3.6)]
                wall("sillares", -L / 2, L / 2, FND, Y1 - 0.35, G * 0.93, 0, ops)
                for o in ops:
                    recess("sillares", o, 0.8, GD, IRON, 0, 1.0, True, "hierro")
                bx("sillares", -L / 2, L / 2, Y1 - 0.35, Y1, 0, 0.18, G * 1.04, "ZYy")
                for q in (-1, 1):
                    rail(*sorted((q * 6.6, q * 12.4)), Y1, 1.0, 0.0)
                    for u in (6.3, 12.7):
                        bx("sillares", q * u - 0.3, q * u + 0.3, Y1, Y1 + 1.05, -0.5, 0.1, G)
                for u0, u1 in ((-6.0, -2.2), (-1.4, 1.4), (2.2, 6.0)):
                    rail(u0, u1, Y1, 1.0, 0.0)
            elif abs(mx - xr) > 0.1:
                rect("sillares", -L / 2, L / 2, FND, Y1, G * 0.95)
    deck("empedrado", A, Y1, GD)
    for zo, zi in ((-12.23, -4.0), (26.06, 17.8)):             # flights along the front, down to the outer ends
        n = 16
        q = 1 if zi > zo else -1
        for k in range(n):
            y = 2.4 + (Y1 - 2.4) * (k + 1) / n
            a, b = zo - q * 3.5 + (zi - zo + q * 3.5) * k / n, zo - q * 3.5 + (zi - zo + q * 3.5) * (k + 1) / n
            bx("sillares", -107.3, xt, FND, y, min(a, b), max(a, b), G * (0.97 if k % 2 else 1.0), "xYzZ")
        with at(-90, -107.32):
            p = [(-0.0, 0)]
            z0, z1 = zo - q * 3.5, zi
            P = [(z0, FND), (z1, FND), (z1, Y1 + 0.9), (z0, 3.3)]
            flat("ladrillo", P, BR, 0.05)
            bar("marmol", (z0, 3.3), (z1, Y1 + 0.9), 0.35, S, 0.12)
        bx("sillares", -107.35, xt, FND, Y1 + 0.95, min(zi, zi + q * 0.4), max(zi, zi + q * 0.4), G)


def goya(L):
    """The Ionic portico in antis with an arched window on each side; w = 0 is the recessed wall."""
    o = [op(q * 7.6, 1.6, 8.6, 12.0, 0.8) for q in (-1, 1)] + [op(q * 7.6, 1.6, 14.2, 16.0, 0) for q in (-1, 1)] + [op(0, 9.4, Y1, 16.2, 0)]
    wall("sillares", -L / 2, L / 2, FND, YC - 2, G, 0, o)
    for q in (-1, 1):
        sash(recess("sillares", o[0 if q < 0 else 1], 0.4, GD, GL, 0, 1.0, True, "glass"), -0.4)
        band("sillares", o[0 if q < 0 else 1], 0.25, G * 1.05, 0.06, True)
        recess("sillares", o[2 if q < 0 else 3], 0.35, GD, IRON, 0, 1.0, True, "hierro"); band("sillares", o[2 if q < 0 else 3], 0.22, G * 1.05, 0.06, True)
        bx("sillares", q * 5.0 - 0.45, q * 5.0 + 0.45, Y1, 16.2, 0, 0.35, G, "xXZ"); bx("marmol", q * 5.0 - 0.6, q * 5.0 + 0.6, 15.7, 16.2, 0, 0.5, S, "xXZy")
        column("sillares", q * 1.75, -0.5, Y1, 16.2, 0.55, G, "ionic", 12, "marmol", S)
    recess("sillares", o[4], 2.6, GD, G * 0.8, 0, 1.0)
    rect("madera", -1.1, 1.1, Y1, 12.5, (0.35, 0.27, 0.2), -2.55)
    for q in (-1, 1):
        rect("tela", q * 3.3 - 1.2, q * 3.3 + 1.2, 10.3, 15.6, (0.75, 0.72, 0.66), -2.5)
    bx("sillares", -5.7, 5.7, 16.2, YC - 1.7, 0, 0.4, G * 1.03, "xXZy")


def pavilion_s():
    """The Murillo pavilion round its court."""
    x0, x1, z0, z1 = XS0, XS1, -15.8, 29.4
    R = box_ring(x0, x1, z0, z1)
    for a, b, L in sides(R):
        with side(a, b):
            m = (a[0] + b[0]) / 2
            if abs(m - x1) < 0.1:
                murillo(L)
            elif abs(m - x0) < 0.1:
                rect("sillares", -L / 2, L / 2, FND, YC - 2, G)
                rect("ladrillo", -L / 2 + 0.9, -L / 2 + 13.6, 7.8, 16.6, BR, 0.03); rect("ladrillo", L / 2 - 11, L / 2 - 0.9, 7.8, 16.6, BR, 0.03)
            else:
                brick_wall(L, 5)
    great_cornice(R)
    C = [(75.5, -0.57), (86.75, -0.57), (86.75, 14.0), (75.5, 14.0)]
    deck("lead", grow(R, 1.0), YC, ROOF, holes=[C])
    for a, b, L in sides(C):
        with side(b, a):
            ops = [op(u, 1.5, y, y + 3.2, 0) for u in (-L / 4, L / 4) for y in (2.0, 8.5)]
            wall("ladrillo", -L / 2, L / 2, 0, YC, BR, 0, ops)
            for o in ops:
                recess("ladrillo", o, 0.3, BR * 0.8, GL, 0, 1.0, True, "glass"); band("marmol", o, 0.22, S, 0.05, True)
            bx("sillares", -L / 2, L / 2, YC, YC + 0.5, 0, 0.3, G, "ZYy"); bx("sillares", -L / 2, L / 2, 6.9, 7.4, 0, 0.12, G, "ZYy")
    deck("empedrado", C, 0.02, GD)
    for a, b in ((z0, -4.4), (17.6, z1)):
        attic(box_ring(x0, x1, a, b)); wing_roof(x0, x1, a, b)
    for a, b in ((61.5, 74.6), (89.0, x1)):
        attic(box_ring(a, b, -3.5, 16.7)); wing_roof(a, b, -4.4, 17.6)


def murillo(L):
    """South front: lintelled door and the loggia of six Corinthian columns between two brick bays."""
    H = 8.6
    e = L / 2 - H
    for q in (-1, 1):
        with at(0, q * (H + e / 2)):
            brick_wall(e, 2)
    o = [op(0, 3.2, 0, 4.7, 0), op(0, 2 * H - 1.6, Y1 + 0.3, 14.4, 0)]
    wall("sillares", -H, H, FND, YC - 2, G, 0, o)
    recess("sillares", o[0], 0.6, GD, (0.36, 0.28, 0.2), 0, 1.0, True, "madera"); band("marmol", o[0], 0.45, S, 0.12); bx("marmol", -2.4, 2.4, 5.2, 5.6, 0, 0.5, S, "xXZYy")
    recess("sillares", o[1], 2.2, GD, G * 0.85, 0, 1.0)
    for k in range(5):
        u = (k - 2) * 2.95
        rect("glass", u - 0.8, u + 0.8, Y1 + 0.5, 12.6, GL, -2.15); sash((u, 1.6, Y1 + 0.5, 12.6, 0), -2.13)
    for k in range(6):
        column("sillares", (k - 2.5) * 2.95, -0.5, Y1 + 0.3, 14.4, 0.42, G, "corinthian", 10, "marmol", S)
    bx("sillares", -H, H, 6.4, 6.75, 0, 0.12, G * 1.04, "ZYy"); bx("sillares", -H, H, 7.2, Y1 + 0.3, 0, 0.35, G * 1.04, "ZYy"); bx("sillares", -H, H, 14.4, 14.75, 0, 0.12, G * 1.04, "ZYy")


# ── Portico and centre ───────────────────────────────────────────────────────
def portico():
    x0, x1 = PORT
    zb, zf = 19.6, 27.2
    with at(0, XM):
        H = (x1 - x0) / 2
        bx("sillares", -H - 0.5, H + 0.5, FND, 0.16, zb, zf + 0.75, GD, "xXZY"); bx("sillares", -H - 0.15, H + 0.15, 0.16, 0.34, zb, zf + 0.4, G, "xXZY")
        for u in (-8.35, -5.2, -1.95, 1.95, 5.2, 8.35):
            column("sillares", u, zf - 0.75, 0.34, 10.45, 0.74, G * 1.03, "tuscan", 16, "marmol", S)
        # back wall: antae, panels, the door
        rect("sillares", -H, H, 0, 10.45, G * 0.93, zb)
        for u in (-8.35, -5.2, -2.6, 2.6, 5.2, 8.35):
            bx("sillares", u - 0.6, u + 0.6, 0.34, 10.0, zb, zb + 0.35, G, "xXZ"); bx("marmol", u - 0.75, u + 0.75, 9.95, 10.45, zb, zb + 0.5, S, "xXZy")
        for q in (-1, 1):
            u = q * 6.8
            rect("ladrillo", u - 0.75, u + 0.75, 7.1, 9.3, BR, zb + 0.03); rect("marmol", u - 0.42, u + 0.42, 7.4, 9.0, S, zb + 0.06)
            rect("ladrillo", q * 3.9 - 0.45, q * 3.9 + 0.45, 6.3, 8.2, BR, zb + 0.03); bx("marmol", u - 0.7, u + 0.7, 0.9, 5.4, zb, zb + 0.12, S, "xXZYy")
            bx("sillares", *sorted((q * H, q * (H - 1.5))), 0.34, 10.45, zb, zb + 2.4, G, "xXZ")
        rect("madera", -1.35, 1.35, 0.34, 5.4, (0.80, 0.77, 0.70), zb + 0.05)
        for q in (-0.68, 0.68):
            for y in (0.7, 2.4, 4.0):
                rect("madera", q - 0.48, q + 0.48, y, y + 1.2, (0.70, 0.67, 0.60), zb + 0.07)
        bx("marmol", -1.9, 1.9, 5.4, 5.9, zb, zb + 0.4, S, "xXZYy"); rect("marmol", -1.6, 1.6, 6.4, 8.6, S, zb + 0.05)
        add("plaster", [(-H, 10.45, zb), (H, 10.45, zb), (H, 10.45, zf), (-H, 10.45, zf)], np.array(S) * 0.92, (0, -1, 0))
        # sides of the block behind the porch
        for q in (-1, 1):
            with at(90 * q, q * H, (14.9 + zb) / 2):
                w = zb - 14.9
                rect("sillares", -w / 2, w / 2, FND, 10.5, G)
                for y0, y1 in ((1.2, 5.4), (7.1, 9.3)):
                    rect("ladrillo", -0.6, 0.6, y0, y1, BR, 0.03)
                    if y0 > 6:
                        rect("marmol", -0.32, 0.32, 7.4, 9.0, S, 0.06)
        R = [(-H, 14.9), (H, 14.9), (H, zf), (-H, zf)]
        mould("sillares", R, [(0, 10.45), (0, 12.05), (0.12, 12.1), (0.12, 12.25), (0.5, 12.45), (1.0, 12.65), (1.05, 12.95), (1.25, 13.2), (1.25, 13.35)], G)
        for a, b, L in sides(R):                               # dentils
            with side(a, b):
                n = int(L / 0.42)
                if (a[1] + b[1]) / 2 > 16:
                    for i in range(n):
                        u = (-0.5 + (i + 0.5) / n) * L
                        rect("marmol", u - 0.11, u + 0.11, 12.1, 12.36, S, 0.3)
        deck("lead", grow(R, 1.25), 13.35, ROOF)
        # attic: the lower cross block and the relief block
        B = [(-8.9, 14.9), (8.9, 14.9), (8.9, 24.4), (-8.9, 24.4)]
        mould("sillares", B, [(0, 13.35), (0, 16.7), (0.2, 16.75), (0.3, 16.95), (0.95, 17.15), (1.0, 17.6)], G, top=ROOF)
        for q in (-1, 1):
            bx("marmol", q * 7.0 - 0.75, q * 7.0 + 0.75, 14.05, 15.75, 24.4, 24.46, S, "xXZYy"); rect("ladrillo", q * 7.0 - 0.52, q * 7.0 + 0.52, 14.25, 15.5, BR, 24.49); rect("glass", q * 7.0 - 0.3, q * 7.0 + 0.3, 14.45, 15.3, GL, 24.52)
            with at(90 * q, q * 8.9):
                for u in (-17.4 * q, -22.0 * q):
                    bx("marmol", u - 0.75, u + 0.75, 14.05, 15.75, 0, 0.06, S, "xXZYy"); rect("ladrillo", u - 0.52, u + 0.52, 14.25, 15.5, BR, 0.09); rect("glass", u - 0.3, u + 0.3, 14.45, 15.3, GL, 0.12)
        B = [(-5.55, 15.5), (5.55, 15.5), (5.55, 26.5), (-5.55, 26.5)]
        mould("sillares", B, [(0.2, 13.35), (0.2, 13.7), (0, 13.75), (0, 17.3), (0.2, 17.35), (0.35, 17.6), (1.05, 17.85), (1.1, 18.35)], G, top=ROOF)
        relief(4.95, 14.05, 16.9, 26.55)
        mould("lead", [(-5.3, 15.9), (5.3, 15.9), (5.3, 26.2), (-5.3, 26.2)], [(0, 18.35), (0, 18.75), (-0.9, 18.85), (-0.9, 19.25)], ROOF * 0.95)
        hip("lead", [(-4.4, 16.8), (4.4, 16.8), (4.4, 25.3), (-4.4, 25.3)], 19.25, 1.0, ROOF)
        limb("hierro", (0, 19.6, 21), (0, 26.6, 21), 0.08, 0.05, IRON, 5)
        for y0, y1, c in ((24.9, 25.4, (0.75, 0.13, 0.12)), (23.9, 24.9, (0.93, 0.76, 0.16)), (23.4, 23.9, (0.75, 0.13, 0.12))):
            for n in (1, -1):
                add("tela", [(0.06, y0, 21), (1.5, y0 - 0.15, 21.25), (3.0, y0 - 0.05, 20.95), (3.0, y1 - 0.05, 20.95), (1.5, y1 - 0.15, 21.25), (0.06, y1, 21)], c, (0, 0, n))


def relief(h, y0, y1, w):
    """Ramón Barba's relief of Ferdinand VII with the arts: a frame and a frieze of figures."""
    rect("marmol", -h, h, y0, y1, np.array(M) * 0.9, w)
    for a, b, c, d in ((-h - 0.12, h + 0.12, y1, y1 + 0.12), (-h - 0.12, h + 0.12, y0 - 0.12, y0), (-h - 0.12, -h, y0, y1), (h, h + 0.12, y0, y1)):
        bx("marmol", a, b, c, d, w - 0.05, w + 0.2, S, "xXZYy")
    X = np.linspace(-h + 0.4, h - 0.4, 14)
    for i, x in enumerate(X):
        sit = i in (1, 2, 4, 6, 7, 9, 12)
        with at(0, x, w + 0.08, y0 + (0.75 if sit else 0.05)):
            person("marmol", 0, 0, 0, 2.35 if not sit else 2.2, M, (-25, 20, 35, -15)[i % 4], "sit" if sit else "stand", (0, 1, 0, -1, 0)[i % 5])
        if sit:
            bx("marmol", x - 0.35, x + 0.35, y0, y0 + 0.85, w, w + 0.18, M, "xXZY")


def centre():
    """Crossing, basilica and apse."""
    x0, x1 = PORT
    R = [(x0 - 1.5, 0.0), (x1 + 1.0, 0.0), (x1 + 1.0, 14.9), (x0 - 1.5, 14.9)]
    mould("sillares", R, [(0, 12.0), (0, 16.9), (0.14, 16.95), (0.14, 17.2), (0, 17.25), (0, 18.3), (0.8, 18.35), (1.0, 18.7), (1.0, YC)], G)
    with at(0):
        P = [(R[0][0] - 0.8, -0.8), (R[1][0] + 0.8, -0.8), (R[1][0] + 0.8, 15.7), (R[0][0] - 0.8, 15.7)]
        hip("lead", P, YC, 3.9, ROOF)
        skylight(0.4, 5.8, 5.6, 9.2, 22.2, 23.0)
    # apse: brick drum with arched windows, modillion cornice, glazed cone and the oval lantern
    arc = [(12.5, -21.11)] + OUTLINE[57:69] + [(-6.5, -21.13)]
    body = arc + [(-6.5, 0.0), (12.5, 0.0)]
    for i, (a, b, L) in enumerate(sides(body)):
        m = (a[1] + b[1]) / 2
        if m > -0.5:
            continue
        with side(a, b):
            if m < -21 and L > 1.7:
                o = op(0, min(1.9, L - 0.5), 9.0, 13.2, min(1.9, L - 0.5) / 2)
                wall("ladrillo", -L / 2, L / 2, 8.6, 14.0, BR, 0, [o])
                recess("ladrillo", o, 0.45, BR * 0.9, S, 0, 1.0, True, "marmol"); rect("glass", -o[1] / 2 + 0.3, o[1] / 2 - 0.3, 9.2, 12.0, GL, -0.42)
            else:
                rect("ladrillo", -L / 2, L / 2, 8.6, 14.0, BR)
            rect("ladrillo", -L / 2, L / 2, 14.9, 16.9, BR); rect("ladrillo", -L / 2 + 0.3, L / 2 - 0.3, 15.2, 16.6, BR * 0.94, 0.06) if L > 1.5 else None
            rect("sillares", -L / 2, L / 2, FND, 8.6, G)
    mould("sillares", body, [(0, 14.0), (0.2, 14.05), (0.2, 14.4), (0.4, 14.6), (0.4, 14.85), (0, 14.9)], G)
    n = len(body)
    great_cornice(body, skip=[i for i in range(n) if max(grow(body, 0)[i][1], grow(body, 0)[(i + 1) % n][1]) > -0.5])
    E = [tuple(q) for q in grow(body, 0.8)]
    C = np.array([3.0, -13.0])
    ov = []
    for p in E:
        a = math.atan2(p[1] - C[1], p[0] - C[0])
        ov.append((C[0] + 4.6 * math.cos(a), C[1] + 8.0 * math.sin(a)))
    for i in range(len(E)):
        j = (i + 1) % len(E)
        up("lead" if i % 2 else "glass", [(E[i][0], YC, E[i][1]), (E[j][0], YC, E[j][1]), (ov[j][0], 22.4, ov[j][1]), (ov[i][0], 22.4, ov[i][1])], ROOF * 1.05 if i % 2 else SKY)
    O = [(C[0] + 4.6 * math.cos(t), C[1] + 8.0 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 29)[:-1]]
    mould("lead", O, [(0.1, 22.2), (0.1, 22.6)], ROOF)
    mould("glass", O, [(0, 22.6), (0, 24.0), (-0.9, 24.6)], SKY, top=SKY)
    for a, b, L in sides(O):
        with side(a, b):
            rect("lead", -L / 2 - 0.06, -L / 2 + 0.06, 22.6, 24.0, ROOF * 0.8, 0.03)


def east():
    """The low ranges behind the galleries and the brick east ranges with their stepped skylights."""
    for x0, x1, w0, w1, col in ((-55.4, -14.25, XN1, -6.5, 0), (19.95, 60.2, 12.5, XS0, 1)):
        zr = -9.6
        # flat ranges with skylights
        R = box_ring(w0, w1, zr, 0.4)
        deck("lead", R, 17.6, ROOF * 1.04)
        for i in range(7):
            xa = w0 + 4 + i * (w1 - w0 - 8) / 7
            bx("glass", xa, xa + 3.6, 17.6, 18.2, -6.2, -3.2, SKY); bx("lead", xa - 0.15, xa + 3.75, 17.6, 17.9, -6.35, -3.05, ROOF)
        # linking blocks beside the apse
        a, b = (x1, -6.5) if x1 < 0 else (12.5, x0)
        Q = box_ring(a, b, -21.8, zr)
        mould("sillares", Q, [(0, FND), (0, 8.6)], G); mould("ladrillo", Q, [(0, 8.6), (0, 15.6)], BR); mould("sillares", Q, [(0, 15.6), (0.35, 15.8), (0.4, 16.3), (0, 16.35), (0, 17.2)], G, top=ROOF)
        # east range
        E = box_ring(x0, x1, -31.8, zr)
        for p, q, L in sides(E):
            if (p[1] + q[1]) / 2 > zr - 0.1:
                with side(p, q):
                    rect("ladrillo", -L / 2, L / 2, 15, 18.9, BR)
                continue
            with side(p, q):
                n = 3 if L > 30 else 2
                e = [-L / 2 + 3.4, L / 2 - 3.4] if L > 30 else [0.0]
                ops = [op(u, 1.7, 8.9, 13.0, 0) for u in e]
                wall("sillares", -L / 2, L / 2, FND, 15.4, G, 0, ops)
                for o in ops:
                    u = o[0]
                    sash(recess("sillares", o, 0.3, GD, GL, 0, 1.0, True, "glass"), -0.3, True)
                    band("marmol", o, 0.32, S, 0.08); bx("marmol", u - 1.45, u + 1.45, 13.4, 13.8, 0, 0.45, S, "xXZYy"); rail(u - 1.2, u + 1.2, 8.7, 1.0, 0.45, 0.25)
                x = sorted([-L / 2, L / 2] + [v for u in e for v in ((u - 2.45, u + 2.45) if L > 30 else ())])
                cuts = [(-L / 2, -L / 2 + 5.9), (-L / 2 + 5.9, L / 2 - 5.9), (L / 2 - 5.9, L / 2)] if L > 30 else [(-L / 2, L / 2)]
                for c0, c1 in cuts:
                    um = [u for u in e if c0 < u < c1]
                    seg = [(c0 + 0.45, um[0] - 1.25), (um[0] + 1.25, c1 - 0.45)] if um else [(c0 + 0.45, c1 - 0.45)]
                    for s0, s1 in seg:
                        rect("ladrillo", s0, s1, 8.8, 15.0, BR, 0.03)
                    rect("ladrillo", c0 + 0.45, c1 - 0.45, 16.75, 18.2, BR, 0.03)
                rect("sillares", -L / 2, L / 2, 16.5, 18.9, G)
        mould("sillares", E, [(0, 15.4), (0.12, 15.45), (0.12, 15.8), (0.3, 15.95), (0.75, 16.15), (0.8, 16.45), (0, 16.5)], G)
        mould("sillares", E, [(0, 18.4), (0.2, 18.45), (0.2, 18.8)], G, top=ROOF)
        n = 5
        p = (x1 - x0 - 3) / n
        for i in range(n):                                     # sheds: lead slope, glazed towards the south
            a = x0 + 1.5 + i * p
            b = a + p - 1.0
            z0, z1 = -30.6, zr - 1.0
            up("lead", [(a, 19.0, z0), (a, 19.0, z1), (b, 20.7, z1), (b, 20.7, z0)], ROOF)
            add("glass", [(b, 18.8, z0), (b, 18.8, z1), (b, 20.7, z1), (b, 20.7, z0)], SKY, (1, 0, 0))
            for z, m in ((z0, -1), (z1, 1)):
                add("lead", [(a, 18.8, z), (b, 18.8, z), (b, 20.7, z), (a, 19.0, z)], ROOF * 0.9, (0, 0, m))


gallery(XN1, PORT[0], 17.975, False)
gallery(PORT[1], XS0, 17.62, True)
pavilion_n(); pavilion_s(); portico(); centre(); east()
save("Q160112", vary=0.07)
