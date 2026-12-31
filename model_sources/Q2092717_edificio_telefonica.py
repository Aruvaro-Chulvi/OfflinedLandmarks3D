"""
Edificio Telefónica (Q2092717), Gran Vía 28, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Ignacio de Cárdenas Pastor (1898–1979), 1926–1929; steel frame clad in limestone over a granite base. Rights:
protected (free in 2060).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 192107181 and its 20 building:part pieces, checked on the PNOA orthophoto.
- Heights: the camera of «265 Edifici Telefónica, Gran Vía 28 - c. Valverde (Madrid).jpg» solved from the plan and the grid of windows (40 points, 8 px
  of error): granite base 9.5 m, ten floors of 4.65 to 3.9 m, crests of the corners 36.7 m, main cornice 52.7 m. Above it,
  floors measured on «Edificio Telefonica - Madrid 01.jpg» (a view with almost no perspective): attic 62 m, cornice of the
  tower 66.3 m, clock 75 m, gable 85.6 m, pinnacles 89 m, the height always given for the building.
Not modelled: signs, the antennas removed in 2017.

Axes (docs/MODEL_SPEC.md): +Y up, the Gran Vía front (heading 185.8°) faces +Z, +X points east (Calle de Fuencarral), origin on
the ground at the centroid of the OSM outline.

    python model_sources/Q2092717_edificio_telefonica.py   -> models/Q2092717/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (at, ball, band, bar, bx, cols_for, flat, grid, lat, limb, mould, op, prism, rect, ring, save, side, slab,  # noqa: E402
                     up)

S = np.array((0.925, 0.885, 0.815))       # limestone
SL = S * 1.03
SB = np.array((0.87, 0.84, 0.79))         # plain back walls
GR = np.array((0.80, 0.79, 0.765))        # granite base
RF = np.array((0.74, 0.73, 0.70))
GL = (0.25, 0.30, 0.33)
IRON = (0.17, 0.17, 0.18)
FND = -5.0
BASE, CREST, COR, ATT, TCOR, LEDGE, TOP = 9.5, 36.7, 52.7, 62.0, 66.3, 68.7, 89.0
RC = [11.6, 16.06, 20.7, 25.25, 29.7, 33.8, 37.85, 41.86, 45.8, 49.66]
ROW = [(c - 1.2, c + 1.2) for c in RC]
seed = [0]

L1 = [(-23.71, -29.2), (-23.51, 20.49), (-20.33, 23.5), (21.24, 23.5), (23.9, 21.38), (30.4, -12.8)]
L2 = [(-20.46, -25.2), (-20.46, 18.1), (-17.9, 20.6), (18.43, 20.4), (21.58, 18.11), (27.93, -13.35)]
L3 = [(-16.5, -24.0), (-16.4, 16.1), (17.57, 16.06), (23.8, -14.27)]
TX0, TX1 = -10.0, 10.3


def wallg(a, b, y0, y1, rows, n, ww=1.6, c=S, w=0.0, m=0.7, cols=None, u0=None, u1=None, share=0.07):
    seed[0] += 1
    L = math.dist(a, b)
    u0, u1 = -L / 2 if u0 is None else u0, L / 2 if u1 is None else u1
    cols = cols if cols is not None else cols_for(u0 + m, u1 - m, n, ww) if n else []
    with side(a, b):
        grid("sillares", u0, u1, y0, y1, rows if cols else [], cols, c, 0.3, w, GL, (0.74, 0.72, 0.67), share, seed[0], reveal=S * 0.94)
    return cols


def frame(u, k, w=0.0, crest=True):
    """The carved frame of a window of the crowning row."""
    p, q = ROW[k]
    band("sillares", op(u, 1.6, p, q, 0), 0.28, SL, w + 0.12, True)
    bx("sillares", u - 1.15, u + 1.15, p - 0.45, p - 0.2, w, w + 0.4, SL, "xXZyY")
    if crest:
        slab("sillares", [(u - 1.2, q + 0.35), (u + 1.2, q + 0.35), (u + 0.75, q + 0.85), (u, q + 1.2), (u - 0.75, q + 0.85)], w, w + 0.3, SL); ball("sillares", u, q + 0.7, w + 0.3, 0.33, SL, 6)


def pinn(x, z, y, h, s=0.5, mat="sillares"):
    """Baroque pinnacle: pedestal, waist, tapered shaft and ball."""
    bx(mat, x - s, x + s, y, y + 0.26 * h, z - s, z + s, S, "xXzZ"); bx(mat, x - s * 1.25, x + s * 1.25, y + 0.26 * h, y + 0.31 * h, z - s * 1.25, z + s * 1.25, SL, "xXzZyY")
    prism(mat, s * 0.85, s * 0.42, y + 0.31 * h, y + 0.82 * h, SL, 4, x, z)
    bx(mat, x - s * 0.6, x + s * 0.6, y + 0.82 * h, y + 0.86 * h, z - s * 0.6, z + s * 0.6, SL, "xXzZyY"); ball(mat, x, y + 0.92 * h, z, 0.075 * h if h < 5 else 0.4, SL, 6, (0.9, 1.25, 0.9))


def base():
    P = [(-23.71, -29.2), (-23.51, 20.49), (-20.33, 23.5), (21.24, 23.5), (23.9, 21.38), (30.4, -12.8)]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        with side(a, b):
            rect("sillares", -L / 2, L / 2, FND, 0.35, GR * 0.95)
            seed[0] += 1
            n = 1 if L < 6 else max(2, round(L / 5.2))
            cs = cols_for(-L / 2 + 0.6, L / 2 - 0.6, n, min(3.5, L * 0.6))
            if i == 2:
                cs = [c for c in cols_for(-L / 2 + 0.8, L / 2 - 0.8, 9, 3.4) if abs(c[0] + 0.4) > 2.6]
            grid("sillares", -L / 2, L / 2, 0.35, BASE, [(0.6, 4.7), (6.0, 7.9)], cs, GR, 0.4, 0, (0.27, 0.36, 0.40), share=0.0, seed=seed[0])
            e = [-L / 2 + 0.3] + [(p[0] + q[0]) / 2 for p, q in zip(cs, cs[1:])] + [L / 2 - 0.3]
            for u in e:
                if i != 2 or abs(u + 0.4) > 3.4:
                    bx("sillares", u - 0.42, u + 0.42, 0.35, 8.3, 0, 0.2, GR * 1.05, "xXZ")
            for u, wd in cs:                                    # flat arches over the shop windows
                flat("sillares", [(u - wd / 2, 4.7), (u + wd / 2, 4.7), (u + wd / 2 + 0.25, 5.6), (u - wd / 2 - 0.25, 5.6)], GR * 1.06, 0.06)
    R = P + [(2.63, -19.0), (3.49, -24.45)]
    mould("sillares", R, [(0, 8.2), (0.25, 8.3), (0.25, 8.6), (0.55, 8.95), (0.95, 9.1), (0.95, 9.45), (0.0, 9.6)], GR * 1.05)


def crest_line(a, b, ups, y=CREST, c=SL):
    """The wavy parapet of the corners: bumps over the windows at u = ups."""
    L = math.dist(a, b)
    T = [(-L / 2, y - 0.2)]
    for u in np.linspace(-L / 2, L / 2, max(3, int(L / 0.55)))[1:-1]:
        d = min(abs(u - v) for v in ups) if ups else 9
        T.append((u, y - 0.2 + 0.75 * max(0.0, math.cos(min(d / 1.35, 1.0) * math.pi / 2)) ** 0.7))
    T.append((L / 2, y - 0.2))
    with side(a, b):
        for (u, t), (v, s) in zip(T, T[1:]):
            slab("sillares", [(u, y - 1.6), (v, y - 1.6), (v, s), (u, t)], -0.45, 0.12, S); slab("sillares", [(u, t - 0.28), (v, s - 0.28), (v, s), (u, t)], 0.0, 0.42, c)
        bx("sillares", -L / 2, L / 2, 31.5, 31.85, 0, 0.32, SL, "xXZyY")


def shell(u, y, w):
    """The carved shell and its two urns over the crest."""
    P = [(u + 1.5 * math.cos(t), y + 1.9 * math.sin(t)) for t in np.linspace(0, math.pi, 10)]
    slab("sillares", P, w - 0.35, w + 0.05, SL)
    for t in np.linspace(0.25, math.pi - 0.25, 6):
        limb("sillares", (u, y + 0.1, w + 0.05), (u + 1.35 * math.cos(t), y + 1.75 * math.sin(t), w + 0.05), 0.12, 0.2, SL, 4)
    for q in (-1, 1):
        ball("sillares", u + q * 1.9, y + 0.55, w - 0.1, 0.42, SL, 6, (0.8, 1.35, 0.8))


def lower():
    """The ten floors flush with the streets, the corners with their crests and the raised middle of the sides."""
    A, B, C, D, E, F = L1
    c = [u for u, _ in cols_for(TX0 + 0.05, TX1 - 0.05, 6, 1.6)]
    g = c[1] - c[0]
    cf = [c[0] - g * k for k in (3, 2, 1)] + c + [c[-1] + g * k for k in (1, 2, 3)]
    off = (C[0] + D[0]) / 2
    cols = [(x - off, 1.6) for x in cf]
    wallg(C, D, BASE, 35.2, ROW[:6], 0, cols=cols)
    t0, t1 = TX0 - off, TX1 - off
    wallg(C, D, 35.2, COR, ROW[6:], 0, cols=[(x - off, 1.6) for x in c], u0=t0, u1=t1)
    with side(C, D):
        for x in (TX0 + 0.2, c[1] + g / 2, c[2] + g / 2, c[3] + g / 2, TX1 - 0.2):
            bx("sillares", x - off - 0.45, x - off + 0.45, BASE, 51.3, 0, 0.14, SL, "xXZ")
        for q in (0, 1, 2, 9, 10, 11):
            frame(cols[q][0], 5)
        for x in (cf[2] - g / 2, cf[1] - g / 2, cf[9] + g / 2, cf[10] + g / 2):
            bx("sillares", x - off - 0.4, x - off + 0.4, BASE, 31.5, 0, 0.12, SL, "xXZ")
        bx("sillares", t0, t1, 31.5, 31.85, 0, 0.3, SL, "xXZyY")
        for x in c + [TX0 + 0.6, TX1 - 0.6]:                    # brackets under the cornice
            for d in (-1.25, 1.25):
                bx("sillares", x - off + d - 0.2, x - off + d + 0.2, 51.0, 52.0, 0, 0.45, SL, "xXZy")
    crest_line(C, (TX0, C[1]), [x - (C[0] + TX0) / 2 for x in cf[:3]]); crest_line((TX1, D[1]), D, [x - (D[0] + TX1) / 2 for x in cf[9:]])
    with side(C, D):
        shell(cols[0][0] - 0.2, CREST - 0.1, 0.1); shell(cols[11][0] + 0.2, CREST - 0.1, 0.1)
    for a, b in ((B, C), (D, E)):                               # cut corners
        cc = wallg(a, b, BASE, 35.2, ROW[:6], 1, 1.7)
        with side(a, b):
            frame(cc[0][0], 5)
        crest_line(a, b, [0.0])
    for a, b, sg in ((A, B, -1), (E, F, 1)):                    # the side streets
        L = math.dist(a, b)
        n = round(L / 3.35)
        cs = wallg(a, b, BASE, 35.2, ROW[:6], n)
        # the middle rises one floor more
        i0, i1 = (2, n - 2)
        u0, u1 = cs[i0][0] - 1.65, cs[i1 - 1][0] + 1.65
        wallg(a, b, 35.2, 40.4, [ROW[6]], 0, cols=cs[i0:i1], u0=u0, u1=u1)
        with side(a, b):
            bx("sillares", u0 - 0.1, u1 + 0.1, 40.1, 40.7, -0.4, 0.35, SL, "xXzZyY"); bx("sillares", -L / 2, L / 2, 31.5, 31.85, 0, 0.32, SL, "xXZyY")
            for q in (0, 1, n - 2, n - 1):
                frame(cs[q][0], 5)
            for k in range(2, n, 3):
                u = (cs[k][0] + cs[k - 1][0]) / 2
                bx("sillares", u - 0.4, u + 0.4, BASE, 40.1, 0, 0.12, SL, "xXZ")
            for u in (u0, u1):
                bx("sillares", u - 0.05, u + 0.05, 35.2, 40.4, -3.2, 0, S, "xX")
        dv = (np.array(b) - np.array(a)) / L
        pt = lambda u: tuple(np.array(a) + dv * (u + L / 2))     # noqa: E731,B023
        crest_line(a, pt(u0), [u - (u0 - L / 2) / 2 for u in (cs[0][0], cs[1][0])]); crest_line(pt(u1), b, [u - (u1 + L / 2) / 2 for u in (cs[n - 2][0], cs[n - 1][0])])
        with side(a, b):
            shell((cs[0][0] + cs[1][0]) / 2, CREST - 0.1, 0.1); shell((cs[n - 2][0] + cs[n - 1][0]) / 2, CREST - 0.1, 0.1)
        # terraces behind the parapets
        i, j = (L2[0], L2[1]) if sg < 0 else (L2[4], L2[5])
        up("suelo", [(a[0], 35.3, a[1]), (b[0], 35.3, b[1]), (j[0], 35.3, j[1]), (i[0], 35.3, i[1])], RF)
        p, q = pt(u0), pt(u1)
        n2 = np.array((-dv[1], dv[0])) * -1
        up("suelo", [(p[0], 40.45, p[1]), (q[0], 40.45, q[1]), (q[0] - sg * 3.3, 40.45, q[1]), (p[0] - sg * 3.3, 40.45, p[1])], RF)
    up("suelo", [(-23.5, 35.3, 20.5), (-20.3, 35.3, 23.5), (TX0, 35.3, 23.5), (TX0, 35.3, 20.5), (-17.9, 35.3, 20.5), (-20.4, 35.3, 18.1)], RF); up("suelo", [(TX1, 35.3, 23.5), (21.2, 35.3, 23.5), (23.9, 35.3, 21.4), (21.6, 35.3, 18.1), (18.4, 35.3, 20.4), (TX1, 35.3, 20.4)], RF)


def upper():
    """Floors 7 to 10, set back, with the main cornice; then the attic."""
    A, B, C, D, E, F = L2
    for a, b, n in ((A, B, 13), (B, C, 1), (C, (TX0, 20.6), 2), ((TX1, 20.4), D, 2), (D, E, 1), (E, F, 9)):
        wallg(a, b, 35.2, COR, ROW[6:], n, m=0.5)
        L = math.dist(a, b)
        with side(a, b):
            for k in range(max(2, int(L / 1.7))):
                u = -L / 2 + (k + 0.5) * L / max(2, int(L / 1.7))
                bx("sillares", u - 0.2, u + 0.2, 51.0, 52.0, 0, 0.4, SL, "xXZy")
    for x, z in ((TX0, 20.6), (TX1, 20.4)):                     # returns of the tall front
        a, b = ((x, z), (x, 23.5)) if x < 0 else ((x, 23.5), (x, z))
        wallg(a, b, 35.2, COR, ROW[6:], 1, 1.2, m=0.3)
    P = [A, B, C, (TX0, 20.6), (TX0, 23.5), (TX1, 23.5), (TX1, 20.4), D, E, F, (4.2, -18.2), (4.2, 0.0), (-4.1, 0.0), (-4.1, -25.2)]
    mould("sillares", P, [(0, 50.6), (0.12, 50.65), (0.12, 50.9), (0, 51.0)], SL)
    mould("sillares", P, [(0, 51.7), (0.3, 51.9), (0.7, 52.2), (0.75, COR), (0.05, COR + 0.05), (0.05, 53.9), (0.18, 53.95), (0.18, 54.2), (-0.35, 54.2), (-0.35, 53.0)], SL)
    up("suelo", [(x, 53.0, z) for x, z in P], RF)
    for i in range(9):                                          # carved panels of the parapet are only hinted at
        a, b = P[i], P[i + 1]
        L = math.dist(a, b)
        with side(a, b):
            for k in range(int(L / 3.2)):
                u = -L / 2 + (k + 0.5) * L / max(1, int(L / 3.2))
                ring("sillares", u, 53.4, 0.18, 0.36, SL, 0.1, 6); rect("sillares", u - 1.0, u + 1.0, 53.35, 53.45, SL, 0.1)
    for x, z in ((-20.0, 17.9), (-17.8, 20.2), (18.2, 20.0), (21.2, 17.9), (TX0 + 0.5, 23.1), (TX1 - 0.5, 23.1)):
        pinn(x, z, 54.2, 4.6 if abs(x) < 12 else 2.4, 0.42 if abs(x) < 12 else 0.3)
    # attic
    A, B, C, D = L3
    R2 = [(55.0, 57.1), (58.7, 60.8)]
    for a, b, n in ((A, B, 12), (B, (-6.8, 16.0), 3), ((7.0, 16.0), C, 3), (C, D, 9)):
        wallg(a, b, 53.0, ATT, R2, n, 1.5, m=0.8)
        L = math.dist(a, b)
        if L > 20:                                              # the crowned middle bay with two tall obelisks
            with side(a, b):
                bx("sillares", -3.9, 3.9, 53.0, 63.2, 0, 0.35, S, "xXZ"); slab("sillares", [(-3.9, 63.2), (3.9, 63.2), (3.6, 64.4), (2.2, 64.6), (1.5, 66.0), (0, 66.7), (-1.5, 66.0), (-2.2, 64.6), (-3.6, 64.4)], -0.5, 0.35, SL)
                for u in (-1.6, 1.6):
                    for p, q in R2:
                        rect("glass", u - 0.75, u + 0.75, p, q, GL, 0.38); band("sillares", op(u, 1.5, p, q, 0), 0.18, SL, 0.42, True)
                for u in (-3.6, 3.6):
                    prism("sillares", 0.55, 0.22, 54.2, 57.8, SL, 4, u, 2.6); bx("sillares", u - 0.65, u + 0.65, 53.0, 54.4, 1.95, 3.25, S, "xXzZY"); ball("sillares", u, 58.2, 2.6, 0.36, SL, 6)
                    ball("sillares", u, 65.6, 0, 0.4, SL, 6, (0.8, 1.6, 0.8))
    Q = [A, B, C, D, (4.2, -18.2), (4.2, 0.0), (-4.1, 0.0), (-4.1, -24.0)]
    mould("sillares", Q, [(0, 61.0), (0.3, 61.3), (0.35, 61.6), (0.1, 61.65), (0.1, 62.4), (-0.3, 62.4), (-0.3, 61.7)], SL)
    up("suelo", [(x, 61.7, z) for x, z in Q], RF)
    for x0, x1, z0, z1, h, k in ((-14, -6, 2, 8, 3.2, 1), (-13, -6, -9, -1, 6.2, 0), (-13, -6, -21, -13, 2.6, 1), (8, 15.5, -9, -2, 7.4, 0), (8, 18, -1, 4.5, 3.4, 0), (9, 17, 6, 11, 1.6, 1), (13.5, 19.5, -13, -10, 2.2, 1)):
        bx("lead" if k else "plaster", x0, x1, 61.7, 61.7 + h, z0, z1, np.array((0.70, 0.71, 0.70)) if k else S * 0.98, "xXzZY")
    bx("ladrillo", -6.6, -5.4, 61.7, 71.0, -24, -22.4, np.array((0.84, 0.79, 0.74)), "xXzZY")


def back():
    """The plain walls behind and round the court, open to the north."""
    Rb = [(c - 1.1, c + 1.1) for c in RC]
    for a, b, y1, n in (((-4.1, -25.2), (-20.46, -25.2), 53.9, 4), ((-3.6, -25.8), (-23.71, -29.2), 35.3, 5), ((27.93, -13.35), (4.2, -18.2), 53.9, 6), ((30.4, -12.8), (27.9, -13.35), 40.4, 1)):
        wallg(a, b, FND if y1 < 53 else 30, y1, Rb[5:] if y1 > 53 else [r for r in Rb if r[1] < y1 - 1], n, 1.5, SB)
    wallg((27.93, -13.35), (4.2, -18.2), FND, 30, Rb[:5], 6, 1.5, SB)
    wallg((-4.1, 0.0), (-4.1, -25.8), FND, 53.9, Rb, 7, 1.4, SB); wallg((4.2, -18.2), (4.2, 0.0), FND, 53.9, Rb, 5, 1.4, SB); wallg((4.2, 0.0), (-4.1, 0.0), FND, 61.8, Rb, 2, 1.4, SB)
    for a, b, n in (((-4.1, 0.0), (-4.1, -24.0), 7), ((4.2, -18.2), (4.2, 0.0), 5), ((-4.1, -24.0), (-16.5, -24.0), 3), ((23.8, -14.27), (4.2, -18.2), 5)):
        wallg(a, b, 53.9, 61.8, [(58.7, 60.6)], n, 1.4, SB)
    up("suelo", [(-23.7, 35.3, -29.2), (-3.6, 35.3, -25.8), (-3.6, 35.3, -25.1), (-23.7, 35.3, -25.1)], RF); up("suelo", [(-4.1, 9.0, 0), (4.2, 9.0, 0), (4.2, 9.0, -18.5), (-4.1, 9.0, -25.8)], RF * 0.9)
    wallg((4.2, -18.2), (-3.6, -25.8), FND, 9.4, [], 0, c=SB)


def dial(y, w):
    ring("hierro", 0, y, 1.55, 1.95, (0.13, 0.13, 0.14), w, 24)
    for i in range(12):
        t = math.radians(30 * i)
        bar("hierro", (1.45 * math.sin(t), y + 1.45 * math.cos(t)), (2.15 * math.sin(t), y + 2.15 * math.cos(t)), 0.3, (0.10, 0.10, 0.11), w + 0.03)
    bar("hierro", (0, y), (1.7, y + 0.75), 0.16, (0.93, 0.92, 0.88), w + 0.08); bar("hierro", (0, y), (0.15, y + 1.2), 0.2, (0.93, 0.92, 0.88), w + 0.09)


def tower():
    x0, x1, z0, z1 = -6.8, 7.1, 9.0, 22.4
    T = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    W = [((x0, z1), (x1, z1), 4, 53.0), ((x1, z1), (x1, z0), 4, 53.0), ((x1, z0), (x0, z0), 3, ATT - 0.4), ((x0, z0), (x0, z1), 4, 53.0)]
    for i, (a, b, n, y0) in enumerate(W):
        rr = [(54.9, 56.9), (58.6, 60.6), (62.9, 64.9)]
        cs = cols_for(-6.3, 6.3, 4, 1.35)
        if i == 0:                                              # the big coat of arms fills the middle
            wallg(a, b, y0, 57.9, rr[:1], 0, cols=cs); wallg(a, b, 57.9, TCOR, rr[1:], 0, cols=[cs[0], cs[3]])
        else:
            wallg(a, b, y0, TCOR, [r for r in rr if r[0] > y0], 0, cols=cs)
        with side(a, b):
            for u in (-6.55, -3.15, 3.15, 6.55):
                bx("sillares", u - 0.35, u + 0.35, y0, 65.3, 0, 0.25, SL, "xXZ")
            if i == 0:
                lat_ring = [(1.65 * math.cos(t), 62.2 + 1.95 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)]
                for p, q in zip(lat_ring, lat_ring[1:]):
                    limb("marmol", (p[0] * 1.25, 62.2 + (p[1] - 62.2) * 1.25, 0.35), (q[0] * 1.25, 62.2 + (q[1] - 62.2) * 1.25, 0.35), 0.5, 0.5, SL, 5); slab("marmol", [(1.7 * math.cos(t), 62.2 + 2.0 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 15)[:-1]], 0, 0.3, S)
                slab("marmol", [(-1.0, 60.9), (0, 60.4), (1.0, 60.9), (1.0, 63.3), (-1.0, 63.3)], 0.3, 0.55, SL)
                for k in range(12):
                    t = 2 * math.pi * k / 12
                    ball("marmol", 2.5 * math.cos(t), 62.2 + 2.9 * math.sin(t), 0.35, 0.5 if k % 2 else 0.38, SL, 5)
                for q in (-1, 1):
                    for u, y, h in ((2.6, 54.2, 4.4), (4.6, 54.2, 3.4)):
                        bx("sillares", q * u - 0.45, q * u + 0.45, 53.0, y + h * 0.5, 0, 0.75, S, "xXZY"); ball("sillares", q * u, y + h * 0.5 + 0.5, 0.4, 0.38, SL, 6, (0.85, 1.4, 0.85))
    mould("sillares", T, [(0, 65.2), (0.3, 65.5), (0.55, 65.9), (0.6, TCOR), (0.1, TCOR + 0.05), (0.1, 68.3), (0.35, 68.35), (0.35, LEDGE), (-0.4, LEDGE), (-0.4, 68.0)], SL)
    up("suelo", [(x, 68.1, z) for x, z in T], RF)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2 + 0.1
    for x in (x0 + 0.65, x1 - 0.65):
        for z in (z0 + 0.65, z1 - 0.65):
            pinn(x, z, LEDGE - 0.4, 5.2, 0.5)
    h = 4.45
    with at(0, cx, cz):
        for k in range(4):
            with at(90 * k):
                wallg((-h, h), (h, h), 68.1, 81.0, [], 0)
                bx("sillares", -2.75, 2.75, 68.1, 80.6, h - 0.05, h + 0.25, S, "xXZY")
                rect("glass", -0.75, 0.75, 72.2, 78.0, (0.20, 0.22, 0.24), h + 0.28); band("sillares", op(0, 1.5, 72.2, 78.0, 0), 0.25, SL, h + 0.32, True)
                rect("glass", -0.5, 0.5, 68.7, 69.6, (0.18, 0.2, 0.22), h + 0.28)
                slab("sillares", [(-1.5, 71.6), (-0.7, 70.7), (0, 70.3), (0.7, 70.7), (1.5, 71.6)][::-1], h + 0.2, h + 0.7, SL)
                dial(75.0, h + 0.75)
                for u in (-3.55, 3.55):                         # strips of the corners
                    bx("sillares", u - 0.75, u + 0.75, 68.1, 82.4, h - 0.4, h + 0.55, SL, "xXZzY"); bx("sillares", u - 0.95, u + 0.95, 76.6, 77.0, h, h + 0.8, SL, "xXZyY"); bx("sillares", u - 0.95, u + 0.95, 82.3, 82.8, h - 0.5, h + 0.8, SL, "xXzZyY")
                # curved gable
                G = [(2.8, 80.4), (2.75, 82.4), (2.0, 82.8), (1.75, 84.0), (1.0, 84.5), (0.7, 85.4), (-0.7, 85.4), (-1.0, 84.5), (-1.75, 84.0), (-2.0, 82.8), (-2.75, 82.4), (-2.8, 80.4)]
                slab("sillares", G, h - 0.75, h + 0.35, SL); ring("sillares", 0, 81.6, 0.5, 0.95, SL, h + 0.45, 10); ball("sillares", 0, 81.6, h + 0.4, 0.5, S, 6)
                ball("sillares", 0, 86.1, h - 0.2, 0.75, SL, 7, (0.8, 1.1, 0.6)); prism("sillares", 0.55, 0.75, 86.8, 87.3, SL, 6, 0, h - 0.2, caps="tb")
                # stepped buttress of each corner, on its two faces
                for q in (-1, 1):
                    B_ = [(q * 4.3, 68.1), (q * 6.5, 68.1), (q * 6.35, 71.0), (q * 5.9, 72.2), (q * 5.75, 76.4), (q * 5.2, 77.4), (q * 5.05, 80.6), (q * 4.3, 81.6)]
                    slab("sillares", B_ if q > 0 else B_[::-1], h - 1.45, h - 0.35, S)
                    for u, y in ((6.15, 71.4), (5.65, 77.0), (5.0, 81.2)):
                        ball("sillares", q * u, y, h - 0.9, 0.42, SL, 5)
            with at(90 * k + 45):                               # the four tall pinnacles
                r = (h - 0.65) * math.sqrt(2)
                pinn(0, r, 82.4, TOP - 82.4 if k in (0, 3) else 5.8, 0.72)
        up("sillares", [(-h, 81.0, h), (h, 81.0, h), (h, 81.0, -h), (-h, 81.0, -h)], RF)
        limb("hierro", (0, 81, 0), (0, 91.5, 0), 0.08, 0.04, (0.7, 0.7, 0.7), 4)


def portal():
    """The baroque portal of Pedro de Ribera's school over the main door."""
    with at(0, 0.15, 23.5):
        bx("sillares", -2.9, 2.9, 0.35, 9.0, 0, 0.45, GR * 1.03, "xXZ"); rect("glass", -1.6, 1.6, 0, 6.2, (0.17, 0.19, 0.2), 0.5); band("sillares", op(0, 3.2, -0.1, 6.2, 0), 0.5, GR * 1.08, 0.7)
        slab("marmol", [(-1.0, 6.5), (1.0, 6.5), (1.4, 8.2), (0.7, 9.0), (-0.7, 9.0), (-1.4, 8.2)], 0.4, 1.0, SL); ball("marmol", 0, 7.7, 1.0, 0.6, SL, 7, (1, 1.2, 0.6))
        bx("sillares", -3.3, 3.3, 9.0, 9.55, 0, 1.7, GR * 1.06, "xXZyY")
        for i in range(24):
            rect("hierro", -3.2 + i * 0.27, -3.17 + i * 0.27, 9.55, 10.6, IRON, 1.6)
        rect("hierro", -3.25, 3.25, 10.55, 10.65, IRON, 1.62)
        bx("sillares", -2.9, 2.9, 9.55, 15.2, 0, 0.5, SL, "xXZ"); rect("glass", -0.85, 0.85, 9.6, 13.2, GL, 0.55); band("sillares", op(0, 1.7, 9.6, 13.2, 0), 0.3, SL, 0.75, True)
        for q in (-1, 1):
            for u in (1.6, 2.5):
                lat("marmol", [(0.3, 9.6), (0.22, 10.2), (0.28, 11.4), (0.2, 13.6), (0.32, 14.0)], SL, 8, q * u, 0.85)
            bx("sillares", *sorted((q * 1.2, q * 3.1)), 14.0, 14.7, 0, 1.2, SL, "xXZyY")
            slab("sillares", [(q * 3.1, 14.7), (q * 3.0, 16.6), (q * 2.2, 17.2), (q * 1.5, 16.2), (q * 1.4, 14.7)][::q], 0, 0.8, SL); ball("marmol", q * 2.5, 17.5, 0.6, 0.45, SL, 6); ball("marmol", q * 3.4, 12.2, 0.4, 0.5, SL, 6, (0.8, 1.6, 0.8))
        slab("sillares", [(-1.5, 14.7), (1.5, 14.7), (1.3, 19.4), (1.7, 19.8), (0.9, 21.2), (0, 21.8), (-0.9, 21.2), (-1.7, 19.8), (-1.3, 19.4)], 0, 0.7, SL)
        slab("glass", [(0.5 * math.cos(t), 17.7 + 0.85 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)[:-1]], 0.6, 0.74, GL); ring("marmol", 0, 17.7, 0.95, 1.2, SL, 0.8, 12); ball("marmol", 0, 21.9, 0.5, 0.55, SL, 6)
        for u, cs in ((-2.6, ((0.78, 0.16, 0.16), (0.93, 0.78, 0.25), (0.78, 0.16, 0.16))), (2.6, ((0.25, 0.45, 0.70),) * 3)):
            limb("hierro", (u, 9.6, 1.5), (u, 14.8, 2.9), 0.05, 0.04, (0.8, 0.8, 0.8), 4)
            for k in range(3):
                for s in (1, -1):
                    from archkit import add
                    add("tela", [(u + 0.03 + k * 0.22, 12.0 - 0.1 * k, 2.2), (u + 0.25 + k * 0.22, 11.9 - 0.1 * k, 2.25), (u + 0.25 + k * 0.22, 14.4 - 0.2 * k, 2.8), (u + 0.03 + k * 0.22, 14.6 - 0.2 * k, 2.8)], cs[k], (0, 0, s))


base(); lower(); upper(); back(); tower(); portal()
save("Q2092717", look={"suelo": {"roughness": 0.95}})
