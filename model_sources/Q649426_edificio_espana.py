"""
Edificio España (Q649426), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Julián Otamendi Machimbarrena (1889–1966) with his brother José María Otamendi (1885–1959, engineer), 1948–1953;
façades restored 2005–2010, hotel since 2019. Rights: protected.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 49031978 and its 90 building:part pieces: stepped front of 105 m with concave corners, comb plan with
  deep courts open to the back, upper tower 32 × 31 m, lantern.
- Heights: floors counted and measured on «Edificio España (Madrid) 2014-02-10 perspective corrected.jpg» and «Edificio España
  2025.jpg» (15 brick floors in the middle, 7 in the wings, 4 in the upper tower) and scaled to the IGN surface model:
  floors of 3.4 m, brick from 13.6 to 64.6 m, main cornice 70.8 m, attic 74.7 m, upper cornice 92–93.6 m, balustrade 98.4 m,
  lantern 105 m over the pavement of the Plaza de España, which is ~1.5 m below the middle of the building; flagpole to 117 m.
- PNOA orthophoto: roof terraces with their pools, green pavilions and red awnings.
Not modelled: the hotel signs.

Axes (docs/MODEL_SPEC.md): +Y up, the front (Plaza de España, heading 235.2°) faces +Z, +X points to the south-east, origin on
the ground at the centroid of the OSM outline.

    python model_sources/Q649426_edificio_espana.py   -> models/Q649426/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (at, balustrade, ball, band, bx, cols_for, disc, flat, grid, lat, limb, mould, op, prism, rect, ring,  # noqa: E402
                     save, side, slab, up)

S = np.array((0.94, 0.925, 0.885))        # white artificial stone
SL = S * 1.02
BK = np.array((0.77, 0.52, 0.43))         # salmon brick
GR = np.array((0.76, 0.755, 0.735))       # granite of the portal and the ground floor
RF = np.array((0.75, 0.74, 0.71))
DECK = np.array((0.74, 0.63, 0.52))
GL = (0.27, 0.32, 0.36)
IRON = (0.22, 0.22, 0.23)
FND, H, B0 = -7.0, 3.4, 13.6
seed = [0]


def R(k0, k1):
    return [(B0 + k * H + 0.95, B0 + k * H + 2.65) for k in range(k0, k1)]


LOW = [(5.3, 7.3), (8.6, 11.4)]


def wallf(a, b, y0, y1, rows, n, ww=1.9, c=S, mat="sillares", w=0.0, m=1.0, frame=False, share=0.2, cols=None, u0=None, u1=None):
    seed[0] += 1
    L = math.dist(a, b)
    u0, u1 = -L / 2 if u0 is None else u0, L / 2 if u1 is None else u1
    cols = cols if cols is not None else cols_for(u0 + m, u1 - m, n, ww) if n else []
    with side(a, b):
        grid(mat, u0, u1, y0, y1, rows if cols else [], cols, c, 0.25, w, GL, (0.80, 0.79, 0.75), share, seed[0], reveal=S * 0.95)
        if frame:
            for u, wd in cols:
                for p, q in rows:
                    band("sillares", op(u, wd, p, q, 0), 0.2, SL, w + 0.05, True)
    return cols


def shops(a, b, n):
    """Granite ground floor: shop windows and the foot of the building."""
    L = math.dist(a, b)
    with side(a, b):
        rect("sillares", -L / 2, L / 2, FND, 0.4, GR * 0.95)
        seed[0] += 1
        grid("sillares", -L / 2, L / 2, 0.4, 7.7, [(0.5, 4.3), (5.3, 7.2)], cols_for(-L / 2 + 0.4, L / 2 - 0.4, n, min(2.9, L / n * 0.72)), GR, 0.35, 0, (0.22, 0.25, 0.27), share=0.0, seed=seed[0])
        bx("sillares", -L / 2, L / 2, 4.6, 4.95, 0, 0.2, GR * 1.05, "xXZyY")


def cornice(P, y, d=0.9, h=1.3, top=None, dent=0.0, open_=()):
    mould("sillares", P, [(0, y - h), (0.15, y - h + 0.05), (0.2, y - h * 0.55), (d * 0.85, y - h * 0.3), (d, y - h * 0.28), (d, y), (-0.3, y + 0.02)], SL, top=top, skip=open_)
    if dent:
        for i, (a, b) in enumerate(zip(P, list(P[1:]) + [P[0]])):
            L = math.dist(a, b)
            if L < 5 or i in open_:
                continue
            with side(b, a):
                n = int(L / dent)
                for k in range(n):
                    u = -L / 2 + (k + 0.5) * L / n
                    bx("sillares", u - 0.16, u + 0.16, y - h * 0.62, y - h * 0.3, 0.1, d * 0.75, SL, "xXZy")


def obelisk(x, z, y, h=3.2, s=0.42):
    bx("sillares", x - s, x + s, y, y + 0.3 * h, z - s, z + s, SL, "xXzZY"); bx("sillares", x - s * 1.2, x + s * 1.2, y + 0.3 * h, y + 0.35 * h, z - s * 1.2, z + s * 1.2, SL, "xXzZyY")
    prism("sillares", s * 0.75, s * 0.12, y + 0.35 * h, y + 0.92 * h, SL, 4, x, z); ball("sillares", x, y + 0.94 * h, z, s * 0.38, SL, 5)


def parapet(a, b, y, n, h=1.1, posts=True, w=0.0):
    L = math.dist(a, b)
    with side(a, b):
        balustrade("sillares", -L / 2, L / 2, y, h, SL, w, 0.75)
        for i in range(n + 1):
            u = -L / 2 + L * i / n
            bx("sillares", u - 0.3, u + 0.3, y, y + h + 0.15, w - 0.35, w + 0.08, SL, "xXzZY")
            if posts:
                ball("sillares", u, y + h + 0.5, w - 0.14, 0.32, SL, 6, (0.85, 1.2, 0.85))


def rail(a, b, y, w=0.0):
    L = math.dist(a, b)
    with side(a, b):
        for t in (0.15, 0.55, 0.95):
            rect("hierro", -L / 2, L / 2, y + t, y + t + 0.05, IRON, w)
        for i in range(int(L / 1.1) + 1):
            rect("hierro", -L / 2 + 1.1 * i, -L / 2 + 1.1 * i + 0.05, y, y + 0.95, IRON, w)


def quoins(u, y0, y1, w=0.0, wd=0.9):
    bx("sillares", u - wd / 2, u + wd / 2, y0, y1, w, w + 0.14, SL, "xXZ")


ZF, X0, X1, U0, U1 = 22.28, -29.0, 28.4, -16.43, 15.85
XM = -0.29


def main_front():
    a, b = (X0, ZF), (X1, ZF)
    L = X1 - X0
    s = lambda x: x - (X0 + X1) / 2                             # noqa: E731
    shops(a, b, 17)
    c9 = cols_for(s(U0) + 0.7, s(U1) - 0.7, 9, 2.05)
    fl, fr = cols_for(s(X0) + 1.3, s(U0) - 0.9, 4, 1.95), cols_for(s(U1) + 0.9, s(X1) - 1.3, 4, 1.95)
    pr = [(8.2, 11.3)]
    wallf(a, b, 7.7, B0, pr, 0, cols=[(u, 1.5) for u, _ in c9], u0=s(U0), u1=s(U1))
    wallf(a, b, B0, 64.6, R(0, 15), 0, cols=c9, c=BK, mat="ladrillo", frame=True, u0=s(U0), u1=s(U1))
    for cs, u0, u1 in ((fl, s(X0), s(U0)), (fr, s(U1), s(X1))):
        wallf(a, b, 7.7, 64.6, pr + R(0, 15), 0, cols=cs, u0=u0, u1=u1)
        with side(a, b):
            quoins(u0 + 0.5, 7.7, 64.6); quoins(u1 - 0.5, 7.7, 64.6)
    allc = [(u, 1.3) for u, _ in fl + c9 + fr]
    wallf(a, b, 64.6, 70.8, [(66.0, 68.5)], 0, cols=allc)
    with side(a, b):
        bx("sillares", -L / 2, L / 2, B0 - 0.45, B0, 0, 0.3, SL, "xXZyY"); bx("sillares", -L / 2, L / 2, 64.6, 65.3, 0, 0.45, SL, "xXZyY")
        for u in [(p[0] + q[0]) / 2 for p, q in zip(allc, allc[1:])]:
            bx("sillares", u - 0.35, u + 0.35, 65.3, 69.4, 0, 0.18, SL, "xXZ")
        bx("sillares", s(U0) - 0.5, s(U1) + 0.5, 7.45, 7.75, 0, 1.2, GR, "xXZyY")
    q = lambda x0, x1, w: ((x0, ZF + w), (x1, ZF + w))          # noqa: E731
    rail(*q(U0 - 0.5, U1 + 0.5, 1.15), 7.75); rail(*q(X0, X1, 0.55), 70.8)


def upper():
    # attic of the slab, all round the comb
    A0, A1 = (X0 + 0.8, 21.0), (X1 - 0.8, 21.0)
    L = A1[0] - A0[0]
    wallf(A0, A1, 70.8, 74.7, [(71.4, 73.4)], 17, 1.5, m=0.8)
    P = [(X0 + 0.8, 10.0), (X1 - 0.8, 10.0), A1, A0]
    cornice(P, 74.7, 0.7, 0.9, dent=1.3, open_=(0,))
    for z0, x, sgn in ((10.0, X0 + 0.8, -1), (10.0, X1 - 0.8, 1)):
        p, r = (x, z0), (x, 21.0)
        wallf(*((p, r) if sgn < 0 else (r, p)), 67.6, 74.7, [(71.4, 73.4)], 3, 1.5)
    parapet((X0 + 0.5, 21.6), (U0 - 0.5, 21.6), 74.7, 4); parapet((U1 + 0.5, 21.6), (X1 - 0.5, 21.6), 74.7, 4)
    obelisk(X0 + 1.0, 20.9, 74.7, 4.2, 0.5); obelisk(X1 - 1.0, 20.9, 74.7, 4.2, 0.5)
    # the upper tower
    T = [(U0, -11.45), (U1, -11.45), (U1, 19.8), (U0, 19.8)]
    F = [((U0, 19.8), (U1, 19.8), 9), ((U1, 19.8), (U1, -11.45), 9), ((U1, -11.45), (U0, -11.45), 9), ((U0, -11.45), (U0, 19.8), 9)]
    BR = [(78.9 + 3.35 * k + 0.75, 78.9 + 3.35 * k + 2.45) for k in range(4)]
    for i, (a, b, n) in enumerate(F):
        L = math.dist(a, b)
        E = L / 2
        cs = cols_for(-E + 2.0, E - 2.0, n, 1.5)
        wallf(a, b, 74.7, 78.6, [(75.6, 77.4)], 0, cols=[(u, 2.1) for u, _ in cs], w=0.35)
        wallf(a, b, 78.6, 92.0, BR, 0, cols=cs, c=BK, mat="ladrillo", frame=i in (0, 3, 1), u0=-E + 2.0, u1=E - 2.0)
        with side(a, b):
            up("sillares", [(-E, 78.6, 0.35), (E, 78.6, 0.35), (E, 78.6, 0), (-E, 78.6, 0)], SL)
            bx("sillares", -E - 0.2, E + 0.2, 78.3, 78.65, 0.3, 0.65, SL, "xXZyY")
            for q in (-1, 1):
                bx("sillares", *sorted((q * (E - 2.0), q * E)), 78.6, 92.0, -0.05, 0.12, S, "xXZ")
            g = (L - 4.0) / n
            for k in range(1, n):
                u = -E + 2.0 + k * g
                bx("sillares", u - 0.36, u + 0.36, 78.6, 92.0, 0, 0.2, SL, "xXZ")
            rect("sillares", -E, E, 92.0, 97.0, S)
            for u0, u1 in ((-E + 2.0, -E / 3 - 0.7), (-E / 3 + 0.6, E / 3 - 0.6), (E / 3 + 0.7, E - 2.0)):
                rect("glass", u0, u1, 93.9, 95.9, (0.22, 0.25, 0.28), 0.05); band("sillares", op((u0 + u1) / 2, u1 - u0, 93.9, 95.9, 0), 0.2, SL, 0.14, True)
                for k in range(1, 3):
                    u = u0 + (u1 - u0) * k / 3
                    bx("sillares", u - 0.12, u + 0.12, 93.9, 95.9, 0.05, 0.16, SL, "xXZ")
        parapet(a, b, 97.0, 10, 1.4, True, 0.1)
    cornice(T, 93.6, 1.25, 1.6, dent=1.3); cornice(T, 97.05, 0.7, 0.9)
    up("suelo", [(x, 97.0, z) for x, z in T], DECK)
    for x in (U0 + 0.1, U1 - 0.1):
        for z in (19.7, -11.3):
            s, t = (1 if x < 0 else -1), (-1 if z > 0 else 1)
            for dx, dz in ((0, 0), (1.7 * s, 0), (0, 1.7 * t)):
                obelisk(x + dx, z + dz, 97.1, 4.8, 0.42)
    # lantern, between its two lower shoulders
    bx("sillares", XM - 6.4, XM + 6.4, 97.0, 102.6, 9.4, 15.9, S, "xXzZY"); bx("sillares", XM - 3.35, XM + 3.35, 97.0, 104.6, 8.9, 16.7, S, "xXzZY")
    for x0, x1, z0, z1, y in ((XM - 6.4, XM + 6.4, 9.4, 15.9, 102.6), (XM - 3.35, XM + 3.35, 8.9, 16.7, 104.6)):
        cornice([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y, 0.35, 0.5)
        for x in (x0 + 0.35, x1 - 0.35):
            obelisk(x, z1 - 0.35, y, 2.2, 0.3)
    parapet((XM - 3.0, 16.7), (XM + 3.0, 16.7), 104.6, 1, 0.7, False)
    with at(0, XM, 16.7):
        ring("sillares", 0, 101.6, 0.65, 0.95, SL, 0.1, 16); disc("glass", 0, 101.6, 0.65, GL, 0.05, 16)
        for q in (-1, 1):
            quoins(q * 2.9, 97, 104.1, 0, 0.8)
    from archkit import lat as lathe_
    lathe_("sillares", [(4.2, 97.0), (4.2, 98.3), (3.9, 98.35)], SL, 24, XM, 16.0); up("suelo", [(XM + 4.0 * math.cos(t), 98.3, 16.0 + 4.0 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)[:-1]], RF)
    limb("hierro", (XM, 104.6, 12.5), (XM, 117.0, 12.5), 0.12, 0.05, (0.8, 0.8, 0.8), 5)
    for x0, x1, c in ((-14.2, -8.4, (0.33, 0.42, 0.35)), (8.0, 13.6, (0.33, 0.42, 0.35))):
        bx("lead", x0, x1, 97.0, 99.9, 11.5, 17.5, np.array(c), "xXzZY")
    for x in (-13.9, 13.3):                                     # red awnings along the terraces
        up("tela", [(x - 1.1, 99.4, -7), (x + 1.1, 99.4, -7), (x + 1.1, 99.4, 8), (x - 1.1, 99.4, 8)], (0.78, 0.36, 0.30))
        for z in range(-7, 9, 3):
            limb("hierro", (x, 97, z), (x, 99.4, z), 0.05, 0.05, IRON, 3)
    bx("sillares", -8, -4, 97, 100.0, -3, 2, S, "xXzZY"); bx("sillares", 3, 8, 97, 99.2, -9, -4, S * 0.97, "xXzZY")


def bodies():
    """The set-back side bodies, the arms of the comb and the courts between them."""
    for q in (-1, 1):
        xi, xo = (X0, -35.73) if q < 0 else (X1, 35.4)
        a, b = ((xo, 17.5), (xi, 17.5)) if q < 0 else ((xi, 17.5), (xo, 17.5))
        wallf(a, b, 13.0, 67.0, R(0, 15), 2, 1.5, m=0.9)
        c, d = ((xo, 10.5), (xo, 17.5)) if q < 0 else ((xo, 17.5), (xo, 10.5))
        wallf(c, d, 22.0, 67.0, R(3, 15), 2, 1.3)
        e, f = ((xi, 17.5), (xi, ZF)) if q < 0 else ((xi, ZF), (xi, 17.5))
        wallf(e, f, FND, 70.8, [], 0)
        P = [(xo, 10.5), (xi, 10.5), (xi, 17.5), (xo, 17.5)] if q < 0 else [(xi, 10.5), (xo, 10.5), (xo, 17.5), (xi, 17.5)]
        cornice(P, 67.8, 0.6, 1.1, open_=(1,) if q < 0 else (3,)); up("suelo", [(x, 67.75, z) for x, z in P], RF)
        parapet(a, b, 67.8, 2); obelisk(xo - q * 0.4, 17.1, 67.8, 3.6)
        # outer arm: x0..x1, from the slab back to z −11.4
        x0, x1 = (-33.05, -21.9) if q < 0 else (21.23, 32.45)
        for p, r, n, m in (((x0, -11.4), (x0, 10.5), 6, 1.2), ((x1, 10.5), (x1, -11.4), 6, 1.2), ((x1, -11.4), (x0, -11.4), 4, 0.8)):
            wallf(p, r, 20.0, 72.6, R(2, 17), n, 1.35, m=m)
        wallf(*(((x0, 10.45), (X0, 10.45)) if q < 0 else ((X1, 10.45), (x1, 10.45))), 60.0, 74.0, [], 0)
        A = [(x0, -11.4), (x1, -11.4), (x1, 10.0), (x0, 10.0)]
        cornice(A, 73.6, 0.5, 1.1, open_=(2,)); up("suelo", [(x, 73.3, z) for x, z in A], DECK)
        zs = (x0 + x1) / 2
        if q > 0:
            bx("sillares", zs - 2, zs + 2, 73.3, 73.9, -6, 3, SL, "xXzZY"); up("water", [(zs - 1.8, 73.95, -5.8), (zs + 1.8, 73.95, -5.8), (zs + 1.8, 73.95, 2.8), (zs - 1.8, 73.95, 2.8)], (0.42, 0.68, 0.74))
            for x, z in ((22.8, -7), (22.8, 5), (30.8, -8), (30.8, 4), (24.6, 7)):
                prism("tela", 1.2, 0.05, 75.4, 76.2, (0.80, 0.36, 0.30), 4, x, z); limb("hierro", (x, 73.3, z), (x, 75.5, z), 0.05, 0.05, IRON, 3)
        # rear wall of the slab over the court, between the arms
        g0, g1 = (x1, U0) if q < 0 else (U1, x0)
        wallf((g1, 9.35), (g0, 9.35), 22.0, 74.7, R(3, 17), 2, 1.3, m=0.5)
        h0, h1 = (X0 + 0.6, U0) if q < 0 else (U1, X1 - 0.6)
        up("suelo", [(h0, 74.6, 9.35), (h1, 74.6, 9.35), (h1, 74.6, 20.9), (h0, 74.6, 20.9)], RF)
        # the rear wall of the side body
        k0, k1 = sorted((xo, x0 if q < 0 else x1))
        wallf((k1, 10.5), (k0, 10.5), 22.0, 67.8, [], 0)
    for a, b in (((U0, -11.45), (U0, 9.35)), ((U1, 9.35), (U1, -11.45)), ((U1, -11.45), (U0, -11.45))):
        wallf(a, b, 20.0, 74.7, R(2, 17), 7 if a[1] != b[1] else 9, 1.4, m=1.0)


def wings():
    for q in (-1, 1):
        x = lambda v: q * v + (0 if q < 0 else 0.3)             # noqa: E731
        zb = -3.8 if q < 0 else -13.3
        C = [(27.8, 23.28), (45.4, 23.28), (47.4, 20.2), (49.3, 18.3), (52.15, 16.5), (52.15, zb), (41.2, zb), (41.2, 10.5), (35.6, 10.5), (35.6, 17.5), (27.8, 17.5)]
        P = [(x(a), b) for a, b in C]
        o = lambda i, j: (P[j], P[i]) if q < 0 else (P[i], P[j])  # noqa: E731
        Rw = R(0, 7)
        # front with its brick panel
        a, b = o(0, 1)
        L = math.dist(a, b)
        s = q * -1
        shops(a, b, 5)
        u0, u1 = sorted((s * (L / 2 - 1.6), s * (-L / 2 + 3.2)))
        c4 = cols_for(u0, u1, 4, 1.65)
        wallf(a, b, 7.7, B0, [(8.2, 11.3)], 0, cols=[(u, 1.5) for u, _ in c4])
        wallf(a, b, B0, 37.6, Rw, 0, cols=c4, c=BK, mat="ladrillo", frame=True, u0=u0, u1=u1)
        with side(a, b):
            rect("sillares", -L / 2, u0, B0, 37.6, S); rect("sillares", u1, L / 2, B0, 37.6, S)
            bx("sillares", -L / 2, L / 2, B0 - 0.45, B0, 0, 0.3, SL, "xXZyY"); bx("sillares", u0 - 0.3, u1 + 0.3, 7.45, 7.75, 0, 1.0, GR, "xXZyY")
        rows = [(8.2, 11.3)] + Rw
        for i, n, ww in ((1, 1, 1.5), (2, 1, 1.9), (3, 1, 1.5)):
            a, b = o(i, i + 1)
            shops(a, b, 1); wallf(a, b, 7.7, 37.6, rows, n, ww, m=0.4)
        a, b = o(4, 5)
        L = math.dist(a, b)
        shops(a, b, int(L / 3.6)); wallf(a, b, 7.7, 37.6, rows, int(L / 3.3), 1.75)
        a, b = o(5, 6)
        wallf(a, b, FND, 37.6, R(2, 7), 3, 1.6)
        a, b = o(6, 7)
        wallf(a, b, 18.0, 45.0, R(2, 9), 4, 1.5)
        a, b = o(7, 8)
        wallf(a, b, 18.0, 45.0, R(2, 9), 1, 1.5)
        a, b = o(10, 0)
        wallf(a, b, FND, 39.2, [], 0)
        Q = P[::-1] if q < 0 else P
        n = len(Q)
        op_ = [i for i in range(n) if {Q[i], Q[(i + 1) % n]} & {P[6], P[7], P[8], P[9], P[10]}]
        # Q runs clockwise or not: mould turns it itself, so the open sides are left in too (they are hidden)
        cornice(Q, 39.2, 0.95, 1.6, dent=0)
        up("suelo", [(p[0], 39.15, p[1]) for p in P], RF)
        rl = [(x(v), z) for v, z in [(28.2, 24.0), (45.7, 24.0), (48.0, 20.7), (49.8, 19.0), (52.8, 17.1), (52.8, zb)]]
        for p, r in zip(rl, rl[1:]):
            rail(*((r, p) if q < 0 else (p, r)), 39.2)
        # the two set-back attics
        for d, y0, y1, rr in ((1.3, 39.2, 42.9, [(39.9, 41.8)]), (3.0, 42.9, 45.9, [(43.4, 45.0)])):
            I = [(28.4, 23.28 - d), (45.0 - d * 0.35, 23.28 - d), (46.7 - d * 0.35, 19.8 - d * 0.6), (48.6 - d * 0.6, 17.9 - d * 0.35), (52.15 - d, 15.9 - d * 0.35), (52.15 - d, zb)]
            I = [(x(v), z) for v, z in I]
            for i, (p, r) in enumerate(zip(I, I[1:])):
                p, r = (r, p) if q < 0 else (p, r)
                M = math.dist(p, r)
                wallf(p, r, y0, y1, rr, max(1, int(M / 3.2)), 1.5, m=0.4)
                with side(p, r):
                    bx("sillares", -M / 2, M / 2, y1 - 0.35, y1, -0.3, 0.35, SL, "xXZyYz")
                if d > 2 and i in (0, 4):
                    parapet(p, r, y1, 4, 0.8)
            bk = [(x(41.2), zb), (x(41.2), 10.5), (x(28.4), 10.5)] if d > 2 else [(x(41.2), zb), (x(41.2), 10.5), (x(28.4), 10.5)]
            up("suelo", [(p[0], y1 - 0.02, p[1]) for p in I + bk], RF)
            for v, z in ((45.0 - d * 0.35, 23.1 - d), (52.0 - d, 15.7 - d * 0.35)):
                obelisk(x(v), z, y1 if d > 2 else y1, 2.6, 0.32)
        a, b = o(5, 6)
        wallf(a, b, 37.6, 45.9, [(39.9, 41.8), (43.4, 45.0)], 3, 1.6, u0=None)
        bx("lead", *sorted((x(43), x(48))), 45.9, 48.4, 0, 8, np.array((0.80, 0.80, 0.78)), "xXzZY")


def back():
    """The low rear block along the Calle de los Reyes and the floors of the courts."""
    P = [(-52.15, -3.8), (-52.17, -17.25), (-47.06, -22.56), (46.05, -22.62), (51.6, -17.3), (51.72, -13.3)]
    top = 21.8
    N = [4, 2, 27, 2, 1]
    for (a, b), n in zip(zip(P, P[1:]), N):
        a, b = b, a
        if n == 4 or n == 1:
            pass
        shops(b, a, max(1, n)) if False else shops(*((a, b)), max(1, n))
        wallf(a, b, 7.7, top, [(8.6, 11.3)] + [(B0 + k * H - 1.0, B0 + k * H + 0.8) for k in range(1, 3)], n, 1.6, m=0.6)
    mould("sillares", P + [(41.2, -13.3), (41.2, 10.5), (-41.2, 10.5), (-41.2, -3.8)], [(0, top - 0.5), (0.45, top - 0.2), (0.45, top + 0.1), (-0.2, top + 0.1)], SL)
    up("suelo", [(x, top, z) for x, z in [(-52.1, -3.8), (-52.1, -17.25), (-47.06, -22.5), (46.0, -22.5), (51.5, -17.3), (51.6, -13.3), (41.2, -13.3), (41.2, 10.5), (-41.2, 10.5), (-41.2, -3.8)]], RF * 0.95)
    for x0, x1 in ((-22, -18), (15.5, 20), (33.5, 40)):
        bx("sillares", x0, x1, top, top + 3.0, -19, -15.5, SL, "xXzZY")


def portal():
    """The baroque portal: granite with white frames, on the axis of the front."""
    with at(0, XM, ZF):
        g = GR * 0.98
        bx("sillares", -6.0, 6.0, 7.7, 13.5, 0, 0.55, g, "xXZ"); bx("sillares", -6.4, 6.4, 13.4, 13.95, 0, 0.95, SL, "xXZyY")
        bx("sillares", -5.9, 5.9, 13.9, 17.3, 0, 0.55, g, "xXZ"); bx("sillares", -6.1, 6.1, 17.3, 17.7, 0, 0.85, SL, "xXZyY")
        bx("sillares", -5.9, 5.9, 17.7, 21.2, 0, 0.55, g, "xXZ"); bx("sillares", -6.1, 6.1, 21.2, 21.55, 0, 0.8, SL, "xXZyY")
        for y0, y1, k in ((8.1, 11.3, 0), (14.6, 16.5, 1), (18.3, 20.5, 2)):
            for u in (-3.55, 0, 3.55):
                rect("glass", u - 0.75, u + 0.75, y0, y1, GL, 0.6); rect("hierro", u - 0.04, u + 0.04, y0, y1, (0.75, 0.74, 0.71), 0.63)
                band("sillares", op(u, 1.5, y0, y1, 0), 0.3, SL, 0.75, True)
                if k == 0:
                    flat("sillares", [(u - 1.0, 11.75), (u + 1.0, 11.75), (u + 0.7, 12.2), (u, 12.6), (u - 0.7, 12.2)], SL, 0.7)
        for u in (-5.5, -1.8, 1.8, 5.5):
            for y0, y1 in ((7.8, 13.4), (13.95, 17.3), (17.7, 21.2)):
                bx("sillares", u - 0.32, u + 0.32, y0, y1, 0.5, 0.85, GR * 1.06, "xXZ")
            bx("sillares", u - 0.4, u + 0.4, 6.2, 7.7, 0, 1.0, SL, "xXZy")
        for q in (-1, 1):                                       # broken pediments and scrolls
            flat("sillares", [(q * 6.0, 21.55), (q * 6.0, 22.6), (q * 4.6, 22.1), (q * 3.0, 22.4), (q * 3.0, 21.55)][::q], SL, 0.7); slab("sillares", [(q * 2.9, 21.55), (q * 2.6, 23.0), (q * 1.4, 23.7), (q * 1.1, 21.55)][::q], 0, 0.6, g)
            ball("marmol", q * 3.55, 21.95, 0.7, 0.4, SL, 6); ball("marmol", q * 5.8, 14.4, 0.7, 0.45, SL, 6)
        slab("sillares", [(-1.2, 21.55), (1.2, 21.55), (1.0, 25.0), (0, 26.0), (-1.0, 25.0)], 0, 0.75, SL); slab("glass", [(0.4 * math.cos(t), 24.0 + 0.7 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)[:-1]], 0.7, 0.8, GL)
        ball("marmol", 0, 22.3, 0.8, 0.6, SL, 8, (1, 1.15, 0.6)); ball("marmol", 0, 26.3, 0.4, 0.3, SL, 6)
        bx("lead", -6.2, 6.2, 4.7, 4.95, 0, 2.6, (0.35, 0.35, 0.36), "xXZyY")


with at(0, 0, 0, -1.5):
    main_front(); upper(); bodies(); wings(); back(); portal()
save("Q649426", look={"suelo": {"roughness": 0.95}})
