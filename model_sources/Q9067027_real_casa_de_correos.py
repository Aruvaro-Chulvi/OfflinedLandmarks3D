"""
Real Casa de Correos (Q9067027), Puerta del Sol, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Jacques (Jaime) Marquet (died 1782), 1766–1768, after the first project of Ventura Rodríguez (died 1785). The
clock tower with the clock of José Rodríguez Losada (died 1870) was inaugurated on 19 November 1866. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 4098953: outline 69.8 × 50.3 m with corner pavilions and central body, courtyard area 41.1 × 21.7 m
  under a glass roof of ten hipped strips (1996–1998), attic of the central body 13.1 × 8.3 m, clock tower 5.1 × 5.1 m.
- Heights: the cameras of «Fachada de la Casa de Correos en la Puerta del Sol de Madrid.jpg» and «115 Real Casa de Correos,
  Puerta del Sol 7 (Madrid)….jpg» solved together from the plan (34 points, 4 px of error): door arch 5.8 m, long balcony
  8.0 m, main cornice 15.0 m, parapet 16.6 m, pediment 18.1 m, attic 21.2 m, cornice of the clock tower 28.3 m, dome of the
  lantern 36.1 m, vane 38.2 m.
- Bays: main façade 1 + 5 + 3 + 5 + 1, side façades 1 + 8 + 1, rear façade 1 + 13 + 1 («Casa Correos - Trasera.jpg»: the middle
  of the rear is rendered in orange instead of brick panels).
Not modelled: the two courtyards under the glass, interiors.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade (Puerta del Sol) faces +Z, +X points to 263.1° (west), origin on the ground
at the centroid of the OSM outline; y = 0 is the pavement in front of the main door.

    python model_sources/Q9067027_real_casa_de_correos.py   -> models/Q9067027/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, band, bar, bx, curve, disc, flat, lat, limb, mould, op, pediment, person, prism,  # noqa: E402
                     recess, rect, ring, save, side, slab, strip, up, wall)

S = np.array((0.93, 0.91, 0.865))         # Colmenar limestone
SL = S * 1.03
GR = np.array((0.74, 0.73, 0.70))         # granite plinth
BK = np.array((0.74, 0.49, 0.39))         # brick panels
OR = np.array((0.86, 0.62, 0.48))         # the orange render of the rear
TI = np.array((0.74, 0.58, 0.49))
GL = (0.29, 0.35, 0.36)
RG = (0.58, 0.66, 0.70)
IRON = (0.16, 0.16, 0.17)
ZINC = np.array((0.36, 0.38, 0.40))
GOLD = (0.86, 0.70, 0.30)
M = (0.95, 0.94, 0.90)
FND = -5.0
XP, ZP, XPV, ZPV, XC, ZC, ZW = 34.88, 25.15, 26.5, 16.72, 6.53, 25.15, 24.85
XW, RC = 34.58, 1.1
COR, PAR = 15.0, 16.6

FLOORS = ((0.85, 3.65, 1.25), (4.95, 6.65, 1.2), (8.25, 12.2, 1.25))
CUTS = (FND, 4.3, 7.75, 14.0)


def joinery(o, d, bars, w=0.0):
    u, wd, y0, ap, _ = recess("sillares", o, d, S * 0.95, GL, w, 1.0, True, "glass")
    for i in range(1, bars[0]):
        x = u - wd / 2 + wd * i / bars[0]
        rect("hierro", x - 0.035, x + 0.035, y0, ap, (0.8, 0.8, 0.77) if bars[2] else IRON, w - d + 0.04)
    for t in bars[1]:
        rect("hierro", u - wd / 2, u + wd / 2, y0 + t * (ap - y0) - 0.035, y0 + t * (ap - y0) + 0.035, (0.8, 0.8, 0.77) if bars[2] else IRON, w - d + 0.05)


def rail(u0, u1, y, w, h=1.0, step=0.28):
    for t in (0.06, h):
        bx("hierro", u0, u1, y + t - 0.03, y + t + 0.03, w - 0.05, w, IRON, "zZY")
    n = max(2, int((u1 - u0) / step))
    for i in range(n + 1):
        x = u0 + (u1 - u0) * i / n
        rect("hierro", x - 0.02, x + 0.02, y, y + h, IRON, w - 0.02)


def balcony(u, y, hw, d, h=1.0):
    bx("sillares", u - hw, u + hw, y - 0.18, y, 0, d, SL, "xXZYy")
    rail(u - hw + 0.05, u + hw - 0.05, y, d - 0.05, h)
    for q in (-1, 1):
        x = u + q * (hw - 0.05)
        add("hierro", [(x, y, 0), (x, y, d - 0.05), (x, y + 0.08, d - 0.05), (x, y + 0.08, 0)], IRON, (q, 0, 0)); add("hierro", [(x, y + h - 0.08, 0), (x, y + h - 0.08, d - 0.05), (x, y + h, d - 0.05), (x, y + h, 0)], IRON, (q, 0, 0))


def garland(u, y):
    p = [(u + 0.62 * math.cos(t), y - 0.3 * math.sin(t)) for t in np.linspace(0, math.pi, 6)]
    for a, b in zip(p, p[1:]):
        limb("marmol", (a[0], a[1], 0.05), (b[0], b[1], 0.05), 0.1, 0.1, M, 4)
    for q in (-1, 1):
        limb("marmol", (u + q * 0.64, y + 0.12, 0.05), (u + q * 0.66, y - 0.6, 0.05), 0.1, 0.06, M, 4)


def windows(U, mat, c, stone):
    """The three floors of windows on the axes U, with their frames, bars and balconies."""
    for u in U:
        for k, (y0, y1, w) in enumerate(FLOORS):
            o = op(u, w, y0, y1, 0)
            joinery(o, 0.3, (4, (0.33, 0.66), False) if k == 0 else (2, (0.72,) if k == 2 else (), True))
            band("sillares", o, 0.26, SL, 0.06, True)
            if k == 1:
                balcony(u, y0 - 0.02, 0.95, 0.42, 0.85)
            if k == 2:
                balcony(u, y0 - 0.02, 1.0, 0.5, 1.0)
        if stone:
            garland(u, 13.35)


def openings(U, k):
    y0, y1, w = FLOORS[k]
    return [op(u, w, y0, y1, 0) for u in U]


def front(a, b, U, kind="brick"):
    """A stretch of façade from a to b with windows on the axes U: brick (panels), stone (pavilions) or orange (rear)."""
    L = math.dist(a, b)
    mat, c = ("plaster", OR) if kind == "orange" else ("sillares", S)
    with side(a, b):
        for k in range(3):
            wall(mat, -L / 2, L / 2, CUTS[k], CUTS[k + 1], c, 0, openings(U, k))
        rect("sillares", -L / 2, L / 2, 14.0, COR, S)
        windows(U, mat, c, kind == "stone")
        if kind == "brick":
            E = [-L / 2 - 0.55] + list(U) + [L / 2 + 0.55]
            for p, q in zip(E, E[1:]):
                x0, x1 = p + 1.13, q - 1.13
                if x1 - x0 < 0.25:
                    continue
                for y0, y1 in ((0.9, 4.0), (4.75, 7.2), (8.55, 13.85)):
                    rect("ladrillo", x0, x1, y0, y1, BK, 0.03)
            for u in U:
                rect("ladrillo", u - 0.92, u + 0.92, 13.05, 13.85, BK, 0.03)


def outline():
    P = []
    for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        A = [(XP * 1.0, sz * ZPV)] + [(XP, sz * (ZP - 1.7)), (XP - 0.35, sz * (ZP - 1.7))] + [(XP - 0.35 - RC + RC * math.cos(t), sz * (ZP - 0.35 - RC + RC * math.sin(t))) for t in np.linspace(0.12, math.pi / 2 - 0.12, 4)] + [(XP - 1.7, sz * (ZP - 0.35)), (XP - 1.7, sz * ZP), (XPV, sz * ZP)]
        A = [(sx * x, z) for x, z in A]
        P.append(A if sx * sz > 0 else A[::-1])
    NE, SE, SW, NW = P                                          # (+x,+z), (+x,−z), (−x,−z), (−x,+z)
    R = NE + [(XPV, ZW), (XC, ZW), (XC, ZC), (-XC, ZC), (-XC, ZW), (-XPV, ZW)] + NW + [(-XW, ZPV), (-XW, -ZPV)] + SW + [(-XPV, -ZW), (XPV, -ZW)] + SE + [(XW, -ZPV), (XW, ZPV)]
    return R


R = outline()


def shell():
    for a, b in zip(R, R[1:] + R[:1]):                          # R runs anticlockwise seen from the plaza side up: reversed for side()
        a, b = b, a
        L = math.dist(a, b)
        if L < 1e-3:
            continue
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        fz, fx = abs(mid[1]) > ZW - 0.01 and L > 5, abs(mid[0]) > XW - 0.01 and L > 5
        if fz and abs(mid[0]) < 1:
            if mid[1] > 0:
                body(a, b)
            else:
                front(a, b, [(-6 + i) * 4.0 for i in range(13)], "orange")
        elif fz and abs(mid[0]) < 20:
            front(a, b, [(-2 + i) * 3.95 for i in range(5)])
        elif fx and abs(mid[1]) < 1:
            front(a, b, [(-3.5 + i) * 4.1 for i in range(8)])
        elif fz or fx:
            front(a, b, [0.0], "stone")
        else:
            with side(a, b):
                rect("sillares", -L / 2, L / 2, FND, COR, S)
    mould("sillares", R, [(0.0, FND), (0.1, FND), (0.1, 0.62), (0.0, 0.7)], GR)
    mould("sillares", R, [(0.0, 7.4), (0.12, 7.45), (0.2, 7.7), (0.2, 7.85), (0.0, 7.95)], SL)
    mould("sillares", R, [(0.0, 13.95), (0.08, 14.0), (0.08, 14.2), (0.3, 14.45), (0.75, 14.7), (0.8, COR), (0.0, COR + 0.08)], SL)
    mould("sillares", R, [(-0.1, COR), (-0.1, 16.4), (0.02, 16.42), (0.02, PAR), (-0.45, PAR), (-0.45, 15.5)], S)
    for a, b in zip(R, R[1:] + R[:1]):                          # brick panels of the parapet
        a, b = b, a
        L = math.dist(a, b)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if L < 15 or mid[1] < -20:
            continue
        with side(a, b):
            n = 5 if abs(mid[1]) > 20 else 8
            for i in range(n):
                u = (i - (n - 1) / 2) * (3.95 if n == 5 else 4.1)
                rect("ladrillo", u - 1.0, u + 1.0, 15.5, 16.15, BK, -0.07)


def body(a, b):
    L = math.dist(a, b)
    with side(a, b):
        d = op(0, 3.0, FND, 5.8, 1.5)
        g, m, p = [op(q * 4.05, 1.25, 0.7, 3.65, 0) for q in (-1, 1)], [], [op(u, 1.4, 8.2, 12.1, 0) for u in (-4.05, 0, 4.05)]
        wall("sillares", -L / 2, L / 2, FND, 7.75, S, 0, [g[0], d, g[1]], n=8); wall("sillares", -L / 2, L / 2, 7.75, 14.0, S, 0, p)
        rect("sillares", -L / 2, L / 2, 14.0, COR, S)
        recess("sillares", d, 0.8, S * 0.95, (0.24, 0.20, 0.18), 0, 1.0, True, "madera", n=8); bx("madera", -1.5, 1.5, 4.1, 4.3, -0.78, -0.6, (0.3, 0.25, 0.22), "Zy")
        strip("sillares", curve(3.0, 5.8, 1.5, 0, 8), curve(3.9, 6.25, 1.95, 0, 8), SL, 0.08)
        for k in range(1, 6):
            rect("madera", -1.5 + k * 0.5 - 0.03, -1.5 + k * 0.5 + 0.03, 0, 4.1, (0.15, 0.12, 0.1), -0.76)
        for o in g:
            joinery(o, 0.35, (4, (0.33, 0.66), False)); band("sillares", o, 0.25, SL, 0.05, True); rect("sillares", o[0] - 0.95, o[0] + 0.95, 4.6, 6.2, SL, 0.05)
        for o in p:
            joinery(o, 0.3, (2, (0.72,), True)); band("sillares", o, 0.28, SL, 0.07); garland(o[0], 13.35)
        for q in (-1, 1):                                       # giant pilaster strips
            for u in (2.05, 5.95):
                bx("sillares", *sorted((q * u - 0.45, q * u + 0.45)), 8.0, 14.0, 0, 0.07, SL, "xXZ")
        bx("sillares", -6.75, 6.75, 7.62, 8.0, 0, 1.35, SL, "xXZYy"); rail(-6.65, 6.65, 8.0, 1.28, 1.05, 0.24)
        for q in (-1, 1):
            add("hierro", [(q * 6.65, 9.0, 0), (q * 6.65, 9.0, 1.25), (q * 6.65, 9.06, 1.25), (q * 6.65, 9.06, 0)], IRON, (q, 0, 0))
            for u in (2.2, 5.75):                               # lion-head corbels
                slab("sillares", [(0, 0)], 0, 0, S) if False else bx("sillares", q * u - 0.42, q * u + 0.42, 6.9, 7.62, 0, 1.05, SL, "xXZy")
                bx("sillares", q * u - 0.36, q * u + 0.36, 5.4, 6.9, 0, 0.4, SL, "xXZy"); ball("marmol", q * u, 6.25, 0.5, 0.42, M, 7); ball("marmol", q * u, 6.1, 0.85, 0.2, M, 5)
        ball("marmol", 0, 6.95, 0.2, 0.45, M, 8, (0.85, 1.1, 0.8)); ring("marmol", 0, 6.95, 0.6, 0.8, M, 0.12, 10)
        for u, c in ((-0.95, ((0.78, 0.16, 0.16),) * 3), (0.35, ((0.78, 0.16, 0.16), (0.93, 0.78, 0.25), (0.78, 0.16, 0.16))), (1.6, ((0.20, 0.27, 0.55),) * 3)):
            limb("hierro", (u, 8.1, 1.15), (u, 12.9, 1.7), 0.035, 0.03, IRON, 4)
            for k in range(3):
                x0, x1 = u + 0.02 + k * 0.14, u + 0.16 + k * 0.14
                for s in (1, -1):
                    add("tela", [(x0, 9.4 + k * 0.1, 1.4 + 0.04 * (k % 2)), (x1, 9.3 + k * 0.1, 1.44 - 0.04 * (k % 2)), (x1, 12.0 - k * 0.15, 1.62), (x0, 12.2 - k * 0.15, 1.62)], c[k], (0, 0, s))
        with at(0, 0, -0.05):
            pediment("sillares", 7.3, COR, 18.1, SL, 0.95, 0.75, 11)
            slab("marmol", [(0.62 * math.cos(t), 16.2 + 0.85 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 11)[:-1]], 0.0, 0.3, M); lat("marmol", [(0.35, 0), (0.45, 0.3), (0.2, 0.5)], M, 8, 0, 0.2, 17.0)
            for q in (-1, 1):
                ball("marmol", q * 1.5, 15.75, 0.2, 0.5, M, 7, (1.4, 0.8, 0.7)); ball("marmol", q * 1.05, 16.15, 0.3, 0.33, M, 6)
                for t in (28, 50, 68):
                    r = math.radians(t)
                    limb("marmol", (q * 0.6, 15.6, 0.1), (q * (0.6 + 2.5 * math.sin(r)), 15.6 + 1.5 * math.cos(r), 0.1), 0.1, 0.16, M, 4)


def attic_tower():
    z0, z1 = 16.8, ZC - 0.12
    A = [(-XC, z0), (XC, z0), (XC, z1), (-XC, z1)]
    mould("sillares", A, [(0, COR + 0.05), (0, 19.0), (0.1, 19.05), (0.22, 19.3), (0.22, 19.45), (-0.12, 19.5), (-0.12, 20.95), (0.0, 21.0), (0.05, 21.24), (-0.6, 21.26), (-0.6, 20.6)], S, top=GR)
    for k, hw in ((0, XC), (1, (z1 - z0) / 2), (2, XC), (3, (z1 - z0) / 2)):
        with at(90 * k, XC * (k == 1) - XC * (k == 3), z1 if k == 0 else z0 if k == 2 else (z0 + z1) / 2):
            for q in (-1, 1):
                u, w = (q * 4.35, 1.25) if hw > 5 else (q * 2.1, 1.1)
                rect("ladrillo", u - w, u + w, 16.9 if k else 17.3, 18.5, BK, 0.03); rect("ladrillo", u - 0.75, u + 0.75, 19.95, 20.6, BK, -0.09)
    zc = z1 - 2.55
    T = [(-2.55, zc - 2.55), (2.55, zc - 2.55), (2.55, zc + 2.55), (-2.55, zc + 2.55)]
    mould("sillares", T, [(0.03, 19.3), (0.03, 22.6), (0.16, 22.75), (0.16, 22.95), (0, 23.05), (0, 27.25), (0.08, 27.3), (0.08, 27.6), (0.4, 28.0), (0.45, 28.27), (-0.3, 28.35)], S, top=ZINC)
    for k in range(4):
        with at(90 * k, 0, zc):
            w = 2.55
            rect("ladrillo", -0.75, 0.75, 20.75, 21.95, BK, w + 0.06); rect("ladrillo", -1.15, 1.15, 23.6, 26.75, BK, w + 0.03)
            for q in (-1, 1):
                bx("sillares", *sorted((q * 1.55, q * 2.5)), 23.05, 27.25, w, w + 0.07, SL, "xXZ")
            disc("hierro", 0, 25.15, 1.15, (0.86, 0.87, 0.83), w + 0.1, 24); ring("hierro", 0, 25.15, 1.08, 1.28, IRON, w + 0.14, 24); disc("hierro", 0, 25.15, 1.0, (0.42, 0.52, 0.50), w + 0.12, 24)
            for i in range(12):
                r = math.radians(30 * i)
                bar("hierro", (0.72 * math.sin(r), 25.15 + 0.72 * math.cos(r)), (0.95 * math.sin(r), 25.15 + 0.95 * math.cos(r)), 0.07, (0.95, 0.94, 0.88), w + 0.15)
            bar("hierro", (0, 25.15), (-0.5, 24.95), 0.09, (0.95, 0.94, 0.88), w + 0.17); bar("hierro", (0, 25.15), (-0.1, 25.95), 0.07, (0.95, 0.94, 0.88), w + 0.17)
            with at(0, 0, w):                                   # the small pediments
                flat("ladrillo", [(-1.7, 28.35), (1.7, 28.35), (0, 29.1)], BK, 0.1)
                for q in (-1, 1):
                    P = [(q * 2.9, 28.27), (0, 29.55), (0, 29.2), (q * 2.2, 28.27)]
                    slab("sillares", P, 0.0, 0.45, SL); up("sillares", [(q * 2.9, 28.28, 0.45), (0, 29.56, 0.45), (0, 29.56, -2.4), (q * 2.9, 28.28, -0.2)], S)
    # the iron lantern with the bells and the ball
    y0 = 28.6
    prism("hierro", 1.95, 1.95, y0, y0 + 0.35, IRON, 8, 0, zc)
    for k in range(8):
        a = math.radians(45 * k + 22.5)
        x, z = 1.85 * math.sin(a), zc + 1.85 * math.cos(a)
        limb("hierro", (x, y0, z), (x, 33.0, z), 0.09, 0.075, IRON, 6)
        b = math.radians(45 * k + 67.5)
        for y in (30.0, 29.3):
            limb("hierro", (x, y, z), (1.85 * math.sin(b), y, zc + 1.85 * math.cos(b)), 0.03, 0.03, IRON, 3)
    prism("lead", 1.95, 1.95, 32.8, 33.25, ZINC, 8, 0, zc, caps="tb"); prism("lead", 2.1, 2.1, 33.25, 33.4, ZINC, 8, 0, zc, caps="tb")
    lat("lead", [(2.15, 33.4), (2.1, 34.1), (1.85, 34.9), (1.4, 35.55), (0.75, 35.95), (0.0, 36.1)], ZINC, 16, 0, zc)
    ball("gilt", 0, 31.9, zc, 0.38, GOLD, 10); limb("hierro", (0, 28.6, zc), (0, 38.1, zc), 0.05, 0.03, IRON, 5); ball("hierro", 0, 36.35, zc, 0.22, IRON, 6)
    ring3 = [(0.32 * math.cos(t), 0.32 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)]
    for a, b in zip(ring3, ring3[1:]):
        limb("hierro", (a[0], 36.95, zc + a[1]), (b[0], 36.95, zc + b[1]), 0.025, 0.025, IRON, 3)
    for s in (1, -1):
        add("hierro", [(0.0, 37.45, zc), (0.42, 37.5, zc), (0.42, 37.8, zc), (0.0, 37.85, zc)], (0.5, 0.45, 0.3), (0, 0, s))
    for x, z in ((-1.6, 1.6), (1.95, 1.5), (-0.9, 1.75)):
        lat("bronce", [(0.42, 0), (0.33, 0.12), (0.26, 0.45), (0.2, 0.62), (0.0, 0.7)], (0.42, 0.44, 0.38), 10, x, zc + z, 29.4)
        limb("hierro", (x, 30.1, zc + z), (x * 0.6, 30.4, zc + z * 0.6), 0.04, 0.04, IRON, 4)


def roofs():
    q = lambda x, z: [(-x, -z), (x, -z), (x, z), (-x, z)]       # noqa: E731
    O, I = q(34.2, 24.5), q(26.6, 16.9)
    C = [(-20.43, -10.93), (20.63, -10.93), (20.63, 10.80), (-20.43, 10.80)]
    for k in range(4):
        j = (k + 1) % 4
        up("teja", [(O[k][0], 15.9, O[k][1]), (O[j][0], 15.9, O[j][1]), (I[j][0], 19.2, I[j][1]), (I[k][0], 19.2, I[k][1])], TI)
        up("teja", [(I[k][0], 19.2, I[k][1]), (I[j][0], 19.2, I[j][1]), (C[j][0], 17.3, C[j][1]), (C[k][0], 17.3, C[k][1])], TI * 1.05)
        a, b = C[k], C[j]
        n = (0 - (a[0] + b[0]), 0, 0 - (a[1] + b[1]))
        add("plaster", [(a[0], 16.4, a[1]), (b[0], 16.4, b[1]), (b[0], 17.35, b[1]), (a[0], 17.35, a[1])], S, n)
        limb("teja", (I[k][0], 19.22, I[k][1]), (I[j][0], 19.22, I[j][1]), 0.13, 0.13, TI * 0.92, 4)
        limb("teja", (O[k][0], 15.95, O[k][1]), (I[k][0], 19.22, I[k][1]), 0.13, 0.13, TI * 0.92, 4)
    x0, x1, z0, z1 = -20.43, 20.63, -10.93, 10.8
    w = (x1 - x0) / 10
    for i in range(10):
        a, b = x0 + i * w, x0 + (i + 1) * w
        m = (a + b) / 2
        T = [(m, 17.9, z0 + 1.9), (m, 17.9, z1 - 1.9)]
        up("glass", [(a, 16.8, z0), T[0], T[1], (a, 16.8, z1)], RG); up("glass", [(b, 16.8, z0), (b, 16.8, z1), T[1], T[0]], RG)
        up("glass", [(a, 16.8, z0), (b, 16.8, z0), T[0]], RG); up("glass", [(a, 16.8, z1), (b, 16.8, z1), T[1]], RG)
        for x in (a,) + ((x1,) if i == 9 else ()):
            bx("lead", x - 0.09, x + 0.09, 16.8, 16.9, z0, z1, (0.9, 0.9, 0.88), "xXY")
        limb("lead", T[0], T[1], 0.05, 0.05, (0.9, 0.9, 0.88), 3)
        for j in range(1, 8):
            z = z0 + 1.9 + j * (z1 - z0 - 3.8) / 8
            for x, s in ((a, 1), (b, -1)):
                limb("lead", (x, 16.83, z), (m, 17.93, z), 0.035, 0.035, (0.9, 0.9, 0.88), 3)
    for x, z, h in ((-5.5, -17.8, 19.9), (5.5, -18.5, 19.9), (28.0, -4.0, 20.0), (15.0, 18.0, 19.8), (-27.5, 5.0, 20.0)):
        bx("sillares", x - 0.5, x + 0.5, 17.5, h, z - 0.35, z + 0.35, S)


shell(); attic_tower(); roofs()
save("Q9067027", look={"lead": {"roughness": 0.6}})
