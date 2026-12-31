"""
Cuartel del Conde-Duque (Q5191859), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Pedro de Ribera (died 1742), 1717–c. 1730, barracks of the Royal Guardias de Corps; public domain.
Upper floors burnt in 1869; restored as a cultural centre (Julio Cano Lasso from 1969, Carlos de Riaño 2009–2011).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 73436 (outline and the three courtyards), 229 × 85–88 m; the main (east) front faces 116.7°.
- Heights: IGN surface model (eaves 15.4 m and ridges 18 m above the street at the portal, attic of the central body
  ~25 m) and the proportions of «Cuartel del Conde-Duque (Madrid) 05.jpg» (windows at 2.4, 7.3 and 11.4 m), «Madrid -
  Centro Cultural Conde-Duque 04.jpg» (central body) and «… 01.jpg» (portal). The earlier version was 1.5–3 m too tall.
- PNOA orthophoto: zinc and tile roofs, ramps of the main courtyard.
- The street falls from +2 m (north) to −4 m (south); the rear one lies at −3 to −11 m (IGN MDT05).

Axes (docs/MODEL_SPEC.md): +Y up, the main front faces +Z, +X points to 26.7° (north-north-east). Origin at the
centroid of the outline (in the central courtyard), y = 0 at the street in front of the portal.

    python model_sources/Q5191859_cuartel_del_conde_duque.py   -> models/Q5191859/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, bx, cols_for, disc, grid, lat, limb, mould, op, person, pilaster, recess, rect, ring, save, side, sides,  # noqa: E402
                     slab, strip, up, wall)

BR = np.array((0.74, 0.47, 0.40))          # red brick
CR = np.array((0.90, 0.85, 0.75))          # cream render
GR = np.array((0.81, 0.79, 0.76))          # granite
WS = np.array((0.86, 0.84, 0.79))          # artificial stone of the central body
ZN = np.array((0.62, 0.65, 0.67))
TL = np.array((0.78, 0.53, 0.41))
FR = np.array((0.24, 0.26, 0.26))          # metal frames
CG = (0.32, 0.38, 0.40)
FND = -14.0
PL, EV, RG = 2.4, 15.4, 18.0               # plinth, eaves, ridge
PX = 1.0
OUTER = [(-114.10, 42.64), (-112.40, -17.77), (-111.63, -44.94), (114.94, -40.41), (115.04, 42.43)]
COURTS = [[(-99.03, 27.94), (-98.85, -25.08), (-57.79, -25.13), (-57.51, 27.87)],
          [(-42.46, 27.82), (-42.65, -25.10), (44.59, -25.01), (45.13, 27.85)],
          [(100.37, 27.78), (59.89, 27.89), (59.86, -24.84), (100.27, -25.18)]]
RX, RF, RR = (-106.0, -50.1, 52.4, 107.7), 35.2, -34.2      # ridges
UP = [(7.3, 9.9), (11.4, 13.7)]
seed = [3]


def frame(u, w, y0, y1, w0=0.0, d=0.28):
    """A modern window: metal box in the wall, glass, one thin upright."""
    recess("hierro", op(u, w, y0, y1, 0), d, FR, CG, w0 + 0.04, 1.0, True, "glass")


def oculus(u, y=6.35):
    disc("hierro", u, y, 0.5, (0.17, 0.18, 0.18), 0.03, 10); ring("ladrillo", u, y, 0.48, 0.78, BR * 0.86, 0.07, 10)
    for a, b in ((0.88, 0), (-0.88, 0), (0, 0.88), (0, -0.88)):
        rect("ladrillo", u + a - 0.13, u + a + 0.13, y + b - 0.13, y + b + 0.13, BR * 0.86, 0.07)


def face(L, court, gaps=(), cream=None, basement=0.0):
    """A long front: plinth, low windows and oculi by turns, two rows of upper windows. gaps: [(u0, u1)] left out;
    cream: (u0, u1) where the top floor is rendered."""
    h = L / 2
    edge = sorted([-h, h] + [e for g in gaps for e in g])
    for a, b in zip(edge[::2], edge[1::2]):
        n = max(1, round((b - a - 2.5) / 4.35)); C = cols_for(a + 1.0, b - 1.0, n, 1.3)
        seed[0] += 1
        parts = [(a, b, BR, "ladrillo")]
        if cream:
            c0, c1 = max(a, cream[0]), min(b, cream[1])
            parts = [(a, c0, BR, "ladrillo"), (c0, c1, CR, "plaster"), (c1, b, BR, "ladrillo")]
        split = 10.75
        low = [(u, wd) for k, (u, wd) in enumerate(C) if k % 2 == 0]
        wall("ladrillo", a, b, PL if not court else 0.6, 7.0, BR, 0.0, [op(u, wd, PL + 0.05, 4.85, 0) for u, wd in low])
        for u, wd in low:
            frame(u, wd, PL + 0.05, 4.85)
        for u, _ in C[1::2]:
            oculus(u)
        grid("ladrillo", a, b, 7.0, split, [UP[0]], C, BR, 0.26, 0, CG, share=0.12, seed=seed[0], mull=False, reveal=FR)
        for p, q, c, m in parts:
            if q - p > 0.1:
                grid(m, p, q, split, EV, [UP[1]], [k for k in C if p < k[0] - 0.7 and k[0] + 0.7 < q], c, 0.26, 0, CG, share=0.12, seed=seed[0] + 50, mull=False, reveal=FR)
        for u, wd in C:                                      # flat arches of brick over the windows
            for y in ([UP[0][1]] if court else [UP[0][1], UP[1][1]]):
                rect("ladrillo", u - 0.85, u + 0.85, y + 0.02, y + 0.5, BR * 0.9, 0.025)
        if court:
            bx("sillares", a, b, -0.6, 0.6, 0, 0.05, GR * 0.97, "ZY")
        else:
            rect("sillares", a, b, FND, PL, GR, 0.0); bx("sillares", a, b, PL - 0.4, PL, 0, 0.06, GR * 1.04, "ZYy")
            m = int((b - a) / 8.7)
            for k in range(m):                               # rendered panels between the granite piers
                u = a + 2.0 + (k + 0.5) * (b - a - 4) / m
                rect("plaster", u - 3.4, u + 3.4, 0.4 - basement, PL - 0.45, np.array((0.80, 0.80, 0.78)), 0.02)
            if basement > 5:
                for u, _ in C[::2]:
                    recess("sillares", op(u, 0.9, -3.2, -2.0, 0), 0.0, GR, CG, 0.03, 1.0, True, "glass")


def quoin(L, left):
    """Toothed granite at a corner."""
    s = -1 if left else 1
    for k in range(18):
        y = PL + k * 0.71; w = 1.9 if k % 2 else 1.35
        a, b = sorted((s * L / 2, s * (L / 2 - w))); bx("sillares", a, b, y, y + 0.69, 0, 0.07, GR * (0.97 + 0.05 * (k % 3 == 0)), "xXZ")


def shell():
    for a, b, L in sides(OUTER):
        with side(a, b):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if m[1] > 40:                                    # Calle del Conde Duque
                g = PX - m[0]; face(L, False, [(g - 5.1, g + 5.1)]); quoin(L, True); quoin(L, False)
                for u in (-62.0, 33.0):                       # two more doors with granite frames
                    bx("sillares", u - 1.9, u + 1.9, -2.5, 5.0, 0, 0.12, GR * 1.03, "xXZY"); bx("madera", u - 1.15, u + 1.15, -2.5, 4.2, 0, 0.14, (0.52, 0.22, 0.20), "Z")
                for u in (-L / 2 + 26.6,):
                    for k in range(18):
                        w = 0.55 if k % 2 else 0.8; bx("sillares", u - w, u + w, PL + k * 0.71, PL + k * 0.71 + 0.69, 0, 0.05, GR * 1.04, "xXZ")
            elif m[1] < -35:
                face(L, False, basement=8.0); quoin(L, True); quoin(L, False)
            elif m[0] < 0 and L > 50:
                face(L, False, cream=(-L / 2, L / 2 - 12.0) if a[1] < b[1] else (-L / 2 + 12, L / 2), basement=4.0); quoin(L, a[1] > b[1])
            else:
                face(L, False, basement=3.0 if m[0] < 0 else 0.0); quoin(L, True); quoin(L, False)
    mould("ladrillo", OUTER, [(0.0, EV - 0.75), (0.12, EV - 0.72), (0.12, EV - 0.5), (0.26, EV - 0.48), (0.26, EV - 0.25), (0.42, EV - 0.22), (0.42, EV + 0.02)], BR * 0.92)
    for i, C in enumerate(COURTS):
        for a, b, L in sides(C):                             # seen from inside: the wall runs the other way
            with side(b, a):
                m = (a[1] + b[1]) / 2
                g = [(PX - 1.0 - 12.2, PX - 1.0 + 12.2)] if i == 1 and m < -20 else []
                face(L, True, [(u0, u1) for u0, u1 in g], cream=(-L / 2, L / 2))
                bx("lead", -L / 2, L / 2, EV - 0.32, EV - 0.02, 0, 0.55, FR * 1.3, "ZyY")
        up("empedrado", [(x, 0.0, z) for x, z in C], (0.74, 0.73, 0.70))
        x0, x1 = sorted((C[0][0], C[2][0])); z0, z1 = -25.0, 27.8
        for z in np.linspace(z0 + 10, z1 - 10, 3):
            up("suelo", [(x0 + 1, 0.05, z - 0.9), (x1 - 1, 0.05, z - 0.9), (x1 - 1, 0.05, z + 0.9), (x0 + 1, 0.05, z + 0.9)], (0.84, 0.83, 0.80))
        for x in np.linspace(x0, x1, 5 if i == 1 else 3)[1:-1]:
            up("suelo", [(x - 0.9, 0.09, z0 + 1), (x + 0.9, 0.09, z0 + 1), (x + 0.9, 0.09, z1 - 1), (x - 0.9, 0.09, z1 - 1)], (0.84, 0.83, 0.80))


def plane(mat, P, c, cell=0.0):
    a, b, d = (np.array(P[i], float) for i in (0, 1, 2))
    n = np.cross(b - a, d - a); n = n if n[1] > 0 else -n
    add(mat, P, c, n)


def roofs():
    e, r = EV, RG
    o = lambda p, k: (p[0] + (k if p[0] > 0 else -k), e, p[1] + (k if p[1] > 0 else -k))  # noqa: E731
    A, B, C, D_, E = (o(p, 0.55) if i != 1 else (p[0] - 0.55, e, p[1]) for i, p in enumerate(OUTER))
    f0, f1, k0, k1 = (RX[0], r, RF), (RX[3], r, RF), (RX[0], r, RR), (RX[3], r, RR)
    plane("lead", [A, E, f1, f0], ZN)
    m0, m1 = (B[0], e, B[2]), (RX[0], r, B[2])
    plane("lead", [A, m0, m1, f0], ZN * 0.97); plane("teja", [m0, C, k0, m1], TL)
    plane("teja", [C, D_, k1, k0], TL); plane("lead", [D_, E, f1, k1], ZN * 0.97)
    for i, Q in enumerate(COURTS):
        x0, x1 = sorted((Q[0][0], Q[2][0])); z0, z1 = -25.1, 27.86
        a, b, c, d = (x0 + 0.5, e, z0 + 0.5), (x1 - 0.5, e, z0 + 0.5), (x1 - 0.5, e, z1 - 0.5), (x0 + 0.5, e, z1 - 0.5)
        X0, X1 = RX[i], RX[i + 1]
        plane("lead", [d, c, (X1, r, RF), (X0, r, RF)], ZN); plane("teja", [a, b, (X1, r, RR), (X0, r, RR)], TL)
        plane("lead", [a, d, (X0, r, RF), (X0, r, RR)], ZN * 0.97); plane("lead", [b, c, (X1, r, RF), (X1, r, RR)], ZN * 1.02)
    # standing seams of the zinc
    def seam(p, q):
        limb("lead", (p[0], p[1] + 0.02, p[2]), (q[0], q[1] + 0.02, q[2]), 0.05, 0.05, ZN * 0.86, 3)
    for x in np.arange(-104, 107, 2.4):
        seam((x, e, 43.0), (x, r, RF))
    for i, Q in enumerate(COURTS):
        x0, x1 = sorted((Q[0][0], Q[2][0]))
        for x in np.arange(x0 + 1.5, x1 - 1, 2.4):
            seam((x, e, 27.4), (x, r, RF))
        for z in np.arange(-23.5, 27, 2.4):
            seam((x0 + 0.5, e, z), (RX[i], r, z)); seam((x1 - 0.5, e, z), (RX[i + 1], r, z))
    for z in np.arange(-15, 34, 2.4):
        seam((-113.4 - (z > 10) * 0.6, e, z), (RX[0], r, z))
    for z in np.arange(-32, 34, 2.4):
        seam((115.5, e, z), (RX[3], r, z))
    # skylights and plant on the ridges, dormers on the tiles, chimney drum
    dk = (0.30, 0.32, 0.34)
    y = lambda z: r - (abs(z - RF)) * (r - e) / 7.6  # noqa: E731
    for x in np.arange(-104, -4, 6.2):
        for z in (32.6, 34.0):
            bx("glass", x, x + 5.6, y(z) - 0.1, y(z) + 0.1, z - 0.25, z + 0.25, dk, "xXzZY")
    for x, zs in ((-50.1, (-27, -2, 8)), (52.4, (-18, -8))):
        for z in zs:
            bx("metal", x - 2.0, x + 2.0, r - 0.8, r + 0.35, z - 4, z + 4, ZN * 0.7)
            for k in range(6):
                bx("metal", x - 1.8, x + 1.8, r + 0.35, r + 0.5, z - 3.6 + k * 1.3, z - 3.0 + k * 1.3, ZN * 0.5)
    lat("plaster", [(3.4, 16.4), (3.4, 18.3), (0.0, 18.9)], CR * 0.98, 14, -50.1, -36.4, 0); lat("plaster", [(1.3, 18.5), (1.3, 19.9), (0.0, 20.3)], CR, 10, -50.1, -36.4, 0)
    for x in (-86, -70, -38, -26, -14, 18, 30, 42, 62, 85, 102):
        z = -41.0 + (x + 111) * 0.018; yy = r - (RR - z) * (r - e) / 9.6
        slab_ = [(x - 0.8, yy - 0.2), (x + 0.8, yy - 0.2), (x + 0.8, yy + 0.75), (x, yy + 1.15), (x - 0.8, yy + 0.75)]
        with at(180):
            slab("teja", [(-u, v) for u, v in slab_], -z - 1.8, -z + 1.0, TL * 0.95)
            rect("hierro", -x - 0.5, -x + 0.5, yy, yy + 0.7, dk, -z + 1.02)


# ── Ribera's portal ──────────────────────────────────────────────────────────
def leaf(u, y, w, s, a, r=0.16, L=0.5):
    limb("sillares", (u, y, w), (u + s * L * math.cos(a), y + L * math.sin(a), w + 0.15), r, 0.05, GR * 1.03, 4)


def portal():
    with at(0, PX, 42.53):
        g = GR * 1.02
        # the brick field behind, with the door
        o = op(0, 4.5, FND, 7.1, 0.0)
        wall("ladrillo", -5.1, 5.1, FND, EV, BR, 0.0, [o]); bx("sillares", -5.1, -4.75, FND, 9.3, 0, 0.35, GR, "xXZY"); bx("sillares", 4.75, 5.1, FND, 9.3, 0, 0.35, GR, "xXZY")
        recess("sillares", op(0, 4.5, -0.3, 7.1, 0), 1.1, GR * 0.9, (0.27, 0.21, 0.16), 0.4, 1.0, True, "madera")
        for q in (-1, 1):                                    # leaves with their studs
            for k in range(8):
                for j in range(2):
                    u = q * (0.55 + j * 1.0); bx("madera", u - 0.38, u + 0.38, 0.25 + k * 0.84, 0.92 + k * 0.84, -0.7, -0.6, np.array((0.36, 0.27, 0.2)), "xXZY")
            a, b = sorted((q * 2.25, q * 3.65)); c, d = sorted((q * 3.65, q * 4.75))
            bx("sillares", a, b, FND, 1.7, 0, 1.45, g * 0.97, "xXZY"); bx("sillares", c, d, FND, 1.7, 0, 0.95, g * 0.97, "xXZY")
            for k in range(10):                              # drums: smooth and "frosted" by turns
                y0, y1 = 1.7 + k * 0.63, 1.7 + (k + 1) * 0.63; f = 0.1 if k % 2 else 0.0
                bx("sillares", a - f, b + f, y0, y1, 0, 1.25 + f, g * (0.92 if k % 2 else 1.02), "xXZYy"); bx("sillares", c - f * (q < 0), d + f * (q > 0), y0, y1, 0, 0.5 + f, g * (0.92 if k % 2 else 1.0), "xXZYy")
                if k % 2:
                    for m in range(4):
                        ball("sillares", a + 0.2 + m * 0.33, (y0 + y1) / 2 + 0.1 * (-1) ** m, 1.36, 0.17, g * 0.95, 5, (1.1, 1, 0.6))
            u = q * 4.25                                     # hanging trophy with palms on the outer strip
            for k in range(8):
                for s in (-1, 1):
                    leaf(u, 2.4 + k * 0.72, 0.65, s, 0.75)
            ball("sillares", u, 4.4, 0.85, 0.52, g * 1.05, 9, (0.9, 1.25, 0.55)); ball("sillares", u, 5.35, 0.8, 0.26, g, 7); limb("sillares", (u - 0.3, 5.2, 0.8), (u + 0.25, 7.6, 0.8), 0.16, 0.1, g, 5); limb("sillares", (u + 0.3, 5.4, 0.8), (u - 0.25, 7.4, 0.85), 0.1, 0.16, g, 5)
            # capital, heads, figures with banners above
            for y0, y1, e in ((8.0, 8.3, 0.08), (8.3, 8.6, 0.22), (8.6, 8.95, 0.42)):
                bx("sillares", a - e, b + e, y0, y1, 0, 1.25 + e, g * 1.03, "xXZYy"); bx("sillares", c - e * (q < 0), d + e * (q > 0), y0, y1, 0, 0.55 + e, g * 1.03, "xXZYy")
            for x, y, z, r in ((2.95, 9.15, 0.95, 0.42), (3.6, 9.1, 0.8, 0.36), (4.3, 9.15, 0.5, 0.4), (2.5, 9.1, 0.8, 0.3)):
                ball("sillares", q * x, y, z, r, g, 7, (1.2, 0.8, 1))
            person("sillares", q * 3.3, 9.3, 0.75, 2.1, g * 1.05, q * 15, "stand", q)
            for x, h, t in ((3.0, 2.0, 0.25), (3.75, 2.3, 0.45), (3.95, 1.7, 0.1)):
                limb("sillares", (q * x, 9.2, 0.45), (q * (x - t), 9.2 + h, 0.6), 0.28, 0.1, g, 5)
            limb("sillares", (q * 2.4, 11.3, 0.35), (q * 2.0, 12.7, 0.4), 0.32, 0.12, g, 5); limb("sillares", (q * 2.2, 11.3, 0.4), (q * 2.6, 12.4, 0.45), 0.22, 0.08, g, 5)
            # corner pier of the upper body and raking cornice
            for k in range(8):
                y0 = 8.95 + k * 0.6; f = 0.07 if k % 2 else 0
                bx("sillares", c + (0.35 if q > 0 else -f), d + (f if q > 0 else -0.35), y0, y0 + 0.6, 0, 0.5 + f, g * (0.93 if k % 2 else 1.02), "xXZYy")
            P = [(q * 4.85, 13.6), (q * 1.2, 14.75), (q * 1.2, 15.05), (q * 4.85, 13.95)]
            slab("sillares", P if q > 0 else P[::-1], 0.0, 0.6, g, back=False); up("sillares", [(q * 4.85, 13.95, 0), (q * 1.2, 15.05, 0), (q * 1.2, 15.05, 0.6), (q * 4.85, 13.95, 0.6)], g)
            P = [(q * 3.9, 13.2), (q * 2.7, 13.45), (q * 1.9, 13.95), (q * 1.1, 13.95), (q * 1.1, 14.15), (q * 2.0, 14.15), (q * 2.85, 13.7), (q * 3.95, 13.42)]
            slab("sillares", P if q > 0 else P[::-1], 0.0, 0.35, g, back=False)
            # scrolled corners of the door
            ring("sillares", q * 1.9, 6.75, 0.12, 0.38, g * 1.04, 0.62, 10); ring("sillares", q * 2.1, 6.1, 0.06, 0.24, g * 1.04, 0.62, 8); bx("sillares", *sorted((q * 1.65, q * 2.25)), 6.3, 7.1, 0.0, 0.6, g, "xXZy")
        bx("sillares", -2.25, 2.25, 7.05, 8.5, 0, 0.75, g, "xXZYy")
        for k in range(-3, 4):                               # garlands and lion masks on the lintel
            ball("sillares", k * 0.62, 7.75 + 0.12 * abs(k), 0.9, 0.3, g * 1.04, 6, (1, 0.9, 0.7)); ball("sillares", k * 0.62 + 0.3, 7.35 + 0.1 * abs(k), 0.82, 0.18, g, 5)
        bx("sillares", -0.25, 0.25, 6.8, 7.9, 0.6, 1.1, g, "xXZy")
        # great shield on its ribbon, under the bent cornice
        slab("sillares", [(-2.2, 8.5), (2.2, 8.5), (2.2, 11.7), (-2.2, 11.7)], 0, 0.45, g * 0.98, back=False)
        S = [(1.55 * math.cos(t) * (1 + 0.15 * math.sin(t)), 10.0 + 1.35 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 19)[:-1]]
        slab("sillares", S, 0.45, 0.72, g * 1.05, back=False)
        T = [(1.6 * math.cos(t) * (1 + 0.15 * math.sin(t)), 10.0 + 1.4 * math.sin(t), 0.7) for t in np.linspace(math.pi, 2 * math.pi, 12)]
        for a, b in zip(T, T[1:]):
            limb("sillares", a, b, 0.17, 0.17, g, 5)
        for k in range(9):
            t = math.pi * (1 + k / 8); ball("sillares", 1.5 * math.cos(t), 11.3 + 0.75 * math.sin(t), 0.95, 0.24, g * 1.04, 6)
        for q in (-1, 1):
            ball("sillares", q * 1.65, 10.7, 0.85, 0.34, g, 7); limb("sillares", (q * 1.6, 10.4, 0.85), (q * 1.2, 9.3, 0.8), 0.24, 0.1, g, 5)
        for y0, y1, e in ((11.7, 11.95, 0.1), (11.95, 12.25, 0.35)):
            slab("sillares", [(-2.2 - e, y0 - 0.45), (0, y0), (2.2 + e, y0 - 0.45), (2.2 + e, y1 - 0.45), (0, y1), (-2.2 - e, y1 - 0.45)], 0, 0.9 + e, g * 1.02, back=False)
            for q in (-1, 1):
                up("sillares", [(0, y1, 0), (0, y1, 0.9 + e), (q * (2.2 + e), y1 - 0.45, 0.9 + e), (q * (2.2 + e), y1 - 0.45, 0)], g)
        ball("sillares", 0, 11.65, 1.1, 0.36, g * 1.05, 8, (0.85, 1.2, 0.8))
        # royal arms with collar and crown
        W = np.array((0.95, 0.93, 0.89))
        slab("marmol", [(-0.85, 14.1), (-0.85, 13.0), (-0.6, 12.45), (0, 12.2), (0.6, 12.45), (0.85, 13.0), (0.85, 14.1)][::-1], 0.3, 0.75, W, back=False)
        rect("marmol", -0.03, 0.03, 12.3, 14.0, W * 0.8, 0.77); rect("marmol", -0.8, 0.8, 13.15, 13.21, W * 0.8, 0.77); ball("marmol", 0, 13.18, 0.76, 0.2, W, 7, (1, 1.2, 0.4))
        for k in range(15):
            t = math.pi * (1 + (k - 2) / 10); ball("marmol", 1.2 * math.cos(t), 13.3 + 1.15 * math.sin(t), 0.6, 0.18, W, 5)
        lat("marmol", [(0.62, 0), (0.78, 0.15), (0.72, 0.35), (0.9, 0.7), (0.55, 0.95), (0.0, 1.0)], W, 10, 0, 0.45, 14.1)
        for q in (-1, 1):
            lat("sillares", [(0.42, FND + 13.5), (0.42, 0.75), (0.25, 1.05), (0.0, 1.12)], g, 9, q * 2.35, 1.75, 0)
        up("empedrado", [(-3.6, 0.03, -0.3), (3.6, 0.03, -0.3), (3.6, 0.03, 2.4), (-3.6, 0.03, 2.4)], (0.76, 0.75, 0.72))


# ── The central body of the main courtyard ───────────────────────────────────
def central():
    P0 = 1.3
    with at(0, PX, -25.05):
        d = 0.75
        ops = [op(0, 3.4, P0, 6.3, 0), op(0, 1.7, 8.2, 11.1, 0)] + [op(q * 8.7, 1.25, a, b, 0) for q in (-1, 1) for a, b in ((P0, 3.6), (5.3, 7.7), (9.2, 11.6))]
        wall("plaster", -12.2, 12.2, -0.6, 12.4, CR, d, ops); rect("sillares", -12.2, 12.2, 12.3, 16.0, WS * 0.98, d)
        for o in ops[1:]:
            frame(o[0], o[1], o[2], o[3], d)
        recess("bronce", ops[0], 1.2, (0.50, 0.42, 0.24), (0.14, 0.14, 0.13), d, 1.0, True); bx("bronce", 1.72, 1.8, P0, 6.3, d - 0.3, d + 1.4, (0.55, 0.46, 0.26))
        bx("hierro", -0.95, 0.95, 8.1, 11.2, d, d + 0.75, FR, "xXYy"); rect("glass", -0.85, 0.85, 8.2, 11.1, CG, d + 0.6)
        for q in (-1, 1):
            with at(90 * q, q * 12.2, d / 2):
                rect("sillares", -d / 2, d / 2, -0.6, 16.0, WS)
            for u0, u1, dd in ((10.4, 12.3, 0.6), (4.1, 5.7, 0.95), (6.0, 7.6, 0.75)):
                a, b = sorted((q * u0, q * u1)); w = d + dd
                bx("sillares", a, b, -0.6, 11.4, d, w, WS, "xXZ"); bx("arenisca", a - 0.12, b + 0.12, P0 - 1.9, P0 + 0.75, d, w + 0.12, WS * 1.05, "xXZY")
                for y0, y1, e in ((11.35, 11.6, 0.08), (11.75, 12.1, 0.2)):
                    bx("arenisca", a - e, b + e, y0, y1, d, w + e, WS * 1.09, "xXZYy")
                bx("sillares", a, b, 12.1, 12.75, d, w, WS, "xXZ"); bx("arenisca", a - 0.12, b + 0.12, 12.75, 13.0, d, w + 0.12, WS * 1.09, "xXZYy"); bx("arenisca", a - 0.4, b + 0.4, 13.4, 13.8, d, w + 0.4, WS * 1.05, "xXZYy")
                bx("sillares", a, b, 13.0, 15.1, d, w - 0.1, WS, "xXZY"); bx("arenisca", a - 0.1, b + 0.1, 15.1, 15.45, d, w, WS * 1.07, "xXZYy")
        bx("arenisca", -12.35, 12.35, 12.75, 13.0, d, d + 0.2, WS * 1.09, "xXZYy"); bx("arenisca", -12.6, 12.6, 13.4, 13.75, d - 0.3, d + 0.55, WS * 1.05, "xXZYy")
        up("lead", [(-12.6, 13.77, d - 0.3), (12.6, 13.77, d - 0.3), (12.6, 13.77, d + 0.55), (-12.6, 13.77, d + 0.55)], ZN)
        bx("sillares", -12.2, 12.2, 13.7, 15.4, -1.2, d, WS * 0.98, "xXzZY")
        # attic with the arms between paired pilasters
        A = 7.7
        bx("sillares", -A, A, 15.3, 23.0, -3.4, d - 0.05, WS, "xXzZY")
        bx("plaster", -3.7, 3.7, 15.95, 21.75, d - 0.05, d + 0.12, CR, "xXZYy"); rect("plaster", -3.45, 3.45, 16.2, 21.5, CR * 1.03, d + 0.13)
        arms(0, 18.8, d + 0.15)
        for ang, zf, us in ((0, d, (4.85, 6.85)), (90, A, (1.5,)), (-90, A, (-1.5,))):
            with at(ang):
                for u in ([q * v for q in (-1, 1) for v in us] if ang == 0 else us):
                    e = 0.8 if ang == 0 else 0.85; w = zf + (0.55 if abs(u) < 6 and ang == 0 else 0.35)
                    bx("sillares", u - e, u + e, 15.4, 20.7, zf - 0.1, w, WS, "xXZ"); bx("arenisca", u - e - 0.1, u + e + 0.1, 15.4, 15.75, zf - 0.1, w + 0.1, WS * 1.08, "xXZYy")
                    bx("arenisca", u - e - 0.15, u + e + 0.15, 20.7, 21.1, zf - 0.1, w + 0.15, WS * 1.09, "xXZYy"); bx("sillares", u - e, u + e, 21.1, 22.6, zf - 0.1, w, WS, "xXZ")
        R = [(-A - 0.1, -3.4), (A + 0.1, -3.4), (A + 0.1, d + 0.4), (-A - 0.1, d + 0.4)]
        mould("arenisca", R, [(-0.3, 22.55), (0.1, 22.6), (0.18, 22.9), (0.5, 23.15), (0.95, 23.5), (0.98, 23.85), (-0.2, 23.9)], WS * 1.05, top=WS * 0.95)
        bx("sillares", -A, A, 23.85, 25.0, d - 0.3, d + 0.2, WS * 1.02)
        for q in (-1, 1):
            for x, z, h in ((4.9, d - 0.05, 0), (6.7, d + 0.1, 0.35), (7.2, d - 1.7, 0)):
                x *= q; bx("sillares", x - 0.7, x + 0.7, 23.85, 25.25, z - 0.7, z + 0.7, WS)
                lat("arenisca", [(0.55, 0), (0.55, 0.15), (0.38, 0.3), (0.52, 1.0), (0.78, 1.15), (0.78, 1.35), (0.4, 1.55), (0.15, 2.3), (0.15, 2.5), (0.0, 2.55)], WS * 1.07, 9, x, z, 25.2 + h * 0.5)
            # concave shoulder and urn
            C = [(q * (7.7 + 3.2 * (1 - math.cos(t))), 15.4 + 4.6 * (1 - math.sin(t))) for t in np.linspace(0, math.pi / 2, 9)]
            P = [(q * 7.6, 15.3)] + C[::-1] + [] if q > 0 else [(q * 7.6, 15.3)] + C[::-1]
            P = [(q * 7.6, 15.35), (q * 11.0, 15.35)] + C[::-1][0:]
            slab("plaster", P if q > 0 else P[::-1], -0.5, d - 0.05, CR)
            for a, b in zip(C, C[1:]):
                n = (q * (a[1] - b[1]) + 1e-6, abs(b[0] - a[0]) + 1e-6, 0); add("lead", [(a[0], a[1], -0.7), (b[0], b[1], -0.7), (b[0], b[1], d + 0.1), (a[0], a[1], d + 0.1)], ZN, n)
            u = q * 11.35; bx("arenisca", u - 0.75, u + 0.75, 15.45, 15.7, d - 0.6, d + 0.75, WS * 1.05)
            lat("arenisca", [(0.55, 0), (0.55, 0.2), (0.3, 0.35), (0.3, 0.6), (0.9, 1.05), (0.98, 1.6), (0.75, 1.85), (0.75, 2.05), (0.3, 2.1)], WS * 1.07, 12, u, d + 0.05, 15.7)
            for v, w in ((-0.3, -0.2), (0.3, -0.2), (0, 0.32), (0, 0)):
                ball("arenisca", u + v, 17.95 + (0.35 if v == w == 0 else 0), d + 0.05 + w, 0.32, WS * 1.07, 7)
        # the block behind, and its glass lift
        bx("plaster", -4.4, 5.1, 15.0, 24.3, -14.4, -3.4, CR, "xXzY"); bx("arenisca", -4.5, 5.2, 24.3, 24.6, -14.5, -3.4, WS); recess("plaster", op(0, 0.1, 20, 20.1, 0), 0.01, CR, CG, -3.0)
        for q, x in ((1, 5.1), (-1, -4.4)):
            with at(90 * q, x, -7.0):
                rect("glass", -0.7, 0.7, 17.5, 21.0, CG, 0.03)
        bx("glass", -4.6, 3.2, -9.5, 25.4, -20.0, -14.4, (0.58, 0.68, 0.69))
        for x in (-4.6, -2.0, 0.6, 3.2):
            bx("steel", x - 0.08, x + 0.08, -9.5, 25.6, -20.1, -19.9, ZN); bx("steel", x - 0.08, x + 0.08, 14.0, 25.6, -14.5, -14.3, ZN)
        for y in np.arange(-6, 26, 3.5):
            bx("steel", -4.7, 3.3, y, y + 0.12, -20.1, -14.3, ZN, "xXzZ")
        # podium, steps, bollards with balls, ramps
        top, st = 4.2, 0.36
        bx("sillares", -13.5, 13.5, -0.6, P0, d - 0.1, top, GR, "xXZY")
        for k in range(8):
            bx("sillares", -5.2, 5.2, -0.6, P0 - 0.16 * k, top + k * st, top + (k + 1) * st, GR * (1.04 if k % 2 else 0.98), "xXZY")
        for q in (-1, 1):
            for z in (top + 0.2, top + 2.6):
                u = q * 5.75; bx("sillares", u - 0.5, u + 0.5, -0.6, 3.0, z - 0.5, z + 0.5, GR); lat("sillares", [(0.45, 3.0), (0.2, 3.25), (0.2, 3.4)], GR, 8, u, z, 0); ball("sillares", u, 3.8, z, 0.52, GR * 1.02, 10)
            for z, x0, x1, y0, y1 in ((top + 0.25, 6.3, 23.5, 2.2, 0.75), (top + 2.7, 6.3, 25.0, 1.6, 1.0)):
                P = [(q * x0, -0.6), (q * x1, -0.6), (q * x1, y1), (q * x0, y0)]
                slab("sillares", P if q > 0 else P[::-1], z - 0.22, z + 0.22, GR); up("sillares", [(q * x0, y0, z - 0.22), (q * x1, y1, z - 0.22), (q * x1, y1, z + 0.22), (q * x0, y0, z + 0.22)], GR * 1.03)
            up("suelo", [(q * 6.3, P0, top + 0.45), (q * 23.5, 0.06, top + 0.45), (q * 23.5, 0.06, top + 2.5), (q * 6.3, P0, top + 2.5)], GR)


def arms(u, y, w):
    """The painted royal arms with the golden collar."""
    au = np.array((0.80, 0.66, 0.33))
    T = np.linspace(0, 2 * math.pi, 17)
    for a, b in zip(T, T[1:]):
        limb("gilt", (u + 1.75 * math.sin(a), y - 0.15 - 2.0 * math.cos(a), w), (u + 1.75 * math.sin(b), y - 0.15 - 2.0 * math.cos(b), w), 0.17, 0.17, au, 4)
    slab("marmol", [(u - 1.05, y + 1.0), (u - 1.05, y - 0.5), (u - 0.7, y - 1.15), (u, y - 1.4), (u + 0.7, y - 1.15), (u + 1.05, y - 0.5), (u + 1.05, y + 1.0)], w - 0.05, w + 0.12, (0.90, 0.87, 0.80), back=False)
    for x0, x1, y0, y1, c in ((-0.95, -0.05, 0.1, 0.9, (0.66, 0.24, 0.22)), (0.05, 0.95, 0.1, 0.9, (0.80, 0.64, 0.30)), (-0.95, -0.05, -0.75, 0.0, (0.34, 0.45, 0.62)), (0.05, 0.7, -0.75, 0.0, (0.66, 0.24, 0.22))):
        rect("marmol", u + x0, u + x1, y + y0, y + y1, c, w + 0.14)
    lat("gilt", [(0.85, 0), (0.95, 0.15), (0.85, 0.3), (1.0, 0.65), (0.5, 1.0), (0.0, 1.1)], au, 10, u, w + 0.02, y + 1.05)


shell(); roofs(); portal(); central()
save("Q5191859", footprint=None)
