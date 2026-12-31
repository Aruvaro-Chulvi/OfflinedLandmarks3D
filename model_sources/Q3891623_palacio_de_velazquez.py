"""
Palacio de Velázquez (Q3891623), Parque del Buen Retiro, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Ricardo Velázquez Bosco (1843–1923), 1881–1883, for the Exposición Nacional de Minería of 1883;
two-tone brick, glazed ceramics by Daniel Zuloaga, iron and glass roofs. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 23595002: outline, 76.2 × 40.2 m; the south portico faces 164.8° (+Z), the north one is recessed
  between two low wings behind a forecourt with balustrades.
- PNOA orthophoto (IGN): vault over the central hall, three barrel vaults with glazed strips on each wing, four
  pavilions with metal cloister vaults, flat terraces with skylights along the north.
- Heights scaled on the frontal photo «053 Palacio de Velázquez … façana nord.jpg» by the width of the portico and
  checked with the IGN surface model (±0.4 m): floor 1.7 m above the south path, portico cornice 12.2 m, attic 12.9 m,
  ridge of the glass vault 18.0 m, pavilion cornice 11.3 m and domes ~15 m, wings 8.7 m, north wings 8.0 m.

Axes (docs/MODEL_SPEC.md): +Y up, the south portico faces +Z, +X points to 74.8° (east-north-east), origin on
the ground at the centroid of the outline.

    python model_sources/Q3891623_palacio_de_velazquez.py   -> models/Q3891623/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, balustrade, ball, band, bar, bx, column, curve, deck, disc, flat, lat, limb, mould, op, person, recess, rect, ring, save, side,  # noqa: E402
                     sides, strip, up, wall)

RED = np.array((0.76, 0.47, 0.39))         # red brick
BUF = np.array((0.88, 0.78, 0.66))         # buff brick
STO = np.array((0.88, 0.79, 0.69))         # terracotta-coloured artificial stone
BAS = np.array((0.85, 0.80, 0.72))         # plinth
WH = np.array((0.95, 0.93, 0.89))
T1, T2, T3 = np.array((0.36, 0.47, 0.70)), np.array((0.84, 0.88, 0.88)), np.array((0.50, 0.70, 0.70))   # tiles: blue, white, turquoise
ZN = np.array((0.62, 0.65, 0.67))          # zinc
GL = (0.52, 0.68, 0.71)
DK = (0.16, 0.23, 0.21)                    # dark green joinery
FND = -3.0
F = 1.7                                    # floor
XW, XP = 28.6, 38.05                       # start and end of the pavilions


def stripes(u0, u1, ys, w, gaps=(), c=None):
    """Thin bands of buff brick, broken at the openings (u, half width, top)."""
    for y in ys:
        e = [u0]
        for u, h, top in sorted(gaps):
            if y < top:
                e += [u - h, u + h]
        e.append(u1)
        for a, b in zip(e[::2], e[1::2]):
            if b - a > 0.05:
                rect("ladrillo", a, b, y, y + 0.2, BUF if c is None else c, w + 0.03)


def tiles(u0, u1, y0, y1, w, n=None):
    """A frieze of blue scrolls on white, between two turquoise lines."""
    rect("taracea", u0, u1, y0, y1, T2, w)
    h = y1 - y0; n = n or max(2, int((u1 - u0) / (h * 1.7))); d = (u1 - u0) / n
    for k in range(n):
        u = u0 + (k + 0.5) * d; s = 1 if k % 2 else -1
        strip("taracea", [(u - d * 0.45, y0 + h * (0.5 - 0.3 * s)), (u, y0 + h * (0.5 + 0.12 * s)), (u + d * 0.45, y0 + h * (0.5 + 0.3 * s))],
              [(u - d * 0.45, y0 + h * (0.5 - 0.05 * s) + h * 0.06), (u, y0 + h * (0.5 + 0.12 * s) + h * 0.27), (u + d * 0.45, y0 + h * (0.5 + 0.05 * s) + h * 0.15)], T1, w + 0.02)


def crown(ring, y0, top, gaps=False):
    """The rich entablature: string, tile frieze, modillions with tiles between, cornice and attic."""
    mould("arenisca", ring, [(0.0, y0), (0.1, y0 + 0.05), (0.14, y0 + 0.28), (0.04, y0 + 0.3)], STO)
    for a, b, L in sides(ring):
        with side(a, b):
            h = L / 2
            tiles(-h, h, y0 + 0.36, y0 + 0.72, 0.06)
            rect("taracea", -h, h, y0 + 0.82, y0 + 1.36, T1 * 1.15, 0.06)
            n = max(2, round(L / 0.78))
            for k in range(n + 1):
                u = -h + k * L / n
                bx("arenisca", u - 0.13, u + 0.13, y0 + 0.98, y0 + 1.4, 0.05, 0.62, STO * 1.03, "xXZy"); bx("arenisca", u - 0.1, u + 0.1, y0 + 0.72, y0 + 0.98, 0.05, 0.3, STO * 0.97, "xXZy")
                if k < n:
                    disc("taracea", u + L / n / 2, y0 + 1.09, 0.14, T2, 0.075, 6)
    mould("arenisca", ring, [(0.04, y0 + 0.7), (0.12, y0 + 0.74), (0.12, y0 + 0.82), (0.05, y0 + 0.84)], STO)
    mould("arenisca", ring, [(0.05, y0 + 1.38), (0.66, y0 + 1.4), (0.68, y0 + 1.55), (0.85, y0 + 1.72), (0.88, y0 + 1.86), (0.1, y0 + 1.95)], STO * 1.03)
    if top:
        mould("ladrillo", ring, [(0.02, y0 + 1.9), (0.02, top - 0.12)], BUF); mould("arenisca", ring, [(0.02, top - 0.12), (0.1, top - 0.1), (0.1, top), (-0.45, top + 0.02)], STO, top=BUF * 0.95)


def sash(u, w, y0, ap, r, w0, d=0.45):
    """A round-headed window: jambs, dark green frame, glass and its fan."""
    o = op(u, w, y0, ap, r)
    recess("ladrillo", o, d, BUF * 0.92, (0.30, 0.38, 0.36), w0, 1.0, True, "glass", n=5)
    z = w0 - d + 0.05; ys = ap - r
    band("madera", op(u, w - 0.2, y0, ap - 0.1, r - 0.1), 0.1, DK, z, n=5)
    bx("madera", u - w / 2, u + w / 2, ys - 0.14, ys + 0.1, z - 0.04, z + 0.08, DK, "yYZ"); rect("madera", u - 0.06, u + 0.06, y0, ys, DK, z + 0.02)
    for s in (-1, 1):
        rect("madera", u + s * w * 0.27 - 0.03, u + s * w * 0.27 + 0.03, y0, ys, DK, z + 0.01)


# ── Pavilions ────────────────────────────────────────────────────────────────
def pav_face(L, w=4.0):
    """One side of a pavilion, L long: great tiled arch round a window, between brick corners."""
    h, Y = L / 2, 9.35
    o = op(0, 2.1, F + 1.2, 7.1, 1.05)
    wall("ladrillo", -h, h, FND, Y, RED, 0.0, [o], n=5)
    sash(0, 2.1, F + 1.2, 7.1, 1.05, 0.0)
    stripes(-h, h, [F + 1.5 + 0.77 * k for k in range(8)], 0.0, [(0, w / 2 + 0.05, 20)])
    a = w / 2
    rect("ladrillo", -h, -a, F, F + 1.2, BUF, 0.03); rect("ladrillo", a, h, F, F + 1.2, BUF, 0.03)
    for q in (-1, 1):
        rect("ladrillo", *sorted((q * 1.05, q * a)), F + 0.1, 6.0, BUF, 0.05)
        bx("arenisca", *sorted((q * 1.0, q * (a + 0.06))), 5.85, 6.12, 0, 0.16, STO, "xXZYy")
    # tiles: panel up to the frieze, ring over the arch, buff voussoirs, mask
    wall("taracea", -a, a, 6.12, 9.3, T2, 0.05, [op(0, 2.1, 6.0, 7.1, 1.05)], n=5)
    for r0, r1, c, dw in ((1.05, 1.42, BUF * 1.02, 0.12), (1.42, 1.5, STO, 0.15), (1.5, 1.88, T1, 0.08), (1.88, 2.0, STO, 0.13)):
        strip("arenisca" if c is not T1 else "taracea", curve(2 * r0, 6.05 + r0, r0, 0, 5), curve(2 * r1, 6.05 + r1, r1, 0, 5), c, dw)
    for k in range(9):
        t = math.pi * (k + 0.5) / 9; disc("taracea", 1.69 * math.cos(t), 6.05 + 1.69 * math.sin(t), 0.12, T2, 0.1, 6)
    for q in (-1, 1):
        for x, y, r in ((1.65, 8.75, 0.33), (1.0, 8.75, 0.24), (1.78, 7.95, 0.2)):
            ring("taracea", q * x, y, r * 0.5, r, T1, 0.075, 8); disc("taracea", q * x, y, r * 0.35, (0.78, 0.60, 0.42), 0.08, 6)
        rect("taracea", *sorted((q * (a - 0.1), q * a)), 6.12, 9.3, T3, 0.08)
    rect("taracea", -a, a, 9.18, 9.3, T3, 0.08); disc("arenisca", 0, 8.72, 0.28, STO, 0.12, 10)
    ball("arenisca", 0, 7.75, 0.22, 0.27, STO, 7, (0.9, 1.3, 0.9))
    balustrade("arenisca", -1.05, 1.05, F + 0.3, 0.75, STO, 0.1, 0.8)


def cloister(x0, x1, z0, z1, y, h, c, n=6, k=0.42):
    """A metal cloister vault with a flat skylight on top."""
    R = []
    for i in range(n + 1):
        t = i / n * math.pi / 2; s = 1 - k * (1 - math.cos(t)) / 1.0 * 1.0; e = 1 - s
        dx, dz = (x1 - x0) / 2 * e * 1.45, (z1 - z0) / 2 * e * 1.45
        R.append(((x0 + dx, x1 - dx, z0 + dz, z1 - dz), y + h * math.sin(t)))
    for (A, ya), (B, yb) in zip(R, R[1:]):
        P = lambda q, v: [(q[0], v, q[2]), (q[1], v, q[2]), (q[1], v, q[3]), (q[0], v, q[3])]  # noqa: E731
        a, b = P(A, ya), P(B, yb)
        for i, nn in enumerate(((0, 0.4, -1), (1, 0.4, 0), (0, 0.4, 1), (-1, 0.4, 0))):
            add("lead", [a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]], c, nn)
    B, yb = R[-1]
    up("lead", [(B[0], yb, B[2]), (B[1], yb, B[2]), (B[1], yb, B[3]), (B[0], yb, B[3])], c)
    # standing seams
    for q in range(-3, 4):
        for sgn in (-1, 1):
            for (A, ya), (Bb, yb2) in zip(R, R[1:]):
                xm = (x0 + x1) / 2 + q * (x1 - x0) * 0.115; zm = (z0 + z1) / 2 + q * (z1 - z0) * 0.115
                if A[0] < xm < A[1] and Bb[0] < xm < Bb[1]:
                    limb("lead", (xm, ya, A[2] if sgn < 0 else A[3]), (xm, yb2, Bb[2] if sgn < 0 else Bb[3]), 0.05, 0.05, c * 0.9, 3)
                if A[2] < zm < A[3] and Bb[2] < zm < Bb[3]:
                    limb("lead", (A[0] if sgn < 0 else A[1], ya, zm), (Bb[0] if sgn < 0 else Bb[1], yb2, zm), 0.05, 0.05, c * 0.9, 3)
    cx, cz = (B[0] + B[1]) / 2, (B[2] + B[3]) / 2
    x_, z_ = (B[1] - B[0]) / 2 * 0.8, (B[3] - B[2]) / 2 * 0.8
    bx("lead", cx - x_, cx + x_, yb, yb + 0.2, cz - z_, cz + z_, c * 0.9, "xXzZ")
    A = (cx, yb + 0.62, cz)
    V = [(cx - x_, yb + 0.2, cz - z_), (cx + x_, yb + 0.2, cz - z_), (cx + x_, yb + 0.2, cz + z_), (cx - x_, yb + 0.2, cz + z_)]
    for i, nn in enumerate(((0, 1, -1), (1, 1, 0), (0, 1, 1), (-1, 1, 0))):
        add("glass", [V[i], V[(i + 1) % 4], A], (0.70, 0.78, 0.78), nn)
    lat("lead", [(0.08, 0), (0.05, 0.5), (0.12, 0.6), (0.0, 0.9)], c, 5, B[0] + 0.3, cz, yb)


def pavilion(q, z0, z1):
    x0, x1 = sorted((q * XW, q * XP))
    R = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    for i, (a, b, L) in enumerate(sides(R)):
        with side(a, b):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            outer = abs(m[0]) > 37 or (m[1] > 17) or (m[1] < -10)
            if outer:
                pav_face(L)
            else:
                rect("ladrillo", -L / 2, L / 2, FND, 9.35, RED); stripes(-L / 2, L / 2, [F + 1.5 + 0.77 * k for k in range(9)], 0.0)
            bx("sillares", -L / 2 - 0.12, L / 2 + 0.12, FND, F, 0, 0.14, BAS, "Z"); bx("arenisca", -L / 2 - 0.2, L / 2 + 0.2, F, F + 0.22, 0, 0.2, STO, "xXZYy")
    crown(R, 9.3, 12.0)
    deck("lead", [(x0 + 0.4, z0 + 0.4), (x1 - 0.4, z0 + 0.4), (x1 - 0.4, z1 - 0.4), (x0 + 0.4, z1 - 0.4)], 11.4, ZN * 0.9)
    cloister(x0 + 0.75, x1 - 0.75, z0 + 0.75, z1 - 0.75, 11.4, 3.2, ZN)


# ── Porticoes ────────────────────────────────────────────────────────────────
def portico(X=10.1, xi=5.7, depth=2.4):
    """Three arches on Ionic columns between two brick pylons; w = 0 at the pylons. Drawn facing +w."""
    w = -0.55
    for q in (-1, 1):
        a, b = sorted((q * xi, q * X))
        rect("ladrillo", a, b, FND, 10.2, RED, 0.0)
        rect("ladrillo", a, b, F, F + 1.3, BUF, 0.03); stripes(a, b, [F + 1.65 + 0.77 * k for k in range(6)], 0.0)
        bx("arenisca", a, b, 7.35, 7.65, 0, 0.14, STO, "xXZYy")
        u = (a + b) / 2; bx("marmol", u - 1.2, u + 1.2, 8.35, 9.75, 0, 0.1, WH, "xXZYy"); rect("marmol", u - 1.05, u + 1.05, 8.48, 9.62, WH * 0.94, 0.105)
        for x, h, r in ((-0.5, 0.25, 0.22), (-0.1, 0.3, 0.26), (0.35, 0.42, 0.26), (0.45, 0.8, 0.13)):
            ball("marmol", u + x, 8.48 + h, 0.12, r, WH, 6, (1.2, 0.9, 0.45))
        bx("sillares", a, b, FND, F, 0, 0.14, BAS, "xXZ"); bx("arenisca", a - 0.05, b + 0.05, F, F + 0.22, 0, 0.2, STO, "xXZYy")
        with at(-90 * q, q * xi, w / 2):
            rect("ladrillo", w / 2 - 0.02, -w / 2 + 0.02, F, 10.2, RED * 0.95)
    ops = [op(k * 3.75, 3.1, F, 8.95, 1.55) for k in (-1, 0, 1)]
    wall("ladrillo", -xi, xi, 7.4, 10.2, BUF, w, [op(k * 3.75, 3.1, 7.4, 8.95, 1.55) for k in (-1, 0, 1)], n=6)
    for k, o in zip((-1, 0, 1), ops):
        u = k * 3.75
        recess("ladrillo", op(u, 3.1, 7.4, 8.95, 1.55), 0.75, BUF * 0.95, RED, w, 1.0, False, n=6)
        strip("arenisca", curve(3.1, 8.95, 1.55, u, 6), curve(3.72, 9.26, 1.86, u, 6), np.array((0.88, 0.70, 0.62)), w + 0.06)
        strip("arenisca", curve(3.72, 9.26, 1.86, u, 6), curve(3.9, 9.35, 1.95, u, 6), STO, w + 0.12)
        ball("arenisca", u, 9.2, w + 0.2, 0.26, STO, 7, (0.9, 1.4, 0.9)); bx("arenisca", u - 0.3, u + 0.3, 9.45, 9.75, w, w + 0.25, STO, "xXZYy")
        # the inner wall: ochre and red ceramics round a dark door
        z = w - depth
        i = op(u, 2.55, F, 7.95, 1.275)
        strip("taracea", curve(2.55, 7.95, 1.275, u, 6), curve(3.05, 8.2, 1.525, u, 6), np.array((0.80, 0.55, 0.36)), z + 0.03)
        for q in (-1, 1):
            rect("taracea", *sorted((u + q * 1.275, u + q * 1.525)), F, 6.675, np.array((0.80, 0.55, 0.36)), z + 0.03)
        recess("madera", i, 0.3, RED, DK, z, 1.0, True, n=6); rect("madera", u - 1.275, u + 1.275, 4.35, 4.55, np.array(DK) * 1.4, z - 0.2)
        for j in range(4):
            rect("madera", u - 1.05 + j * 0.55, u - 0.62 + j * 0.55, F + 0.4, 4.0, np.array(DK) * 1.25, z - 0.25)
    # tiles in the spandrels
    for k in (-1, 0, 1, 2):
        u = (k - 0.5) * 3.75; a = 0 if k == -1 else 1; b = 0 if k == 2 else 1
        P = [(u - 1.55 * a, 9.9), (u + 1.55 * b, 9.9)]
        lo = [(u + s * t, 7.45 + math.sqrt(max(0.0, 1.98 ** 2 - (1.875 - t) ** 2))) for s, on in ((-1, a), (1, b)) if on for t in ((1.55, 1.0, 0.5, 0.0) if s < 0 else (0.0, 0.5, 1.0, 1.55))]
        hi = [(x, 9.92) for x, _ in lo]
        strip("taracea", lo, hi, T2, w + 0.05)
        if a and b:
            disc("taracea", u, 9.35, 0.33, T1, w + 0.08, 12); disc("marmol", u, 9.35, 0.17, WH, w + 0.1, 8)
        for s, on in ((-1, a), (1, b)):
            if on:
                ring("taracea", u + s * 0.75, 9.62, 0.08, 0.19, T1, w + 0.08, 7)
    rect("taracea", -xi, xi, 9.9, 10.05, T3, w + 0.08)
    with at(180, 0, w - 0.75):
        wall("plaster", -xi, xi, 7.4, 10.2, WH * 0.95, 0.0, [op(k * 3.75, 3.1, 7.4, 8.95, 1.55) for k in (-1, 0, 1)], n=6)
    wall("ladrillo", -xi, xi, F, 9.2, np.array((0.62, 0.34, 0.27)), w - depth, [op(k * 3.75, 2.55, F, 7.95, 1.275) for k in (-1, 0, 1)], n=6)
    add("plaster", [(-xi, 9.2, w), (xi, 9.2, w), (xi, 9.2, w - depth), (-xi, 9.2, w - depth)], WH * 0.95, (0, -1, 0))
    up("sillares", [(-xi, F, 0.3), (xi, F, 0.3), (xi, F, w - depth - 0.3), (-xi, F, w - depth - 0.3)], WH * 0.95)
    for q in (-1, 1):
        with at(-90 * q, q * xi, w - depth / 2):
            rect("ladrillo", -depth / 2, depth / 2, F, 9.2, np.array((0.66, 0.37, 0.29)))
        column("arenisca", q * 1.875, w - 0.37, F + 0.75, 7.15, 0.36, STO * 1.02, "ionic", 12, "arenisca", STO * 1.05)
        bx("marmol", q * 1.875 - 0.48, q * 1.875 + 0.48, F, F + 0.75, w - 0.85, w + 0.11, WH); bx("arenisca", q * 1.875 - 0.42, q * 1.875 + 0.42, 7.15, 7.45, w - 0.8, w + 0.06, STO)
        a, b = sorted((q * (xi - 0.35), q * xi)); bx("arenisca", a, b, F, 6.5, w - 0.75, w + 0.1, BUF); bx("arenisca", min(a, b) - 0.1 * (q > 0), max(a, b) + 0.1 * (q < 0), 6.5, 7.45, w - 0.8, w + 0.15, STO)


def lion(x, z):
    """A seated winged lion on its marble pedestal."""
    y = F + 0.25
    bx("sillares", x - 0.75, x + 0.75, FND, y - 0.12, z - 1.0, z + 1.0, (0.66, 0.68, 0.70)); bx("sillares", x - 0.85, x + 0.85, y - 0.12, y, z - 1.1, z + 1.1, (0.72, 0.74, 0.76))
    m = WH
    limb("marmol", (x, y + 0.35, z - 0.5), (x, y + 1.15, z + 0.3), 0.42, 0.33, m, 8); ball("marmol", x, y + 0.36, z - 0.5, 0.45, m, 8); ball("marmol", x, y + 1.58, z + 0.42, 0.3, m, 8); ball("marmol", x, y + 1.5, z + 0.68, 0.16, m, 6)
    for s in (-1, 1):
        limb("marmol", (x + s * 0.24, y + 1.0, z + 0.35), (x + s * 0.26, y + 0.08, z + 0.62), 0.16, 0.12, m, 6); limb("marmol", (x + s * 0.36, y + 0.2, z - 0.4), (x + s * 0.38, y + 0.1, z + 0.25), 0.18, 0.11, m, 6)
        for a, b, c_ in ((1.15, 2.6, -0.75), (1.0, 2.25, -1.0), (0.9, 1.8, -1.15)):
            P = [(x + s * 0.25, y + a, z + 0.05), (x + s * 0.5, y + (a + b) / 2 + 0.2, z - 0.15), (x + s * 0.55, y + b, z + c_ + 0.35), (x + s * 0.42, y + a * 0.95, z - 0.45)]
            add("marmol", P, m, (s, 0, 0.1)); add("marmol", P, m * 0.96, (-s, 0, -0.1))
    limb("marmol", (x, y + 0.15, z - 0.85), (x + 0.35, y + 0.6, z - 0.9), 0.07, 0.05, m, 5)


# ── Wings ────────────────────────────────────────────────────────────────────
def south_wing(q):
    a, b = sorted((q * 10.1, q * XW)); z = 17.15
    with at(0, 0, z):
        n = 6; p = (b - a - 0.6) / n; O = [a + 0.3 + (k + 0.5) * p for k in range(n)]
        wall("ladrillo", a, b, FND, 7.2, RED, 0.0, [op(u, 2.0, F + 1.0, 6.45, 1.0) for u in O], n=5)
        for u in O:
            sash(u, 2.0, F + 1.0, 6.45, 1.0, 0.0)
            strip("arenisca", curve(2.0, 6.45, 1.0, u, 5), curve(2.6, 6.75, 1.3, u, 5), STO, 0.08); ball("arenisca", u, 6.72, 0.14, 0.17, STO, 6, (0.9, 1.3, 0.8))
            balustrade("arenisca", u - 1.0, u + 1.0, F + 0.3, 0.62, STO, 0.08, 0.7)
        for k in range(n + 1):
            u = a + 0.3 + k * p; h = p / 2 - 1.0
            x0, x1 = max(a, u - h), min(b, u + h)
            if x1 - x0 > 0.3:
                bx("arenisca", x0, x1, 5.2, 5.45, 0, 0.13, STO, "xXZYy"); rect("ladrillo", x0, x1, F, F + 1.0, BUF, 0.03)
            if 0 < k < n:
                tiles(u - 0.24, u + 0.24, F + 1.5, 4.95, 0.05, 1)
                for v in range(5):
                    disc("taracea", u, F + 1.95 + v * 0.62, 0.17, T1 if v % 2 else T3 * 0.8, 0.08, 6)
                disc("taracea", u, 6.7, 0.24, T1, 0.06, 8); disc("arenisca", u, 6.7, 0.12, STO, 0.08, 6)
        rect("taracea", a, b, 7.02, 7.14, T3, 0.04); bx("arenisca", a, b, 7.18, 7.36, 0, 0.14, STO, "ZYy"); rect("ladrillo", a, b, 7.36, 8.2, BUF, 0.0); tiles(a, b, 7.5, 7.9, 0.03)
        bx("arenisca", a, b, 8.2, 8.42, -0.4, 0.3, STO, "ZyY"); bx("arenisca", a, b, 8.42, 8.65, -0.4, 0.55, STO * 1.03, "ZyYz")
        bx("sillares", a, b, FND, F, 0, 0.14, BAS, "Z"); bx("arenisca", a, b, F, F + 0.22, 0, 0.2, STO, "ZYy")


def barrel(x0, x1, z0, z1, y, rise, x_g, n=8):
    """A low zinc barrel vault along x with a raised glazed strip."""
    c, h = (z0 + z1) / 2, (z1 - z0) / 2
    P = [(c + h * math.sin(t) / math.sin(1.0), y + rise * (math.cos(t) - math.cos(1.0)) / (1 - math.cos(1.0))) for t in np.linspace(-1.0, 1.0, n + 1)]
    for (za, ya), (zb, yb) in zip(P, P[1:]):
        add("lead", [(x0, ya, za), (x1, ya, za), (x1, yb, zb), (x0, yb, zb)], ZN * 1.03, (0, 1, 2.0 * ((za + zb) / 2 - c) / h * rise / h))
    for x, s in ((x0, -1), (x1, 1)):
        add("lead", [(x, y, z0)] + [(x, v, u) for u, v in P[1:-1]] + [(x, y, z1)], ZN * 0.95, (s, 0, 0))
    g0, g1 = x_g; t = y + rise + 0.12; w = 1.75
    e = P[n // 2 + 2][1]
    for s in (-1, 1):
        add("glass", [(g0, t, c), (g1, t, c), (g1, e + 0.02, c + s * w), (g0, e + 0.02, c + s * w)], (0.74, 0.80, 0.80), (0, 1, s * 0.3))
    k = 14
    for i in range(k + 1):
        x = g0 + (g1 - g0) * i / k
        for s in (-1, 1):
            limb("lead", (x, t, c), (x, e + 0.04, c + s * w), 0.05, 0.05, ZN, 3)


def north_wing(q):
    """The low wing along the north, with its flat terrace, skylights and parapet."""
    x0, x1 = sorted((q * 10.15, q * 36.35)); z0, z1 = -19.65, -10.6
    R = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    W = [((x1, z0), (x0, z0), 7), ((x0, z0), (x0, -13.7), 1) if q > 0 else ((x1, -13.7), (x1, z0), 1), ((x1, z1), (x1, z0), 2) if q > 0 else ((x0, z0), (x0, z1), 2)]
    for a, b, n in W:
        L = math.dist(a, b)
        with side(a, b):
            O = [(-L / 2 + (k + 0.5) * L / n) for k in range(n)]
            wall("ladrillo", -L / 2, L / 2, FND, 6.9, RED, 0.0, [op(u, 1.35, F, 6.0, 0.675) for u in O], n=4)
            for u in O:
                sash(u, 1.35, F, 6.0, 0.675, 0.0, 0.4); strip("arenisca", curve(1.35, 6.0, 0.675, u, 4), curve(1.95, 6.3, 0.975, u, 4), STO, 0.08); ball("arenisca", u, 6.3, 0.12, 0.17, STO, 6, (0.9, 1.3, 0.8))
            stripes(-L / 2, L / 2, [F + 1.65 + 0.77 * k for k in range(5)], 0.0, [(u, 1.0, 20) for u in O])
            e = sorted([-L / 2] + [v for u in O for v in (u - 0.68, u + 0.68)] + [L / 2])
            for p, r in zip(e[::2], e[1::2]):
                rect("ladrillo", p, r, F, F + 1.2, BUF, 0.03); bx("arenisca", p, r, 5.1, 5.35, 0, 0.12, STO, "xXZYy")
            rect("ladrillo", -L / 2, L / 2, 6.9, 7.6, BUF, 0.0)
            m = int(L / 0.6)
            for k in range(m):
                u = -L / 2 + (k + 0.5) * L / m; rect("ladrillo", u - 0.15, u + 0.15, 7.1, 7.4, RED, 0.03)
            bx("sillares", -L / 2, L / 2, FND, F, 0, 0.12, BAS, "Z")
    mould("arenisca", R, [(0.0, 6.85), (0.12, 6.9), (0.12, 7.05), (0.0, 7.08)], STO); mould("arenisca", R, [(0.0, 7.55), (0.2, 7.62), (0.42, 7.8), (0.45, 8.0), (0.0, 8.05)], STO * 1.03)
    mould("ladrillo", R, [(0.0, 8.0), (0.0, 8.75)], BUF); mould("arenisca", R, [(0.0, 8.75), (0.07, 8.77), (0.07, 8.9), (-0.35, 8.92), (-0.35, 8.1)], STO)
    deck("suelo", [(x0 + 0.3, z0 + 0.3), (x1 - 0.3, z0 + 0.3), (x1 - 0.3, z1), (x0 + 0.3, z1)], 8.1, (0.78, 0.75, 0.69))
    for a, b in ((11.6, 23.0), (27.2, 33.4)):
        s0, s1 = sorted((q * a, q * b)); c = -16.9
        bx("lead", s0, s1, 8.1, 8.45, c - 2.6, c + 2.6, ZN, "xXzZ")
        for s in (-1, 1):
            add("glass", [(s0, 9.25, c), (s1, 9.25, c), (s1, 8.45, c + s * 2.6), (s0, 8.45, c + s * 2.6)], (0.72, 0.78, 0.78), (0, 1, s * 0.3))
        for x, s in ((s0, -1), (s1, 1)):
            add("glass", [(x, 8.45, c - 2.6), (x, 8.45, c + 2.6), (x, 9.25, c)], (0.66, 0.72, 0.72), (s, 0, 0))
        k = max(4, int((s1 - s0) / 0.95))
        for i in range(k + 1):
            x = s0 + (s1 - s0) * i / k
            for s in (-1, 1):
                limb("lead", (x, 9.27, c), (x, 8.47, c + s * 2.6), 0.06, 0.06, ZN * 1.1, 3)


# ── The central hall ─────────────────────────────────────────────────────────
def hall():
    z0, z1, R, yc = -12.0, 15.3, 7.5, 9.9
    A = [math.radians(a) for a in np.linspace(0, 180, 21)]
    P = [(R * math.cos(t), yc + R * math.sin(t)) for t in A]
    for i, ((xa, ya), (xb, yb)) in enumerate(zip(P, P[1:])):
        xm, ym = (xa + xb) / 2, (ya + yb) / 2 - yc
        add("lead", [(xa, ya, z0), (xa, ya, z1), (xb, yb, z1), (xb, yb, z0)], ZN * 1.02, (xm, ym, 0))
    for k in range(27):                                     # seams
        z = z0 + (z1 - z0) * (k + 0.5) / 27
        for (xa, ya), (xb, yb) in list(zip(P, P[1:]))[::1]:
            if ya > 10.5 and yb > 10.5 and ya < 17.0:
                limb("lead", (xa * 1.004, ya, z), (xb * 1.004, yb, z), 0.05, 0.05, ZN * 0.92, 3)
    # raised glazed lantern along the ridge
    H = 3.65
    for s in (-1, 1):
        bx("lead", *sorted((s * H, s * (H - 0.15))), 16.6, 17.25, z0 - 0.02, z1 + 0.02, ZN * 0.9)
        add("glass", [(0, 18.1, z0), (0, 18.1, z1), (s * (H + 0.3), 17.2, z1), (s * (H + 0.3), 17.2, z0)], (0.74, 0.80, 0.80), (s * 0.3, 1, 0))
        add("lead", [(0, 18.05, z0), (0, 18.05, z1), (s * (H + 0.3), 17.15, z1), (s * (H + 0.3), 17.15, z0)], ZN * 0.8, (-s * 0.3, -1, 0))
        for k in range(29):
            z = z0 + (z1 - z0) * k / 28
            limb("lead", (0, 18.12, z), (s * (H + 0.3), 17.23, z), 0.05, 0.05, ZN, 3)
        for y in (17.7,):                                   # handrail of the maintenance walk
            limb("hierro", (s * 4.15, y, z0), (s * 4.15, y, z1), 0.03, 0.03, (0.4, 0.42, 0.42), 3)
            for z in np.linspace(z0, z1, 9):
                limb("hierro", (s * 4.15, 16.1, z), (s * 4.15, y, z), 0.03, 0.03, (0.4, 0.42, 0.42), 3)
    # the two glass fronts with their iron bars
    for ang, z in ((0, z1), (180, -z0)):
        with at(ang):
            C = [(x, y) for x, y in P if y >= 12.1]
            rim = [(math.sqrt(R * R - (12.1 - yc) ** 2), 12.1)] + C + [(-math.sqrt(R * R - (12.1 - yc) ** 2), 12.1)]
            flat("glass", rim, GL, z - 0.25)
            flat("glass", [(-H, 16.5), (H, 16.5), (H, 17.2), (0, 18.05), (-H, 17.2)], GL, z - 0.02)
            for k in range(-11, 12):
                x = k * 0.62; r = R * 0.8
                if abs(x) < r and yc + math.sqrt(r * r - x * x) > 12.3:
                    rect("lead", x - 0.035, x + 0.035, 12.1, yc + math.sqrt(r * r - x * x), WH * 0.9, z - 0.2)
            for y in (13.0, 14.3):
                x = math.sqrt((R * 0.8) ** 2 - (y - yc) ** 2); rect("lead", -x, x, y - 0.04, y + 0.04, WH * 0.9, z - 0.19)
            for f, t in ((0.8, 0.09), (0.9, 0.05), (0.985, 0.2)):
                a0 = math.asin((12.1 - yc) / (R * f)); T = np.linspace(a0, math.pi - a0, 19)
                strip("lead", [(R * f * math.cos(v), yc + R * f * math.sin(v)) for v in T], [((R * f + t) * math.cos(v), yc + (R * f + t) * math.sin(v)) for v in T], WH * 0.88 if f < 0.95 else ZN * 0.8, z - 0.18)
            for v in np.linspace(0.35, math.pi - 0.35, 25):
                p, r = (R * 0.8 * math.cos(v), yc + R * 0.8 * math.sin(v)), (R * math.cos(v), yc + R * math.sin(v))
                if p[1] > 12.2:
                    bar("lead", p, r, 0.06, WH * 0.9, z - 0.17)
            for u in (-2.4, 0, 2.4):
                rect("lead", u - 0.04, u + 0.04, 17.4, 17.35 + (2.4 - abs(u)) * 0.27 + 0.05, WH * 0.9, z + 0.01)
    for q in (-1, 1):
        with at(90 * q, q * 8.6):
            rect("plaster", -15.6, 12.6, 6.0, 10.3, WH * 0.9) if q > 0 else rect("plaster", -12.6, 15.6, 6.0, 10.3, WH * 0.9)
    deck("lead", [(-8.6, -12.6), (8.6, -12.6), (8.6, 16.4), (-8.6, 16.4)], 10.3, ZN * 0.9)


def block(z_out, z_in, s):
    """The entablature and roof of a portico: ring with the centre set back."""
    X, x = 10.1, 5.7; w = 0.55
    if s > 0:
        R = [(-X, z_in), (X, z_in), (X, z_out), (x, z_out), (x, z_out - w), (-x, z_out - w), (-x, z_out), (-X, z_out)]
    else:
        R = [(X, z_in), (-X, z_in), (-X, z_out), (-x, z_out), (-x, z_out + w), (x, z_out + w), (x, z_out), (X, z_out)]
    crown(R, 10.2, None)
    deck("lead", R, 12.12, ZN)
    for q in (-1, 1):                                       # attics over the pylons, balustrade between
        a, b = sorted((q * (x + 0.1), q * (X - 0.1))); z0, z1 = sorted((z_out - s * 0.1, z_in + s * 0.2))
        bx("ladrillo", a, b, 12.1, 12.8, z0, z1, BUF); bx("arenisca", a - 0.1, b + 0.1, 12.75, 12.92, z0 - 0.1, z1 + 0.1, STO)
    with at(0 if s > 0 else 180):
        balustrade("arenisca", -x + 0.1, x - 0.1, 12.1, 0.72, STO, abs(z_out) - w - 0.35, 0.42, th=0.24)
    for q in (-1, 1):                                       # outer flanks of the pylons
        z0, z1 = sorted((z_out, z_in))
        with at(90 * q, q * X, (z0 + z1) / 2):
            h = (z1 - z0) / 2; rect("ladrillo", -h, h, FND, 10.2, RED); stripes(-h, h, [F + 1.65 + 0.77 * k for k in range(10)], 0.0)
            bx("arenisca", -h, h, F, F + 0.22, 0, 0.2, STO, "ZYy"); bx("sillares", -h, h, FND, F, 0, 0.14, BAS, "Z")


for q in (-1, 1):
    pavilion(q, -10.6, -0.8); pavilion(q, 6.7, 17.3)
    south_wing(q); north_wing(q)
    x0, x1 = sorted((q * 8.6, q * XW))
    for a, b in ((-10.9, -2.4), (-2.4, 6.2), (6.2, 16.7)):
        barrel(x0, x1, a, b, 8.35, 1.5, (x0 + 0.2, x1 - 6.6) if q > 0 else (x0 + 6.6, x1 - 0.2))
    # link between the pavilions
    with at(90 * q, q * 35.55, 2.95):
        wall("ladrillo", -3.75, 3.75, FND, 7.6, RED, 0.0, [op(0, 1.9, F, 6.4, 0.95)], n=5); sash(0, 1.9, F, 6.4, 0.95, 0.0)
        strip("arenisca", curve(1.9, 6.4, 0.95, 0, 5), curve(2.6, 6.75, 1.3, 0, 5), STO, 0.08); stripes(-3.75, 3.75, [F + 1.5 + 0.77 * k for k in range(6)], 0.0, [(0, 1.3, 20)])
        bx("arenisca", -3.75, 3.75, 7.6, 8.0, -0.3, 0.4, STO, "ZyY"); bx("ladrillo", -3.75, 3.75, 8.0, 8.7, -0.3, 0.05, BUF, "ZzY"); bx("sillares", -3.75, 3.75, FND, F, 0, 0.12, BAS, "Z")
    a, b = sorted((q * XW, q * 35.5)); deck("lead", [(a, -0.8), (b, -0.8), (b, 6.7), (a, 6.7)], 8.1, ZN * 0.95)
with at(0, 0, 20.35):
    portico()
with at(180, 0, -13.7):
    portico()
block(20.35, 15.6, 1); block(-13.7, -11.0, -1); hall()
# south stair between its cheek blocks, with the lions
for k in range(10):
    bx("sillares", -6.3, 6.3, FND, F - k * 0.17, 20.6 + k * 0.42, 21.05 + k * 0.42, WH * (0.93 if k % 2 else 0.97), "xXZY")
for q in (-1, 1):
    a, b = sorted((q * 6.3, q * 8.7)); bx("sillares", a, b, FND, F - 0.1, 20.4, 23.6, (0.80, 0.80, 0.79)); lion(q * 7.5, 22.0)
    for u in (q * 5.6, q * 1.9):
        limb("steel", (u, F + 0.95, 20.7), (u, F - 0.55, 24.6), 0.03, 0.03, (0.75, 0.76, 0.77), 4)
        for k in (0, 5, 9):
            limb("steel", (u, F - k * 0.17, 20.8 + k * 0.42), (u, F + 0.92 - k * 0.165, 20.8 + k * 0.42), 0.025, 0.025, (0.75, 0.76, 0.77), 4)
# north forecourt with its balustrades
up("suelo", [(-10.1, F - 0.3, -27.2), (10.1, F - 0.3, -27.2), (10.1, F - 0.3, -13.6), (-10.1, F - 0.3, -13.6)], (0.80, 0.79, 0.77))
bx("sillares", -6.6, 6.6, F - 0.3, F - 0.15, -15.0, -13.6, WH, "xXzY")
for q in (-1, 1):
    a, b = sorted((q * 3.6, q * 10.1)); bx("sillares", a, b, FND, F + 0.05, -25.4, -24.9, BAS)
    with at(180, 0, -25.15):
        balustrade("arenisca", *sorted((-q * 4.2, -q * 10.1)), F + 0.05, 0.85, STO, 0.0, 0.42, th=0.3)
    bx("arenisca", *sorted((q * 3.4, q * 4.3)), F - 0.3, F + 1.05, -25.6, -24.7, STO); bx("arenisca", *sorted((q * 3.3, q * 4.4)), F + 1.05, F + 1.2, -25.7, -24.6, STO)
save("Q3891623", footprint=[(-38.2, -20), (-10.2, -20), (-10.2, -27.2), (10.2, -27.2), (10.2, -20), (38.2, -20), (38.2, 17.7), (10.2, 17.7), (8.8, 24.8), (-8.8, 24.8), (-10.2, 17.7), (-38.2, 17.7)])
