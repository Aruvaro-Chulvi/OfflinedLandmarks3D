"""
Palacio de Biblioteca y Museos Nacionales (Q6057871), Paseo de Recoletos / Calle de Serrano, Madrid — built by code.
The Biblioteca Nacional de España (west, on Recoletos) and the Museo Arqueológico Nacional (east, on Serrano).

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Francisco Jareño y Alarcón (1818–1892), from 1866; finished by Antonio Ruiz de Salces (1820–1899), 1884–1892.
Sculpture of the Recoletos front: pediment by Agustín Querol (died 1909); San Isidoro and Alfonso X by José Alcoverro (died
1908); Vives, Nebrija, Cervantes and Lope de Vega by several sculptors, all died before 1945. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 4099126 and its building:parts: outline (133.3 × 125.6 m), corner pavilions, courts, roofs.
- Heights: the cameras of two photographs of the Recoletos front and of its north corner («Biblioteca Nacional de España
  (Madrid) 01.jpg» and «Plaza de Colón (Madrid) 02.jpg») solved together from the plan (27 points, 6 px of error): basement
  4.3 m, string course 12.8 m, parapet 24.0 m, columns 14.3–21.2 m, apex of the pediment 27.8 m, statue 32.7 m, corner domes
  30.5 m. The IGN surface model (MDS 5 m) gives the same: 27–28 m for the ridges and 31 m for the central pyramid.
- Roofs and courts from the PNOA orthophoto (IGN, CC BY 4.0). Serrano front from «Museo Arqueológico Nacional de España
  01.jpg» and «Museo Arqueológico Nacional (35259956002).jpg».
Estimated: walls of the courts, the lower roofs inside, the sphinxes and statues (simplified figures).

Axes (docs/MODEL_SPEC.md): +Y up, the Recoletos front faces +Z, +X points to 199.2° (towards Calle de Jorge Juan), origin on
the ground at the centroid of the outline (the street level on Recoletos).

    python model_sources/Q6057871_biblioteca_y_museos_nacionales.py   -> models/Q6057871/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, band, bx, column, curve, deck, disc, hip, letters, limb, mould, op, pediment, person,  # noqa: E402
                     pilaster, pit, recess, rect, ring, save, side, strip, tiled, up, wall)

S = np.array((0.92, 0.89, 0.835))          # the pale limestone
SD = S * 0.92
BR = np.array((0.90, 0.85, 0.785))         # buff brick
M = (0.94, 0.925, 0.89)
ZN = np.array((0.60, 0.62, 0.62))
SL = np.array((0.36, 0.38, 0.40))
GL = (0.30, 0.34, 0.36)
SKY = (0.45, 0.54, 0.58)
IRON = (0.18, 0.18, 0.18)
SAND = (0.80, 0.755, 0.67)
FND, B, STR, CO, PAR = -5.0, 4.3, 12.8, 22.75, 24.0

XL, XR, ZF, ZB = -65.5, 65.5, 59.9, -60.5
RING = [(-66.8, 60.7), (-54.8, 60.7), (-54.8, ZF), (54.5, ZF), (54.5, 60.7), (66.6, 60.7), (66.6, 48.5), (XR, 48.5), (XR, -44.7), (66.6, -44.7), (66.6, -61.1),
        (54.6, -61.1), (54.6, ZB), (15.8, ZB), (15.8, -61.4), (-16.0, -61.4), (-16.0, ZB), (-54.4, ZB), (-54.4, -61.1), (-66.8, -61.1), (-66.8, -44.6), (XL, -44.6), (XL, 48.3), (-66.8, 48.3)]


def pane(mat, o, c, d=0.35, bars=(2, 3)):
    u, w, y0, ap, _ = recess(mat, o, d, np.asarray(c) * 0.9, GL, 0.0, 1.0, True, "glass")
    for i in range(1, bars[0]):
        x = u - w / 2 + w * i / bars[0]
        rect("hierro", x - 0.05, x + 0.05, y0, ap, IRON, 0.04 - d)
    for i in range(1, bars[1]):
        y = y0 + (ap - y0) * i / bars[1]
        rect("hierro", u - w / 2, u + w / 2, y - 0.05, y + 0.05, IRON, 0.04 - d)


def windows(u, c, mat, tri=True, w=1.9):
    """The dressings of the two windows of a bay; returns the openings (basement, lower, upper)."""
    b, lo, hi = op(u, 1.3, 1.5, 3.0, 0), op(u, w, 6.1, 9.8, 0), op(u, w, 14.6, 18.4, 0)
    e = w / 2
    pane("sillares", b, SD, 0.3, (2, 1))
    for o in (lo, hi):
        pane(mat, o, S); band("stone", o, 0.3, S, 0.1)
        y = o[3]
        bx("stone", u - e - 0.45, u + e + 0.45, o[2] - 0.25, o[2], 0, 0.3, S, "xXZYy"); bx("stone", u - e - 0.35, u + e + 0.35, o[2] - 1.15, o[2] - 0.25, 0, 0.12, S, "xXZ")
        bx("stone", u - e - 0.4, u + e + 0.4, y + 0.3, y + 0.75, 0, 0.15, S, "xXZ"); bx("stone", u - e - 0.75, u + e + 0.75, y + 0.75, y + 1.0, 0, 0.6, S, "xXZYy")
        for q in (-1, 1):
            bx("stone", *sorted((u + q * (e + 0.3), u + q * (e + 0.62))), y - 0.3, y + 0.75, 0, 0.4, S, "xXZy")
    y, h = 19.4, e + 0.8
    if tri:
        A = [(u - h, y), (u, y + 1.0), (u + h, y)]
    else:
        A = curve(2 * h, y + 0.95, 0.95, u, 6)[::-1]
    J = [(u + (a - u) * 0.8, y + (b - y) * 0.72) for a, b in A]
    strip("stone", A, J, S, 0.55); strip("stone", J, [(a, y) for a, _ in J], S * 0.9, 0.2)
    for p, q in zip(A, A[1:]):
        add("stone", [(p[0], p[1], 0.55), (q[0], q[1], 0.55), (q[0], q[1], 0), (p[0], p[1], 0)], S, (0, 1, 0))
    ball("stone", u, 11.15, 0.15, 0.32, S, 6, (1.0, 1.0, 0.6))
    for q in (-1, 1):
        ball("stone", u + q * 0.62, 11.0, 0.12, 0.24, S, 6, (1.5, 0.7, 0.5))
    return b, lo, hi


def facade(a, b, U, brick=True, tri=None):
    mat, c = ("ladrillo", BR) if brick else ("stone", S)
    L = math.dist(a, b)
    with side(a, b):
        O = [windows(u, c, mat, tri is None or i in tri) for i, u in enumerate(U)]
        wall("sillares", -L / 2, L / 2, FND, B, SD, 0, [o[0] for o in O])
        wall(mat, -L / 2, L / 2, B, 11.7, c, 0, [o[1] for o in O]); wall(mat, -L / 2, L / 2, 11.7, 21.4, c, 0, [o[2] for o in O])
        if brick:
            rect("stone", -L / 2, L / 2, B, 5.0, S, 0.06)


def body():
    n = len(RING)
    for i in range(n):
        a, b = RING[i], RING[(i + 1) % n]
        L = math.dist(a, b)
        with side(a, b):
            if L < 2:
                rect("sillares", -L / 2, L / 2, FND, B, SD); rect("stone", -L / 2, L / 2, B, 21.4, S)
                continue
        if i == 2:                                              # Recoletos, either side of the portico
            for p, q in ((a, (-10.6, ZF)), ((10.0, ZF), b)):
                l = math.dist(p, q)
                facade(p, q, [(k + 0.5) * l / 6 - l / 2 for k in range(6)])
        elif L < 18:
            facade(a, b, [-L * 0.28, 0, L * 0.28], False, (0, 2))
        elif L < 35:
            with side(a, b):
                museum(L)
        else:
            k = round(L / 7.2)
            facade(a, b, [(j + 0.5) * L / k - L / 2 for j in range(k)])
    # the courses all round
    mould("stone", RING, [(0, B - 0.5), (0.12, B - 0.45), (0.25, B - 0.3), (0.25, B - 0.05), (0, B + 0.05)], SD, skip=())
    mould("sillares", RING, [(0.14, FND), (0.14, 1.1), (0, 1.15)], SD * 0.95)
    mould("stone", RING, [(0, 11.75), (0.07, 11.8), (0.07, 12.4), (0.3, 12.5), (0.38, STR), (0.1, STR + 0.06), (0.1, 13.4), (0, 13.45)], S)
    mould("stone", RING, [(0, 21.3), (0.08, 21.33), (0.08, 21.6), (0.14, 21.62), (0.1, 21.65), (0.1, 22.0), (0.25, 22.1), (0.75, 22.35), (0.8, 22.65), (0.1, CO)], S)
    mould("stone", RING, [(0.05, CO), (0.05, 23.7), (0.15, 23.75), (0.15, PAR), (-0.35, PAR), (-0.35, 22.9), (-1.5, 22.9)], [S] * 5 + [ZN * 0.9])


def museum(L):
    """The Serrano front: a Doric order below, an Ionic one above, five bays and one more at each side."""
    g = 4.35
    U = [(k - 3) * g for k in range(7)]
    X = [(k - 2.5) * g for k in range(6)]
    fl = 5.2
    lo = [op(u, 2.0, fl if 1 < k < 5 else 6.1, 9.6, 0) for k, u in enumerate(U)]
    hi = [op(u, 1.8, 14.6, 18.2, 0) for u in U]
    wall("sillares", -L / 2, L / 2, FND, 11.7, S, 0, lo); wall("sillares", -L / 2, L / 2, 11.7, 21.4, S, 0, hi)
    for o in lo + hi:
        u = o[0]
        pane("sillares", o, S); band("stone", o, 0.3, S, 0.1)
        bx("stone", u - 1.5, u + 1.5, o[3] + 0.4, o[3] + 0.7, 0, 0.5, S, "xXZYy")
    for u in U:
        A = [(u - 1.55, 18.9), (u, 19.8), (u + 1.55, 18.9)]
        strip("stone", A, [(u - 1.2, 18.9), (u, 19.55), (u + 1.2, 18.9)], S, 0.5)
        for p, q in zip(A, A[1:]):
            add("stone", [(p[0], p[1], 0.5), (q[0], q[1], 0.5), (q[0], q[1], 0), (p[0], p[1], 0)], S, (0, 1, 0))
    e = X[-1] + 0.75
    d = 1.9
    bx("sillares", -e, e, FND, fl, 0, d + 0.2, SD, "xXZY")
    bx("stone", -e, e, 11.5, 12.0, 0, d, S, "xXZy"); bx("stone", -e, e, 12.0, 12.75, 0, d - 0.08, S, "xXZ"); bx("stone", -e - 0.3, e + 0.3, 12.75, 13.1, 0, d + 0.35, S, "xXZYy")
    letters("MVSEO ARQVEOLOGICO NACIONAL", 12.36, d - 0.05, 0.085)
    for x in X:
        column("stone", x, d - 0.62, fl, 11.5, 0.55, S, "tuscan", 12, flutes=True)
        bx("stone", x - 0.62, x + 0.62, 13.1, 14.3, d - 1.25, d - 0.02, S, "xXzZY"); column("stone", x, d - 0.62, 14.3, 21.3, 0.47, S, "ionic", 12, flutes=True)
    for x0, x1 in zip(X, X[1:]):
        bx("stone", x0 + 0.6, x1 - 0.6, 13.1, 13.3, d - 0.8, d - 0.35, S, "zZY"); bx("stone", x0 + 0.6, x1 - 0.6, 14.0, 14.2, d - 0.85, d - 0.3, S, "zZYy")
        for k in range(7):
            u = x0 + 0.85 + k * (x1 - x0 - 1.7) / 6
            bx("stone", u - 0.08, u + 0.08, 13.3, 14.0, d - 0.68, d - 0.46, S, "xXzZ")
    bx("stone", -e, e, 21.3, 21.9, 0, d, S, "xXZy"); bx("stone", -e, e, 21.9, 22.3, 0, d + 0.1, S, "xXZ"); bx("stone", -e - 0.4, e + 0.4, 22.3, CO, 0, d + 0.8, S, "xXZYy"); bx("stone", -e, e, CO, PAR, -0.35, d, S, "xXZY")
    for q in (-1, 1):
        for x in (e + 0.55, L / 2 - 0.6):
            pilaster("stone", q * x, fl, 11.6, 0.95, 0.25, S, 0, "tuscan"); pilaster("stone", q * x, 14.3, 21.3, 0.85, 0.22, S, 0, "ionic")
    n = 14
    for k in range(n):
        y = fl - (k + 1) * 0.17
        bx("sillares", -6.4, 6.4, y - 0.17 if k < n - 1 else FND, y, d + 0.2, d + 0.55 + 0.34 * k, SD * (1.0 if k % 2 else 0.95), "ZY")
    for q in (-1, 1):
        x = sorted((q * 6.4, q * 8.8))
        bx("sillares", *x, FND, fl - 0.5, d, d + 5.2, SD); bx("stone", x[0] - 0.1, x[1] + 0.1, fl - 0.5, fl - 0.3, d, d + 5.3, S)
        sphinx(q * 7.6, d + 2.7, fl - 0.3)
        bx("stone", *sorted((q * 12.0, q * 14.0)), FND, 5.6, 0, 1.9, S, "xXZY"); person("marmol", q * 13.0, 5.6, 1.0, 3.0, M)


def sphinx(x, z, y):
    b, c = "bronce", (0.36, 0.40, 0.36)
    bx(b, x - 0.65, x + 0.65, y, y + 0.2, z - 1.8, z + 1.9, c); y += 0.2
    limb(b, (x, y + 0.6, z - 1.2), (x, y + 0.85, z + 0.7), 0.55, 0.5, c, 8); ball(b, x, y + 0.6, z - 1.25, 0.58, c, 8); ball(b, x, y + 1.05, z + 0.75, 0.55, c, 8)
    limb(b, (x, y + 1.1, z + 0.8), (x, y + 1.7, z + 0.95), 0.33, 0.2, c, 7); ball(b, x, y + 1.95, z + 1.0, 0.33, c, 8, (0.9, 1.1, 1.0))
    for q in (-1, 1):
        limb(b, (x + q * 0.35, y + 0.6, z + 0.7), (x + q * 0.35, y + 0.12, z + 1.7), 0.2, 0.14, c, 6); ball(b, x + q * 0.55, y + 0.4, z - 1.2, 0.42, c, 6, (0.6, 1, 1.3))
        for k in range(3):
            add(b, [(x + q * 0.5, y + 1.1, z + 0.7), (x + q * 0.85, y + 1.9 - 0.25 * k, z - 0.6 - 0.2 * k), (x + q * 0.8, y + 1.5 - 0.25 * k, z - 1.0)], c, (q, 0.4, 0)); add(b, [(x + q * 0.5, y + 1.1, z + 0.7), (x + q * 0.85, y + 1.9 - 0.25 * k, z - 0.6 - 0.2 * k), (x + q * 0.8, y + 1.5 - 0.25 * k, z - 1.0)], c, (-q, -0.4, 0))


# ── The Recoletos portico ────────────────────────────────────────────────────
def portico():
    W, cx, z1 = 10.35, -0.3, 64.3
    X = [(k - 3.5) * 2.66 for k in range(8)]
    A = [-5.95, 0.0, 5.95]
    with at(0, cx, z1):
        ar = [op(u, 3.5, B, 10.9, 1.75) for u in A]
        wall("stone", -W, W, FND, 11.7, S, 0, ar, n=8)
        for u, o in zip(A, ar):
            recess("stone", o, 1.3, SD, GL, 0, 1.0, True, "glass", n=8)
            strip("stone", curve(3.5, 10.9, 1.75, u, 8), curve(4.6, 11.45, 2.3, u, 8), S * 1.03, 0.15)
            for y in (6.9, 8.95):
                rect("hierro", u - 1.75, u + 1.75, y - 0.09, y + 0.09, IRON, -1.2)
            for k in range(-4, 5):
                rect("hierro", u + k * 0.39 - 0.035, u + k * 0.39 + 0.035, B, 9.1 + 1.6 * math.sqrt(max(0, 1 - (k / 4.6) ** 2)), IRON, -1.2)
            ring("hierro", u, 9.15, 0.8, 0.95, IRON, -1.18, 10)
            bx("stone", u - 0.32, u + 0.32, 10.8, 11.75, 0, 0.5, S, "xXZy"); ball("stone", u, 11.25, 0.5, 0.3, S, 6)
            for q in (-1, 1):
                bx("stone", *sorted((u + q * 1.75, u + q * 2.35)), 8.85, 9.15, -0.2, 0.3, S, "xXZYy")
        for u in (-9.0, -2.98, 2.98, 9.0):                      # medallions and the four standing writers
            ring("stone", u, 10.4, 0.5, 0.75, S * 1.03, 0.12, 12); disc("marmol", u, 10.4, 0.5, SD, 0.06, 12); ball("marmol", u, 10.4, 0.06, 0.3, M, 6, (0.8, 1.1, 0.5))
            bx("stone", u - 0.6, u + 0.6, FND, 6.0, 0, 1.3, S, "xXZY"); person("marmol", u, 6.0, 0.65, 2.6, M, 0, "stand", 0, robe=u < 0)
        letters("BIBLIOTECA NACIONAL", 12.12, 0.12, 0.085)
        for x in X:
            bx("stone", x - 0.6, x + 0.6, 13.0, 14.3, -1.3, -0.05, S, "xXzZY"); column("stone", x, -0.68, 14.3, 21.2, 0.44, S, "corinthian", 12, "marmol", S, flutes=True)
        for a, b in zip(X, X[1:]):
            bx("stone", a + 0.6, b - 0.6, 13.0, 13.95, -0.85, -0.25, S, "zZY")
        # loggia: floor, ceiling, back wall with doors
        w = -4.3
        up("stone", [(-W, 13.02, 0), (W, 13.02, 0), (W, 13.02, w), (-W, 13.02, w)], SD); add("stone", [(-W, 21.2, 0), (W, 21.2, 0), (W, 21.2, w), (-W, 21.2, w)], SAND, (0, -1, 0))
        dr = [op(u, 1.8, 13.05, 18.0, 0) for u in A]
        wall("stone", -W, W, 13.0, 21.3, S, w, dr)
        for u, o in zip(A, dr):
            recess("stone", o, 0.3, SD, GL, w, 1.0, True, "glass"); band("stone", o, 0.3, S, w + 0.1); ring("marmol", u, 19.6, 0.5, 0.75, S, w + 0.12, 10); rect("hierro", u - 0.05, u + 0.05, 13.05, 18.0, IRON, w - 0.26)
        for u in (-9.6, -2.98, 2.98, 9.6):
            pilaster("stone", u, 13.1, 21.2, 0.8, 0.2, S, w, "corinthian")
        for q in (-1, 1):
            add("stone", [(q * W, FND, 0), (q * W, FND, w), (q * W, 13.0, w), (q * W, 13.0, 0)], S, (q, 0, 0)); bx("stone", *sorted((q * (W - 0.9), q * W)), 13.0, 21.2, w, w + 0.9, S, "xXZ")
        R = [(-W, 0), (W, 0), (W, w - 0.4), (-W, w - 0.4)]
        mould("stone", R, [(0, 11.75), (0.07, 11.8), (0.07, 12.45), (0.3, 12.55), (0.42, STR), (0.42, 12.95), (0, 13.02)], S, skip=(2,))
        mould("stone", R, [(0, 21.2), (0, 21.6), (0.07, 21.63), (0.07, 22.0), (0.25, 22.1), (0.95, 22.3), (1.05, 22.75)], S, skip=(2,), top=None)
        for k in range(25):
            u = -10.4 + 20.8 * k / 24
            bx("stone", u - 0.14, u + 0.14, 22.08, 22.3, 0.2, 0.85, S, "xXZy")
        h = W + 1.05
        pediment("stone", h, 22.75, 27.85, S, 1.05, 1.0, 14)
        k = 5.1 / h
        for q in (-1, 1):
            up("lead", [(q * h, 22.75, 1.1), (0, 27.9, 1.1), (0, 27.9, -16), (q * h, 22.75, -16)], ZN)
        for x, hh, a, pose, arm, wg in ((0.1, 3.9, 0, "stand", 1, True), (-1.5, 3.0, 10, "stand", 1, False), (1.45, 3.1, -5, "stand", 0, False), (-0.75, 2.2, 10, "sit", 0, False), (0.8, 2.1, -10, "sit", 0, False), (-2.5, 2.9, 15, "sit", 0, False), (2.4, 2.9, -10, "sit", 1, False),
                                        (-3.35, 2.9, 20, "sit", 1, False), (3.3, 2.7, -20, "sit", 0, False), (-4.4, 2.5, 25, "sit", 0, False), (4.3, 2.4, -25, "sit", 1, False), (-5.4, 2.1, 35, "sit", 0, False), (5.3, 2.0, -35, "sit", 0, False), (-6.4, 1.6, 45, "sit", 1, False), (6.3, 1.6, -45, "sit", 0, False)):
            person("marmol", x, 22.75, 0.45, min(hh, (4.1 - abs(x) * k) * (1.0 if pose == "stand" else 1.35)), M, a, pose, arm, wg)
        for q in (-1, 1):
            limb("marmol", (q * 6.9, 23.0, 0.4), (q * 8.4, 22.88, 0.4), 0.22, 0.09, M, 6)
        bx("stone", -1.7, 1.7, 26.9, 28.6, -1.2, 0.9, S); bx("stone", -1.9, 1.9, 28.6, 28.85, -1.4, 1.1, S)      # the crowning figures
        person("marmol", 0, 28.85, -0.1, 4.0, M, 35, "sit", 1)
        for q in (-1, 1):
            bx("stone", *sorted((q * 9.0, q * 11.2)), 22.75, 24.9, -1.6, 0.8, S); person("marmol", q * 10.1, 24.9, -0.4, 3.4, M, q * 40, "sit", 0, True)
        limb("hierro", (-0.9, 27.5, -3.0), (-0.9, 38.5, -3.0), 0.1, 0.07, (0.7, 0.7, 0.7), 5)
        for y0, y1, c in ((34.6, 35.3, (0.78, 0.12, 0.12)), (35.3, 36.7, (0.93, 0.76, 0.16)), (36.7, 37.4, (0.78, 0.12, 0.12))):
            for i in range(3):
                for s in (1, -1):
                    a, b = -0.9 - 1.2 * i, -2.1 - 1.2 * i
                    d, e = (0, 0.3, -0.05, 0.2)[i], (0, 0.3, -0.05, 0.2)[i + 1]
                    add("tela", [(a, y0 - 0.15 * i, -3 + d), (b, y0 - 0.15 * i - 0.15, -3 + e), (b, y1 - 0.15 * i - 0.15, -3 + e), (a, y1 - 0.15 * i, -3 + d)], c, (0, 0, s))
        # the great staircase with San Isidoro and Alfonso X
        n = 24
        bx("sillares", -W, W, FND, B, 0, 1.6, SD, "xXZY")
        for i in range(n):
            y = B - (i + 1) * 0.17
            bx("sillares", -W, W, y - 0.17 if i < n - 1 else FND, y, 1.6, 1.95 + 0.33 * i + (1.2 if i > 11 else 0), SD * (1.0 if i % 2 else 0.95), "ZY")
        for q in (-1, 1):
            x = sorted((q * W, q * (W + 2.6)))
            bx("sillares", *x, FND, 2.4, 0, 10.4, SD); bx("stone", x[0] - 0.12, x[1] + 0.12, 2.4, 2.65, 0, 10.5, S)
            bx("stone", x[0] + 0.3, x[1] - 0.3, 2.65, 4.0, 6.6, 9.4, S); person("marmol", q * (W + 1.3), 4.0, 7.8, 3.4, M, 0, "sit")


# ── Roofs ────────────────────────────────────────────────────────────────────
def saw(x0, x1, z0, z1, n, y=23.2, h=1.7):
    """Rows of low gabled roofs side by side, their ridges along z."""
    g = (x1 - x0) / n
    for k in range(n):
        a, m, b = x0 + k * g, x0 + (k + 0.5) * g, x0 + (k + 1) * g
        up("lead", [(a, y, z0), (m, y + h, z0), (m, y + h, z1), (a, y, z1)], ZN * 1.12); up("lead", [(b, y, z0), (m, y + h, z0), (m, y + h, z1), (b, y, z1)], ZN * 1.05)
        for z, s in ((z0, -1), (z1, 1)):
            add("plaster", [(a, y, z), (b, y, z), (m, y + h, z)], S * 0.9, (0, 0, s))


def roofs():
    y = 22.9
    F = [(-54.8, 59.2), (54.5, 59.2), (54.5, 48.4), (-54.8, 48.4)]
    hip("lead", F, y, 4.3, ZN * 1.1, inset=(0.0, 0.0))
    hip("lead", [(-54.4, -59.8), (54.6, -59.8), (54.6, -44.6), (-54.4, -44.6)], y, 4.3, ZN * 1.1, inset=(0.0, 0.0))
    for q in (-1, 1):
        hip("lead", [(q * 64.8, -44.6), (q * 64.8, 48.4), (q * 54.6, 48.4), (q * 54.6, -44.6)], y, 4.3, ZN * 1.1, inset=(0.0, 0.0))
        for t0, t1 in ((0.42, 0.55),):                          # the glazed strip along the slopes
            f = lambda t: (q * (64.8 - 5.1 * t), y + 4.3 * t + 0.05)                       # noqa: E731
            (xa, ya), (xb, yb) = f(t0), f(t1)
            up("glass", [(xa, ya, -44), (xb, yb, -44), (xb, yb, 48), (xa, ya, 48)], SKY)
    for x, z, dx, dz in ((-60.8, 54.5, 6.0, 6.2), (60.6, 54.6, 6.0, 6.1), (-60.6, -52.85, 6.2, 8.25), (60.6, -52.9, 6.0, 8.2)):
        R = [(x - dx, z - dz), (x + dx, z - dz), (x + dx, z + dz), (x - dx, z + dz)]
        mould("pizarra", R, [(-0.7, y), (-0.75, 23.6), (-1.05, 25.4), (-1.75, 27.2), (-2.8, 28.7), (-4.2, 29.8), (-5.6, 30.4)], [SL * k for k in (0.95, 1.0, 1.03, 1.07, 1.12, 1.16)], top=SL * 1.2)
        for i in range(4):                                      # ribs and dormers
            sx, sz = ((-1, -1), (1, -1), (1, 1), (-1, 1))[i]
            P = [(x + sx * (dx + d), h + 0.05, z + sz * (dz + d)) for d, h in ((-0.75, 23.6), (-1.05, 25.4), (-1.75, 27.2), (-2.8, 28.7), (-4.2, 29.8), (-5.6, 30.4))]
            for a, b in zip(P, P[1:]):
                limb("lead", a, b, 0.14, 0.14, ZN * 0.9, 4)
            with at(90 * i, x, z):
                r = (dz if i % 2 == 0 else dx) - 0.8
                bx("lead", -0.95, 0.95, 24.0, 26.6, r - 1.6, r - 0.05, ZN, "xXZ"); disc("glass", 0, 25.4, 0.55, GL, r, 10); ring("lead", 0, 25.4, 0.55, 0.78, ZN * 1.15, r + 0.04, 10)
                bx("lead", -1.2, 1.2, 26.6, 26.8, r - 2.2, r + 0.15, ZN * 1.1); ball("lead", 0, 26.75, r - 0.7, 0.85, ZN * 1.05, 8, (1.1, 0.55, 0.9))
        limb("lead", (x, 30.3, z), (x, 31.7, z), 0.55, 0.12, ZN * 0.8, 8); ball("lead", x, 31.6, z, 0.25, ZN, 6); limb("hierro", (x, 31.7, z), (x, 35.0, z), 0.07, 0.03, IRON, 4)
    # the inside: flat roofs round the courts and wells
    yd = 23.2
    H = [pit("plaster", -54.6, -26.7, 28.4, 48.4, 0.4, yd, S * 0.95, cf=SAND), pit("plaster", 26.5, 54.5, 28.5, 48.4, 0.4, yd, S * 0.95, cf=SAND),
         pit("plaster", -17.7, 17.5, 14.8, 20.4, 13.0, yd, S * 0.95), pit("plaster", -5.0, 6.8, -37.5, -31.5, 9.0, yd, S * 0.9), pit("plaster", -6.5, 8.3, -28.0, -20.0, 16.0, yd, S * 0.9, cf=SAND)]
    tiled("suelo", -54.6, 54.6, -44.6, 48.4, yd, SAND, H)
    for x0, x1 in ((-54.4, -26.8), (26.6, 54.4)):               # court windows
        for z0, a in ((28.45, 0), (48.35, 180)):
            with at(a, (x0 + x1) / 2, z0):
                for k in range(6):
                    u = (k - 2.5) * 4.4
                    for y0, y1 in ((2.0, 5.5), (8.0, 11.5), (15.0, 18.5)):
                        rect("glass", u - 0.8, u + 0.8, y0, y1, GL, 0.06)
    for q in (-1, 1):
        s = lambda a, b: sorted((q * a, q * b))                                            # noqa: E731
        a, b = s(26.6, 54.4)
        for r in (0.0,):                                        # the glazed courts of the museum
            mould("plaster", [(a, -44.4), (b, -44.4), (b, -30.0), (a, -30.0)], [(0, yd), (0, 23.9)], S); hip("glass", [(a, -44.4), (b, -44.4), (b, -30.0), (a, -30.0)], 23.9, 3.2, SKY)
        a, b = s(17.6, 26.5)
        hip("lead", [(a, 21.0), (a, 48.0), (b, 48.0), (b, 21.0)], yd + 0.05, 3.2, ZN * 1.1)
        hip("glass", [((a + b) / 2 - 1.2, 23.6), ((a + b) / 2 - 1.2, 45.4), ((a + b) / 2 + 1.2, 45.4), ((a + b) / 2 + 1.2, 23.6)], 25.6, 1.1, SKY)
        a, b = s(16.0, 31.0)
        mould("plaster", [(a, -10), (b, -10), (b, 5), (a, 5)], [(0, yd), (0, 25.0)], S); up("glass", [(a, 25.0, -10), (b, 25.0, -10), (b, 25.0, 5), (a, 25.0, 5)], SKY)
        for i in range(1, 6):
            bx("lead", a, b, 25.0, 25.12, -10 + 2.5 * i - 0.08, -10 + 2.5 * i + 0.08, (0.8, 0.82, 0.83), "zZY")
        a, b = s(16.0, 54.4)
        saw(a, b, -23.5, -10.4 if q > 0 else -4.6, 9 if q > 0 else 8); saw(a, b, 5.4 if q > 0 else 5.6, 18.6, 9 if q > 0 else 8)
        a, b = s(33.0, 54.0)
        if q < 0:
            saw(a, b, -4.4, 5.5, 5)
        else:
            for x, z, w, d, h in ((36, -5, 5, 5, 1.6), (45, -6, 7, 4, 2.2), (50, 2, 6, 4, 1.8), (41, 2, 4, 4, 2.4)):
                bx("plaster", x - w / 2, x + w / 2, yd, yd + h, z - d / 2, z + d / 2, S)
    for x, z, w, d, h in ((-19, -38, 6, 9, 1.4), (19, -38, 6, 8, 1.4), (-10, -33, 2.4, 12, 1.0), (11, -33, 2.4, 12, 1.0), (1, -42, 8, 4, 1.6), (-19, -28, 6, 3, 1.5), (19, -27, 6, 3, 1.5), (-40, -26.5, 22, 2.5, 1.2), (40, -26.5, 22, 2.5, 1.2), (-40, 24, 24, 2.6, 1.0), (40, 24, 24, 2.6, 1.0)):
        bx("plaster", x - w / 2, x + w / 2, yd, yd + h, z - d / 2, z + d / 2, S * 0.97)
    # the pyramid over the great hall
    P = lambda r, c=(-0.35, -1.2): [(c[0] - r, c[1] - r), (c[0] + r, c[1] - r), (c[0] + r, c[1] + r), (c[0] - r, c[1] + r)]     # noqa: E731
    R = P(15.4)
    mould("plaster", R, [(0, yd), (0, 25.3), (0.4, 25.35), (0.4, 25.7), (0, 25.75)], S); mould("lead", R, [(0.1, 25.7), (-9.6, 31.0), (-9.5, 31.3)], ZN * 1.15)
    A = P(5.9)
    for a, b in zip(A, A[1:] + A[:1]):
        up("glass", [(a[0], 31.25, a[1]), (b[0], 31.25, b[1]), (-0.35, 33.8, -1.2)], SKY); limb("lead", (a[0], 31.25, a[1]), (-0.35, 33.85, -1.2), 0.12, 0.1, (0.8, 0.82, 0.83), 4)
    # the range behind the portico and the glazed roof over the stairs
    up("lead", [(-10.7, 23.3, 49), (-10.7, 23.3, 31), (-0.3, 27.9, 41), (-0.3, 27.9, 49)], ZN * 1.12); up("lead", [(10.1, 23.3, 49), (10.1, 23.3, 31), (-0.3, 27.9, 41), (-0.3, 27.9, 49)], ZN * 1.05)
    up("glass", [(-10.7, 23.3, 31), (10.1, 23.3, 31), (-0.3, 27.9, 41)], SKY)
    up("lead", [(-17, 23.3, 20.6), (17, 23.3, 20.6), (17, 25.4, 30.0), (-17, 25.4, 30.0)], ZN * 1.1); bx("plaster", -17, 17, yd, 25.4, 29.9, 30.0, S, "xXZ")


body(); portico(); roofs()
save("Q6057871", vary=0.07, look={"lead": {"roughness": 0.65}})
