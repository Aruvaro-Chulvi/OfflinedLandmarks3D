"""
Arco de la Victoria (Q2859883), Moncloa, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Modesto López Otero (1885–1962) and Pascual Bravo Sanfeliú (1893–1984), 1950–1956, at the entrance
of the Ciudad Universitaria; attic reliefs by Moisés de Huerta (died 1962), keystone Victories by José Ortells
(died 1961), sculpture also by Julián Lozano (died 1992); the quadriga of Minerva on top (Ramón Arregui).
Rights: protected (free in 2065).

Measurements (see meta.json for the sources):
- OpenStreetMap way 193326001 and its parts: 23.6 × 8.8 m in all, long axis at 34.5°; the south-east front
  («MVNIFICENTIA REGIA CONDITA…») faces 124.5° = +Z.
- Heights measured on the frontal photo «Arco de la Victoria - Madrid 01.jpg» scaled by those 23.6 m (±2 %):
  plinth 1.2 m; arch 9.5 m wide with its crown at 18.4 m; top of the piers 19.8 m; cornice 22.2–23.2 m; attic panels
  to 26.8 m; upper cornice 27.9 m; steps 28.4 and 29.1 m; Minerva ~34 m. The IGN surface model gives 28–33 m, so the
  published 40–42 m (49 m with the quadriga) are not possible.
The reliefs, the Victories and the quadriga are stylised.

Axes (docs/MODEL_SPEC.md): +Y up, the south-east front faces +Z, +X points north-east, origin on the ground at the
centroid of the outline.

    python model_sources/Q2859883_arco_de_la_victoria.py   -> models/Q2859883/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, bx, curve, disc, lat, letters, limb, mould, op, person, rect, ring, save, slab, strip, wall)  # noqa: E402

G = np.array((0.85, 0.835, 0.81))         # granite cladding
S = np.array((0.95, 0.935, 0.895))        # limestone: panels, reliefs, medallions
BR = np.array((0.45, 0.68, 0.60))         # green bronze
INK = (0.34, 0.33, 0.31)
FND = -3.0
W, D = 11.8, 4.4
R, AP = 4.75, 18.4
YS = AP - R
PIER, FR, ATT, TOP = 19.8, 22.2, 23.2, 27.9


def figures(u0, u1, w, n, seed):
    """A row of draped figures in relief, each in its own pose."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        u = u0 + (k + 0.5) * (u1 - u0) / n
        h, a = 2.75 + rng.uniform(-0.2, 0.15), rng.uniform(-0.14, 0.14)
        y = 23.68
        slab("marmol", [(u - 0.33, y), (u + 0.33, y), (u + 0.36 + a, y + h * 0.5), (u + 0.33 + a, y + h * 0.8), (u + 0.1 + a, y + h * 0.86), (u - 0.1 + a, y + h * 0.86), (u - 0.33 + a, y + h * 0.8), (u - 0.28 + a, y + h * 0.5)], w, w + 0.13, S, back=False)
        ball("marmol", u + a, y + h * 0.93, w + 0.08, 0.2, S, 6, (0.9, 1.1, 0.8))
        for d in (-0.16, 0.05, 0.2):
            limb("marmol", (u + d, y + 0.05, w + 0.14), (u + d + a, y + h * rng.uniform(0.45, 0.7), w + 0.14), 0.07, 0.05, S * 0.97, 4)
        q = rng.choice((-1, 1)); limb("marmol", (u + a + q * 0.3, y + h * 0.76, w + 0.15), (u + a - q * 0.12, y + h * 0.56, w + 0.19), 0.09, 0.07, S, 4)
        if k % 3 == 1:
            lat_ = [(u + 0.3 * math.cos(t), y + 0.55 + 0.5 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
            slab("marmol", lat_, w + 0.1, w + 0.22, S * 1.02, back=False)


def wreath(u, y, r, w, k=1.0):
    P = [(u + k * r * math.cos(t), y + r * math.sin(t), w) for t in np.linspace(0, 2 * math.pi, 15)]
    for a, b in zip(P, P[1:]):
        limb("marmol", a, b, 0.13, 0.13, S, 4)


def face(text, years, seed):
    o = op(0, 2 * R, FND, AP, R)
    wall("sillares", -6.0, 6.0, FND, PIER, G, D - 0.14, [o], n=12)
    strip("sillares", curve(2 * R, AP, R, 0, 12), curve(2 * R + 0.8, AP + 0.4, R + 0.4, 0, 12), G * 1.05, D - 0.06)
    for q in (-1, 1):
        rect("sillares", *sorted((q * (R + 0.4), q * R)), 1.2, YS, G * 1.05, D - 0.06)
        # the pier: two pilaster strips with a groove between them
        for x0, x1, w in ((6.0, 8.85, D), (8.85, 9.2, D - 0.22), (9.2, W, D)):
            a, b = sorted((q * x0, q * x1)); bx("sillares", a, b, FND, PIER, D - 0.3, w, G * (0.86 if w < D else 1.0), "xXZ")
        a, b = sorted((q * R, q * (W + 0.15))); bx("sillares", a, b, FND, 1.2, D - 0.2, D + 0.15, G * 0.93, "xXZY")
        # medallion with its wreath and year
        u = q * 4.95; slab("marmol", [(u + 0.88 * math.cos(t), 18.25 + 0.88 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 19)[:-1]], D - 0.14, D - 0.02, S, back=False)
        wreath(u, 18.25, 0.84, D); letters("ANNO", 18.52, D + 0.04, 0.034, INK, u=u); letters(years[q > 0], 18.18, D + 0.04, 0.03, INK, u=u)
        figures(*sorted((q * 6.3, q * 11.5)), D - 0.08, 6, seed + q)
    # Victory on the keystone
    bx("marmol", -0.4, 0.4, 17.95, 18.5, D - 0.2, D + 0.28, S)
    person("marmol", 0, 18.45, D + 0.28, 3.45, S, 0, "stand", 0, wings=True)
    # inscription between frames
    bx("marmol", -6.1, 6.1, ATT + 0.25, 26.95, D - 0.1, D + 0.06, S * 0.98, "xXZY")
    rect("marmol", -5.7, 5.7, ATT + 0.55, 26.65, S * 0.94, D + 0.07)
    for k, t in enumerate(text):
        letters(t, 26.0 - k * 0.72, D + 0.13, 0.062, INK)


def vault():
    """The coffered barrel vault and the jambs with their low doors."""
    n, m = 12, 5
    T = np.linspace(0, math.pi, n + 1)
    dz = 2 * D / m
    p = lambda t, r, z: (r * math.cos(t), YS + r * math.sin(t), z)  # noqa: E731
    for i in range(n):
        t0, t1 = T[i], T[i + 1]; c = (math.cos((t0 + t1) / 2), math.sin((t0 + t1) / 2)); N = (-c[0], -c[1], 0)
        e = (t1 - t0) * 0.16
        for j in range(m):
            z0, z1 = -D + j * dz, -D + (j + 1) * dz; f = 0.26
            A = [p(t0, R, z0), p(t1, R, z0), p(t1, R, z1), p(t0, R, z1)]
            B = [p(t0 + e, R, z0 + f), p(t1 - e, R, z0 + f), p(t1 - e, R, z1 - f), p(t0 + e, R, z1 - f)]
            C = [p(t0 + e, R + 0.22, z0 + f), p(t1 - e, R + 0.22, z0 + f), p(t1 - e, R + 0.22, z1 - f), p(t0 + e, R + 0.22, z1 - f)]
            for k in range(4):
                add("sillares", [A[k], A[(k + 1) % 4], B[(k + 1) % 4], B[k]], G * 0.92, N)
                mid = np.mean([B[k], B[(k + 1) % 4]], axis=0); cen = np.mean(B, axis=0)
                add("sillares", [B[k], B[(k + 1) % 4], C[(k + 1) % 4], C[k]], G * 0.78, cen - mid)
            add("sillares", C, G * 0.7, N)
    for q in (-1, 1):
        with at(-90 * q, q * R):
            rect("sillares", -D, D, FND, YS, G * 0.96)
            bx("sillares", -D, D, FND, 1.2, 0, 0.12, G * 0.9, "xXZY"); bx("sillares", -D, D, YS - 0.35, YS, 0, 0.14, G, "xXZYy")
            bx("sillares", -0.95, 0.95, 0, 4.6, 0, 0.16, G * 1.04, "xXZY"); rect("bronce", -0.6, 0.6, 0.15, 3.6, (0.25, 0.27, 0.25), 0.17)
            bx("sillares", -1.15, 1.15, 4.3, 4.7, 0, 0.4, G, "xXZYy")
            wreath(0, 7.0, 0.8, 0.08, 0.8)


def flank(q):
    with at(90 * q, q * W):
        for a, b, w in ((-D, -1.75, 0), (-1.75, 1.75, -0.18), (1.75, D, 0)):
            bx("sillares", a, b, FND, PIER, -0.3, w, G * (1.0 if w == 0 else 0.93), "xXZ")
        bx("sillares", -D - 0.15, D + 0.15, FND, 1.2, -0.3, 0.15, G * 0.93, "xXZY")
        wreath(0, 16.7, 0.95, -0.1, 0.75)
        for s in (-1, 1):
            limb("marmol", (s * 0.1, 15.75, -0.05), (s * 0.7, 15.45, -0.05), 0.1, 0.07, S, 4)
        figures(-4.0, 4.0, -0.08, 9, 40 + q)


def horse(x, z, ang, k=1.0):
    """A prancing horse 3 m tall facing +z turned by ang."""
    B = BR * k
    with at(ang, x, z, TOP + 1.2):
        limb("patina", (0, 1.75, 0.75), (0, 1.55, -0.85), 0.42, 0.40, B, 8); ball("patina", 0, 1.55, -0.95, 0.44, B, 7); ball("patina", 0, 1.72, 0.8, 0.43, B, 7)
        limb("patina", (0, 1.85, 0.9), (0, 2.85, 1.3), 0.36, 0.2, B, 7); limb("patina", (0, 2.95, 1.2), (0, 2.6, 1.85), 0.21, 0.12, B, 6)
        limb("patina", (0, 2.1, 0.72), (0, 3.08, 1.12), 0.1, 0.09, B * 0.9, 4)
        for s in (-1, 1):
            limb("patina", (s * 0.1, 3.05, 1.18), (s * 0.12, 3.3, 1.15), 0.06, 0.01, B, 4)
            limb("patina", (s * 0.22, 1.35, -0.95), (s * 0.24, 0.75, -1.2), 0.2, 0.1, B, 5); limb("patina", (s * 0.24, 0.75, -1.2), (s * 0.24, 0.0, -1.05), 0.09, 0.09, B, 5)
        limb("patina", (0.22, 1.45, 0.9), (0.24, 0.8, 1.0), 0.17, 0.09, B, 5); limb("patina", (0.24, 0.8, 1.0), (0.24, 0.0, 0.95), 0.08, 0.09, B, 5)
        limb("patina", (-0.22, 1.45, 0.95), (-0.24, 1.15, 1.6), 0.17, 0.1, B, 5); limb("patina", (-0.24, 1.15, 1.6), (-0.24, 0.6, 1.5), 0.09, 0.08, B, 5)
        limb("patina", (0, 1.8, -1.3), (0, 0.75, -1.65), 0.13, 0.1, B * 0.92, 5)


def quadriga():
    """Minerva on her chariot, four horses fanning out towards the north-west (−Z)."""
    y = TOP + 1.2
    bx("patina", -5.7, 5.7, y - 0.06, y, -2.9, 2.6, BR * 0.9)
    with at(180):
        for x, z, a in ((-3.6, 0.7, -30), (-1.5, 1.2, -10), (1.5, 1.2, 10), (3.6, 0.7, 30)):
            horse(x, z, a, 1.0 - 0.04 * (abs(x) > 2))
        # chariot, seen from behind: drum, wheels and pole with a ram's head
        lat("patina", [(1.0, 0.45), (1.15, 0.5), (1.15, 1.45), (1.22, 1.55), (1.05, 1.55), (1.05, 0.8), (0.0, 0.8)], BR * 0.95, 14, 0, -1.3, y)
        limb("patina", (0, y + 0.6, -0.3), (0, y + 1.75, 1.6), 0.13, 0.1, BR, 5); ball("patina", 0, y + 1.8, 1.65, 0.2, BR, 6)
        for s in (-1, 1):
            with at(90 * s, s * 1.3, -1.3, y):
                ring("patina", 0, 0.75, 0.6, 0.75, BR * 0.9, 0.06, 14); ring("patina", 0, 0.75, 0.0, 0.16, BR, 0.1, 8)
                for t in np.linspace(0, math.pi, 5)[:-1]:
                    limb("patina", (0.65 * math.cos(t), 0.75 + 0.65 * math.sin(t), 0.05), (-0.65 * math.cos(t), 0.75 - 0.65 * math.sin(t), 0.05), 0.05, 0.05, BR, 4)
        person("patina", 0, y + 0.8, -1.3, 3.3, BR, 0, "stand", 1)
        lat("patina", [(0.3, 0), (0.3, 0.2), (0.16, 0.42), (0.0, 0.45)], BR, 8, 0, -1.25, y + 3.9)
        limb("patina", (0, y + 4.0, -1.55), (0, y + 4.6, -1.15), 0.05, 0.15, BR, 4)
        limb("patina", (0.68, y + 0.7, -1.0), (0.62, y + 5.3, -1.0), 0.045, 0.02, BR, 4)

face(("MVNIFICENTIA REGIA CONDITA", "AB HISPANORVM DVCE RESTAVRATA", "AEDES STVDIORVM MATRITENSIS", "FLORESCIT IN CONSPECTV DEI"), ("MCMXXVII", "MCMLVI"), 11)
with at(180):
    face(("ARMIS HIC VICTRICIBVS", "MENS IVGITER VICTVRA", "MONVMENTVM HOC", "D D D"), ("MCMXXXVI", "MCMXXXIX"), 21)
vault(); flank(1); flank(-1); quadriga()
Q = [(-W, -D), (W, -D), (W, D), (-W, D)]
mould("sillares", Q, [(-0.3, PIER), (0.07, PIER), (0.07, PIER + 0.3), (0.0, PIER + 0.32), (0.0, FR), (0.12, FR + 0.02), (0.2, FR + 0.25), (0.85, FR + 0.45), (0.95, FR + 0.5), (0.95, FR + 0.85), (0.8, ATT), (0.0, ATT + 0.02)], G)
mould("marmol", Q, [(0.0, ATT + 0.02), (0.0, ATT + 0.45), (-0.08, ATT + 0.46), (-0.08, 26.75), (0.0, 26.77)], S * 0.97)
mould("sillares", Q, [(0.0, 26.77), (0.0, 26.95), (0.14, 27.05), (0.2, 27.25), (0.6, 27.42), (0.68, 27.45), (0.68, 27.78), (0.6, TOP), (-0.15, TOP + 0.02)], G)
bx("sillares", -W + 0.12, W - 0.12, TOP, 28.45, -D + 0.12, D - 0.12, G); bx("sillares", -6.0, 6.0, 28.4, 29.04, -3.3, 3.0, G * 1.02)
bx("sillares", -5.0, 5.0, FND, 0.05, -D, D, G * 0.9)
save("Q2859883", look={"patina": {"roughness": 0.6}})
