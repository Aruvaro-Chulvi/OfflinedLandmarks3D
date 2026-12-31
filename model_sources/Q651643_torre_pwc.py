"""
Torre PwC (Q651643, former Torre Sacyr Vallehermoso), Cuatro Torres Business Area, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Carlos Rubio Carvajal (1950) and Enrique Álvarez-Sala Walther (1952), 2004–2008 — protected.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 98280725, three curved lobes split by three narrow fissures; way 970617526, the hexagon of the roof.
- Heights: 236 m to the top (OSM, Wikipedia). The three lobes end at different heights: measured on the almost flat distant view
  «Torre PwC in Madrid 2016.jpg», 236, 232 and 228 m; solid crown of about 16 m, two louvred floors, 50 glazed floors of 3.87 m
  over a tall lobby (first ledge at 10.4 m, «Torre PwC - Madrid - 010.jpg»).
- Façade: dark glass with a projecting metal ledge at every floor and thin mullions, plain metal beside the fissures, a row of
  round holes at the foot of the crown.
Estimated: which lobe is the tallest, the place of the entrance canopy, the roof inside the crown. Left out: the signs.

Axes (docs/MODEL_SPEC.md): +Y up, the west fissure faces +Z (heading 281.4°), +X points south-south-west;
origin = centroid of the OSM outline.

    python model_sources/Q651643_torre_pwc.py   -> models/Q651643/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, bx, disc, limb, rect, save, side, up  # noqa: E402

MT = np.array((0.47, 0.50, 0.52))         # blue-grey metal
ML = MT * 1.16
GL = np.array((0.17, 0.21, 0.25))
FND, L0, H, N = -6.0, 10.4, 3.87, 52
YT = L0 + N * H                           # foot of the solid crown
TOPS = (236.0, 232.0, 228.0)
rng = np.random.default_rng(2008)

OUTLINE = [(0.97, 25.07), (0.62, 24.32), (0.67, 20.95), (-0.94, 20.88), (-0.92, 24.37), (-1.40, 25.15), (-2.09, 25.27),
           (-3.75, 24.88), (-5.37, 24.26), (-7.81, 22.81), (-10.55, 20.87), (-13.74, 17.93), (-15.77, 15.68),
           (-17.85, 12.86), (-19.86, 9.36), (-21.08, 6.65), (-22.21, 3.48), (-23.06, -0.11), (-23.67, -5.26),
           (-23.48, -8.87), (-22.66, -11.30), (-22.31, -11.62), (-21.64, -11.70), (-18.44, -9.90), (-17.62, -11.18),
           (-20.62, -12.96), (-21.01, -13.58), (-21.02, -14.15), (-20.65, -14.67), (-18.61, -16.56), (-17.24, -17.43),
           (-12.06, -19.78), (-9.89, -20.50), (-6.78, -21.28), (-2.89, -21.80), (3.12, -21.79), (7.34, -21.13),
           (12.21, -19.71), (15.46, -18.27), (18.53, -16.59), (19.90, -15.44), (21.03, -14.20), (21.26, -13.65),
           (20.85, -12.80), (17.84, -10.99), (18.53, -9.69), (21.98, -11.50), (22.53, -11.30), (22.93, -10.81),
           (23.63, -8.14), (23.63, -4.29), (23.31, -1.30), (22.29, 3.25), (20.36, 8.43), (18.85, 11.23), (17.25, 13.61),
           (13.98, 17.61), (12.05, 19.49), (9.07, 21.87), (7.04, 23.23), (4.98, 24.35), (2.80, 25.08), (1.46, 25.29)]
HEXAGON = [(-7.32, 14.30), (9.36, 14.14), (17.54, -0.43), (9.05, -14.85), (-7.63, -14.70), (-15.81, -0.12)]
CUTS = [(-0.94, 20.88), (-17.62, -11.18), (18.53, -9.69)]         # first point of each lobe, at the bottom of a fissure


def lobe_path(k):
    """The lobe k from left to right seen from outside: jamb, rounded edge, curved face, rounded edge, jamb."""
    i = OUTLINE.index(CUTS[k])
    j = OUTLINE.index([(-18.44, -9.90), (17.84, -10.99), (0.67, 20.95)][k])
    P = [OUTLINE[(i + q) % len(OUTLINE)] for q in range((j - i) % len(OUTLINE) + 1)]
    return np.array(P[::-1], float)


def resample(P, s0, s1, n):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    s = np.linspace(s0, s1, n + 1)
    return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1), d[-1]


def out(P, w):
    """The open line P moved outwards by w."""
    t = np.gradient(P, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], 1) / np.hypot(*t.T)[:, None]
    return P + n * w


def wall(mat, P, y0, y1, c, inner=False):
    """A curved wall along P; seen from outside, or from inside."""
    for a, b in zip(P, P[1:]):
        if np.hypot(*(b - a)) > 1e-3:
            n = np.array((-(b - a)[1], (b - a)[0])) * (-1 if inner else 1)
            add(mat, [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], c, (n[0], 0, n[1]))


def shelf(mat, P, Q, y, c, up_=True):
    for i in range(len(P) - 1):
        add(mat, [(P[i][0], y, P[i][1]), (P[i + 1][0], y, P[i + 1][1]), (Q[i + 1][0], y, Q[i + 1][1]), (Q[i][0], y, Q[i][1])], c, (0, 1 if up_ else -1, 0))


def lobe(k):
    P = lobe_path(k)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    J, T, top = 5.3, d[-1], TOPS[k]                     # J: length of the jamb and the rounded edge
    face, _ = resample(P, J, T - J, 11)
    LA, LB = P[d < J - 0.05], P[d > T - J + 0.05]
    LA, LB = np.vstack([LA, face[:1]]), np.vstack([face[-1:], LB])
    for E in (LA, LB):
        wall("steel", E, 5.8, top, MT * 1.04)
    # the glass, set back, in groups of floors of slightly different tone
    glass = out(face, -0.12)
    for g in range(0, N - 2, 5):
        for i in range(11):
            opaque = i in (0, 10)
            wall("steel" if opaque else "glass", glass[i:i + 2], L0 + g * H, L0 + (g + 5) * H, MT * 0.96 if opaque else GL * rng.uniform(0.86, 1.2))
    wall("steel", glass, L0 + (N - 2) * H, YT, MT * 0.66)                # the two louvred floors
    e0, e1 = out(face, -0.12), out(face, 0.24)
    for f in range(N + 1):                                              # ledges
        y = L0 + f * H
        wall("steel", e1, y - 0.42, y, ML)
        shelf("steel", e0, e1, y, ML * 0.95)
        if f < 5:
            shelf("steel", e0, e1, y - 0.42, MT * 0.7, False)
    # mullions
    M, _ = resample(P, J, T - J, 30)
    nrm = out(M, 1.0) - M
    for i, (p, n) in enumerate(zip(M, nrm)):
        t = np.array((n[1], -n[0])) * 0.06
        a, b = p - t - n * 0.12, p + t - n * 0.12
        a1, b1 = p - t + n * 0.08, p + t + n * 0.08
        for q0, q1, nn in ((a, a1, -t), (b, b1, t), (a1, b1, n)):
            add("steel", [(q0[0], L0, q0[1]), (q1[0], L0, q1[1]), (q1[0], YT, q1[1]), (q0[0], YT, q0[1])], MT * 0.9, (nn[0], 0, nn[1]))
    # lit or blind windows here and there
    for _ in range(90):
        i, f = int(rng.integers(2, 28)), int(rng.integers(0, N - 3))
        y = L0 + f * H
        wall("glass", out(M, -0.08)[i:i + 2], y + 0.1, y + H - 0.6, GL * rng.choice((0.7, 1.5, 1.9)))
    # the solid crown, with its row of holes, its edge and its inner face
    wall("steel", out(face, 0.06), YT, top, MT)
    inn = out(np.vstack([LA[:-1], face, LB[1:]]), -0.9)
    allp = np.vstack([LA[:-1], face, LB[1:]])
    shelf("steel", inn, allp, top, ML)
    wall("steel", inn, 221.0, top, MT * 0.8, True)
    n_ = 24
    D_, _ = resample(P, J + 1.2, T - J - 1.2, n_)
    for a, b in zip(D_, D_[1:]):
        with side(a, b):
            disc("hierro", 0, YT + 1.5, 0.27, (0.10, 0.11, 0.12), 0.1, 6)
    # the lobby: tall glass over a dark, set-back ground floor
    wall("glass", out(face, -0.7), 5.4, L0 - 0.4, (0.40, 0.50, 0.56))
    shelf("steel", out(face, -0.7), e1, L0 - 0.42, MT * 0.7, False)
    wall("glass", out(face, -2.2), FND, 5.4, (0.13, 0.15, 0.17))
    shelf("steel", out(face, -2.2), out(face, -0.7), 5.4, MT * 0.55, False)
    for E in (LA, LB):
        wall("sillares", E, FND, 5.8, (0.36, 0.36, 0.37))
    return P


def fissure(a, b):
    """The bottom of a fissure: a pale strip of glass crossed by the floors."""
    L = math.dist(a, b)
    with side(a, b):
        rect("glass", -L / 2, L / 2, FND, YT + 6, (0.50, 0.58, 0.60))
        for f in range(N + 1):
            rect("steel", -L / 2, L / 2, L0 + f * H - 0.9, L0 + f * H, MT * 0.75, 0.05)


PATHS = [lobe(k) for k in range(3)]
for k in range(3):
    fissure(PATHS[k][-1], PATHS[(k - 1) % 3][0])
# inside the crown: the gallery, the plant on its hexagon and the struts between them
up("lead", [(x * 0.985, 221.2, z * 0.985) for x, z in [tuple(p) for P in PATHS for p in resample(P[::-1], 5.3, 40, 9)[0]]], (0.60, 0.60, 0.58))
for i in range(6):
    a, b = HEXAGON[i], HEXAGON[(i + 1) % 6]
    a, b = (b, a) if (b[0] - a[0]) * (a[1] + b[1]) - (b[1] - a[1]) * (a[0] + b[0]) > 0 else (a, b)
    L = math.dist(a, b)
    with side(b, a):
        rect("lead", -L / 2, L / 2, 221.2, 229.6, MT * 0.72)
        for j in range(6):
            rect("steel", -L / 2, L / 2, 222.4 + j * 1.2, 222.75 + j * 1.2, MT * 1.02, 0.06)
        bx("steel", -L / 2 - 0.3, L / 2 + 0.3, 229.6, 230.5, -1.2, 0.5, (0.80, 0.81, 0.81), "xXzZyY")
    m = np.array(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    q = m / np.hypot(*m)
    limb("steel", (m[0], 229.2, m[1]), (q[0] * 20.0, 226.0, q[1] * 20.0), 0.15, 0.15, MT, 4)
up("lead", [(x, 229.9, z) for x, z in HEXAGON], (0.42, 0.43, 0.44))
bx("lead", -4, 5, 229.9, 231.4, -5, 4, (0.56, 0.57, 0.57), "xXzZY")
# the entrance canopy of the hotel and its low granite walls, in front of the lobe towards the Castellana (east)
M = resample(PATHS[1], 22.0, 24.0, 1)[0]
v = (M[1] - M[0]) / np.hypot(*(M[1] - M[0]))
m = (M[0] + M[1]) / 2
with side(m - v * 13, m + v * 13):
    bx("steel", -14, 14, 4.7, 5.9, -1.5, 8.5, MT * 0.8, "xXzZyY")
    bx("steel", -14, -13.2, FND, 4.7, 0.5, 8.5, MT * 0.8, "xXzZ")
    bx("sillares", -5, 10, FND, 1.1, 10.5, 11.1, (0.38, 0.37, 0.37), "xXzZY")
save("Q651643", vary=0.06, look={"glass": {"roughness": 0.25}})
