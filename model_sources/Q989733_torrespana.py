"""
Torrespaña («El Pirulí», Q989733), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Emilio Fernández Martínez de Velasco (1940–2014), built 1981–1982 by Dragados and Agroman for RTVE,
opened 7 June 1982. Protected.

Measurements (see meta.json for the sources):
- Shaft 120 m and 220 m in all (es.wikipedia; the «232 m» also quoted there do not agree with the following).
- IGN lidar surface (MDS 2.5 m): gallery and dishes 131–135 m, drum roof 138–140 m, first antenna platform about 145 m,
  drum about 28 m across. The shadow in the IGN orthophoto agrees: head about 28 m across at that height.
- Everything between, from telephotos on Wikimedia Commons, scaled to those heights.
- Plan: round; OpenStreetMap way 309746187 gives the centre.

Heading: +Z faces south (180). Axes (docs/MODEL_SPEC.md): +Y up, origin on the ground at the axis of the shaft.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, disc, lat, limb, prism, rect, save  # noqa: E402

CON = np.array((0.74, 0.72, 0.67))        # board-marked concrete
CD = CON * 0.86
BR = np.array((0.33, 0.25, 0.215))        # brown steel panels of the drum
RD = np.array((0.46, 0.17, 0.14))         # red-brown steel of the gallery
RED, WHT = np.array((0.80, 0.13, 0.11)), np.array((0.90, 0.90, 0.88))
ST = np.array((0.60, 0.61, 0.61))
FND = -5.0
rng = np.random.default_rng(1982)


def ringq(mat, r0, y0, r1, y1, c, n, up_):
    """An open band between two circles, seen from below (up_ < 0) or from above (up_ > 0)."""
    k = 1 / math.cos(math.pi / n)
    t = [2 * math.pi * (i + 0.5) / n for i in range(n + 1)]
    for a, b in zip(t, t[1:]):
        add(mat, [(r * k * math.sin(q), y, r * k * math.cos(q)) for r, y, q in ((r0, y0, a), (r0, y0, b), (r1, y1, b), (r1, y1, a))], c, (0, up_, 0))


def dish(ang, r, y, d, c=WHT, tilt=0.0):
    """A drum antenna of diameter d facing out at the radius r, on its post."""
    n, R, T = 10, d / 2, 0.32 * d
    with at(ang, 0, 0, y):
        t = [2 * math.pi * i / n for i in range(n + 1)]
        for a, b in zip(t, t[1:]):
            m = (a + b) / 2
            add("plaster", [(R * math.cos(a), R * math.sin(a), r), (R * math.cos(b), R * math.sin(b), r), (R * math.cos(b), R * math.sin(b), r + T),
                            (R * math.cos(a), R * math.sin(a), r + T)], c * 0.9, (math.cos(m), math.sin(m), 0))
        disc("plaster", 0, 0, R, c, r + T, n)
        with at(180):
            disc("steel", 0, 0, R, ST * 0.7, -r, n)
        bx("steel", -0.09, 0.09, -R - 0.7, 0.0, r - 0.25, r - 0.02, ST * 0.6, "xXzZ")


# the round slab at the foot, the shaft with its casting joints, the ladder and the door
prism("hormigon", 10.0, 10.0, FND, 0.45, CD, 28)
prism("hormigon", 6.6, 6.6, 0.45, 1.3, CD * 0.9, 24)
P = [(5.45, 0.45), (5.05, 28.0), (4.6, 66.0), (4.15, 98.0), (3.8, 120.4)]
R = lambda y: float(np.interp(y, [p[1] for p in P], [p[0] for p in P]))  # noqa: E731
ys = np.linspace(1.3, 120.4, 19)
for i, (a, b) in enumerate(zip(ys, ys[1:])):
    prism("hormigon", R(a), R(b), a, b, CON * (0.97 + 0.05 * (i % 2) + 0.02 * rng.random()), 24, caps="")
for y in range(12, 120, 12):
    for k in range(3):
        with at(k * 120 + 15, 0, 0, 0):
            rect("hierro", -0.28, 0.28, y, y + 0.7, (0.12, 0.12, 0.12), R(y) + 0.06)
with at(7.5):                                                        # the caged ladder follows the taper
    for a, b in zip(ys, ys[1:]):
        for u in (-0.3, 0.3):
            limb("steel", (u, a, R(a) + 0.28), (u, b, R(b) + 0.28), 0.05, 0.05, ST * 0.8, 3)
    bx("hierro", -1.3, 1.3, 1.3, 4.0, R(1) - 0.3, R(1) + 0.15, (0.2, 0.21, 0.22), "xXZY")

# the bowl
for i, (a, b) in enumerate(zip([(3.8, 120.4), (5.4, 121.5), (7.5, 123.2)], [(5.4, 121.5), (7.5, 123.2), (9.6, 125.0)])):
    ringq("hormigon", *a, *b, CON * (1.16 - 0.03 * i), 32, -1)
# the steel gallery hung round its rim: grating, two rails and the bracing between
G0, G1 = 125.0, 127.2
ringq("hierro", 9.6, G0, 12.9, G0 + 0.1, (0.24, 0.17, 0.15), 32, -1)
ringq("hierro", 9.6, G0 + 0.25, 12.9, G0 + 0.25, (0.27, 0.2, 0.18), 32, 1)
prism("hierro", 10.4, 10.9, G0 + 0.25, 129.4, BR * 0.62, 32, caps="")
n = 32
for r, y in ((12.9, G0), (12.9, G1)):
    prism("metal", r, r, y, y + 0.32, RD, n, caps="")
    ringq("metal", r - 0.35, y + 0.32, r, y + 0.32, RD, n, 1)
    prism("metal", r - 0.35, r - 0.35, y, y + 0.32, RD * 0.7, n, caps="")
for k in range(n):
    with at(360 * (k + 0.5) / n):
        bx("metal", -0.12, 0.12, G0 + 0.32, G1, 12.75, 13.0, RD, "xXZz")
        limb("metal", (0, G1, 12.8), (0, 129.5, 11.2), 0.1, 0.1, RD * 0.9, 3)
    with at(360 * k / n):
        h = 12.9 * math.tan(math.pi / n)
        s = 1 if k % 2 else -1
        limb("metal", (-h * s, G0 + 0.3, 12.85), (h * s, G1, 12.85), 0.07, 0.07, RD * 1.1, 3)
# underside of the drum, the set-back band with its louvres, the drum and its windows
ringq("metal", 10.9, 129.4, 12.0, 129.4, BR * 0.6, 36, -1)
prism("metal", 12.0, 12.2, 129.4, 132.3, BR * 0.92, 36, caps="")
ringq("metal", 12.2, 132.3, 14.0, 132.6, BR * 0.55, 36, -1)
for a, b, r0, r1, f in ((132.6, 135.0, 14.0, 14.3, 0.92), (135.0, 136.6, 14.3, 14.3, 1.0), (136.6, 139.5, 14.3, 14.1, 1.07)):
    prism("metal", r0, r1, a, b, BR * f, 36, caps="")
w = 14.3 * math.tan(math.pi / 36)
for k in range(36):
    with at(10 * k):
        rect("glass", -w * 0.68, w * 0.68, 135.35, 136.3, (0.62, 0.72, 0.74), 14.36)
        rect("hierro", -0.6, 0.6, 130.4, 131.4, BR * 0.45, 12.16)
        for u in (-0.5, 0.5):
            rect("metal", u * w - 0.05, u * w + 0.05, 132.8, 135.0, BR * 0.72, 14.36)
            rect("metal", u * w - 0.05, u * w + 0.05, 136.7, 139.4, BR * 0.8, 14.36)
ringq("metal", 13.4, 139.5, 14.1, 139.5, BR * 1.1, 36, 1)
prism("lead", 13.4, 5.0, 139.4, 141.2, (0.74, 0.74, 0.72), 36, caps="t")
prism("lead", 9.2, 9.2, 140.2, 141.9, (0.80, 0.80, 0.78), 28)

# the core and the four antenna platforms, with their railings
prism("hormigon", 3.6, 3.6, 141.0, 166.0, (0.40, 0.385, 0.36), 16, caps="")
PL = ((149.2, 8.1), (155.3, 7.9), (161.6, 7.1), (165.7, 6.5))
for y, r in PL:
    ringq("hormigon", 3.6, y - 1.5, r, y - 0.5, CON * 1.05, 28, -1)
    prism("hormigon", r, r, y - 0.5, y, CON * 0.95, 28)
    for h in (0.55, 1.1):
        prism("steel", r - 0.08, r - 0.08, y + h - 0.04, y + h + 0.04, ST * 0.8, 28, caps="")
    for k in range(14):
        with at(360 * k / 14):
            bx("steel", -0.04, 0.04, y, y + 1.1, r - 0.14, r - 0.06, ST * 0.8, "xXZ")
CREAM = np.array((0.84, 0.78, 0.64))
for ang, r, y, d in ((8, 13.1, 127.8, 3.8), (-38, 13.1, 127.0, 3.2), (-62, 13.0, 126.0, 3.4), (-88, 13.1, 124.6, 2.8), (50, 13.1, 126.3, 1.9), (74, 13.1, 125.2, 2.6),
                     (100, 13.0, 124.4, 3.4), (128, 13.1, 127.0, 2.4), (152, 13.1, 125.6, 3.2), (180, 13.1, 126.8, 2.0), (205, 13.0, 126.2, 3.6), (236, 13.1, 124.8, 2.6)):
    dish(ang, r, y, d, CREAM if d > 3.5 else WHT)
for j, (y, r) in enumerate(PL):
    for k in range((8, 7, 6, 6)[j]):
        d = (1.5, 2.9, 2.6, 1.4)[j] * rng.uniform(0.7, 1.1)
        dish(360 * k / (8, 7, 6, 6)[j] + 31 * j + rng.uniform(-9, 9), r - 1.1, y + d / 2 + 0.7, d, CREAM if d > 2.8 else WHT)
for k in range(13):
    dish(360 * k / 13 + 9, 9.4, 140.9 + 1.1, rng.uniform(0.8, 1.3))

# the drum above the platforms inside its cage of aerials, and the red cone
prism("hormigon", 3.0, 3.0, 165.7, 175.0, (0.50, 0.49, 0.47), 16)
for y in (168.5, 171.0, 173.5):
    prism("steel", 4.0, 4.0, y, y + 0.14, ST * 0.75, 14, caps="")
for k in range(14):
    with at(360 * (k + 0.5) / 14):
        limb("steel", (0, 165.8, 4.12), (0, 175.4 + (k % 3) * 0.7, 4.12), 0.06, 0.05, ST * 0.8, 3)
        for y in (167.6, 170.1, 172.6):
            limb("steel", (0, y, 4.0), (0, y, 5.0), 0.04, 0.04, ST * 0.8, 3)
    if k % 5 == 0:
        with at(360 * k / 14):
            bx("metal", -0.25, 0.25, 166.6, 170.4, 5.3, 5.7, RED, "xXzZY")
prism("metal", 2.9, 1.7, 175.0, 176.6, RED, 12)
# the lattice mast with its aerials, the red panels and the white top
Y0, Y1, W0, W1, N = 176.6, 199.9, 1.35, 0.85, 9
for i in range(N):
    a, b = Y0 + (Y1 - Y0) * i / N, Y0 + (Y1 - Y0) * (i + 1) / N
    p, q = W0 + (W1 - W0) * i / N, W0 + (W1 - W0) * (i + 1) / N
    c = RED if i % 2 == 0 else WHT
    for k in range(4):
        with at(90 * k):
            limb("metal", (p, a, p), (q, b, q), 0.13, 0.13, c, 4)
            s = 1 if (i + k) % 2 else -1
            limb("metal", (-p * s, a, p), (q * s, b, q), 0.06, 0.06, c * 0.9, 3)
            bx("metal", -q, q, b - 0.1, b, q - 0.06, q + 0.06, c, "yYzZ")
            for y in (a + 0.7, a + 2.0):
                limb("steel", (q * 0.6, y, q), (q * 0.6, y, q + 1.3), 0.045, 0.045, ST * 0.85, 3)
bx("steel", -0.35, 0.35, Y0, Y1, -0.35, 0.35, ST * 0.8, "xXzZ")
for k in range(4):
    with at(90 * k):
        bx("metal", -0.75, 0.75, 199.9, 208.6, 0.35, 1.0, RED, "xXZyY")
        for y in (202.0, 204.2, 206.4):
            rect("metal", -0.75, 0.75, y, y + 0.14, RED * 0.55, 1.03)
prism("metal", 0.3, 0.3, 208.6, 210.4, ST, 6)
prism("metal", 0.62, 0.62, 210.4, 217.6, (0.86, 0.80, 0.62), 8, caps="tb")
limb("metal", (0, 217.6, 0), (0, 220.0, 0), 0.12, 0.05, RED, 4)
save("Q989733", vary=0.05, look={"glass": {"roughness": 0.25}})
