"""
Faro de Moncloa (Q386413), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The tower: Salvador Pérez Arroyo (born 1945), designed 1990, built 1992 (lighting and communications tower of the City of
Madrid, public viewpoint); refurbished and reopened after 2009. Protected.

Measurements (see meta.json for the sources):
- 110 m to the top of the mast (City of Madrid). IGN lidar surface (MDS 2.5 m) over the ground: roof of the deck 81 m by
  the shaft and 79 m on the south edge, ring walkway 73 m on the north; the mast is therefore some 29 m, as on the photos. (The
  «92 m» often given for the viewing deck cannot be heights over the ground at the foot.)
- OpenStreetMap relation 4101237: shaft 6.0 m across; deck, a circle 27.8 m across centred 3.9 m south of the shaft, cut
  1.1 m south of the axis; the block round the shaft; the ring walkway, 1.25 m wide, that closes the circle.
- Profile of the deck, slot, stair windows and lift track, from photos on Wikimedia Commons.

Axes (docs/MODEL_SPEC.md): +Y up, +Z faces 175° (south), +X points 85° (east). Origin on the ground at the axis of the shaft.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, limb, prism, rect, save, up  # noqa: E402

ST = np.array((0.76, 0.77, 0.77))         # stainless plates
SD = ST * 0.66
UN = np.array((0.80, 0.765, 0.70))        # panels of the underside
DK = np.array((0.115, 0.115, 0.12))
GL = np.array((0.22, 0.28, 0.31))
IR = np.array((0.17, 0.175, 0.19))
FND = -4.0
CX, CZ, R, ZC = 0.45, 3.89, 13.9, 1.1
rng = np.random.default_rng(1992)
tilt = lambda z: -0.12 * (z - ZC)         # the deck falls 2 m towards the south  # noqa: E731


def arc(r, n):
    """The deck circle with radius r, from the west end round the south to the east end."""
    a = math.asin((CZ - ZC) / r)
    t = np.linspace(-math.pi / 2 - a, math.pi / 2 + a, n + 1)
    return [(CX + r * math.sin(q), CZ + r * math.cos(q)) for q in t]


def collar(r, n):
    """The same directions on the shaft."""
    a = math.asin(ZC / r)
    t = np.linspace(-math.pi / 2 + a, math.pi / 2 - a, n + 1)
    return [(r * math.sin(q), r * math.cos(q)) for q in t]


def mix(A, B, k):
    return [(a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k) for a, b in zip(A, B)]


def band(mat, A, ya, B, yb, c, n, alt=0.0):
    """Quads between two lines at the heights ya and yb (before the tilt), facing n = 'out', 'up' or 'down'."""
    for i in range(len(A) - 1):
        q = [(A[i], ya), (A[i + 1], ya), (B[i + 1], yb), (B[i], yb)]
        m = ((A[i][0] + A[i + 1][0]) / 2 - CX, (A[i][1] + A[i + 1][1]) / 2 - CZ)
        add(mat, [(x, y + tilt(z), z) for (x, z), y in q], np.asarray(c) * (1 + alt * (0.5 if i % 2 else -0.5)),
            {"out": (m[0], 0, m[1]), "in": (-m[0], 0, -m[1]), "up": (0, 1, 0), "down": (0, -1, 0)}[n])


# ── The shaft: courses of plates, the dark slot on the south, the stair windows and the lift ─────────────────────────────
prism("hormigon", 3.7, 3.7, FND, 0.4, (0.60, 0.59, 0.57), 20)
ys = np.linspace(0.4, 80.9, 25)
for a, b in zip(ys, ys[1:]):
    prism("steel", 3.0, 3.0, a + 0.05, b - 0.05, ST * rng.uniform(0.94, 1.05), 20, caps="")
    prism("steel", 2.97, 2.97, b - 0.05, b + 0.05, SD, 20, caps="")
    for k in range(5):
        with at(72 * k + 9):
            rect("steel", -0.03, 0.03, a + 0.05, b - 0.05, SD, 3.07)
bx("hierro", -0.8, 0.8, 0.4, 70.6, 2.6, 3.06, DK, "xXZ")
for i, y in enumerate(np.arange(4.0, 69, 3.35)):
    rect("glass", -0.5, 0.5, y, y + 1.5, GL * 1.5, 3.1)
    with at(102):
        rect("glass", -0.5, 0.5, y + 1.2, y + 2.5, DK, 3.1)
bx("steel", -1.6, 1.0, 2.9, 3.3, 2.6, 4.4, ST * 0.9, "xXZyY")
bx("glass", -1.45, 0.85, FND, 2.9, 2.6, 4.1, GL, "xXZ")
with at(120):
    for u in (-0.75, 0.75):
        bx("hierro", u - 0.13, u + 0.13, FND, 71.5, 4.3, 4.6, IR, "xXzZY")
    for y in np.arange(3.0, 71, 3.35):
        bx("hierro", -0.9, 0.9, y, y + 0.28, 2.9, 4.75, IR, "xXZyY")
        limb("hierro", (-0.75, y + 0.28, 4.4), (0.75, y + 3.2, 4.4), 0.06, 0.06, IR * 1.2, 3)
    bx("glass", -0.7, 0.7, 40.3, 43.0, 3.1, 4.25, GL * 1.6, "xXZyY")

# ── The deck ───────────────────────────────────────────────────────────────────────────────────────────────────────
n, T = 44, 80.8
E, B0, B1, B2 = arc(R, n), arc(R - 0.9, n), arc(R - 3.1, n), collar(3.3, n)
prev, py = B2, 70.9                                                 # the underside in rings of panels
for i, k in enumerate((0.24, 0.48, 0.74, 1.0)):
    cur, cy = mix(B2, B1, k), 70.9 + (74.4 - 70.9) * k ** 0.9
    band("steel", prev, py, cur, cy - 0.04, UN * (1.0 + 0.03 * i), "down", 0.07)
    if k < 1:
        band("hierro", mix(prev, cur, 0.985), cy - 0.09, cur, cy - 0.09, UN * 0.5, "down")
    prev, py = cur, cy
band("hierro", B1, 74.4, B0, 75.0, DK, "down")
for i in range(1, n, 2):
    x, z = mix(B1, B0, 0.5)[i]
    y = 74.62 + tilt(z)
    add("plaster", [(x + 0.36 * math.cos(q), y, z + 0.36 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 9)[:-1]], (0.86, 0.85, 0.80), (0, -1, 0))
band("glass", B0, 75.0, E, 76.2, GL * 1.9, "out")
O = arc(R + 0.12, n)
band("steel", E, 76.2, O, 76.2, SD, "down")
band("steel", O, 76.2, O, 77.0, ST, "out")
G = arc(R - 0.12, n)
band("steel", G, 77.0, O, 77.0, ST, "up")
band("glass", G, 77.0, G, T - 0.35, GL, "out", 0.12)
band("steel", G, T - 0.35, O, T - 0.35, SD, "down")
band("steel", O, T - 0.35, O, T, ST * 1.05, "out")
for L, y0, y1, r in ((G, 77.0, T - 0.35, 0.08), (mix(B0, E, 0.5), 75.0, 76.2, 0)):
    for i in range(0, n + 1):
        if r:
            x, z = L[i]
            with at(math.degrees(math.atan2(x - CX, z - CZ)), x, z, tilt(z)):
                bx("steel", -r, r, y0, y1, -0.05, 0.14, ST, "xXZ")
        elif i % 2 == 0:
            a, b = B0[i], E[i]
            limb("steel", (a[0], y0 + tilt(a[1]) - 0.02, a[1]), (b[0], y1 + tilt(b[1]) - 0.02, b[1]), 0.06, 0.06, ST * 0.9, 3)
# the roof: rings of grey sheet, with the row of square lights along the edge
prev = O
for i, r in enumerate((R - 0.5, R - 1.5, 11.0, 9.6, 8.2, 6.8, 5.4)):
    cur = arc(r, n)
    if i == 1:
        for j in range(n):
            a, b, c, d = prev[j], prev[j + 1], cur[j + 1], cur[j]
            add("glass" if j % 2 else "lead", [(x, T + tilt(z), z) for x, z in (a, b, c, d)], GL * 0.8 if j % 2 else (0.72, 0.73, 0.73), (0, 1, 0))
    else:
        band("lead", prev, T, cur, T, np.array((0.70, 0.71, 0.71)) * (1.03 if i % 2 else 0.94), "up")
    prev = cur
up("lead", [(x, T + tilt(z), z) for x, z in prev], (0.70, 0.71, 0.71))
# railing of the roof
for i in range(0, n, 2):
    (x, z), (x1, z1) = arc(R - 0.6, n)[i], arc(R - 0.6, n)[i + 2]
    limb("steel", (x, T + tilt(z), z), (x, T + 1.1 + tilt(z), z), 0.04, 0.04, SD, 3)
    limb("steel", (x, T + 1.1 + tilt(z), z), (x1, T + 1.1 + tilt(z1), z1), 0.035, 0.035, SD, 3)
# the straight edge on the north: the wedge of the floor, the glazed wall and its frame
with at(180, 0, ZC):
    for s in (-1, 1):
        xe = E[-1][0] if s < 0 else -E[0][0]
        X = lambda u: u * s  # noqa: E731
        q = lambda pts, mat, c, w=0.0: add(mat, [(X(u), y, w) for u, y in pts], c, (0, 0, 1))  # noqa: E731
        q([(2.7, 70.9), (3.3, 70.9), (xe - 3.1, 74.4), (xe - 0.9, 75.0), (xe, 76.2), (xe, 77.0), (2.7, 77.0)], "steel", UN * 0.92)
        q([(2.7, 77.0), (xe, 77.0), (xe, T - 0.35), (2.7, T - 0.35)], "glass", GL)
        q([(2.7, T - 0.35), (xe, T - 0.35), (xe, T), (2.7, T)], "steel", ST, 0.03)
        for u in np.linspace(7.8, xe - 0.1, 5):
            bx("steel", X(u) - 0.08, X(u) + 0.08, 77.0, T - 0.35, 0.0, 0.12, ST, "xXZ")
    # the block round the shaft, with sloping shoulders
    for s, w in ((-1, 7.8), (1, 5.4)):
        for z0, z1 in ((0.0, 2.4),):
            pts = [(2.0, 72.4), (w, 73.2), (w, 79.4), (w - 1.6, 81.2), (2.0, 81.8)]
            add("steel", [(s * u, y, z1) for u, y in pts], ST * 0.97, (0, 0, 1))
            for (u0, y0), (u1, y1) in zip(pts, pts[1:]):
                add("steel", [(s * u0, y0, z0 - 2.5 * (y0 > 79)), (s * u1, y1, z0 - 2.5 * (y1 > 79)), (s * u1, y1, z1), (s * u0, y0, z1)], ST * 0.9,
                    (s * (y1 - y0), -(u1 - u0), 0))
            for y in (74.6, 77.4, 78.6):
                for u in np.arange(3.3, w - 1.0, 1.35):
                    a, b = sorted((s * u, s * (u + 1.15)))
                    rect("glass", a, b, y, y + (1.1 if y < 76 else 0.85), GL * 0.8, z1 + 0.05)

# ── The ring walkway on the north ──────────────────────────────────────────────────────────────────────────────────
a = math.asin((CZ - ZC) / R)
t = np.linspace(math.pi / 2 + a, 3 * math.pi / 2 - a, 33)
ro, ri = R, R - 1.25
W = lambda r, q: (CX + r * math.sin(q), CZ + r * math.cos(q))  # noqa: E731
Y0, Y1 = 74.7, 75.7                                                  # at its ends; it falls 2 m to the north
RT = lambda z: 0.19 * (z - ZC)  # noqa: E731
for p, q in zip(t, t[1:]):
    (a0, b0), (a1, b1), m = (W(ro, p), W(ri, p)), (W(ro, q), W(ri, q)), (p + q) / 2
    o = np.array((math.sin(m), 0, math.cos(m)))
    v = lambda c, y: (c[0], y + RT(c[1]), c[1])  # noqa: E731
    add("steel", [v(a0, Y0), v(a1, Y0), v(a1, Y1), v(a0, Y1)], ST, o)
    add("steel", [v(b0, Y0), v(b1, Y0), v(b1, Y1), v(b0, Y1)], ST * 0.8, -o)
    add("steel", [v(a0, Y1), v(a1, Y1), v(b1, Y1), v(b0, Y1)], SD, (0, 1, 0))
    add("steel", [v(a0, Y0), v(a1, Y0), v(b1, Y0), v(b0, Y0)], UN * 0.8, (0, -1, 0))
    for r in (ro - 0.05, ri + 0.05):
        limb("steel", v(W(r, p), Y1 + 1.1), v(W(r, q), Y1 + 1.1), 0.05, 0.05, SD, 3)
        limb("steel", v(W(r, p), Y1), v(W(r, p), Y1 + 1.1), 0.04, 0.04, SD, 3)
with at(180):                                                       # the fin that ties it to the shaft
    bx("hierro", -0.28, 0.28, 72.8, 73.5, 2.9, R - CZ - 1.1, UN * 0.5, "xXyY")
    limb("hierro", (0, 79.0, 2.9), (0, 73.5, R - CZ - 0.7), 0.16, 0.16, UN * 0.45, 4)

# ── The head of the shaft and the mast, 110 m ──────────────────────────────────────────────────────────────────────
prism("steel", 3.15, 3.15, 80.9, 82.3, ST * 0.92, 20)
MW, MR = np.array((0.88, 0.88, 0.86)), np.array((0.78, 0.15, 0.13))
N, y0, y1 = 14, 82.3, 109.4
for i in range(N):
    p, q = y0 + (y1 - y0) * i / N, y0 + (y1 - y0) * (i + 1) / N
    c = MR if (i // 2) % 2 else MW
    for k in range(3):
        u = lambda j: (0.75 * math.sin(2 * math.pi * j / 3), 0.75 * math.cos(2 * math.pi * j / 3))  # noqa: E731
        (xa, za), (xb, zb) = u(k), u(k + 1)
        limb("metal", (xa, p, za), (xa, q, za), 0.08, 0.08, c, 4)
        limb("metal", (xa, p, za), (xb, q, zb), 0.045, 0.045, c, 3)
        limb("metal", (xa, q, za), (xb, q, zb), 0.045, 0.045, c, 3)
for y, w in ((87.0, 2.6), (97.5, 1.9), (105.5, 1.6)):
    limb("steel", (-w, y, 0.4), (w, y, 0.4), 0.05, 0.05, SD, 3)
    for s in (-1, 1):
        limb("steel", (s * w, y - 0.5, 0.4), (s * w, y + 1.7, 0.4), 0.07, 0.05, ST, 3)
prism("metal", 0.2, 0.05, y1, 110.0, MR, 6)
save("Q386413", vary=0.05, look={"glass": {"roughness": 0.25}})
