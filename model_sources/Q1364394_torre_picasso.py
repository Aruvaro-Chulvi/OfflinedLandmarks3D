"""
Torre Picasso (Q1364394), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Minoru Yamasaki (1912–1986), design 1974, built 1980–1988; final design and site work by Genaro Alas and
Pedro Casariego. Protected (Spain: 80 years after the architect's death).

Measurements (see meta.json for the sources):
- OpenStreetMap way 11089668 (157 m, 47 levels): 37.5 × 49.6 m with cut corners of 1.5 m and, on the west, the narrow
  addition of 4.0 × 21.5 m with the extra stairs (es.wikipedia).
- From photos (Wikimedia Commons «Madrid - AZCA. Torre Picasso 1/3/6/8.jpg», «Detalle de Torre Picasso.jpg»): podium
  10.5 m with the great arch on the south, crown 147.5–157 m flaring at the top, addition up to 146 m; 13 window strips on
  the short faces and 17 on the long ones, each of two dark lights with a white post, between projecting white piers.
- Roof from the IGN orthophoto: heliport of 18.5 × 27 m over a dark red structure, plant at both ends.

Axes (docs/MODEL_SPEC.md): +Y up, the south (entrance) façade faces +Z (184°), +X points east, origin on the ground.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, deck, op, rect, recess, save, side, sides, wall  # noqa: E402

W = np.array((0.88, 0.875, 0.85))
WD = W * 0.8
TILE = np.array((0.88, 0.855, 0.825))
GL = np.array((0.15, 0.165, 0.20))
FND, Y0, Y1, Y2 = -6.0, 10.5, 147.5, 157.0
rng = np.random.default_rng(1988)


def plan(d=0.0, ch=1.5):
    x0, x1, z0, z1 = -17.8 - d, 19.6 + d, -24.8 - d, 24.8 + d
    return [(x0 + ch, z0), (x1 - ch, z0), (x1, z0 + ch), (x1, z1 - ch), (x1 - ch, z1), (x0 + ch, z1), (x0, z1 - ch), (x0, z0 + ch)]


FL = np.linspace(Y0, Y1, 19)                                         # joints every two floors
for a, b, L in sides(plan()):
    with side(a, b):
        if L < 3:                                                    # the cut corners are dark glass
            for y0, y1 in zip(FL, FL[1:]):
                rect("glass", -L / 2, L / 2, y0, y1, GL * rng.uniform(0.85, 1.2), -0.25)
            for u in (-L / 2, L / 2 - 0.12):
                rect("steel", u, u + 0.12, Y0, Y1, W, -0.2)
            continue
        n = 13 if L < 40 else 17
        p = L / (n + 0.42)                                           # pier + strip; the strips take 47 %
        s = 0.47 * p
        ed = [(-L / 2 + 0.42 * p / 2 + (k + 0.5) * p - s / 2, -L / 2 + 0.42 * p / 2 + (k + 0.5) * p + s / 2) for k in range(n)]
        west = a[0] < -17 and b[0] < -17
        lo = -L / 2
        for e0, e1 in ed + [(L / 2, None)]:                          # piers: front in plates, with a joint down the middle
            m = (lo + e0) / 2
            if not (west and abs(m) < 10.2):
                for y0, y1 in zip(FL, FL[1:]):
                    rect("steel", lo, e0, y0, y1, W * rng.uniform(0.96, 1.03))
                rect("steel", m - 0.03, m + 0.03, Y0, Y1, WD, 0.03)
            if e1 is None:
                break
            lo = e1
            if west and abs(m) < 9:
                continue
            for u, nn in ((e0, 1), (e1, -1)):                        # splayed sides of the recess
                v = u + nn * 0.13
                add("steel", [(u, Y0, 0), (v, Y0, -0.55), (v, Y1, -0.55), (u, Y1, 0)], W * 0.93, (nn, 0, 0.2))
            f = rng.uniform(0.85, 1.15)
            for y0, y1 in zip(FL[::3], FL[3::3]):
                rect("glass", e0 + 0.13, e1 - 0.13, y0, y1, GL * f * rng.uniform(0.9, 1.12), -0.55)
            c = (e0 + e1) / 2
            bx("steel", c - 0.07, c + 0.07, Y0, Y1, -0.55, -0.25, W, "xXZ")
        rect("steel", -L / 2, L / 2, Y0, Y0 + 0.06, WD, -0.5)

# the crown: plates that flare out towards the top, and the parapet seen from inside
P0, P1, P2 = plan(0.05), plan(0.15), plan(0.95, 1.9)
for A, B, y0, y1, c in ((P0, P1, Y1, 154.6, W), (P1, P2, 154.6, 156.5, W * 0.97), (P2, P2, 156.5, Y2, W * 1.02)):
    n = len(A)
    for i in range(n):
        a, b, e, f = np.array(A[i]), np.array(A[(i + 1) % n]), np.array(B[(i + 1) % n]), np.array(B[i])
        k = 1 if np.hypot(*(b - a)) < 3 else (14 if np.hypot(*(b - a)) < 40 else 18)
        m = (a + b) / 2
        nn = np.array((m[0] - 0.9, m[1]))
        for j in range(k):
            t0, t1 = (j + 0.03) / k, (j + 1) / k
            q = [(*(a + (b - a) * t0), y0), (*(a + (b - a) * t1), y0), (*(f + (e - f) * t1), y1), (*(f + (e - f) * t0), y1)]
            add("steel", [(x, y, z) for x, z, y in q], c * rng.uniform(0.97, 1.02), (nn[0] / 18.7, -0.2, nn[1] / 24.8) if k > 1 else (nn[0], 0, nn[1]))
        w0, w1 = np.array(P0[i]), np.array(P0[(i + 1) % n])
        if y0 == 154.6:
            add("steel", [(w0[0] * 0.965, 151.4, w0[1] * 0.965), (w1[0] * 0.965, 151.4, w1[1] * 0.965), (w1[0] * 0.965, Y2, w1[1] * 0.965), (w0[0] * 0.965, Y2, w0[1] * 0.965)],
                WD, (-nn[0], 0, -nn[1]))
            add("steel", [(w0[0] * 0.965, Y2, w0[1] * 0.965), (w1[0] * 0.965, Y2, w1[1] * 0.965), (e[0], Y2, e[1]), (f[0], Y2, f[1])], W, (0, 1, 0))
deck("lead", plan(-0.3), 151.4, (0.40, 0.40, 0.40))
bx("lead", -7.4, 9.2, 151.4, 156.2, -12.4, 12.4, (0.42, 0.20, 0.17), "xXzZ")
bx("lead", -8.35, 10.15, 156.2, 156.8, -13.5, 13.5, (0.66, 0.67, 0.67), "xXzZyY")
with at(0, 0.9, 0):
    for r0, r1, c in ((4.9, 5.4, (0.80, 0.70, 0.42)),):
        t = np.linspace(0, 2 * np.pi, 25)
        for p, q in zip(t, t[1:]):
            add("plaster", [(r * np.sin(z), 156.86, r * np.cos(z)) for r, z in ((r0, p), (r1, p), (r1, q), (r0, q))], c, (0, 1, 0))
    for x0, x1, z0, z1 in ((-1.4, -1.0, -1.7, 1.7), (1.0, 1.4, -1.7, 1.7), (-1.0, 1.0, -0.2, 0.2)):
        bx("plaster", x0, x1, 156.8, 156.86, z0, z1, (0.88, 0.88, 0.86), "Y")
for z in (-18.6, 18.6):
    for x in (-5.3, 7.1):
        bx("steel", x - 5.4, x + 5.4, 151.4, 154.2, z - 2.0, z + 2.0, (0.60, 0.60, 0.60), "xXzZY")
        bx("hierro", x - 5.0, x + 5.0, 154.2, 154.28, z - 1.6, z + 1.6, (0.17, 0.18, 0.2), "Y")

# the addition on the west: blank plates between three narrow strips
AD = [(-17.8, -10.7), (-21.8, -10.7), (-21.8, 10.8), (-17.8, 10.8)]
for a, b, L in sides(AD):
    if a[0] == b[0] == -17.8:
        continue
    with side(a, b):
        n = 9 if L > 10 else 2
        for i in range(n):
            u0, u1 = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n
            for y0, y1 in zip(FL, [*FL[1:-1], 146.0]):
                rect("steel", u0 + 0.03, u1 - 0.03, y0, y1, W * rng.uniform(0.94, 1.01))
        rect("steel", -L / 2, L / 2, Y0, 146.0, WD, -0.03)
        rect("steel", -L / 2, L / 2, 146.0, 147.0, W, 0.0)
deck("lead", AD, 147.0, (0.55, 0.55, 0.55))

# the podium: pale tiles, the great arch on the south, slender round-headed windows on the other faces
for a, b, L in sides([(-18.1, -10.9), (-22.0, -10.9), (-22.0, 11.0), (-18.1, 11.0), (-18.1, 23.6), (-16.4, 25.1), (18.2, 25.1), (19.9, 23.4), (19.9, -23.4), (18.2, -25.1), (-16.4, -25.1), (-18.1, -23.6)]):
    with side(a, b):
        south = L > 30 and a[1] > 20 and b[1] > 20
        al = []
        if south:
            al = [op(0, 21.0, 0.0, 8.3, 8.0)]
        elif L > 11:
            k = 6 if L > 40 else 4 if L > 30 else 3
            al = [op(u + d, 0.95, 1.0 if a[1] > -20 else 4.6, 8.2, 0.475) for u in (np.arange(k) - (k - 1) / 2) * (L / (k + 0.35)) for d in (-0.9, 0.9)]
        wall("sillares", -L / 2, L / 2, FND, Y0, TILE, 0.0, al)
        for o in al:
            recess("sillares", o, 3.2 if south else 0.35, TILE * 0.93, GL * 0.8, pane=True, pmat="glass", n=4)
        rect("steel", -L / 2, L / 2, Y0 - 0.35, Y0, W, 0.06)
        for y in np.arange(1.5, 10, 1.5):                            # tile joints
            seg = [(-L / 2, L / 2)]
            for o in ([(-10.5 * np.sqrt(max(0, 1 - (y / 8.3) ** 1.7)), 10.5 * np.sqrt(max(0, 1 - (y / 8.3) ** 1.7)))] if south and y < 8.3 else []):
                seg = [(-L / 2, o[0] - 0.5), (o[1] + 0.5, L / 2)]
            if al and not south:
                continue
            for u0, u1 in seg:
                rect("sillares", u0, u1, y - 0.025, y + 0.025, TILE * 0.72, 0.02)
        if south:
            for u in np.linspace(-8, 8, 11):                         # lights of the great window and the white porch
                bx("steel", u - 0.05, u + 0.05, 3.6, 8.2 - 6.4 * (u / 10.5) ** 2, -3.2, -3.0, W * 0.75, "xXZ")
            rect("steel", -9.8, 9.8, 3.3, 3.6, W * 0.7, -3.05)
            bx("steel", -2.6, 2.6, 0, 3.4, -3.1, -0.4, W, "xXY")
            bx("steel", -2.6, 2.6, 2.7, 3.4, -0.5, -0.4, W, "Zy")
            for u in (-2.35, 2.35):
                bx("steel", u - 0.25, u + 0.25, 0, 2.7, -0.8, -0.4, W, "xXZ")
            rect("glass", -2.1, 2.1, 0, 2.7, GL * 1.6, -0.8)
deck("steel", [(-17.0, -25.1), (18.2, -25.1), (19.9, -23.4), (19.9, 23.4), (18.2, 25.1), (-16.4, 25.1), (-18.1, 23.6), (-18.1, 11), (-22, 11), (-22, -10.9), (-18.1, -10.9), (-18.1, -23.6)], Y0, W * 0.9)
save("Q1364394", vary=0.04, look={"glass": {"roughness": 0.25}})
