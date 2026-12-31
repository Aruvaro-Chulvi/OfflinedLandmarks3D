"""
Acueducto de los Milagros, Mérida (Q3774528) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the arcades that carried the aqueduct from Proserpina over the valley of the Albarregas into Augusta
Emerita (1st century AD, rebuilt around 300 AD). A ruin; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 202213492 (the standing arcade, 188.6 m, axis at 8.75°) and way 202213494 (the row of lone piers
  south of the railway). The east face is taken as the main face (+Z, 98.75°), so +X runs north along the arcade.
- PNOA orthophoto (IGN, CC BY 4.0): the 26 standing piers one by one (bays of about 7.4 m), which bays keep their
  arches and at which height — read from the shadow, which draws the whole elevation on the ground — the seven lone
  piers of the south (10–13 m by their shadow) and the ruined walls beside the southern end.
- Photographs on Wikimedia Commons: the cross-shaped piers, bands of granite ashlar about 2.2 m high between bands
  of brick of 0.4 m, the three tiers of arches (springing at about 6, 13.2 and 21.4 m), the torn springers on the
  piers, the broken tops with grass and storks' nests, the wall with three small brick arches in front of the
  southern end.
- Wikipedia (es, en): up to 25 m high; piers of opus caementicium faced with granite and brick.
- Ground: IGN MDT05: the bed of the Albarregas at 204.0 m under the arcade, 208 m at both ends.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the ground at the origin (205.0 m); the arcade along X (north); the origin
on its axis at the middle of the standing arcade.

    python model_sources/Q3774528_acueducto_de_los_milagros.py   -> models/Q3774528/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q3774528"
arr = np.array
GRAN = arr((0.90, 0.85, 0.765))        # granite ashlar
BRK = arr((0.80, 0.55, 0.44))          # Roman brick, deep red
CORE = arr((0.80, 0.735, 0.64))        # the torn concrete core
NEST = arr((0.40, 0.34, 0.26))
GRASS = arr((0.47, 0.50, 0.30))
WHITE = arr((0.93, 0.92, 0.89))
S_, B_, M_ = "sillares", "ladrillo", "mamposter"

TH = terrain_height(QID)
BAND, BRICK_H = 2.6, 0.42              # granite 2.2 m + brick 0.4 m
TIER = (6.0, 13.2, 21.4)               # springing of the arches, metres over y 0
HX, HZ = 1.52, 1.62                    # half the core of a pier along and across the arcade

# the 26 piers (x of the axis, height of the top over y 0), south to north
PIERS = [(-92.4, 14.6), (-85.2, 16.6), (-77.9, 24.9), (-69.8, 25.2), (-61.7, 24.7), (-55.4, 11.6), (-48.4, 16.4),
         (-40.0, 24.9), (-32.3, 25.1), (-25.0, 24.8), (-18.0, 24.7), (-10.4, 25.0), (-2.8, 24.7), (4.5, 24.3),
         (12.3, 16.3), (19.8, 24.6), (27.6, 25.2), (34.9, 25.0), (42.0, 23.6), (49.2, 24.9), (57.6, 24.6),
         (64.2, 17.0), (71.4, 19.8), (78.9, 24.4), (87.0, 24.8), (93.6, 17.4)]
# the bays that keep an arch: bay i lies between piers i and i+1; which tiers stand
ARCHES = {1: (1,), 2: (1, 2), 3: (2,), 4: (0,), 5: (0,), 6: (1,), 7: (2,), 8: (2,), 9: (2,), 10: (1, 2), 11: (1, 2),
          12: (0, 1, 2), 13: (0,), 14: (0, 1), 15: (0, 1, 2), 16: (0, 1, 2), 17: (0, 1, 2), 18: (0, 1), 19: (0, 1, 2),
          20: (1,), 21: (1,), 22: (1,), 23: (2,), 24: (1,)}


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def low(x, z, d=1.5):
    return min(gy(x + i, z + j) for i in (-2.5, 0, 2.5) for j in (-3, 0, 3)) - d


def bands(y0, y1):
    """Cut a height at the changes of course: (from, to, brick?), the granite in two halves."""
    out, k = [], math.floor((y0 + 1.0) / BAND)
    while k * BAND - 1.0 < y1:
        y = k * BAND - 1.0
        g = (BAND - BRICK_H) / 2
        for a, b, br in ((y, y + g, 0), (y + g, y + 2 * g, 0), (y + 2 * g, y + BAND, 1)):
            a, b = max(a, y0), min(b, y1)
            if b - a > 0.05:
                out.append((a, b, br))
        k += 1
    return out


def shaft(x0, x1, z0, z1, y0, y1, r, faces="xXzZ", j=0.05):
    """A faced shaft: granite and brick courses, each a little out of line with the next."""
    for a, b, br in bands(y0, y1):
        d = r.uniform(-j, j, 4) + (0.03 if br else 0.0)
        c = (BRK if br else GRAN) * r.uniform(0.93, 1.05)
        A.bx(B_ if br else S_, x0 - d[0], x1 + d[1], a, b, z0 - d[2], z1 + d[3], c, faces + "Yy")


def rubble(x, y, z, hx, hz, n, r, h=(0.3, 1.1)):
    """The torn top of a pier: lumps of concrete with a stone or two and grass."""
    for _ in range(n):
        s = r.uniform(0.35, 0.8)
        u, w = r.uniform(-1, 1) * (hx - s * 0.7), r.uniform(-1, 1) * (hz - s * 0.7)
        A.boulder(M_, x + u, y, z + w, s, CORE * r.uniform(0.92, 1.06), int(r.integers(9999)), 6, (1, r.uniform(0.7, 1.3), 1))
    if r.random() < 0.6:
        A.clump(x + r.uniform(-0.6, 0.6), y + 0.45, z + r.uniform(-0.8, 0.8), 0.5, GRASS * r.uniform(0.9, 1.2), int(r.integers(9999)), 5, 0.7)


def torn(x, s, y, r, w=1.25):
    """The springer of a lost arch: brick rings that lean out of the pier and break off. s = side (+1 north)."""
    e = r.uniform(0.45, 0.8)
    R, t = 2.2, 0.62
    a = np.linspace(0, e, 4)
    xi = x + s * (HX - 0.04)
    inner = [(xi + s * R * (1 - math.cos(q)), y + R * math.sin(q)) for q in a]
    outer = [(xi, y + 0.0), (xi, y + (R + t) * math.sin(e) + 0.35)]
    c = BRK * r.uniform(0.95, 1.05)
    for z, n in ((w, 1), (-w, -1)):
        for p, q in zip(inner, inner[1:]):
            A.add(B_, [(*p, z), (*q, z), (outer[1][0], outer[1][1], z)], c, (0, 0, n))
    for p, q in zip(inner, inner[1:]):
        A.add(B_, [(*p, w), (*q, w), (*q, -w), (*p, -w)], c * 0.92, (s, -0.5, 0))
    p, q = inner[-1], outer[1]
    A.add(M_, [(*p, w), (*q, w), (*q, -w), (*p, -w)], CORE, (s * 0.4, 1, 0))
    A.bx(S_, *sorted((xi - s * 0.1, xi + s * 0.17)), y - 0.42, y - 0.02, -w - 0.1, w + 0.1, GRAN * 0.98, "xXzZYy")


def nest(x, y, z, r):
    with A.at(0, x, z):
        A.prism("tela", 0.6, 0.95, y, y + 0.7, NEST * r.uniform(0.9, 1.1), 9)
        A.prism("tela", 0.95, 0.55, y + 0.7, y + 0.82, NEST * 1.15, 9)
        if r.random() < 0.7:                                                           # a stork standing in it
            A.limb("tela", (-0.12, y + 0.82, 0), (-0.08, y + 1.35, 0), 0.03, 0.03, (0.75, 0.3, 0.2), 3)
            A.ball("tela", 0, y + 1.5, 0, 0.24, WHITE, 6, (1.5, 0.8, 0.8))
            A.ball("tela", -0.33, y + 1.48, 0, 0.14, (0.14, 0.14, 0.14), 5, (1.4, 0.6, 0.9))
            A.limb("tela", (0.25, y + 1.6, 0), (0.38, y + 2.0, 0), 0.06, 0.05, WHITE, 4)
            A.limb("tela", (0.38, y + 2.0, 0), (0.75, y + 1.92, 0), 0.05, 0.01, (0.78, 0.3, 0.2), 4)


def pier(x, z, yb, yt, r, tiers=TIER, nested=False):
    """One cross-shaped pier: the core and a buttress on each face, stepping back as it rises, the top broken."""
    cut = yt - r.uniform(0.3, 1.5)
    shaft(x - HX, x + HX, z - HZ, z + HZ, yb, cut, r)
    m = x + r.uniform(-0.5, 0.5)                                                       # the last courses, on one side only
    a, b = (x - HX, m) if r.random() < 0.5 else (m, x + HX)
    shaft(a, b, z - HZ * r.uniform(0.6, 1), z + HZ * r.uniform(0.6, 1), cut, yt, r)
    for s in (-1, 1):
        e = [yb, min(tiers[1], yt - 2.0), min(tiers[2] - 0.5, yt - r.uniform(0.6, 2.2))]
        for y0, y1, d in ((e[0], e[1], 0.95), (e[1], e[2], 0.6)):
            if y1 - y0 < 0.6:
                continue
            q = sorted((z + s * (HZ - 0.12), z + s * (HZ + d)))
            shaft(x - 0.82, x + 0.82, *q, y0, y1, r, "xX" + ("Z" if s > 0 else "z"), 0.04)
            # the weathered head of the buttress
            A.add(M_, [(x - 0.8, y1, z + s * (HZ + d)), (x + 0.8, y1, z + s * (HZ + d)), (x + 0.8, y1 + 0.55, z + s * HZ),
                       (x - 0.8, y1 + 0.55, z + s * HZ)], CORE, (0, 1, s * 0.5))
    rubble(x, cut, z, HX, HZ, 6, r, (0.2, 0.9))
    if nested:
        nest(x + (0.5 if a == m else -0.5), yt + 0.02, z, r)


def arch(xa, xb, ys, r, tier):
    """A brick arch between two piers with the masonry left on its back."""
    n, w = 12, 1.28
    xc, R = (xa + xb) / 2, (xb - xa) / 2
    t = 0.62
    an = np.linspace(math.pi, 0, n + 1)
    I = [(xc + R * math.cos(a), ys + R * math.sin(a)) for a in an]
    O = [(xc + (R + t) * math.cos(a), ys + (R + t) * math.sin(a)) for a in an]
    top = ys + R + t
    H = [top + (r.uniform(0.15, 0.7) if tier == 2 else r.uniform(0.05, 0.3)) for _ in an]
    c = BRK * r.uniform(0.96, 1.05)
    for z, s in ((w, 1), (-w, -1)):
        for i in range(n):
            A.add(B_, [(*I[i], z), (*I[i + 1], z), (*O[i + 1], z), (*O[i], z)], c * r.uniform(0.94, 1.05), (0, 0, s))
            p, q = O[i], O[i + 1]
            p, q = (max(p[0], xa), p[1]), (min(q[0], xb), q[1])
            A.add(M_, [(p[0], p[1], z - s * 0.06), (q[0], q[1], z - s * 0.06), (q[0], H[i + 1], z - s * 0.06), (p[0], H[i], z - s * 0.06)],
                  CORE * r.uniform(0.95, 1.04), (0, 0, s))
    for i in range(n):
        A.add(B_, [(*I[i], w), (*I[i + 1], w), (*I[i + 1], -w), (*I[i], -w)], c * 0.93, (-(I[i][0] - xc), -1, 0))
        p, q = max(O[i][0], xa), min(O[i + 1][0], xb)
        A.add(M_, [(p, H[i], w), (q, H[i + 1], w), (q, H[i + 1], -w), (p, H[i], -w)], CORE * 1.03, (0, 1, 0))
    for s, x in ((1, xa), (-1, xb)):                                                   # impost stones
        A.bx(S_, *sorted((x - s * 0.1, x + s * 0.17)), ys - 0.42, ys - 0.02, -w - 0.1, w + 0.1, GRAN * 0.98, "xXzZYy")
    if tier == 2 and r.random() < 0.8:
        A.clump(xc + r.uniform(-1, 1), top + 0.6, r.uniform(-0.6, 0.6), 0.5, GRASS, int(r.integers(9999)), 5, 0.6)


def arcade():
    r = np.random.default_rng(1993)
    nests = {0, 5, 9, 14, 18, 21, 25}
    for i, (x, t) in enumerate(PIERS):
        pier(x, 0.0, low(x, 0), t, r, nested=i in nests)
        for s, bay in ((-1, i - 1), (1, i)):                                           # torn springers where an arch fell
            have = ARCHES.get(bay, ())
            for k, y in enumerate(TIER):
                if k not in have and y + 2.2 < t and y - 1.5 > gy(x, 0) and 0 <= bay < 25:
                    torn(x, s, y, r)
    for i, tiers in ARCHES.items():
        for k in tiers:
            arch(PIERS[i][0] + HX - 0.03, PIERS[i + 1][0] - HX + 0.03, TIER[k], r, k)


def south_row():
    """The seven lone piers south of the railway (OSM way 202213494), turning towards the city."""
    r = np.random.default_rng(77)
    a, b = arr((-176.2, -0.2)), arr((-208.7, -26.8))
    d = b - a
    ang = math.atan2(d[1], d[0])
    for k, h in enumerate((13.2, 11.8, 12.4, 10.8, 13.0, 11.2, 9.6)):
        p = a + d * k / 6
        g = gy(*p)
        with A.at(-math.degrees(ang), float(p[0]), float(p[1]), g):
            t = (4.6, 9.4, 15.0)
            pier(0.0, 0.0, low(*p) - g, h, r, t, nested=k in (1, 4))
            for s in (-1, 1):
                if r.random() < 0.75 and h > 7.2:
                    torn(0.0, s, t[0], r)


def ruins():
    """The low walls beside the southern end: a round basin, a square one and a conduit on three brick arches."""
    r = np.random.default_rng(5)
    c0, R = arr((-85.0, -17.5)), 4.7
    n = 18
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        if 2.6 < a0 < 3.3:
            continue
        P = [c0 + q * arr((math.cos(a), math.sin(a))) for q, a in ((R, a0), (R, a1), (R - 0.7, a1), (R - 0.7, a0))]
        m = sum(P) / 4
        block(P, gy(*m) - 0.8, gy(*m) + r.uniform(0.9, 2.1), CORE * 1.08 * r.uniform(0.95, 1.05))
    x0, x1, z = -98.0, -89.5, -17.4
    y = max(gy(x0, z), gy(x1, z)) + 1.5
    m, h = (x0 + x1) / 2, (x1 - x0) / 2
    b = low(m, z, 0.5)
    al = [A.op(e, 1.5, y - 2.4, y - 1.2, 0.75) for e in (-2.6, 0, 2.6)]
    for w, a in ((0.35, 0.0), (0.35, 180.0)):
        with A.at(a, m, z):
            A.wall(M_, -h, h, y - 2.4, y, CORE * 1.08, w, al)
            for e in (-2.6, 0, 2.6):
                o = A.op(e, 1.5, y - 2.4, y - 1.2, 0.75)
                A.band(B_, o, 0.25, BRK, w + 0.03)
                A.recess(M_, o, 0.35, CORE, CORE, w, pane=False)
    A.bx(M_, x0, x1, y - 0.02, y + 0.12, z - 0.42, z + 0.42, CORE * 1.12, "xXzZYy")
    sq = [(-101.3, -18.0), (-97.6, -18.0), (-97.6, -14.6), (-101.3, -14.6)]
    for p, q in zip(sq, sq[1:] + sq[:1]):
        p, q = arr(p), arr(q)
        u = (q - p) / np.linalg.norm(q - p)
        v = arr((-u[1], u[0])) * 0.5
        block([p, q, q + v, p + v], low(*p, 0.3), gy(*p) + 0.8, CORE * 1.08)


def block(P, y0, y1, c):
    m = sum(arr(p) for p in P) / 4
    for p, q in zip(P, list(P[1:]) + [P[0]]):
        n = (arr(p) + arr(q)) / 2 - m
        A.add(M_, [(p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1])], c, (n[0], 0, n[1]))
    A.add(M_, [(p[0], y1, p[1]) for p in P], c * 1.05, (0, 1, 0))


def main():
    arcade()
    south_row()
    ruins()
    A.save(QID, vary=0.10, freq=0.25)


if __name__ == "__main__":
    main()
