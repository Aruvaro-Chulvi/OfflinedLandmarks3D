"""
Bent Pyramid of Sneferu, Dahshur (Q459608) — with its satellite pyramid, enclosure, causeway and valley temple.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: built for the pharaoh Sneferu (4th Dynasty, c. 2600 BC). Public domain.

What is modelled:
- The Bent Pyramid: base 188.6 m, 54°27′ up to 47.04 m and 43°22′ above; the smooth casing in slabs of stained Tura
  limestone, 1.8 m thick, with its broken edges; where it is gone (the foot, the corners, the top, scattered holes), the
  core of stepped blocks. The north entrance with its wooden stair and the west entrance.
- The satellite pyramid, the offering chapel with its two stelae, the remains of the enclosure, the causeway between its
  low walls and the valley temple in its court, on the real relief of the desert; fallen blocks, visitors, camels.
- Not modelled: the Red Pyramid (its own model), the huts and modern roads.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 11380838 (the pyramid as building parts: base 189.6 × 189.1 m, the bend at
  47.04 m with a 123.7 m square there) and way 39918834; way 39918838 (satellite pyramid), 73175513 (chapel),
  73225366 (necropolis = enclosure wall), 73175561 (track on the causeway), 73175626, 73175640, 835359224,
  73175633 and 73225433 (valley temple and its walls).
- Pyramid: en.wikipedia (base 188.6 m, 54°27′ to 47 m, 43°22′ above, 101.1 m today, 104.71 m originally;
  north entrance 11.80 m above the ground, west entrance at 33.32 m); satellite 52.8 m, 44°30′, 26 m
  originally, ~18 m today; valley temple 26.20 × 47.16 m, its front to the south.
- Where the casing is missing: from photographs on Wikimedia Commons (±20 %).
- Ground: AWS Terrain Tiles (SRTM 30 m) in terrain.json, read away from the pyramid: the court is levelled at
  y = 0; the causeway follows the desert down to the valley temple.

Axes (docs/MODEL_SPEC.md): +Y up, the north face (with the entrance) faces +Z (heading 0), +X points west.
Origin on the ground at the centre of the pyramid's base.

    python model_sources/Q459608_bent_pyramid.py   -> models/Q459608/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import box, fbm, merge, noise3, tube  # noqa: E402

QID = "Q459608"
CASING = (0.82, 0.77, 0.66)            # Tura limestone casing, grey-white weathered
CASING_D = (0.70, 0.60, 0.47)          # brown weathering blotches
CORE = (0.76, 0.62, 0.43)              # local yellow-brown core limestone
CORE_D = (0.64, 0.51, 0.35)
GRAVEL = (0.78, 0.68, 0.53)
MUD = (0.66, 0.55, 0.42)
DARK = (0.06, 0.05, 0.05)
WOOD = (0.36, 0.26, 0.17)
HALF = 188.6 / 2
TAN1 = math.tan(math.radians(54 + 27 / 60))
TAN2 = math.tan(math.radians(43 + 22 / 60))
YB = 47.04                               # the bend
HB = HALF - YB / TAN1                    # half-width at the bend
TOP = 101.1                              # height today
THICK = 1.8                              # casing thickness
def hw(y):
    """Half-width of the outer (casing) surface at height y."""
    y = np.asarray(y, float)
    return np.where(y <= YB, HALF - y / TAN1, HB - (y - YB) / TAN2)


rng = np.random.default_rng(2600)
GOUGE = [dict(w0=rng.uniform(22, 30), yt=rng.uniform(40, 47), up=rng.uniform(2.5, 4.5)) for _ in range(4)]
def gouge(corner, y, seed):
    """Width (m, along the face from the corner) where the casing is lost at that corner, at height y."""
    g = GOUGE[corner]
    y = np.asarray(y, float)
    low = g["w0"] * np.clip(1 - y / g["yt"], 0, 1) ** 0.9
    upper = g["up"] * (1 + 0.6 * np.clip((y - YB) / 40, 0, 1))
    w = np.maximum(low, np.where(y > YB - 3, upper, 1.2))
    wob = 1 + 0.35 * (fbm(np.stack([y * 0.0 + corner * 13.0, y, y * 0.0], -1).reshape(-1, 3), 0.12, seed, 2) - 0.5)
    return w * wob.reshape(w.shape)


def entrances():
    ms = []
    # north entrance, 11.8 m up in the middle of the north face, with the modern wooden stair
    ye = 11.8
    z = float(hw(ye + 0.5))
    ms.append(box(1.3, 1.25, 3.0, DARK).T(0, ye, z - 2.6))
    ms.append(box(3.2, 0.5, 2.6, CORE).T(0, ye - 0.5, z - 0.4))            # landing cut in the casing
    zs = z + 0.8
    steps = 16
    for i in range(steps):
        t = i / steps
        y = ye * t
        zz = zs + (1 - t) * 13.0
        ms.append(box(1.6, 0.12, 0.5, WOOD).T(0, y, zz))
    for sx in (-0.85, 0.85):
        ms.append(tube([(sx, 0.0, zs + 13.0), (sx, ye, zs)], 0.1, WOOD, seg=4))
        ms.append(tube([(sx, 1.0, zs + 13.0), (sx, ye + 1.0, zs)], 0.05, WOOD, seg=4))
    for k in range(4):                                                     # posts
        t = (k + 0.5) / 4
        ms.append(box(0.2, ye * (1 - t), 0.2, WOOD).T(-0.85, 0, zs + t * 13.0))
        ms.append(box(0.2, ye * (1 - t), 0.2, WOOD).T(0.85, 0, zs + t * 13.0))
    # west entrance, 33.32 m up on the west face (+x)
    yw = 33.32
    x = float(hw(yw + 0.5))
    ms.append(box(3.0, 1.25, 1.3, DARK).T(x - 2.6, yw, 0))
    return merge(ms)


SAT_C = (0.75, -174.4)
def chapel(cx, cz, w, d, h, seed):
    """Small offering chapel on the east side: low broken walls, an altar and two stela stumps."""
    r = np.random.default_rng(seed)
    ms = []
    t = 1.2
    for (x0, x1, z0, z1) in ((-w / 2, w / 2, d / 2 - t, d / 2), (-w / 2, w / 2, -d / 2, -d / 2 + t),
                             (-w / 2, -w / 2 + t, -d / 2, d / 2)):
        n = 3
        for i in range(n):
            if x1 - x0 > z1 - z0:
                a0, a1 = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
                ms.append(box(a1 - a0, r.uniform(0.6, h) + 2, z1 - z0, MUD).T((a0 + a1) / 2, -2, (z0 + z1) / 2))
            else:
                a0, a1 = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
                ms.append(box(x1 - x0, r.uniform(0.6, h) + 2, a1 - a0, MUD).T((x0 + x1) / 2, -2, (a0 + a1) / 2))
    ms.append(box(w - 1, 0.15, d - 1, GRAVEL).T(0, -0.05, 0))
    ms.append(box(1.6, 1.0, 2.6, CASING).T(-w / 2 + 4, 0, 0))                 # altar
    for zz in (-2.2, 2.2):                                                    # stela stumps
        ms.append(box(1.0, r.uniform(1.4, 2.4), 1.0, CASING).T(w / 2 - 3.5, 0, zz))
    return merge(ms).T(cx, 0, cz)


ENCLOSURE = [(153.0, 146.1), (-107.2, 147.8), (-157.0, 148.1), (-160.1, -152.5), (-46.1, -151.5), (-46.1, -207.0),
             (40.0, -207.0), (40.0, -154.5), (149.8, -153.5)]
CAUSE = [(-107.2, 147.8, 0.0), (-189.0, 196.0, -2.0), (-270.0, 245.0, -9.0), (-352.0, 294.0, -13.0),
         (-433.0, 342.0, -17.5), (-515.0, 391.0, -21.5), (-596.0, 440.0, -23.0), (-678.0, 488.4, -26.3)]
VALLEY_WALLS = [
    [(-682.2, 496.7), (-681.8, 485.5), (-731.0, 482.5), (-731.6, 501.6)],
    [(-682.5, 503.4), (-685.4, 570.0), (-723.7, 566.4)],
    [(-733.6, 564.4), (-731.7, 507.8)],
]
VALLEY_TEMPLE = (-707.0, 530.0, 26.2, 47.16)          # centre x, z, width (E–W), length (N–S)


STONE_L = (0.85, 0.78, 0.65)
TERRAIN = terrain_height(QID)
SAND2 = (0.85, 0.75, 0.57)


def relief(x, z):
    """The desert; the court is level."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    dx, dz = np.maximum(np.abs(x + 2) - 150, 0), np.maximum(np.abs(z + 20) - 175, 0)
    t = np.clip(1 - np.hypot(dx, dz) / 45, 0, 1)
    t = t * t * (3 - 2 * t)
    return TERRAIN(x, z) * (1 - t)


GROUND = E.Desert(relief, (-780.0, 210.0, -255.0, 615.0), 15.0)
Y = GROUND.y
SITE = [(168, 160), (172, -120), (150, -172), (60, -225), (-60, -226), (-172, -170), (-178, 130), (-150, 158), (-246, 214), (-420, 318), (-600, 426),
        (-672, 462), (-748, 462), (-752, 590), (-668, 588), (-660, 490), (-560, 428), (-380, 322), (-230, 232), (-96, 166), (20, 172)]


def lost_width(ci, y):
    """Casing lost at a corner (m along each face). Corner k lies between the faces k and k + 1."""
    return float(gouge({0: 0, 1: 3, 2: 2, 3: 1}[ci], y, 11 + ci))


def half(y):
    h = float(hw(y))
    return max(h, 0.05), max(h, 0.05)


def blotch(seed, c, d):
    def t(f, u, y):
        k = float(noise3(np.array([[f * 40 + u * 9.0, y * 0.11, seed]]), 0.7, int(seed))[0])
        m = float(noise3(np.array([[f * 40 + u * 26.0, y * 0.3, seed + 9]]), 0.7, int(seed) + 1)[0])
        w = np.clip((k - 0.50) * 3.2 + (m - 0.5) * 1.2 + np.clip((y - YB) / 60, 0, 0.5), 0, 1)
        return np.array(c) * (1 - w) + np.array(d) * w
    return t


def pyramid():
    inner = lambda y: tuple(max(v - THICK, 0.05) for v in half(y))
    cut = lambda ci, y: 0.5 * max(lost_width(ci, y) - THICK, 0)

    def push(f, u, y):
        h = inner(y)[0]
        d, ci = ((1 - u) * h, f) if u > 0 else ((1 + u) * h, (f - 1) % 4)
        g = max(lost_width(ci, y) - THICK, 0.1)
        return 0.5 * g * max(0, 1 - d / g) + (1.6 if f == 0 and abs(u * h) < 1.6 and 10.8 < y < 14 else 0)
    E.stepped("sillares", 0, 0, 0.0, inner, E.courses(TOP, 1.25, 0.95, 0.15, 3), CORE, seg=6.0, rough=0.8, corner=1.2, seed=3, push=push, lost=cut,
              tint=blotch(3, CORE, CORE_D), found=4.0)
    R = np.random.default_rng(8)
    lo = {f: np.interp(np.linspace(-1, 1, 200), np.linspace(-1, 1, 17), R.uniform(1.5, 8.5, 17)) for f in range(4)}
    hi = {f: np.interp(np.linspace(-1, 1, 200), np.linspace(-1, 1, 13), R.uniform(83, 93, 13)) for f in range(4)}
    bites = [(int(R.integers(4)), R.uniform(-0.8, 0.8), R.uniform(8, 80), R.uniform(1.2, 3.5), R.uniform(1.0, 2.6)) for _ in range(34)]

    def mask(f, u, y):
        i, h = int((u + 1) * 99.5), half(y)[0]
        if y < lo[f][i] or y > hi[f][i] or (f == 0 and abs(u * h) < 2.0 and 10.5 < y < 14.5) or (f == 1 and abs(u * h) < 1.8 and 32.5 < y < 36):
            return False
        d, ci = ((1 - u) * h, f) if u > 0 else ((1 + u) * h, (f - 1) % 4)
        return d > lost_width(ci, y) and not any(f == b[0] and abs((u - b[1]) * h) < b[3] and abs(y - b[2]) < b[4] for b in bites)
    ys = [0, 1.9, 3.6, 5.3, 7.0, 8.8, 10.7] + [14.3 + i * 2.52 for i in range(14)] + [YB + 2.4 * i for i in range(1, 20)] + [95.5, 98.5]
    ys = sorted(set([y for y in ys if abs(y - YB) > 0.9] + [YB]))
    E.casing("stone", 0, 0, 0.0, half, ys, 44, mask, blotch(7, STONE_L, CASING_D), THICK, 5, wob=0.12, bump=0.06, tone=0.035)
    for ci, (sx, sz) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        E.rocks("sillares", 42, lambda R: (sx * (HALF - 3 + R.normal(0, 7)), -0.1, sz * (HALF - 3 + R.normal(0, 7))), 1.7, CORE, 40 + ci)

    def place(R):
        o, t = E.FACES[int(R.integers(4))]
        d, s = HALF + R.exponential(4) - 0.5, R.uniform(-0.95, 0.95) * HALF
        return o[0] * d + t[0] * s, -0.1, o[1] * d + t[1] * s
    E.rocks("sillares", 170, place, 1.4, CORE, 49)
    E.rocks("sillares", 70, place, 1.2, STONE_L, 50)
    E.rocks("sillares", 10, lambda R: (R.normal(0, 0.9), TOP - 0.1, R.normal(0, 0.9)), 1.0, CORE, 51)


def satellite2():
    cx, cz = SAT_C
    t = math.tan(math.radians(44.5))
    E.stepped("sillares", cx, cz, 0.0, E.slopes(26.0, 26.0, t), E.courses(18.0, 1.1, 0.9, 0.2, 71), CORE, seg=4.5, rough=1.1, corner=3.2, seed=71, found=3.0,
              tint=lambda f, u, y: STONE_L if y < 5 and noise3(np.array([[f * 9 + u * 6, y * 0.3, 1.0]]), 0.9, 5)[0] > 0.56 else None)
    bx("stone", cx - 0.6, cx + 0.6, 1.1, 2.3, cz + 22, cz + 26.0, DARK, "ZxXY")
    E.rocks("sillares", 24, lambda R: (cx + R.normal(0, 3.5), 17.9, cz + R.normal(0, 3.5)), 1.5, CORE, 72)

    def place(R):
        o, k = E.FACES[int(R.integers(4))]
        d, s = 26.4 + R.exponential(3), R.uniform(-1, 1) * 27
        return cx + o[0] * d + k[0] * s, -0.1, cz + o[1] * d + k[1] * s
    E.rocks("sillares", 120, place, 1.3, CORE, 73)


def around():
    GROUND.sheet("suelo", SITE, SAND2, [[(84, 84), (-84, 84), (-84, -84), (84, -84)]], seed=5, var=0.11, freq=0.015)
    E.ruin("mamposteria", ENCLOSURE, 3.4, Y, 0.3, 1.4, CORE_D, 81, seg=9.0, closed=True, gap=0.16)
    A.mesh("mamposteria", chapel(-97.7, -4.5, 16.0, 17.0, 1.4, 61))
    # the causeway: a beaten way between low limestone walls
    P = [(c[0], c[1]) for c in CAUSE]
    GROUND.path("suelo", P, 5.4, 0.14, (0.90, 0.82, 0.66))
    for s in (-1, 1):
        L = []
        for a, b in zip(P, P[1:]):
            n = math.dist(a, b)
            q = (-(b[1] - a[1]) / n * 3.1 * s, (b[0] - a[0]) / n * 3.1 * s)
            L += [(a[0] + q[0], a[1] + q[1]), (b[0] + q[0], b[1] + q[1])]
        E.ruin("sillares", L, 1.1, Y, 0.35, 1.3, STONE_L, 90 + s, seg=9.0, gap=0.3)
    # the valley temple in its court
    for i, l in enumerate(VALLEY_WALLS):
        E.ruin("mamposteria", l, 2.0, Y, 0.6, 1.8, MUD, 100 + i, seg=7.0)
    cx, cz, w, d = VALLEY_TEMPLE
    y = max(Y(cx + sx * w / 2, cz + sz * d / 2) for sx in (-1, 1) for sz in (-1, 1)) + 0.3
    bx("sillares", cx - w / 2, cx + w / 2, y - 4, y, cz - d / 2, cz + d / 2, CASING_D)
    bx("losas", cx - w / 2 + 1, cx + w / 2 - 1, y, y + 0.14, cz - d / 2 + 1, cz + d / 2 - 1, (0.86, 0.79, 0.66), "Y")
    x0, x1, z0, z1 = cx - w / 2 + 1.2, cx + w / 2 - 1.2, cz - d / 2 + 1.2, cz + d / 2 - 1.2
    for i, l in enumerate(([(cx - 2, z0), (x0, z0), (x0, z1), (x1, z1), (x1, z0), (cx + 2, z0)], [(x0, z0 + 11), (cx - 1.6, z0 + 11)], [(cx + 1.6, z0 + 11), (x1, z0 + 11)],
                           [(x0, z1 - 14), (cx - 1.6, z1 - 14)], [(cx + 1.6, z1 - 14), (x1, z1 - 14)], [(cx - 5, z0), (cx - 5, z0 + 11)], [(cx + 5, z0), (cx + 5, z0 + 11)])):
        E.ruin("sillares", l, 2.2 if i == 0 else 1.3, y, 0.9, 3.0, STONE_L, 110 + i, seg=4.5, found=0.3)
    R = np.random.default_rng(3)
    for i in range(5):
        for k in range(2):
            bx("stone", cx - 9.6 + i * 4.5, cx - 8.4 + i * 4.5, y, y + R.uniform(0.6, 2.4), z1 - 8 + k * 4, z1 - 6.8 + k * 4, STONE_L)
    for _ in range(18):
        x, z = R.normal(0, 12), R.uniform(112, 150)
        O.visitor(x, Y(x, z), z, R)
    for i in range(3):
        E.camel(-70 + i * 4, 135 + R.uniform(-3, 3), 0.0, R.uniform(0, 360))


def main():
    around()
    pyramid()
    satellite2()
    A.mesh("madera", entrances())
    A.save(QID, SITE, vary=0.12, freq=0.03)


if __name__ == "__main__":
    main()
