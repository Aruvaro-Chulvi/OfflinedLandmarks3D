"""
Circo romano de Mérida (Q1984155) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the circus of Augusta Emerita, built outside the walls in the early 1st century AD (time of Tiberius),
restored under the sons of Constantine (337–340), in use until the 6th century; about 440 × 115 m, for some 30,000
spectators. What is left are its foundations: the track, the spina, the low remains of the stands, the carceres.
Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap: the site (way 152837480, 436 × 119 m), the wall of the track (ways 260581680 north and 260581678
  south), the two halves of the spina (ways 260581757 and 260581758, 104 m each, 8 m wide, a gap of 13 m between them)
  and the western meta (way 260581753), the block of the tribune on the north side (ways 260581677, 260581755), the
  outer wall of the southern stands with its buttresses (ways 260581675…261) and the short paired walls of the
  passages in the eastern curve (ways 260581739…750). All coordinates below are those ways in the model's axes.
- The heading follows the spina (267.8°): the façade with the carceres and the porta pompae faces west (+Z).
- What OSM lacks is read from the PNOA orthophoto (IGN, CC BY 4.0) in the model's axes: the bases left on the spina,
  the eastern meta, the cross walls of the northern stands, the comb of piers of the southern ones, the walls on the
  southern half of the eastern curve, the remains of the west end (carceres and porta pompae) and the hedge.
- Heights from photographs on Wikimedia Commons: the spina about 0.9 m, the northern stands 1.5–2.5 m of rubble
  masonry with earth between their walls, the southern ones a bank of earth on the hillside with low walls at its top.
- All the ground follows the IGN MDT05 (terrain.json): the track is flat, the hillside rises 3–5 m to the south.

Axes (docs/MODEL_SPEC.md): +Y up, the west end (carceres) faces +Z, +X to the south; origin in the gap in the middle
of the spina, y = 0 at the height of its top; the sand lies 0.8 m lower.

    python model_sources/Q1984155_circo_romano_de_merida.py   -> models/Q1984155/model.glb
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

QID = "Q1984155"
rng = np.random.default_rng(337)
arr = np.array
SAND = arr((0.83, 0.735, 0.585))       # dry grass on the sand
EARTH = arr((0.775, 0.625, 0.495))     # the reddish earth
RUB = arr((0.735, 0.67, 0.575))        # the masonry of dark stones
GRAN = arr((0.85, 0.80, 0.71))
GREY = arr((0.76, 0.755, 0.74))        # the gravel laid on the spina
HEDGE = arr((0.27, 0.36, 0.20))
M_ = "mamposter"
TH = terrain_height(QID)

OSM = {
    152837480: [(-39.26, 251.85), (-23.88, 261.77), (3.68, 263.16), (22.23, 262.81), (28.15, 259.98), (61.00, 244.27), (66.56, 229.37), (63.82, 193.65), (64.38, 160.97), (63.25, 96.40), (51.24, -136.64), (21.70, -164.31), (-2.09, -172.67), (-19.03, -166.35), (-43.26, -150.98), (-58.18, -124.55), (-60.44, -102.29), (-57.38, 25.92), (-56.67, 55.75), (-53.15, 202.93), (-52.74, 221.14), (-51.09, 230.32), (-48.65, 238.65), (-44.95, 246.28), (-39.26, 251.85)],
    260581680: [(39.41, 245.68), (31.27, 246.95), (23.12, 247.06), (12.83, 247.10), (3.39, 246.95), (-10.16, 245.36), (-22.70, 242.51), (-32.95, 238.34), (-37.86, 235.03), (-40.33, 229.55), (-41.91, 199.79), (-43.89, 139.59), (-44.00, 133.84), (-44.21, 123.41), (-44.31, 118.42), (-44.41, 113.51), (-44.39, 108.66), (-44.43, 102.85), (-45.01, 27.12), (-45.71, -116.65), (-44.38, -123.44), (-39.84, -131.19), (-33.35, -138.55), (-26.62, -143.93), (-21.19, -147.07)],
    260581678: [(39.41, 245.68), (46.71, 241.72), (52.12, 234.92), (54.06, 227.85), (52.11, 133.95), (48.91, 6.70), (45.63, -109.14), (42.64, -122.04), (37.95, -130.29), (32.88, -136.58), (24.81, -143.44), (16.64, -148.02), (6.45, -151.00)],
    260581757: [(-3.81, -7.76), (-4.29, -109.95), (-1.62, -108.17), (0.50, -108.09), (3.61, -110.26), (4.29, -5.62), (2.25, -7.68), (-1.37, -8.27), (-3.81, -7.76)],
    260581758: [(-4.37, 110.50), (-3.91, 6.70), (-1.07, 7.57), (1.21, 7.66), (4.00, 5.94), (3.90, 111.00), (1.54, 109.54), (-1.03, 109.29), (-4.37, 110.50)],
    260581753: [(-4.23, 117.11), (3.99, 116.62), (4.21, 119.76), (2.75, 121.57), (0.29, 122.51), (-2.23, 121.95), (-3.79, 120.73), (-4.23, 117.11)],
    260581677: [(-43.89, 139.59), (-44.00, 133.84), (-44.11, 128.63), (-44.21, 123.41), (-44.31, 118.42), (-44.41, 113.51), (-44.39, 108.66), (-44.43, 102.85), (-50.68, 102.98), (-53.50, 103.04), (-52.77, 139.77), (-49.79, 139.71), (-43.89, 139.59)],
    260581755: [(-49.79, 139.71), (-49.93, 134.07), (-50.06, 128.74), (-50.19, 123.24), (-50.31, 118.47), (-50.42, 113.54), (-50.55, 108.42), (-50.68, 102.98)],
    260581675: [(60.51, 227.01), (60.48, 225.39), (60.41, 222.42), (60.35, 219.41), (60.29, 216.44), (60.21, 213.08), (60.17, 211.22), (60.14, 210.05), (60.07, 206.75), (59.99, 203.10)],
    260581676: [(59.89, 189.29), (59.84, 187.95), (59.77, 185.46), (59.73, 184.35), (59.64, 181.68), (59.60, 180.36), (59.54, 178.37), (59.45, 175.67), (59.34, 172.04), (59.25, 169.20), (59.18, 167.17)],
    260581679: [(55.63, 97.07), (58.19, 97.18), (58.05, 93.66), (57.98, 91.78), (57.91, 90.11), (57.82, 87.71), (57.72, 85.41), (57.62, 82.62), (57.36, 76.09), (57.27, 73.55), (57.23, 72.76), (57.17, 71.38), (57.08, 68.92), (56.88, 63.93), (56.86, 63.50), (56.73, 60.01), (59.43, 59.69)],
    260581754: [(59.07, 152.31), (59.02, 150.27), (58.98, 148.72), (58.93, 147.01), (58.84, 143.88), (58.82, 143.07), (58.76, 140.81), (58.71, 139.13)],
    260581760: [(58.79, 135.77), (58.76, 134.71), (58.72, 132.37), (58.70, 131.40), (58.64, 128.59), (58.61, 126.77), (58.57, 125.43), (58.51, 122.06), (58.49, 120.97)],
    260581761: [(58.64, 116.98), (58.62, 116.10), (58.53, 112.20), (58.48, 110.25), (58.46, 109.33), (58.38, 106.35), (58.31, 103.25), (58.24, 100.32), (55.42, 100.27)],
    260581751: [(61.59, 187.04), (61.55, 185.36), (61.42, 180.35), (61.33, 177.23)],
    260581752: [(59.17, 162.86), (59.14, 159.64), (59.11, 156.04), (56.48, 156.19)],
    260581737: [(57.30, 206.88), (60.07, 206.75), (62.39, 206.73)],
    260581741: [(55.47, 106.35), (58.38, 106.35), (61.25, 106.40)],
    260581743: [(57.43, 169.13), (59.25, 169.20), (61.18, 169.22)],
    260581739: [(-18.76, -159.61), (-15.40, -160.61), (-11.78, -161.50)],
    260581740: [(-19.53, -160.93), (-16.04, -162.26), (-11.72, -163.06)],
    260581741: [(55.47, 106.35), (58.38, 106.35), (61.25, 106.40)],
    260581742: [(-34.32, -148.31), (-31.81, -150.75), (-29.39, -152.43)],
    260581743: [(57.43, 169.13), (59.25, 169.20), (61.18, 169.22)],
    260581744: [(-56.14, -47.08), (-56.72, -63.55), (-54.39, -64.82)],
    260581745: [(-28.26, -156.85), (-24.55, -158.65), (-21.55, -159.77)],
    260581746: [(-27.61, -155.48), (-24.28, -157.24), (-21.00, -158.62)],
    260581747: [(-37.07, -150.63), (-34.31, -153.00), (-30.78, -155.40)],
    260581748: [(-35.82, -149.61), (-33.22, -151.88), (-30.20, -153.86)],
    260581749: [(-17.78, -157.42), (-14.25, -158.58), (-11.44, -159.23)],
    260581750: [(-26.44, -153.94), (-23.64, -155.49), (-20.65, -156.62)],
}




def raw(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def G(x, z):
    """The ground: the MDT05, with the track level where the model of the terrain blurs the spina into it."""
    y = raw(x, z)
    if abs(x) < 38 and -150 < z < 225:
        k = min(1.0, (38 - abs(x)) / 8)
        t = min(y, float(np.interp(z, [-150, -135, -100, 100, 205, 225], [0.5, 0.0, -0.75, -0.8, -0.8, -0.3])))
        y = y * (1 - k) + t * k
    return y


def dens(pts, step):
    out = []
    for a, b in zip(pts, pts[1:]):
        a, b = arr(a, float), arr(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * i / n for i in range(n)]
    return out + [arr(pts[-1], float)]


def ruin(pts, t, h, c=None, step=1.7, amp=0.22, loose=0.25, base=None):
    """A ruined wall along a line, its top broken: h = height over the ground (number or function of x, z)."""
    c = RUB if c is None else c
    P = dens(pts, step)
    H = h if callable(h) else (lambda x, z: h)
    R, w = [], 0.0
    for i, p in enumerate(P):
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        d = d / (np.linalg.norm(d) or 1)
        n = arr((-d[1], d[0]))
        w = 0.55 * w + rng.normal(0, amp)
        g = G(*p) if base is None else base
        y = g + max(0.12, H(*p) + w)
        q = t / 2
        a, b = p + n * (q + rng.uniform(-0.08, 0.16)), p - n * (q + rng.uniform(-0.08, 0.16))
        R.append((a, b, g - 1.3, y, y + rng.uniform(-0.18, 0.1), n, d))
    for A_, B_ in zip(R, R[1:]):
        k = c * rng.uniform(0.9, 1.1)
        v = lambda p, y: (p[0], y, p[1])                                               # noqa: E731
        n = A_[5]
        A.add(M_, [v(A_[0], A_[2]), v(B_[0], B_[2]), v(B_[0], B_[3]), v(A_[0], A_[3])], k * 0.97, (n[0], 0, n[1]))
        A.add(M_, [v(A_[1], A_[2]), v(B_[1], B_[2]), v(B_[1], B_[4]), v(A_[1], A_[4])], k * 0.97, (-n[0], 0, -n[1]))
        A.up(M_, [v(A_[0], A_[3]), v(B_[0], B_[3]), v(B_[1], B_[4])], k * 1.05)
        A.up(M_, [v(A_[0], A_[3]), v(B_[1], B_[4]), v(A_[1], A_[4])], k * 1.02)
        if rng.random() < loose:
            m = (A_[0] + B_[1]) / 2 + n * rng.uniform(-0.25, 0.25) * t
            A.boulder(M_, m[0], min(A_[3], B_[4]) - 0.08, m[1], rng.uniform(0.22, 0.5), c * rng.uniform(0.92, 1.12), int(rng.integers(9999)), 6)
    for e, s in ((R[0], -1), (R[-1], 1)):
        a, b, y0, y1, y2, n, d = e
        A.add(M_, [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y2, b[1]), (a[0], y1, a[1])], c, (d[0] * s, 0, d[1] * s))


def fill(x0, x1, z0, z1, h, c=None):
    """Earth kept between two walls of the stands: lumpy, h over the ground."""
    c = EARTH if c is None else c
    nx, nz = max(1, round(abs(x1 - x0) / 2.6)), max(1, round(abs(z1 - z0) / 3.2))
    Y = [[G(x0 + (x1 - x0) * i / nx, z0 + (z1 - z0) * j / nz) + h + rng.normal(0, 0.12) for i in range(nx + 1)] for j in range(nz + 1)]
    for j in range(nz):
        for i in range(nx):
            q = [(x0 + (x1 - x0) * (i + a) / nx, Y[j + b][i + a], z0 + (z1 - z0) * (j + b) / nz) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            k = c * rng.uniform(0.93, 1.07)
            A.up("suelo", [q[0], q[1], q[2]], k); A.up("suelo", [q[0], q[2], q[3]], k * 0.99)


# ── The ground ───────────────────────────────────────────────────────────────
SITE = [(-61.5, -132.0), (-60.0, -145.0), (-44.0, -164.0), (-20.0, -173.0), (0.0, -176.5), (22.0, -173.0), (44.0, -160.0), (57.0, -139.0), (61.0, -110.0), (61.5, -60.0), (62.2, 0.0), (63.5, 80.0),
        (65.0, 160.0), (66.0, 225.0), (62.0, 241.0), (47.0, 253.0), (30.0, 262.0), (0.0, 268.0), (-24.0, 266.0), (-42.0, 256.0), (-54.0, 236.0), (-57.0, 215.0), (-58.5, 100.0), (-59.0, 30.0)]


def span(z):
    xs = []
    for a, b in zip(SITE, SITE[1:] + SITE[:1]):
        if (a[1] - z) * (b[1] - z) <= 0 and a[1] != b[1]:
            xs.append(a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]))
    return min(xs), max(xs)


def track_edge(z):
    """Half-line between the pale track and the bare earth beside the stands."""
    if z < -108:
        r = 1 - ((z + 108) / -42) ** 2
        return -43 * math.sqrt(max(r, 0.0)), 44 * math.sqrt(max(r, 0.0))
    return (-42.5, 45.5) if z < 60 else (-41.5, 48.5) if z < 232 else (-34.0, 44.0)


def ground():
    zs = np.linspace(-176.0, 267.5, 96)
    n = 30
    rows = []
    for z in zs:
        a, b = span(z)
        rows.append([(a + (b - a) * i / n, z) for i in range(n + 1)])
    tone = rng.normal(0, 0.03, (n,))                                                   # the long streaks of the mowing
    for j in range(len(rows) - 1):
        for i in range(n):
            q = [rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]]
            x, z = (q[0][0] + q[2][0]) / 2, (q[0][1] + q[2][1]) / 2
            e0, e1 = track_edge(z)
            on = e0 < x < e1 and z < 241
            c = (SAND * (1 + tone[i]) if on else EARTH * 1.03) * rng.uniform(0.992, 1.008)
            if on and (x - e0 < 5 or e1 - x < 5):
                c = SAND * 1.05
            P = [(u, G(u, w) + 0.05, w) for u, w in q]
            A.up("suelo", [P[0], P[1], P[2]], c); A.up("suelo", [P[0], P[2], P[3]], c)


# ── The spina and its metae ──────────────────────────────────────────────────────
def prism_ring(ring, y0, y1, side, top, mat=M_, tmat="suelo"):
    r = [tuple(p) for p in ring]
    if A.ring_area(r) < 0:
        r = r[::-1]
    A.deck(tmat, r, y1, top)
    for a, b, L in A.sides(r):
        with A.side(a, b):
            n = max(1, round(L / 2.2))
            for i in range(n):
                A.rect(mat, -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n, y0, y1, side * rng.uniform(0.9, 1.08))


def spina():
    for k in (260581757, 260581758):
        ring = OSM[k][:-1]
        prism_ring(ring, -1.9, -0.05, RUB, GREY)
        r = ring if A.ring_area(ring) > 0 else ring[::-1]
        A.mould(M_, r, [(0.22, -0.95), (0.22, -0.52), (0.0, -0.48)], GRAN * 0.93)       # its base course
        for a, b, L in A.sides(r):                                                     # the stones of its edge
            with A.side(a, b):
                u = -L / 2
                while u < L / 2 - 0.4:
                    w = min(rng.uniform(1.2, 2.8), L / 2 - u)
                    if rng.random() < 0.8:
                        A.bx("arenisca", u, u + w - 0.05, -0.1, 0.02 + rng.uniform(0, 0.16), -rng.uniform(0.45, 0.7), 0.03, GRAN * rng.uniform(0.88, 1.05), "xXzZY")
                    u += w
    # what is left on it: bases of its monuments, seen from the air
    for z, w, d, h in ((-86, 1.6, 1.4, 0.35), (-50, 2.0, 1.6, 0.4), (-14.5, 1.8, 2.8, 0.75), (13.5, 2.9, 3.0, 0.8), (50.5, 1.3, 1.2, 0.4)):
        A.bx(M_, -0.3 - w / 2, -0.3 + w / 2, -0.1, h, z - d / 2, z + d / 2, RUB * 1.05, "xXzZY")
        A.bx("arenisca", -0.3 - w / 2 + 0.2, -0.3 + w / 2 - 0.2, h, h + 0.22, z - d / 2 + 0.2, z + d / 2 - 0.3, GRAN, "xXzZY")
    ruin([(-0.6, 28.8), (-0.6, 34.0)], 0.6, 0.35, step=1.0, base=-0.05)
    ruin([(-2.6, 68.0), (1.6, 68.0)], 0.6, 0.35, step=1.0, base=-0.05)
    for z, r, a0, a1 in ((-104.0, 2.4, 20, 200), (102.5, 1.9, -100, 90), (-33.0, 1.7, 0, 330), (-67.0, 1.8, 90, 350)):   # round basins
        ruin([(-0.3 + r * math.cos(t), z + r * math.sin(t)) for t in np.radians(np.linspace(a0, a1, 9))], 0.45, 0.22, step=2.0, amp=0.08, loose=0.05, base=-0.05)
    W = [(x, z) for x, z in OSM[260581753][:-1]]
    E = [(-0.7 + 4.9 * math.cos(t), -115.6 + 4.9 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 18, endpoint=False)]
    for ring, z in ((W, 119.2), (E, -116.4)):
        prism_ring(ring, -1.9, -0.35 if z > 0 else -0.25, RUB, EARTH)
        A.bx(M_, -1.7, 0.9, -0.5, 0.65, z - 0.9, z + 0.9, RUB * 1.02, "xXzZY")
        for dx in (-2.2, 1.4):
            A.boulder(M_, -0.4 + dx, -0.4, z + 0.3, 0.6, RUB, int(z) % 97 + int(dx * 10) + 50)
    A.bx(M_, -6.6, -4.4, -1.6, 0.15, 132.4, 135.0, RUB, "xXzZY")                         # a lone base on the track


# ── The northern stands ──────────────────────────────────────────────────────────
def north():
    inner = [p for p in OSM[260581680] if -130 < p[1] < 232]
    OX = lambda z: float(np.interp(z, [-128, -100, 0, 60, 140, 178, 228], [-58.4, -58.6, -56.6, -55.4, -53.4, -52.6, -50.6]))  # noqa: E731
    line = lambda f, a, b: [(f(z), z) for z in np.linspace(a, b, max(2, int(abs(b - a) / 12) + 1))]  # noqa: E731
    sz, sx = zip(*sorted((p[1], p[0]) for p in inner))
    X = lambda z: float(np.interp(z, sz, sx))  # noqa: E731
    # outer wall: thin and low to the east, a thick mass near the tribune; its openings are the old entrances
    for a, b, t, h in ((-124, -87, 1.3, 1.0), (-84.5, -49, 1.5, 1.25), (-46, -11.5, 1.4, 1.1), (-9, 26, 1.4, 1.2), (29.5, 60, 1.6, 1.4),
                       (62, 99.5, 1.9, 1.7), (103.5, 141, 2.3, 2.2), (142.4, 176.5, 2.2, 2.2), (180, 203, 1.8, 1.7), (205, 231, 1.5, 1.3)):
        ruin(line(OX, a, b), t, h, loose=0.45)
        if t > 1.7:
            ruin(line(lambda z: OX(z) + 3.0, a + 1.5, b - 1), 0.9, h - 0.35, loose=0.2)
    # podium: the wall of the track
    for a, b, h in ((-118, -50, 0.35), (-46, 24, 0.4), (30, 60, 0.6), (61, 100, 1.0), (103, 176.5, 1.45), (181, 214, 0.9)):
        ruin(line(X, a, b), 1.2, h + 0.35, loose=0.15)
    # cross walls: the entrances in pairs and the compartments
    for z, h in ((-124.5, 0.9), (-122.0, 0.8), (-86.6, 0.9), (-84.8, 0.9), (-48.6, 0.8), (-46.4, 0.8), (-11.2, 0.8), (-9.2, 0.8), (26.2, 0.9), (29.3, 0.9), (60.6, 1.1),
                 (63.8, 1.1), (99.4, 1.4), (103.6, 1.8), (176.8, 1.7), (181.0, 1.1), (204.0, 1.0)):
        ruin([(OX(z) + 0.6, z), (X(z) - 0.4, z)], 0.9, h, loose=0.15)
    for z in list(np.arange(66.8, 98, 4.0)) + list(np.arange(107.5, 175, 4.6)):
        ruin([(OX(z) + (3.4 if z > 103 else 3.2), z), (X(z) - 0.5, z)], 0.75, 1.0 if z < 100 else 1.62, step=2.4, amp=0.1, loose=0.08)
    for a, b, h in ((-120, -88, 0.35), (-83, -50, 0.4), (-45, -13, 0.35), (-8, 25, 0.4), (31, 59, 0.6), (64.5, 99, 0.7), (104, 176, 1.45), (182, 203, 0.7), (205, 229, 0.5)):
        for z in np.arange(a, b - 0.1, 12.8):
            z1 = min(z + 12.8, b)
            fill(OX(z) + 0.5, X(z) - 0.3, z, z1, h)


# ── The southern stands ──────────────────────────────────────────────────────────
def south():
    pod = [p for p in OSM[260581678] if p[1] < 236]
    ruin(pod[::1][0:6], 1.0, 0.35, step=2.4, amp=0.13, loose=0.2)
    for k in (260581675, 260581676, 260581679, 260581754, 260581760, 260581761, 260581751, 260581752, 260581737, 260581741, 260581743):
        ruin(OSM[k], 0.95, 0.75, loose=0.3)
    for z in list(np.arange(62, 98, 3.4)) + list(np.arange(101, 137, 3.2)) + list(np.arange(140, 152, 3.1)) + list(np.arange(168, 189, 2.9)) + list(np.arange(204, 228, 2.9)):
        x = float(np.interp(z, [60, 100, 230], [57.0, 58.2, 60.4]))
        ruin([(x - 2.6 - rng.uniform(0, 0.8), z), (x - 0.4, z)], 0.7, 0.42, step=1.6, amp=0.12, loose=0.2)
    for z0, z1 in ((62, 97), (104, 136), (170, 188), (206, 226)):
        ruin([(float(np.interp(z, [60, 230], [54.0, 57.4])), z) for z in (z0, (z0 + z1) / 2, z1)], 0.7, 0.32, loose=0.2)
    for z0, z1 in ((-103, -94), (-91, -62), (-47, -38)):                                 # what shows to the east
        ruin([(56.4 + (z0 + 100) * 0.005, z0), (56.6, z1)], 0.9, 0.5)
    for z in (-101, -96, -88, -80, -72, -44, -40):
        ruin([(53.4, z), (56.0, z)], 0.7, 0.35)
    for k in range(70):                                                                # loose stones on the slope
        z = rng.uniform(-110, 225)
        x = rng.uniform(49.5, 60)
        A.boulder(M_, x, G(x, z) - 0.05, z, rng.uniform(0.25, 0.6), RUB * rng.uniform(0.95, 1.12), 800 + k, 6)


# ── The eastern curve and the west end ─────────────────────────────────────────────
def ends():
    for k in (260581739, 260581740, 260581742, 260581745, 260581746, 260581747, 260581748, 260581749, 260581750):
        ruin(OSM[k], 0.75, 0.95, GRAN * 0.92, step=2.0, loose=0.15)
        ruin([(4.2 - x, z) for x, z in OSM[k]], 0.75, 0.75, GRAN * 0.92, step=2.0, loose=0.25)
    for s in (-1, 1):                                                                  # the bank of earth held by the outer line
        c = 1.6
        P = [(c + s * 46.0 * math.cos(t), -112.0 - 50.5 * math.sin(t)) for t in np.radians(np.linspace(12, 46, 8))]
        ruin(P, 0.8, 0.4, step=2.6, loose=0.25)
    for s in (-1, 1):                                                                  # porta triumphalis
        a, b = arr((-4.4 + s * 3.0, -151.0)), arr((-2.6 + s * 3.0, -170.0))
        ruin([tuple(a), tuple(b)], 0.9, 0.55, GRAN * 0.95, step=2.2, loose=0.2)
        A.bx("sillares", b[0] - 0.9, b[0] + 0.9, G(*b) - 1, G(*b) + 1.0, b[1] - 1.0, b[1] + 0.8, GRAN, "xXzZY")
    for P, t, h in (([(-49.4, 232.5), (-47.4, 238.5), (-43.0, 243.8), (-36.0, 248.0), (-29.0, 250.2), (-23.6, 252.2)], 1.3, 1.1),
                    ([(-28.6, 251.0), (-28.4, 255.4), (-24.8, 255.0), (-24.4, 252.4)], 0.8, 0.5), ([(9.4, 256.8), (17.0, 257.2), (28.0, 256.2)], 0.9, 0.5),
                    ([(-19.0, 261.4), (-9.0, 260.2)], 0.7, 0.3), ([(-1.0, 256.2), (4.6, 256.8)], 0.7, 0.3), ([(38.0, 244.8), (39.0, 249.4), (39.8, 253.2)], 1.1, 0.9),
                    ([(50.0, 238.4), (55.0, 240.6)], 0.7, 0.4), ([(-38.0, 240.4), (-26.0, 240.6)], 0.7, 0.3), ([(-26.0, 240.6), (-24.6, 250.0)], 0.7, 0.3)):
        ruin(P, t, h, step=1.6)
    for x, z in ((24.0, 251.2), (28.8, 250.8), (33.6, 250.2), (19.0, 251.4), (14.2, 251.6), (6.6, 245.0), (-33.0, 238.4)):
        A.bx("sillares", x - 0.65, x + 0.65, G(x, z) - 1, G(x, z) + rng.uniform(0.3, 0.7), z - 0.5, z + 0.5, GRAN * rng.uniform(0.92, 1.04), "xXzZY")


def green():
    """The hedge along the southern side."""
    P = dens([(60.2, -112.0), (60.6, -60.0), (61.4, 0.0), (62.8, 80.0), (64.2, 160.0), (65.2, 224.0), (61.4, 239.6)], 5.0)
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        g0, g1 = G(*a), G(*b)
        h = 1.9 + rng.uniform(-0.15, 0.2)
        k = HEDGE * rng.uniform(0.92, 1.12)
        for s in (1, -1):
            A.add("jardin", [(a[0] + s * 0.8, g0 - 0.4, a[1]), (b[0] + s * 0.8, g1 - 0.4, b[1]), (b[0] + s * 0.62, g1 + h, b[1]), (a[0] + s * 0.62, g0 + h, a[1])], k * 0.9, (s, 0.1, 0))
        A.up("jardin", [(a[0] - 0.62, g0 + h, a[1]), (a[0] + 0.62, g0 + h, a[1]), (b[0] + 0.62, g1 + h, b[1]), (b[0] - 0.62, g1 + h, b[1])], k * 1.1)


def main():
    ground()
    spina()
    north()
    south()
    ends()
    green()
    A.save(QID, vary=0.10, freq=0.22)


if __name__ == "__main__":
    main()
