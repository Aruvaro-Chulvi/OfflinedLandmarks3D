"""
Medina Azahara, Madinat al-Zahra (Q211252), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the palace-city of the caliphs Abd al-Rahman III and al-Hakam II (936–1010), excavated since 1911 and
partly rebuilt. Public domain.

What is modelled: the excavated palace on its terraces and the mosque below them. The ground follows the IGN terrain
model inside each terrace, with its retaining walls, and takes its colours from the PNOA orthophoto; the ruined walls,
hedges and trees come from OpenStreetMap (409 walls, saved in Q211252_osm.json, © OpenStreetMap contributors, ODbL);
the Hall of Abd al-Rahman III, the House of the Army, the portal of the House of Ya'far, the Great Portico and the
mosque are drawn from photographs (Wikimedia Commons; see meta.json) and the orthophoto.

Axes: +Y up, the front of the Hall faces +Z (163.1°), +X to 73.1°; origin at the centre of the Hall; y = 0 is the
upper garden at ground_at.

    python model_sources/Q211252_medina_azahara.py   -> models/Q211252/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import toledokit as T  # noqa: E402
from ground_fill import pnoa_colour, terrain_height  # noqa: E402
from meshkit import noise3  # noqa: E402

QID = "Q211252"
D = json.loads((Path(__file__).resolve().parent / "Q211252_osm.json").read_text("utf-8"))
TH = terrain_height(QID)
PH = pnoa_colour(QID, -205, -145, 172, 143, 0.5)
R = np.random.default_rng(936)
arr = np.array
STONE = arr((0.88, 0.80, 0.665))
PALE = arr((0.93, 0.87, 0.76))
WORN = arr((0.80, 0.735, 0.63))
RED = arr((0.78, 0.53, 0.42))
WHITE = arr((0.94, 0.93, 0.89))
PINK = arr((0.80, 0.70, 0.66))
BLUE = arr((0.66, 0.68, 0.70))
TILE = arr((0.66, 0.55, 0.45))
DARK = arr((0.13, 0.11, 0.10))
WOOD = arr((0.58, 0.54, 0.49))
DECK = arr((0.48, 0.36, 0.30))
BRICK = arr((0.80, 0.63, 0.51))
HEDGE = arr((0.21, 0.34, 0.16))
WATER = arr((0.22, 0.42, 0.40))
M_, C_, S_ = "mamposter", "arenisca", "sillares"

# ── The ground ───────────────────────────────────────────────────────────────────────────────────────────────
# (name, x0, x1, z0, z1, a, bx, bz): the plane of each terrace, y = a + bx·x + bz·z, fitted to the terrain model; the
# ground itself follows the terrain model within a metre of it. The first that contains a point gives its level.
TER = [
    ("anden", -16, 17, 13, 44, 1.0, 0, 0), ("salon", -22, 22, -12, 13, 1.0, 0, 0), ("salw", -145, -22, -12, 13, 2.0, 0, 0),
    ("sale", 22, 78, -12, 13, 1.6, 0, 0), ("garden", -78, 78, 13, 143, 1.276, 0.0069, -0.025), ("bajo", -180, -78, 13, 143, -4.21, 0.0131, -0.062),
    ("mide", -30, 78, -90, -12, 9.44, -0.0288, -0.0172), ("midw", -90, -30, -100, -12, 5.82, 0.0, -0.0991),
    ("west2", -145, -90, -60, -12, -2.53, -0.0703, -0.1066), ("west1", -145, -90, -100, -60, -20.87, -0.1161, -0.2909),
    ("yund", -5, 50, -125, -90, 11.8, 0, 0), ("yundw", -30, -5, -125, -90, -11.40, -0.2471, -0.2079), ("yunde", 50, 78, -125, -90, 8.04, -0.0854, -0.0704),
    ("north", -30, 78, -145, -125, -24.98, -0.0972, -0.3385), ("up2", -205, -30, -118, -100, 0.11, -0.0732, -0.1522),
    ("up1", -205, -30, -140, -118, -22.60, -0.0844, -0.3393), ("east", 78, 115, -130, 13, 7.21, -0.0577, -0.0582), ("talud", 78, 172, 13, 112, None, 0, 0),
]
FIXED = {"anden": 1.0, "salon": 1.0, "yund": 11.8}
OUT = [(-205, -140), (-30, -140), (-30, -145), (78, -145), (78, -130), (115, -130), (115, 13), (172, 13), (172, 112), (78, 112), (78, 143), (-180, 143), (-180, 13), (-145, 13), (-145, -100), (-205, -100)]
MOSQUE = [(118.5, 36.0), (166.5, 70.0), (146.0, 101.0), (97.5, 67.0)]
MOSQUE_Y = -10.6


def height(t, x, z):
    name, x0, x1, z0, z1, a, bx, bz = t
    if name in FIXED:
        return FIXED[name]
    if a is None:
        y = float(TH(x, z))
        cx, cz = 132, 68.5                                  # the levelled ground of the mosque
        u, v = ((x - cx) * 0.815 + (z - cz) * 0.58), (-(x - cx) * 0.58 + (z - cz) * 0.815)
        k = min(1, max(0, (max(abs(u) - 30.5, abs(v) - 20) + 1) / 9))
        return y * k + MOSQUE_Y * (1 - k)
    p = a + bx * x + bz * z
    i = 5.0
    y = float(TH(min(max(x, x0 + i), x1 - i), min(max(z, z0 + i), z1 - i)))
    return min(max(y, p - 1.1), p + 1.1)


def level(x, z):
    for t in TER:
        if t[1] <= x <= t[2] and t[3] <= z <= t[4]:
            return height(t, x, z)
    return None


def tone(x, z):
    """The colour of the ground, from the orthophoto, evened out and a little lighter."""
    g = np.linspace(-2.4, 2.4, 5)
    X, Z = np.meshgrid(x + g, z + g)
    c = np.median(PH(X, Z).reshape(-1, 3), axis=0)
    m = c.mean()
    k = min(1.12, max(0.72, m / 0.55))
    if c[1] > c[0] * 1.02:                                  # grass and bushes
        return arr((0.40, 0.44, 0.26)) * 0.6 + np.clip(c, 0.15, 0.7) * 0.4
    return arr((0.745, 0.67, 0.545)) * k * 0.7 + (m + (c - m) * 0.8) * 0.33


def ground():
    for t in TER:
        name, x0, x1, z0, z1 = t[:5]
        if name == "anden":
            xs, zs = [p[0] for p in POOL], [p[1] for p in POOL]
            A.tiled("losas", x0, x1, z0, z1, 1.0, PALE * 0.9, [(min(xs), max(xs), min(zs), max(zs))])
            for (p, q) in (((x1, z1), (x0, z1)), ((x1, z0), (x1, z1)), ((x0, z1), (x0, z0))):
                with A.side(q, p):
                    A.rect(M_, -math.dist(p, q) / 2, math.dist(p, q) / 2, -2.2, 1.0, WORN)
            continue
        nx, nz = max(1, round((x1 - x0) / 6.5)), max(1, round((z1 - z0) / 6.5))
        X, Z = np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1)
        if name == "garden":                                # the platform of the pool is a piece apart
            X = np.array(sorted(set(np.linspace(-78, -16, 11)) | set(np.linspace(-16, 17, 6)) | set(np.linspace(17, 78, 11))))
            Z = np.array(sorted(set(np.linspace(13, 44, 6)) | set(np.linspace(44, 143, 16))))
        H = arr([[height(t, x, z) for x in X] for z in Z])
        K = arr([[tone(min(max(x, x0 + 1), x1 - 1), min(max(z, z0 + 1), z1 - 1)) for x in X] for z in Z])
        V = [(x, H[j, i], z) for j, z in enumerate(Z) for i, x in enumerate(X)]
        n = len(X)
        F, G = [], []
        for j in range(len(Z) - 1):
            for i in range(n - 1):
                if name == "garden" and -16 <= X[i] < 17 and Z[j] < 44:
                    continue
                q = [j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1]
                c = arr([K[a // n, a % n] for a in q]).mean(0)
                green = c[1] > c[0] * 1.02
                (G if green else F).extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
        for mat, f in (("hormigon_tierra", F), ("jardin", G)):
            if f:
                m = A.Mesh(V, f, (1, 1, 1))
                m.c = K.reshape(-1, 3)[np.asarray(f)].mean(1)[:, None, :].repeat(3, 1) if np.asarray(m.c).ndim == 3 else K.reshape(-1, 3)
                A.mesh(mat, m)
        # its sides, where the ground beyond lies lower
        for (xa, za), (xb, zb), k in (((x0, z0), (x1, z0), nx), ((x1, z0), (x1, z1), nz), ((x1, z1), (x0, z1), nx), ((x0, z1), (x0, z0), nz)):
            ox, oz = (0, -0.6) if za == zb == z0 else (0, 0.6) if za == zb else (0.6, 0) if xa == x1 else (-0.6, 0)
            for i in range(k):
                p, q = (xa + (xb - xa) * i / k, za + (zb - za) * i / k), (xa + (xb - xa) * (i + 1) / k, za + (zb - za) * (i + 1) / k)
                a, b = height(t, *p), height(t, *q)
                e, f = level(p[0] + ox, p[1] + oz), level(q[0] + ox, q[1] + oz)
                edge = e is None or f is None
                e, f = (float(TH(*p)) if e is None else e), (float(TH(*q)) if f is None else f)
                if max(a - e, b - f) < 0.12 and not edge:
                    continue
                lo = -5.0 if edge else -0.4
                A.add(M_, [(p[0], a, p[1]), (q[0], b, q[1]), (q[0], min(b, f) + lo, q[1]), (p[0], min(a, e) + lo, p[1])], WORN * R.uniform(0.95, 1.05), (ox, 0, oz))
    P = POOL if A.ring_area(POOL) > 0 else POOL[::-1]
    A.deck("water", P, 0.15, WATER)
    for a, b, L in A.sides(P):
        with A.side(b, a):
            A.rect(C_, -L / 2, L / 2, 0.1, 1.0, WHITE * 0.95)
        with A.side(a, b):
            A.bx(C_, -L / 2, L / 2, 1.0, 1.12, 0, 0.7, WORN, "xXzZY")


POOL = [tuple(p) for p in D["pool"][0][1][:-1]]


# ── The ruins ────────────────────────────────────────────────────────────────────────────────────────────────
SALON, YUND, YAFAR = (-19.5, 19.5, -15.0, 14.0), (-2.5, 40.6, -121.0, -96.0), (-52.6, -50.4, -38.5, -26.5)
POR_C = arr((82.1, -70.7))
POR_D = arr((2.1, 36.0)) / math.hypot(2.1, 36.0)
BAY = 111.27 / 15


def in_box(x, z, b):
    return b[0] <= x <= b[1] and b[2] <= z <= b[3]


def skip(x, z):
    q = arr((x, z)) - POR_C
    return in_box(x, z, SALON) or in_box(x, z, YUND) or in_box(x, z, YAFAR) or (abs(q @ arr((POR_D[1], -POR_D[0]))) < 3.2 and abs(q @ POR_D) < 56)


def ruin_h(x, z, lo, hi):
    return lo + (hi - lo) * float(noise3(arr([[x, 0.0, z]]), 0.06, 7)[0])


def around(p, q, side=1.4):
    L = math.dist(p, q) or 1
    nx, nz = -(q[1] - p[1]) / L * side, (q[0] - p[0]) / L * side
    m = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    v = [level(*a) for a in (p, q, (m[0] + nx, m[1] + nz), (m[0] - nx, m[1] - nz))]
    return [a for a in v if a is not None]


def seg(p, q, t, y0, y1, c, mat=M_, ext=0.25):
    L = math.dist(p, q)
    if L < 0.05 or y1 - y0 < 0.05:
        return
    with A.side(p, q):
        A.bx(mat, -L / 2 - t * ext, L / 2 + t * ext, y0, y1, -t / 2, t / 2, c, "xXzZ")
        A.bx("stone" if mat == M_ else mat, -L / 2 - t * ext, L / 2 + t * ext, y0, y1, -t / 2, t / 2, c * 1.06, "Y")


def cut(P, step):
    out = [P[0]]
    for a, b in zip(P, P[1:]):
        n = max(1, math.ceil(math.dist(a, b) / step))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return out


def zone(x, z):
    if -20 <= x <= 50 and -92 <= z <= -40:
        return 1.6, 2.8
    if -90 <= x <= -30 and z < -12:                       # the houses, the best kept
        return 1.5, 3.4
    if -30 < x < -20:
        return 1.8, 3.2
    if z < -95:
        return 1.2, 2.8
    if z > 13:
        return 0.35, 0.9
    return 0.5, 1.7


def ruins():
    for wid, P in D["wall"]:
        P = [tuple(p) for p in P]
        m = (sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P))
        lv = [v for v in (level(*p) for p in P) if v is not None]
        if skip(*m) or not lv:
            continue
        lo, hi = zone(*m)
        if len(P) > 3 and P[0] == P[-1]:
            ring = P[:-1]
            ar = abs(A.ring_area(ring))
            per = sum(math.dist(a, b) for a, b in zip(P, P[1:]))
            if ar < 8.0 or 2 * ar / per < 1.6:            # a pier, or a wall drawn as an area
                e = 0.5 if ar < 8 else 0
                y1 = max(lv) + ruin_h(*m, lo + e, hi + e)
                c = STONE * R.uniform(0.9, 1.04)
                ring = ring if A.ring_area(ring) > 0 else ring[::-1]
                for a, b, L in A.sides(ring):
                    with A.side(a, b):
                        A.rect(M_, -L / 2, L / 2, min(lv) - 0.5, y1, c)
                A.deck("stone", ring, y1, c * 1.05)
                continue
        Q = cut(P, 6.0)
        for a, b in zip(Q, Q[1:]):
            v = around(a, b)
            if v:
                h = ruin_h((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, lo, hi)
                seg(a, b, 0.8, min(v) - 0.5, max(v) + (min(h, 0.9) if max(v) - min(v) > 1.5 else h), STONE * R.uniform(0.9, 1.04))
    for wid, P in D["city_wall"]:
        P = [tuple(p) for p in P]
        north = sum(p[1] for p in P) / len(P) < -100
        Q = cut(P, 6.0)
        for a, b in zip(Q, Q[1:]):
            v = around(a, b, 2.0)
            if v:
                seg(a, b, 1.7, min(v) - 1.0, max(v) + (ruin_h(*a, 2.2, 4.2) if north else 0.9), WORN * R.uniform(0.96, 1.05), S_ if north else M_)
    for wid, P in D["hedge"]:
        Q = cut([tuple(p) for p in P], 9.0)
        for a, b in zip(Q, Q[1:]):
            v = level((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if v is not None:
                seg(a, b, 0.9, v - 0.3, v + R.uniform(0.75, 1.0), HEDGE * R.uniform(0.9, 1.12), "jardin", 0.4)


# ── Arches ───────────────────────────────────────────────────────────────────────────────────────────────────
def face(mat, u0, u1, y0, y1, c, w, ops):
    """A wall face with openings whose sills stand on its foot; each opening takes the wall up to half way to the next."""
    ops = sorted(ops, key=lambda o: o["u"])
    cutu = [u0] + [(a["u"] + b["u"]) / 2 for a, b in zip(ops, ops[1:])] + [u1]
    if not ops:
        A.rect(mat, u0, u1, y0, y1, c, w)
    for o, a, b in zip(ops, cutu, cutu[1:]):
        P = [p for i, p in enumerate(T.outline(o)) if i == 0 or math.dist(p, T.outline(o)[i - 1]) > 1e-6]
        P[0], P[-1] = (P[0][0], y0), (P[-1][0], y0)
        A.flat(mat, [(a, y0)] + P + [(b, y0), (b, y1), (a, y1)], c, w)


def rough(u0, u1, y, t, c, mat=M_):
    """The broken top of a wall: a few courses more here and there."""
    u = u0
    while u < u1 - 0.8:
        w = min(R.uniform(1.0, 2.8), u1 - u)
        h = R.choice((0.0, 0.0, 0.25, 0.45, 0.8))
        if h:
            A.bx(mat, u, u + w, y - 0.02, y + h, -t / 2 + 0.04, t / 2 - 0.04, c * R.uniform(0.94, 1.03), "xXzZY")
        u += w


def voussoirs(o, t, w, c0, c1, n, foot):
    """The stones of an arch round an opening, two by two in their colours."""
    P = T.outline(o)
    top, u = o["P"][-1][0], o["u"]
    r = max(x for y, x in o["P"])
    cy = top - r
    lo = math.asin(max(-1, min(1, (foot - cy) / r)))
    a = np.linspace(math.pi - lo, lo, n + 1)
    I = [(u + r * math.cos(k), cy + r * math.sin(k)) for k in a]
    O = [(u + (r + t) * math.cos(k), cy + 0.1 * t + (r + t) * math.sin(k)) for k in a]
    for k in range(n):
        A.flat(C_, [I[k], I[k + 1], O[k + 1], O[k]], c1 if k % 2 else c0, w)


def column(u, y0, y1, w, c, r=0.15):
    A.prism("marmol", r, r * 0.92, y0 + 0.2, y1 - 0.38, c, 7, u, w, "")
    A.bx("marmol", u - r * 1.5, u + r * 1.5, y0, y0 + 0.2, w - r * 1.5, w + r * 1.5, WHITE * 0.95, "xXzZY")
    A.prism("marmol", r * 0.95, r * 1.75, y1 - 0.38, y1 - 0.06, WHITE * 0.96, 4, u, w, "")
    A.bx(C_, u - 0.3, u + 0.3, y1 - 0.06, y1 + 0.05, w - 0.3, w + 0.3, PALE, "xXzZyY")


def screen(a, b, y, t, h, groups, c=STONE, top=True, mat=M_):
    """A standing wall with through openings: groups = [(u, n, w, crown, colour of the shafts or None)], n arches side by
    side; the arches and their frames on both faces, columns under them."""
    L = math.dist(a, b)
    for s, (p, q) in enumerate(((a, b), (b, a))):
        with A.side(p, q):
            k = 1 if s == 0 else -1
            ops = []
            for u, n, w, cr, col in groups:
                g = [T.op("shoe", k * (u + (i - (n - 1) / 2) * (w + 0.42)), w, y, y + cr, 5) for i in range(n)]
                ops += g
                sp = y + cr - w * 0.58 - w * 0.29
                W = n * w / 2 + (n - 1) * 0.21 + 0.55
                for o in g:
                    voussoirs(o, 0.5 if n == 1 else 0.36, t / 2 + 0.05, PALE, PALE * 0.93, 13 if n == 1 else 9, sp + 0.1)
                for x0, x1, y0, y1 in ((-W - 0.16, -W, sp, y + cr + 0.75), (W, W + 0.16, sp, y + cr + 0.75), (-W, W, y + cr + 0.6, y + cr + 0.75)):
                    A.bx(C_, k * u + x0, k * u + x1, y0, y1, t / 2, t / 2 + 0.07, PALE, "xXZYy")
                if col is not None:
                    e = n * w / 2 + (n - 1) * 0.21
                    for i in range(n + 1):
                        v = -e + i * (w + 0.42) - 0.21 if 0 < i < n else (-e + 0.14 if i == 0 else e - 0.14)
                        column(k * u + v, y, sp + 0.02, t / 2 - 0.28, col[i % len(col)], 0.13)
            face(mat, -L / 2, L / 2, y, y + h, c, t / 2, ops)
            if s == 0:
                for o in ops:
                    T.reveal(C_, o, t, PALE * 0.85, None, t / 2, sill=WORN)
                A.bx("stone", -L / 2, L / 2, y, y + h, -t / 2, t / 2, c * 1.05, "xXY")
                if top:
                    rough(-L / 2, L / 2, y + h, t, c)


# ── The Hall of Abd al-Rahman III ────────────────────────────────────────────────────────────────────────────
def hip(x0, x1, z0, z1, y, h, ends, axis="x", c=TILE):
    Q = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)] if axis == "x" else [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]
    r0, r1 = A.hip("teja", Q, y, h, c * R.uniform(0.95, 1.05), ends)
    if math.dist(r0, r1) > 1:
        A.limb("teja", (r0[0], y + h, r0[1]), (r1[0], y + h, r1[1]), 0.16, 0.16, c * 1.08, 4)


def salon():
    F, zf, zm, zr = 1.0, 13.35, 5.0, -14.3
    with A.at(0, 0, zf):
        ar = [T.op("shoe", (k - 2) * 2.1, 1.62, F, F + 4.15, 6) for k in range(5)]
        sd = [T.op("shoe", s * 13.2, 1.55, F, F + 3.75, 6) for s in (-1, 1)]
        face(C_, -6.4, 6.4, F, 8.3, PALE, 0.03, ar)
        face(M_, -6.4, 6.4, 8.3, 9.5, STONE, 0, [])
        face(M_, -18.8, -6.4, F, 9.2, STONE, 0, [sd[0]])
        face(M_, 6.4, 18.8, F, 9.2, STONE, 0, [sd[1]])
        A.rect(M_, -18.8, 18.8, -2, F, STONE)
        for o in ar:
            T.reveal(C_, o, 1.0, PALE * 0.85, None, 0.03, sill=WHITE)
            voussoirs(o, 0.36, 0.08, PALE, RED * 1.12, 11, F + 2.75)
        A.rect("stone", -6.4, 6.4, F, 6.0, DARK, -3.2)
        A.up("losas", [(-6.4, F, -3.2), (6.4, F, -3.2), (6.4, F, 0), (-6.4, F, 0)], PALE * 0.6)
        for i in range(6):
            column((i - 2.5) * 2.1, F, F + 2.75, -0.35, (PINK, BLUE)[i % 2], 0.17)
        for x0, x1, y0, y1 in ((-6.1, 6.1, 5.75, 5.95), (-6.1, 6.1, 7.95, 8.2), (-6.1, -5.85, 3.6, 7.95), (5.85, 6.1, 3.6, 7.95)):
            A.bx(C_, x0, x1, y0, y1, 0.03, 0.14, PALE * 1.03, "xXZYy")
        for s, o in zip((-1, 1), sd):
            T.reveal(C_, o, 0.9, PALE * 0.8, DARK, 0, sill=WHITE)
            voussoirs(o, 0.5, 0.05, PALE, PALE * 0.92, 11, F + 2.3)
            for x0, x1, y0, y1 in ((-2.3, -2.05, F, 6.1), (2.05, 2.3, F, 6.1), (-2.3, 2.3, 6.1, 6.35)):
                A.bx(C_, s * 13.2 + x0, s * 13.2 + x1, y0, y1, 0, 0.09, PALE, "xXZYy")
    A.bx(M_, -18.8, 18.8, -2, 9.2, zm, zf, STONE * 0.98, "xXz")
    A.bx(M_, -16.1, 16.1, -2, 10.4, zr, zm, STONE * 0.97, "xXz")
    A.bx(M_, -16.1, 16.1, 9.2, 10.4, zr, zm, STONE * 0.97, "Z")
    # white cornices and tiles: one roof in three pieces over the front nave, five over the naves behind
    A.bx(C_, -11.3, 10.7, 9.4, 9.75, zm, zf + 0.25, WHITE, "xXzZy")
    hip(-11.5, 10.9, zm - 0.1, zf + 0.55, 9.75, 1.75, (0.1, 0.1))
    for x0, x1, e in ((-19.0, -11.5, (None, 0.1)), (10.9, 19.0, (0.1, None))):
        A.bx(C_, x0, x1, 9.0, 9.3, zm, zf + 0.1, WHITE, "xXzZy")
        hip(x0 - 0.2, x1 + 0.2, zm - 0.1, zf + 0.35, 9.3, 1.5, e)
    A.bx(C_, -16.35, 16.35, 10.15, 10.45, zr - 0.25, zm, WHITE, "xXzZy")
    w = 32.7 / 5
    for k in range(5):
        hip(-16.35 + k * w, -16.35 + (k + 1) * w, zr - 0.4, zm + 0.9, 10.45, 1.5, (None, None), "z")
    A.bx("losas", -18.8, 18.8, 0.7, F + 0.05, zf, zf + 1.1, WHITE * 0.95, "xXZY")
    # what stands of the pavilion across the pool: a tall pier and its columns
    y = level(-9, 50)
    A.bx(M_, -11.2, -8.6, y - 0.5, y + 6.6, 48.6, 51.0, STONE * 0.97, "xXzZY")
    A.bx(M_, -11.0, -9.2, y + 6.6, y + 7.2, 48.8, 50.6, STONE * 0.93, "xXzZY")
    for x, z in ((-11.8, 52.2), (-11.8, 54.6), (9.2, 50.0)):
        A.prism("marmol", 0.25, 0.22, y - 0.2, y + 3.6, BLUE, 8, x, z)


# ── The House of the Army ────────────────────────────────────────────────────────────────────────────────────
def army():
    Y = 11.95
    A.deck("ladrill", [(-1, -96.5), (24, -96.5), (24, -119.5), (-1, -119.5)], Y - 0.03, BRICK)
    for x0, x1, z0, z1 in ((8.6, 27.5, -96.4, -90.8), (23.9, 28.0, -119, -96.4)):
        A.bx("madera", x0, x1, Y - 0.3, Y + 0.05, z0, z1, WOOD, "xXzZY")
    A.bx("losas", -6.5, 45, Y - 0.4, Y - 0.06, -90.2, -85.2, WHITE * 0.92, "xXzZY")
    seg((-1.2, -119.3), (39.6, -119.3), 1.2, Y - 1, Y + 6.0, STONE)
    with A.side((-1.2, -119.3), (39.6, -119.3)):
        rough(-20, 20, Y + 6.0, 1.2, STONE)
    three = (PINK, BLUE)
    screen((-0.6, -118.7), (-0.6, -97.0), Y, 1.1, 5.6, [(-1.5, 1, 2.3, 4.6, None)])
    for x in (7.3, 15.4, 23.4):
        screen((x, -118.7), (x, -98.0), Y, 1.1, 6.3 if x < 20 else 5.9, [(-7.0, 3, 1.25, 4.3, three), (-1.0, 1, 2.7, 5.2, None), (4.8, 3, 1.25, 4.3, three)])
    screen((-1.2, -97.5), (24.0, -97.5), Y, 1.1, 6.5, [(-8.5, 2, 1.55, 4.7, three), (-0.2, 3, 1.35, 4.6, three), (8.0, 3, 1.35, 4.6, three)])
    for x in (31.0, 39.0):
        for z in (-117.6, -110.8, -105.2, -99.4):
            h = R.uniform(2.4, 3.9)
            A.bx(M_, x - 0.6, x + 0.6, Y - 0.5, Y + h, z - 1.1, z + 1.1, STONE * R.uniform(0.92, 1.03), "xXzZY")
    for x in (0.6, 5.6, 13.6, 21.6, 29.7, 36.8, 44.9):    # the piers of the front on the courtyard
        A.bx(M_, x - 0.7, x + 0.7, Y - 0.8, Y + R.uniform(1.1, 2.2), -92.1, -90.6, STONE * R.uniform(0.92, 1.03), "xXzZY")


def yafar():
    y = level(-56, -33) + 0.12
    A.bx("losas", -62.6, -52.2, y - 0.6, y, -40.0, -25.6, PALE * 0.98, "xXzZY")
    a, b = (-51.6, -38.2), (-51.6, -27.0)
    screen(a, b, y, 1.0, 7.0, [(0.0, 3, 1.3, 3.75, (PINK, PINK * 0.95))])
    with A.side(a, b):                                    # the carved panel, three metres above the arches
        for x0, x1, y0, y1 in ((-3.6, -2.95, 0.6, 6.5), (2.95, 3.6, 0.6, 6.5), (-2.95, 2.95, 5.9, 6.5), (-2.95, 2.95, 4.55, 5.2)):
            A.bx("stone", x0, x1, y + y0, y + y1, 0.5, 0.6, WHITE * (0.97, 0.95, 0.9), "xXZYy")
        A.rect("stone", -2.95, 2.95, y + 5.2, y + 5.9, PALE * 0.95, 0.53)


# ── The Great Portico ────────────────────────────────────────────────────────────────────────────────────────
def portico():
    base = 6.15
    d, half = POR_D, 1.15
    a, b = POR_C - d * 2.5 * BAY, POR_C + d * 2.5 * BAY
    H = [8.2, 8.5, 9.5, 8.5, 8.1]
    for s, (p, q) in enumerate(((a, b), (b, a))):
        k = 1 if s == 0 else -1
        with A.side(tuple(p), tuple(q)):
            for i in range(5):
                u = k * (i - 2) * BAY
                o = T.op("shoe", u, 4.5, base, base + 7.6, 9) if i == 2 else T.op("round", u, 4.4, base, base + 6.4, 7)
                face(S_, u - BAY / 2, u + BAY / 2, base, base + H[i], STONE, half, [o])
                if i == 2:
                    voussoirs(o, 0.95, half + 0.05, PALE, RED * 1.06, 25, base + 4.1)
                else:
                    voussoirs(o, 0.85, half + 0.05, PALE, RED * 1.06, 21, base + 4.2)
                A.bx(C_, u - BAY / 2, u + BAY / 2, base + H[i] - 0.45, base + H[i] - 0.2, half, half + 0.18, PALE, "xXZYy")
                for v in (-1, 1):
                    A.bx(C_, u + v * 2.45 - 0.35, u + v * 2.45 + 0.35, base + 3.95, base + 4.2, half - 0.3, half + 0.12, PALE, "xXZYy")
                if s == 0:
                    T.reveal(C_, o, 2 * half, STONE * 0.86, None, half, sill=WORN)
                    A.bx("stone", u - BAY / 2, u + BAY / 2, base, base + H[i], -half, half, STONE * 1.03, "xXY")
                    rough(u - BAY / 2, u + BAY / 2, base + H[i], 2 * half, STONE)
            for j in range(6):                             # the buttresses between the arches
                u = k * (j - 2.5) * BAY
                h = (7.0, 8.6, 9.7, 9.7, 8.4, 6.6)[j]
                A.bx(S_, u - 1.05, u + 1.05, base - 2.5, base + h, half - 0.05, half + 0.75, STONE * 0.97, "xXZY")
    for j in range(16):                                    # the stumps of the other ten bays
        if 5 <= j <= 10:
            continue
        c = POR_C + d * (j - 7.5) * BAY
        y = level(*c)
        if y is None:
            continue
        p, q = c - d * 1.4, c + d * 1.4
        seg(tuple(p), tuple(q), 2.9, y - 1.5, y + R.uniform(0.9, 2.2), STONE * R.uniform(0.92, 1.03), S_, 0)
        e = c + d * BAY
        if j not in (4, 15):
            seg(tuple(q), tuple(e - d * 1.4), 2.3, y - 1.5, y + 0.3, WORN, M_, 0)
    # the walkways of the visit
    y = level(66, -80)
    for x0, x1, z0, z1 in ((61.5, 63.0, -95.5, -71.5), (61.5, 69.2, -96.8, -95.5), (67.7, 69.2, -95.5, -67.0), (52.5, 63.0, -72.0, -70.5), (52.5, 54.0, -70.5, -64)):
        A.bx("hierro", x0, x1, y - 0.6, y + 0.35, z0, z1, DECK, "xXzZY")


def mosque():
    """The Aljama mosque: its walls as they stand, the court with its palms, the traces of the five naves."""
    P, y = MOSQUE, MOSQUE_Y
    mix = lambda a, b, t: (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)          # noqa: E731
    A_, B_, C2, D_ = P
    a1, a2 = mix(A_, B_, 0.42), mix(D_, C2, 0.42)          # between the court and the prayer hall
    for p, q, t, h0, h1, n in ((A_, a1, 1.1, 1.2, 2.2, 5), (a1, B_, 1.1, 0.5, 0.9, 6), (B_, C2, 1.6, 0.8, 1.6, 6), (C2, a2, 1.1, 0.7, 1.3, 6), (a2, D_, 1.1, 1.0, 1.8, 5), (D_, mix(D_, A_, 0.36), 1.1, 1.6, 2.3, 2), (mix(D_, A_, 0.56), A_, 1.1, 1.8, 2.6, 3), (a1, a2, 0.7, 0.25, 0.4, 5)):
        for i in range(n):
            e, f = mix(p, q, i / n), mix(p, q, (i + 1) / n)
            lo = min(level(*e), level(*f), y)
            seg(e, f, t, lo - 0.8, y + R.uniform(h0, h1), STONE * R.uniform(0.92, 1.03))
    B2, C3 = mix(B_, A_, -0.07), mix(C2, D_, -0.07)        # the passage behind the qibla
    seg(B2, C3, 1.2, y - 3, y + 1.2, STONE * 0.97)
    for t in (0.2, 0.4, 0.6, 0.8):                         # the traces of the naves
        e, f = mix(a1, a2, t), mix(B_, C2, t)
        seg(e, f, 0.6, y - 0.4, y + 0.14, PALE, C_)
    m0, m1 = mix(D_, A_, 0.36), mix(D_, A_, 0.46)          # the door with its stump of minaret, and two piers of the court
    c = mix(mix(D_, A_, 0.52), mix(C2, B_, 0.52), 0.07)
    A.prism(S_, 2.3, 2.3, y, y + 1.5, STONE, 8, *c)
    for s, t in ((0.86, 0.10), (0.16, 0.13)):
        c = mix(mix(D_, A_, s), mix(C2, B_, s), t)
        seg((c[0] - 0.9, c[1] - 0.6), (c[0] + 0.9, c[1] + 0.6), 1.8, y - 0.3, y + 2.6, STONE * 0.97, M_, 0)
    for i, (x, z) in enumerate(((117.5, 52.5), (122, 56), (125.5, 59), (111.5, 62), (115, 64.5), (120, 68.5), (125, 73), (131.5, 63))):
        palm(x, z, y, R.uniform(4.5, 7.0), 700 + i)


# ── Trees ────────────────────────────────────────────────────────────────────────────────────────────────────
def palm(x, z, y, h, seed):
    r = np.random.default_rng(seed)
    t = arr((x + r.normal(0, 0.25), y + h, z + r.normal(0, 0.25)))
    A.limb("madera", (x, y - 0.3, z), t, 0.34, 0.27, (0.50, 0.42, 0.33), 6)
    A.clump(*t, 0.7, (0.42, 0.38, 0.20), seed, 5, 0.9)
    for tier, (n, L, up, dn) in enumerate(((8, 3.3, 0.3, 1.6), (7, 3.0, 1.2, 0.3))):
        for k in range(n):
            a = 2 * math.pi * (k + tier * 0.4) / n + r.normal(0, 0.1)
            d, s = arr((math.cos(a), 0, math.sin(a))), arr((-math.sin(a), 0, math.cos(a)))
            m, e = t + d * L * 0.5 + (0, up, 0), t + d * L * r.uniform(0.88, 1.1) + (0, -dn, 0)
            g = arr((0.33, 0.44, 0.20)) * r.uniform(0.85, 1.15)
            for q in (-1, 1):
                w = m + s * q * 0.55 - (0, 0.28, 0)
                A.up("jardin", [t, m, w], g)
                A.up("jardin", [m, e, w], g * 0.9)
                A.add("jardin", [t, m, w], g * 0.55, (0, -1, 0))
                A.add("jardin", [m, e, w], g * 0.5, (0, -1, 0))


def tree(x, z, y, h, r, c, seed):
    q = np.random.default_rng(seed)
    A.limb("madera", (x, y - 0.3, z), (x, y + h * 0.55, z), 0.05 * h, 0.03 * h, (0.38, 0.32, 0.25), 5)
    A.clump(x, y + h * 0.55, z, r, c, seed, 6, 0.75)
    A.clump(x + q.normal(0, 0.3) * r, y + h * 0.72, z + q.normal(0, 0.3) * r, r * 0.72, arr(c) * 1.08, seed + 1, 5, 0.8)


def cypress(x, z, y, h, seed):
    A.limb("madera", (x, y - 0.3, z), (x, y + h * 0.2, z), 0.2, 0.16, (0.36, 0.30, 0.24), 5)
    for k, (f, r) in enumerate(((0.16, 1.15), (0.42, 1.0), (0.68, 0.62))):
        A.clump(x, y + h * f, z, r, arr((0.17, 0.28, 0.15)) * (1 + 0.05 * k), seed + k, 5, h * 0.34 / r)


def trees():
    for i, (nid, x, z) in enumerate(D["tree"]):
        y = level(x, z)
        if y is None or in_box(x, z, SALON) or (x > 95 and z > 30):
            continue
        s = 300 + i * 7
        if -20 <= x <= 50 and -90 <= z <= -40:             # the courtyard: orange trees, a few palms among them
            if i % 4 == 0:
                palm(x, z, y, R.uniform(5, 8), s)
            else:
                tree(x, z, y, R.uniform(4.2, 5.4), R.uniform(2.3, 3.0), (0.24, 0.38, 0.17), s)
        elif z > 13 and i % 4 == 0:
            cypress(x, z, y, R.uniform(9, 13), s)
        elif z > 13:
            tree(x, z, y, R.uniform(4.5, 6), R.uniform(2.4, 3.6), (0.27, 0.36, 0.20), s)
        else:
            tree(x, z, y, R.uniform(5.5, 8), R.uniform(3.2, 4.8), (0.25, 0.33, 0.19), s)
    for i, (x, z) in enumerate(((-58, -131), (-49, -134), (-36, -131), (-27, -133), (-20, -137), (-12, -135), (-4, -139), (3, -137), (9, -140), (16, -138), (-70, -133), (-88, -131), (19, -128), (3, -127))):
        cypress(x, z, level(x, z), R.uniform(9, 14), 900 + 5 * i)


def main():
    ground()
    ruins()
    salon()
    army()
    yafar()
    portico()
    mosque()
    trees()
    A.save(QID, OUT, vary=0.1, freq=0.05)


if __name__ == "__main__":
    main()
