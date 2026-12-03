"""
Bent Pyramid of Sneferu, Dahshur (Q459608) — with its satellite pyramid, enclosure, causeway and valley temple.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: built for the pharaoh Sneferu (4th Dynasty, c. 2600 BC). Public domain.

What is modelled:
- The Bent Pyramid: base 188.6 m square, the lower part at 54°27′ up to 47.04 m, then the upper part at
  43°22′ (the bend), 101.1 m high today (the apex, ~104.7 m, is lost). Most of the smooth Tura limestone
  casing is still in place: it is drawn as a separate shell 1.8 m thick over a stepped core of courses, and
  where the casing is gone the core shows — a band at the foot all round, the great gouges at the four corners
  of the lower part, a narrow strip along the corner edges of the upper part, and the top ~15 m. The north
  entrance 11.8 m up (with the modern wooden stair) and the west entrance 33.3 m up.
- The satellite pyramid 55 m to the south (52.8 m base, 44°30′, 26 m originally, ~18 m today: stepped core with
  a few patches of fine casing low on the faces), the offering
  chapel with its two stelae on the east side, the traces of the enclosure wall (with its southern annex round
  the satellite), the levelled court, the causeway running north-east (~665 m) to the valley temple and the low
  ruins of that temple in its walled court.
- Not modelled: the terrain itself, the Red Pyramid (~2 km north, its own model), the mastabas, modern roads.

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

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, tube, cap, walls, extrude, fbm, write_glb  # noqa: E402

# ── Colours ──────────────────────────────────────────────────────────────────
CASING = (0.82, 0.77, 0.66)            # Tura limestone casing, grey-white weathered
CASING_D = (0.70, 0.60, 0.47)          # brown weathering blotches
CORE = (0.76, 0.62, 0.43)              # local yellow-brown core limestone
CORE_D = (0.64, 0.51, 0.35)
LEDGE = (0.83, 0.71, 0.52)
SAND = (0.84, 0.74, 0.57)
GRAVEL = (0.78, 0.68, 0.53)
MUD = (0.66, 0.55, 0.42)
DARK = (0.06, 0.05, 0.05)
WOOD = (0.36, 0.26, 0.17)

# ── The pyramid's geometry ───────────────────────────────────────────────────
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

# corners: 0 (+x+z) NW, 1 (−x+z) NE, 2 (−x−z) SE, 3 (+x−z) SW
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


def face_point(f, s, y, inset=0.0):
    """Face f (0 +z, 1 −x, 2 −z, 3 +x), s in [−1, 1] along the face (−1 at the right-hand corner seen from
    outside... any consistent order), height y; pulled in towards the axis by inset metres (radially)."""
    h = hw(y)
    k = np.where(h > 1e-6, (h - inset) / np.maximum(h, 1e-6), 0.0)
    u, w = s * h * k, h * k
    if f == 0:
        X, Z = u, w
    elif f == 1:
        X, Z = -w, u
    elif f == 2:
        X, Z = -u, -w
    else:
        X, Z = w, -u
    return np.stack([X, np.broadcast_to(y, np.shape(X)), Z], -1)


# face f runs (s = +1 → −1) from corner f to corner f+1:  face 0 (+z): from +x+z (0) to −x+z (1), etc.
def casing_panel(f, y0s, y1s, na, nr, seed):
    """One panel of casing on face f between the rows y0s[i] and y1s[i] (per column), with the corner gouges
    cut back at each height. Returns (mesh, boundary loop of (s, y) pairs)."""
    ca, cb = f, (f + 1) % 4
    V, F = [], []
    A = np.linspace(0, 1, na + 1)
    grid = np.zeros((nr + 1, na + 1, 2))
    for j in range(nr + 1):
        t = j / nr
        for i, a in enumerate(A):
            y = y0s[i] + (y1s[i] - y0s[i]) * t
            h = float(hw(y))
            ga = float(gouge(ca, y, seed + ca)) if h > 1 else 0
            gb = float(gouge(cb, y, seed + cb)) if h > 1 else 0
            sa = 1 - min(ga, 0.48 * 2 * h) / max(h, 1e-6)        # s at corner a's gouge edge
            sb = -1 + min(gb, 0.48 * 2 * h) / max(h, 1e-6)
            grid[j, i] = (sa + (sb - sa) * a, y)
    P = face_point(f, grid[..., 0], grid[..., 1])
    W = na + 1
    V = P.reshape(-1, 3)
    for j in range(nr):
        for i in range(na):
            o = j * W + i
            F += [(o, o + W + 1, o + 1), (o, o + W, o + W + 1)]
    loop = [tuple(grid[0, i]) for i in range(na + 1)] + [tuple(grid[j, na]) for j in range(1, nr + 1)] + \
           [tuple(grid[nr, i]) for i in range(na - 1, -1, -1)] + [tuple(grid[j, 0]) for j in range(nr - 1, 0, -1)]
    return Mesh(V, F, CASING), loop


def lip(f, loop):
    """The edge of the casing: a strip from the outer surface in to the core (double-sided)."""
    L = np.array(loop + [loop[0]])
    a = face_point(f, L[:, 0], L[:, 1])
    b = face_point(f, L[:, 0], L[:, 1], inset=THICK + 0.15)
    V = np.vstack([a, b])
    n = len(L)
    Fc = []
    for i in range(n - 1):
        Fc += [(i, n + i, n + i + 1), (i, n + i + 1, i + 1), (i, n + i + 1, n + i), (i, i + 1, n + i + 1)]
    return Mesh(V, Fc, CASING)


def casing(seed=11):
    out = []
    r = np.random.default_rng(seed)
    na = 40
    for f in range(4):
        A = np.linspace(0, 1, na + 1)
        p = np.stack([A * 40 + f * 100, A * 0, A * 0], 1)
        ylo = 3.2 + 3.2 * fbm(p, 0.09, seed + f, 2) + r.uniform(0, 0.6, na + 1)
        yhi = 84.0 + 7.0 * fbm(p + 7, 0.07, seed + 10 + f, 2) + r.uniform(-0.8, 0.8, na + 1)
        lo, loop_lo = casing_panel(f, ylo, np.full(na + 1, YB), na, 14, seed)
        up, loop_up = casing_panel(f, np.full(na + 1, YB), yhi, na, 16, seed)
        out += [lo, up, lip(f, loop_lo), lip(f, loop_up)]
    m = merge(out)
    # colour: grey-white, brown blotches, the upper part more weathered and pitted
    v = m.v
    n1 = fbm(v, 0.035, seed + 31, 3)
    n2 = fbm(v, 0.11, seed + 37, 2)
    up = np.clip((v[:, 1] - YB + 5) / 25, 0, 1)
    blot = np.clip((n1 - 0.52) * 4.5 + (n2 - 0.5) * 1.2 + up * 0.75, 0, 1)
    base = np.array(CASING) * (0.93 + 0.1 * n2)[:, None]
    m.c = np.clip(base * (1 - blot[:, None] * 0.55) + np.array(CASING_D) * blot[:, None] * 0.55, 0, 1)
    return m


def courses():
    r = np.random.default_rng(5)
    ys, y = [0.0], 0.0
    while y < TOP - 1e-6:
        hk = (1.15 if y < YB else 0.85) + r.uniform(-0.12, 0.12)
        if y < YB < y + hk:
            hk = YB - y
        y = min(TOP, y + hk)
        if TOP - y < 0.3:
            y = TOP
        ys.append(y)
    return ys


def core(seed=3):
    """Stepped core courses: one chamfered, worn ring per course just inside the casing, the corners eaten back
    where the casing has gone (the gouges)."""
    r = np.random.default_rng(seed)
    ys = courses()
    rings = []
    for k in range(len(ys) - 1):
        yt = ys[k + 1]
        hc = float(hw(yt)) - THICK - 0.05
        ch = [min(0.55 * float(gouge(c, yt, 11 + c)), hc * 0.4) for c in range(4)]
        ch = [max(c * r.uniform(0.6, 1.0), 0.6) for c in ch]
        # corners in model x/z: 0 (+x+z), 1 (−x+z), 2 (−x−z), 3 (+x−z); ring counter-clockwise seen from above
        P = [(hc, -hc + ch[3]), (hc, hc - ch[0]), (hc - ch[0], hc), (-hc + ch[1], hc), (-hc, hc - ch[1]),
             (-hc, -hc + ch[2]), (-hc + ch[2], -hc), (hc - ch[3], -hc)]
        Q = []
        for i in range(len(P)):
            a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
            L = float(np.hypot(*(b - a)))
            Q.append(tuple(a))
            if i % 2 == 0:                                   # the long sides (the odd ones are the chamfers)
                nn = np.array([(b - a)[1], -(b - a)[0]]) / max(L, 1e-6)
                wear = 0.5 if L > 12 else 0.0
                for t in (0.2, 0.4, 0.6, 0.8):
                    q = a + (b - a) * (t + r.uniform(-0.05, 0.05)) - nn * r.uniform(0, wear)
                    Q.append(tuple(q))
        rings.append(np.array(Q))
    V, Fc, C = [], [], []
    N = len(rings[0])
    for k in range(len(rings)):
        yb = -4.0 if k == 0 else ys[k]
        yt = ys[k + 1]
        R = rings[k]
        shade = 0.88 + 0.16 * r.random()
        for i in range(N):
            a, b = R[i], R[(i + 1) % N]
            o = len(V)
            V += [(a[0], yb, a[1]), (b[0], yb, b[1]), (b[0], yt, b[1]), (a[0], yt, a[1])]
            Fc += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
            C += [np.array(CORE if yb > -0.5 else CORE_D) * shade] * 2 + [np.array(CORE) * shade] * 2
        U = rings[k + 1] if k + 1 < len(rings) else None
        if U is not None:
            for i in range(N):
                a, b, a2, b2 = R[i], R[(i + 1) % N], U[i], U[(i + 1) % N]
                o = len(V)
                V += [(a[0], yt, a[1]), (b[0], yt, b[1]), (b2[0], yt, b2[1]), (a2[0], yt, a2[1])]
                Fc += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
                C += [np.array(LEDGE)] * 4
    m = Mesh(np.array(V), np.array(Fc), np.array(C))
    topc = cap([tuple(q) for q in rings[-1]], TOP, LEDGE)
    # a few loose blocks on the broken top
    ms = [m, topc]
    hv = float(hw(TOP)) - THICK
    for i in range(7):
        s = r.uniform(0.8, 1.6)
        ms.append(box(s * 1.3, s * 0.8, s, CORE).R(0, r.uniform(0, 3), 0)
                  .T(r.uniform(-hv, hv) * 0.6, TOP - 0.2, r.uniform(-hv, hv) * 0.6))
    return merge(ms)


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


def ruin_pile(cx, cz, y, n, size, spread, seed, c=CORE_D):
    r = np.random.default_rng(seed)
    ms = []
    for _ in range(n):
        s = size * r.uniform(0.5, 1.2)
        ms.append(box(s * r.uniform(0.8, 1.6), s * r.uniform(0.5, 0.9), s, c)
                  .R(0, r.uniform(0, math.pi), 0).T(cx + r.normal(0, spread), y - 0.2, cz + r.normal(0, spread)))
    return ms


def rubble():
    """Fallen casing and core blocks at the foot, heaped at the corners."""
    ms = []
    for k, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        c = HALF + 3
        ms += ruin_pile(sx * c, sz * c, 0.0, 22, 1.4, 6.0, 40 + k)
    r = np.random.default_rng(49)
    for _ in range(60):
        f = r.integers(4)
        s = r.uniform(-0.9, 0.9) * HALF
        d = HALF + r.uniform(1, 9)
        x, z = [(s, d), (-d, s), (-s, -d), (d, -s)][f]
        b = r.uniform(0.6, 1.4)
        ms.append(box(b * 1.4, b * 0.7, b, CASING if r.random() < 0.4 else CORE_D).R(0, r.uniform(0, 3), 0)
                  .T(x, -0.2, z))
    return merge(ms)


# ── Satellite pyramid (stepped core, ruined top, some casing low on the faces) ─
SAT_C = (0.75, -174.4)


def satellite():
    cx, cz = SAT_C
    half, tan, top = 52.8 / 2, math.tan(math.radians(44.5)), 18.0
    r = np.random.default_rng(71)
    ms = []
    y, k = 0.0, 0
    prev = None
    while y < top - 1e-6:
        hk = 0.9 + r.uniform(-0.1, 0.1)
        yt = min(top, y + hk)
        a = half - yt / tan - 0.4 - r.uniform(0, 0.5)
        ch = r.uniform(0.6, 2.4 + yt * 0.15)
        ring = [(a, -a + ch), (a, a - ch), (a - ch, a), (-a + ch, a), (-a, a - ch), (-a, -a + ch), (-a + ch, -a),
                (a - ch, -a)]
        yb = -3.0 if k == 0 else y
        m = extrude(ring, yb, yt, CORE, top_c=LEDGE)
        m.c = np.clip(m.c * (0.9 + 0.15 * r.random()), 0, 1)
        ms.append(m)
        y, k = yt, k + 1
    ms += ruin_pile(0, 0, top, 10, 1.3, 4.0, 72)
    # north entrance 1.1 m up
    ms.append(box(1.1, 1.1, 2.0, DARK).T(0, 1.1, half - 1.6))
    # fallen casing blocks and rubble round the foot
    for k, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        ms += ruin_pile(sx * (half + 1.5), sz * (half + 1.5), 0.0, 8, 1.0, 3.0, 73 + k, c=CASING)
    m = merge(ms)
    # lighter, smoother fine-limestone patches left low on the faces
    v = m.v
    low = (v[:, 1] > 0.2) & (v[:, 1] < 5.5) & (fbm(v, 0.12, 77, 2) > 0.55)
    m.c = np.where(low[:, None], np.array(CASING) * 0.97, m.c)
    return m.T(cx, 0, cz)


# ── Chapels, enclosure, court ────────────────────────────────────────────────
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


def enclosure(seed=81):
    """Traces of the enclosure wall: a low, broken bank of limestone rubble 3.5 m wide."""
    r = np.random.default_rng(seed)
    ms = []
    P = np.array(ENCLOSURE)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        L = float(np.hypot(*(b - a)))
        d = (b - a) / L
        ang = math.atan2(-d[1], d[0])
        n = max(1, int(L / 9))
        for j in range(n):
            if r.random() < 0.18:
                continue
            m = a + d * L * (j + 0.5) / n
            h = r.uniform(0.4, 1.4)
            ms.append(box(L / n + 0.6, h + 2.0, r.uniform(3.0, 4.0), MUD if r.random() < 0.5 else CORE_D)
                      .R(0, ang, 0).T(m[0], -2.0, m[1]))
    return merge(ms)


def court():
    """The levelled court inside the enclosure: a sand-and-gravel floor at y = 0 with a skirt down."""
    hole = [(HALF, HALF), (-HALF, HALF), (-HALF, -HALF), (HALF, -HALF)]
    ring = ENCLOSURE[:1] + ENCLOSURE[2:]
    ms = [cap(ring, 0.0, SAND, holes=[hole]), walls(ring, -5.0, 0.0, GRAVEL)]
    m = merge(ms)
    k = 0.94 + 0.1 * fbm(m.v, 0.03, 5, 2)
    m.c = np.clip(m.c * k[:, None], 0, 1)
    return m


# ── Causeway and valley temple ───────────────────────────────────────────────
# ground levels (y, model metres) read from terrain.json along the causeway (see the docstring)
CAUSE = [(-107.2, 147.8, 0.0), (-189.0, 196.0, -2.0), (-270.0, 245.0, -9.0), (-352.0, 294.0, -13.0),
         (-433.0, 342.0, -17.5), (-515.0, 391.0, -21.5), (-596.0, 440.0, -23.0), (-678.0, 488.4, -26.3)]
VALLEY_Y = -26.5
VALLEY_WALLS = [
    [(-682.2, 496.7), (-681.8, 485.5), (-731.0, 482.5), (-731.6, 501.6)],
    [(-682.5, 503.4), (-685.4, 570.0), (-723.7, 566.4)],
    [(-733.6, 564.4), (-731.7, 507.8)],
]
VALLEY_TEMPLE = (-707.0, 530.0, 26.2, 47.16)          # centre x, z, width (E–W), length (N–S)


def causeway(seed=91):
    r = np.random.default_rng(seed)
    pts = []
    for i in range(len(CAUSE) - 1):
        a, b = np.array(CAUSE[i]), np.array(CAUSE[i + 1])
        n = max(1, int(np.hypot(*(b[:2] - a[:2])) / 10))
        for j in range(n):
            pts.append(a + (b - a) * j / n)
    pts.append(np.array(CAUSE[-1]))
    S = np.array(pts)
    hw_, bat, depth = 3.0, 2.0, 3.0
    V = []
    for i, p in enumerate(S):
        q = S[min(i + 1, len(S) - 1)] - S[max(i - 1, 0)]
        d = q[:2] / np.linalg.norm(q[:2])
        n = np.array([-d[1], d[0]])
        y = p[2] + 0.4
        V.append([(p[0] + n[0] * (hw_ + bat), p[2] - depth, p[1] + n[1] * (hw_ + bat)),
                  (p[0] + n[0] * hw_, y, p[1] + n[1] * hw_),
                  (p[0] - n[0] * hw_, y, p[1] - n[1] * hw_),
                  (p[0] - n[0] * (hw_ + bat), p[2] - depth, p[1] - n[1] * (hw_ + bat))])
    V = np.array(V)
    ms = []
    for k, c in ((0, SAND), (1, GRAVEL), (2, SAND)):
        VV, FF = [], []
        for i in range(len(S)):
            VV += [V[i, k], V[i, k + 1]]
        for i in range(len(S) - 1):
            o = 2 * i
            FF += [(o, o + 1, o + 3), (o, o + 3, o + 2)]
        ms.append(Mesh(VV, FF, c))
    # low limestone side walls, mostly under the sand
    for i in range(len(S) - 1):
        a, b = S[i], S[i + 1]
        d = b[:2] - a[:2]
        L = float(np.linalg.norm(d))
        d /= L
        n = np.array([-d[1], d[0]])
        ang = math.atan2(-d[1], d[0])
        mid = (a + b) / 2
        for sgn in (-1, 1):
            if r.random() < 0.6:
                h = r.uniform(0.3, 1.0)
                ms.append(box(L * r.uniform(0.5, 1.0), h + 1.0, 0.9, CASING)
                          .R(0, ang, 0).T(mid[0] + sgn * n[0] * (hw_ - 0.5), mid[2] - 0.6, mid[1] + sgn * n[1] * (hw_ - 0.5)))
    return merge(ms)


def valley_temple(seed=101):
    r = np.random.default_rng(seed)
    y0 = VALLEY_Y
    ms = []
    # walls of the court (OSM), low mud-brick and limestone traces
    for line in VALLEY_WALLS:
        P = np.array(line)
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            L = float(np.hypot(*(b - a)))
            d = (b - a) / L
            ang = math.atan2(-d[1], d[0])
            n = max(1, int(L / 8))
            for j in range(n):
                m = a + d * L * (j + 0.5) / n
                ms.append(box(L / n + 0.3, r.uniform(0.5, 1.6) + 2.0, 2.2, MUD).R(0, ang, 0).T(m[0], y0 - 2.0, m[1]))
    # the temple: 26.2 × 47.16 m, front to the south; outer walls 2–3 m, inner rooms lower, pillar stumps
    cx, cz, w, d = VALLEY_TEMPLE
    t = 2.4
    segs = [((-w / 2, -w / 2 + t), (-d / 2, d / 2)), ((w / 2 - t, w / 2), (-d / 2, d / 2)),
            ((-w / 2, w / 2), (d / 2 - t, d / 2)), ((-w / 2, -2.0), (-d / 2, -d / 2 + t)), ((2.0, w / 2), (-d / 2, -d / 2 + t))]
    # inner cross walls: the covered front section, the open court, the covered back section with pillars
    segs += [((-w / 2, -1.5), (-d / 2 + 11, -d / 2 + 12.4)), ((1.5, w / 2), (-d / 2 + 11, -d / 2 + 12.4)),
             ((-w / 2, -1.5), (d / 2 - 16, d / 2 - 14.6)), ((1.5, w / 2), (d / 2 - 16, d / 2 - 14.6))]
    for (x0, x1), (z0, z1) in segs:
        L = max(x1 - x0, z1 - z0)
        n = max(1, int(L / 6))
        for j in range(n):
            if x1 - x0 >= z1 - z0:
                a0, a1 = x0 + (x1 - x0) * j / n, x0 + (x1 - x0) * (j + 1) / n
                ms.append(box(a1 - a0 + 0.1, r.uniform(0.8, 2.8) + 2.0, z1 - z0, CASING).T(cx + (a0 + a1) / 2, y0 - 2, cz + (z0 + z1) / 2))
            else:
                a0, a1 = z0 + (z1 - z0) * j / n, z0 + (z1 - z0) * (j + 1) / n
                ms.append(box(x1 - x0, r.uniform(0.8, 2.8) + 2.0, a1 - a0 + 0.1, CASING).T(cx + (x0 + x1) / 2, y0 - 2, cz + (a0 + a1) / 2))
    ms.append(box(w - 1, 0.2, d - 1, GRAVEL).T(cx, y0 - 0.1, cz))
    for i in range(5):                                                        # pillar stumps of the back hall
        for k in range(2):
            ms.append(box(1.3, r.uniform(0.6, 2.0), 1.3, CASING).T(cx - 9 + i * 4.5, y0, cz + d / 2 - 9 + k * 4))
    return merge(ms)


FOOTPRINT = [(158.0, 152.0), (-104.0, 153.0), (-675.0, 494.0), (-676.0, 578.0), (-742.0, 574.0), (-741.0, 476.0),
             (-681.0, 476.0), (-681.0, 483.0), (-110.0, 142.6), (-164.0, 152.0), (-165.0, -157.0), (-50.0, -156.0),
             (-50.0, -212.0), (44.0, -212.0), (44.0, -158.0), (154.0, -158.0)]


def build():
    return [("pyramid_core", core()), ("pyramid_casing", casing()), ("entrances", entrances()), ("rubble", rubble()),
            ("satellite", satellite()), ("chapel", chapel(-97.7, -4.5, 16.0, 17.0, 1.4, 61)),
            ("enclosure", enclosure()), ("court", court()), ("causeway", causeway()), ("valley_temple", valley_temple())]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q459608"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in parts:
        k = 0.95 + 0.07 * fbm(m.v, 0.07, 7, 2)
        m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.9)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in FOOTPRINT]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
