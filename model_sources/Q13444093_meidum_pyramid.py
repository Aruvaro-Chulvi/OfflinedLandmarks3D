"""
Meidum Pyramid (Q13444093), Meidum, Egypt — the «false pyramid» (el-Haram el-Kaddab), built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Fourth Dynasty of Egypt, c. 2600 BC — begun as a step pyramid (perhaps for Huni) and turned into a
true pyramid under Sneferu; its outer mantle collapsed or was robbed long ago. Public domain.

What is modelled:
- The tower: the three steps of the inner pyramid left standing, in courses of fine facing with the bands of rough core
  between them, the robbers' hole on the north face and the broken top.
- The mound of sand and chips round it, with the two cuts that show the smooth casing of the true pyramid, the stretch
  of core blocks laid bare on the north face, the entrance and its modern stair.
- The small mortuary temple with its two blank stelae, the causeway between its walls and spoil banks, the remains of
  the enclosure, mastaba M17, and the edge of the valley: canal, river, fields of crops, palms and sheds.
- Not modelled: the other mastabas of the necropolis, the satellite pyramid (traces), the modern huts.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 11493732 (outline ~144 m square, centre; the core parts give the half-widths of the
  steps: ±33 → ±24, ±19 → ±16, top ±10.7 m) and its building:parts; the pyramid is turned ~1° anticlockwise from
  true north on the OSM outline (heading 89°).
- Heights: 65 m today (en/es Wikipedia); the levels of the foot of the tower (~22 m), the first ledge (~50 m) and
  the second (~59.6 m) measured on a distant photograph scaled by those 65 m (±2 m); the widths measured on the
  same photograph agree with OSM (foot ~58 m wide). Original: base 147 m, 93.5 m, 51°50′; E2 faces 75°
  (de.wikipedia). Entrance on the north face 18.5 m up (de.wikipedia). Temple 9 × 9.18 m (de.wikipedia).

Axes (docs/MODEL_SPEC.md): +Y up, the east face (temple and causeway) faces +Z (heading 89°), +X points north
(359°), so the entrance is on the +X face. Origin on the ground at the centre of the pyramid.

    python model_sources/Q13444093_meidum_pyramid.py   -> models/Q13444093/model.glb (+ footprint in meta.json)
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
from meshkit import Mesh, fbm, noise3  # noqa: E402

QID = "Q13444093"
CORE = (0.72, 0.62, 0.48)              # rough core masonry where the facing is gone
CORE_D = (0.62, 0.53, 0.40)
FACING = (0.84, 0.75, 0.60)            # smooth facing of the steps (fine local limestone)
CASING = (0.86, 0.79, 0.65)            # Tura limestone casing of the true pyramid (E3)
MUD = (0.70, 0.60, 0.46)               # mud floor of the causeway, mudbrick
BRICK = (0.62, 0.52, 0.40)
DARK = (0.07, 0.06, 0.05)
WOOD = (0.36, 0.27, 0.18)
WATER = (0.33, 0.42, 0.38)
FIELD = (0.36, 0.52, 0.24)             # green fields of the valley
FIELD_2 = (0.47, 0.58, 0.28)
FIELD_D = (0.30, 0.44, 0.20)
HEADING = 89.0
def P(e, n):
    """Local metres east/north of the origin (29.3883704, 31.1571287) -> model (x, z)."""
    h = math.radians(HEADING)
    return (-e * math.cos(h) + n * math.sin(h), e * math.sin(h) + n * math.cos(h))


COT = 1 / math.tan(math.radians(75.0))
STEPS = [(10.0, 50.0, 31.0 + 12.0 * COT), (50.0, 59.6, 19.0), (59.6, 65.0, 10.4)]
TOWER_FOOT = 22.0
def rough_band(y):
    """Where the facing of the step is gone and the rough core shows (from the photographs)."""
    return (TOWER_FOOT - 2 <= y <= 28.5) or (34.5 <= y <= 39.5) or (56.5 <= y <= 59.6) or y >= 62.5


E3_HALF = 73.5                         # base of the true pyramid (147 m)
TAN_E3 = math.tan(math.radians(51 + 50 / 60))
MOUND = [(29.0, 25.0), (33.0, 22.5), (38.0, 21.2), (44.0, 19.6), (51.0, 17.4), (57.0, 15.0), (62.0, 12.3),
         (66.0, 9.6), (70.0, 6.4), (73.0, 3.6), (76.0, 1.2), (79.0, 0.15), (82.0, 0.0)]
CUT_E_W = 9.0                          # half-width of the floor of the east cut
CUT_N_Z, CUT_N_W = 3.0, 6.5            # centre (z) and half-width of the north cut
N_LANDING = 19.6
EXT = 84.0
def sq_dist(X, Z, p=4.0):
    return (np.abs(X) ** p + np.abs(Z) ** p) ** (1 / p)


def mound_h(X, Z):
    d = sq_dist(X, Z)
    md = np.array([m[0] for m in MOUND]); mh = np.array([m[1] for m in MOUND])
    h = np.interp(d, md, mh)
    q = np.stack([X, np.zeros_like(X), Z], -1).reshape(-1, 3)
    n = (fbm(q, 0.035, 71, 3).reshape(X.shape) - 0.5)
    n2 = (fbm(q, 0.12, 72, 2).reshape(X.shape) - 0.5)
    h = h + (3.0 * n + 0.8 * n2) * np.clip(h / 6.0, 0, 1)
    # the rubble shoulder on the north side, into which the north cut was dug
    north = np.clip((X - np.abs(Z)) / 8.0 + 0.5, 0, 1)
    h = h + 5.0 * np.exp(-((d - 57.0) / 8.0) ** 2) * np.exp(-((Z - CUT_N_Z) / 22.0) ** 2) * north
    return np.maximum(h, 0.0)


def casing_h(d):
    return np.clip((E3_HALF - d) * TAN_E3, 0, None)


def mound_field(X, Z):
    """The height of the mound above the plateau, and a code per point: 0 rubble, 1 casing, 2 cut floor."""
    h = mound_h(X, Z)
    code = np.zeros(X.shape, int)
    # east cut: the floor in front of the casing, the casing exposed up to 10 m, steep rubble sides
    side = np.clip(np.abs(X) - CUT_E_W, 0, None) * 0.85
    cas = casing_h(Z)
    base = np.where(cas <= 10.0, cas, 10.0 + (E3_HALF - 10.0 / TAN_E3 - Z) * 0.9)
    he = base + side
    east = (Z > np.abs(X)) & (Z > 40)
    m = east & (he < h)
    code[m & (np.abs(X) <= CUT_E_W + 0.5) & (cas > 0.2) & (cas <= 10.0)] = 1
    code[m & (cas <= 0.2) & (side <= 0.4)] = 2
    h = np.where(m, he, h)
    # north cut: the casing exposed up to the entrance, a landing above it
    sideN = np.clip(np.abs(Z - CUT_N_Z) - CUT_N_W, 0, None) * 1.1
    casN = casing_h(X)
    hn = np.minimum(casN, N_LANDING) + sideN
    north = (X > np.abs(Z)) & (X > 40)
    m = north & (hn < h)
    code[m & (np.abs(Z - CUT_N_Z) <= CUT_N_W + 0.5) & (casN > 0.2) & (casN < N_LANDING - 0.1)] = 1
    h = np.where(m, hn, h)
    return h, code




STONE = (0.84, 0.75, 0.59)
SAND2 = (0.84, 0.72, 0.55)
TERRAIN = terrain_height(QID)


def rel(x, z):
    return TERRAIN(np.asarray(x, float), np.asarray(z, float))


CW_Z0, CW_Z1 = E3_HALF + 9.18, E3_HALF + 9.18 + 210.0
M17 = [P(115, 85), P(166, 86), P(165, 191), P(115, 190)]
CANAL = [P(346, -155), P(411, 30), P(422, 90), P(472, 390)]
RIVER = [P(552, -72), P(520, -56), P(501, -42), P(481, -9), P(475, 21), P(476, 60), P(515, 251), P(528, 359)]
VX0, VX1, VDEPTH = -160.0, 200.0, 150.0


def line_z(line, x):
    o = sorted(line)
    return float(np.interp(x, [p[0] for p in o], [p[1] for p in o]))


SITE = [(-130, -128), (-40, -140), (90, -132), (205, -120), (212, 60), (204, 185), *[(x, line_z(CANAL, x) - 3.8) for x in range(200, -161, -20)],
        (-150, 260), (-136, 150), (-140, 20)]


def relief(x, z):
    """The desert, with the spoil banks of the excavation along the causeway."""
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    q = np.stack([x.ravel(), 0 * x.ravel(), z.ravel()], 1)
    n = fbm(q, 0.06, 91, 2).reshape(x.shape)
    d = np.abs(x)
    b = np.interp(d, [3.4, 4.4, 6.0, 8.4, 11.0, 13.6, 16], [0, 0.9, 1.9, 2.3, 1.6, 0.5, 0]) * (0.5 + n) * np.clip((CW_Z1 + 6 - z) / 30, 0, 1) * np.clip((z - CW_Z0 + 4) / 8, 0, 1)
    return rel(x, z) + b


GROUND = E.Desert(relief, (-170.0, 220.0, -150.0, 590.0), 4.0)
Y = GROUND.y


# ── The tower ────────────────────────────────────────────────────────────────
def tower():
    R = np.random.default_rng(17)
    for k, (yb, yt, hb) in enumerate(STEPS):
        half = lambda y, hb=hb: (hb - y * COT, hb - y * COT)                            # noqa: E731

        def push(f, u, y, k=k, yb=yb, hb=hb):
            Yy, h = y + yb, u * hb
            d = 0.0
            if rough_band(Yy):                                                      # the core shows in bands between the facings
                d = 0.5 + 0.9 * float(noise3(np.array([[f * 30 + h * 0.3, Yy, 1.0]]), 0.9, 6)[0])
            if k == 0 and f == 1 and abs(-h - 6.0) < 4.6 and 34.6 < Yy < 40.8:      # the robbers' hole on the north face
                d += 2.6
            if k == 0 and f == 3 and abs(h + 9.0) < 0.9 and 30.4 < Yy < 31.8:
                d += 1.5
            return d

        def tint(f, u, y, yb=yb, hb=hb):
            Yy = y + yb
            n = float(noise3(np.array([[f * 30 + u * hb * 0.12, Yy * 0.16, 2.0]]), 0.9, 8)[0])
            c = np.array(CORE if rough_band(Yy) else FACING) * (1.10 - 0.26 * n)
            return c * (0.94, 0.92, 0.90) if f in (1, 2) else c
        n = yt - yb
        E.stepped("sillares", 0, 0, yb, half, E.courses(n, 1.0, 0.9, 0.12, k), FACING, seg=2.9, rough=0.13, corner=0.9 + 0.5 * k, seed=20 + k, push=push, tint=tint, found=0.6 if k else 1.0, deep=0.9)

    def ledge(Q):
        k = int(Q.integers(2))
        e = STEPS[k + 1][2] + Q.uniform(0.2, 1.8)
        o, t = E.FACES[int(Q.integers(4))]
        s = Q.uniform(-1, 1) * e
        return o[0] * e + t[0] * s, STEPS[k][1], o[1] * e + t[1] * s
    E.rocks("sillares", 60, ledge, 1.1, CORE, 3)
    E.rocks("sillares", 30, lambda Q: (Q.uniform(-7.5, 7.5), STEPS[2][1] - 0.1, Q.uniform(-7.5, 7.5)), 1.7, CORE, 4)
    zh, yh = 6.0, 36.0                                                              # blocks left in the hole
    for _ in range(26):
        y = R.uniform(yh - 1.2, yh + 3.4)
        x = STEPS[0][2] - (y - 10) * COT - 1.9
        bx("sillares", x - 1, x + R.uniform(0, 0.9), y, y + 0.7, zh + R.uniform(-4, 3), zh + R.uniform(-4, 3) + 1.1, np.array(CORE_D) * R.uniform(0.8, 1.1))


# ── The mound, the casing under it and the core that shows through ───────────
PATCH = ((-46.0, -14.0), (48.0, 68.0))               # z and x of the stretch of core laid bare west of the north cut


def core_h(x):
    return max(0.0, (E3_HALF - 4.2 - x) * TAN_E3)


def heights():
    step = 2.0
    n = int(2 * EXT / step)
    xs = np.linspace(-EXT, EXT, n + 1)
    X, Z = np.meshgrid(xs, xs)
    H, code = mound_field(X, Z)
    (z0, z1), (x0, x1) = PATCH
    k = np.clip(np.minimum(Z - z0, z1 - Z) / 7, 0, 1) * np.clip(np.minimum(X - x0, x1 + 6 - X) / 4, 0, 1)
    dug = np.maximum(0.0, np.minimum(H, (E3_HALF - 9.5 - X) * TAN_E3 * 0.92))
    return xs, X, Z, np.where(code == 0, H * (1 - k) + dug * k, H), code


def mound2():
    xs, X, Z, H, code = heights()
    n = len(xs) - 1
    V = np.stack([X.ravel(), (H + rel(X, Z)).ravel(), Z.ravel()], 1)
    a, b = fbm(V, 0.09, 81, 3), fbm(V, 0.02, 82, 2)
    C = np.array(SAND2) * (0.90 + 0.16 * a + 0.08 * b)[:, None]
    st = np.clip((fbm(V, 0.15, 83, 2) - 0.52) * 6, 0, 1) * np.clip(H.ravel() / 4, 0, 1)
    C = C * (1 - 0.16 * st[:, None])
    e = np.clip((84 - np.maximum(np.abs(V[:, 0]), np.abs(V[:, 2]))) / 12, 0, 1)[:, None]                 # the same sand as the plain at its edge
    C = C * e + np.outer(1 + 0.24 * (noise3(V, 0.02, 5) - 0.5), SAND2) * (1 - e)
    F = []
    for j in range(n):
        for i in range(n):
            if max(abs(xs[i]), abs(xs[i + 1]), abs(xs[j]), abs(xs[j + 1])) < 27:
                continue
            q = j * (n + 1) + i
            F += [(q, q + n + 1, q + 1), (q + 1, q + n + 1, q + n + 2)]
    A.mesh("suelo", Mesh(V, F, np.clip(C, 0, 1)))
    yy = lambda x, z: float(V[np.argmin((V[:, 0] - x) ** 2 + (V[:, 2] - z) ** 2), 1])    # noqa: E731

    def place(Q):
        while True:
            x, z = Q.uniform(-80, 80, 2)
            if max(abs(x), abs(z)) > 33 and not (abs(x) < 10 and z > 0) and not (abs(z - CUT_N_Z) < 8 and x > 0):
                return x, yy(x, z), z
    E.rocks("sillares", 380, place, 1.2, (0.76, 0.62, 0.45), 5)


def pyramid_foot():
    half = lambda y: (E3_HALF + 0.25 - y / TAN_E3,) * 2                                 # noqa: E731
    o = float(rel(0.0, E3_HALF))

    def mask(f, u, y):
        s = u * half(y)[0]
        return (f == 0 and abs(s) < CUT_E_W and y < 10.2) or (f == 1 and abs(-s - CUT_N_Z) < CUT_N_W and y < N_LANDING)
    R = np.random.default_rng(3)
    E.casing("stone", 0, 0, o, half, [-1.0] + [i * 0.95 for i in range(21)], 90, mask, CASING, 1.2, 4, wob=0.14, bump=0.1, tone=0.06)
    # the courses of the core laid bare on the north face
    (z0, z1), _ = PATCH
    for i in range(16):
        y = i * 1.02
        x = E3_HALF - 5.2 - y / TAN_E3
        if x < 47.5:
            break
        z = z0 - 2 + R.uniform(0, 9) + abs(i - 5) * 0.5
        while z < z1 + 2 - R.uniform(0, 8) - abs(i - 6) * 0.8:
            w = R.uniform(1.0, 2.6)
            d = R.uniform(0, 0.8)
            bx("sillares", x - 2.4, x - d, o + y, o + y + 1.0, z, z + w, np.array((0.76, 0.62, 0.43)) * R.uniform(0.85, 1.1), "XzZY")
            z += w
    E.rocks("sillares", 60, lambda Q: (lambda x, z: (x, o + max(0.0, (E3_HALF - 8.5 - x) * TAN_E3 * 0.9), z))(Q.uniform(58, 76), Q.uniform(z0 - 4, z1 + 4)), 1.5, (0.76, 0.62, 0.45), 15)
    # the entrance, 18.5 m up, and its modern stair with a handrail
    ye, on = 18.0, float(rel(E3_HALF, CUT_N_Z))
    xe = E3_HALF + 0.3 - ye / TAN_E3
    bx("stone", xe - 1.5, xe + 0.12, ye - 0.4 + on, ye + 1.0 + on, CUT_N_Z - 0.6, CUT_N_Z + 0.6, DARK, "XzZY")
    zs, n = CUT_N_Z - 2.6, 60
    X = lambda y: E3_HALF + 0.55 - y / TAN_E3                                          # noqa: E731
    for k in range(n):
        y = 0.2 + (ye - 0.6) * k / n
        bx("madera", X(y) - 0.25, X(y) + 0.1, y + on, y + 0.12 + on, zs - 0.6, zs + 0.6, WOOD, "XzZY")
    for s in (-0.65, 0.65):
        A.limb("madera", (X(0) + 0.1, on, zs + s), (X(ye - 0.4) + 0.1, ye - 0.4 + on, zs + s), 0.09, 0.09, WOOD, 4)
        A.limb("madera", (X(0) + 0.1, 1 + on, zs + s), (X(ye - 0.4) + 0.1, ye + 0.6 + on, zs + s), 0.05, 0.05, WOOD, 4)
        for y in np.linspace(0.2, ye - 0.6, 12):
            A.limb("madera", (X(y) + 0.1, y + on, zs + s), (X(y) + 0.1, y + 1 + on, zs + s), 0.05, 0.05, WOOD, 4)


# ── The temple against the east face, causeway, wall, mastaba, fields ────────
def temple():
    z0, z1, w = E3_HALF - 0.3, E3_HALF + 9.18, 4.5
    zr, h = z0 + 3.4, 2.7
    with at(0, 0, 0, float(rel(0.0, E3_HALF + 4.0))):
        with at(0, 0, z1):
            A.wall("stone", -w, w, -1.5, h, STONE, al=[A.op(-2.9, 1.0, 0.0, 2.05)])
            A.recess("stone", A.op(-2.9, 1.0, 0.0, 2.05), 0.9, STONE, DARK)
        bx("stone", -w, w, -1.5, h, zr, z1 - 0.01, STONE, "xXz")
        bx("stone", -w - 0.15, w + 0.15, h, h + 0.4, zr - 0.15, z1 + 0.15, (0.87, 0.79, 0.64), "xXzZyY")
        for s in (-1, 1):
            a, b = sorted((s * (w - 1.0), s * w))
            bx("stone", a, b, -1.5, h, z0, zr, STONE)
            with at(0, s * 1.9, z0 + 1.15):                                                  # the two blank stelae with round tops
                A.slab("stone", [(-0.72, 0), (0.72, 0), (0.72, 3.5)] + [(0.72 * math.cos(a), 3.5 + 0.6 * math.sin(a)) for a in np.linspace(0.3, math.pi - 0.3, 7)] + [(-0.72, 3.5)], -0.25, 0.25, (0.88, 0.80, 0.66))
        bx("stone", -0.8, 0.8, 0.0, 0.9, z0 + 1.7, z0 + 2.7, STONE)
        bx("losas", -w + 1, w - 1, -0.2, 0.12, z0, zr, (0.82, 0.74, 0.60), "Y")


def around():
    hole = [(EXT - 3, EXT - 3), (-EXT + 3, EXT - 3), (-EXT + 3, -EXT + 3), (EXT - 3, -EXT + 3)]
    GROUND.sheet("suelo", SITE, SAND2, [hole], dy=-0.1, seed=5, var=0.12, freq=0.02)
    GROUND.path("suelo", [(0, CW_Z0), (0, CW_Z1)], 4.2, 0.1, MUD)
    for s in (-1, 1):
        E.ruin("sillares", [(s * 2.6, CW_Z0), (s * 2.6, CW_Z1)], 0.9, Y, 0.3, 1.3, STONE, 60 + s, seg=5, gap=0.06)
    ring = [P(-112, -108), P(-115, 131), P(107, 134), P(110, -105)]
    E.ruin("mamposteria", ring, 2.4, Y, 0.1, 0.7, np.array(BRICK) * 0.45 + np.array(SAND2) * 0.55, 5, seg=7, closed=True, gap=0.15)
    # mastaba M17: an eroded, flat-topped hill of mudbrick and chips
    c = np.mean(np.array(M17), 0)
    a, b = np.array(M17[1]) - np.array(M17[0]), np.array(M17[3]) - np.array(M17[0])
    n, V = 40, []
    for t in np.linspace(-1.15, 1.15, n + 1):
        for s in np.linspace(-1.15, 1.15, n + 1):
            d = (abs(s) ** 6 + abs(t) ** 6) ** (1 / 6)
            p = c + a * s / 2 + b * t / 2
            g = float(noise3(np.array([[(s + t) * 9.0, d, (s - t) * 9.0]]), 0.8, 7)[0]) - 0.5
            V.append((p[0], 9.0 * np.clip((1.12 - d + 0.14 * g) / 0.36, 0, 1) ** 0.8 - 0.35 + float(rel(*p)), p[1]))
    V = np.array(V)
    V[:, 1] += 1.1 * (fbm(V, 0.09, 101, 3) - 0.5)
    F = [f for j in range(n) for i in range(n) for q in [j * (n + 1) + i] for f in ((q, q + n + 1, q + 1), (q + 1, q + n + 1, q + n + 2))]
    F = np.array(F)
    if np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 1].sum() < 0:
        F = F[:, ::-1]
    A.mesh("suelo", Mesh(V, F, np.clip(np.array(MUD) * (0.92 + 0.2 * fbm(V, 0.1, 103, 2))[:, None], 0, 1)))
    R = np.random.default_rng(9)
    for x, z, s, k in ((14, 100, 5, 12), (92, 4, 6, 10), (0, 160, 1.2, 4)):
        for _ in range(k):
            u, v = x + R.normal(0, s * (0.3 if x == 0 else 1)), z + R.normal(0, s * (12 if x == 0 else 1))
            O.visitor(u, Y(u, v), v, R)
    for i in range(3):
        E.camel(104 + i * 4, 22 + R.uniform(-3, 3), Y(104 + i * 4, 22), R.uniform(0, 360))


def valley():
    R = np.random.default_rng(4040)
    nx = 36

    def strip(mat, d0, d1, dy, c, x0=VX0, x1=VX1, line=CANAL, nz=1):
        """A band between two distances from a line of the map, on the ground."""
        m = max(1, int((x1 - x0) / 10))
        X, D = np.linspace(x0, x1, m + 1), np.linspace(d0, d1, nz + 1)
        V = [(x, float(rel(x, line_z(line, x) + d)) + dy, line_z(line, x) + d) for d in D for x in X]
        F = [f for j in range(nz) for i in range(m) for q in [j * (m + 1) + i] for f in ((q, q + m + 1, q + 1), (q + 1, q + m + 1, q + m + 2))]
        V = np.array(V)
        A.mesh(mat, Mesh(V, F, np.clip(np.array(c) * (0.92 + 0.14 * fbm(V, 0.05, 121, 2))[:, None], 0, 1)))
    strip("suelo", -4.0, VDEPTH, -0.08, (0.56, 0.48, 0.36), nz=12)
    strip("water", -3.4, 3.4, 0.12, WATER)
    strip("water", -5.5, 5.5, 0.55, WATER, x0=-60.0, line=RIVER)
    cols = [FIELD, FIELD_2, FIELD_D, (0.52, 0.56, 0.30), (0.40, 0.55, 0.26), (0.70, 0.62, 0.34)]
    px, ps = 14, 6
    for j in range(ps):
        for i in range(px):
            if R.random() < 0.07:
                continue
            xa, xb = VX0 + (VX1 - VX0) * i / px + 0.7, VX0 + (VX1 - VX0) * (i + 1) / px - 0.7
            sa, sb = 8.7 + (VDEPTH - 9) * j / ps, 7.3 + (VDEPTH - 9) * (j + 1) / ps
            c, tall = np.array(cols[int(R.integers(len(cols)))]), R.random() < 0.5
            m = 7 if tall else 4                                                         # rows of the crop
            for r in range(m):
                e0, e1 = sa + (sb - sa) * r / m, sa + (sb - sa) * (r + 0.72) / m
                h = R.uniform(0.9, 1.5) if tall else 0.3
                q = [(x, line_z(CANAL, x) + e) for x, e in ((xa, e0), (xb, e0), (xb, e1), (xa, e1))]
                k = c * R.uniform(0.92, 1.08)
                g = [float(rel(*p)) for p in q]
                A.add("jardin", [(p[0], y + h, p[1]) for p, y in zip(q, g)], k, (0, 1, 0))
                for a, b, nn in ((0, 1, (0, 0, -1)), (2, 3, (0, 0, 1)), (1, 2, (1, 0, 0)), (3, 0, (-1, 0, 0))):
                    A.add("jardin", [(q[a][0], g[a] - 0.2, q[a][1]), (q[b][0], g[b] - 0.2, q[b][1]), (q[b][0], g[b] + h, q[b][1]), (q[a][0], g[a] + h, q[a][1])], k * 0.85, nn)
    spots = [(x + R.uniform(-2, 2), line_z(CANAL, x) + 6.5 + R.uniform(-1.2, 1.2)) for x in np.arange(VX0 + 4, VX1, 9.5) if R.random() < 0.8]
    spots += [(x, line_z(RIVER, x) + R.choice([-8.5, 8.5])) for x in np.arange(-56.0, VX1, 12.0) if R.random() < 0.7]
    spots += [(x, line_z(CANAL, x) + R.uniform(14, VDEPTH - 5)) for x in R.uniform(VX0 + 3, VX1 - 3, 34)]
    for i, (x, z) in enumerate(spots):
        E.palm(x, z, float(rel(x, z)), R.uniform(8, 14), i)
    for _ in range(7):                                                               # mudbrick sheds of the farmers
        x = R.uniform(VX0 + 8, VX1 - 8)
        z = line_z(CANAL, x) + R.uniform(12, 20)
        with at(R.uniform(-10, 10), x, z, float(rel(x, z))):
            bx("plaster", -3.2, 3.2, -1, 2.9, -2.2, 2.2, (0.62, 0.50, 0.37))
            bx("madera", -0.5, 0.5, 0, 2.0, 2.2, 2.26, WOOD, "Z")


FOOTPRINT = [p for p in SITE if p[1] < 200] + [(VX1 + 2.0, line_z(CANAL, VX1) + VDEPTH + 2), (60, line_z(CANAL, 60) + VDEPTH + 2), (-60, line_z(CANAL, -60) + VDEPTH + 2), (VX0 - 2.0, line_z(CANAL, VX0) + VDEPTH + 2), (-150, 260)]
FOOTPRINT = SITE[:6] + FOOTPRINT[-5:] + SITE[-2:]


def main():
    around()
    tower()
    mound2()
    pyramid_foot()
    temple()
    valley()
    A.save(QID, FOOTPRINT, vary=0.12, freq=0.03)


if __name__ == "__main__":
    main()
