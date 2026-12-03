"""
Meidum Pyramid (Q13444093), Meidum, Egypt — the «false pyramid» (el-Haram el-Kaddab), built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Fourth Dynasty of Egypt, c. 2600 BC — begun as a step pyramid (perhaps for Huni) and turned into a
true pyramid under Sneferu; its outer mantle collapsed or was robbed long ago. Public domain.

What is modelled:
- The tower: the surviving core of the step pyramid (phases E1/E2, faces battered at ~75°) — three steep steps
  rising from the rubble: the lowest face from the rubble at ~22 m up to ~50 m, the second to ~59.6 m and the ruined
  stub on top to 65 m. Bands of rough core masonry where the smooth facing of a step is gone, the robbers' hole high
  on the north face, debris on the ledges and a ragged top.
- The mound: the rubble and sand of the fallen mantle, from the tower foot down to ~76 m from the centre (the
  original base was ~147 m square). On the east side the excavated cut with the lower courses of the Tura casing
  of the true pyramid (51°50′) and the small mortuary temple at its foot (9 × 9.2 m, two rooms, the court with its
  two round-topped stelae); on the north side the cut with the casing exposed up to the entrance (18.5 m) and a
  modern stair.
- The causeway: the sunken, mud-floored way running east from the temple between its low walls and the spoil
  banks of the excavation (~210 m).
- The low remains of the enclosure wall (OSM way 833989518) and the great mudbrick mastaba M17 (way 836206836) just
  outside its north-east corner, as an eroded mound.
- The edge of the cultivated Nile valley ~400 m to the east: green fields, the canal and its palms.
- Not modelled: the satellite pyramid (razed), the inner passages, the mastabas of the northern necropolis, the
  ticket office and modern tracks.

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

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, tube, cap, fbm, write_glb  # noqa: E402

# ── Colours (stone tones after Q37200 Giza, paler and greyer as in the photographs of Meidum) ────────────
FACING = (0.84, 0.75, 0.60)            # smooth facing of the steps (fine local limestone)
FACING_L = (0.84, 0.75, 0.60)
CORE = (0.72, 0.62, 0.48)              # rough core masonry where the facing is gone
CORE_D = (0.62, 0.53, 0.40)
CASING = (0.86, 0.79, 0.65)            # Tura limestone casing of the true pyramid (E3)
RUBBLE = (0.77, 0.67, 0.51)            # the mound of rubble and sand
RUBBLE_D = (0.68, 0.58, 0.43)
SAND = (0.80, 0.69, 0.52)
MUD = (0.70, 0.60, 0.46)               # mud floor of the causeway, mudbrick
BRICK = (0.62, 0.52, 0.40)
DARK = (0.07, 0.06, 0.05)
WOOD = (0.36, 0.27, 0.18)
FIELD = (0.36, 0.52, 0.24)             # green fields of the valley
FIELD_2 = (0.47, 0.58, 0.28)
FIELD_D = (0.30, 0.44, 0.20)
WATER = (0.33, 0.42, 0.38)
TRUNK = (0.45, 0.37, 0.28)
PALM = (0.26, 0.40, 0.18)

HEADING = 89.0
rng = np.random.default_rng(2600)


def P(e, n):
    """Local metres east/north of the origin (29.3883704, 31.1571287) -> model (x, z)."""
    h = math.radians(HEADING)
    return (-e * math.cos(h) + n * math.sin(h), e * math.sin(h) + n * math.cos(h))


def yaw_box(w, h, d, c, x, y, z, ang=0.0):
    return box(w, h, d, c).R(0, ang, 0).T(x, y, z)


# ── The tower ────────────────────────────────────────────────────────────────
COT = 1 / math.tan(math.radians(75.0))
# (bottom of the face, top of the face, half-size at the bottom of the face)
STEPS = [(10.0, 50.0, 31.0 + 12.0 * COT), (50.0, 59.6, 19.0), (59.6, 65.0, 10.4)]
TOWER_FOOT = 22.0
NS, NC = 14, 2                         # points per side, per worn corner


def ring_params():
    out = []
    for side in range(4):
        for i in range(NS):
            out.append(("s", side, i / NS))
        for i in range(NC):
            out.append(("c", side, (i + 0.5) / NC))
    return out


RP = ring_params()


def ring(hx, y, seed, amp=0.5):
    """Square ring of half-size hx at height y, worn corners, eroded inwards by noise. Side 0 = +x (north)."""
    r = min(2.2, hx * 0.12)
    cc = [(hx - r, -(hx - r)), (-(hx - r), -(hx - r)), (-(hx - r), hx - r), (hx - r, hx - r)]
    a0 = [0.0, -math.pi / 2, -math.pi, -3 * math.pi / 2]
    pts, nrm = [], []
    for kind, side, t in RP:
        if kind == "s":
            L = hx - r
            if side == 0:
                p = (hx, L - t * 2 * L); nn = (1, 0)
            elif side == 1:
                p = (L - t * 2 * L, -hx); nn = (0, -1)
            elif side == 2:
                p = (-hx, -L + t * 2 * L); nn = (-1, 0)
            else:
                p = (-L + t * 2 * L, hx); nn = (0, 1)
        else:
            a = a0[side] - t * math.pi / 2
            nn = (math.cos(a), math.sin(a))
            c = cc[side]
            p = (c[0] + r * nn[0], c[1] + r * nn[1])
        pts.append(p); nrm.append(nn)
    P_ = np.array(pts); N_ = np.array(nrm)
    q = np.stack([P_[:, 0], np.full(len(P_), y), P_[:, 1]], 1)
    d = amp * (fbm(q, (0.09, 0.25, 0.09), seed, 3) - 0.35) * 1.5
    corner = np.array([k == "c" for k, _, _ in RP])
    d[corner] = d[corner] * 1.6 + amp * 0.5
    d = np.clip(d, -0.1, None)
    return P_ - N_ * d[:, None]


def band(ra, rb, ya, yb, col_fn):
    n = len(ra)
    V, F = [], []
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(ra[i][0], ya, ra[i][1]), (ra[j][0], ya, ra[j][1]), (rb[j][0], yb, rb[j][1]), (rb[i][0], yb, rb[i][1])]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    V = np.array(V)
    return Mesh(V, F, col_fn(V))


def rough_band(y):
    """Where the facing of the step is gone and the rough core shows (from the photographs)."""
    return (TOWER_FOOT - 2 <= y <= 28.5) or (34.5 <= y <= 39.5) or (56.5 <= y <= 59.6) or y >= 62.5


def tower():
    ms = []
    prof = []                           # (y, half, kind)
    for k, (yb, yt, hb) in enumerate(STEPS):
        if k > 0:
            prev = prof[-1][1]
            prof.append((yb, prev - 0.5, "ledge"))
            prof.append((yb + 0.4, hb, "ledge"))
        y0 = yb + (0.4 if k > 0 else 0.0)
        if k == 0:
            prof.append((yb, hb, "face"))
        n = max(2, int(round((yt - y0) / 1.1)))
        for i in range(1, n + 1):
            y = y0 + (yt - y0) * i / n
            prof.append((y, hb - (y - yb) * COT, "face"))
    rings = [ring(h, y, 13, amp=(0.45 if kind == "face" else 0.25)) for y, h, kind in prof]

    def col_face(row, ya):
        k = (0.97 if row % 2 else 1.0) + 0.03 * rng.random()
        rough = rough_band(ya + 0.3)

        def f(V):
            n = fbm(V, (0.05, 0.2, 0.05), 31, 3)
            if rough:
                base = np.array(CORE) * (0.88 + 0.2 * n)[:, None]
                dark = fbm(V, 0.12, 43, 2) > 0.55
                base[dark] = np.array(CORE_D)
            else:
                base = np.array(FACING) * (0.92 + 0.14 * n)[:, None]
                blot = fbm(V, 0.05, 47, 2) > 0.62                 # patches of lost facing
                base[blot] = base[blot] * 0.86
            # the north face (+x) and the west face are a little browner, as in the photographs
            return np.clip(base * k, 0, 1)
        return f

    def col_ledge(V):
        return np.array(RUBBLE) * (0.9 + 0.12 * fbm(V, 0.1, 51, 2))[:, None]

    for i in range(1, len(prof)):
        ya, yb = prof[i - 1][0], prof[i][0]
        fn = col_face(i, ya) if prof[i][2] == "face" else col_ledge
        ms.append(band(rings[i - 1], rings[i], ya, yb, fn))
    top = prof[-1][0]
    ms.append(cap([tuple(p) for p in rings[-1]], top, RUBBLE_D))
    # ragged top: blocks along the edge and on the platform
    h_top = prof[-1][1]
    for _ in range(26):
        side = rng.integers(4)
        t = rng.uniform(-1, 1) * (h_top - 1.5)
        e = h_top - rng.uniform(0.6, 2.5)
        x, z = [(e, t), (t, -e), (-e, t), (t, e)][side]
        s = rng.uniform(0.9, 2.0)
        ms.append(yaw_box(s * 1.6, s * rng.uniform(0.4, 0.8), s, CORE if rng.random() < 0.6 else FACING,
                          x, top - 0.3, z, rng.uniform(0, 0.3)))
    for _ in range(8):
        s = rng.uniform(1.0, 2.6)
        ms.append(yaw_box(s * 1.3, s * 0.6, s, RUBBLE_D, rng.uniform(-6, 6), top - 0.2, rng.uniform(-6, 6),
                          rng.uniform(0, 3)))
    # rubble lying on the two ledges
    for (yl, hl, w) in ((50.0, STEPS[1][2], STEPS[0][2] - 40.0 * COT - STEPS[1][2]),
                        (59.6, STEPS[2][2], STEPS[1][2] - 9.6 * COT - STEPS[2][2])):
        for _ in range(30):
            side = rng.integers(4)
            t = rng.uniform(-1, 1) * hl
            e = hl + rng.uniform(0.3, max(0.6, w - 0.6))
            x, z = [(e, t), (t, -e), (-e, t), (t, e)][side]
            s = rng.uniform(0.6, 1.5)
            ms.append(yaw_box(s * 1.4, s * 0.5, s, RUBBLE_D, x, yl, z, rng.uniform(0, 3)))
    # the robbers' hole high on the north face: a ragged recess full of rough core blocks
    yh, zc = 38.0, 6.0
    def face0(y):
        return STEPS[0][2] - (y - STEPS[0][0]) * COT
    ms.append(Mesh([(face0(yh - 3.0) + 0.08, yh - 3.0, zc - 4.5), (face0(yh - 3.0) + 0.08, yh - 3.0, zc + 4.5),
                    (face0(yh + 2.6) + 0.08, yh + 2.6, zc + 4.0), (face0(yh + 2.6) + 0.08, yh + 2.6, zc - 4.0)],
                   [(0, 2, 1), (0, 3, 2)], CORE_D))
    for _ in range(22):
        s = rng.uniform(0.6, 1.2)
        yy = rng.uniform(yh - 2.7, yh + 2.2)
        ms.append(yaw_box(s * 1.3, s * 0.8, s, CORE if rng.random() < 0.5 else CORE_D,
                          STEPS[0][2] - (yy - STEPS[0][0]) * COT + 0.05, yy, zc + rng.uniform(-3.8, 3.8),
                          rng.uniform(0, 0.4)))
    # a small square hole low on the west face (seen in the photographs)
    yw = 31.0
    xw = -(STEPS[0][2] - (yw - STEPS[0][0]) * COT) - 0.05
    ms.append(Mesh([(xw, yw - 0.6, -9.6), (xw, yw - 0.6, -8.4), (xw + 0.32, yw + 0.6, -8.4), (xw + 0.32, yw + 0.6, -9.6)],
                   [(0, 1, 2), (0, 2, 3)], DARK))
    return merge(ms)


# ── The ground of the site, from terrain.json ────────────────────────────────
# The pyramid stands on the desert plateau (~38 m above sea level, ±1 m around it); the plateau falls ~14 m to
# the cultivated valley ~250–380 m to the east. y = 0 is the plateau at GROUND_AT (open desert south of the
# mound); the floor of the site, the causeway and the fields follow terrain.json (SRTM, via tools/terrain.py).
GROUND_AT = (-92.0, 0.0)
_T = None


def rel(x, z):
    """Height of the real ground (terrain.json) at model (x, z), relative to y = 0."""
    global _T
    if _T is None:
        from review_ground import load_terrain
        t, at = load_terrain(ROOT / "models" / "Q13444093")
        e0, n0 = P(*GROUND_AT)
        _T = (at, float(at(e0, n0)))
    at, g0 = _T
    x = np.asarray(x, float); z = np.asarray(z, float)
    h = math.radians(HEADING)
    e = -x * math.cos(h) + z * math.sin(h)        # P() is its own inverse
    n = x * math.sin(h) + z * math.cos(h)
    return at(e, n) - g0


# ── The mound of rubble, with the east and north cuts ────────────────────────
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


def mound():
    step = 2.0
    n = int(2 * EXT / step)
    xs = np.linspace(-EXT, EXT, n + 1)
    X, Z = np.meshgrid(xs, xs)
    H, code = mound_field(X, Z)
    H = H + rel(X, Z)
    F = []
    W = n + 1
    Vg = np.stack([X.ravel(), H.ravel(), Z.ravel()], 1)
    nse = fbm(Vg, 0.09, 81, 3)
    nse2 = fbm(Vg, 0.02, 82, 2)
    cols = np.array(RUBBLE) * (0.9 + 0.12 * nse + 0.06 * nse2)[:, None]
    stony = fbm(Vg, 0.15, 83, 2) > 0.6
    cols[stony] = np.array(RUBBLE_D) * (0.95 + 0.1 * nse[stony])[:, None]
    cr = code.ravel()
    course = (np.floor(Vg[:, 1] / 0.9).astype(int) % 2 == 0)
    cols[cr == 1] = np.array(CASING) * np.where(course[cr == 1], 0.95, 1.02)[:, None]
    cols[cr == 2] = np.array(SAND) * (0.95 + 0.08 * nse[cr == 2])[:, None]
    edge = np.clip((sq_dist(Vg[:, 0], Vg[:, 2]) - 76.0) / 6.0, 0, 1)          # blend into the desert floor
    cols = cols * (1 - edge[:, None]) + np.array(SAND) * edge[:, None]
    inner = 29.0                         # skip the cells hidden inside the tower
    for j in range(n):
        for i in range(n):
            if max(abs(xs[i]), abs(xs[i + 1])) < inner and max(abs(xs[j]), abs(xs[j + 1])) < inner:
                continue
            a = j * W + i
            F += [(a, a + W, a + 1), (a + 1, a + W, a + W + 1)]
    return Mesh(Vg, F, np.clip(cols, 0, 1))


# The floor of the site: the desert inside the enclosure (its court had a floor of dried mud), round the mound
# and under mastaba M17, following the plateau.
FLOOR = (-124.0, 200.0, -126.0, 174.0)  # x0, x1, z0, z1


def site_floor():
    x0, x1, z0, z1 = FLOOR
    nx, nz = 40, 38
    xs, zs = np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1)
    X, Z = np.meshgrid(xs, zs)
    Y = rel(X, Z) - 0.08
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    W = nx + 1
    F = []
    for j in range(nz):
        for i in range(nx):
            if max(abs(xs[i]), abs(xs[i + 1])) < EXT - 4 and max(abs(zs[j]), abs(zs[j + 1])) < EXT - 4:
                continue
            a = j * W + i
            F += [(a, a + W, a + 1), (a + 1, a + W, a + W + 1)]
    c = np.array(SAND) * (0.92 + 0.1 * fbm(V, 0.015, 111, 3) + 0.04 * fbm(V, 0.08, 112, 2))[:, None]
    gravel = fbm(V, 0.02, 113, 2) > 0.58
    c[gravel] = c[gravel] * 0.93
    # skirt round the edge
    sk = []
    for a_, b_ in (((x0, z0), (x1, z0)), ((x1, z0), (x1, z1)), ((x1, z1), (x0, z1)), ((x0, z1), (x0, z0))):
        k = 12
        for t in range(k):
            pa = (a_[0] + (b_[0] - a_[0]) * t / k, a_[1] + (b_[1] - a_[1]) * t / k)
            pb = (a_[0] + (b_[0] - a_[0]) * (t + 1) / k, a_[1] + (b_[1] - a_[1]) * (t + 1) / k)
            ya, yb = float(rel(*pa)) - 0.08, float(rel(*pb)) - 0.08
            sk.append(Mesh([(pa[0], ya - 2.5, pa[1]), (pb[0], yb - 2.5, pb[1]), (pb[0], yb, pb[1]), (pa[0], ya, pa[1])],
                           [(0, 1, 2), (0, 2, 3)], SAND))
    return merge([Mesh(V, F, np.clip(c, 0, 1))] + sk)


def casing_panels():
    """Clean faces of the Tura casing in the two cuts, with their courses, just in front of the mound grid."""
    ms = []

    def panel(y0, y1, w, axis, zc, off):
        nrow = int(round((y1 - y0) / 0.9))
        out = []
        for k in range(nrow):
            ya, yb = y0 + (y1 - y0) * k / nrow, y0 + (y1 - y0) * (k + 1) / nrow
            da, db = E3_HALF - ya / TAN_E3 + 0.15, E3_HALF - yb / TAN_E3 + 0.15
            if axis == "z":
                V = [(zc - w, ya + off, da), (zc + w, ya + off, da), (zc + w, yb + off, db), (zc - w, yb + off, db)]
            else:
                V = [(da, ya + off, zc + w), (da, ya + off, zc - w), (db, yb + off, zc - w), (db, yb + off, zc + w)]
            c = np.array(CASING) * (0.94 if k % 2 else 1.01) * (0.97 + 0.05 * rng.random())
            out.append(Mesh(V, [(0, 1, 2), (0, 2, 3)], tuple(np.clip(c, 0, 1))))
        return out

    oe, on = float(rel(0.0, E3_HALF)), float(rel(E3_HALF, CUT_N_Z))
    ms += panel(-1.0, 9.9, CUT_E_W, "z", 0.0, oe)
    ms += panel(-1.0, N_LANDING - 0.1, CUT_N_W, "x", CUT_N_Z, on)
    # the entrance of the pyramid, 18.5 m up on the north face
    ye = 18.5
    de = E3_HALF - ye / TAN_E3 + 0.25
    ms.append(Mesh([(de, ye - 1.0 + on, CUT_N_Z - 0.6), (de, ye - 1.0 + on, CUT_N_Z + 0.6),
                    (de - 1.6 / TAN_E3, ye + 0.6 + on, CUT_N_Z + 0.6), (de - 1.6 / TAN_E3, ye + 0.6 + on, CUT_N_Z - 0.6)],
                   [(0, 2, 1), (0, 3, 2)], DARK))
    # the modern stair up the casing to the entrance (west of it), with its handrail
    zs = CUT_N_Z - 2.6
    nst = 26
    for k in range(nst):
        y = 0.2 + (ye - 1.4) * k / nst
        ms.append(box(0.75, 0.25, 1.1, WOOD).T(E3_HALF - y / TAN_E3 + 0.5, y + on, zs))
    ms.append(tube([(E3_HALF - y / TAN_E3 + 0.6, y + 1.0 + on, zs - 0.6) for y in (0.2, ye - 1.2)], 0.05, WOOD, 4))
    for y in np.linspace(0.2, ye - 1.2, 6):
        x = E3_HALF - y / TAN_E3 + 0.6
        ms.append(tube([(x, y + on, zs - 0.6), (x, y + 1.0 + on, zs - 0.6)], 0.05, WOOD, 4))
    return merge(ms)


# ── The mortuary temple ──────────────────────────────────────────────────────
def temple():
    ms = []
    z0, z1 = E3_HALF - 0.3, E3_HALF + 9.18        # back against the casing, front to the east
    w = 4.5
    zr = z0 + 3.4                                  # the rooms start here; the open court behind
    hR = 2.9
    stone = (0.82, 0.73, 0.57)
    ms.append(box(2 * w, hR + 1.5, z1 - zr, stone).T(0, -1.5, (zr + z1) / 2))
    ms.append(box(2 * w + 0.3, 0.35, z1 - zr + 0.3, (0.85, 0.77, 0.62)).T(0, hR, (zr + z1) / 2))
    ms.append(Mesh([(0.4, 0.0, z1 + 0.04), (-0.9, 0.0, z1 + 0.04), (-0.9, 2.05, z1 + 0.04), (0.4, 2.05, z1 + 0.04)],
                   [(0, 2, 1), (0, 3, 2)], DARK))
    for sx in (-1, 1):
        ms.append(box(1.0, hR + 1.5, zr - z0, stone).T(sx * (w - 0.5), -1.5, (z0 + zr) / 2))
    ms.append(box(2 * w - 2.0, 0.15, zr - z0, SAND).T(0, 0.0, (z0 + zr) / 2))
    ms.append(box(1.6, 0.9, 1.0, stone).T(0, 0.0, z0 + 2.2))
    for sx in (-1.9, 1.9):
        zz = z0 + 0.9
        ms.append(box(1.5, 3.6, 0.5, (0.84, 0.76, 0.6)).T(sx, 0.0, zz))
        top = [(sx - 0.75 + 1.5 * t, 3.6 + 0.55 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 7)]
        prof = [(sx - 0.75, 3.6)] + top + [(sx + 0.75, 3.6)]
        V = [(x, y, zz - 0.25) for x, y in prof] + [(x, y, zz + 0.25) for x, y in prof]
        n = len(prof)
        F = []
        for i in range(n - 1):
            F += [(i, i + 1, n + i + 1), (i, n + i + 1, n + i)]
        F += [(0, i + 1, i + 2) for i in range(n - 2)]
        F += [(n, n + i + 2, n + i + 1) for i in range(n - 2)]
        ms.append(Mesh(V, F, (0.84, 0.76, 0.6)))
    return merge(ms).T(0, float(rel(0.0, E3_HALF + 4.0)), 0)


# ── The causeway, the enclosure, mastaba M17 ─────────────────────────────────
CW_Z0, CW_Z1 = E3_HALF + 9.18, E3_HALF + 9.18 + 210.0


def causeway():
    ms = []
    n = 30
    L = (CW_Z1 - CW_Z0) / n
    for k in range(n):
        za = CW_Z0 + L * k
        y = float(rel(0.0, za + L / 2))
        # mud floor between two low limestone walls, cut into the desert
        ms.append(box(4.4, 1.2, L + 0.1, MUD).T(0, y - 1.35, za + L / 2))
        for sx in (-1, 1):
            h = 0.9 + 0.25 * math.sin(k * 0.7 + sx)
            ms.append(box(0.9, h + 1.4, L + 0.05, (0.80, 0.71, 0.55)).T(sx * 2.65, y - 1.4, za + L / 2))
    # spoil banks of the excavation on both sides (rounded profiles swept along z)
    prof = [(3.2, -0.8), (3.6, 0.0), (4.4, 0.9), (6.0, 1.9), (8.4, 2.3), (11.0, 1.6), (13.6, 0.5), (15.5, 0.0),
            (16.0, -0.8)]
    zs = np.linspace(CW_Z0 - 4.0, CW_Z1, 40)
    for sx in (-1, 1):
        V = []
        K = len(prof)
        for z in zs:
            s = 0.6 + 0.6 * float(fbm(np.array([[z * 0.05, sx * 3.0, 0.0]]), 1.0, 91, 2)[0])
            if z > CW_Z1 - 30:
                s *= max(0.0, (CW_Z1 - z) / 30.0)
            for xo, y in prof:
                V.append((sx * xo, (y * s if y > 0 else y) + float(rel(sx * xo, z)) - 0.1, z))
        F = []
        for i in range(len(zs) - 1):
            for k in range(K - 1):
                a, b = i * K + k, i * K + k + 1
                F += [(a, b, b + K), (a, b + K, a + K)] if sx > 0 else [(a, b + K, b), (a, a + K, b + K)]
        V = np.array(V)
        c = np.array(RUBBLE) * (0.9 + 0.12 * fbm(V, 0.12, 93, 2))[:, None]
        low = np.abs(V[:, 0]) > 13.0
        c[low] = np.array(SAND)
        ms.append(Mesh(V, F, np.clip(c, 0, 1)))
    return merge(ms)


def enclosure():
    """The low remains of the enclosure wall (OSM way 833989518): a broken bank of mudbrick and rubble."""
    ring = [P(-112, -108), P(-115, 131), P(107, 134), P(110, -105)]
    ms = []
    r = np.random.default_rng(5)
    for i in range(4):
        a, b = np.array(ring[i]), np.array(ring[(i + 1) % 4])
        Lw = float(np.hypot(*(b - a)))
        n = max(1, int(Lw / 6.0))
        ang = math.atan2(-(b - a)[1], (b - a)[0])
        for k in range(n):
            if r.random() < 0.15:
                continue
            m = a + (b - a) * (k + 0.5) / n
            hh = 0.45 * r.uniform(0.4, 1.3)
            y = float(rel(*m))
            c = tuple(np.clip((np.array(BRICK) * 0.45 + np.array(SAND) * 0.55) * r.uniform(0.95, 1.05), 0, 1))
            ms.append(yaw_box(Lw / n + 0.6, hh + 1.2, 2.6 * r.uniform(0.8, 1.2), c, m[0], y - 1.2, m[1], ang))
    return merge(ms)


M17 = [P(115, 85), P(166, 86), P(165, 191), P(115, 190)]


def mastaba_m17():
    """The great mudbrick mastaba M17 (OSM way 836206836): an eroded, flat-topped mound (~9 m, uncertain)."""
    c = np.mean(np.array(M17), 0)
    a = np.array(M17[1]) - np.array(M17[0])
    b = np.array(M17[3]) - np.array(M17[0])
    ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
    ha, hb = np.linalg.norm(a) / 2, np.linalg.norm(b) / 2
    n = 24
    us = np.linspace(-1.12, 1.12, n + 1)
    V = []
    for j in range(n + 1):
        for i in range(n + 1):
            s, t = us[i], us[j]
            d = (abs(s) ** 6 + abs(t) ** 6) ** (1 / 6)
            y = 9.0 * np.clip((1.12 - d) / 0.42, 0, 1) ** 0.8
            p = c + ua * s * ha + ub * t * hb
            V.append((p[0], y - 0.3 + float(rel(*p)), p[1]))
    V = np.array(V)
    V[:, 1] += 0.9 * (fbm(V, 0.06, 101, 3) - 0.5)
    F = []
    W = n + 1
    for j in range(n):
        for i in range(n):
            q = j * W + i
            F += [(q, q + W, q + 1), (q + 1, q + W, q + W + 1)]
    F = np.array(F)
    a_, b_, c_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if np.cross(b_ - a_, c_ - a_)[:, 1].sum() < 0:
        F = F[:, ::-1]
    base_y = np.array([float(rel(v[0], v[2])) for v in V])
    col = np.array(MUD) * (0.9 + 0.18 * fbm(V, 0.1, 103, 2))[:, None]
    low = (V[:, 1] - base_y) < 2.5
    col[low] = col[low] * 0.4 + np.array(SAND) * 0.6
    return Mesh(V, F, np.clip(col, 0, 1))


# ── The edge of the valley: fields, canal, river, palms ──────────────────────
# From OSM: the canal (way 344562903) runs along the foot of the desert ~400 m east of the pyramid, the Bahr
# el-Libeini (way 341587645) ~80 m beyond it; the fields begin at the canal (photograph of the causeway).
CANAL = [P(346, -155), P(411, 30), P(422, 90), P(472, 390)]
RIVER = [P(552, -72), P(520, -56), P(501, -42), P(481, -9), P(475, 21), P(476, 60), P(515, 251), P(528, 359)]
VX0, VX1, VDEPTH = -160.0, 200.0, 150.0


def line_z(line, x):
    xs = np.array([p[0] for p in line]); zs = np.array([p[1] for p in line])
    o = np.argsort(xs)
    return np.interp(x, xs[o], zs[o])


def palm(x, z, y0, r):
    h = r.uniform(9.0, 15.0)
    lean = r.uniform(-0.7, 0.7, 2)
    pts = [(x + lean[0] * t * t, y0 - 1.0 + (h + 1.0) * t, z + lean[1] * t * t) for t in np.linspace(0, 1, 4)]
    ms = [tube(pts, 0.28, TRUNK, 5)]
    tx, ty, tz = pts[-1]
    for i in range(8):
        a = 2 * math.pi * i / 8 + r.uniform(-0.2, 0.2)
        L = r.uniform(3.2, 4.4)
        ca, sa = math.cos(a), math.sin(a)
        fr = [(tx, ty, tz), (tx + ca * L * 0.5, ty + 0.6, tz + sa * L * 0.5), (tx + ca * L, ty - 1.3, tz + sa * L)]
        Q = []
        for k, (px, py, pz) in enumerate(fr):
            ww = 0.55 * (0.3 if k == 0 else 1.0 if k == 1 else 0.15)
            Q += [(px - sa * ww, py, pz + ca * ww), (px + sa * ww, py, pz - ca * ww)]
        ms.append(Mesh(Q, [(0, 2, 3), (0, 3, 1), (2, 4, 5), (2, 5, 3)], PALM))
    return ms


def strip(line, x0, x1, w, dy, c, step=10.0):
    """A band of width w along a line z = f(x) from x0 to x1, on the ground (+dy)."""
    xs = np.arange(x0, x1 + 0.1, step)
    V, F = [], []
    for i, x in enumerate(xs):
        z = float(line_z(line, x))
        y = float(rel(x, z)) + dy
        V += [(x, y, z - w / 2), (x, y, z + w / 2)]
        if i:
            a = 2 * (i - 1)
            F += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
    return Mesh(V, F, c)


def valley():
    r = np.random.default_rng(4040)
    ms = []
    # the ground of the band (paths and bare earth between the plots)
    nx, ns = 36, 10
    V, F = [], []
    for j in range(ns + 1):
        for i in range(nx + 1):
            x = VX0 + (VX1 - VX0) * i / nx
            z = float(line_z(CANAL, x)) + 4.0 + VDEPTH * j / ns
            V.append((x, float(rel(x, z)) - 0.05, z))
    W = nx + 1
    for j in range(ns):
        for i in range(nx):
            a = j * W + i
            F += [(a, a + W, a + 1), (a + 1, a + W, a + W + 1)]
    V = np.array(V)
    ms.append(Mesh(V, F, np.clip(np.array((0.56, 0.48, 0.36)) * (0.92 + 0.1 * fbm(V, 0.05, 121, 2))[:, None], 0, 1)))
    # the plots, each its own green, as small height fields
    cols = [FIELD, FIELD_2, FIELD_D, (0.52, 0.56, 0.30), (0.40, 0.55, 0.26)]
    px, ps = 12, 6
    for j in range(ps):
        for i in range(px):
            xa = VX0 + (VX1 - VX0) * i / px + 0.7
            xb = VX0 + (VX1 - VX0) * (i + 1) / px - 0.7
            sa = 8.0 + (VDEPTH - 6.0) * j / ps + 0.7
            sb = 8.0 + (VDEPTH - 6.0) * (j + 1) / ps - 0.7
            if r.random() < 0.08:
                continue
            c = np.clip(np.array(cols[r.integers(len(cols))]) * r.uniform(0.9, 1.08), 0, 1)
            k = 3
            Q = []
            for jj in range(k + 1):
                for ii in range(k + 1):
                    x = xa + (xb - xa) * ii / k
                    z = float(line_z(CANAL, x)) + sa + (sb - sa) * jj / k
                    Q.append((x, float(rel(x, z)) + 0.25, z))
            F = []
            for jj in range(k):
                for ii in range(k):
                    q = jj * (k + 1) + ii
                    F += [(q, q + k + 1, q + 1), (q + 1, q + k + 1, q + k + 2)]
            ms.append(Mesh(Q, F, tuple(c)))
    # the canal and the river, and the palms along them and among the fields
    ms.append(strip(CANAL, VX0, VX1, 7.0, 0.2, WATER))
    ms.append(strip(RIVER, -60.0, VX1, 11.0, 0.22, WATER))
    for x in np.arange(VX0 + 4, VX1, 8.5):
        if r.random() < 0.8:
            z = float(line_z(CANAL, x)) + 7.0 + r.uniform(-1.5, 1.5)
            ms += palm(x + r.uniform(-2, 2), z, float(rel(x, z)), r)
    for x in np.arange(-56.0, VX1, 11.0):
        if r.random() < 0.7:
            z = float(line_z(RIVER, x)) + r.choice([-9.0, 9.0])
            ms += palm(x, z, float(rel(x, z)), r)
    for _ in range(45):
        x = r.uniform(VX0, VX1)
        z = float(line_z(CANAL, x)) + r.uniform(15.0, VDEPTH - 4)
        ms += palm(x, z, float(rel(x, z)), r)
    return merge(ms)


def footprint():
    x0, x1, z0, z1 = FLOOR
    zc0 = float(line_z(CANAL, VX0)); zc1 = float(line_z(CANAL, VX1))
    return [(x0, z0), (x1, z0), (x1, z1), (18.0, z1), (18.0, min(zc0, zc1) - 4.0),
            (VX1 + 2.0, zc1 - 6.0), (VX1 + 2.0, zc1 + VDEPTH + 6.0), (VX0 - 2.0, zc0 + VDEPTH + 6.0),
            (VX0 - 2.0, zc0 - 6.0), (-18.0, min(zc0, zc1) - 4.0), (-18.0, z1), (x0, z1)]


def build():
    return [("tower", tower()), ("mound", mound()), ("floor", site_floor()), ("casing", casing_panels()),
            ("temple", temple()), ("causeway", causeway()), ("enclosure", enclosure()), ("m17", mastaba_m17()),
            ("valley", valley())]


def main():
    out_dir = ROOT / "models" / "Q13444093"
    out_dir.mkdir(parents=True, exist_ok=True)
    tris, size = write_glb(out_dir / "model.glb", build(), roughness=0.93)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in footprint()]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
