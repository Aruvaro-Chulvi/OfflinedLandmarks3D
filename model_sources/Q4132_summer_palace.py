"""
Summer Palace, Beijing (Q4132) — Longevity Hill and the north shore of Kunming Lake: the Tower of Buddhist
Incense on its stone terrace, the axis of halls and gates down to the lake, the Sea of Wisdom temple on the summit,
the Long Corridor, the Marble Boat, the quay with its white balustrade, Nanhu Island and the Seventeen-Arch Bridge,
built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the imperial garden Qingyiyuan, built 1750–1764 for the Qianlong Emperor, burnt in 1860 and rebuilt
1886–1895 for the Empress Dowager Cixi as Yiheyuan (the present Tower of Buddhist Incense, Hall of Dispelling
Clouds and Long Corridor are of that rebuilding; the Marble Boat's wooden pavilion of 1893). Court architects of
the Qing (the Lei family among them), all long dead. Public domain.

What is modelled:
- Longevity Hill: the front (south) slope from the summit ridge down to the lake, as a surface that follows the
  real terrain (10 m grid) and comes down to the level of the promenade along the corridor; old pines and
  cypresses on it (a moderate number, placed at random away from the buildings).
- The central axis: the wooden Pailou «Yunhui Yuyu» on the quay, the Paiyun Gate, the Second Palace Gate, the Hall
  of Dispelling Clouds (Paiyun Dian, double eaves) and the Hall of Moral Glory (Dehui Dian) on their stepped
  courts with red walls and stairs; the ~21 m stone terrace with its «八»-shaped stairs on the front face and the
  square cloister with corner pavilions on top; the Tower of Buddhist Incense (Foxiang Ge): octagonal, three
  storeys and four eaves, yellow glazed tiles edged in green, gilded finial, 41 m above the terrace.
- The Sea of Wisdom (Zhihuihai) on the summit: the two-storey beamless hall faced with yellow and green glazed
  tiles, with its glazed archway (Zhongxiangjie) in front, on its rock.
- Every other hall, pavilion and gate that OpenStreetMap draws on the front slope (~110 outlines), with grey tiles,
  each with a platform down to the slope.
- The Long Corridor (728 m, 273 bays): red columns, a painted beam band and a grey tiled roof along the OSM line,
  with its four octagonal pavilions; the stone quay along the shore with its white marble balustrade and the
  landing stages; the Marble Boat (Qingyan Fang): the stone hull with its curled stem, the two-storey pavilion
  painted to look like marble and the two paddle-wheel housings.
- Nanhu Island with its stone embankment and balustrade, the Hanxu Hall on its rockery terrace and the Dragon King
  Temple; the Seventeen-Arch Bridge (150 × 8 m, 17 arches growing to the middle, humped deck, marble
  balustrades); the east bank with the octagonal Kuoru Pavilion.
- Not modelled: the water (drawn by the game), interiors, the bronze ox, lions and other statues, the back of the
  hill, the rest of the park (the East Palace area, the West Causeway, the other islands).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap (© OpenStreetMap contributors, ODbL): the building outlines (Foxiang Ge way 43977851, Paiyun
  Dian 43977820, Paiyun Men 43977845, Dehui Dian 43977853, Zhihuihai 43977852, Kuoru Ting 43977788 …), the Long
  Corridor (way 43978818), the shore of Kunming Lake (way 43959793 of relation 2308772), Nanhu Island (relation
  2308773), the Seventeen-Arch Bridge (way 187196435), the Marble Boat (way 727042890), the Pailou (way 43977846),
  the cloister wall on the terrace (way 511188087), the stairs and the landing stages.
- Heights: Foxiang Ge 41 m, Long Corridor 728 m / 273 bays, bridge 150 × 8 m with 17 arches (zh.wikipedia 颐和园);
  terrace ~21 m (the usual figure; the article gives «42 m» for the stone terrace, read here as its top above the
  lake: 38.5 m); Longevity Hill ~60 m (en.wikipedia). Levels of the courts, halls and the summit from the terrain
  (Terrain Tiles/SRTM) and photos (±2 m); the other heights from the photos on Commons and the building depths
  (±15 %).

Axes (docs/MODEL_SPEC.md): +Y up, the axis of the hill faces +Z (south, to the lake), heading 175.3°; +X points
to 85.3° (east). Origin: the centre of the Tower of Buddhist Incense (OSM way 43977851). y = 0 is the water level
of Kunming Lake (ground_at: under the middle of the Seventeen-Arch Bridge); the tower stands 38.5 m above it.

    python model_sources/Q4132_summer_palace.py   -> models/Q4132/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, walls, extrude, offset, triangulate, ring_area, normals, write_glb  # noqa: E402

rng = np.random.default_rng(1764)
HEADING = 175.3

# ── Colours ──────────────────────────────────────────────────────────────────
YELLOW = (0.86, 0.64, 0.17)          # imperial yellow glazed tiles
YELLOW_D = (0.72, 0.50, 0.12)        # ridges
GREEN_T = (0.20, 0.46, 0.33)         # green glazed tiles (the edges of the yellow roofs)
GREY_T = (0.40, 0.41, 0.42)          # grey tiles
RED = (0.66, 0.17, 0.12)             # vermilion walls and columns
RED_D = (0.44, 0.11, 0.08)           # lattice doors and windows
WALL_RED = (0.60, 0.22, 0.17)        # red garden walls
TEAL = (0.16, 0.36, 0.42)            # painted brackets and beams under the eaves
GABLE = (0.60, 0.16, 0.12)           # red gables of the hip-and-gable roofs
MARBLE = (0.90, 0.89, 0.85)
MARBLE_D = (0.79, 0.78, 0.74)
STONE = (0.68, 0.67, 0.64)
TERRACE = (0.80, 0.77, 0.70)         # the pale stone of the great terrace
ROCK = (0.56, 0.53, 0.47)            # rockeries (Taihu stone) and the summit rock
PAVE = (0.60, 0.59, 0.56)
PAVE_L = (0.74, 0.73, 0.69)
GRASS = (0.33, 0.39, 0.21)           # the forest floor of the hill
GOLD = (0.86, 0.68, 0.24)
DARK = (0.09, 0.07, 0.06)
GLAZE = (0.80, 0.60, 0.27)           # yellow glazed tiles of the Sea of Wisdom's walls
GLAZE_G = (0.18, 0.50, 0.42)         # their green frames
BOAT = (0.83, 0.82, 0.79)            # the Marble Boat's pavilion, painted as marble
LEAF_C = (0.18, 0.29, 0.17)          # cypresses
LEAF_P = (0.22, 0.33, 0.18)          # pines
BARK = (0.33, 0.27, 0.21)
FOUND = -2.5

# ── Helpers and the Chinese-roof builder, copied from Q80290_forbidden_city.py ──────────────────────────
def sc(c, k=0.035):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    """A box between the given planes, without its bottom face (it always stands on something)."""
    m = box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)
    m.f = m.f[:10]
    return m


def place(m, a, cx, cz):
    """Turn a mesh built in local axes (long side along x) by a (radians, local x -> (cos a, sin a)) and move it."""
    c, s = math.cos(a), math.sin(a)
    x, z = m.v[:, 0].copy(), m.v[:, 2].copy()
    m.v[:, 0] = x * c - z * s + cx
    m.v[:, 2] = x * s + z * c + cz
    return m


def face_up(m):
    """Flip the faces of a surface so that it faces up."""
    if len(m.f):
        a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
        if np.cross(b - a, c - a)[:, 1].sum() < 0:
            m.f = m.f[:, ::-1]
    return m


def face_out(m, cx=0.0, cz=0.0):
    if len(m.f):
        a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
        n = np.cross(b - a, c - a)
        d = (a + b + c) / 3 - np.array([cx, 0, cz])
        if (n[:, 0] * d[:, 0] + n[:, 2] * d[:, 2]).sum() < 0:
            m.f = m.f[:, ::-1]
    return m


def pip(x, z, P):
    c = False
    n = len(P)
    for i in range(n):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            c = not c
    return c


def bbox(P):
    P = np.asarray(P, float)
    return P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


# ── Plans: the long axis of an outline, rectangles ──────────────────────────
def axis_of(P):
    """Angle of the long side of the smallest rectangle round P, snapped to the city grid within 4°."""
    P = np.asarray(P, float)
    best = None
    for i in range(len(P)):
        d = P[i] - P[i - 1]
        if np.hypot(*d) < 0.5:
            continue
        a = math.atan2(d[1], d[0])
        c, s = math.cos(a), math.sin(a)
        u = P[:, 0] * c + P[:, 1] * s; v = -P[:, 0] * s + P[:, 1] * c
        A = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or A < best[0]:
            best = (A, a)
    a = best[1] if best else 0.0
    k = round(a / (math.pi / 2))
    if abs(a - k * math.pi / 2) < math.radians(4):
        a = k * math.pi / 2
    return a % math.pi


def to_local(P, a):
    P = np.asarray(P, float)
    c, s = math.cos(a), math.sin(a)
    return np.stack([P[:, 0] * c + P[:, 1] * s, -P[:, 0] * s + P[:, 1] * c], 1)


def from_local(u, v, a):
    c, s = math.cos(a), math.sin(a)
    return u * c - v * s, u * s + v * c


def lrect(P, a):
    """Bounding rectangle of P in the axes turned by a -> (cx, cz, L along a, D across)."""
    Q = to_local(P, a)
    u0, u1, v0, v1 = Q[:, 0].min(), Q[:, 0].max(), Q[:, 1].min(), Q[:, 1].max()
    cx, cz = from_local((u0 + u1) / 2, (v0 + v1) / 2, a)
    return cx, cz, u1 - u0, v1 - v0


def _cluster(vals, tol):
    vals = sorted(vals)
    groups = [[vals[0]]]
    for x in vals[1:]:
        if x - groups[-1][-1] < tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [sum(g) / len(g) for g in groups]


def decompose(P, a, tol=0.9):
    """Rectilinear outline -> rectangles (u0, u1, v0, v1) in the axes turned by a (greedy, fewest of two ways)."""
    Q = to_local(P, a)
    us = _cluster(Q[:, 0], tol); vs = _cluster(Q[:, 1], tol)
    snap = lambda x, g: min(g, key=lambda y: abs(y - x))
    R = [(snap(u, us), snap(v, vs)) for u, v in Q]
    nu, nv = len(us) - 1, len(vs) - 1
    if nu < 1 or nv < 1:
        return []
    inside = np.zeros((nu, nv), bool)
    for i in range(nu):
        for j in range(nv):
            inside[i, j] = pip((us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2, R)

    def greedy(ins, U, V):
        used = np.zeros_like(ins)
        out = []
        for j in range(ins.shape[1]):
            for i in range(ins.shape[0]):
                if not ins[i, j] or used[i, j]:
                    continue
                i2 = i
                while i2 + 1 < ins.shape[0] and ins[i2 + 1, j] and not used[i2 + 1, j]:
                    i2 += 1
                j2 = j
                while j2 + 1 < ins.shape[1] and all(ins[k, j2 + 1] and not used[k, j2 + 1] for k in range(i, i2 + 1)):
                    j2 += 1
                used[i:i2 + 1, j:j2 + 1] = True
                out.append((U[i], U[i2 + 1], V[j], V[j2 + 1]))
        return out
    r1 = greedy(inside, us, vs)
    r2 = [(c, d, a_, b_) for a_, b_, c, d in greedy(inside.T, vs, us)]
    rs = r1 if len(r1) <= len(r2) else r2
    return [r for r in rs if min(r[1] - r[0], r[3] - r[2]) > 1.0]


# ── The Chinese roof ─────────────────────────────────────────────────────────
P_EXP = 1.6


def drop(t):
    """Fraction of the roof rise lost at distance t (0 ridge .. 1 eave) from the ridge: steep at the ridge, flat
    at the eaves (the concave Chinese slope)."""
    return 1 - (1 - t) ** P_EXP


def _rings(hx_f, hz_f, y_f, ts, n, up, out_, t0=0.0):
    rings = []
    for t in ts:
        hx, hz, y = hx_f(t), hz_f(t), y_f(t)
        pts = []
        for s in range(4):
            for i in range(n):
                u = -1 + 2 * i / n
                if s == 0:
                    pts.append((u * hx, y, hz))
                elif s == 1:
                    pts.append((hx, y, -u * hz))
                elif s == 2:
                    pts.append((-u * hx, y, -hz))
                else:
                    pts.append((-hx, y, u * hz))
        R = np.array(pts, float)
        w = ((t - t0) / (1 - t0)) ** 3 if t > t0 else 0.0
        if w > 0:
            cx = np.clip(np.abs(R[:, 0]) / max(hx, 1e-6), 0, 1)
            cz = np.clip(np.abs(R[:, 2]) / max(hz, 1e-6), 0, 1)
            c = (cx * cz) ** 3 * w
            R[:, 1] += up * c
            R[:, 0] += np.sign(R[:, 0]) * out_ * c
            R[:, 2] += np.sign(R[:, 2]) * out_ * c
        rings.append(R)
    return rings


def _sheet(rings, c):
    """Quads between consecutive rings (each the same length, cyclic)."""
    V = np.vstack(rings)
    m = len(rings[0])
    F = []
    for k in range(len(rings) - 1):
        a, b = k * m, (k + 1) * m
        for i in range(m):
            j = (i + 1) % m
            F += [(a + i, b + i, b + j), (a + i, b + j, a + j)]
    return Mesh(V, F, c)


def _drop_degenerate(m):
    if not len(m.f):
        return m
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    m.f = m.f[ar > 1e-6]
    return m


def compact(m):
    """Drop the vertices no face uses (the bottoms of the boxes, collapsed ridges)."""
    used = np.unique(m.f)
    remap = np.full(len(m.v), -1, np.int64)
    remap[used] = np.arange(len(used))
    m.v, m.c, m.f = m.v[used], m.c[used], remap[m.f]
    return m


def _fascia(R, th, c):
    m = _sheet([R, R - np.array([0, th, 0])], c)
    return face_out(m)


def roof(L, D, ye, yr, kind, c, detail=1, up=None, ridge=True, chiwen=False, gable_c=GABLE, fascia=True, tg=0.5):
    """A Chinese roof over an eave rectangle L (x) × D (z), L ≥ D, centred on the origin: eaves at ye, ridge at yr.
    kind: 'wudian' (hip), 'xieshan' (hip-and-gable), 'gable' (yingshan), 'zanjian' (pyramidal). Returns meshes."""
    out = []
    H = max(yr - ye, 0.3)
    hx0, hz0 = L / 2, D / 2
    n = {0: 2, 1: 3, 2: 5}[detail]
    K = {0: 2, 1: 3, 2: 5}[detail]
    if up is None:
        up = float(np.clip(0.045 * D, 0.15, 1.5))
    out_ = up * 0.6
    hr = float(np.clip(0.045 * D, 0.25, 1.4))                  # ridge height
    yf = lambda t: yr - H * drop(t)
    if kind == "gable":
        xs = np.linspace(-hx0, hx0, (max(2, n - 1) if detail else 1) + 1)
        ts = np.linspace(0, 1, K + 1)
        for sgn in (1, -1):
            V, F = [], []
            for t in ts:
                for x in xs:
                    V.append((x, yf(t), sgn * hz0 * t))
            nx = len(xs)
            for k in range(K):
                for i in range(nx - 1):
                    a, b = k * nx + i, (k + 1) * nx + i
                    F += [(a, b, b + 1), (a, b + 1, a + 1)]
            out.append(face_up(Mesh(V, F, c)))
            if fascia and detail:
                e = np.array([(x, ye, sgn * hz0) for x in xs])
                f = Mesh(np.vstack([e, e - [0, min(0.5, 0.06 * D + 0.15), 0]]),
                         [(i, i + 1, nx + i + 1) for i in range(nx - 1)] + [(i, nx + i + 1, nx + i) for i in range(nx - 1)], TEAL)
                out.append(face_out(f))
        for sx in (1, -1):                          # the gable walls, a little inside the verge
            x = sx * (hx0 - 0.25)
            prof = [(sgn * hz0 * t, yf(t)) for sgn in (1,) for t in ts[::-1]] + [(-hz0 * t, yf(t)) for t in ts[1:]]
            V = [(x, ye - 0.6, 0.0)] + [(x, y, z) for z, y in prof]
            F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
            out.append(face_out(Mesh(V, F, gable_c)))
        if ridge:
            out.append(B(-hx0 + 0.1, hx0 - 0.1, yr - hr * 0.35, yr + hr * 0.65, -hr * 0.4, hr * 0.4, YELLOW_D if c == YELLOW else sc(c, 0)))
        return out
    if kind == "zanjian":
        rh = max(0.0, (L - D) / 2)
        t0 = 0.0
        ts = np.linspace(0, 1, K + 1) ** 0.9
        rings = _rings(lambda t: rh + (hx0 - rh) * t, lambda t: hz0 * t, yf, ts, n, up, out_, t0)
        out.append(face_up(_drop_degenerate(_sheet(rings, c))))
        if fascia and detail:
            out.append(_fascia(rings[-1], float(np.clip(0.05 * D, 0.25, 0.9)), TEAL))
        if rh < 0.3:                                 # the gilded finial
            r = float(np.clip(0.05 * D, 0.35, 1.3))
            out.append(lathe([(r * 1.2, 0), (r * 1.3, r * 0.4), (r * 0.5, r * 0.8), (r * 0.9, r * 1.3), (r * 1.0, r * 1.9),
                              (r * 0.6, r * 2.6), (0.0, r * 3.0)], GOLD, 8).T(0, yr - 0.2, 0))
        elif ridge:
            out.append(B(-rh, rh, yr - hr * 0.35, yr + hr * 0.65, -hr * 0.4, hr * 0.4, YELLOW_D))
        return out
    if kind == "wudian":
        rh = min(hx0 - 0.5, max(0.0, (L - D) / 2 + 0.08 * L))   # tuishan: the ridge pushed out
        ts = np.linspace(0, 1, K + 1) ** 0.9
        rings = _rings(lambda t: rh + (hx0 - rh) * t, lambda t: hz0 * t, yf, ts, n, up, out_)
        out.append(face_up(_drop_degenerate(_sheet(rings, c))))
        if fascia and detail:
            out.append(_fascia(rings[-1], float(np.clip(0.05 * D, 0.25, 1.0)), TEAL))
        if ridge:
            rc = YELLOW_D if c == YELLOW else sc(c, 0)
            out.append(B(-rh - hr * 0.3, rh + hr * 0.3, yr - hr * 0.35, yr + hr * 0.65, -hr * 0.4, hr * 0.4, rc))
            if detail >= 2:
                for s in range(4):
                    pts = [R[s * n] + [0, hr * 0.25, 0] for R in rings]
                    out.append(tube(pts, hr * 0.32, rc, 4))
            if chiwen:
                for sx in (-1, 1):
                    out.append(B(sx * (rh + hr * 0.3) - hr * 0.45, sx * (rh + hr * 0.3) + hr * 0.45, yr, yr + hr * 1.8, -hr * 0.3, hr * 0.3, rc))
        return out
    # xieshan: the lower part hipped (45° hips) up to t = tg, then a gable roof with red gables
    rh = hx0 - hz0
    ts = tg + (1 - tg) * np.linspace(0, 1, max(2, K - 1) + 1)
    rings = _rings(lambda t: rh + (hx0 - rh) * t, lambda t: hz0 * t, yf, ts, n, up, out_, tg)
    out.append(face_up(_drop_degenerate(_sheet(rings, c))))
    if fascia and detail:
        out.append(_fascia(rings[-1], float(np.clip(0.05 * D, 0.25, 1.0)), TEAL))
    gx = rh + (hx0 - rh) * tg
    tu = np.linspace(0, tg, max(2, K - 1) + 1)
    xs = np.linspace(-gx - 0.15 * hz0 * tg, gx + 0.15 * hz0 * tg, max(2, n - 1) + 1)
    for sgn in (1, -1):
        V, F = [], []
        for t in tu:
            for x in xs:
                V.append((x, yf(t), sgn * hz0 * t))
        nx = len(xs)
        for k in range(len(tu) - 1):
            for i in range(nx - 1):
                a, b = k * nx + i, (k + 1) * nx + i
                F += [(a, b, b + 1), (a, b + 1, a + 1)]
        out.append(face_up(Mesh(V, F, c)))
    for sx in (1, -1):
        x = sx * (gx - 0.1 * hz0 * tg)
        prof = [(hz0 * t, yf(t)) for t in tu[::-1]] + [(-hz0 * t, yf(t)) for t in tu[1:]]
        V = [(x, yf(tg) - 0.05, 0.0)] + [(x, y - 0.05, z) for z, y in prof]
        F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
        out.append(face_out(Mesh(V, F, gable_c)))
    if ridge:
        rc = YELLOW_D if c == YELLOW else sc(c, 0)
        out.append(B(-gx - 0.1, gx + 0.1, yr - hr * 0.35, yr + hr * 0.65, -hr * 0.4, hr * 0.4, rc))
        if chiwen:
            for sx in (-1, 1):
                out.append(B(sx * gx - hr * 0.45, sx * gx + hr * 0.45, yr, yr + hr * 1.8, -hr * 0.3, hr * 0.3, rc))
        if detail >= 2:
            for s in range(4):
                pts = [R[s * n] + [0, hr * 0.25, 0] for R in rings]
                out.append(tube(pts, hr * 0.3, rc, 4))
    return out


def skirt(L, D, ye, Lu, Du, ys, c, detail=1):
    """The lower roof of double eaves: from the eave rectangle L × D at ye up to the upper body Lu × Du at ys."""
    n = {0: 2, 1: 3, 2: 5}[detail]
    t_in = Du / D
    rh = (Lu / 2 - (L / 2) * t_in) / max(1 - t_in, 1e-3)
    ts = t_in + (1 - t_in) * np.linspace(0, 1, 3)
    up = float(np.clip(0.04 * D, 0.2, 1.4))
    yf = lambda t: ye + (ys - ye) * ((1 - t) / (1 - t_in)) ** 0.8
    rings = _rings(lambda t: rh + (L / 2 - rh) * t, lambda t: (D / 2) * t, yf, ts, n, up, up * 0.6, t_in)
    return [face_up(_sheet(rings, c)), _fascia(rings[-1], float(np.clip(0.04 * D, 0.25, 0.9)), TEAL)]


def body(Lb, Db, y0, y1, col=RED, doors=True, band=True):
    """Red walls and columns of a hall (Lb × Db, from y0 to y1), the painted band under the eaves, lattice doors."""
    out = [walls(rect(-Lb / 2, Lb / 2, -Db / 2, Db / 2), y0, y1, col)]
    h = y1 - y0
    if band and h > 2.2 and Lb > 5:
        bh = min(0.9, 0.18 * h)
        out.append(walls(rect(-Lb / 2 - 0.03, Lb / 2 + 0.03, -Db / 2 - 0.03, Db / 2 + 0.03), y1 - bh, y1, TEAL))
    if doors and h > 2.5 and Lb > 4:
        top = y1 - (min(0.9, 0.18 * h) if band else 0) - 0.35
        for sz in (1, -1):
            V = [(-Lb / 2 + 1.0, y0 + 0.4, sz * (Db / 2 + 0.04)), (Lb / 2 - 1.0, y0 + 0.4, sz * (Db / 2 + 0.04)),
                 (Lb / 2 - 1.0, top, sz * (Db / 2 + 0.04)), (-Lb / 2 + 1.0, top, sz * (Db / 2 + 0.04))]
            out.append(face_out(Mesh(V, [(0, 1, 2), (0, 2, 3)], RED_D)))
    return out


def hall(cx, cz, a, L, D, base, ye, yr, kind, rc=YELLOW, Lb=None, Db=None, plat=None, plat_c=MARBLE, double=None,
         detail=None, chiwen=False, body_c=RED, doors=True):
    """A hall: platform, body, (skirt), roof. L × D = the (lower) eave rectangle along a; base = floor level.
    double = (ys, Lu, Du, ye2, Lt, Dt): skirt up to ys at the upper body Lu × Du, upper eaves Lt × Dt at ye2."""
    if L < D:
        L, D, a = D, L, a + math.pi / 2
        if Lb is not None:
            Lb, Db = Db, Lb
        if double:
            ys, Lu, Du, ye2, Lt, Dt = double
            double = (ys, Du, Lu, ye2, Dt, Lt)
        if plat not in (None, False):
            plat = (plat[1], plat[0])
    if detail is None:
        detail = 2 if D > 24 else (1 if D > 13 else 0)
    o = float(np.clip(0.11 * D, 0.5, 3.2))
    if Lb is None:
        Lb, Db = L - 2 * o, D - 2 * o
    Lb, Db = max(Lb, 1.0), max(Db, 1.0)
    out = []
    if plat is not False and (base > 0.05 or plat):
        Lp, Dp = plat if plat else (Lb + 2 * 0.7 * o + 0.4, Db + 2 * 0.7 * o + 0.4)
        out.append(B(-Lp / 2, Lp / 2, FOUND, base, -Dp / 2, Dp / 2, sc(plat_c, 0.02)))
    if double:
        ys, Lu, Du, ye2, Lt, Dt = double
        Hs = ys - ye
        yb1 = ye + Hs * 0.25
        out += body(Lb, Db, base, yb1, body_c, doors)
        out += skirt(L, D, ye, Lu, Du, ys, rc, detail)
        Hu = yr - ye2
        ou = (Dt - Du) / 2
        yb2 = ye2 + Hu * (max(ou, 0.3) / (Dt / 2)) ** P_EXP
        out += body(Lu, Du, ys - 0.3, yb2, body_c, doors=False)
        out += roof(Lt, Dt, ye2, yr, kind, rc, detail, chiwen=chiwen)
    else:
        H = yr - ye
        yb = ye + H * (o / (D / 2)) ** P_EXP if kind != "gable" else ye + 0.1
        out += body(Lb, Db, base, yb, body_c, doors and detail > 0)
        out += roof(L, D, ye, yr, kind, rc, detail, chiwen=chiwen)
    return [place(m, a, cx, cz) for m in out]


# ── Walls with tiled coping ─────────────────────────────────────────────────
def pwall(p0, p1, h, th=1.3, c=WALL_RED, cop=YELLOW, y0=FOUND):
    """A palace wall from p0 to p1 (x, z), h high, with its yellow-tiled coping."""
    (x0, z0), (x1, z1) = p0, p1
    Lw = math.hypot(x1 - x0, z1 - z0)
    if Lw < 0.3:
        return []
    a = math.atan2(z1 - z0, x1 - x0)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    out = [B(-Lw / 2, Lw / 2, y0, h - 0.35, -th / 2, th / 2, c)]
    w = th / 2 + 0.35
    V = [(-Lw / 2 - 0.2, h - 0.45, -w), (Lw / 2 + 0.2, h - 0.45, -w), (Lw / 2 + 0.2, h + 0.25, 0), (-Lw / 2 - 0.2, h + 0.25, 0),
         (-Lw / 2 - 0.2, h - 0.45, w), (Lw / 2 + 0.2, h - 0.45, w)]
    m = Mesh(V, [(0, 2, 1), (0, 3, 2), (4, 5, 2), (4, 2, 3), (0, 4, 3), (1, 2, 5)], cop)
    out.append(m)
    return [place(q, a, cx, cz) for q in out]


def balustrade(p0, p1, y, c=MARBLE, h=1.05, step=5.5, posts=True):
    """A marble balustrade from p0 to p1 at level y: a rail and posts."""
    (x0, z0), (x1, z1) = p0, p1
    Lw = math.hypot(x1 - x0, z1 - z0)
    if Lw < 0.6:
        return []
    a = math.atan2(z1 - z0, x1 - x0)
    out = [B(-Lw / 2, Lw / 2, y, y + h * 0.85, -0.13, 0.13, c)]
    if posts:
        n = max(1, int(Lw / step))
        for k in range(n + 1):
            u = -Lw / 2 + Lw * k / n
            out.append(B(u - 0.17, u + 0.17, y, y + h * 1.18, -0.17, 0.17, c))
    return [place(m, a, (x0 + x1) / 2, (z0 + z1) / 2) for m in out]


def ring_edges(P):
    P = [tuple(p) for p in P]
    if ring_area(P) < 0:
        P = P[::-1]
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d < 1e-6:
            continue
        nx, nz = (b[1] - a[1]) / d, -(b[0] - a[0]) / d          # outward normal of a counter-clockwise ring
        yield a, b, (nx, nz)


def wedge(P, h, dirv, c):
    """A stair or ramp: the outline P rising from 0 on the downhill side (dirv) to h on the other."""
    P = [tuple(p) for p in P]
    pts, tris = triangulate(P)
    pr = pts @ np.array(dirv)
    lo, hi = pr.min(), pr.max()
    ys = h * (1 - (pr - lo) / max(hi - lo, 1e-6))
    top = Mesh(np.stack([pts[:, 0], ys, pts[:, 1]], 1), tris[:, ::-1], c)
    V, F = [], []
    Q = list(pts)
    for i in range(len(Q)):
        j = (i + 1) % len(Q)
        o = len(V)
        V += [(Q[i][0], FOUND, Q[i][1]), (Q[j][0], FOUND, Q[j][1]), (Q[j][0], max(ys[j], 0.05), Q[j][1]), (Q[i][0], max(ys[i], 0.05), Q[i][1])]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    side = Mesh(V, F, sc(c, 0.01))
    cx, cz = pts.mean(0)
    return [face_up(top), face_out(side, cx, cz)]


# OpenStreetMap (© OpenStreetMap contributors, ODbL) in model axes, and the terrain grid (Terrain Tiles / SRTM, m above sea level)
_DATA = r"""{"b":{"43977739":{"n":"","P":[[-292.3,52.9],[-282.5,52.5],[-282.1,61.4],[-291.9,61.8]],"b":"yes"},"43977740":{"n":"听鹂馆","P":[[-274.6,86.2],[-255.8,85.6],[-255.5,98.4],[-274.3,98.9]],"b":"yes"},"43977741":{"n":"","P":[[-255.8,85.6],[-237.0,85.2],[-236.7,97.9],[-255.5,98.4]],"b":"yes"},"43977742":{"n":"善现寺","P":[[93.7,-119.0],[104.1,-119.3],[104.3,-112.6],[93.8,-112.4]],"b":"yes"},"43977743":{"n":"","P":[[69.9,-99.6],[70.0,-89.1],[63.3,-89.1],[63.2,-99.5]],"b":"yes"},"43977744":{"n":"","P":[[36.8,-95.7],[36.5,-85.2],[29.8,-85.5],[30.1,-95.9]],"b":"yes"},"43977745":{"n":"","P":[[-45.7,36.9],[-34.5,36.9],[-34.5,45.6],[-45.8,45.5]],"b":"yes"},"43977746":{"n":"芳辉殿","P":[[-34.2,81.9],[-22.3,82.0],[-22.6,101.5],[-34.5,101.3]],"b":"yes"},"43977747":{"n":"耳殿","P":[[-28.3,63.5],[-14.9,63.6],[-15.0,73.5],[-28.4,73.4]],"b":"yes"},"43977748":{"n":"","P":[[16.9,43.9],[27.7,43.7],[27.7,50.0],[16.9,50.1]],"b":"yes"},"43977749":{"n":"","P":[[-33.2,116.7],[-21.4,116.8],[-21.6,136.3],[-33.5,136.2]],"b":"yes"},"43977750":{"n":"","P":[[22.6,114.2],[34.5,114.3],[34.2,133.8],[22.3,133.7]],"b":"yes"},"43977751":{"n":"","P":[[-52.5,111.8],[-45.4,111.9],[-45.5,128.4],[-52.6,128.3]],"b":"yes"},"43977752":{"n":"铜亭","P":[[-70.6,4.0],[-63.3,3.7],[-63.0,10.6],[-70.3,10.9]],"b":"yes"},"43977753":{"n":"转轮藏殿","P":[[38.0,-14.1],[56.2,-15.5],[57.0,-7.8],[38.9,-6.5]],"b":"yes"},"43977761":{"n":"","P":[[542.2,48.8],[547.9,48.6],[548.3,58.1],[542.5,58.4]],"b":"yes"},"43977762":{"n":"","P":[[528.5,116.1],[547.6,115.5],[547.9,124.8],[528.8,125.4]],"b":"yes"},"43977763":{"n":"","P":[[546.0,127.1],[551.7,127.0],[552.0,136.7],[546.3,136.9]],"b":"yes"},"43977764":{"n":"","P":[[524.6,128.7],[530.3,128.5],[530.6,138.3],[524.9,138.5]],"b":"yes"},"43977765":{"n":"","P":[[553.0,37.2],[574.7,36.5],[575.0,44.9],[553.2,45.5]],"b":"yes"},"43977766":{"n":"","P":[[551.0,48.7],[556.8,48.3],[557.3,57.3],[551.5,57.6]],"b":"yes"},"43977767":{"n":"","P":[[571.5,47.8],[577.3,47.5],[577.6,57.1],[571.9,57.3]],"b":"yes"},"43977768":{"n":"","P":[[553.0,66.9],[576.8,65.7],[577.3,75.5],[553.6,76.8]],"b":"yes"},"43977770":{"n":"","P":[[557.1,83.6],[576.2,83.0],[576.5,92.3],[557.3,92.9]],"b":"yes"},"43977771":{"n":"","P":[[554.2,97.9],[559.9,97.8],[560.2,107.6],[554.5,107.7]],"b":"yes"},"43977772":{"n":"","P":[[575.4,95.5],[580.5,95.3],[580.9,111.7],[575.8,111.8]],"b":"yes"},"43977774":{"n":"","P":[[560.9,126.8],[561.1,145.3],[554.7,145.3],[554.4,126.9]],"b":"yes"},"43977791":{"n":"","P":[[46.5,-79.5],[56.7,-79.6],[56.7,-69.9],[46.5,-69.9]],"b":"yes"},"43977792":{"n":"耳殿","P":[[14.9,62.5],[28.3,62.6],[28.2,72.6],[14.8,72.5]],"b":"yes"},"43977807":{"n":"","P":[[-448.0,67.4],[-448.1,62.7],[-429.3,62.7],[-429.3,67.4]],"b":"yes"},"43977818":{"n":"","P":[[-277.0,51.3],[-250.4,50.4],[-250.0,63.2],[-276.6,64.1]],"b":"yes"},"43977819":{"n":"","P":[[-229.9,57.1],[-215.1,56.5],[-214.7,66.2],[-229.6,66.7]],"b":"yes"},"43977820":{"n":"排云殿","P":[[-13.7,61.8],[12.8,61.9],[12.7,81.4],[-13.7,81.3]],"b":"yes"},"43977822":{"n":"五圣祠","P":[[-444.3,78.7],[-444.0,70.3],[-433.3,70.6],[-433.5,79.0]],"b":"yes"},"43977823":{"n":"","P":[[-365.7,81.1],[-365.4,71.2],[-354.6,71.6],[-354.9,81.4]],"b":"yes"},"43977824":{"n":"","P":[[-342.9,68.1],[-325.4,67.2],[-324.8,78.0],[-342.4,78.8]],"b":"yes"},"43977825":{"n":"","P":[[-316.9,67.5],[-301.2,66.7],[-300.6,77.3],[-316.3,78.2]],"b":"yes"},"43977826":{"n":"","P":[[-342.9,55.1],[-326.0,54.4],[-325.5,65.1],[-342.5,65.9]],"b":"yes"},"43977827":{"n":"","P":[[-343.1,99.5],[-324.3,98.8],[-323.9,109.2],[-332.1,109.5],[-331.7,120.5],[-323.4,120.2],[-323.1,129.3],[-342.0,130.0]],"b":"yes"},"43977828":{"n":"","P":[[-249.3,67.6],[-238.5,67.7],[-238.6,80.1],[-249.4,80.0]],"b":"yes"},"43977829":{"n":"","P":[[-289.1,68.5],[-278.3,68.6],[-278.3,82.0],[-289.1,82.0]],"b":"yes"},"43977830":{"n":"","P":[[-226.9,78.9],[-216.7,78.7],[-216.5,86.6],[-226.7,86.8]],"b":"yes"},"43977831":{"n":"","P":[[-293.4,86.6],[-274.6,86.2],[-274.3,98.9],[-293.1,99.4]],"b":"yes"},"43977832":{"n":"","P":[[-382.6,22.5],[-397.4,22.6],[-397.5,4.5],[-390.5,4.5],[-390.4,14.8],[-382.6,14.8]],"b":"yes"},"43977833":{"n":"","P":[[-370.6,-19.2],[-370.6,-7.5],[-379.5,-7.4],[-379.6,-19.1]],"b":"yes"},"43977834":{"n":"","P":[[-358.7,5.5],[-358.7,17.2],[-368.0,17.2],[-368.0,5.6]],"b":"yes"},"43977835":{"n":"","P":[[-352.8,22.4],[-352.9,34.1],[-359.5,34.0],[-359.4,22.4]],"b":"yes"},"43977836":{"n":"","P":[[-246.1,51.5],[-236.3,51.0],[-235.9,60.0],[-245.7,60.4]],"b":"yes"},"43977837":{"n":"","P":[[-248.8,-33.4],[-235.6,-34.3],[-235.1,-26.4],[-248.2,-25.5]],"b":"yes"},"43977838":{"n":"","P":[[-290.6,12.2],[-278.9,11.8],[-278.6,20.2],[-290.4,20.6]],"b":"yes"},"43977839":{"n":"画中游","P":[[-268.1,22.4],[-264.5,20.5],[-259.8,22.2],[-258.2,25.9],[-259.6,29.9],[-264.2,31.8],[-267.9,30.1],[-269.5,25.6]],"b":"yes"},"43977840":{"n":"","P":[[-249.2,9.9],[-238.9,9.7],[-238.8,17.4],[-249.1,17.6]],"b":"yes"},"43977841":{"n":"","P":[[-271.4,-9.4],[-259.3,-10.2],[-258.7,-0.8],[-270.8,0.0]],"b":"yes"},"43977842":{"n":"","P":[[-205.2,85.3],[-200.6,85.2],[-197.2,88.4],[-197.1,93.0],[-200.3,96.4],[-205.0,96.5],[-208.3,93.3],[-208.4,88.7]],"b":"yes"},"43977843":{"n":"","P":[[-207.0,130.4],[-200.8,130.5],[-193.1,130.7],[-193.3,139.4],[-207.2,139.1]],"b":"yes"},"43977844":{"n":"二宫门","P":[[-5.3,109.8],[-5.4,103.7],[5.2,103.5],[5.4,109.5]],"b":"yes"},"43977845":{"n":"排云门","P":[[-10.6,138.7],[10.5,138.3],[10.7,152.5],[-10.3,152.8]],"b":"yes"},"43977847":{"n":"","P":[[-71.8,78.6],[-52.7,78.0],[-52.5,85.0],[-71.6,85.7]],"b":"yes"},"43977848":{"n":"","P":[[-44.4,103.7],[-36.3,103.7],[-36.2,143.6],[-44.3,143.6]],"b":"yes"},"43977849":{"n":"","P":[[-90.7,99.7],[-83.9,100.0],[-84.9,127.0],[-91.7,126.8]],"b":"yes"},"43977850":{"n":"","P":[[-81.9,111.8],[-74.8,111.9],[-74.9,128.3],[-82.0,128.3]],"b":"yes"},"43977851":{"n":"佛香阁","P":[[-3.9,-9.0],[3.6,-9.1],[9.0,-3.9],[9.1,3.6],[3.9,9.0],[-3.6,9.1],[-9.0,3.9],[-9.1,-3.6]],"b":"yes"},"43977852":{"n":"智慧海","P":[[-11.8,-51.7],[17.8,-53.4],[18.6,-39.1],[-11.0,-37.5]],"b":"yes"},"43977853":{"n":"德晖殿","P":[[-8.5,34.6],[13.0,34.6],[13.0,45.3],[-8.5,45.3]],"b":"yes"},"43977854":{"n":"","P":[[-28.0,45.6],[-17.2,45.5],[-17.1,51.8],[-27.9,51.9]],"b":"yes"},"43977855":{"n":"","P":[[-152.7,48.0],[-133.5,47.1],[-133.0,58.6],[-152.2,59.5]],"b":"yes"},"43977856":{"n":"","P":[[-43.9,-7.4],[-36.5,-7.7],[-36.2,-0.8],[-43.6,-0.5]],"b":"yes"},"43977860":{"n":"","P":[[-5.9,-111.7],[4.5,-111.9],[4.7,-105.3],[-5.7,-105.0]],"b":"yes"},"43977871":{"n":"紫霄殿","P":[[22.2,79.9],[34.1,80.0],[33.8,99.5],[21.9,99.4]],"b":"yes"},"43977872":{"n":"水木自亲","P":[[362.1,109.8],[382.0,108.3],[382.7,118.2],[362.8,119.7]],"b":"yes"},"43977873":{"n":"","P":[[51.1,95.7],[68.9,95.6],[68.9,103.8],[51.2,103.9]],"b":"yes"},"43977874":{"n":"","P":[[80.0,92.5],[86.5,92.7],[85.9,119.0],[79.4,118.9]],"b":"yes"},"43977875":{"n":"","P":[[38.2,101.3],[45.3,101.5],[44.0,141.3],[37.0,141.1]],"b":"yes"},"43977876":{"n":"","P":[[195.0,113.2],[209.4,112.9],[209.5,122.8],[195.2,123.0]],"b":"yes"},"43977877":{"n":"","P":[[30.4,33.5],[41.6,33.6],[41.6,42.2],[30.3,42.1]],"b":"yes"},"43977878":{"n":"","P":[[34.7,71.5],[44.9,71.2],[45.1,78.7],[34.9,78.9]],"b":"yes"},"43977879":{"n":"","P":[[50.5,74.1],[66.2,73.7],[66.4,78.9],[50.6,79.4]],"b":"yes"},"43977880":{"n":"写秋轩","P":[[116.4,16.1],[116.6,8.6],[123.7,8.7],[123.5,16.3]],"b":"yes"},"43977881":{"n":"","P":[[130.5,12.0],[130.0,4.8],[143.4,3.9],[143.9,11.1]],"b":"yes"},"43977882":{"n":"","P":[[147.9,7.7],[154.4,7.8],[154.3,14.4],[147.8,14.3]],"b":"yes"},"43977883":{"n":"","P":[[161.9,10.7],[173.6,10.4],[173.8,18.9],[162.1,19.1]],"b":"yes"},"43977884":{"n":"","P":[[162.1,27.0],[172.8,26.8],[172.9,34.9],[162.3,35.2]],"b":"yes"},"43977885":{"n":"","P":[[220.9,19.0],[234.8,18.4],[235.2,27.9],[221.3,28.5]],"b":"yes"},"43977886":{"n":"","P":[[193.5,49.3],[209.8,48.5],[210.3,57.8],[194.0,58.6]],"b":"yes"},"43977887":{"n":"","P":[[218.9,58.2],[218.7,68.2],[211.5,67.9],[211.8,58.0]],"b":"yes"},"43977888":{"n":"霞芬室","P":[[460.7,181.0],[461.9,198.9],[453.4,199.4],[452.2,181.6]],"b":"yes"},"43977889":{"n":"藕香榭","P":[[418.0,182.5],[427.8,182.1],[428.4,199.6],[418.7,199.9]],"b":"yes"},"43977890":{"n":"","P":[[413.3,149.6],[420.8,149.5],[420.9,160.5],[413.4,160.6]],"b":"yes"},"43977891":{"n":"近西轩","P":[[417.4,118.9],[426.4,118.7],[426.8,135.6],[417.8,135.8]],"b":"yes"},"43977892":{"n":"","P":[[354.4,42.3],[387.6,40.4],[388.2,51.2],[355.0,53.1]],"b":"yes"},"43977893":{"n":"乐寿堂","P":[[356.4,68.7],[386.6,67.7],[387.1,82.9],[356.9,83.9]],"b":"yes"},"43977894":{"n":"","P":[[343.7,88.6],[353.5,88.6],[353.5,104.6],[343.6,104.5]],"b":"yes"},"43977895":{"n":"永寿斋","P":[[414.5,48.8],[427.2,48.6],[427.7,69.9],[415.0,70.2]],"b":"yes"},"43977896":{"n":"舒华布实","P":[[391.1,85.5],[400.3,85.1],[401.0,100.9],[391.8,101.3]],"b":"yes"},"43977897":{"n":"","P":[[395.7,43.2],[395.5,37.2],[413.1,36.6],[413.3,42.7]],"b":"yes"},"43977902":{"n":"景福阁","P":[[473.3,-57.7],[473.2,-64.6],[490.9,-64.8],[491.0,-58.0],[494.9,-58.1],[495.1,-44.5],[491.2,-44.4],[491.2,-39.4],[474.0,-39.2],[473.9,-43.9],[470.0,-43.8],[469.8,-57.6]],"b":"yes"},"43977904":{"n":"","P":[[583.6,125.8],[583.9,144.3],[577.4,144.3],[577.2,125.9]],"b":"yes"},"43977911":{"n":"仁寿殿","P":[[486.1,170.5],[509.6,169.6],[511.0,205.0],[487.4,205.9]],"b":"yes"},"43977913":{"n":"","P":[[523.8,38.4],[545.4,37.5],[545.8,46.1],[524.2,47.1]],"b":"yes"},"43977914":{"n":"","P":[[522.1,49.6],[527.9,49.4],[528.2,58.9],[522.5,59.1]],"b":"yes"},"43977915":{"n":"","P":[[523.7,68.0],[547.4,66.8],[547.9,76.6],[524.2,77.9]],"b":"yes"},"43977916":{"n":"","P":[[526.8,85.6],[545.9,85.0],[546.2,94.4],[527.1,94.9]],"b":"yes"},"43977917":{"n":"","P":[[524.3,98.2],[529.4,98.0],[529.9,114.4],[524.8,114.5]],"b":"yes"},"43977918":{"n":"","P":[[545.1,97.6],[550.8,97.4],[551.1,107.2],[545.4,107.3]],"b":"yes"},"43977919":{"n":"","P":[[554.2,113.8],[581.2,113.0],[581.5,123.6],[554.5,124.4]],"b":"yes"},"43977920":{"n":"","P":[[523.2,-36.7],[540.1,-36.9],[540.1,-30.1],[523.3,-29.9]],"b":"yes"},"43977921":{"n":"益寿堂","P":[[510.7,-95.2],[545.4,-97.9],[547.7,-68.6],[532.2,-67.4],[513.0,-65.9]],"b":"yes"},"43978817":{"n":"宿云檐城关","P":[[-390.1,-109.2],[-381.5,-110.1],[-373.9,-110.9],[-372.8,-100.2],[-380.3,-99.4],[-389.0,-98.5]],"b":"triumphal_arch"},"43978819":{"n":"大戏台","P":[[475.7,106.2],[475.1,93.2],[493.4,92.4],[494.0,105.2],[497.9,105.0],[498.6,120.9],[470.8,122.2],[470.1,106.5]],"b":"yes"},"43978820":{"n":"德和园","P":[[468.5,68.9],[501.7,67.2],[502.4,82.1],[469.3,83.8]],"b":"yes"},"43978821":{"n":"","P":[[472.1,43.3],[494.4,42.2],[494.9,53.2],[472.7,54.2]],"b":"yes"},"43978822":{"n":"","P":[[455.7,54.6],[459.1,54.5],[464.6,54.2],[465.1,69.4],[460.2,69.6],[456.2,69.7]],"b":"yes"},"43978823":{"n":"","P":[[502.8,53.1],[512.2,52.7],[513.1,66.7],[503.4,67.1]],"b":"yes"},"412745922":{"n":"乐农轩","P":[[567.5,-84.6],[566.2,-66.4],[557.6,-67.0],[558.9,-85.2]],"b":"yes"},"412745924":{"n":"","P":[[517.4,165.1],[516.8,151.7],[535.2,150.7],[535.9,164.2]],"b":"yes"},"579104635":{"n":"玉澜堂","P":[[419.5,179.5],[437.8,178.7],[455.1,177.9],[454.6,166.8],[437.3,167.6],[419.0,168.4]],"b":"yes"},"579104636":{"n":"宜芸馆","P":[[424.1,106.6],[424.4,117.6],[442.8,117.1],[442.4,106.0]],"b":"yes"},"638771230":{"n":"","P":[[266.7,46.2],[266.7,60.6],[271.9,60.6],[272.7,46.3]],"b":"yes"},"638771231":{"n":"","P":[[135.3,67.1],[135.3,81.5],[140.5,81.5],[141.2,67.2]],"b":"yes"},"638771232":{"n":"","P":[[195.4,-92.2],[195.8,-85.0],[201.7,-85.3],[201.2,-92.6]],"b":"yes"},"727038441":{"n":"千峰彩翠","P":[[201.3,-47.9],[199.0,-43.9],[203.0,-41.6],[207.0,-39.3],[209.3,-43.3]],"b":"yes"},"727040825":{"n":"紫气东来城关","P":[[577.6,2.9],[582.8,3.0],[588.1,3.0],[588.0,10.7],[582.6,10.6],[577.6,10.6]],"b":"yes"},"1249466266":{"n":"敷华亭","P":[[23.4,-9.4],[23.7,-3.1],[29.0,-3.4],[28.8,-9.7]],"b":"yes"},"1249466267":{"n":"转轮亭","P":[[57.1,-6.1],[60.0,-6.6],[63.1,-4.2],[63.3,-0.6],[61.5,2.4],[58.0,2.3],[55.6,0.2],[54.5,-2.9]],"b":"yes"},"1249466268":{"n":"道存斋","P":[[445.8,116.4],[446.6,133.9],[456.8,133.3],[455.6,115.8]],"b":"yes"},"1409207395":{"n":"澄爽斋","P":[[632.5,-98.7],[639.1,-98.8],[639.2,-86.0],[632.6,-86.0]],"b":"yes"},"1559213224":{"n":"","P":[[584.4,192.9],[583.8,175.4],[594.0,175.1],[594.7,192.6]],"b":"yes"},"43977775":{"n":"龙王庙","P":[[113.7,857.7],[131.5,859.2],[130.7,868.9],[112.9,867.4]],"b":"yes"},"43977785":{"n":"","P":[[135.0,889.0],[149.3,890.0],[148.9,896.1],[134.6,895.2]],"b":"yes"},"43977786":{"n":"Guangrun Lingyu Ci","P":[[118.9,869.2],[130.6,870.2],[129.8,879.9],[118.1,878.9]],"b":"yes"},"43977788":{"n":"廓如亭","P":[[309.3,1001.3],[314.1,996.8],[320.6,997.1],[325.1,1001.9],[324.8,1008.4],[320.0,1012.9],[313.5,1012.6],[309.1,1007.8]],"b":"yes"},"627822201":{"n":"涵虚堂","P":[[104.8,815.9],[110.4,816.4],[110.5,815.6],[115.5,816.1],[115.3,816.9],[121.0,817.4],[120.4,823.6],[124.2,823.9],[123.2,835.1],[99.0,832.9],[100.0,821.6],[104.2,822.0]],"b":"yes"},"727044824":{"n":"","P":[[142.2,865.3],[152.2,866.1],[150.5,888.1],[140.4,887.3]],"b":"yes"}},"corridor":[[-320.2,125.8],[-263.1,123.2],[-201.5,120.3],[-146.4,118.3],[-135.8,117.8],[-114.8,123.8],[-85.1,145.6],[-68.2,157.0],[-52.4,160.4],[-27.2,165.4],[-26.9,157.5],[0.1,157.2],[22.4,156.2],[22.9,164.4],[45.9,156.9],[76.1,136.6],[138.2,105.8],[155.2,104.5],[207.3,101.4],[271.9,99.7],[308.9,97.9],[332.6,96.7],[332.7,108.5],[385.7,105.0],[385.4,97.3],[435.4,96.6],[459.2,95.8],[461.8,139.8],[511.1,136.9],[512.1,166.6],[541.9,165.1],[542.5,185.5],[601.5,181.6]],"shore":[[-446.1,-102.0],[-441.6,-103.1],[-441.0,-109.7],[-407.8,-111.3],[-404.4,-100.2],[-395.7,-87.2],[-395.6,-76.3],[-395.4,-68.1],[-395.6,-53.5],[-396.3,-49.3],[-402.1,-39.3],[-407.3,-31.9],[-412.8,-0.4],[-404.6,-0.7],[-404.8,10.4],[-398.8,10.6],[-398.9,24.2],[-381.8,23.9],[-382.4,45.3],[-381.2,52.0],[-380.2,58.5],[-379.2,63.9],[-366.4,75.5],[-366.5,81.7],[-353.4,82.5],[-352.9,74.6],[-348.4,75.3],[-348.9,137.2],[-307.1,137.6],[-209.2,133.2],[-210.0,140.9],[-190.2,141.3],[-189.4,132.8],[-136.1,130.4],[-127.8,130.7],[-122.0,132.4],[-112.3,139.2],[-82.8,159.7],[-68.1,168.6],[-47.5,174.9],[-26.1,178.3],[-13.0,179.4],[-12.8,184.4],[-12.7,186.8],[-9.6,186.8],[-6.1,186.9],[21.6,187.1],[21.6,184.8],[21.5,182.3],[21.4,177.7],[50.1,171.7],[68.9,165.2],[87.0,155.1],[103.6,139.7],[121.0,125.5],[132.2,119.7],[146.7,119.2],[192.6,116.2],[192.7,125.0],[202.7,124.6],[212.8,124.1],[213.1,115.4],[324.5,110.0],[324.1,118.2],[361.1,115.5],[360.8,125.9],[386.0,125.0],[386.1,114.1],[415.8,113.1],[416.8,148.3],[411.3,148.2],[411.9,162.6],[418.5,162.5],[418.4,167.7],[416.1,167.6],[416.3,181.5],[412.4,181.4],[412.5,203.8],[418.2,204.4],[422.1,205.9],[423.6,209.8],[421.8,213.3],[423.9,226.7],[425.4,234.0],[430.5,240.3],[436.0,246.5],[440.8,249.9],[440.8,252.3],[453.3,253.4]],"east_bank":[[393.2,953.6],[385.0,963.7],[372.9,969.9],[357.5,976.3],[345.2,978.5],[333.1,979.9],[322.3,980.8],[305.9,979.8],[287.6,974.0],[278.8,973.5],[275.3,980.5]],"island":[[161.8,923.9],[164.8,915.9],[162.1,911.7],[158.2,908.3],[159.0,898.0],[160.0,892.9],[165.5,879.4],[166.4,859.8],[164.4,844.0],[160.5,835.8],[154.1,827.6],[140.4,817.5],[122.8,810.0],[108.7,807.7],[84.9,807.4],[80.4,805.1],[60.3,808.1],[50.6,813.1],[45.9,819.0],[44.9,829.0],[46.4,837.8],[40.6,849.0],[39.6,870.2],[43.5,877.8],[44.7,879.5],[46.0,881.3],[47.2,883.0],[57.4,897.5],[55.9,908.3],[69.0,910.5],[68.2,917.7],[90.2,920.0],[90.8,913.0],[115.1,915.3],[117.6,915.6],[120.4,915.9],[145.2,918.3],[153.2,923.3]],"bridge":[[279.6,978.6],[160.2,918.0]],"boat":[[-371.0,76.1],[-378.8,76.0],[-379.2,105.5],[-371.4,105.6]],"pailou":[[-7.9,172.2],[8.6,171.4],[8.8,175.7],[-7.7,176.5]],"cloister":[[-19.9,-17.4],[21.5,-19.3],[21.7,-15.4],[23.3,19.1],[2.2,20.1],[-18.1,21.1]],"piers":{"43976636":[[-307.1,139.2],[-307.1,137.6],[-348.9,137.2],[-348.9,139.2],[-334.9,139.3],[-335.1,157.6],[-333.1,157.6],[-331.2,157.6],[-331.1,139.1]],"43976660":[[-464.5,90.5],[-428.2,89.4],[-397.9,88.4],[-397.9,85.3],[-424.5,86.2],[-428.6,86.3],[-451.5,87.0],[-464.6,87.4]],"1414634211":[[-12.8,184.4],[-19.5,184.1],[-20.0,189.4],[-9.8,189.6],[-6.2,189.5],[-6.1,186.9],[-9.6,186.8],[-12.7,186.8]],"1414634212":[[59.2,175.8],[59.7,177.4],[34.6,184.9],[21.6,184.8],[21.5,182.3],[33.8,180.2]],"412745915":[[401.5,940.5],[375.6,934.7],[376.3,931.9],[376.8,929.4],[402.7,935.2],[402.2,937.2]],"1414634200":[[94.6,918.3],[114.5,919.7],[115.1,915.3],[117.6,915.6],[120.4,915.9],[120.2,920.5],[126.0,920.9],[125.6,923.6],[116.9,922.9],[94.1,921.2]]},"grid":{"x0":-450,"z0":-130,"c":10,"nx":111,"nz":41,"h":[[55.6,56.7,57.7,58.6,60.1,61.6,63.0,63.6,64.0,64.3,65.1,65.7,66.4,66.8,67.1,67.1,67.1,67.4,67.8,68.4,69.2,70.3,71.3,72.1,72.6,72.7,73.2,73.9,75.3,76.8,78.3,80.0,81.8,83.8,85.8,87.9,90.0,91.3,91.7,91.2,90.0,88.8,87.7,87.6,87.7,87.7,87.0,86.4,86.0,85.7,85.4,85.2,85.0,85.0,84.9,84.1,83.3,82.9,83.1,83.4,83.8,84.1,84.2,84.2,84.5,84.8,84.9,84.6,84.4,84.2,84.1,83.8,83.3,82.5,81.6,80.7,79.8,78.9,78.2,77.3,76.2,74.9,73.7,72.8,72.6,72.5,72.5,72.4,72.3,72.3,72.2,72.2,72.2,72.1,71.8,71.5,71.0,70.3,69.5,68.6,67.1,65.2,63.1,61.3,59.8,58.8,58.2,57.8,57.9,57.9,57.9],[55.7,56.8,57.8,58.7,60.1,61.4,62.5,63.2,63.8,64.3,65.1,65.7,66.2,66.4,66.7,66.9,67.0,67.4,67.8,68.7,69.6,70.6,71.9,73.0,73.9,74.4,75.4,76.6,78.4,80.1,81.8,83.4,85.2,87.2,89.3,91.4,93.6,95.0,95.4,95.1,94.1,93.1,92.2,92.2,92.0,91.7,90.6,89.7,88.9,88.7,88.6,88.6,88.7,88.8,88.9,88.0,87.1,86.3,86.5,86.7,87.1,87.5,87.9,88.2,88.6,88.8,88.9,88.3,87.8,87.3,86.8,86.3,85.7,84.9,84.0,83.2,82.4,81.6,80.9,80.0,78.9,77.5,76.2,75.3,74.8,74.7,74.6,74.5,74.4,74.2,74.0,73.8,73.6,73.4,73.0,72.5,72.1,71.4,70.6,69.4,68.0,66.2,64.2,62.3,60.6,59.4,58.6,58.1,58.0,57.8,57.8],[55.8,56.9,57.8,58.8,60.1,61.3,62.3,62.9,63.5,64.2,65.1,65.7,66.0,66.1,66.4,66.8,67.2,67.7,68.5,69.8,71.0,72.2,73.5,74.6,75.7,76.6,77.9,79.5,81.7,83.6,85.5,86.9,88.5,90.2,92.4,94.5,96.5,97.7,98.3,98.2,97.4,96.7,96.1,95.9,95.5,94.9,93.9,92.9,92.0,91.7,91.8,92.1,92.5,92.8,92.9,92.0,91.0,90.0,89.9,89.9,90.0,90.5,91.2,91.8,92.4,92.6,92.5,91.6,90.9,90.2,89.4,88.5,87.7,86.8,86.0,85.1,84.4,83.7,82.9,81.9,80.8,79.5,78.3,77.4,76.9,76.6,76.5,76.4,76.4,76.2,76.0,75.5,75.1,74.8,74.6,74.0,73.2,72.3,71.3,70.2,68.7,67.1,65.1,63.1,61.2,59.7,58.7,58.1,57.8,57.5,57.2],[55.9,57.0,57.9,58.8,59.9,61.0,62.1,62.6,63.3,64.0,65.2,65.8,66.2,66.5,67.0,67.6,68.3,69.1,70.1,71.5,72.8,74.1,75.3,76.5,77.7,79.0,80.7,82.6,85.2,87.4,89.3,90.3,91.3,92.7,94.7,96.7,98.6,99.9,100.6,100.8,100.2,99.8,99.4,99.0,98.4,97.7,96.8,96.0,95.2,94.9,95.0,95.4,96.2,96.5,96.5,95.2,94.1,93.1,92.9,92.8,92.8,93.3,94.2,95.2,96.0,96.0,95.5,94.5,93.4,92.2,91.4,90.5,89.6,88.6,87.6,86.6,85.9,85.2,84.3,83.3,82.2,81.2,80.2,79.3,78.5,78.1,78.0,78.1,78.1,77.9,77.6,77.2,76.8,76.6,76.2,75.5,74.4,73.2,72.0,70.9,69.4,67.6,65.6,63.6,61.7,60.1,58.9,58.0,57.4,56.8,56.5],[56.0,57.1,57.9,58.6,59.4,60.4,61.3,62.1,63.1,64.2,65.3,66.1,66.7,67.2,68.0,68.9,69.9,71.0,72.1,73.5,74.9,76.3,77.4,78.6,79.9,81.4,83.3,85.5,88.1,90.3,92.1,93.1,94.0,95.0,96.7,98.5,100.2,101.6,102.6,103.1,102.7,102.2,101.7,101.1,100.4,99.7,99.2,98.5,97.8,97.6,97.6,98.0,99.0,99.4,99.3,97.8,96.6,95.7,95.5,95.3,95.3,95.8,96.7,97.6,98.0,97.9,97.4,96.5,95.3,94.0,93.1,92.2,91.2,90.2,89.0,87.8,87.0,85.9,84.8,83.7,82.8,82.0,81.2,80.5,79.8,79.4,79.2,79.3,79.4,79.2,78.9,78.7,78.5,78.4,77.8,76.8,75.6,74.1,72.9,71.7,70.1,68.2,66.2,64.1,62.1,60.3,58.9,57.7,56.8,56.1,55.7],[56.1,57.2,57.9,58.5,59.0,59.6,60.4,61.4,62.9,64.2,65.5,66.5,67.4,68.3,69.3,70.6,72.2,73.6,74.9,76.1,77.2,78.4,79.5,80.6,81.8,83.2,85.4,87.7,90.3,92.5,94.3,95.5,96.3,97.2,98.3,99.5,100.9,102.2,103.4,104.0,104.0,103.6,103.2,102.8,102.2,101.5,100.9,100.3,99.8,99.6,99.7,100.0,100.9,101.1,100.7,99.1,97.8,97.0,97.0,97.0,97.1,97.4,98.3,99.0,99.1,98.9,98.4,97.7,96.6,95.5,94.6,93.5,92.4,91.3,89.9,88.5,87.3,86.0,84.7,83.5,82.7,82.1,81.7,81.3,80.9,80.5,80.3,80.2,80.2,80.0,79.8,79.7,79.7,79.5,79.0,78.0,76.6,74.9,73.4,72.1,70.5,68.7,66.7,64.6,62.4,60.4,58.9,57.4,56.2,55.4,54.8],[56.1,57.1,57.8,58.2,58.5,58.7,59.5,60.7,62.6,64.3,65.8,67.3,68.6,69.8,71.3,73.0,74.9,76.4,77.6,78.5,79.5,80.4,81.4,82.3,83.4,84.7,86.8,89.1,91.6,93.7,95.5,96.9,97.4,97.9,98.5,99.7,101.0,102.3,103.4,104.1,104.3,104.2,104.1,104.1,103.6,102.9,101.9,101.2,100.7,100.5,100.6,100.8,101.2,101.2,100.7,99.4,98.3,97.7,97.8,97.8,98.0,98.3,99.0,99.5,99.3,98.8,98.2,97.4,96.3,95.3,94.6,93.8,92.9,91.8,90.3,88.7,87.2,85.7,84.3,83.0,82.1,81.6,81.7,81.8,81.7,81.4,81.1,80.8,80.7,80.4,80.1,79.9,80.1,80.1,79.7,78.6,77.2,75.4,73.8,72.2,70.8,69.0,67.0,64.9,62.6,60.3,58.6,57.0,55.5,54.6,54.0],[56.0,56.9,57.6,57.9,58.0,58.1,58.9,60.2,62.2,64.2,66.1,67.9,69.6,71.2,73.2,75.2,77.4,79.0,80.1,80.9,81.6,82.3,83.0,83.5,84.5,85.7,87.6,89.6,91.8,93.8,95.6,97.2,97.6,97.9,98.2,99.4,100.6,101.9,102.8,103.3,103.6,103.6,103.8,104.2,103.6,102.6,101.3,100.5,100.2,100.2,100.5,100.6,100.7,100.4,99.9,99.1,98.3,97.7,97.5,97.5,97.6,97.8,98.1,98.1,97.7,97.3,96.9,96.5,95.5,94.6,94.0,93.5,92.7,91.7,90.1,88.4,86.8,85.0,83.5,82.1,81.1,80.6,80.7,81.1,81.4,81.5,81.3,81.0,80.7,80.3,79.9,79.6,79.9,80.1,80.0,78.7,77.1,75.5,73.8,72.1,70.7,68.9,66.9,64.9,62.4,60.1,58.2,56.4,54.8,54.0,53.4],[55.5,56.3,57.0,57.4,57.7,57.6,58.4,59.7,61.7,63.9,66.1,68.4,70.6,72.6,74.9,77.3,79.5,81.3,82.3,82.9,83.2,83.6,84.1,84.4,85.0,85.9,87.6,89.5,91.6,93.5,95.2,96.6,97.1,97.4,97.6,98.5,99.5,100.4,101.2,101.6,101.8,102.0,102.4,102.9,102.5,101.4,100.0,99.3,99.1,99.3,99.6,99.5,99.0,98.5,97.9,97.4,96.8,96.3,95.9,95.9,96.0,96.1,96.1,95.8,95.4,95.1,95.0,95.0,94.1,93.4,92.8,92.4,91.7,90.9,89.3,87.6,85.7,83.9,82.2,80.7,79.9,79.5,79.6,80.0,80.5,81.0,81.0,80.7,80.2,79.6,79.1,78.8,78.8,78.9,78.8,77.6,76.3,74.8,73.1,71.6,70.3,68.6,66.7,64.7,62.2,59.8,57.6,55.7,54.2,53.4,53.1],[55.0,55.7,56.4,56.9,57.2,57.2,58.0,59.2,61.0,63.3,65.8,68.7,71.4,74.0,76.3,78.3,80.3,82.0,83.2,83.9,84.2,84.5,84.7,84.9,85.1,85.6,87.0,88.8,90.8,92.5,93.9,95.1,95.6,95.9,96.1,96.8,97.6,98.5,99.0,99.4,99.7,99.9,100.3,100.7,100.4,99.3,98.0,97.4,97.3,97.4,97.3,96.8,96.1,95.6,95.3,95.0,94.6,94.1,93.6,93.5,93.6,93.7,93.2,92.8,92.3,92.1,92.1,92.1,91.4,90.7,90.1,90.1,89.7,89.0,87.4,85.8,84.2,82.5,80.8,79.2,78.6,78.4,78.4,78.4,78.6,79.1,79.5,79.5,79.3,78.7,78.2,77.6,77.3,77.1,76.9,76.0,74.9,73.5,72.1,70.8,69.8,68.2,66.4,64.4,61.8,59.3,56.9,55.3,54.0,53.3,53.1],[54.3,55.0,55.7,56.2,56.6,56.9,57.7,58.7,60.1,62.4,65.2,68.4,71.4,74.2,76.7,78.7,80.5,82.1,83.3,84.2,84.7,84.8,84.7,84.6,84.5,84.8,85.8,87.4,89.2,90.9,92.3,93.3,93.8,94.0,94.2,94.7,95.4,96.1,96.4,96.7,96.9,97.2,97.3,97.3,96.9,95.9,94.8,94.5,94.5,94.6,94.4,93.8,93.0,92.6,92.4,92.2,92.0,91.3,90.5,90.2,90.0,89.9,89.3,88.7,88.2,88.1,88.4,88.6,88.1,87.6,87.0,87.1,86.9,86.3,84.9,83.5,82.1,80.6,79.0,77.6,77.0,76.6,76.4,76.1,76.2,76.7,77.4,77.8,77.8,77.4,76.8,76.1,75.5,74.9,74.3,73.8,72.7,71.4,70.4,69.4,68.4,67.1,65.5,63.6,61.1,58.7,56.4,55.0,54.0,53.4,53.1],[53.5,54.1,54.8,55.2,55.8,56.3,57.0,57.9,59.2,61.6,64.4,67.6,70.8,73.7,76.4,78.2,79.9,81.4,82.6,83.5,84.2,84.2,83.9,83.5,83.3,83.5,84.2,85.7,87.3,89.0,90.3,91.3,91.8,91.8,91.9,92.1,92.8,93.4,93.8,94.0,94.2,94.4,94.3,94.1,93.7,92.6,91.7,91.4,91.3,91.3,91.0,90.4,89.8,89.4,89.2,89.1,88.6,87.8,87.0,86.5,86.2,85.8,85.1,84.6,84.1,84.0,84.4,84.7,84.5,83.9,83.4,83.2,82.8,82.3,81.4,80.4,79.4,78.0,76.7,75.6,74.8,74.4,74.0,73.6,73.6,74.0,74.9,75.5,75.9,75.6,74.9,74.1,73.1,72.3,71.6,71.1,70.2,69.2,68.5,67.8,66.9,65.8,64.4,62.7,60.3,58.0,56.0,54.8,54.1,53.8,53.4],[52.8,53.3,53.8,54.4,54.9,55.5,56.1,57.1,58.4,60.7,63.4,66.3,69.2,72.0,74.6,76.7,78.5,80.2,81.5,82.5,83.2,83.0,82.6,81.8,81.6,81.7,82.4,83.7,85.0,86.5,87.8,88.8,89.5,89.5,89.5,89.6,90.2,90.7,91.1,91.3,91.5,91.7,91.4,91.0,90.5,89.6,88.7,88.0,87.7,87.5,87.4,87.1,86.8,86.5,86.2,85.8,85.2,84.3,83.4,82.7,82.2,81.6,80.7,80.3,79.9,79.7,80.0,80.4,80.4,80.1,79.5,78.9,78.5,78.0,77.5,77.0,76.2,75.2,74.2,73.2,72.4,71.8,71.3,70.9,71.0,71.4,72.2,72.8,73.1,72.9,72.4,71.7,70.7,69.8,68.9,68.4,67.7,67.0,66.4,65.9,65.4,64.5,63.3,61.7,59.3,57.3,55.5,54.5,54.1,53.9,53.6],[52.1,52.5,53.0,53.6,54.1,54.6,55.1,56.0,57.4,59.7,62.2,64.7,67.2,69.7,72.2,74.8,77.0,78.9,80.2,81.2,81.8,81.4,80.6,79.5,79.1,79.3,80.1,81.5,82.7,83.9,85.0,85.9,86.7,86.9,87.1,87.2,87.7,88.1,88.4,88.6,88.8,89.0,88.7,88.2,87.7,86.7,85.7,84.8,84.2,83.9,83.7,83.7,83.7,83.6,83.1,82.5,81.8,80.8,79.8,78.8,78.2,77.5,76.7,76.4,76.1,76.0,76.1,76.4,76.6,76.3,75.7,74.8,74.2,73.8,73.5,73.2,72.8,72.1,71.4,70.7,70.0,69.3,68.9,68.6,68.7,69.0,69.6,70.1,70.4,70.2,69.8,69.2,68.3,67.3,66.4,65.8,65.3,64.8,64.4,64.2,63.9,63.3,62.3,60.8,58.5,56.7,55.2,54.4,54.1,54.0,53.9],[52.0,52.2,52.5,52.9,53.3,53.7,54.3,55.3,56.6,58.8,60.9,63.0,64.9,67.1,69.5,72.6,75.3,77.5,78.8,79.5,79.7,79.0,77.8,76.6,76.0,76.5,77.5,79.1,80.3,81.3,82.0,82.8,83.6,84.3,84.7,84.9,85.2,85.4,85.7,85.9,86.0,86.0,85.8,85.4,84.9,83.8,82.7,81.7,81.0,80.4,80.0,80.2,80.4,80.5,80.1,79.4,78.5,77.5,76.4,75.4,74.6,73.9,73.2,72.9,72.7,72.6,72.5,72.6,72.8,72.6,72.1,71.3,70.5,70.0,69.7,69.5,69.3,69.0,68.6,68.1,67.6,67.2,66.8,66.5,66.5,66.7,67.1,67.5,67.7,67.6,67.2,66.7,65.9,65.1,64.4,63.8,63.3,62.9,62.7,62.6,62.5,62.1,61.3,59.9,57.9,56.3,55.0,54.3,54.1,54.0,54.0],[52.4,52.3,52.3,52.4,52.6,53.0,53.7,54.7,56.0,57.8,59.6,61.3,63.0,65.1,67.5,70.4,73.1,75.5,77.1,77.6,77.6,76.5,75.1,73.6,72.8,73.4,74.7,76.4,77.5,78.4,79.0,79.7,80.4,81.2,81.8,82.2,82.5,82.7,82.9,83.1,83.2,83.1,83.0,82.6,82.0,80.8,79.8,78.8,78.0,77.3,76.9,76.9,76.9,77.0,76.7,76.2,75.4,74.4,73.4,72.4,71.6,70.8,70.2,69.9,69.8,69.7,69.4,69.3,69.3,69.1,68.8,68.2,67.5,66.8,66.2,66.2,66.2,66.1,65.9,65.8,65.5,65.3,65.0,64.7,64.6,64.6,64.8,65.1,65.3,65.3,65.1,64.7,64.1,63.4,62.7,62.1,61.6,61.3,61.2,61.1,61.0,60.8,60.3,59.2,57.6,56.1,55.0,54.2,54.1,54.0,54.0],[52.9,52.6,52.2,52.0,52.2,52.5,53.1,54.1,55.3,56.8,58.3,59.9,61.5,63.5,65.6,68.2,70.9,73.4,75.3,75.7,75.3,74.0,72.4,71.0,70.1,70.7,71.9,73.5,74.6,75.4,76.1,76.6,77.2,77.9,78.6,79.3,79.7,80.0,80.2,80.4,80.2,80.1,80.1,79.8,79.1,77.7,76.8,76.0,75.3,74.5,73.7,73.5,73.4,73.3,73.2,72.9,72.4,71.6,70.8,70.0,69.6,68.7,67.9,67.6,67.2,66.9,66.5,66.3,66.1,66.0,65.8,65.4,64.9,64.1,63.3,63.1,63.3,63.6,63.8,63.9,63.9,63.7,63.3,62.9,62.7,62.7,62.9,63.0,63.2,63.3,63.3,63.1,62.7,62.1,61.4,60.7,60.3,60.0,59.8,59.5,59.5,59.7,59.4,58.5,57.2,55.9,54.9,54.2,54.1,53.9,53.9],[53.9,53.2,52.6,52.0,51.9,52.2,52.8,53.8,54.9,56.0,57.3,58.7,60.3,62.1,64.0,66.0,68.6,71.0,73.2,73.5,72.9,71.5,70.0,68.8,68.0,68.3,69.3,70.7,71.7,72.6,73.4,73.6,73.9,74.4,75.2,76.0,76.6,76.9,77.2,77.4,77.3,77.2,77.2,76.8,76.1,74.7,73.9,73.2,72.6,71.6,70.6,70.1,69.8,69.7,69.8,69.7,69.4,69.0,68.6,68.2,67.9,67.0,66.0,65.4,64.8,64.3,63.8,63.4,63.2,63.3,63.2,62.9,62.6,62.1,61.6,61.6,61.8,62.0,62.1,62.2,62.2,62.1,61.7,61.3,61.1,61.1,61.1,61.2,61.5,61.7,62.1,62.1,61.9,61.2,60.4,59.8,59.4,59.0,58.7,58.1,58.1,58.5,58.4,57.7,56.7,55.7,54.9,54.4,54.1,53.9,53.6],[54.4,53.7,52.9,52.0,51.8,52.1,52.7,53.8,54.8,55.7,56.7,57.9,59.3,60.8,62.5,64.4,66.9,69.1,71.1,71.3,70.6,69.2,67.9,66.9,66.2,66.3,66.8,68.0,69.1,70.0,70.7,70.7,70.8,71.0,71.8,72.7,73.5,73.8,74.1,74.3,74.4,74.4,74.2,73.8,73.0,71.8,70.9,70.0,69.3,68.3,67.4,66.7,66.4,66.2,66.4,66.6,66.7,66.8,66.7,66.6,66.4,65.4,64.3,63.2,62.6,62.1,61.5,61.2,61.1,61.2,61.2,61.1,60.9,60.7,60.6,60.5,60.6,60.6,60.5,60.6,60.6,60.5,60.3,60.0,59.9,59.9,59.8,59.9,60.2,60.6,61.2,61.4,61.2,60.6,59.9,59.2,58.7,58.2,57.6,56.8,56.7,57.0,57.1,56.7,56.0,55.4,55.0,54.6,54.2,53.7,53.3],[54.8,54.2,53.2,52.1,51.9,52.3,53.0,53.9,54.7,55.4,56.1,57.1,58.2,59.5,61.1,62.9,65.2,67.2,68.8,69.0,68.4,67.2,66.2,65.4,64.8,64.9,65.4,66.4,67.3,67.9,68.4,68.2,68.1,68.1,68.8,69.5,70.4,70.7,71.1,71.3,71.5,71.4,71.1,70.7,70.0,69.1,67.9,66.8,65.9,65.1,64.3,63.6,63.2,63.1,63.3,63.8,64.3,64.8,65.1,65.1,64.8,63.9,62.9,61.9,61.2,60.5,59.9,59.6,59.5,59.6,59.7,59.6,59.6,59.8,59.9,59.8,59.5,59.2,58.8,58.8,58.9,58.9,58.9,58.9,59.0,59.0,58.9,58.8,59.2,59.7,60.5,60.7,60.6,60.3,59.7,59.1,58.5,57.7,56.9,55.9,55.5,55.3,55.4,55.3,55.1,54.9,54.8,54.6,54.1,53.5,52.9],[54.9,54.5,53.7,52.9,52.6,52.9,53.4,54.1,54.7,55.2,55.6,56.3,57.1,58.2,59.7,61.3,63.4,65.0,66.3,66.6,66.2,65.5,64.6,64.0,63.6,63.8,64.4,65.1,65.7,66.1,66.2,65.9,65.7,65.7,66.2,66.8,67.4,67.9,68.3,68.5,68.6,68.5,68.2,67.8,67.2,66.4,65.1,63.8,62.8,62.1,61.5,60.7,60.3,60.4,60.9,61.6,62.4,63.1,63.5,63.5,63.2,62.5,61.8,60.9,60.0,59.3,58.6,58.4,58.3,58.6,58.7,58.8,59.0,59.4,59.4,59.1,58.6,58.1,57.5,57.4,57.3,57.5,57.6,57.8,58.1,58.2,58.2,58.0,58.4,59.0,59.7,60.0,60.2,60.1,59.6,59.0,58.4,57.5,56.5,55.5,54.6,53.9,53.6,53.8,54.1,54.4,54.4,54.2,53.8,53.3,52.8],[54.7,54.5,54.0,53.5,53.4,53.6,53.8,54.2,54.7,55.1,55.2,55.7,56.3,57.1,58.1,59.4,61.0,62.5,63.6,64.2,64.2,63.8,63.1,62.7,62.5,62.9,63.5,64.2,64.6,64.7,64.6,64.3,64.2,64.2,64.3,64.6,64.9,65.4,65.7,65.9,65.9,65.7,65.5,65.1,64.6,63.8,62.6,61.5,60.6,60.0,59.5,58.9,58.7,58.9,59.5,60.3,61.0,61.7,62.1,62.0,61.6,61.3,60.8,60.1,59.2,58.3,57.6,57.6,57.8,58.2,58.2,58.4,58.6,58.8,58.6,58.1,57.5,56.9,56.3,56.0,56.0,56.1,56.4,56.7,57.1,57.5,57.7,57.7,58.2,58.8,59.5,59.9,60.0,60.0,59.5,59.0,58.3,57.4,56.3,55.3,53.9,52.8,52.2,52.6,53.1,53.7,53.6,53.5,53.3,53.1,52.6],[54.2,54.2,54.1,54.0,53.9,53.9,54.0,54.3,54.7,55.0,55.1,55.4,55.7,56.2,56.8,57.6,58.6,59.8,60.9,61.8,62.2,62.1,61.7,61.5,61.5,61.9,62.6,63.2,63.6,63.5,63.3,63.1,63.0,63.0,62.8,62.8,62.8,63.2,63.4,63.5,63.5,63.5,63.4,63.0,62.5,61.8,60.6,59.8,59.2,58.6,58.1,57.7,57.6,58.0,58.6,59.3,60.0,60.6,60.9,60.7,60.4,60.2,59.8,59.2,58.6,57.8,57.1,57.1,57.4,57.8,57.9,58.0,58.1,58.1,57.7,57.1,56.3,55.6,55.0,54.7,54.7,54.9,55.4,55.8,56.2,56.7,57.0,57.4,57.8,58.6,59.4,59.8,60.0,60.0,59.5,58.9,58.2,57.5,56.5,55.3,53.7,52.6,51.8,52.1,52.5,53.1,53.1,53.0,53.0,52.9,52.4],[53.2,53.3,53.4,53.5,53.7,53.8,54.0,54.4,54.8,55.1,55.2,55.3,55.4,55.6,55.6,55.9,56.4,57.3,58.4,59.5,60.2,60.5,60.4,60.3,60.5,60.9,61.6,62.1,62.5,62.5,62.3,62.0,62.0,62.0,61.8,61.8,61.7,61.7,61.8,61.9,61.9,62.0,62.0,61.6,60.9,60.2,59.1,58.6,58.2,57.7,57.3,57.1,57.1,57.7,58.2,58.7,59.3,59.7,59.6,59.3,59.0,59.0,58.7,58.3,58.0,57.4,56.8,56.7,57.1,57.5,57.5,57.6,57.6,57.5,57.0,56.3,55.4,54.5,53.8,53.5,53.6,54.0,54.6,55.0,55.4,55.8,56.4,56.9,57.5,58.3,59.2,59.7,59.9,59.9,59.5,58.9,58.4,57.7,56.6,55.4,53.8,52.7,51.9,51.9,52.1,52.5,52.8,52.9,53.0,52.7,52.1],[52.2,52.3,52.5,52.8,53.2,53.4,53.9,54.5,54.9,55.3,55.6,56.0,56.3,56.7,56.9,57.2,57.4,57.8,57.7,57.3,58.4,59.1,59.3,59.4,59.6,60.0,60.5,60.8,61.1,61.4,61.4,61.1,60.8,60.8,60.9,60.9,60.8,60.5,60.5,60.6,60.7,61.0,61.1,60.6,59.9,59.2,58.4,57.9,57.6,57.3,57.1,56.9,56.9,57.3,57.8,58.1,58.5,58.7,58.4,58.0,57.7,57.8,57.6,57.5,57.4,56.9,56.4,56.3,56.6,56.8,56.9,56.9,56.9,56.8,56.2,55.5,54.7,53.7,52.9,52.5,52.7,53.2,53.9,54.4,54.8,55.2,55.8,56.5,57.1,57.9,58.7,59.4,59.7,59.8,59.5,59.1,58.6,57.9,56.9,55.6,54.3,53.3,52.5,52.1,52.1,52.3,52.7,52.8,52.7,52.4,51.7],[51.4,51.4,51.5,51.9,52.4,53.1,53.6,54.1,54.5,54.9,55.4,55.8,56.3,56.8,57.3,57.8,58.2,58.7,57.5,55.4,56.7,57.7,58.4,58.8,59.1,59.5,59.6,59.7,59.8,60.1,60.2,60.0,59.7,59.7,59.9,60.1,60.0,59.6,59.6,59.7,60.0,60.6,60.8,60.5,59.7,58.9,58.1,57.6,57.2,57.1,57.0,56.8,56.6,57.0,57.3,57.5,57.7,57.7,57.4,57.0,56.7,56.8,56.6,56.5,56.4,56.1,55.9,55.8,56.0,56.2,56.2,56.3,56.2,56.0,55.5,54.8,54.0,53.2,52.5,52.2,52.3,52.7,53.3,53.7,54.2,54.7,55.4,56.1,56.8,57.5,58.2,59.0,59.5,59.7,59.6,59.3,58.8,58.2,57.3,56.2,55.0,54.0,53.1,52.5,52.2,52.2,52.6,52.6,52.4,52.0,51.5],[51.0,51.0,50.9,51.3,51.9,52.8,53.3,53.7,54.1,54.5,54.9,55.3,55.8,56.2,56.7,57.2,57.7,58.1,56.3,54.0,55.3,56.4,57.4,58.1,58.4,58.7,58.6,58.5,58.5,58.7,58.8,58.8,58.6,58.7,58.9,59.1,59.2,59.2,59.2,59.5,59.9,60.5,60.7,60.6,59.6,58.7,58.0,57.4,57.1,57.0,56.9,56.6,56.2,56.5,56.6,56.8,56.9,56.9,56.8,56.4,56.1,55.9,55.6,55.5,55.5,55.4,55.3,55.4,55.5,55.5,55.6,55.6,55.5,55.3,54.7,54.1,53.4,52.7,52.1,51.8,51.9,52.2,52.7,53.1,53.6,54.2,55.1,55.8,56.3,56.9,57.6,58.3,59.0,59.5,59.7,59.5,59.1,58.5,57.6,56.7,55.7,54.7,53.7,52.9,52.4,52.2,52.4,52.3,52.0,51.7,51.4],[51.1,51.1,51.0,51.2,51.7,52.6,53.0,53.3,53.6,54.1,54.5,54.9,55.3,55.7,56.2,56.6,57.0,57.5,55.2,53.0,54.2,55.4,56.5,57.2,57.5,57.6,57.5,57.3,57.1,56.9,56.9,57.0,57.2,57.5,57.7,57.8,58.2,58.7,58.9,59.3,59.9,60.5,60.7,60.6,59.6,58.7,57.9,57.3,57.1,57.0,56.9,56.6,56.1,56.2,56.2,56.3,56.3,56.2,56.1,55.8,55.5,55.1,54.7,54.5,54.6,54.6,54.7,54.7,54.8,54.8,54.9,55.0,54.9,54.7,54.2,53.6,52.9,52.2,51.7,51.4,51.4,51.7,52.1,52.6,53.2,53.9,54.8,55.5,56.0,56.4,57.0,57.7,58.4,59.1,59.6,59.6,59.3,58.7,57.9,57.0,56.2,55.2,54.3,53.5,52.9,52.4,52.2,51.9,51.7,51.4,51.2],[51.3,51.5,51.7,51.8,51.9,52.3,52.6,52.9,53.3,53.6,54.0,54.4,54.8,55.2,55.6,56.0,56.4,56.9,54.5,52.5,53.6,54.7,55.6,56.0,56.2,56.3,56.4,56.1,55.8,55.3,55.2,55.4,55.9,56.1,56.4,56.5,57.3,58.1,58.7,59.2,59.6,60.1,60.4,60.2,59.4,58.6,57.9,57.3,56.9,56.8,56.7,56.4,56.1,56.0,56.0,56.0,55.9,55.7,55.5,54.9,54.5,54.2,53.9,53.7,53.7,53.7,53.7,53.7,53.8,53.9,54.0,54.1,54.1,54.1,53.7,53.2,52.5,51.9,51.3,50.9,50.8,51.0,51.5,52.2,53.0,53.8,54.6,55.2,55.7,56.0,56.5,57.1,57.8,58.6,59.2,59.4,59.2,58.7,57.8,57.0,56.2,55.4,54.6,53.7,53.1,52.6,52.1,51.7,51.4,51.1,51.0],[51.2,51.3,51.4,51.5,51.7,51.9,52.2,52.5,52.9,53.2,53.5,53.9,54.3,54.7,55.1,55.5,55.8,56.2,55.8,55.4,55.8,56.2,55.9,54.9,55.0,55.2,55.3,55.0,54.5,54.0,53.8,53.9,54.4,54.8,55.1,55.5,56.3,57.2,57.9,58.4,59.0,59.6,59.8,59.7,59.2,58.5,57.8,57.2,56.7,56.4,56.4,56.2,56.0,56.0,56.0,56.0,55.9,55.5,55.0,54.1,53.6,53.2,53.0,52.9,52.7,52.7,52.6,52.6,52.6,52.6,52.7,52.8,53.0,53.1,53.1,53.0,52.6,51.7,51.0,50.6,50.4,50.6,51.1,52.0,52.9,53.7,54.4,54.9,55.4,55.7,56.3,56.9,57.4,58.0,58.6,58.8,58.7,58.3,57.6,56.9,56.1,55.4,54.6,53.7,53.2,52.7,52.2,51.8,51.4,51.1,51.0],[51.0,51.0,51.1,51.2,51.4,51.6,51.9,52.1,52.4,52.8,53.1,53.4,53.8,54.2,54.6,55.0,55.3,55.7,56.0,56.3,56.6,56.8,55.9,53.6,53.9,54.2,54.4,54.0,53.6,53.0,52.8,53.0,53.5,54.0,54.4,54.8,55.5,56.3,57.1,57.7,58.3,59.0,59.2,59.2,59.0,58.4,57.7,57.1,56.2,55.6,55.4,55.5,55.6,55.7,55.9,56.0,55.9,55.5,54.7,53.3,52.7,52.3,52.1,52.0,51.9,51.8,51.7,51.7,51.7,51.7,51.8,51.9,52.1,52.2,52.3,52.5,52.4,51.4,50.8,50.4,50.1,50.4,51.1,52.1,53.0,53.8,54.4,54.9,55.2,55.6,56.2,56.8,57.1,57.6,58.1,58.3,58.2,58.0,57.4,56.7,56.0,55.3,54.3,53.4,53.1,52.8,52.4,52.2,51.8,51.4,51.2],[50.7,50.7,50.8,50.9,51.1,51.3,51.5,51.7,52.0,52.4,52.7,53.0,53.4,53.7,54.1,54.4,54.8,55.1,55.4,55.7,55.9,56.1,55.0,52.9,53.5,53.8,53.8,53.3,52.9,52.4,52.3,52.5,53.0,53.4,53.9,54.2,54.8,55.5,56.2,56.9,57.6,58.3,58.5,58.6,58.5,58.2,57.5,56.7,55.6,54.9,54.4,54.7,55.0,55.3,55.8,55.9,55.8,55.6,54.6,52.6,52.0,51.6,51.4,51.2,51.1,51.0,51.0,50.9,50.9,51.0,51.1,51.2,51.3,51.4,51.5,51.8,51.7,51.1,50.9,50.7,50.5,50.8,51.4,52.3,53.0,53.6,54.3,54.6,55.0,55.4,56.1,56.7,57.0,57.4,57.8,58.0,58.0,57.9,57.3,56.7,56.0,55.3,54.3,53.5,53.2,53.0,52.9,52.8,52.3,51.9,51.6],[50.5,50.5,50.6,50.6,50.8,51.0,51.1,51.4,51.7,52.0,52.3,52.6,52.9,53.2,53.6,53.9,54.2,54.5,54.8,55.0,55.3,55.5,55.0,54.0,54.3,54.3,54.2,53.7,53.1,52.7,52.4,52.5,52.7,53.2,53.6,54.0,54.4,55.0,55.9,56.7,57.4,58.0,58.2,58.2,58.2,58.0,57.3,56.3,55.0,54.1,53.5,53.8,54.2,54.8,55.6,55.1,53.7,53.2,52.6,51.6,51.2,50.9,50.7,50.5,50.4,50.3,50.2,50.2,50.3,50.3,50.4,50.4,50.6,50.8,50.9,51.1,51.2,50.9,51.0,51.0,51.0,51.3,51.7,52.4,52.9,53.4,53.9,54.2,54.6,55.0,55.9,56.7,57.2,57.6,57.9,58.0,58.0,57.8,57.1,56.4,55.8,55.2,54.4,53.7,53.3,53.4,53.5,53.4,53.1,52.8,52.4],[50.3,50.3,50.3,50.4,50.5,50.7,50.8,51.0,51.3,51.6,51.9,52.2,52.4,52.7,53.0,53.4,53.7,54.0,54.2,54.4,54.7,54.9,55.0,55.2,55.4,55.5,55.6,55.4,55.2,55.0,54.8,54.6,54.6,54.5,54.5,54.6,54.5,54.9,55.4,56.0,56.6,57.2,57.5,57.7,57.9,57.9,57.1,55.9,54.6,53.6,52.9,53.3,53.8,54.4,55.3,54.4,52.5,51.6,51.0,50.7,50.5,50.3,50.1,49.9,49.8,49.7,49.7,49.7,49.7,49.7,49.8,49.9,50.0,50.2,50.3,50.5,50.6,50.6,51.0,51.4,51.6,51.7,51.9,52.2,52.6,53.0,53.4,53.6,54.0,54.4,55.5,56.5,57.3,57.7,57.9,58.0,57.9,57.6,56.8,56.0,55.4,55.0,54.5,54.0,53.6,53.7,53.9,54.1,53.9,53.6,53.1],[50.1,50.1,50.1,50.2,50.3,50.4,50.6,50.8,51.0,51.2,51.5,51.7,52.0,52.3,52.6,52.9,53.2,53.4,53.7,53.9,54.1,54.2,54.4,54.6,54.7,54.8,54.9,55.0,55.1,55.1,55.2,55.2,55.1,55.1,55.0,55.0,54.8,54.7,54.6,54.6,54.6,54.7,54.8,54.8,54.9,55.0,54.7,54.2,53.5,52.9,52.4,52.6,53.2,53.9,54.6,53.7,52.0,51.0,50.5,50.3,50.0,49.8,49.6,49.5,49.4,49.3,49.2,49.2,49.1,49.2,49.3,49.4,49.5,49.6,49.8,50.0,50.2,50.4,50.7,51.3,51.9,51.8,51.8,52.0,52.3,52.6,52.9,53.0,53.4,53.9,55.1,56.1,57.1,57.6,57.9,58.0,57.7,57.2,56.4,55.7,55.1,54.7,54.3,54.0,53.8,54.0,54.2,54.6,54.6,54.3,53.8],[50.0,50.0,50.0,50.0,50.1,50.2,50.3,50.5,50.7,50.9,51.1,51.3,51.6,51.9,52.1,52.4,52.7,52.9,53.1,53.3,53.5,53.7,53.9,54.0,54.1,54.2,54.3,54.4,54.4,54.5,54.5,54.5,54.5,54.4,54.4,54.3,54.2,54.1,54.0,53.9,53.8,53.7,53.5,53.3,53.2,53.0,52.8,52.6,52.4,52.1,51.9,51.7,52.3,52.8,52.5,51.7,50.8,50.4,50.1,49.8,49.6,49.4,49.2,49.1,49.0,48.9,48.8,48.7,48.7,48.7,48.8,48.9,49.0,49.2,49.3,49.5,49.7,50.0,50.3,51.1,51.8,51.6,51.6,51.6,52.0,52.2,52.4,52.4,52.7,53.3,54.5,55.5,56.4,57.1,57.5,57.6,57.4,56.8,56.0,55.3,54.8,54.4,54.2,54.1,54.0,54.1,54.4,54.8,54.9,54.7,54.3],[49.9,49.9,49.8,49.9,49.9,49.9,50.1,50.2,50.4,50.5,50.8,51.0,51.2,51.5,51.7,51.9,52.2,52.4,52.6,52.8,53.0,53.2,53.3,53.4,53.5,53.6,53.7,53.8,53.8,53.9,53.9,53.9,53.9,53.8,53.8,53.7,53.6,53.5,53.4,53.3,53.2,53.1,52.9,52.8,52.6,52.5,52.2,52.0,51.9,51.7,51.5,51.3,51.9,52.1,51.4,50.7,50.1,49.9,49.7,49.4,49.2,49.0,48.8,48.7,48.6,48.5,48.4,48.4,48.4,48.4,48.5,48.6,48.6,48.8,49.0,49.1,49.3,49.6,49.9,50.8,51.6,51.3,51.2,51.3,51.4,51.5,51.7,51.9,52.4,53.0,54.0,55.0,56.0,56.8,57.1,57.3,57.1,56.4,55.6,54.8,54.4,54.1,54.0,54.0,54.0,54.1,54.4,54.8,55.0,54.9,54.7],[49.8,49.7,49.7,49.7,49.7,49.8,49.9,50.0,50.1,50.3,50.5,50.7,50.9,51.1,51.3,51.5,51.7,51.9,52.0,52.3,52.5,52.6,52.7,52.9,53.0,53.1,53.2,53.2,53.3,53.3,53.4,53.3,53.3,53.3,53.2,53.1,53.0,52.9,52.8,52.7,52.7,52.5,52.4,52.3,52.1,52.0,51.8,51.6,51.4,51.3,51.1,50.9,51.3,51.4,50.8,50.2,49.8,49.5,49.4,49.2,49.0,48.8,48.6,48.5,48.3,48.3,48.2,48.1,48.1,48.1,48.2,48.2,48.3,48.5,48.6,48.8,49.0,49.3,49.6,50.0,50.5,50.6,50.8,50.9,50.8,51.0,51.2,51.6,52.2,52.9,53.8,54.8,55.7,56.5,56.9,57.0,56.7,56.0,55.2,54.5,54.2,54.0,54.0,54.0,54.0,54.1,54.4,54.7,54.9,55.0,54.9],[49.8,49.7,49.7,49.6,49.6,49.6,49.7,49.8,49.9,50.0,50.2,50.3,50.5,50.6,50.8,51.1,51.2,51.4,51.6,51.8,52.0,52.1,52.2,52.4,52.5,52.6,52.6,52.7,52.8,52.8,52.8,52.8,52.8,52.7,52.7,52.6,52.6,52.5,52.4,52.3,52.2,52.1,51.9,51.8,51.7,51.5,51.4,51.2,51.0,50.9,50.7,50.5,50.4,50.3,50.0,49.8,49.5,49.3,49.1,48.9,48.8,48.6,48.4,48.2,48.1,48.0,48.0,47.9,47.9,47.9,47.9,48.0,48.1,48.2,48.4,48.5,48.8,49.0,49.3,49.6,49.9,50.2,50.4,50.5,50.3,50.5,50.9,51.5,52.2,53.0,54.0,55.0,55.8,56.3,56.5,56.5,56.1,55.6,55.0,54.4,54.2,54.0,54.0,54.0,54.0,54.0,54.2,54.5,54.9,55.0,55.0],[49.8,49.7,49.6,49.6,49.5,49.5,49.5,49.6,49.7,49.8,49.9,50.0,50.2,50.3,50.5,50.7,50.8,51.0,51.1,51.3,51.5,51.6,51.7,51.8,52.0,52.1,52.1,52.2,52.3,52.3,52.3,52.3,52.3,52.3,52.2,52.2,52.1,52.0,51.9,51.8,51.7,51.6,51.5,51.4,51.3,51.1,51.0,50.9,50.7,50.6,50.4,50.2,50.1,49.9,49.6,49.5,49.3,49.1,48.9,48.8,48.6,48.4,48.3,48.1,48.0,47.9,47.8,47.8,47.8,47.8,47.8,47.8,47.9,48.0,48.2,48.3,48.5,48.8,49.1,49.3,49.6,49.9,50.3,50.4,50.1,50.4,50.9,51.6,52.3,53.1,54.2,55.0,55.6,55.9,56.0,55.9,55.5,55.3,55.0,54.7,54.4,54.1,54.0,54.0,54.0,54.0,54.1,54.3,54.6,54.8,54.9],[49.8,49.6,49.5,49.5,49.4,49.4,49.4,49.4,49.5,49.5,49.6,49.7,49.8,50.0,50.1,50.3,50.4,50.5,50.7,50.9,51.0,51.2,51.3,51.4,51.5,51.6,51.7,51.8,51.8,51.8,51.8,51.9,51.9,51.8,51.8,51.8,51.7,51.6,51.5,51.4,51.4,51.3,51.2,51.1,51.0,50.8,50.7,50.5,50.4,50.3,50.1,50.0,49.8,49.6,49.4,49.3,49.1,49.0,48.8,48.6,48.5,48.4,48.2,48.0,48.0,47.9,47.7,47.7,47.7,47.7,47.7,47.7,47.7,47.8,48.0,48.1,48.3,48.6,48.9,49.2,49.5,49.8,50.4,50.5,50.4,50.7,51.2,51.7,52.3,53.1,54.2,54.9,55.2,55.3,55.4,55.3,55.2,55.1,54.9,54.6,54.3,54.1,54.0,54.0,54.0,54.0,53.9,54.0,54.2,54.6,54.9]]}}"""


# ── Summer Palace: levels (y = 0: the water of Kunming Lake, 49.0 m above sea level) ─────────────────────────
D = json.loads(_DATA)
PROM = 1.5                            # the quay and the promenade along the Long Corridor
LAKE_ASL = 49.0
COURT_A, COURT_B, COURT_C, COURT_D = 3.0, 6.0, 9.0, 18.0     # the stepped courts of the axis
TERR = 38.5                           # top of the great stone terrace of the Foxiang Ge
ZHH = 53.0                            # the summit rock of the Sea of Wisdom
PADS = [  # x0, x1, z0, z1, level — the courts of the axis (the Paiyun Gate, the Second Gate, Paiyun Dian, Dehui Dian)
    (-46.0, 46.0, 112.0, 137.0, COURT_A),
    (-40.0, 40.0, 92.0, 112.0, COURT_B),
    (-40.0, 40.0, 61.0, 92.0, COURT_C),
    (-30.0, 30.0, 26.0, 50.0, COURT_D),
]
TERR_TOP = (-24.0, 26.0, -23.0, 25.0)            # the terrace top (x0, x1, z0, z1); the faces lean out 1 in 10
TERR_BOT_Y = 12.0
ZHH_C, ZHH_A = (3.6, -45.4), math.radians(-3.2)   # the Sea of Wisdom: centre and the angle of its long side
SPECIAL = {"43977851", "43977852", "43977820", "43977845", "43977844", "43977853", "43977788", "627822201"}


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ── The ground: terrain, shore, corridor ────────────────────────────────────
G = D["grid"]
GH = np.array(G["h"], float) - LAKE_ASL


def T(x, z):
    """The terrain (Terrain Tiles / SRTM, 10 m grid) above the lake, in model axes."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    fi = np.clip((x - G["x0"]) / G["c"], 0, G["nx"] - 1.001); fj = np.clip((z - G["z0"]) / G["c"], 0, G["nz"] - 1.001)
    i0 = np.floor(fi).astype(int); j0 = np.floor(fj).astype(int)
    tx, tz = fi - i0, fj - j0
    return (GH[j0, i0] * (1 - tx) * (1 - tz) + GH[j0, i0 + 1] * tx * (1 - tz)
            + GH[j0 + 1, i0] * (1 - tx) * tz + GH[j0 + 1, i0 + 1] * tx * tz)


XE = 440.0                                             # the east edge of the model (the lake's north-east corner)
SHORE = [tuple(p) for p in D["shore"] if p[0] <= 419.0]  # the north shore, up to the corner
LAND = SHORE + [(XE, SHORE[-1][1]), (XE, -140.0), (-446.0, -140.0)]
CORR = [tuple(p) for p in D["corridor"]][:25]           # the Long Corridor, from Shizhang Ting to the Yaoyue Gate


def seg_dist(px, pz, S):
    """Distance from points to a polyline, and the index of the nearest segment."""
    px = np.asarray(px, float)[..., None]; pz = np.asarray(pz, float)[..., None]
    A = np.array(S[:-1]); Bq = np.array(S[1:])
    dx, dz = Bq[:, 0] - A[:, 0], Bq[:, 1] - A[:, 1]
    L2 = np.maximum(dx * dx + dz * dz, 1e-9)
    t = np.clip(((px - A[:, 0]) * dx + (pz - A[:, 1]) * dz) / L2, 0, 1)
    qx, qz = A[:, 0] + t * dx, A[:, 1] + t * dz
    d = np.hypot(px - qx, pz - qz)
    k = d.argmin(-1)
    return np.take_along_axis(d, k[..., None], -1)[..., 0], k, np.take_along_axis(qx, k[..., None], -1)[..., 0], \
        np.take_along_axis(qz, k[..., None], -1)[..., 0]


def pip_arr(x, z, P):
    x = np.asarray(x, float); z = np.asarray(z, float)
    ins = np.zeros(x.shape, bool)
    n = len(P)
    for i in range(n):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        c = ((z0 > z) != (z1 > z)) & (x < x0 + (z - z0) * (x1 - x0) / ((z1 - z0) or 1e-12))
        ins ^= c
    return ins


def corridor_side(x, z):
    """(distance to the Long Corridor, True where the point is on the hill side of it)."""
    d, k, qx, qz = seg_dist(x, z, CORR)
    north = np.asarray(z) < qz + 0.5                     # north of its nearest point of the corridor
    x = np.asarray(x)
    north = np.where((x < CORR[0][0] - 5) | (x > CORR[-1][0] + 5), True, north)
    return d, north


def H(x, z):
    """The modelled ground: the terrain, brought down to the promenade along the corridor and the quay, and under
    the courts of the axis."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    t = T(x, z)
    d, north = corridor_side(x, z)
    w = np.where(north, smooth((d - 5.0) / 18.0), 0.0)
    h = (PROM - 0.2) * (1 - w) + np.maximum(t, PROM - 0.2) * w
    ds, _, _, _ = seg_dist(x, z, SHORE)
    h = np.minimum(h, PROM - 0.2 + 0.8 * ds)
    for x0, x1, z0, z1, lv in PADS:                          # the hill comes down to the courts
        ddx = np.maximum(np.maximum(x0 - x, x - x1), 0); ddz = np.maximum(np.maximum(z0 - z, z - z1), 0)
        dd = np.hypot(ddx, ddz)
        h = np.minimum(h, np.where(dd > 0, lv + 0.7 * dd, lv - 0.3))
    x0, x1, z0, z1 = TERR_TOP
    inside = (x > x0 - 2.6) & (x < x1 + 2.6) & (z > z0 - 2.6) & (z < z1 + 2.6)
    h = np.where(inside, np.minimum(h, TERR - 0.3), h)
    return h


# ── Small helpers ───────────────────────────────────────────────────────────
def bx(x0, x1, y0, y1, z0, z1, c):
    """A closed box between the given planes (with its bottom)."""
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def seg_box(p0, p1, y0, y1, w, c, ext=0.0):
    """A box along the segment p0 -> p1 (x, z), w wide, from y0 to y1."""
    (x0, z0), (x1, z1) = p0, p1
    L = math.hypot(x1 - x0, z1 - z0)
    if L < 0.05:
        return []
    m = B(-L / 2 - ext, L / 2 + ext, y0, y1, -w / 2, w / 2, c)
    return [place(m, math.atan2(z1 - z0, x1 - x0), (x0 + x1) / 2, (z0 + z1) / 2)]


def ngon(F, n=8, rot=None, cx=0.0, cz=0.0):
    """A regular polygon F across the flats, a flat side facing +z."""
    R = F / 2 / math.cos(math.pi / n)
    rot = math.pi / n if rot is None else rot
    return [(cx + R * math.sin(rot + 2 * math.pi * k / n), cz + R * math.cos(rot + 2 * math.pi * k / n)) for k in range(n)]


def ngon_ring(F, y, n, m, up, out_, w, cx, cz):
    R = F / 2 / math.cos(math.pi / n)
    pts = []
    for k in range(n):
        a0 = math.pi / n + 2 * math.pi * k / n; a1 = a0 + 2 * math.pi / n
        p0 = np.array([R * math.sin(a0), R * math.cos(a0)]); p1 = np.array([R * math.sin(a1), R * math.cos(a1)])
        for i in range(m):
            s = i / m
            p = p0 + (p1 - p0) * s
            cf = abs(2 * s - 1) ** 4
            rr = 1 + out_ * cf * w / max(R, 0.1)
            pts.append((cx + p[0] * rr, y + up * cf * w, cz + p[1] * rr))
    return np.array(pts, float)


def oct_roof(cx, cz, Fe, ye, Ft, yt, c, n=8, m=3, K=4, up=None, trim=None, fascia=True):
    """A polygonal Chinese roof (or the skirt of a lower eave when Ft is not ~0): concave slopes, eaves turned up
    at the corners; trim: the colour of the band along the eave (the green edge of the yellow roofs)."""
    if up is None:
        up = float(np.clip(0.05 * Fe, 0.25, 1.2))
    rings, cols = [], []
    for t in np.linspace(0, 1, K + 1):
        F = Ft + (Fe - Ft) * t
        y = yt - (yt - ye) * drop(t)
        rings.append(ngon_ring(max(F, 0.02), y, n, m, up, up * 0.6, t ** 3, cx, cz))
        cols.append(trim if (trim is not None and t > 0.8) else c)
    s = _sheet(rings, c)
    s.c = np.vstack([np.tile(cc, (len(r), 1)) for cc, r in zip(cols, rings)])
    out = [face_up(_drop_degenerate(s))]
    if fascia:
        out.append(_fascia(rings[-1], float(np.clip(0.04 * Fe, 0.25, 0.8)), TEAL))
    return out


def oct_body(cx, cz, F, y0, y1, n=8, col=RED, band=True, panels=True):
    P = ngon(F, n, cx=cx, cz=cz)
    out = [walls(P, y0, y1, col)]
    h = y1 - y0
    bh = min(0.9, 0.2 * h)
    if band:
        out.append(walls(ngon(F + 0.08, n, cx=cx, cz=cz), y1 - bh, y1, TEAL))
    if panels and h > 2.4:
        for k in range(n):
            (ax, az), (bx_, bz) = P[k], P[(k + 1) % n]
            mx, mz = (ax + bx_) / 2, (az + bz) / 2
            ux, uz = (bx_ - ax) * 0.32, (bz - az) * 0.32
            nx_, nz_ = mx - cx, mz - cz
            ln = math.hypot(nx_, nz_) or 1
            ox, oz = nx_ / ln * 0.05, nz_ / ln * 0.05
            top = y1 - (bh if band else 0) - 0.3
            V = [(mx - ux + ox, y0 + 0.3, mz - uz + oz), (mx + ux + ox, y0 + 0.3, mz + uz + oz),
                 (mx + ux + ox, top, mz + uz + oz), (mx - ux + ox, top, mz - uz + oz)]
            out.append(face_out(Mesh(V, [(0, 1, 2), (0, 2, 3)], RED_D), cx, cz))
    return out


def finial(cx, cz, y, s=1.0):
    prof = [(0.95 * s, 0), (1.0 * s, 0.35 * s), (0.6 * s, 0.7 * s), (0.75 * s, 1.0 * s), (1.35 * s, 1.6 * s), (1.5 * s, 2.3 * s),
            (1.3 * s, 3.0 * s), (0.75 * s, 3.5 * s), (0.0, 3.75 * s)]
    return face_out(lathe(prof, GOLD, 10), 0, 0).T(cx, y, cz)


def pavilion(cx, cz, y, F, n=8, double=True, rc=GREY_T, trim=None, H1=3.4):
    """An octagonal (or square, n=4) pavilion: stone base, columns, one or two eaves, finial."""
    out = [extrude(ngon(F * 0.92, n, cx=cx, cz=cz), y - 2.0, y + 0.5, STONE)]
    R = F * 0.36
    for k in range(n):
        a = math.pi / n + 2 * math.pi * k / n
        out.append(cyl(0.18, 0.16, H1, RED, 5, caps=False).T(cx + R * math.sin(a), y + 0.5, cz + R * math.cos(a)))
    out.append(walls(ngon(F * 0.74, n, cx=cx, cz=cz), y + 0.5 + H1 - 0.55, y + 0.5 + H1, TEAL))
    ye = y + 0.5 + H1
    if double:
        out += oct_roof(cx, cz, F * 1.0, ye - 0.1, F * 0.62, ye + 1.0, rc, n, 2, 2, trim=trim)
        out += oct_body(cx, cz, F * 0.6, ye + 0.6, ye + 2.0, n, panels=False)
        out += oct_roof(cx, cz, F * 0.92, ye + 1.9, 0.02, ye + 1.9 + 0.42 * F, rc, n, 2, 3, trim=trim)
        yt = ye + 1.9 + 0.42 * F
    else:
        out += oct_roof(cx, cz, F * 1.0, ye - 0.1, 0.02, ye + 0.45 * F, rc, n, 2, 3, trim=trim)
        yt = ye + 0.45 * F
    out.append(finial(cx, cz, yt - 0.15, 0.13 * F ** 0.5))
    return out


def hall_at(cx, cz, a, L, D_, y, E, R, kind, rc=GREY_T, plat=True, plat_c=STONE, y_lo=None, double=None, chiwen=False,
            body_c=RED, trim=None):
    """A hall whose floor is at y: the FC builder at 0, lifted to y, with a platform down to y_lo."""
    if double:
        double = tuple(v - y if i in (0, 3) else v for i, v in enumerate(double))
    ms = hall(cx, cz, a, L, D_, 0.0, E, E + R, kind, rc, plat=False, double=double, chiwen=chiwen, body_c=body_c)
    out = [m.T(0, y, 0) for m in ms]
    if trim is not None:
        ca, sa = math.cos(a), math.sin(a)
        for m in out:
            if len(m.v) and np.allclose(m.c, rc):
                u = (m.v[:, 0] - cx) * ca + (m.v[:, 2] - cz) * sa
                v = -(m.v[:, 0] - cx) * sa + (m.v[:, 2] - cz) * ca
                ys = m.v[:, 1]
                edge = ys <= ys.min() + 0.12 * (ys.max() - ys.min())
                m.c = np.where(edge[:, None], 0.35 * np.array(rc) + 0.65 * np.array(trim), m.c)
    if plat:
        Lp, Dp = L - 0.4, D_ - 0.4
        lo = (y - 2.0) if y_lo is None else y_lo
        out.append(place(bx(-Lp / 2, Lp / 2, lo, y + 0.02, -Dp / 2, Dp / 2, sc(plat_c, 0.02)), a, cx, cz))
    return out


def stair(cx, z_hi, z_lo, y_hi, y_lo, w, c=MARBLE_D, cz_dir=1, a=0.0, ox=0.0, oz=0.0):
    """A straight flight between z_hi (at y_hi) and z_lo (at y_lo), w wide, centred on x = cx (local), turned by a."""
    V = [(cx - w / 2, y_hi, z_hi), (cx + w / 2, y_hi, z_hi), (cx + w / 2, y_lo, z_lo), (cx - w / 2, y_lo, z_lo)]
    top = face_up(Mesh(V, [(0, 1, 2), (0, 2, 3)], c))
    yb = min(y_lo, y_hi) - 1.5
    sides = []
    for sx in (-1, 1):
        x = cx + sx * w / 2
        Vs = [(x, y_hi, z_hi), (x, y_lo, z_lo), (x, yb, z_lo), (x, yb, z_hi)]
        sides.append(Mesh(Vs, [(0, 1, 2), (0, 2, 3)], STONE))
    Vf = [(cx - w / 2, y_lo, z_lo), (cx + w / 2, y_lo, z_lo), (cx + w / 2, yb, z_lo), (cx - w / 2, yb, z_lo)]
    sides.append(Mesh(Vf, [(0, 1, 2), (0, 2, 3)], STONE))
    out = [top] + sides
    return [place(m, a, ox, oz) for m in out]


def arch(cx, y0, w, h, facing, pos, c=DARK):
    """A dark arched opening on a face: facing '+z', '-z', '+x', '-x' at pos."""
    seg = 6
    r = w / 2
    pts = [(-r, 0), (r, 0), (r, h - r)] + [(r * math.cos(t), h - r + r * math.sin(t)) for t in np.linspace(0, math.pi, seg + 1)[1:-1]] + [(-r, h - r)]
    V = [(u, y0 + v, 0.0) for u, v in pts]
    F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
    m = Mesh(V, F, c)
    if facing == "+z":
        m.T(cx, 0, pos + 0.06)
    elif facing == "-z":
        m.R(0, math.pi, 0).T(cx, 0, pos - 0.06)
    elif facing == "+x":
        m.R(0, math.pi / 2, 0).T(pos + 0.06, 0, cx)
    else:
        m.R(0, -math.pi / 2, 0).T(pos - 0.06, 0, cx)
    return m


# ── The hill surface ────────────────────────────────────────────────────────
def hill():
    """The ground of the front slope as a 10 m grid: the vertices out in the lake are pulled onto the shore."""
    xs = np.arange(-440.0, XE + 0.01, 10.0)
    zs = np.arange(-125.0, 255.01, 10.0)
    X, Z = np.meshgrid(xs, zs)
    inl = pip_arr(X, Z, LAND)
    _, _, qx, qz = seg_dist(X, Z, SHORE)
    X2 = np.where(inl, X, qx); Z2 = np.where(inl, Z, qz)
    Y = H(X2, Z2)
    Y = np.where(inl, Y, PROM - 0.2)
    nz, nx = X.shape
    V = np.stack([X2.ravel(), Y.ravel(), Z2.ravel()], 1)
    F = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            q = [j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
            if not any(inl.ravel()[k] for k in q):
                continue
            F += [(q[0], q[3], q[2]), (q[0], q[2], q[1])]
    m = Mesh(V, F, GRASS)
    # colour: forest floor, rock on the steep parts, paving on the promenade
    gy = np.gradient(Y, 10.0)
    slope = np.hypot(gy[0], gy[1]).ravel()
    d, north = corridor_side(V[:, 0], V[:, 2])
    k = np.clip((slope - 0.55) / 0.4, 0, 1)[:, None]
    col = np.array(GRASS) * (1 - k) + np.array(ROCK) * k
    col *= (1 + rng.normal(0, 0.05, (len(V), 1)))
    prom = ((~north) | (d < 6.0)) & (V[:, 1] < PROM + 0.5)
    col = np.where(prom[:, None], np.array(PAVE_L), col)
    m.c = np.clip(col, 0, 1)
    return [face_up(compact(m))], Y.max()


# ── The quay, the landing stages ────────────────────────────────────────────
def quay():
    out, bal = [], []
    S = SHORE
    for i in range(len(S) - 1):
        (x0, z0), (x1, z1) = S[i], S[i + 1]
        if math.hypot(x1 - x0, z1 - z0) < 0.05:
            continue
        L = math.hypot(x1 - x0, z1 - z0)
        V = [(x0, -3.0, z0), (x1, -3.0, z1), (x1, PROM, z1), (x0, PROM, z0)]
        m = Mesh(V, [(0, 1, 2), (0, 2, 3)], STONE)
        # face it out to the lake: the land is on the left of the shore line (west -> east, the lake to the south)
        nx_, nz_ = -(z1 - z0) / L, (x1 - x0) / L                # towards the lake
        n = np.cross(m.v[1] - m.v[0], m.v[2] - m.v[0])
        if n[0] * nx_ + n[2] * nz_ < 0:
            m.f = m.f[:, ::-1]
        out.append(m)
        # the kerb and the paving strip along the edge
        out += seg_box((x0 - nx_ * 1.2, z0 - nz_ * 1.2), (x1 - nx_ * 1.2, z1 - nz_ * 1.2), PROM - 0.6, PROM + 0.02, 2.6, PAVE_L, 0.4)
        if -352 < (x0 + x1) / 2 < 420:
            bal += balustrade((x0 - nx_ * 0.3, z0 - nz_ * 0.3), (x1 - nx_ * 0.3, z1 - nz_ * 0.3), PROM, MARBLE, 1.0, 2.4)
    for k, P in D["piers"].items():
        z = np.mean([p[1] for p in P])
        y = PROM - 0.3 if z < 300 else 1.7
        out.append(extrude([tuple(p) for p in P], -3.0, y, STONE, top_c=PAVE_L))
    return out, bal


# ── The Long Corridor and its four pavilions ────────────────────────────────
def long_corridor():
    out, pav = [], []
    C = CORR
    y0 = PROM
    for i in range(len(C) - 1):
        p0, p1 = C[i], C[i + 1]
        if -30 < p0[0] < 25 and -30 < p1[0] < 25 and min(p0[1], p1[1]) > 150:
            continue                                   # the square of the Paiyun Gate interrupts it
        (x0, z0), (x1, z1) = p0, p1
        L = math.hypot(x1 - x0, z1 - z0)
        if L < 0.5:
            continue
        a = math.atan2(z1 - z0, x1 - x0)
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        loc = [B(-L / 2 - 1.2, L / 2 + 1.2, y0 - 0.6, y0 + 0.35, -2.2, 2.2, PAVE_L)]
        n = max(1, int(round(L / 2.65)))
        for k in range(n + 1):
            u = -L / 2 + L * k / n
            for v in (-1.3, 1.3):
                loc.append(cyl(0.15, 0.14, 2.55, RED, 4, caps=False).T(u, y0 + 0.35, v))
        for v in (-1.3, 1.3):
            loc.append(B(-L / 2 - 0.2, L / 2 + 0.2, y0 + 2.45, y0 + 2.95, v - 0.16, v + 0.16, TEAL))
            loc.append(B(-L / 2, L / 2, y0 + 0.35, y0 + 0.85, v - 0.06, v + 0.06, (0.24, 0.40, 0.30)))   # the green railing
        ye, yr = y0 + 2.85, y0 + 4.25
        hu = L / 2 + 1.0
        V = [(-hu, ye, -2.05), (hu, ye, -2.05), (hu, yr - 0.1, -0.35), (-hu, yr - 0.1, -0.35),
             (-hu, yr, 0.0), (hu, yr, 0.0), (hu, yr - 0.1, 0.35), (-hu, yr - 0.1, 0.35), (-hu, ye, 2.05), (hu, ye, 2.05)]
        F_ = [(0, 2, 1), (0, 3, 2), (3, 5, 2), (3, 4, 5), (4, 6, 5), (4, 7, 6), (7, 9, 6), (7, 8, 9)]
        rf = Mesh(V, F_, sc(GREY_T, 0.02))
        loc.append(face_up(rf))
        out += [place(m, a, cx, cz) for m in loc]
    # the four pavilions (Liujia, Jilan east of the axis; Qiushui, Qingyao west): along the corridor line
    for xt in (232.0, 62.0, -112.0, -262.0):
        d, k, qx, qz = seg_dist(xt, 0.0, [(p[0], 0.0) for p in C])
        A, Bq = C[int(k)], C[int(k) + 1]
        t = (xt - A[0]) / ((Bq[0] - A[0]) or 1e-6)
        pav += pavilion(xt, A[1] + (Bq[1] - A[1]) * t, PROM + 0.35, 6.6, 8, True, GREY_T, H1=2.9)
    return out, pav


# ── The central axis ────────────────────────────────────────────────────────
def courts():
    out, walls_ = [], []
    for x0, x1, z0, z1, lv in PADS:
        out.append(bx(x0, x1, -1.0, lv, z0, z1, sc(PAVE, 0.02)))
        walls_ += pwall((x0, z0), (x0, z1), lv + 3.6, 1.0, WALL_RED, YELLOW, lv - 1.0)
        walls_ += pwall((x1, z0), (x1, z1), lv + 3.6, 1.0, WALL_RED, YELLOW, lv - 1.0)
    # the paved way on the axis and the stairs between the courts
    out += stair(0, 112.0, 116.0, COURT_B, COURT_A, 7.0)
    out += stair(0, 92.0, 97.0, COURT_C, COURT_B, 7.0)
    out += stair(0, 50.0, 61.5, COURT_D, COURT_C, 6.0)
    out += stair(0, 137.0, 139.0, COURT_A, PROM + 0.8, 9.0)
    for z0, z1, lv in ((116, 137, COURT_A), (97, 112, COURT_B), (87, 92, COURT_C), (29, 50, COURT_D)):
        out.append(bx(-2.2, 2.2, lv, lv + 0.06, z0, z1, PAVE_L))
    return out, walls_


def terrace():
    """The great stone terrace: its faces lean back, a cornice, the «八» stairs on the front face, the cloister."""
    out, roofs = [], []
    x0, x1, z0, z1 = TERR_TOP
    bt = (TERR - TERR_BOT_Y) / 10.0
    top = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    bot = [(x0 - bt, z0 - bt), (x1 + bt, z0 - bt), (x1 + bt, z1 + bt), (x0 - bt, z1 + bt)]
    V, F_ = [], []
    for i in range(4):
        j = (i + 1) % 4
        o = len(V)
        V += [(bot[i][0], TERR_BOT_Y, bot[i][1]), (bot[j][0], TERR_BOT_Y, bot[j][1]), (top[j][0], TERR, top[j][1]), (top[i][0], TERR, top[i][1])]
        F_ += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    faces = face_out(Mesh(V, F_, TERRACE), (x0 + x1) / 2, (z0 + z1) / 2)
    faces.c = faces.c * (1 + rng.normal(0, 0.02, (len(faces.v), 1)))
    out.append(faces)
    out.append(cap(top, TERR, PAVE))
    out.append(walls(offset(top, 0.25), TERR - 0.9, TERR + 0.2, MARBLE_D))
    out.append(walls(offset(top, -0.1), TERR + 0.2, TERR + 1.1, TERRACE))         # the parapet
    # the «八» stairs (Chaozhen Deng): two flights on the front face, rising from the outer corners to the middle
    zf = z1
    for sx in (-1, 1):
        xa, xb = (x0 - bt + 1.5, 1.0) if sx < 0 else (x1 + bt - 1.5, 1.0)
        ya, yb = COURT_D, TERR
        dz = 3.8
        P_top = [(xa, ya, zf + dz), (xb, yb, zf + dz), (xb, yb, zf), (xa, ya, zf)]
        topm = Mesh(P_top, [(0, 1, 2), (0, 2, 3)], MARBLE_D)
        out.append(face_up(topm))
        side = Mesh([(xa, ya, zf + dz), (xb, yb, zf + dz), (xb, COURT_D - 1.0, zf + dz), (xa, COURT_D - 1.0, zf + dz)], [(0, 1, 2), (0, 2, 3)], TERRACE)
        out.append(face_out(side, 1.0, zf))
        out.append(tube([(xa, ya + 0.6, zf + dz - 0.2), (xb, yb + 0.6, zf + dz - 0.2)], 0.4, MARBLE, 4))
        out.append(tube([(xa, ya + 0.6, zf + 0.2), (xb, yb + 0.6, zf + 0.2)], 0.3, MARBLE, 4))
    out.append(bx(-2.5, 4.5, TERR - 0.6, TERR + 0.1, z1 - 1.0, zf + 3.8, MARBLE_D))      # the landing on top
    # the cloister (way 511188087): galleries along the four sides, corner pavilions, the gate in front
    cx0, cx1, cz0, cz1 = -19.9, 22.8, -18.8, 20.6
    for (p0, p1) in (((cx0 + 3, cz1 - 2), (cx1 - 3, cz1 - 2)), ((cx0 + 3, cz0 + 2), (cx1 - 3, cz0 + 2)),
                     ((cx0 + 2, cz0 + 3), (cx0 + 2, cz1 - 3)), ((cx1 - 2, cz0 + 3), (cx1 - 2, cz1 - 3))):
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        a = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        mx, mz = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        roofs += hall_at(mx, mz, a, L, 4.6, TERR + 0.2, 3.2, 1.5, "gable", YELLOW, plat=False, trim=GREEN_T)
    for px in (cx0 + 2.6, cx1 - 2.6):
        for pz in (cz0 + 2.6, cz1 - 2.6):
            roofs += pavilion(px, pz, TERR + 0.2, 7.4, 4, True, YELLOW, GREEN_T, H1=3.6)
    roofs += hall_at((cx0 + cx1) / 2, cz1 - 2, 0.0, 9.0, 5.6, TERR + 0.2, 4.0, 2.4, "xieshan", YELLOW, plat=False, trim=GREEN_T)
    return out, roofs


def foxiang_ge():
    """The Tower of Buddhist Incense: octagonal, three storeys and four eaves, 41 m above the terrace."""
    y = TERR
    out = []
    out.append(extrude(ngon(24.0), y - 0.5, y + 1.3, MARBLE_D, top_c=PAVE_L))                  # the octagonal base
    out.append(walls(ngon(24.6), y + 1.0, y + 1.7, MARBLE))                                     # its balustrade
    out += oct_body(0, 0, 19.0, y + 1.3, y + 7.6)
    out += oct_roof(0, 0, 29.0, y + 7.0, 18.0, y + 10.0, YELLOW, 8, 3, 3, up=1.0, trim=GREEN_T)
    out += oct_body(0, 0, 17.6, y + 9.6, y + 13.5)
    out.append(walls(ngon(18.2), y + 9.8, y + 10.8, (0.36, 0.30, 0.22)))                       # the balcony rail
    out += oct_roof(0, 0, 24.5, y + 13.2, 16.0, y + 15.8, YELLOW, 8, 3, 3, up=0.9, trim=GREEN_T)
    out += oct_body(0, 0, 15.6, y + 15.4, y + 21.3)
    out.append(walls(ngon(16.2), y + 15.6, y + 16.5, (0.36, 0.30, 0.22)))
    out += oct_roof(0, 0, 21.0, y + 21.0, 13.6, y + 23.6, YELLOW, 8, 3, 3, up=0.8, trim=GREEN_T)
    out += oct_body(0, 0, 13.2, y + 23.2, y + 28.9)
    out += oct_roof(0, 0, 19.5, y + 28.6, 0.5, y + 37.6, YELLOW, 8, 3, 5, up=1.1, trim=GREEN_T)
    out.append(cyl(0.9, 0.7, 1.0, YELLOW_D, 8).T(0, y + 37.0, 0))
    out.append(finial(0, 0, y + 37.8, 0.85))
    # the hip ridges of the top roof
    R0 = 0.5 / 2 / math.cos(math.pi / 8); R1 = 19.5 / 2 / math.cos(math.pi / 8)
    for k in range(8):
        a = math.pi / 8 + 2 * math.pi * k / 8
        pts = []
        for t in np.linspace(0, 1, 5):
            r = R0 + (R1 - R0) * t
            pts.append((r * math.sin(a), y + 37.6 - 9.0 * drop(t) + 0.25 + 1.1 * t ** 3, r * math.cos(a)))
        out.append(tube(pts, 0.28, YELLOW_D, 4))
    return out


def axis_halls():
    out = []
    # the Paiyun Gate (way 43977845): 21.1 × 14.3 m, single eaves, hip-and-gable
    out += hall_at(0.05, 145.6, 0.0, 21.1, 14.3, PROM + 0.8, 5.0, 4.4, "xieshan", YELLOW, y_lo=-1.0, plat_c=MARBLE, trim=GREEN_T)
    # the Second Palace Gate (way 43977844)
    out += hall_at(0.0, 106.6, 0.0, 10.8, 6.3, COURT_B + 0.4, 3.7, 2.4, "xieshan", YELLOW, plat_c=MARBLE, trim=GREEN_T)
    # the Hall of Dispelling Clouds (way 43977820): double eaves on a marble platform
    yb = COURT_C + 1.5
    out.append(bx(-16.0, 15.2, COURT_C - 0.5, yb, 59.8, 83.2, MARBLE))
    out += balustrade((-16.0, 83.2), (15.2, 83.2), yb, MARBLE, 1.0, 2.6) + balustrade((-16.0, 59.8), (-16.0, 83.2), yb, MARBLE, 1.0, 2.6) \
        + balustrade((15.2, 59.8), (15.2, 83.2), yb, MARBLE, 1.0, 2.6)
    out += stair(-0.4, 83.2, 87.0, yb, COURT_C, 6.0)
    out += hall_at(-0.45, 71.6, 0.0, 26.5, 19.5, yb, 5.6, 12.4, "xieshan", YELLOW, plat=False,
                   double=(yb + 8.0, 21.0, 14.4, yb + 11.4, 25.0, 18.4), chiwen=True, trim=GREEN_T)
    # the Hall of Moral Glory (way 43977853)
    out += hall_at(2.2, 40.0, 0.0, 21.5, 10.7, COURT_D + 0.9, 4.6, 3.9, "xieshan", YELLOW, plat_c=MARBLE, trim=GREEN_T)
    # the Pailou on the quay (way 43977846): four posts, three bays, painted beams, yellow roofs
    pz = 174.0
    for x in (-7.2, -2.6, 2.6, 7.2):
        out.append(cyl(0.32, 0.3, 8.6, RED, 6).T(x + 0.4, PROM, pz))
        out.append(bx(x + 0.4 - 0.55, x + 0.4 + 0.55, PROM, PROM + 0.9, pz - 0.9, pz + 0.9, MARBLE_D))
    out.append(bx(-7.6, 8.4, PROM + 6.4, PROM + 7.6, pz - 0.35, pz + 0.35, TEAL))
    out.append(bx(-2.3, 3.1, PROM + 5.0, PROM + 6.3, pz - 0.15, pz + 0.15, GOLD))
    for x, w, yr in ((0.4, 6.6, PROM + 10.6), (-4.6, 5.4, PROM + 9.6), (5.4, 5.4, PROM + 9.6)):
        out.append(bx(x - w / 2 + 0.3, x + w / 2 - 0.3, yr - 2.6, yr - 1.6, pz - 0.6, pz + 0.6, TEAL))
        out += [m.T(x, 0, pz) for m in roof(w + 1.2, 2.6, yr - 1.7, yr, "wudian", YELLOW, 0, up=0.4)]
    return out


def sea_of_wisdom():
    """Zhihuihai: the beamless hall of glazed tiles on the summit rock, and the glazed archway in front."""
    out = []
    cx, cz = ZHH_C
    a = ZHH_A
    L, Dw = 29.6, 14.3
    y = ZHH
    rock = offset(rect(-L / 2 - 4.0, L / 2 + 4.0, -Dw / 2 - 4.0, Dw / 2 + 12.5), 0.0)
    loc = [extrude(rock, y - 12.0, y, ROCK, top_c=PAVE)]
    loc.append(B(-L / 2, L / 2, y, y + 6.6, -Dw / 2, Dw / 2, GLAZE))
    loc += skirt(L + 2.4, Dw + 2.4, y + 6.4, L - 1.4, Dw - 1.4, y + 7.9, YELLOW, 1)
    loc.append(B(-L / 2 + 0.7, L / 2 - 0.7, y + 7.6, y + 12.8, -Dw / 2 + 0.7, Dw / 2 - 0.7, GLAZE))
    for ys0, ys1, ins in ((y, y + 6.5, 0.0), (y + 7.6, y + 12.7, 0.7)):        # green frames at the corners and middle
        for u in (-L / 2 + ins, -L / 6, L / 6, L / 2 - ins):
            for sz in (-1, 1):
                loc.append(B(u - 0.45, u + 0.45, ys0, ys1, sz * (Dw / 2 - ins) - 0.06, sz * (Dw / 2 - ins) + 0.06, GLAZE_G))
        for sz in (-1, 1):
            loc.append(B(-L / 2 + ins, L / 2 - ins, ys1 - 0.7, ys1, sz * (Dw / 2 - ins) - 0.07, sz * (Dw / 2 - ins) + 0.07, GLAZE_G))
    for u in (-L / 3, 0.0, L / 3):
        loc.append(arch(u, y + 0.2, 2.6, 4.2, "+z", Dw / 2, (0.30, 0.10, 0.08)))
        loc.append(arch(u, y + 0.2, 2.6, 4.2, "-z", -Dw / 2, (0.30, 0.10, 0.08)))
    for u in (-L / 3, -L / 6, 0.0, L / 6, L / 3):
        loc.append(arch(u, y + 8.8, 1.7, 2.6, "+z", Dw / 2 - 0.7, (0.30, 0.10, 0.08)))
        loc.append(arch(u, y + 8.8, 1.7, 2.6, "-z", -Dw / 2 + 0.7, (0.30, 0.10, 0.08)))
    rf = roof(L + 1.2, Dw + 1.6, y + 12.6, y + 17.6, "xieshan", YELLOW, 2, chiwen=True)
    for m in rf:
        if np.allclose(m.c, YELLOW):
            far = (np.abs(m.v[:, 0]) > (L + 1.2) / 2 - 1.1) | (np.abs(m.v[:, 2]) > (Dw + 1.6) / 2 - 1.1)
            m.c = np.where(far[:, None], np.array(GREEN_T), m.c)
    loc += rf
    # the glazed archway Zhongxiangjie, in front (estimated from photos)
    za = Dw / 2 + 6.5
    loc.append(B(-8.0, 8.0, y, y + 6.8, za - 1.6, za + 1.6, GLAZE))
    loc.append(B(-8.2, 8.2, y + 6.4, y + 6.9, za - 1.7, za + 1.7, GLAZE_G))
    for u in (-5.0, 0.0, 5.0):
        loc.append(arch(u, y + 0.1, 2.6 if u else 3.2, 4.0 if u else 4.8, "+z", za + 1.6))
        loc.append(arch(u, y + 0.1, 2.6 if u else 3.2, 4.0 if u else 4.8, "-z", za - 1.6))
    for u, w, yr in ((0.0, 6.6, y + 9.6), (-5.4, 5.0, y + 8.8), (5.4, 5.0, y + 8.8)):
        loc += [m.T(u, 0, za) for m in roof(w + 1.0, 4.4, y + 6.9, yr, "wudian", YELLOW, 0, up=0.4)]
    return [place(m, a, cx, cz) for m in loc]


# ── The other buildings of the slope (OSM outlines) ─────────────────────────
def in_pad(x, z):
    for x0, x1, z0, z1, lv in PADS:
        if x0 <= x <= x1 and z0 <= z <= z1:
            return lv
    return None


def generic_buildings():
    out, boxes = [], []
    for bid, b in D["b"].items():
        P = [tuple(p) for p in b["P"]]
        if bid in SPECIAL:
            continue
        xs = [p[0] for p in P]; zs = [p[1] for p in P]
        cxp, czp = float(np.mean(xs)), float(np.mean(zs))
        if czp > 700:                                   # the island: below
            continue
        if not pip(cxp, czp, LAND) or cxp > XE - 4:
            continue
        boxes.append((min(xs) - 3, max(xs) + 3, min(zs) - 3, max(zs) + 3))
        name = b["n"]
        axis = abs(cxp) < 50 and -60 < czp < 160
        rc = YELLOW if axis else GREY_T
        trim = GREEN_T if axis else None
        lv = in_pad(cxp, czp)
        x0t, x1t, z0t, z1t = TERR_TOP
        if x0t - 2 <= cxp <= x1t + 2 and z0t - 2 <= czp <= z1t + 2:
            continue
        hs = H(np.array(xs), np.array(zs))
        if lv is not None:
            y, ylo = lv + 0.4, lv - 1.0
        else:
            y = float(H(cxp, czp)) + 0.5
            ylo = float(hs.min()) - 1.5
        rr_ = np.hypot(np.array(xs) - cxp, np.array(zs) - czp)
        if len(P) == 8 and rr_.std() / rr_.mean() < 0.08:                    # an octagonal pavilion
            F = (max(xs) - min(xs) + max(zs) - min(zs)) / 2 * 0.95
            out += pavilion(cxp, czp, y, F, 8, F > 9, rc, trim)
            out.append(extrude(ngon(F * 0.95, 8, cx=cxp, cz=czp), ylo, y - 1.9, STONE))
            continue
        a = axis_of(P)
        cx, cz, L, Dd = lrect(P, a)
        area = abs(ring_area(P))
        if area / max(L * Dd, 1e-6) > 0.8 or len(P) <= 5:
            rects = [(cx, cz, L, Dd)]
        else:
            rects = []
            for u0, u1, v0, v1 in decompose(P, a):
                x, z = from_local((u0 + u1) / 2, (v0 + v1) / 2, a)
                rects.append((x, z, u1 - u0, v1 - v0))
            rects = rects or [(cx, cz, L, Dd)]
        two = any(k in name for k in ("楼", "阁")) or "城关" in name
        for x, z, Lr, Dr in rects:
            d = min(Lr, Dr)
            if Lr / max(Dr, 0.1) < 1.3 and max(Lr, Dr) < 13 and ("亭" in name or d < 9):
                kind = "zanjian"
            elif d >= 9:
                kind = "xieshan"
            else:
                kind = "gable"
            E = float(np.clip(2.6 + 0.2 * d, 3.0, 6.5)) * (1.8 if two else 1.0)
            R = {"gable": 0.3, "xieshan": 0.33, "zanjian": 0.48}[kind] * d
            out += hall_at(x, z, a, Lr, Dr, y, E, R, kind, rc, y_lo=ylo, trim=trim)
    return out, boxes


# ── The Marble Boat ─────────────────────────────────────────────────────────
def marble_boat():
    P = D["boat"]
    xs = [p[0] for p in P]; zs = [p[1] for p in P]
    cx = (min(xs) + max(xs)) / 2
    z0, z1 = min(zs), max(zs)
    hw = (max(xs) - min(xs)) / 2
    out = []
    hull = [(cx - hw, z0), (cx + hw, z0), (cx + hw, z1 - 6.0), (cx + hw * 0.55, z1 - 2.0), (cx, z1 + 1.2),
            (cx - hw * 0.55, z1 - 2.0), (cx - hw, z1 - 6.0)]
    out.append(extrude(hull, -2.5, 1.9, MARBLE, top_c=PAVE_L))
    inner = offset(hull, -0.35)
    out.append(walls(hull, 1.9, 2.6, MARBLE))
    out.append(walls(inner, 1.9, 2.6, MARBLE, hole=True))
    out.append(cap(hull, 2.6, MARBLE_D, holes=[inner]))
    out.append(tube([(cx, 2.4, z1 + 1.0), (cx, 3.8, z1 + 1.5), (cx, 4.9, z1 + 1.1), (cx, 5.1, z1 + 0.2), (cx, 4.5, z1 - 0.2)], 0.45, MARBLE, 6))
    za, zb = z0 + 1.0, z0 + 22.0
    w1 = hw - 0.7
    out.append(bx(cx - w1, cx + w1, 1.9, 5.6, za, zb, BOAT))
    out.append(bx(cx - w1 - 0.25, cx + w1 + 0.25, 5.3, 6.1, za - 0.25, zb + 0.25, (0.30, 0.48, 0.50)))   # painted band
    out.append(bx(cx - w1 + 0.1, cx + w1 - 0.1, 6.1, 9.3, za, zb - 1.0, BOAT))
    out.append(bx(cx - w1 - 0.2, cx + w1 + 0.2, 9.3, 9.8, za - 0.2, zb - 0.8, (0.62, 0.62, 0.60)))
    n = 7
    for k in range(n):
        zc = za + (zb - za) * (k + 0.5) / n
        for sx in (-1, 1):
            out.append(arch(zc, 2.3, 2.0, 3.0, "+x" if sx > 0 else "-x", cx + sx * w1, (0.16, 0.20, 0.22)))
            if k < n - 1:
                out.append(arch(zc, 6.6, 1.9, 2.3, "+x" if sx > 0 else "-x", cx + sx * (w1 - 0.1), (0.16, 0.20, 0.22)))
    for zz, sgn in ((za, "-z"), (zb, "+z")):
        for u in (-1.6, 1.6):
            out.append(arch(cx + u, 2.3, 2.0, 3.0, sgn, zz, (0.16, 0.20, 0.22)))
    out += [m.T(cx, 0, (za + zb - 1.0) / 2) for m in
            [mm.R(0, math.pi / 2, 0) for mm in roof(zb - za - 0.6, 2 * w1 + 0.8, 9.8, 11.7, "xieshan", (0.47, 0.47, 0.46), 1, gable_c=BOAT)]]
    for sx in (-1, 1):                                  # the paddle-wheel housings
        wheel = cyl(2.0, 2.0, 0.7, MARBLE, 12).R(0, 0, math.pi / 2).T(cx + sx * (hw + 0.05) + (0.7 if sx > 0 else 0.0), 1.4, z0 + 23.5)
        out.append(wheel)
    return out


# ── Nanhu Island, the bridge, the east bank ─────────────────────────────────
ISL = 2.0                                               # the island's embankment above the water


def island():
    out, bal = [], []
    P = [tuple(p) for p in D["island"]]
    out.append(extrude(P, -3.0, ISL, STONE, top_c=GRASS))
    Q = P[:] + [P[0]]
    for p0, p1 in zip(Q[:-1], Q[1:]):
        bal += balustrade(p0, p1, ISL, MARBLE, 1.0, 2.4)
    # the Hanxu Hall on its rockery terrace (OSM: 35 and 36 steps up from the north landing -> ~5.5 m)
    hb = D["b"]["627822201"]["P"]
    xs = [p[0] for p in hb]; zs = [p[1] for p in hb]
    ty = ISL + 5.5
    rk = rect(min(xs) - 5.0, max(xs) + 5.0, min(zs) - 4.0, max(zs) + 5.0)
    out.append(extrude(rk, ISL - 0.5, ty, ROCK, top_c=PAVE))
    out += stair((min(xs) + max(xs)) / 2, min(zs) - 4.0, min(zs) - 9.0, ty, ISL, 4.0)
    Pq = [tuple(p) for p in hb]
    a = axis_of(Pq)
    cx, cz, L, Dd = lrect(Pq, a)
    out += hall_at(cx, cz, a, L, Dd, ty + 0.4, 4.8, 0.33 * min(L, Dd), "xieshan", GREY_T, y_lo=ty - 1.0)
    for bid, b in D["b"].items():
        Pb = [tuple(p) for p in b["P"]]
        zc = np.mean([p[1] for p in Pb])
        if bid in SPECIAL or zc < 780 or zc > 940:
            continue
        a = axis_of(Pb)
        cx, cz, L, Dd = lrect(Pb, a)
        d = min(L, Dd)
        out += hall_at(cx, cz, a, L, Dd, ISL + 0.5, 3.0 + 0.2 * d, 0.32 * d, "xieshan" if d >= 9 else "gable", GREY_T, y_lo=ISL - 1)
    return out, bal


def bridge():
    """The Seventeen-Arch Bridge: 150 × 8 m, 17 arches growing to the middle, humped deck, marble balustrades."""
    (ax_, az), (bx_, bz) = D["bridge"][1], D["bridge"][0]          # from the island (west) to the east bank
    a = math.atan2(bz - az, bx_ - ax_)
    mx, mz = (ax_ + bx_) / 2, (az + bz) / 2
    HL, HW = 75.0, 4.0
    spans = [7.6 - 0.45 * abs(i) for i in range(-8, 9)]
    pier = 2.6
    tot = sum(spans) + pier * 16
    abut = (2 * HL - tot) / 2
    deck = lambda u: ISL + 0.3 + 6.0 * (1 - min(abs(u) / HL, 1.0) ** 2.2)
    arches = []
    u = -HL + abut
    for s in spans:
        crown = s * (0.6 + 0.04 * s)
        arches.append((u + s / 2, s, crown))
        u += s + pier
    holes, loc = [], []
    for uc, s, cr in arches:
        pts = []
        for t in np.linspace(math.pi, 0, 11):
            pts.append((uc + s / 2 * math.cos(t), 0.2 + (cr - 0.2) * math.sin(t)))
        holes.append(pts)
    us = np.linspace(-HL, HL, 61)
    # the side faces, strip by strip: solid from -3 m to the deck between the arches, above the intrados over them
    prof = []                                            # (u, bottom of the solid above, is_arch)
    edges = [-HL]
    for pts in holes:
        edges += [pts[0][0], pts[-1][0]]
    edges.append(HL)
    for k in range(0, len(edges), 2):
        ua, ub = edges[k], edges[k + 1]
        n = max(1, int(math.ceil((ub - ua) / 2.5)))
        for i in range(n):
            prof.append((ua + (ub - ua) * i / n, ua + (ub - ua) * (i + 1) / n, -3.0, -3.0))
        if k // 2 < len(holes):
            pts = holes[k // 2]
            for (u0, y0), (u1, y1) in zip(pts[:-1], pts[1:]):
                prof.append((u0, u1, y0, y1))
    for sv in (-1, 1):
        V, F_ = [], []
        for u0, u1, y0, y1 in prof:
            o = len(V)
            V += [(u0, y0, sv * HW), (u1, y1, sv * HW), (u1, deck(u1), sv * HW), (u0, deck(u0), sv * HW)]
            F_ += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        for pts in holes:                                # under the openings, down to the bed
            (u0, y0), (u1, y1) = pts[0], pts[-1]
            o = len(V)
            V += [(u0, -3.0, sv * HW), (u1, -3.0, sv * HW), (u1, y1, sv * HW), (u0, y0, sv * HW)]
            F_ += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        m = Mesh(V, F_, (0.80, 0.79, 0.75))
        Vv = m.v
        n = np.cross(Vv[m.f[:, 1]] - Vv[m.f[:, 0]], Vv[m.f[:, 2]] - Vv[m.f[:, 0]])[:, 2].sum()
        if n * sv < 0:
            m.f = m.f[:, ::-1]
        m.c = m.c * (1 + rng.normal(0, 0.02, (len(V), 1)))
        loc.append(m)
    for pts in holes:                                    # the barrels of the arches
        V, F_ = [], []
        for k, (x, y) in enumerate(pts):
            V += [(x, y, -HW), (x, y, HW)]
            if k:
                o = 2 * k
                F_ += [(o - 2, o, o + 1), (o - 2, o + 1, o - 1)]
        mm = Mesh(V, F_, (0.70, 0.69, 0.66))
        loc.append(mm)
    V, F_ = [], []                                       # the deck
    for k, x in enumerate(us):
        V += [(x, deck(x), -HW), (x, deck(x), HW)]
        if k:
            o = 2 * k
            F_ += [(o - 2, o + 1, o), (o - 2, o - 1, o + 1)]
    loc.append(face_up(Mesh(V, F_, PAVE_L)))
    for x in (-HL, HL):
        loc.append(face_out(Mesh([(x, -3.0, -HW), (x, -3.0, HW), (x, deck(x), HW), (x, deck(x), -HW)], [(0, 1, 2), (0, 2, 3)], STONE), 0, 0))
    for sv in (-1, 1):                                   # balustrades: rail and posts (the lions on them are left out)
        v = sv * (HW - 0.2)
        rail = [(x, deck(x) + 0.85, v) for x in us]
        loc.append(tube(rail, 0.13, MARBLE, 4))
        loc.append(tube([(x, deck(x) + 0.25, v) for x in us], 0.13, MARBLE, 4))
        for x in np.arange(-HL + 0.5, HL - 0.4, 2.3):
            loc.append(B(x - 0.15, x + 0.15, deck(x), deck(x) + 1.25, v - 0.15, v + 0.15, MARBLE))
    # a stone apron where it lands on the island and on the east bank
    for x in (-HL, HL):
        sx = 1 if x > 0 else -1
        loc.append(B(min(x, x + sx * 6) - 0.01, max(x, x + sx * 6), -3.0, ISL + 0.3, -HW - 2.0, HW + 2.0, STONE))
    return [place(m, a, mx, mz) for m in loc]


def east_bank():
    out, bal = [], []
    S = [tuple(p) for p in D["east_bank"]][5:]                # the shore by the bridge's east end
    P = S + [(272.0, 1000.0), (298.0, 1026.0), (348.0, 1026.0), (348.0, 982.0)]
    if ring_area(P) < 0:
        P = P[::-1]
    out.append(extrude(P, -3.0, ISL - 0.2, STONE, top_c=GRASS))
    for p0, p1 in zip(S[:-1], S[1:]):
        bal += balustrade(p0, p1, ISL - 0.2, MARBLE, 1.0, 2.4)
    kp = D["b"]["43977788"]["P"]
    cx = float(np.mean([p[0] for p in kp])); cz = float(np.mean([p[1] for p in kp]))
    F = (max(p[0] for p in kp) - min(p[0] for p in kp) + max(p[1] for p in kp) - min(p[1] for p in kp)) / 2
    out += pavilion(cx, cz, ISL + 0.3, F, 8, True, GREY_T, H1=3.8)        # the Kuoru Pavilion
    return out, bal


# ── Trees ───────────────────────────────────────────────────────────────────
def cypress(x, y, z, h, r, seed):
    rr = np.random.default_rng(seed)
    y0 = h * 0.22
    k = rr.uniform(0.85, 1.15)
    prof = [(r * 0.55, y0), (r * k, y0 + (h - y0) * 0.3), (r * 0.8, y0 + (h - y0) * 0.65), (r * 0.35, y0 + (h - y0) * 0.9), (0.0, h)]
    crown = lathe(prof, sc(LEAF_C, 0.08), 6)
    face_out(crown)
    crown.v[:, 0] *= rr.uniform(0.85, 1.15)
    crown.R(0, rr.uniform(0, math.pi), 0)
    lx, lz = rr.normal(0, 0.06 * h, 2)
    crown.v[:, 0] += lx * (crown.v[:, 1] / h); crown.v[:, 2] += lz * (crown.v[:, 1] / h)
    trunk = cyl(0.4, 0.28, y0 + 0.6, BARK, 4, caps=False)
    return [crown.T(x, y, z), trunk.T(x, y, z)]


def pine(x, y, z, h, r, seed):
    """A Chinese pine: a leaning trunk and a flat, tiered umbrella crown."""
    rr = np.random.default_rng(seed)
    lx, lz = rr.normal(0, 0.08 * h, 2)
    top = (x + lx, y + h * 0.72, z + lz)
    out = [tube([(x, y - 0.3, z), (x + lx * 0.5, y + h * 0.4, z + lz * 0.5), top], 0.32, BARK, 4)]
    for k, (fy, fr) in enumerate(((0.62, 1.0), (0.82, 0.7))):
        c = sc(LEAF_P, 0.08)
        cr = r * fr * rr.uniform(0.85, 1.15)
        prof = [(0.0, -0.9), (cr * 0.75, -0.7), (cr, 0.0), (cr * 0.6, 0.7), (0.0, 0.95)]
        m = lathe(prof, c, 7)
        face_out(m)
        m.v[:, 0] *= rr.uniform(0.8, 1.2)
        m.R(0, rr.uniform(0, math.pi), 0)
        ox, oz = rr.normal(0, 0.15 * r, 2)
        out.append(m.T(x + lx * (0.7 + 0.3 * k) + ox, y + h * fy + 0.9 * k, z + lz * (0.7 + 0.3 * k) + oz))
    return out


def willow(x, y, z, h, r, seed):
    """A weeping willow of the lake shore: a short trunk and a drooping, rounded crown."""
    rr = np.random.default_rng(seed)
    prof = [(r * 0.45, h * 0.30), (r, h * 0.42), (r * 0.95, h * 0.72), (r * 0.55, h * 0.93), (0.0, h)]
    crown = lathe(prof, sc((0.40, 0.52, 0.24), 0.07), 7)
    face_out(crown)
    crown.v[:, 0] *= rr.uniform(0.85, 1.15)
    crown.R(0, rr.uniform(0, math.pi), 0)
    return [crown.T(x, y, z), cyl(0.35, 0.25, h * 0.5, BARK, 4, caps=False).T(x, y, z)]


def shore_willows():
    """The line of willows along the promenade between the corridor and the quay (as in the photos from the lake)."""
    out = []
    S = SHORE
    acc = 0.0
    for (x0, z0), (x1, z1) in zip(S[:-1], S[1:]):
        L = math.hypot(x1 - x0, z1 - z0)
        if L < 0.1:
            continue
        nx_, nz_ = -(z1 - z0) / L, (x1 - x0) / L
        u = (6.5 - acc) % 6.5
        while u < L:
            x, z = x0 + (x1 - x0) * u / L - nx_ * 5.5, z0 + (z1 - z0) * u / L - nz_ * 5.5
            u += 6.5
            if not (-345 < x < 410) or (-32 < x < 32):
                continue
            dc, _, _, _ = seg_dist(x, z, CORR)
            if float(dc) < 4.0:
                continue
            k = len(out)
            out += willow(x, PROM, z, rng.uniform(8.0, 11.0), rng.uniform(3.4, 4.4), 7000 + k)
        acc = (acc + L) % 6.5
    return out


def trees(boxes, max_y):
    out = shore_willows()
    cell = 9.0
    taken = {}
    keep_out = [(x0 - 3, x1 + 3, z0 - 3, z1 + 3) for x0, x1, z0, z1, _ in PADS]
    x0, x1, z0, z1 = TERR_TOP
    keep_out.append((x0 - 6, x1 + 6, z0 - 6, z1 + 8))
    keep_out.append((ZHH_C[0] - 24, ZHH_C[0] + 24, ZHH_C[1] - 14, ZHH_C[1] + 22))
    keep_out.append((-60, 60, 135, 200))
    keep_out += boxes
    cand = np.stack([rng.uniform(-430, XE, 9000), rng.uniform(-118, 250, 9000)], 1)
    inl = pip_arr(cand[:, 0], cand[:, 1], LAND)
    d, north = corridor_side(cand[:, 0], cand[:, 1])
    ds, _, _, _ = seg_dist(cand[:, 0], cand[:, 1], SHORE)
    hs = H(cand[:, 0], cand[:, 1])
    n = 0
    for (x, z), ok, dc, nn, dsh, h in zip(cand, inl, d, north, ds, hs):
        if not ok or dsh < 6 or (dc < 5.5) or (not nn and dc < 9):
            continue
        if any(a <= x <= b and c <= z <= e for a, b, c, e in keep_out):
            continue
        k = (int(x // cell), int(z // cell))
        if any((k[0] + i, k[1] + j) in taken and math.hypot(taken[(k[0] + i, k[1] + j)][0] - x, taken[(k[0] + i, k[1] + j)][1] - z) < cell
               for i in (-1, 0, 1) for j in (-1, 0, 1)):
            continue
        if rng.random() < 0.35:
            continue
        taken[k] = (x, z)
        hh = rng.uniform(9.0, 15.0)
        if rng.random() < 0.55:
            out += cypress(x, h - 0.3, z, hh, rng.uniform(2.4, 3.4), n)
        else:
            out += pine(x, h, z, hh, rng.uniform(3.2, 4.6), n)
        n += 1
        if n >= 760:
            break
    # Nanhu Island and the east bank
    P = [tuple(p) for p in D["island"]]
    hb = D["b"]["627822201"]["P"]
    hx0, hx1 = min(p[0] for p in hb) - 6, max(p[0] for p in hb) + 6
    hz0, hz1 = min(p[1] for p in hb) - 10, max(p[1] for p in hb) + 6
    bb = [(min(p[0] for p in b["P"]) - 3, max(p[0] for p in b["P"]) + 3, min(p[1] for p in b["P"]) - 3, max(p[1] for p in b["P"]) + 3)
          for b in D["b"].values()]
    m = 0
    for _ in range(600):
        x, z = rng.uniform(40, 166), rng.uniform(806, 924)
        if not pip(x, z, offset(P, -4.0)) or (hx0 < x < hx1 and hz0 < z < hz1):
            continue
        if any(a <= x <= b and c <= z <= e for a, b, c, e in bb):
            continue
        if any(math.hypot(x - px, z - pz) < 8 for px, pz in taken.get("isl", [])):
            continue
        taken.setdefault("isl", []).append((x, z))
        hh = rng.uniform(8.0, 13.0)
        out += (cypress(x, ISL - 0.3, z, hh, 2.6, 9000 + m) if rng.random() < 0.5 else pine(x, ISL, z, hh, 3.8, 9000 + m))
        m += 1
        if m >= 40:
            break
    return out, n + m


def convex_hull(P):
    P = sorted(set(map(tuple, P)))
    if len(P) < 3:
        return P
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def footprint():
    """The hill and the shore, with a leg over the water down to the island, the bridge and the east bank."""
    S = SHORE[::-1]
    out = [(-446.0, -128.0), (XE + 2.0, -128.0), (XE + 2.0, SHORE[-1][1] + 2.0)]
    for p in S:
        out.append(p)
        if abs(p[0] - 50.1) < 0.2 and abs(p[1] - 171.6) < 0.3:
            out += [(75.0, 200.0), (175.0, 800.0), (172.0, 905.0), (285.0, 963.0), (412.0, 948.0), (412.0, 1036.0),
                    (298.0, 1036.0), (268.0, 1002.0), (160.0, 936.0), (38.0, 930.0), (32.0, 850.0), (38.0, 800.0)]
    return [[round(x, 1), round(z, 1)] for x, z in out]


def main():
    out_dir = ROOT / "models" / "Q4132"
    out_dir.mkdir(parents=True, exist_ok=True)
    ground, ymax = hill()
    q, bal = quay()
    corr, cpav = long_corridor()
    crt, cwalls = courts()
    ter, cloister = terrace()
    fx = foxiang_ge()
    ax = axis_halls()
    zh = sea_of_wisdom()
    gb, boxes = generic_buildings()
    boat = marble_boat()
    isl, ibal = island()
    br = bridge()
    eb, ebal = east_bank()
    tr, ntrees = trees(boxes, ymax)
    parts = [("longevity_hill", merge(ground + crt + ter)), ("quay_piers", merge(q)), ("balustrades", merge(bal + ibal + ebal)),
             ("long_corridor", merge(corr + cpav)), ("foxiang_ge", merge(fx + cloister)), ("axis_halls", merge(ax + cwalls)),
             ("sea_of_wisdom", merge(zh)), ("halls_of_the_hill", merge(gb)), ("marble_boat", merge(boat)),
             ("nanhu_island", merge(isl + eb)), ("seventeen_arch_bridge", merge(br)), ("pines_cypresses", merge(tr))]
    for _, m, *_ in parts:
        compact(_drop_degenerate(m))
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.85)
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}; trees {ntrees}")
    for name, m, *_ in parts:
        print(f"  {name}: {m.tris:,}")
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = footprint()
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))



if __name__ == "__main__":
    main()
