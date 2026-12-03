"""
Changling — the tomb of the Yongle Emperor, Ming Tombs, Beijing (filed under the Ming Tombs, Q41135), built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the first and largest of the Thirteen Ming Tombs, the tomb of the Yongle Emperor (Zhu Di,
died 1424) and of Empress Xu; begun 1409, the underground palace finished 1413, the Hall of Eminent Favour
finished 1416. Public domain. The Wikidata item Q41135 covers the whole site of the Ming Tombs (articles in 9
languages); Changling's own item (Q11088234) has only a Chinese article, so the model is filed under Q41135 but
stands at Changling, ~5.5 km north-east of the point Wikidata gives for the whole site.

What is modelled (from the front, the south-south-west, to the back):
- A paved forecourt and the front gate of the tomb (the Gate of the Tomb, lingmen): a red brick gate with three
  arched passages and a single hip-and-gable roof of yellow glazed tiles, in the red front wall.
- The first courtyard, with the small stele pavilion (Jiajing period) on its east side.
- The Gate of Eminent Favour (Ling'en Gate): a hall of five bays on a single white marble base, single
  hip-and-gable yellow roof, in the cross wall.
- The second courtyard and the Hall of Eminent Favour (Ling'en Hall, ~66.6 × 29.3 m, nine by five bays, held up
  by 60 single-trunk nanmu columns): red walls and lattice doors, a double-eaved hip roof of yellow glazed tiles,
  on a three-tier white marble terrace with balustrades and a projecting moon terrace, flights of steps; the two
  sacrificial silk furnaces in front of it.
- The inner gate (a red brick gate with three arches), the third courtyard, the two-pillar Lingxing gate and the
  stone altar with its five offerings.
- The Soul Tower (Minglou): a square red tower with arched openings and a double-eaved hip-and-gable roof of
  yellow tiles on its square brick platform (fangcheng) with the arched entrance passage and crenellations.
- The Baocheng ("treasure city"): the round brick wall, ~320 × 290 m, with its parapet and crenellations, filled
  with the earth mound of the tomb (baoding), covered in pines and cypresses.
- The red courtyard walls with yellow tiled coping, the central stone walk, lawns and old trees in the courtyards.
- The roofs: the generic Chinese-roof builder of the Forbidden City model (model_sources/Q80290_forbidden_city.py,
  as copied into model_sources/Q125445_temple_of_heaven.py; copied below unchanged).
- Not modelled: interiors (the 60 nanmu columns stand inside the walls of the hall), ridge beasts, the statue and
  exhibits, the underground palace, the Sacred Way and its stone figures, the Great Red Gate and the great stele
  pavilion (several km to the south), the modern service buildings, the hills (left to the terrain; meta.json
  "surround" adds the forest).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap (© OpenStreetMap contributors, ODbL): the tomb area (way 42652958: the Baocheng and the
  courtyard walls), the buildings 1019345017 (Lingxing gate), 1019345021 (Soul Tower), 1019345023 (front gate),
  1019345024 (stele pavilion), 1019345025 (inner gate), 1019345026 (Ling'en Gate), 1019345027 (Ling'en Hall,
  its eaves) and the walks round the hall terrace (way 1019345015) and on the axis (1019345014, 1019345016), in
  the axes of heading 186.6° (the line through the gates and the Soul Tower; zh.wikipedia: the tomb faces
  "south, 9° to the west").
- Heights: the Ling'en Hall body 66.56 × 29.31 m (the usual figures); its eaves, skirt and ridge measured on a
  near-frontal Commons photo scaled by the OSM eave width (lower eaves 8.6 m, upper 15 m, ridge 25 m above the
  terrace, ±1 m); the terrace 3.1 m in three tiers. The Soul Tower platform (10.5 m) and the tower measured on a
  Commons photo scaled by people (±1.5 m). Estimates: walls 5 m (outer) and 4.5 m (cross walls), gates 11–14 m,
  the stele pavilion 11 m, the Baocheng wall top 10.5 m above the ground at the foot of the Soul Tower, the mound 5.5 m higher in
  its middle, the trees 9–17 m. The ground rises ~4.5 m from the front gate to the Soul Tower and ~8 m more to
  the back of the Baocheng (SRTM, tools/terrain.py).
Colours: yellow glazed tiles, vermilion walls and columns, blue-green painted bands, white marble, grey brick and
stone, dark green pines and cypresses.

Axes (docs/MODEL_SPEC.md): +Y up, the front (the south-south-west, heading 186.6°) faces +Z; +X points to 96.6°
(east). Origin on the axis in the middle of the Baocheng; y = 0 is the ground of the forecourt in front of the
front gate (meta.json "ground_at").

    python model_sources/Q41135_changling_ming_tombs.py   -> models/Q41135/model.glb (+ triangles and footprint in meta.json)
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

rng = np.random.default_rng(1424)
HEADING = 186.6

# ── Colours (as in Q80290) ───────────────────────────────────────────────────
YELLOW = (0.86, 0.64, 0.17)
YELLOW_D = (0.72, 0.50, 0.12)
GREEN_T = (0.27, 0.48, 0.34)         # green glazed tiles
GREY_T = (0.42, 0.43, 0.44)
RED = (0.66, 0.17, 0.12)             # vermilion walls and columns
RED_D = (0.44, 0.11, 0.08)           # lattice doors and windows
WALL_RED = (0.56, 0.20, 0.17)        # red walls
TEAL = (0.17, 0.37, 0.40)            # painted brackets and beams under the eaves
GABLE = (0.60, 0.16, 0.12)
MARBLE = (0.90, 0.89, 0.85)
MARBLE_D = (0.79, 0.78, 0.74)
STONE = (0.68, 0.67, 0.64)
BRICK = (0.52, 0.52, 0.51)
PAVE = (0.60, 0.59, 0.56)
PAVE_L = (0.76, 0.75, 0.71)
WATER = (0.29, 0.41, 0.42)
GOLD = (0.86, 0.68, 0.24)
DARK = (0.09, 0.07, 0.06)
FOUND = -2.5

# ── Helpers and the Chinese-roof builder, copied from model_sources/Q125445_temple_of_heaven.py (itself from Q80290) ──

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


def bearing_vec(b):
    """A compass bearing (degrees) -> unit vector in model x/z."""
    r = math.radians(float(b) - HEADING)
    return (-math.sin(r), math.cos(r))


def arch(cx, y0, w, h, facing, pos, c=DARK):
    """A dark arched opening (a tunnel through a gate platform) on a face: facing '+z', '-z', '+x', '-x' at pos."""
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



def flipped(m):
    m.f = m.f[:, ::-1]
    return m


def rev(prof, c, seg, cx=0.0, cz=0.0, y=0.0, mode="out"):
    """A body of revolution about (cx, cz): prof = [(r, y)], faces turned out (sides), up (roofs) or down."""
    m = lathe(prof, c, seg)
    if mode == "up":
        face_up(m)
    elif mode == "down":
        face_up(m); flipped(m)
    else:
        face_out(m)
    return m.T(cx, y, cz)



def brick_gate(P, base, rc, Hb=7.0, R=4.2, arches=3, body_c=WALL_RED):
    """A gate in a wall: a brick body with arched openings on both faces and a hip-and-gable roof of glazed tiles."""
    a = axis_of(P)
    cx, cz, L, D = lrect(P, a)
    if L < D:
        L, D, a = D, L, a + math.pi / 2
    D = max(D, 4.0)
    out = hall(cx, cz, a, L + 1.6, D + 1.6, base, base + Hb, base + Hb + R, "xieshan" if D >= 6 else "gable", rc,
               Lb=L, Db=D, plat=False, body_c=body_c, doors=False, detail=1)
    loc = []
    if arches == 3:
        sp = [(-L * 0.3, 0.8), (0.0, 1.0), (L * 0.3, 0.8)]
    else:
        sp = [(0.0, 1.0)]
    for u, k in sp:
        w = min(4.2, L * 0.18) * k
        for face in ("+z", "-z"):
            loc.append(arch(u, base, w, min(Hb - 1.6, w * 1.35 + 1.2), face, D / 2 if face == "+z" else -D / 2))
    out += [place(m, a, cx, cz) for m in loc]
    return out


# ── Changling: colours, levels and plan ──────────────────────────────────────
BRICK_W = (0.55, 0.53, 0.50)         # grey brick of the Baocheng and the platform of the Soul Tower
GRASS = (0.40, 0.43, 0.28)           # lawns and earth under the trees of the courtyards
EARTH = (0.27, 0.31, 0.19)           # the mound, under its pines
PINE_C = (0.15, 0.26, 0.14)
CYP_C = (0.19, 0.30, 0.18)
BARK = (0.36, 0.29, 0.22)

L0 = 0.0                             # forecourt in front of the front gate (y = 0, meta.json "ground_at")
L1 = 0.6                             # first courtyard
L2 = 1.8                             # second courtyard (the Ling'en Hall)
L3 = 3.8                             # third courtyard
LT = 4.6                             # foot of the Soul Tower platform
WT = 15.1                            # walkway on top of the Baocheng wall and of the platform
Z_FRONT, Z_X1, Z_X2 = 470.0, 408.0, 253.5     # front wall, cross wall at the Ling'en Gate, cross wall at the inner gate

# the walls of the courtyards, from the tomb outline (OSM way 42652958), model axes
W_WEST = [(-73.31, 477.16), (-72.67, 390.53), (-77.85, 139.01)]
W_EAST = [(65.7, 466.34), (65.8, 454.07), (70.63, 185.49), (72.94, 134.73), (73.92, 112.98)]
# the Baocheng, the same outline from the west junction round the north to the east junction
BAO = [(-77.85, 139.01), (-86.84, 136.28), (-104.01, 128.74), (-120.05, 118.37), (-134.42, 105.34), (-147.87, 89.22),
       (-154.28, 79.93), (-159.95, 70.17), (-164.84, 60.01), (-169.21, 48.67), (-172.62, 37.01), (-175.05, 25.1),
       (-176.46, 13.03), (-176.01, -10.75), (-172.78, -34.33), (-170.07, -46.19), (-162.54, -69.31), (-157.75, -80.5),
       (-153.57, -87.99), (-148.66, -95.03), (-143.05, -101.52), (-136.82, -107.41), (-124.49, -116.15), (-110.79, -122.52),
       (-84.87, -129.4), (-65.97, -133.04), (-46.89, -135.68), (-14.42, -137.87), (1.85, -137.89), (18.79, -136.13),
       (35.58, -133.31), (64.0, -126.04), (77.87, -121.25), (104.74, -109.49), (111.49, -103.87), (117.65, -97.61),
       (123.17, -90.78), (131.34, -77.2), (136.99, -62.39), (143.39, -34.6), (146.91, -6.3), (147.58, 8.78),
       (147.42, 23.88), (142.98, 41.38), (139.72, 49.82), (130.73, 66.53), (124.93, 74.64), (118.45, 82.18),
       (110.68, 89.84), (102.28, 96.8), (93.31, 103.0), (83.83, 108.4), (73.92, 112.98),
       (58.0, 121.5), (38.0, 128.0), (16.5, 133.0), (-16.5, 134.0), (-40.0, 137.0), (-60.0, 139.0)]
PLAT = (-15.5, 15.5, 130.5, 161.5)   # the platform (fangcheng) of the Soul Tower
TOWER_Z = 144.6                      # centre of the Soul Tower (OSM way 1019345021)
HALL_Z = 300.8                       # centre of the Ling'en Hall (OSM way 1019345027)
TERR = [(-42.6, 276.6), (44.0, 276.6), (44.0, 328.0), (29.25, 328.0), (29.25, 343.6), (-31.0, 343.6), (-31.0, 328.0),
        (-42.6, 328.0)]              # the lowest tier of the hall terrace (OSM way 1019345015)


def interp_x(line, z):
    zs = [p[1] for p in line]; xs = [p[0] for p in line]
    order = np.argsort(zs)
    return float(np.interp(z, np.asarray(zs)[order], np.asarray(xs)[order]))


def level(z):
    if z > Z_FRONT:
        return L0
    if z > Z_X1:
        return L1
    if z > Z_X2:
        return L2
    return L3


def ground_out(z):
    """The ground outside the Baocheng: from the foot of the Soul Tower up the slope to the back."""
    return LT + 8.0 * float(np.clip((115.0 - z) / 250.0, 0, 1))


def lift(ms, dy):
    for m in ms:
        m.v[:, 1] += dy
    return ms


def steps(x0, x1, z0, z1, a, b, down):
    """A flight of steps over the rectangle, from level a (on the 'down' side: '+z', '-z', '+x', '-x') up to level b."""
    dirv = {"+z": (0, 1), "-z": (0, -1), "+x": (1, 0), "-x": (-1, 0)}[down]
    return lift(wedge(rect(x0, x1, z0, z1), b - a, dirv, MARBLE_D), a)


def tree(x, y, z, h, r, c, seed, kind="pine"):
    """A pine (round, flat-topped crown on a bare trunk) or an old cypress (rounded cone), cheap: ~56 triangles."""
    rr = np.random.default_rng(seed)
    if kind == "pine":
        y0 = h * rr.uniform(0.35, 0.5)
        H = h - y0
        prof = [(r * 0.45, y0), (r * 1.0, y0 + H * 0.3), (r * 0.95, y0 + H * 0.62), (r * 0.55, y0 + H * 0.9), (0.0, h)]
    else:
        y0 = h * 0.2
        H = h - y0
        k = rr.uniform(0.85, 1.15)
        prof = [(r * 0.55, y0), (r * k, y0 + H * 0.3), (r * 0.8, y0 + H * 0.65), (r * 0.35, y0 + H * 0.9), (0.0, h)]
    col = tuple(np.clip(np.asarray(c) * rr.uniform(0.82, 1.18), 0, 1))
    crown = face_out(lathe(prof, col, 6))
    crown.v[:, 0] *= rr.uniform(0.8, 1.2)
    crown.R(0, rr.uniform(0, math.pi), 0)
    lx, lz = rr.normal(0, 0.05 * h, 2)
    crown.v[:, 0] += lx * (crown.v[:, 1] / h); crown.v[:, 2] += lz * (crown.v[:, 1] / h)
    trunk = cyl(0.35, 0.22, y0 + 0.6, BARK, 4, caps=False)
    return [crown.T(x, y, z), trunk.T(x, y - 0.5, z)]


# ── The courtyards: floors, walks, walls ─────────────────────────────────────
def court_poly(z0, z1):
    return [(interp_x(W_WEST, z1), z1), (interp_x(W_EAST, z1), z1), (interp_x(W_EAST, z0), z0), (interp_x(W_WEST, z0), z0)]


COURTS = [(Z_X1, Z_FRONT, L1), (Z_X2, Z_X1, L2), (110.0, Z_X2, L3)]


def floors():
    out = []
    for z0, z1, lv in COURTS:
        out.append(extrude(court_poly(z0, z1), lv - 4.5, lv, GRASS))
    out.append(extrude(rect(-46, 46, Z_FRONT - 1.0, 506.0), -3.0, L0, PAVE))                # the forecourt
    out.append(extrude(rect(-46, 46, 506.0, 520.0), -3.5, -0.6, PAVE))                     # its lower step to the road
    out += steps(-46, 46, 505.0, 507.5, -0.6, 0.0, "+z")
    # the stone walk on the axis and the paved squares, a few cm above the lawns
    walk = [(-3.0, 3.0, 472.0, 506.0, L0), (-3.0, 3.0, 418.5, 463.0, L1), (-3.0, 3.0, 351.0, 397.5, L2),
            (-3.0, 3.0, 256.7, 269.0, L2), (-3.0, 3.0, 162.0, 250.0, L3)]
    for x0, x1, z0, z1, lv in walk:
        out.append(cap(rect(x0, x1, z0, z1), lv + 0.06, PAVE_L))
    sq = [(-48, 48, 351.0, 372.0, L2), (-48, 48, 262.0, 276.6, L2), (-22, 22, 162.0, 205.0, L3), (-24, 24, 418.5, 428.0, L1),
          (-24, 24, 387.0, 397.5, L2), (-18, 18, 257.0, 262.0, L2), (-18, 18, 240.0, 250.0, L3), (-20, 20, 452.0, 463.0, L1)]
    for x0, x1, z0, z1, lv in sq:
        out.append(cap(rect(x0, x1, z0, z1), lv + 0.04, PAVE))
    out.append(cap(rect(-48, 48, 276.6, 351.0), L2 + 0.04, PAVE))                         # round the terrace
    return out


def red_wall(p0, p1, top, bot, th=1.6, plinth=1.0):
    """A red wall with yellow coping (pwall) on a low grey stone plinth a little wider than the coping."""
    (x0, z0), (x1, z1) = p0, p1
    Lw = math.hypot(x1 - x0, z1 - z0)
    a = math.atan2(z1 - z0, x1 - x0)
    w = th / 2 + 0.45
    pl = place(B(-Lw / 2 - 0.25, Lw / 2 + 0.25, bot, bot + 4.5 + plinth if bot + 4.5 + plinth < top - 1 else top - 1.5,
                 -w, w, STONE), a, (x0 + x1) / 2, (z0 + z1) / 2)
    return [pl] + pwall(p0, p1, top, th=th, c=WALL_RED, cop=YELLOW, y0=bot)


def court_walls():
    out = []
    # the side walls, piece by piece at the level of their courtyard
    for z0, z1, lv in COURTS:
        for line in (W_WEST, W_EAST):
            zz0 = z0 if line is W_EAST else max(z0, 139.0)
            out += red_wall((interp_x(line, z1), z1), (interp_x(line, zz0), zz0), lv + 5.0, lv - 4.5)
    xw, xe = interp_x(W_WEST, Z_FRONT), interp_x(W_EAST, Z_FRONT)
    out += red_wall((xw, Z_FRONT), (-14.2, Z_FRONT), L1 + 5.0, L0 - 4.5)
    out += red_wall((14.2, Z_FRONT), (xe, Z_FRONT), L1 + 5.0, L0 - 4.5)
    xw, xe = interp_x(W_WEST, Z_X1), interp_x(W_EAST, Z_X1)
    out += red_wall((xw, Z_X1), (-17.0, Z_X1), L2 + 4.5, L1 - 4.5, 1.3)
    out += red_wall((17.0, Z_X1), (xe, Z_X1), L2 + 4.5, L1 - 4.5, 1.3)
    xw, xe = interp_x(W_WEST, Z_X2), interp_x(W_EAST, Z_X2)
    out += red_wall((xw, Z_X2), (-14.5, Z_X2), L3 + 4.5, L2 - 4.5, 1.3)
    out += red_wall((14.5, Z_X2), (xe, Z_X2), L3 + 4.5, L2 - 4.5, 1.3)
    return out


# ── Gates and halls ──────────────────────────────────────────────────────────
def gates_and_halls():
    out = []
    # the front gate (OSM way 1019345023, 26 × 8.4 m) and the inner gate (way 1019345025, 27.8 × 6.4 m)
    out.append(B(-13.6, 13.6, -3.0, L1, Z_FRONT - 4.8, Z_FRONT + 4.8, BRICK))
    out += brick_gate(rect(-13.0, 13.0, Z_FRONT - 4.2, Z_FRONT + 4.2), L1, YELLOW, Hb=7.6, R=4.8)
    out.append(B(-14.4, 14.4, L2 - 3.0, L3, Z_X2 - 3.8, Z_X2 + 3.8, BRICK))
    out += brick_gate(rect(-13.9, 13.9, Z_X2 - 3.2, Z_X2 + 3.2), L3, YELLOW, Hb=6.8, R=4.4)
    # the Gate of Eminent Favour (way 1019345026: eaves 37.2 × 20.3 m), five bays, on a marble base
    gb = L2 + 1.5
    out += hall(0.0, Z_X1, 0.0, 37.2, 20.3, gb, gb + 6.4, gb + 13.2, "xieshan", plat=(35.0, 18.6), chiwen=True)
    out += steps(-6.5, 6.5, Z_X1 + 9.3, Z_X1 + 13.5, L1, gb, "+z")
    out += steps(-6.5, 6.5, Z_X1 - 13.5, Z_X1 - 9.3, L2, gb, "-z")
    # the small stele pavilion of the first courtyard (way 1019345024, 13.1 × 11.9 m)
    pb = L1 + 0.8
    out += hall(39.6, 449.0, 0.0, 13.1, 11.9, pb, pb + 5.6, pb + 10.2, "xieshan", Lb=8.6, Db=8.0, plat=(10.4, 9.8))
    for face, pos in (("+z", 449.0 + 4.0), ("-z", 449.0 - 4.0)):
        out.append(arch(39.6, pb, 2.6, 3.8, face, pos))
    # the two sacrificial silk furnaces in front of the hall (glazed, small)
    for sx in (-1, 1):
        out += hall(sx * 38.0, 357.0, 0.0, 4.6, 3.8, L2 + 0.6, L2 + 3.4, L2 + 5.2, "xieshan", Lb=3.4, Db=2.7,
                    plat=(4.2, 3.5), body_c=(0.30, 0.47, 0.33), doors=False)
    return out


def lingen_hall():
    """The Hall of Eminent Favour on its three-tier marble terrace."""
    out = []
    tops = [L2 + 1.05, L2 + 2.1, L2 + 3.15]
    rings = [TERR, offset(TERR, -2.4), offset(TERR, -4.8)]
    prev = L2 - 3.0
    for k, (R, top) in enumerate(zip(rings, tops)):
        out.append(extrude(R, prev if k == 0 else tops[k - 1] - 0.4, top, sc(MARBLE, 0.015), top_c=PAVE_L))
        for a, b, _ in ring_edges(R):
            out += balustrade(a, b, top, step=3.2)
    hf = tops[-1] + 0.35
    out.append(B(-35.3, 35.3, tops[-1] - 0.3, hf, HALL_Z - 16.3, HALL_Z + 16.3, MARBLE_D))
    # flights of steps: the middle one in front of the moon terrace, two on the main front, one behind
    out += steps(-6.0, 6.0, 343.6, 351.0, L2, tops[-1], "+z")
    for sx in (-1, 1):
        out += steps(sx * 36.8 - 2.6, sx * 36.8 + 2.6, 328.0, 335.0, L2, tops[-1], "+z")
    out += steps(-6.0, 6.0, 269.0, 276.6, L2, tops[-1], "-z")
    out += hall(0.0, HALL_Z, 0.0, 77.9, 39.6, hf, hf + 8.6, hf + 25.0, "wudian", Lb=66.56, Db=29.31, plat=False,
                double=(hf + 12.0, 60.5, 23.0, hf + 15.0, 71.5, 34.0), chiwen=True)
    return out


def lingxing_and_altar():
    """The two-pillar Lingxing gate (way 1019345017) and the stone altar with the five offerings."""
    out = []
    z = 227.5
    for sx in (-1, 1):
        out.append(B(sx * 2.7 - 0.45, sx * 2.7 + 0.45, L3 - 1.0, L3 + 7.0, z - 0.45, z + 0.45, MARBLE))
        out.append(B(sx * 2.7 - 0.8, sx * 2.7 + 0.8, L3 - 1.0, L3 + 1.1, z - 1.0, z + 1.0, MARBLE_D))
    out.append(B(-3.3, 3.3, L3 + 4.4, L3 + 5.0, z - 0.3, z + 0.3, MARBLE))
    out.append(B(-2.25, 2.25, L3 + 5.0, L3 + 5.9, z - 0.2, z + 0.2, RED))
    out.append(B(-3.3, 3.3, L3 + 5.9, L3 + 6.3, z - 0.3, z + 0.3, TEAL))
    out += [place(m, 0.0, 0.0, z) for m in roof(7.6, 2.6, L3 + 6.4, L3 + 7.7, "wudian", YELLOW, 0)]
    za = 190.0
    out.append(B(-4.6, 4.6, L3 - 1.0, L3 + 0.35, za - 1.6, za + 1.6, MARBLE_D))
    out.append(B(-4.3, 4.3, L3 + 0.35, L3 + 1.45, za - 1.3, za + 1.3, MARBLE))
    y = L3 + 1.45
    out.append(rev([(0.55, 0), (0.7, 0.35), (0.7, 0.9), (0.45, 1.15), (0.3, 1.3), (0.0, 1.45)], MARBLE, 8, 0.0, za, y))  # incense burner
    for sx in (-1, 1):
        out.append(rev([(0.35, 0), (0.25, 0.3), (0.12, 0.5), (0.12, 1.2), (0.25, 1.35), (0.0, 1.45)], MARBLE, 6, sx * 1.75, za, y))
        out.append(rev([(0.3, 0), (0.45, 0.4), (0.3, 0.8), (0.22, 0.95), (0.0, 1.05)], MARBLE, 6, sx * 3.3, za, y))
    return out


# ── The Soul Tower and the Baocheng ──────────────────────────────────────────
def merlons(p0, p1, y, c=BRICK_W, step=3.2, w=1.7, h=1.25, th=0.55):
    (x0, z0), (x1, z1) = p0, p1
    Lw = math.hypot(x1 - x0, z1 - z0)
    a = math.atan2(z1 - z0, x1 - x0)
    out = [B(-Lw / 2, Lw / 2, y, y + 0.7, -th / 2, th / 2, c)]
    n = max(1, int(Lw / step))
    for k in range(n):
        u = -Lw / 2 + (k + 0.5) * Lw / n
        out.append(B(u - w / 2, u + w / 2, y + 0.7, y + h, -th / 2, th / 2, c))
    return [place(m, a, (x0 + x1) / 2, (z0 + z1) / 2) for m in out]


def soul_tower():
    out = []
    x0, x1, z0, z1 = PLAT
    out.append(B(x0, x1, LT - 3.0, WT, z0, z1, BRICK_W))
    out.append(B(x0 - 0.35, x1 + 0.35, LT - 3.0, LT + 1.1, z0, z1 + 0.35, MARBLE_D))          # the stone base course
    out.append(arch(0.0, LT, 4.4, 6.0, "+z", z1))                                              # the entrance passage
    k = 0.3
    for p, q in (((x0 + k, z1 - k), (x1 - k, z1 - k)), ((x0 + k, z1 - k), (x0 + k, z0 + 6)), ((x1 - k, z1 - k), (x1 - k, z0 + 6))):
        out += merlons(p, q, WT)
    tb = WT + 0.6
    out += hall(0.0, TOWER_Z, 0.0, 21.5, 21.5, tb, tb + 7.0, tb + 16.0, "xieshan", Lb=15.6, Db=15.6, plat=(18.6, 18.6),
                double=(tb + 9.6, 13.6, 13.6, tb + 11.0, 19.0, 19.0), doors=False, chiwen=True)
    for face, pos in (("+z", TOWER_Z + 7.8), ("-z", TOWER_Z - 7.8)):
        out.append(arch(0.0, tb, 3.6, 4.6, face, pos))
    for face, pos in (("+x", 7.8), ("-x", -7.8)):
        out.append(arch(TOWER_Z, tb, 3.6, 4.6, face, pos))
    out.append(B(-1.6, 1.6, tb + 7.4, tb + 9.4, TOWER_Z + 6.85, TOWER_Z + 7.05, (0.14, 0.22, 0.45)))   # the name board
    return out


def _ray_radius(P, c, th):
    """Distance from c to the outline P along the direction th (0 = +z)."""
    d = np.array([math.sin(th), math.cos(th)])
    best = 1e9
    for i in range(len(P)):
        a = np.asarray(P[i - 1], float) - c; b = np.asarray(P[i], float) - c
        e = b - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-9:
            continue
        t = (a[0] * e[1] - a[1] * e[0]) / den
        s = (a[0] * d[1] - a[1] * d[0]) / den
        if t > 0 and -1e-9 <= s <= 1 + 1e-9:
            best = min(best, t)
    return best


def baocheng():
    """The round wall with its walkway, parapet and crenellations, and the wooded mound inside. -> (meshes, mound)"""
    out = []
    ring = [tuple(p) for p in BAO]
    inner = offset(ring, -4.5)
    # the outer face, its foot following the slope
    P = ring if ring_area(ring) > 0 else ring[::-1]
    Pf = offset(P, 0.9)                                                       # the foot, battered out 0.9 m
    V, F = [], []
    for i in range(len(P)):
        (xa, za), (xb, zb) = P[i], P[(i + 1) % len(P)]
        (fa, ga), (fb, gb) = Pf[i], Pf[(i + 1) % len(P)]
        o = len(V)
        V += [(fa, ground_out(ga) - 6.0, ga), (fb, ground_out(gb) - 6.0, gb), (xb, WT, zb), (xa, WT, za)]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    c0 = np.mean(np.asarray(ring), 0)
    out.append(face_out(Mesh(V, F, BRICK_W), c0[0], c0[1]))
    out.append(face_up(cap(ring, WT, PAVE, holes=[inner])))
    out.append(walls(inner, WT - 1.0, WT, BRICK_W, hole=True))
    for a, b, nrm in ring_edges(ring):
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if PLAT[0] - 1 < mid[0] < PLAT[1] + 1 and mid[1] > PLAT[2] - 6:
            continue                                                          # behind the tower platform
        nx, nz = nrm
        k = 0.3
        out += merlons((a[0] - nx * k, a[1] - nz * k), (b[0] - nx * k, b[1] - nz * k), WT)
    # the mound: a polar mesh round the centre of the wall, 5.5 m higher in the middle
    cx, cz = float(c0[0]), float(c0[1])
    na = 256
    ths = np.linspace(0, 2 * math.pi, na, endpoint=False)
    Rs = np.array([_ray_radius(inner, np.array([cx, cz]), t) for t in ths]) + 0.6
    Rf = lambda th: float(np.interp(th % (2 * math.pi), np.r_[ths, 2 * math.pi], np.r_[Rs, Rs[0]]))

    def mound_y(t, th):
        return WT - 0.9 + 5.5 * (1 - t ** 2) ** 1.2 + 0.6 * math.sin(3 * th + 1.0) * t * (1 - t) * 4

    # concentric rings ~4 m apart with ~4 m between their points, stitched together (small, even triangles)
    K = int(np.ceil(Rs.mean() / 4.0))
    V, F, rings = [], [], []
    for k in range(K + 1):
        t = k / K
        n = 1 if k == 0 else max(6, int(round(2 * math.pi * t * Rs.mean() / 4.0)))
        idx = []
        for i in range(n):
            th = 2 * math.pi * i / n
            R = Rf(th)
            idx.append(len(V))
            V.append((cx + t * R * math.sin(th), mound_y(t, th), cz + t * R * math.cos(th)))
        rings.append(idx)
    for A, Bn in zip(rings[:-1], rings[1:]):
        na_, nb_ = len(A), len(Bn)
        i = j = 0
        while i < na_ or j < nb_:
            if j >= nb_ or (i < na_ and (i + 1) / na_ < (j + 1) / nb_):
                F.append((A[i % na_], Bn[j % nb_], A[(i + 1) % na_])); i += 1
            else:
                F.append((A[i % na_], Bn[j % nb_], Bn[(j + 1) % nb_])); j += 1
    out.append(face_up(_drop_degenerate(Mesh(V, F, EARTH))))

    def mound_at(x, z):
        th = math.atan2(x - cx, z - cz) % (2 * math.pi)
        R = float(np.interp(th, np.r_[ths, 2 * math.pi], np.r_[Rs, Rs[0]]))
        t = math.hypot(x - cx, z - cz) / R
        return t, mound_y(min(t, 1.0), th)
    return out, mound_at


# ── Trees ────────────────────────────────────────────────────────────────────
def trees(mound_at):
    out = []
    n = 0
    sp = 10.5
    for x in np.arange(-185, 160, sp):
        for z in np.arange(-150, 145, sp):
            px, pz = x + rng.uniform(-3.5, 3.5), z + rng.uniform(-3.5, 3.5)
            t, y = mound_at(px, pz)
            if t > 0.97:
                continue
            h = rng.uniform(10, 16)
            out += tree(px, y, pz, h, rng.uniform(3.2, 4.6), PINE_C if rng.random() < 0.7 else CYP_C, int(rng.integers(1 << 30)),
                        "pine" if rng.random() < 0.7 else "cyp")
            n += 1
    keep_out = [(-9, 9, 110, 520), (-24, 24, 455, 486), (28, 52, 436, 462), (-26, 26, 392, 425), (-52, 52, 262, 373),
                (-21, 21, 240, 262), (-14, 14, 160, 240), (-20, 20, 128, 168), (-46, 46, 470, 520)]
    sp = 11.0
    for z0, z1, lv in COURTS:
        for x in np.arange(-80, 80, sp):
            for z in np.arange(z0 + 4, z1 - 4, sp):
                px, pz = x + rng.uniform(-3, 3), z + rng.uniform(-3, 3)
                if not (interp_x(W_WEST, pz) + 5 < px < interp_x(W_EAST, pz) - 5) or pz < 118:
                    continue
                if any(a <= px <= b and c <= pz <= d for a, b, c, d in keep_out):
                    continue
                if pz < 150 and abs(px) < 40:
                    continue
                if rng.random() < 0.18:
                    continue
                out += tree(px, lv, pz, rng.uniform(9, 15), rng.uniform(2.6, 4.0), CYP_C if rng.random() < 0.6 else PINE_C,
                            int(rng.integers(1 << 30)), "cyp" if rng.random() < 0.6 else "pine")
                n += 1
    return out, n


def main():
    out_dir = ROOT / "models" / "Q41135"
    out_dir.mkdir(parents=True, exist_ok=True)
    bao, mound_at = baocheng()
    tr, ntrees = trees(mound_at)
    parts = [("halls_gates", merge(lingen_hall() + gates_and_halls() + lingxing_and_altar())),
             ("soul_tower", merge(soul_tower())),
             ("baocheng", merge(bao)),
             ("walls", merge(court_walls())),
             ("courtyards", merge(floors())),
             ("trees", merge(tr))]
    for _, m in parts:
        compact(_drop_degenerate(m))
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.85)
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}; trees {ntrees}")
    for name, m in parts:
        print(f"  {name}: {m.tris:,}")
    fpr = BAO[:53] + [(73.92, 112.98), (interp_x(W_EAST, 134.73), 134.73), (interp_x(W_EAST, Z_FRONT), Z_FRONT),
                      (46.0, Z_FRONT), (46.0, 520.0), (-46.0, 520.0), (-46.0, Z_FRONT), (interp_x(W_WEST, Z_FRONT), Z_FRONT)]
    fpr = [p for i, p in enumerate(fpr) if i == 0 or p != fpr[i - 1]]
    fp = [[round(x, 1), round(z, 1)] for x, z in offset(fpr, 3.0)]
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = fp
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
