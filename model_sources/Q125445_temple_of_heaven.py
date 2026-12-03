"""
Temple of Heaven — Tiantan, Beijing (Q125445) — the sacred axis of the inner enclosure, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the imperial altar of the Ming and Qing dynasties, founded 1420 for the Yongle Emperor; the
Circular Mound and the Imperial Vault from 1530, rebuilt 1749–1752; the Hall of Prayer for Good Harvests,
burnt by lightning in 1889, rebuilt to the same design in 1890–1896. Public domain.

What is modelled:
- The Hall of Prayer for Good Harvests (Qinian Dian): round, Ø 32.72 m, 38 m high above its altar, red
  columns and lattice doors, three concave round roofs of deep blue glazed tiles with the painted bracket bands
  under the eaves, the gilded plaque and the gilded finial; on the three-tier white marble Altar of Prayer for
  Good Harvests (Ø 91 / 80 / 68 m, 5.6 m) with its balustrades and its eight flights of steps per tier.
- Its raised square courtyard (2.5 m) with its red walls, the Gate of Prayer, the East and West Annex Halls,
  the Hall of Imperial Zenith (Huangqian Dian) behind, all with blue tiles; the side gates and buildings with
  green tiles; the Long Corridor, the Divine Kitchens and the Slaughter Pavilions to the east.
- The Danbi (Vermilion Steps) Bridge, the raised walkway ~360 m long and ~29 m wide rising gently from the
  Chengzhen Gate (1 m) to the courtyard (2.5 m), with the stone Sacred Way in the middle and the Dressing Terrace.
- The Imperial Vault of Heaven (Huangqiong Yu): round, Ø 15.6 m, 19.02 m, single blue conical roof and gilded
  finial on a 2.4 m marble base; its two side halls; the round grey-brick Echo Wall (3.72 m) with blue coping
  and its glazed gate.
- The Circular Mound Altar (Yuanqiu): three open round terraces of grey stone with white marble balustrades
  (Ø 54.6 / 38.7 / 23 m, 5.17 m) and four flights of steps per terrace, the Heart of Heaven stone; its round inner
  and square outer low walls with blue coping and the eight sets of three marble lattice (lingxing) gates.
- The inner walls of the temple (round to the north, square to the south, "heaven round, earth square") and the
  cross wall between the two altars, red with green tiled coping, with their brick gates (North, East and West
  Heavenly Gates, Taiyuan, Zhaoheng, Guangli, Chengzhen gates, the Three Gates); the Fasting Palace (Zhaigong)
  with its walls, moat and halls, simply.
- ~1,300 old cypresses in the woods of the inner enclosure (denser along the axis, none on the paths).
- The roofs: the generic Chinese-roof builder of the Forbidden City model (model_sources/Q80290_forbidden_city.py,
  copied below unchanged: hip, hip-and-gable, gable, pyramidal; concave slopes, upturned corners) for the gates
  and halls; a round version of the same concave slope for the round halls.
- Not modelled: interiors, ridge beasts, the bronze vessels, lanterns and the sacrificial furnaces, the outer
  temple wall and the outer park, the Seven-Star Stones, the Divine Music Administration, the terrain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap (© OpenStreetMap contributors, ODbL): way 43921139 (the Hall; origin at its centroid),
  the altar walks (ways 371497094–371497096) and its steps (371497141–371497147, 479265539), the courtyard
  (way 29182907), its walls and halls (43921110–43921141, 371497104, 371497115), the Danbi Bridge (way 29182843),
  the Imperial Vault (43921121), the Echo Wall (43921113), the Circular Mound (237696578–237696580), its walls
  (237696577, 43922680, 43922681, 43922687, 43922688) and lingxing gates (727026433–727026439, 43922668–43922670,
  43922697), the inner walls and gates (43926817, 43918404–43918415, 43925092, 727021503, 436370584, 43925069,
  43925074, 31099465, 31099470, 43922684, 1259304560), the Fasting Palace (43925061–43925091, relation 313285)
  and the woods (1387280430–1387280438, 1387210805), in the axes of heading 177.85° (the sacred axis, from the
  centre of the Hall to the centre of the Circular Mound, is turned ~2.15° like the whole Beijing axis).
- Heights and sizes: zh.wikipedia 天坛: the Hall Ø 32.72 m and 38 m high, the Vault Ø 15.6 m and 19.02 m on a
  base of more than 2 m, the Echo Wall 3.72 m high and Ø 61.5 m, the Danbi Bridge 360 × 28 m and 2.5 m high;
  the Circular Mound terraces 9 / 15 / 21 zhang (the OSM outlines give Ø 23 / 38.7 / 54.6 m), the Altar of
  Prayer Ø 91 / 80 / 68 m and 5.6 m (the usual figures; the OSM walks on its terraces are at Ø 67 / 78 / 89 m).
  The levels of the three eaves and drums of the Hall (lower eaves at 7.1 m, middle 16.7 m, upper 24.1 m) and
  of the Vault are measured on Commons photos scaled by these diameters (±1 m). Estimates: the courtyard 2.5 m
  above the woods, walls 1.85–4.6 m, gates 10–12 m, the side halls 11–14 m, the Circular Mound terraces 1.7 m each.
Colours: deep blue glazed tiles, vermilion walls and columns, blue-green painted bands, white marble, grey stone
and brick, green tiles on the walls and service buildings.

Axes (docs/MODEL_SPEC.md): +Y up, the south faces +Z (heading 177.85°); +X points to 87.85° (east). Origin on
the ground at the centre of the Hall of Prayer for Good Harvests.

    python model_sources/Q125445_temple_of_heaven.py   -> models/Q125445/model.glb (+ triangles and footprint in meta.json)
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

rng = np.random.default_rng(1420)
HEADING = 177.85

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


# ── Helpers and the Chinese-roof builder, copied from model_sources/Q80290_forbidden_city.py ──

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


# ── Temple of Heaven: colours and levels ─────────────────────────────────────
BLUE_T = (0.13, 0.21, 0.42)          # deep blue glazed tiles (the Hall, the Vault, the Gate of Prayer, the side halls)
BRICK_G = (0.50, 0.50, 0.48)         # grey brick of the Echo Wall and the Danbi Bridge sides
PAVE_S = (0.63, 0.64, 0.60)          # the grey-green stone (aiye qing) of the Circular Mound
LEAF_C = (0.19, 0.30, 0.18)          # old cypresses
COURT = 2.5                          # the raised courtyard of the Altar of Prayer (the north end of the Danbi Bridge)
ALTAR = (COURT + 1.87, COURT + 3.73, COURT + 5.6)      # tops of the three tiers of the Altar of Prayer (5.6 m)
ALTAR_R = (45.5, 40.0, 34.2)                           # their radii (Ø 91 / 80 / 68 m)
MOUND_C = (0.2, 740.9)                                 # centre of the Circular Mound Altar
MOUND = (1.82, 3.50, 5.17)                             # tops of its three terraces (5.17 m)
MOUND_R = (27.3, 19.35, 11.5)                          # radii (Ø 54.6 / 38.7 / 23 m)
VAULT_C = (4.3, 567.5)                                 # the Imperial Vault of Heaven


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


def disk(r, y, c, seg, cx=0.0, cz=0.0):
    return rev([(0.0, 0.0), (r, 0.0)], c, seg, cx, cz, y, "up")


def polar(cx, cz, r, t):
    return cx + r * math.sin(t), cz + r * math.cos(t)


def arc_band(cx, cz, r_in, r_out, y0, y1, a0, a1, c, step=1.6):
    """A curved band (the rail of a round balustrade, a round wall) from angle a0 to a1 (0 = +z)."""
    n = max(2, int(abs(a1 - a0) * r_out / step))
    ts = np.linspace(a0, a1, n + 1)
    out = []
    for r, sgn in ((r_out, 1), (r_in, -1)):
        V, F = [], []
        for t in ts:
            x, z = polar(cx, cz, r, t)
            V += [(x, y0, z), (x, y1, z)]
        for k in range(n):
            a = 2 * k
            F += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
        m = face_out(Mesh(V, F, c), cx, cz)
        out.append(m if sgn > 0 else flipped(m))
    V, F = [], []
    for t in ts:
        pi_, po_ = polar(cx, cz, r_in, t), polar(cx, cz, r_out, t)
        V += [(pi_[0], y1, pi_[1]), (po_[0], y1, po_[1])]
    for k in range(n):
        a = 2 * k
        F += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    out.append(face_up(Mesh(V, F, c)))
    for t in (a0, a1):                                       # the ends
        p0, p1 = polar(cx, cz, r_in, t), polar(cx, cz, r_out, t)
        out.append(Mesh([(p0[0], y0, p0[1]), (p1[0], y0, p1[1]), (p1[0], y1, p1[1]), (p0[0], y1, p0[1])], [(0, 1, 2), (0, 2, 3)], c))
    return out


def gaps_to_arcs(gaps):
    """[(centre angle, half width)] -> the arcs between them [(a0, a1)] round the circle."""
    if not gaps:
        return [(0.0, 2 * math.pi)]
    g = sorted(((a % (2 * math.pi)), w) for a, w in gaps)
    arcs = []
    for i, (a, w) in enumerate(g):
        b, wb = g[(i + 1) % len(g)]
        if i == len(g) - 1:
            b += 2 * math.pi
        if b - wb > a + w + 0.01:
            arcs.append((a + w, b - wb))
    return arcs


def round_balustrade(cx, cz, R, y, gaps, h=1.05, post=2.1):
    out = []
    for a0, a1 in gaps_to_arcs(gaps):
        out += arc_band(cx, cz, R - 0.42, R - 0.12, y, y + h * 0.82, a0, a1, MARBLE)
        n = max(1, int((a1 - a0) * R / post))
        for k in range(n + 1):
            t = a0 + (a1 - a0) * k / n
            x, z = polar(cx, cz, R - 0.27, t)
            out.append(place(B(-0.2, 0.2, y, y + h * 1.15, -0.2, 0.2, MARBLE), -t, x, z))
    return out


def stair_angle(cx, cz, th, R, v):
    u = math.sqrt(max(R * R - v * v, 1.0))
    x = u * math.sin(th) + v * math.cos(th)
    z = u * math.cos(th) - v * math.sin(th)
    return math.atan2(x, z)


def flight(cx, cz, th, v, R, y_hi, y_lo, w, run, c=MARBLE, n=7):
    """A flight of steps going out from a round terrace of radius R at angle th (offset v sideways), from y_hi down to y_lo."""
    u0 = math.sqrt(max(R * R - v * v, 1.0)) - 0.8
    d = run / n
    dy = (y_hi - y_lo) / n
    loc = []
    for i in range(n):
        top = y_hi - i * dy - dy * 0.5 if i else y_hi
        loc.append(B(u0 + i * d, u0 + run + 0.6, y_lo - 0.4, top, -w / 2, w / 2, sc(c, 0.01)))
    for s in (-1, 1):                                        # the cheeks
        loc.append(B(u0, u0 + run + 0.6, y_lo - 0.4, y_lo + 0.5 * (y_hi - y_lo) + 0.3, s * w / 2 - (0.45 if s > 0 else 0), s * w / 2 + (0 if s > 0 else 0.45), c))
    out = []
    for m in loc:
        # local u along (sin th, cos th), v along (cos th, -sin th)
        x, z = m.v[:, 0].copy(), m.v[:, 2].copy()
        m.v[:, 0] = cx + x * math.sin(th) + z * math.cos(th)
        m.v[:, 2] = cz + x * math.cos(th) - z * math.sin(th)
        out.append(flipped(m))                            # the map is a mirror: turn the faces back
    return out


def round_altar(cx, cz, radii, tops, base, top_c, stairs, run=3.6, seg=72):
    """Three round white marble terraces with balustrades and their flights of steps. stairs = [(th, v, w)]."""
    out = []
    for k, (R, y) in enumerate(zip(radii, tops)):
        y_lo = base if k == 0 else tops[k - 1]
        out.append(rev([(R, FOUND if k == 0 else y_lo - 0.2), (R, y - 0.35)], MARBLE_D, seg, cx, cz))
        out.append(rev([(R + 0.12, y - 0.35), (R + 0.12, y)], MARBLE, seg, cx, cz))
        out.append(disk(R + 0.12, y, top_c, seg, cx, cz))
        gaps = []
        for th, v, w in stairs:
            gaps.append((stair_angle(cx, cz, th, R, v), (w / 2 + 0.5) / R))
            out += flight(cx, cz, th, v, R, y, y_lo, w, run)
        out += round_balustrade(cx, cz, R, y, gaps)
    return out


# ── The round halls ──────────────────────────────────────────────────────────
def round_roof(cx, cz, r_in, r_eave, y_eave, r_top, y_top, c, seg=40, K=6, drum_r=None):
    """A round, concave roof of glazed tiles from its eave (r_eave, y_eave) up to (r_top, y_top), with the painted
    bracket band under the eave and its soffit."""
    out = []
    prof = []
    for t in np.linspace(0, 1, K + 1):                   # t: 0 at the top .. 1 at the eave
        r = r_top + (r_eave - r_top) * t
        y = y_top - (y_top - y_eave) * drop(t) + 0.25 * t ** 8
        prof.append((r, y))
    out.append(rev(prof[::-1], c, seg, cx, cz, 0, "up"))
    out.append(rev([(r_eave, y_eave - 0.45), (r_eave, y_eave + 0.25)], (0.36, 0.13, 0.10), seg, cx, cz))   # the eave board
    ri = drum_r if drum_r is not None else r_in
    out.append(rev([(ri, y_eave - 0.45), (r_eave, y_eave - 0.45)], TEAL, seg, cx, cz, 0, "down"))
    return out


def drum(cx, cz, r, y0, y1, c, seg=32):
    return rev([(r, y0), (r, y1)], c, seg, cx, cz)


def round_body(cx, cz, r, y0, y1, seg=36, band=1.0):
    """Red columns and lattice doors of a round hall, the blue-green painted band at the top."""
    out = [drum(cx, cz, r, y0, y1 - band, RED, seg), drum(cx, cz, r, y1 - band, y1, TEAL, seg)]
    n = 12 if r > 10 else 8                               # lattice door panels between the columns
    for k in range(n):
        t = (k + 0.5) * 2 * math.pi / n
        x, z = polar(cx, cz, r + 0.06, t)
        w = 2 * r * math.sin(math.pi / n) * 0.62
        m = Mesh([(-w / 2, y0 + 0.4, 0), (w / 2, y0 + 0.4, 0), (w / 2, y1 - band - 0.4, 0), (-w / 2, y1 - band - 0.4, 0)],
                 [(0, 1, 2), (0, 2, 3)], RED_D)
        out.append(face_out(place(m, -t, x, z), cx, cz))
    for k in range(n):                                    # the columns
        t = k * 2 * math.pi / n
        x, z = polar(cx, cz, r + 0.25, t)
        out.append(cyl(0.42, 0.40, y1 - band - y0, RED, 6, caps=False).T(x, y0, z))
    return out


def finial(cx, cz, y, s=1.0):
    prof = [(0.95 * s, 0), (1.0 * s, 0.35 * s), (0.6 * s, 0.7 * s), (0.75 * s, 1.0 * s), (1.35 * s, 1.6 * s), (1.5 * s, 2.3 * s),
            (1.3 * s, 3.0 * s), (0.75 * s, 3.5 * s), (0.0, 3.75 * s)]
    return rev(prof, GOLD, 12, cx, cz, y)


def hall_of_prayer():
    """The Hall of Prayer for Good Harvests: Ø 32.72 m, 38 m high, triple eaves of blue tiles, gilded finial."""
    out = []
    h0 = ALTAR[2]
    out.append(rev([(15.2, h0 - 0.1), (15.2, h0 + 0.55)], MARBLE, 48))
    out.append(disk(15.2, h0 + 0.55, PAVE_L, 48))
    out += round_body(0, 0, 12.6, h0 + 0.55, h0 + 8.4, 40)
    out += round_roof(0, 0, 12.6, 16.36, h0 + 7.1, 11.15, h0 + 12.3, BLUE_T, 48)
    out.append(drum(0, 0, 11.15, h0 + 11.9, h0 + 13.6, RED, 40))
    out.append(drum(0, 0, 11.15, h0 + 13.6, h0 + 15.0, TEAL, 40))
    out += round_roof(0, 0, 11.15, 13.9, h0 + 16.7, 7.45, h0 + 20.4, BLUE_T, 44)
    out.append(drum(0, 0, 7.45, h0 + 20.0, h0 + 22.0, RED, 32))
    out.append(drum(0, 0, 7.45, h0 + 22.0, h0 + 23.5, TEAL, 32))
    out += round_roof(0, 0, 7.45, 10.3, h0 + 24.1, 0.9, h0 + 33.9, BLUE_T, 40, K=8)
    # the gilded plaque under the top eaves, on the south side
    out.append(B(-1.6, 1.6, h0 + 20.3, h0 + 23.4, 7.4, 7.75, GOLD))
    out.append(B(-1.2, 1.2, h0 + 20.6, h0 + 23.1, 7.75, 7.85, (0.12, 0.18, 0.45)))
    out.append(drum(0, 0, 0.9, h0 + 33.7, h0 + 34.3, BLUE_T, 10))
    out.append(finial(0, 0, h0 + 34.25, 1.0))
    return out


def altar_of_prayer():
    st = [(0.0, 0.0, 6.0), (math.radians(31), 0.0, 4.2), (math.radians(-31), 0.0, 4.2),
          (math.pi, 0.0, 6.0), (math.pi + math.radians(12), 0.0, 4.2), (math.pi - math.radians(12), 0.0, 4.2),
          (math.pi / 2, 0.0, 4.6), (-math.pi / 2, 0.0, 4.6)]
    out = round_altar(0, 0, ALTAR_R, ALTAR, COURT, PAVE_L, st, run=3.6, seg=80)
    out.append(B(-2.0, 2.0, COURT, ALTAR[0] - 0.1, ALTAR_R[0] - 0.5, ALTAR_R[0] + 3.9, MARBLE_D))   # carved ramp (south)
    return out


def imperial_vault():
    """The Imperial Vault of Heaven: Ø 15.6 m, 19.02 m, single blue conical roof on a 2.4 m marble base."""
    cx, cz = VAULT_C
    out = []
    y0 = 0.15
    yb = y0 + 2.4
    out.append(rev([(11.4, FOUND), (11.4, yb)], MARBLE_D, 48, cx, cz))
    out.append(disk(11.4, yb, PAVE_L, 48, cx, cz))
    gaps = [(0.0, 2.6 / 11.4)]
    out += round_balustrade(cx, cz, 11.4, yb, gaps)
    out += flight(cx, cz, 0.0, 0.0, 11.4, yb, y0, 4.4, 4.6, n=9)
    out += round_body(cx, cz, 7.8, yb, yb + 6.1, 32, band=1.2)
    out += round_roof(cx, cz, 7.8, 9.7, yb + 6.0, 0.6, yb + 14.2, BLUE_T, 40, K=7)
    out.append(drum(cx, cz, 0.6, yb + 14.0, yb + 14.5, BLUE_T, 8))
    out.append(finial(cx, cz, yb + 14.45, 0.55))
    out.append(B(cx - 1.1, cx + 1.1, yb + 4.3, yb + 6.0, cz + 7.75, cz + 8.0, GOLD))
    return out


def circular_mound():
    """The Circular Mound Altar: three open round terraces of white marble balustrades, grey stone floors."""
    cx, cz = MOUND_C
    st = [(0.0, 0.0, 4.6), (math.pi / 2, 0.0, 4.6), (math.pi, 0.0, 4.6), (-math.pi / 2, 0.0, 4.6)]
    out = round_altar(cx, cz, MOUND_R, MOUND, 0.1, PAVE_S, st, run=3.0, seg=72)
    out.append(disk(1.6, MOUND[2] + 0.02, (0.74, 0.74, 0.70), 12, cx, cz))       # the Heart of Heaven stone
    return out


# ── Lattice marble gates, brick gates with tiled roofs ───────────────────────
def lingxing(P, scale=1.0):
    """A set of three marble lingxing gates (two posts, lintels, cloud-topped posts) across the gate opening P."""
    a = axis_of(P)
    cx, cz, L, D = lrect(P, a)
    if L < D:
        L, D, a = D, L, a + math.pi / 2
    out = []
    for u, big in ((-L / 3, False), (0.0, True), (L / 3, False)):
        hw = (2.3 if big else 1.8) * scale
        H = (5.9 if big else 5.1) * scale
        loc = []
        for s in (-1, 1):
            loc.append(B(u + s * hw - 0.38, u + s * hw + 0.38, FOUND, H, -0.38, 0.38, MARBLE))
            loc.append(B(u + s * hw - 0.55, u + s * hw + 0.55, H, H + 0.35, -0.55, 0.55, MARBLE))       # cloud caps
            loc.append(B(u + s * hw - 0.6, u + s * hw + 0.6, FOUND, 0.9, -0.9, 0.9, MARBLE_D))           # bases
            loc.append(B(u + s * (hw + 0.38), u + s * (hw + 1.0), H - 1.6, H - 1.0, -0.15, 0.15, MARBLE))  # ears
        loc.append(B(u - hw, u + hw, H - 2.3, H - 1.75, -0.3, 0.3, MARBLE))
        loc.append(B(u - hw, u + hw, H - 1.25, H - 0.85, -0.3, 0.3, MARBLE))
        loc.append(B(u - hw * 0.5, u + hw * 0.5, H - 1.75, H - 1.25, -0.12, 0.12, MARBLE_D))
        out += [place(m, a, cx, cz) for m in loc]
    return out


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


# ── Walls ────────────────────────────────────────────────────────────────────
def clip_line(pts, gaps, step=0.5):
    """Cut a polyline where it runs through the gates: -> [(p0, p1)] pieces outside every gap polygon."""
    pieces = []
    for (x0, z0), (x1, z1) in zip(pts[:-1], pts[1:]):
        Lw = math.hypot(x1 - x0, z1 - z0)
        if Lw < 0.05:
            continue
        n = max(1, int(Lw / step))
        ins = []
        for k in range(n + 1):
            t = k / n
            x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
            ins.append(any(g[0] <= x <= g[1] and g[2] <= z <= g[3] and pip(x, z, g[4]) for g in gaps))
        k = 0
        while k <= n:
            if ins[k]:
                k += 1
                continue
            j = k
            while j + 1 <= n and not ins[j + 1]:
                j += 1
            if j > k:
                t0, t1 = k / n, j / n
                pieces.append(((x0 + (x1 - x0) * t0, z0 + (z1 - z0) * t0), (x0 + (x1 - x0) * t1, z0 + (z1 - z0) * t1)))
            k = j + 1
    return pieces


def wall_line(pts, gaps, h, th, c, cop, base=0.0, base_fn=None):
    out = []
    for p0, p1 in clip_line(pts, gaps):
        b = base_fn((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2) if base_fn else base
        out += pwall(p0, p1, b + h, th=th, c=c, cop=cop)
    return out


# ── The plan ─────────────────────────────────────────────────────────────────
INNER = ["43926817", "43918412", "43925092", "727021503", "43918413", "436370584", "43925074", "43918411", "31099465"]
CROSS = ["31099470", "43922684", "43918410"]
COURT_W = ["43921127", "43921128", "43921131", "43921132", "727027442", "727027444", "765524823", "765524824"]
SERVICE_W = ["43921130", "43921143", "43921144", "43922689", "43922690", "43922691", "43922702", "43922703"]
MOUND_W = ["237696577", "43922680", "43922681", "43922687", "43922688"]
FAST_W = ["43925077", "43925082", "43925083", "43925072", "43925070", "43925071", "43925088", "43925090",
          "727030667", "727030769", "727033094"]
WALL_GATES = {                       # gates in the walls: brick gates with a tiled roof
    "43918404": (GREEN_T, 7.2, 4.4, 3), "43918405": (GREEN_T, 7.2, 4.4, 3), "43918415": (GREEN_T, 7.2, 4.4, 3),
    "43925093": (GREEN_T, 7.2, 4.4, 3), "43918406": (GREEN_T, 7.2, 4.4, 3), "43925069": (GREEN_T, 7.2, 4.4, 3),
    "43921120": (GREEN_T, 7.0, 4.2, 3), "1259304560": (GREEN_T, 6.2, 3.6, 3), "43921136": (GREEN_T, 6.6, 4.0, 3),
    "43921141": (GREEN_T, 5.4, 2.6, 3), "43921123": (BLUE_T, 4.6, 2.2, 3),
    "43925061": (GREEN_T, 5.0, 3.0, 1), "43925080": (GREEN_T, 5.0, 3.0, 1), "43925084": (GREEN_T, 5.0, 3.0, 1),
    "43925085": (GREEN_T, 5.0, 3.0, 1)}
LINGXING = ["727026433", "727026437", "727026438", "727026439", "43922670", "43922668", "43922669", "43922697"]
GENERIC = {                          # historic buildings of the kitchens, slaughter pavilions and the Fasting Palace
    "31099286": GREEN_T, "43921142": GREEN_T, "43921145": GREEN_T, "43921146": GREEN_T, "43921134": GREEN_T,
    "43921129": GREEN_T, "43921147": GREEN_T,
    "43922692": GREEN_T, "43922693": GREEN_T, "43922699": GREEN_T, "43922700": GREEN_T, "43922701": GREEN_T,
    "43922705": GREEN_T, "43922671": GREEN_T, "43922672": GREEN_T, "43922673": GREEN_T, "43922674": GREEN_T,
    "43922675": GREEN_T,
    "43925089": GREEN_T, "43925087": GREEN_T, "43925086": GREEN_T, "43925062": GREEN_T, "43925064": GREEN_T,
    "43925065": GREEN_T, "43925066": GREEN_T, "43925067": GREEN_T, "43925068": GREEN_T, "43925073": GREEN_T,
    "43925078": GREEN_T, "43925079": GREEN_T, "43925063": GREEN_T, "43925091": GREEN_T}


def generic(ring, name, rc, rshape, base0=0.0):
    """A building known only by its outline: a hall on each rectangle of the plan (as in Q80290)."""
    a = axis_of(ring)
    cx, cz, L, D = lrect(ring, a)
    area = abs(ring_area(ring))
    if area / max(L * D, 1e-6) > 0.82 or len(ring) <= 6:
        rects = [(-L / 2, L / 2, -D / 2, D / 2, cx, cz)]
    else:
        rects = []
        for u0, u1, v0, v1 in decompose(ring, a):
            x, z = from_local((u0 + u1) / 2, (v0 + v1) / 2, a)
            rects.append((u0, u1, v0, v1, x, z))
        if not rects:
            rects = [(-L / 2, L / 2, -D / 2, D / 2, cx, cz)]
    out = []
    for u0, u1, v0, v1, x, z in rects:
        Lr, Dr = u1 - u0, v1 - v0
        d = min(Lr, Dr)
        if rshape == "gabled" or d < 7:
            kind = "gable"
        elif max(Lr, Dr) < 1.3 * d and d < 12:
            kind = "zanjian"
        else:
            kind = "xieshan" if d >= 9 else "gable"
        base = base0 + float(np.clip(0.3 + 0.045 * d, 0.35, 1.3))
        E = float(np.clip(2.6 + 0.2 * d, 3.0, 7.0))
        R = {"gable": 0.3, "xieshan": 0.33, "zanjian": 0.48, "wudian": 0.36}[kind] * d
        if "楼" in name:
            E += 4.0
        out += hall(x, z, a, Lr, Dr, base, base + E, base + E + R, kind, rc, plat=None, plat_c=STONE)
    return out


def courtyard_halls(Db):
    """The Gate of Prayer, the side halls and the Hall of Imperial Zenith, all with blue tiles; the side gates."""
    out = []
    def rect_of(i):
        P = Db[i]["P"]
        a = axis_of(P)
        return lrect(P, a) + (a,)
    cx, cz, L, D, a = rect_of("43921137")                     # Gate of Prayer for Good Harvests
    out += hall(cx, cz, a, L, D, COURT + 1.4, COURT + 1.4 + 6.4, COURT + 1.4 + 12.6, "xieshan", BLUE_T,
                plat=(L + 1.0, D + 4.0), chiwen=True)
    for i in ("43921111", "43921133"):                         # East and West Annex Halls
        cx, cz, L, D, a = rect_of(i)
        out += hall(cx, cz, a, L, D, COURT + 1.0, COURT + 1.0 + 5.4, COURT + 1.0 + 10.6, "xieshan", BLUE_T)
    cx, cz, L, D, a = rect_of("43921140")                     # Hall of Imperial Zenith (Huangqian Dian)
    out += hall(cx, cz, a, L, D, COURT + 1.7, COURT + 1.7 + 6.0, COURT + 1.7 + 12.2, "wudian", BLUE_T, chiwen=True)
    for i in ("371497104", "371497115"):                       # the side buildings of the Gate of Prayer
        cx, cz, L, D, a = rect_of(i)
        out += hall(cx, cz, a, L, D, COURT + 0.4, COURT + 0.4 + 4.0, COURT + 0.4 + 6.8, "gable", GREEN_T)
    for i in ("43921110", "43921126"):                         # East and West gates of the courtyard
        cx, cz, L, D, a = rect_of(i)
        out += hall(cx, cz, a, L, D, COURT + 0.6, COURT + 0.6 + 4.8, COURT + 0.6 + 8.6, "xieshan", GREEN_T)
    for i in ("43921117", "43921122"):                         # the side halls of the Imperial Vault
        cx, cz, L, D, a = rect_of(i)
        out += hall(cx, cz, a, L, D, 1.15, 1.15 + 3.9, 1.15 + 7.0, "xieshan", BLUE_T)
    return out


def sloped_cap(P, yfn, c, z_lo=None):
    """A paved surface over the outline P whose height follows yfn(x, z) (the Danbi Bridge, the ramps)."""
    pts, tris = triangulate([tuple(p) for p in P])
    ys = np.array([yfn(x, z) for x, z in pts])
    top = face_up(Mesh(np.stack([pts[:, 0], ys, pts[:, 1]], 1), tris[:, ::-1], c))
    return top


def sloped_sides(P, yfn, c):
    V, F = [], []
    Q = [tuple(p) for p in P]
    if Q[0] == Q[-1]:
        Q = Q[:-1]
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        o = len(V)
        V += [(a[0], FOUND, a[1]), (b[0], FOUND, b[1]), (b[0], yfn(*b), b[1]), (a[0], yfn(*a), a[1])]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    cx, cz = np.mean(Q, 0)
    return face_out(Mesh(V, F, c), cx, cz)


def danbi_y(x, z):
    """The Danbi Bridge rises gently from 1.0 m at the Chengzhen Gate (z ≈ 497) to the courtyard (2.5 m, z ≈ 138)."""
    t = float(np.clip((z - 138.0) / (497.0 - 138.0), 0, 1))
    return COURT + (1.0 - COURT) * t


def ground_works(D):
    out = []
    A = D["areas"]
    # the raised courtyard of the Altar of Prayer and the court of the Hall of Imperial Zenith
    for i in ("29182907", "727027443"):
        out.append(extrude(A[i], FOUND, COURT, BRICK_G, top_c=PAVE))
    # the Danbi Bridge: brick sides, brick paving with the stone Sacred Way in the middle
    P = A["29182843"]
    out.append(sloped_sides(P, danbi_y, BRICK_G))
    out.append(sloped_cap(P, danbi_y, PAVE))
    for x0, x1, c in ((-1.0, 5.2, PAVE_L), (-8.6, -4.0, (0.68, 0.67, 0.63)), (8.4, 13.0, (0.68, 0.67, 0.63))):
        out.append(sloped_cap(rect(x0, x1, 138.5, 496.5), lambda x, z: danbi_y(x, z) + 0.04, c))
    for s, x in ((-1, -12.3), (1, 16.8)):                     # low kerbs along the edges
        pts = [(x, 138.2), (x, 496.8)]
        V = []
        for z in np.linspace(138.2, 496.8, 13):
            V.append((x - 0.3, danbi_y(x, z), z)); V.append((x + 0.3, danbi_y(x, z) + 0.45, z))
        Fv = []
        for k in range(12):
            a = 2 * k
            Fv += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
        out.append(face_up(Mesh(V, Fv, MARBLE_D)))
    # the Dressing Terrace beside the bridge
    out.append(extrude(A["43921119"], FOUND, danbi_y(0, 230) + 0.4, MARBLE_D, top_c=PAVE_L))
    # the walk from the Chengzhen Gate down to the Echo Wall, and on to the Circular Mound
    ramp = lambda x, z: float(np.clip(1.0 - (z - 503.0) / 49.0 * 0.85, 0.15, 1.0))
    out.append(sloped_sides(A["43921124"], ramp, BRICK_G))
    out.append(sloped_cap(A["43921124"], ramp, PAVE_L))
    out.append(cap(A["43922698"], 0.12, PAVE))
    # the steps down from the east and west gates of the courtyard
    for x0, x1, xa in ((-108.0, -84.0, -84.0), (88.0, 107.0, 88.0)):
        dv = (1, 0) if xa == x0 else (-1, 0)
        m = wedge(rect(x0, x1, 30.5, 39.5), COURT, dv, BRICK_G)
        out += m
    # paving inside the Echo Wall and inside the square wall of the Circular Mound
    out.append(cap(D["walls"]["43921113"][:-1], 0.14, PAVE))
    sq = [(-80.5, 657.2), (86.3, 657.4), (85.9, 825.0), (-80.4, 825.0)]
    out.append(cap(sq, 0.09, PAVE))
    # the moat round the Fasting Palace (relation 313285): water between stone kerbs
    return out


def moat(D):
    out, wat = [], []
    o, i = D["areas"]["moat_o"], D["areas"]["moat_i"]
    wat.append(cap(o, 0.12, WATER, holes=[i]))
    for R in (o, i):
        out.append(walls(R, FOUND, 0.45, STONE, hole=(R is o)))
    return out, wat


# ── Trees ────────────────────────────────────────────────────────────────────
def cypress(x, z, h, r, c, seed):
    """An old cypress: a short leaning trunk and an irregular, rounded-conical dark crown."""
    rr = np.random.default_rng(seed)
    y0 = h * 0.22
    k = rr.uniform(0.85, 1.15)
    prof = [(r * 0.55, y0), (r * k, y0 + (h - y0) * 0.3), (r * 0.8, y0 + (h - y0) * 0.65), (r * 0.35, y0 + (h - y0) * 0.9), (0.0, h)]
    crown = lathe(prof, c, 6)
    face_out(crown)
    crown.v[:, 0] *= rr.uniform(0.85, 1.15)
    crown.R(0, rr.uniform(0, math.pi), 0)
    lx, lz = rr.normal(0, 0.06 * h, 2)
    crown.v[:, 0] += lx * (crown.v[:, 1] / h); crown.v[:, 2] += lz * (crown.v[:, 1] / h)
    trunk = cyl(0.45, 0.3, y0 + 0.6, (0.33, 0.27, 0.21), 4, caps=False)
    return [crown.T(x, 0, z), trunk.T(x, 0, z)]


def seg_dist(px, pz, S):
    """Distance from the points (px, pz) to the segments S (n, 4)."""
    ax, az, bx, bz = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    dx, dz = bx - ax, bz - az
    L2 = np.maximum(dx * dx + dz * dz, 1e-9)
    t = np.clip(((px - ax) * dx + (pz - az) * dz) / L2, 0, 1)
    return np.min(np.hypot(px - (ax + t * dx), pz - (az + t * dz)))


def trees(D, keep_out, inner_ring):
    segs = []
    for L in D["paths"] + [D["walls"][w] for w in D["walls"]]:
        for p, q in zip(L[:-1], L[1:]):
            segs.append((p[0], p[1], q[0], q[1]))
    S = np.array(segs, float)
    forests = [np.array(F, float) for F in D["forest"]]
    fb = [bbox(F) for F in forests]
    out = []
    n = 0
    target = 1300
    tries = 0
    pts = [tuple(p) for p in D["trees"]]
    while n < target and tries < 60000:
        tries += 1
        x, z = rng.uniform(-640, 415), rng.uniform(-235, 1005)
        near = abs(x - 2) < 170 or abs(z - 741) < 120 and abs(x) < 220
        if rng.random() > (0.95 if near else 0.22):
            continue
        if not pip(x, z, inner_ring):
            continue
        if not any(b[0] <= x <= b[1] and b[2] <= z <= b[3] and pip(x, z, F) for b, F in zip(fb, forests)):
            continue
        if any(g[0] - 5 <= x <= g[1] + 5 and g[2] - 5 <= z <= g[3] + 5 for g in keep_out):
            continue
        if seg_dist(x, z, S) < 4.5:
            continue
        if any(math.hypot(x - a, z - b) < 6.5 for a, b in pts[-60:]):
            continue
        pts.append((x, z))
        n += 1
    for k, (x, z) in enumerate(pts):
        h = rng.uniform(11, 18)
        out += cypress(x, z, h, h * rng.uniform(0.25, 0.34), sc(LEAF_C, 0.08), 1420 + k)
    return out, len(pts)


def chain(lines):
    """Join polylines end to end into one ring (each turned as needed)."""
    ring = [tuple(p) for p in lines[0]]
    rest = [[tuple(p) for p in L] for L in lines[1:]]
    while rest:
        e = ring[-1]
        best = min(range(len(rest)), key=lambda i: min(math.dist(e, rest[i][0]), math.dist(e, rest[i][-1])))
        L = rest.pop(best)
        if math.dist(e, L[-1]) < math.dist(e, L[0]):
            L = L[::-1]
        ring += L
    out = []
    for p in ring:
        if not out or math.dist(out[-1], p) > 0.5:
            out.append(p)
    return out


def main():
    D = json.loads(_DATA)
    out_dir = ROOT / "models" / "Q125445"
    out_dir.mkdir(parents=True, exist_ok=True)
    W, Bd = D["walls"], D["b"]
    gate_ids = [i for i, b in Bd.items() if b["k"] == "gate"]
    gaps = []
    for i in gate_ids:
        P = offset(Bd[i]["P"][:-1] if Bd[i]["P"][0] == Bd[i]["P"][-1] else Bd[i]["P"], 0.6)
        gaps.append(bbox(P) + (P,))
    court = D["areas"]["29182907"]
    court_fn = lambda x, z: COURT if pip(x, z, offset(court, 2.5)) else 0.0

    sacred = altar_of_prayer() + hall_of_prayer() + imperial_vault() + circular_mound()
    halls = courtyard_halls(Bd)
    for i, (rc, Hb, R, n) in WALL_GATES.items():
        P = Bd[i]["P"]
        base = COURT if i in ("43921136", "43921141") else (1.0 if i == "43921120" else (0.15 if i == "43921123" else 0.0))
        halls += brick_gate(P, base, rc, Hb, R, n, body_c=(BRICK_G if i == "43921123" else WALL_RED))
    marble = []
    for i in LINGXING:
        marble += lingxing(Bd[i]["P"], 1.0 if i.startswith("7270") else 1.1)
    for i, rc in GENERIC.items():
        b = Bd[i]
        halls += generic(b["P"], b["n"], rc, b["rs"], 0.0)

    wl = []
    for i in INNER + CROSS:
        wl += wall_line(W[i], gaps, 4.2, 2.0, WALL_RED, GREEN_T)
    for i in COURT_W:
        wl += wall_line(W[i], gaps, 3.6, 1.1, WALL_RED, GREEN_T, base_fn=court_fn)
    for i in SERVICE_W:
        wl += wall_line(W[i], gaps, 3.2, 0.9, WALL_RED, GREEN_T)
    for i in FAST_W:
        wl += wall_line(W[i], gaps, 4.6 if i == "43925077" else 3.8, 1.2, WALL_RED, GREEN_T)
    wl += wall_line(W["43921113"], gaps, 3.72, 0.9, BRICK_G, BLUE_T)                         # the Echo Wall
    for i in ("727026553", "727026554"):
        wl += wall_line(W[i], gaps, 2.6, 0.8, WALL_RED, BLUE_T)
    lx_gaps = []
    for i in LINGXING:
        P = offset(Bd[i]["P"], 1.2)
        lx_gaps.append(bbox(P) + (P,))
    for i in MOUND_W:
        wl += wall_line(W[i], lx_gaps, 1.85, 0.8, WALL_RED, BLUE_T)

    grd = ground_works(D)
    mo, wat = moat(D)
    grd += mo

    inner_ring = chain([W[i] for i in INNER])
    keep = []
    for P in [b["P"] for b in Bd.values()] + [D["areas"][k] for k in ("29182907", "727027443", "29182843", "43921124", "43922698", "moat_o")] \
            + [W["43921113"], W["237696577"], [(-80.5, 657.2), (86.3, 657.4), (85.9, 825.0), (-80.4, 825.0)], W["43925077"],
               rect(-120, 115, 20, 50), [(-90, -100), (90, -100), (90, 145), (-90, 145)]]:
        keep.append(bbox(P))
    tr, ntrees = trees(D, keep, inner_ring)

    parts = [("hall_altars_vault", merge(sacred)), ("gates_halls", merge(halls)), ("lingxing_gates", merge(marble)),
             ("walls", merge(wl)), ("courts_bridge", merge(grd)), ("cypresses", merge(tr)),
             ("water", merge(wat), {"material": "water"})]
    for _, m, *_ in parts:
        compact(_drop_degenerate(m))
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.85, materials={"water": {"metallic": 0.3, "roughness": 0.15}})
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}; cypresses {ntrees}")
    for name, m, *_ in parts:
        print(f"  {name}: {m.tris:,}")
    fp = [[round(x, 1), round(z, 1)] for x, z in offset(inner_ring, 3.0)]
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = fp
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))



_DATA = r"""{"walls":{"31099465":[[-14.0,-232.0],[-266.1,-234.1],[-308.1,-232.4],[-350.1,-225.7],[-388.8,-217.1],[-423.2,-206.9],[-477.7,-182.8],[-519.1,-152.8],[-547.6,-122.8],[-575.6,-82.7],[-601.6,-38.3],[-619.9,8.8],[-630.1,48.3],[-636.9,98.4],[-634.7,238.1]],"31099470":[[-632.5,591.6],[-626.4,591.7],[-349.0,590.7]],"43918410":[[406.9,588.1],[400.2,588.2],[108.9,589.0],[101.4,587.0],[97.1,582.5],[93.0,575.6],[86.2,561.9],[75.8,540.3],[67.3,529.5],[57.7,518.8],[51.0,513.6],[42.3,508.1],[30.4,503.9],[16.9,501.9],[14.8,501.9]],"43918412":[[405.8,237.9],[407.7,161.3],[407.2,123.5],[403.4,80.6],[395.6,36.3],[385.2,7.7],[385.2,7.6]],"43918413":[[15.3,1004.1],[19.6,1004.1],[397.6,1002.5],[413.3,1002.5],[413.2,964.5]],"43921113":[[-7.5,619.5],[-14.9,616.2],[-22.6,609.8],[-28.3,601.2],[-31.1,590.7],[-30.3,579.1],[-27.4,571.4],[-22.7,564.7],[-17.8,560.2],[-12.2,556.8],[-4.7,554.2],[3.1,553.4],[11.2,554.5],[18.7,557.4],[26.6,563.2],[32.9,571.8],[36.2,581.8],[36.5,590.0],[34.9,597.9],[29.5,608.0],[23.8,613.8],[16.9,618.0],[12.2,619.8]],"43921127":[[-12.4,133.2],[-80.8,133.2],[-80.9,104.0],[-80.9,76.3],[-80.9,44.0]],"43921128":[[-80.8,25.8],[-80.8,-56.8],[-16.4,-56.8],[-6.0,-56.8]],"43921130":[[282.7,-65.5],[282.7,-91.8],[319.9,-91.8],[320.1,-47.0],[290.9,-47.0]],"43921131":[[9.5,-56.8],[19.8,-56.8],[81.9,-56.8],[81.9,26.0]],"43921132":[[82.2,43.6],[82.3,133.3],[16.7,133.3]],"43921143":[[119.6,-24.4],[119.6,-20.2],[136.7,-20.2]],"43921144":[[187.0,-20.3],[186.9,-74.4],[119.2,-74.4],[119.2,-54.5]],"43922680":[[-80.1,749.3],[-80.2,824.9],[-10.1,825.0],[-5.2,825.0]],"43922681":[[12.4,824.9],[18.2,824.9],[85.5,825.0],[85.7,750.8]],"43922684":[[-324.6,590.7],[-117.2,589.7],[-107.8,589.8],[-100.2,586.9],[-94.6,583.2],[-90.2,577.4],[-86.5,566.3],[-82.1,551.6],[-75.9,540.5],[-68.9,531.2],[-55.6,519.3],[-43.3,511.0],[-29.7,505.7],[-12.2,502.7],[-8.3,502.6]],"43922687":[[-7.4,657.2],[-15.3,657.2],[-80.6,657.1],[-80.7,731.8]],"43922688":[[86.2,733.3],[86.3,657.5],[17.1,657.4],[10.3,657.4]],"43922689":[[139.1,716.0],[118.5,715.9],[119.0,659.0],[184.6,659.6],[206.7,659.9],[241.9,660.2],[241.4,702.1],[226.5,701.9]],"43922690":[[184.6,659.6],[183.9,717.4]],"43922691":[[206.7,659.9],[206.9,701.9]],"43922702":[[187.4,717.4],[183.9,717.4],[145.5,717.0]],"43922703":[[221.7,702.1],[206.9,701.9],[206.7,717.8],[192.9,717.6]],"43925082":[[-436.8,408.8],[-442.4,408.8],[-442.7,333.8],[-505.7,334.0],[-505.7,330.1],[-437.1,329.9],[-436.8,408.8]],"43925083":[[-504.4,500.3],[-504.4,494.8],[-441.2,494.6],[-441.4,422.4],[-436.7,422.4],[-436.4,500.1],[-504.4,500.3]],"43925092":[[406.9,588.1],[405.7,455.1],[405.8,366.3],[405.4,261.0]],"43926817":[[385.2,7.7],[384.3,5.3],[381.9,-0.8],[378.9,-7.9],[377.7,-11.2],[377.2,-12.6],[370.9,-27.4],[351.1,-67.0],[329.7,-100.3],[305.4,-130.5],[280.5,-153.5],[248.9,-178.0],[218.3,-195.2],[190.1,-206.3],[155.3,-217.2],[117.8,-225.4],[9.5,-231.8]],"237696577":[[-18.2,692.8],[-27.9,697.7],[-36.3,704.6],[-43.1,713.0],[-48.0,722.6],[-50.9,733.1],[-51.4,738.3],[-51.5,743.5],[-51.0,748.7],[-48.3,759.3],[-43.4,769.1],[-36.6,777.8],[-28.1,784.8],[-18.4,789.8],[-6.1,792.4],[0.0,793.1],[6.2,793.0],[12.1,792.3],[20.6,789.6],[29.9,784.7],[38.1,777.9],[44.7,769.7],[49.6,760.3],[52.4,750.1],[53.0,744.9],[53.1,739.6],[52.7,734.4],[49.4,721.9],[43.0,710.5],[34.1,701.1],[23.1,694.1],[10.7,690.1],[4.6,689.5],[-1.7,689.4],[-7.7,689.9],[-18.2,692.8]],"727021503":[[406.9,588.1],[413.1,940.2]],"727026553":[[-14.9,616.2],[-14.9,617.6],[-15.3,635.2],[-15.3,657.2]],"727026554":[[16.9,618.0],[17.1,657.4]],"727027442":[[19.8,-70.3],[19.8,-56.8]],"727027444":[[-16.4,-56.8],[-16.4,-61.5],[-16.4,-71.9],[-13.9,-71.9]],"765524823":[[-111.5,133.4],[-111.5,140.2],[-111.6,144.6],[-45.3,144.2]],"765524824":[[-80.8,133.2],[-88.1,133.6],[-111.5,133.4],[-111.9,75.8],[-84.5,76.2],[-80.9,76.3]],"43918411":[[-634.6,260.0],[-634.4,306.7],[-633.6,474.1],[-632.9,547.0],[-632.5,591.6],[-631.3,941.4]],"43925070":[[-497.2,367.0],[-486.1,366.9],[-485.5,409.2]],"43925071":[[-485.5,425.0],[-485.8,462.9],[-496.6,462.8]],"43925072":[[-505.8,462.8],[-537.9,462.8],[-606.5,462.7],[-606.5,442.4],[-606.4,387.0],[-606.4,377.0],[-606.4,366.6],[-570.1,366.7],[-539.2,366.7],[-506.3,366.8]],"43925074":[[-631.3,941.4],[-631.7,967.5],[-631.5,1008.8]],"43925077":[[-516.1,500.4],[-516.1,494.7],[-608.0,495.0],[-608.6,335.1],[-516.8,334.7],[-516.8,330.1],[-614.6,330.5],[-614.0,500.7],[-516.1,500.4]],"43925088":[[-539.2,366.7],[-538.8,376.6],[-538.3,390.0]],"43925090":[[-538.2,438.3],[-538.2,441.6],[-538.1,451.8],[-537.9,462.8]],"436370584":[[-600.4,1008.8],[-11.2,1004.2],[-6.2,1004.2]],"727030667":[[-606.5,442.4],[-577.0,442.1],[-538.2,441.6]],"727030769":[[-606.4,387.0],[-585.1,386.6],[-577.2,386.5],[-569.8,386.4],[-569.9,376.6],[-570.1,366.7]],"727033094":[[-585.0,405.6],[-585.1,386.6]]},"b":{"31099286":{"n":"长廊","k":"roof","rc":"gray","rs":"gabled","hist":0,"am":"","P":[[87.7,39.1],[96.6,39.1],[107.4,39.1],[145.4,39.1],[145.3,-10.1],[219.1,-10.1],[287.5,-10.0],[291.1,-10.1],[290.9,-47.0],[290.9,-54.5],[287.4,-54.7],[283.3,-54.5],[283.5,-20.3],[219.0,-20.3],[187.0,-20.3],[136.7,-20.2],[136.7,-12.7],[136.7,31.3],[107.3,31.3],[87.7,31.3],[87.7,34.8]]},"43918404":{"n":"北天门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-13.9,-238.9],[-10.2,-238.9],[-2.3,-238.8],[5.6,-238.8],[9.6,-238.8],[9.5,-231.8],[9.5,-227.5],[5.5,-227.5],[-2.3,-227.6],[-10.1,-227.7],[-14.0,-227.7],[-14.0,-232.0]]},"43918405":{"n":"东天门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[411.6,261.1],[405.4,261.0],[405.6,247.8],[405.8,237.9],[411.9,238.0],[411.7,248.2]]},"43921110":{"n":"","k":"gate","rc":"green","rs":"hipped","hist":1,"am":"","P":[[78.1,26.0],[81.9,26.0],[87.7,26.0],[87.7,31.3],[87.7,34.8],[87.7,39.1],[87.7,43.6],[82.2,43.6],[78.2,43.6],[78.2,34.7]]},"43921111":{"n":"东配殿","k":"yes","rc":"gray","rs":"hipped","hist":0,"am":"","P":[[48.5,47.1],[63.8,47.4],[62.9,93.4],[47.6,93.1],[48.0,71.7]]},"43921117":{"n":"东配殿","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[20.3,584.9],[25.8,585.0],[25.4,600.8],[19.9,600.6]]},"43921118":{"n":"具服殿","k":"retail","rc":"","rs":"","hist":0,"am":"","P":[[34.1,223.3],[41.8,223.4],[41.8,237.1],[34.0,237.0]]},"43921120":{"n":"成贞门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-8.3,497.1],[3.8,497.1],[14.8,497.1],[14.8,501.9],[14.8,506.1],[3.9,506.1],[-8.3,506.1],[-8.3,502.6]]},"43921121":{"n":"皇穹宇","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[-2.0,560.3],[0.7,558.7],[3.7,558.1],[6.8,558.4],[9.6,559.7],[11.9,561.8],[13.4,564.5],[13.9,567.6],[13.4,570.7],[11.9,573.5],[9.6,575.7],[6.6,577.0],[3.5,577.2],[0.2,576.4],[-2.5,574.5],[-4.4,571.8],[-5.3,568.6],[-5.2,565.6],[-4.0,562.7]]},"43921122":{"n":"西配殿","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[-18.0,584.7],[-11.3,584.8],[-11.4,600.4],[-18.1,600.3]]},"43921123":{"n":"暗壁门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-2.5,619.6],[2.6,619.7],[7.5,619.7],[12.2,619.8],[12.1,621.0],[7.5,621.0],[2.5,620.9],[-7.5,620.8],[-7.5,619.5]]},"43921126":{"n":"","k":"gate","rc":"green","rs":"hipped","hist":1,"am":"","P":[[-84.3,25.8],[-80.8,25.8],[-75.1,25.9],[-75.1,35.1],[-75.2,44.0],[-80.9,44.0],[-84.3,44.0],[-84.3,35.2]]},"43921129":{"n":"","k":"yes","rc":"gray","rs":"hipped","hist":1,"am":"","P":[[289.8,-85.5],[312.8,-85.4],[312.7,-70.2],[289.7,-70.3]]},"43921133":{"n":"西配殿","k":"yes","rc":"gray","rs":"hipped","hist":0,"am":"","P":[[-57.5,47.4],[-42.2,47.5],[-42.4,72.2],[-42.6,93.8],[-57.9,93.6]]},"43921134":{"n":"","k":"yes","rc":"gray","rs":"gabled","hist":1,"am":"","P":[[122.4,-70.5],[154.3,-70.8],[154.4,-58.2],[122.5,-57.9]]},"43921135":{"n":"职工休息室","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[89.5,54.2],[89.6,98.2],[82.7,98.2],[82.7,54.2]]},"43921136":{"n":"北天门","k":"gate","rc":"green","rs":"hipped","hist":1,"am":"","P":[[-12.4,127.2],[0.4,127.2],[16.7,127.2],[16.7,133.3],[16.7,137.9],[0.5,137.9],[-12.4,138.0],[-12.4,133.2]]},"43921137":{"n":"祈年门","k":"gate","rc":"blue","rs":"hipped","hist":0,"am":"","P":[[-17.4,95.0],[22.1,95.1],[22.1,98.5],[22.1,106.5],[22.1,112.6],[-17.5,112.4],[-17.4,109.7],[-17.6,98.7]]},"43921138":{"n":"职工休息室","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[83.2,109.0],[89.7,108.9],[89.8,128.5],[83.3,128.5]]},"43921139":{"n":"祈年殿","k":"yes","rc":"gray","rs":"pyramidal","hist":1,"am":"","P":[[2.7,-14.1],[7.0,-12.6],[10.6,-9.8],[13.3,-5.6],[14.4,-0.8],[13.8,4.2],[11.6,8.7],[7.9,12.1],[4.4,13.6],[3.3,14.0],[-1.7,14.3],[-6.5,12.9],[-10.5,9.9],[-13.1,6.1],[-14.3,1.8],[-14.2,-2.7],[-12.7,-6.9],[-9.9,-10.5],[-6.1,-13.0],[-1.8,-14.3]]},"43921140":{"n":"皇乾殿","k":"yes","rc":"blue","rs":"hipped","hist":1,"am":"","P":[[-13.9,-84.5],[19.8,-84.5],[19.8,-70.3],[-13.9,-70.2],[-13.9,-71.9]]},"43921141":{"n":"皇乾门","k":"gate","rc":"","rs":"","hist":0,"am":"","P":[[-6.1,-58.2],[9.5,-58.2],[9.5,-56.8],[9.5,-54.8],[-6.1,-54.8],[-6.0,-56.8]]},"43921142":{"n":"","k":"yes","rc":"gray","rs":"gabled","hist":1,"am":"","P":[[109.0,-54.5],[119.2,-54.5],[123.5,-54.5],[123.5,-24.4],[119.6,-24.4],[109.0,-24.4]]},"43921145":{"n":"","k":"yes","rc":"white","rs":"gabled","hist":1,"am":"","P":[[158.8,-71.2],[185.3,-71.3],[185.3,-60.8],[158.8,-60.7]]},"43921146":{"n":"","k":"yes","rc":"gray","rs":"gabled","hist":1,"am":"","P":[[156.7,-54.6],[173.7,-54.6],[173.7,-23.8],[156.7,-23.8]]},"43921147":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[280.8,-65.5],[282.7,-65.5],[292.1,-65.6],[292.1,-57.1],[283.3,-57.1],[280.8,-57.1]]},"43922668":{"n":"泰元门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[84.0,733.3],[86.2,733.3],[87.3,733.4],[87.3,742.3],[87.2,750.9],[85.7,750.8],[84.0,750.8],[84.0,742.2]]},"43922669":{"n":"","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[12.4,823.2],[12.4,824.9],[12.4,826.5],[3.5,826.5],[-5.2,826.5],[-5.2,825.0],[-5.2,823.2],[3.5,823.2]]},"43922670":{"n":"圆丘门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[10.3,655.9],[10.3,657.4],[10.3,659.4],[1.8,659.4],[-7.4,659.3],[-7.4,657.2],[-7.4,655.6],[1.8,655.7]]},"43922671":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[191.6,680.1],[203.7,680.1],[203.8,698.0],[191.6,698.0]]},"43922672":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[193.4,698.7],[205.6,698.7],[205.7,716.6],[193.5,716.6]]},"43922673":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[228.9,693.2],[233.3,691.0],[237.4,693.2],[237.3,698.5],[233.3,700.6],[228.8,698.4]]},"43922674":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[187.4,719.2],[187.4,717.4],[187.4,716.2],[193.0,716.3],[192.9,717.6],[192.9,719.4],[189.8,719.3]]},"43922675":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[221.7,704.3],[221.7,702.1],[221.8,699.6],[226.5,699.7],[226.5,701.9],[226.5,704.4],[223.8,704.4]]},"43922676":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[284.8,689.7],[290.7,689.8],[290.6,699.1],[284.7,699.0]]},"43922677":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[293.8,689.8],[299.7,689.9],[299.5,699.1],[293.6,699.0]]},"43922678":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[311.8,689.7],[317.7,689.8],[317.5,699.1],[311.6,699.0]]},"43922679":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[298.3,679.5],[316.9,679.8],[316.8,687.4],[298.2,687.2]]},"43922692":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[125.7,664.3],[158.8,664.6],[158.7,678.3],[125.5,677.9]]},"43922693":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[213.5,664.6],[234.8,664.8],[234.7,680.3],[213.3,680.1]]},"43922695":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[269.5,679.3],[288.1,679.5],[288.0,687.1],[269.4,686.9]]},"43922697":{"n":"","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-82.1,731.8],[-80.7,731.8],[-78.8,731.8],[-78.8,741.0],[-78.8,749.3],[-80.1,749.3],[-82.1,749.3],[-82.1,741.0]]},"43922699":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[160.1,710.8],[160.3,678.8],[176.8,678.8],[176.6,710.9]]},"43922700":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[150.0,701.9],[154.4,699.7],[158.5,701.9],[158.4,707.2],[154.4,709.3],[150.0,707.1]]},"43922701":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[139.1,718.8],[139.1,716.0],[139.2,713.9],[145.6,714.0],[145.5,717.0],[145.5,718.9],[141.6,718.8]]},"43922704":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[265.2,689.4],[271.1,689.5],[270.9,698.8],[265.0,698.7]]},"43922705":{"n":"","k":"yes","rc":"","rs":"","hist":1,"am":"","P":[[192.0,661.1],[204.2,661.0],[204.3,678.9],[192.1,678.9]]},"43922706":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[266.1,659.8],[317.1,659.8],[317.1,666.2],[266.1,666.2]]},"43925063":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-468.2,485.7],[-451.8,485.6],[-451.7,490.9],[-468.2,490.9]]},"43925084":{"n":"","k":"gate","rc":"","rs":"","hist":0,"am":"","P":[[-445.3,408.8],[-442.4,408.8],[-436.8,408.8],[-436.8,415.7],[-436.7,422.4],[-441.4,422.4],[-445.3,422.4],[-445.3,415.8]]},"43925091":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-466.8,335.9],[-450.4,335.8],[-450.4,341.1],[-466.8,341.2]]},"43925093":{"n":"泰元门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[408.4,940.2],[413.1,940.2],[418.7,940.2],[418.8,952.8],[418.8,964.5],[413.2,964.5],[408.5,964.5],[408.5,953.3]]},"43929222":{"n":"百花亭","k":"yes","rc":"","rs":"","hist":0,"am":"shelter","P":[[-430.3,136.3],[-432.1,139.8],[-430.0,143.0],[-426.4,143.1],[-424.2,139.7],[-426.4,136.2]]},"352734831":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-407.7,768.6],[-385.7,768.2],[-386.4,732.4],[-408.4,732.8]]},"352734835":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-439.6,616.1],[-410.7,616.8],[-411.0,627.4],[-439.8,626.7]]},"371497104":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-17.6,98.7],[-62.8,99.3],[-62.6,110.4],[-17.4,109.7]]},"371497115":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[22.1,98.5],[55.4,98.2],[55.4,106.6],[22.1,106.5]]},"521258102":{"n":"","k":"service","rc":"","rs":"","hist":0,"am":"","P":[[425.2,77.3],[430.7,77.7],[430.2,86.4],[424.7,86.0]]},"521258103":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"toilets","P":[[411.6,47.3],[422.8,47.2],[422.9,66.0],[411.7,66.0]]},"521258104":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"toilets","P":[[181.9,109.5],[188.5,109.4],[188.7,123.8],[182.1,123.9]]},"521258105":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-98.2,295.8],[-85.0,295.6],[-84.8,303.6],[-98.1,303.9]]},"521258106":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"toilets","P":[[-227.4,-22.3],[-217.7,-22.5],[-217.3,-5.2],[-226.9,-5.0]]},"521258107":{"n":"祈谷·天坛味道","k":"yes","rc":"","rs":"","hist":0,"am":"cafe","P":[[-67.4,568.1],[-56.9,567.8],[-56.3,591.4],[-66.8,591.6]]},"521258109":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"toilets","P":[[-154.6,594.6],[-134.2,595.2],[-134.3,601.8],[-138.6,601.7],[-154.8,601.2]]},"727025010":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"toilets","P":[[270.4,750.4],[278.0,750.5],[277.7,768.0],[272.3,767.9],[272.4,758.5],[270.3,758.5]]},"727026433":{"n":"棂星门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-52.2,733.1],[-50.9,733.1],[-51.4,738.3],[-51.5,743.5],[-51.0,748.7],[-52.6,748.7],[-52.4,740.6]]},"727026437":{"n":"棂星门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[53.1,739.6],[52.7,734.4],[54.0,734.5],[53.8,741.4],[53.5,750.1],[52.4,750.1],[53.0,744.9]]},"727026438":{"n":"棂星门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-1.7,689.4],[4.6,689.5],[10.7,690.1],[10.6,689.5],[1.0,689.3],[-7.7,689.1],[-7.7,689.9]]},"727026439":{"n":"棂星门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-6.0,793.5],[3.2,793.9],[12.2,793.9],[12.1,792.3],[6.2,793.0],[0.0,793.1],[-6.1,792.4]]},"1068859098":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-87.8,322.1],[-88.0,315.1],[-104.5,315.6],[-104.3,322.5]]},"1259304560":{"n":"三座门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-349.0,589.1],[-349.0,590.7],[-349.0,592.2],[-342.6,592.3],[-342.6,593.5],[-336.9,593.6],[-331.3,593.7],[-331.3,592.5],[-324.6,592.6],[-324.6,590.7],[-324.6,589.5],[-336.9,589.3]]},"43918415":{"n":"西天门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-639.9,260.0],[-640.0,257.6],[-639.9,249.5],[-639.9,239.1],[-639.9,238.0],[-634.7,238.1],[-629.5,238.0],[-629.6,239.1],[-629.5,249.3],[-629.6,257.6],[-629.6,260.0],[-634.6,260.0]]},"43925061":{"n":"","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-516.8,330.1],[-511.9,330.1],[-505.7,330.1],[-505.7,334.0],[-505.7,339.5],[-511.8,339.5],[-516.7,339.5],[-516.8,334.7]]},"43925062":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-505.9,459.2],[-500.9,459.1],[-496.6,459.1],[-496.6,462.8],[-496.6,464.9],[-501.0,465.0],[-505.9,465.0],[-505.8,462.8]]},"43925064":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-604.2,487.1],[-587.8,487.0],[-587.8,492.3],[-604.2,492.4]]},"43925065":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-602.0,339.9],[-585.5,339.8],[-585.5,345.1],[-601.9,345.2]]},"43925066":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-604.2,359.8],[-587.7,359.7],[-587.7,365.0],[-604.1,365.1]]},"43925067":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-605.1,424.1],[-597.5,424.0],[-597.4,440.4],[-605.0,440.4]]},"43925068":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-567.9,453.0],[-552.3,452.8],[-552.3,459.4],[-567.8,459.6]]},"43925069":{"n":"广利门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[-636.6,945.2],[-631.3,941.4],[-627.1,945.2],[-627.1,956.3],[-627.0,967.4],[-631.7,967.5],[-636.2,967.5],[-636.4,958.0],[-636.5,956.3]]},"43925073":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-568.4,367.7],[-552.8,367.6],[-552.8,374.2],[-568.3,374.4]]},"43925078":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-603.4,388.7],[-595.8,388.6],[-595.6,405.0],[-603.2,405.1]]},"43925079":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-585.0,405.6],[-584.8,426.9],[-596.0,427.0],[-596.2,405.7]]},"43925080":{"n":"","k":"gate","rc":"","rs":"","hist":0,"am":"","P":[[-516.1,491.9],[-510.5,491.9],[-504.4,491.9],[-504.4,494.8],[-504.4,500.3],[-509.8,500.3],[-516.1,500.4],[-516.1,494.7]]},"43925085":{"n":"","k":"gate","rc":"","rs":"","hist":0,"am":"","P":[[-489.1,409.2],[-485.5,409.2],[-482.5,409.2],[-482.6,416.0],[-482.6,425.1],[-485.5,425.0],[-489.2,425.0],[-489.2,416.0]]},"43925086":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-506.4,364.7],[-497.2,364.6],[-497.2,367.0],[-497.2,370.5],[-501.4,370.5],[-506.3,370.6],[-506.3,366.8]]},"43925087":{"n":"钟楼","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-463.4,356.6],[-452.8,356.7],[-452.9,369.3],[-463.5,369.2]]},"43925089":{"n":"无梁殿","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-554.3,390.1],[-538.3,390.0],[-535.0,389.9],[-534.9,414.4],[-534.8,438.2],[-538.2,438.3],[-553.8,438.4]]},"352734832":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-582.8,758.2],[-554.8,758.5],[-555.0,775.9],[-583.0,775.6]]},"352734833":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-586.9,734.6],[-558.7,734.7],[-558.7,724.5],[-586.9,724.5]]},"352734834":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-585.8,675.7],[-557.8,676.2],[-558.0,687.4],[-586.0,686.9]]},"477934724":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-652.9,332.1],[-640.7,331.8],[-639.8,368.0],[-652.0,368.3]]},"477934732":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-657.2,524.8],[-642.7,524.8],[-642.6,533.2],[-657.1,533.2]]},"477934733":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-657.2,488.8],[-642.4,488.8],[-642.4,497.6],[-657.2,497.5]]},"1068859099":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-585.7,701.9],[-558.6,701.9],[-558.6,712.1],[-585.8,712.0]]},"1382898773":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-641.4,958.1],[-636.4,958.0],[-636.2,967.5],[-635.8,1009.8],[-640.9,1009.9]]},"43918406":{"n":"昭亨门","k":"gate","rc":"","rs":"","hist":1,"am":"","P":[[4.4,999.1],[7.8,999.1],[15.3,999.1],[15.3,1004.1],[15.3,1009.8],[-6.2,1009.8],[-6.2,1004.2],[-6.2,999.1],[0.9,999.1]]},"1385522632":{"n":"","k":"yes","rc":"","rs":"","hist":0,"am":"","P":[[-29.6,1011.4],[-12.7,1011.5],[-12.7,1014.2],[-19.6,1014.2],[-19.6,1019.5],[-29.6,1019.4]]}},"areas":{"29182907":[[-80.8,-56.8],[-80.8,25.8],[-75.1,25.9],[-75.1,35.1],[-75.2,44.0],[-80.9,44.0],[-80.9,76.3],[-80.9,104.0],[-80.8,133.2],[-12.4,133.2],[-12.4,127.2],[0.4,127.2],[16.7,127.2],[16.7,133.3],[82.3,133.3],[82.2,43.6],[78.2,43.6],[78.2,34.7],[78.1,26.0],[81.9,26.0],[81.9,-56.8],[19.8,-56.8],[9.5,-56.8],[9.5,-54.8],[-6.1,-54.8],[-6.0,-56.8],[-16.4,-56.8]],"727027443":[[19.8,-56.8],[9.5,-56.8],[9.5,-58.2],[-6.1,-58.2],[-6.0,-56.8],[-16.4,-56.8],[-16.4,-61.5],[-16.4,-71.9],[-13.9,-71.9],[-13.9,-70.2],[19.8,-70.3]],"29182843":[[-12.4,138.0],[-12.4,139.6],[-12.2,250.8],[-12.2,493.1],[-12.2,502.7],[-8.3,502.6],[-8.3,497.1],[3.8,497.1],[14.8,497.1],[14.8,501.9],[16.9,501.9],[16.9,495.5],[16.9,251.7],[16.8,245.0],[16.8,236.3],[16.8,225.5],[16.7,137.9],[0.5,137.9]],"43921124":[[-8.3,506.1],[-10.3,506.0],[-10.3,549.8],[-6.5,552.8],[-4.7,554.2],[3.1,553.4],[11.2,554.5],[15.6,549.4],[16.0,506.1],[14.8,506.1],[3.9,506.1]],"43922698":[[-14.9,616.2],[-14.9,617.6],[-15.3,635.2],[-15.3,657.2],[-7.4,657.2],[-7.4,655.6],[1.8,655.7],[10.3,655.9],[10.3,657.4],[17.1,657.4],[17.2,636.4],[16.9,618.0],[12.2,619.8],[12.1,621.0],[7.5,621.0],[2.5,620.9],[-7.5,620.8],[-7.5,619.5]],"43921119":[[16.8,225.5],[22.6,225.5],[28.4,225.5],[28.4,222.1],[44.2,222.1],[44.2,239.8],[28.6,239.8],[28.6,236.3],[22.5,236.3],[16.8,236.3]],"1198050831":[[-115.1,24.9],[-84.1,25.3],[-84.3,25.8],[-84.3,35.2],[-84.3,44.0],[-84.4,44.7],[-115.3,44.4],[-115.2,35.6]],"43922682":[[19.0,838.6],[46.9,838.4],[46.9,835.5],[62.0,835.4],[62.1,852.5],[46.9,852.6],[46.9,850.7],[19.1,850.9]],"43922683":[[-10.1,825.0],[-9.5,831.4],[-10.7,955.0],[-11.2,1004.2],[-6.2,1004.2],[-6.2,999.1],[0.9,999.1],[4.4,999.1],[7.8,999.1],[15.3,999.1],[15.3,1004.1],[19.6,1004.1],[19.4,954.4],[19.1,886.2],[19.1,850.9],[19.0,838.6],[18.7,831.2],[18.2,824.9],[12.4,824.9],[12.4,826.5],[3.5,826.5],[-5.2,826.5],[-5.2,825.0]],"moat_o":[[-624.2,317.1],[-426.2,316.5],[-425.7,511.3],[-623.7,511.9]],"moat_i":[[-614.6,330.5],[-614.0,500.7],[-516.1,500.4],[-509.8,500.3],[-504.4,500.3],[-436.4,500.1],[-436.7,422.4],[-436.8,415.7],[-436.8,408.8],[-437.1,329.9],[-505.7,330.1],[-511.9,330.1],[-516.8,330.1]]},"forest":[[[-11.0,1004.0],[-600.0,1009.0],[-600.0,975.0],[-515.0,975.0],[-516.0,930.0],[-596.0,929.0],[-595.0,742.0],[-546.0,742.0],[-547.0,687.0],[-508.0,687.0],[-507.0,629.0],[-401.0,628.0],[-401.0,593.0],[-350.0,592.0],[-351.0,621.0],[-337.0,622.0],[-325.0,622.0],[-325.0,593.0],[-156.0,592.0],[-156.0,625.0],[-96.0,625.0],[-96.0,635.0],[-22.0,635.0],[-18.0,635.0],[-18.0,653.0],[-85.0,652.0],[-84.0,830.0],[-10.0,831.0]],[[20.0,1004.0],[19.0,954.0],[19.0,886.0],[19.0,851.0],[47.0,851.0],[47.0,853.0],[62.0,853.0],[62.0,835.0],[62.0,831.0],[89.0,831.0],[89.0,742.0],[88.0,653.0],[28.0,653.0],[27.0,624.0],[34.0,615.0],[40.0,603.0],[44.0,588.0],[43.0,576.0],[38.0,562.0],[31.0,553.0],[24.0,549.0],[18.0,546.0],[19.0,504.0],[30.0,507.0],[42.0,510.0],[56.0,520.0],[66.0,532.0],[74.0,541.0],[91.0,577.0],[97.0,586.0],[103.0,590.0],[111.0,592.0],[116.0,591.0],[115.0,720.0],[140.0,721.0],[140.0,746.0],[256.0,748.0],[256.0,772.0],[279.0,771.0],[279.0,713.0],[322.0,711.0],[321.0,653.0],[265.0,651.0],[264.0,611.0],[394.0,613.0],[398.0,1003.0]],[[-594.0,526.0],[-593.0,581.0],[-352.0,583.0],[-352.0,571.0],[-324.0,572.0],[-111.0,572.0],[-107.0,553.0],[-101.0,541.0],[-91.0,525.0],[-78.0,510.0],[-65.0,500.0],[-26.0,477.0],[-26.0,274.0],[-51.0,273.0],[-51.0,266.0],[-605.0,263.0],[-605.0,267.0],[-622.0,268.0],[-622.0,309.0],[-419.0,308.0],[-416.0,525.0],[-500.0,526.0],[-500.0,536.0],[-524.0,536.0],[-524.0,526.0]],[[394.0,585.0],[115.0,583.0],[104.0,560.0],[94.0,540.0],[81.0,520.0],[61.0,506.0],[41.0,495.0],[20.0,491.0],[20.0,256.0],[394.0,256.0]],[[-51.0,233.0],[-52.0,149.0],[-134.0,148.0],[-134.0,73.0],[-150.0,54.0],[-148.0,25.0],[-134.0,5.0],[-106.0,-50.0],[-103.0,-71.0],[-63.0,-102.0],[-34.0,-115.0],[-22.0,-120.0],[-20.0,-218.0],[-340.0,-214.0],[-341.0,-195.0],[-442.0,-173.0],[-444.0,29.0],[-250.0,32.0],[-251.0,231.0]],[[11.0,-216.0],[71.0,-217.0],[118.0,-212.0],[182.0,-197.0],[221.0,-180.0],[244.0,-168.0],[295.0,-129.0],[313.0,-110.0],[275.0,-110.0],[274.0,-26.0],[201.0,-28.0],[200.0,-78.0],[103.0,-77.0],[56.0,-98.0],[29.0,-111.0],[9.0,-117.0]],[[395.0,108.0],[203.0,108.0],[192.0,108.0],[198.0,53.0],[145.0,52.0],[108.0,52.0],[109.0,145.0],[47.0,146.0],[47.0,243.0],[390.0,243.0],[390.0,234.0],[396.0,234.0]]],"paths":[[[-40.0,251.0],[-129.0,251.0],[-224.0,251.0],[-287.0,250.0],[-341.0,250.0],[-424.0,250.0],[-428.0,250.0],[-513.0,250.0],[-565.0,249.0],[-605.0,249.0],[-618.0,249.0],[-630.0,249.0]],[[35.0,251.0],[115.0,251.0],[195.0,250.0],[282.0,249.0],[288.0,249.0],[355.0,248.0],[399.0,248.0],[406.0,248.0]],[[4.0,823.0],[4.0,826.0]],[[-334.0,954.0],[-335.0,905.0],[-335.0,866.0],[-336.0,741.0],[-336.0,731.0],[-337.0,625.0],[-337.0,622.0],[-337.0,594.0]],[[-355.0,-238.0],[-328.0,-244.0],[-306.0,-246.0],[-278.0,-246.0],[-253.0,-246.0],[-51.0,-243.0],[-26.0,-243.0],[-10.0,-243.0],[-2.0,-242.0],[6.0,-242.0],[26.0,-241.0],[49.0,-241.0],[68.0,-237.0],[126.0,-230.0],[156.0,-224.0],[182.0,-216.0],[207.0,-208.0],[227.0,-200.0],[244.0,-191.0],[246.0,-190.0],[265.0,-176.0],[284.0,-161.0],[300.0,-147.0],[313.0,-132.0],[336.0,-103.0],[353.0,-80.0],[364.0,-59.0],[373.0,-40.0],[381.0,-22.0],[387.0,-8.0],[390.0,-1.0],[392.0,5.0],[404.0,37.0],[410.0,81.0],[412.0,120.0]],[[338.0,-239.0],[338.0,-234.0]],[[264.0,-226.0],[285.0,-226.0],[301.0,-223.0],[316.0,-218.0],[335.0,-211.0],[345.0,-204.0],[354.0,-197.0],[354.0,-196.0]],[[364.0,-182.0],[366.0,-181.0],[369.0,-176.0]],[[285.0,-242.0],[275.0,-242.0],[263.0,-237.0]],[[415.0,-210.0],[431.0,-210.0]],[[-355.0,-238.0],[-396.0,-228.0],[-450.0,-214.0],[-490.0,-191.0],[-524.0,-165.0],[-556.0,-133.0],[-573.0,-108.0],[-595.0,-77.0],[-600.0,-68.0],[-619.0,-69.0]],[[-399.0,71.0],[-397.0,70.0],[-394.0,70.0],[-392.0,70.0],[-390.0,71.0],[-388.0,73.0],[-387.0,75.0],[-387.0,77.0],[-387.0,79.0],[-388.0,81.0],[-390.0,83.0],[-392.0,84.0],[-394.0,84.0],[-397.0,84.0],[-399.0,83.0],[-400.0,82.0],[-401.0,80.0],[-402.0,77.0],[-401.0,75.0],[-400.0,73.0],[-399.0,71.0]],[[362.0,-8.0],[363.0,-1.0],[365.0,5.0],[373.0,38.0],[389.0,65.0],[396.0,89.0],[400.0,112.0],[399.0,153.0],[400.0,217.0],[399.0,248.0],[399.0,269.0],[399.0,451.0],[400.0,492.0],[400.0,573.0],[400.0,588.0]],[[400.0,112.0],[386.0,112.0],[352.0,112.0],[314.0,113.0],[289.0,113.0],[197.0,114.0],[197.0,156.0],[195.0,250.0]],[[354.0,228.0],[355.0,248.0]],[[386.0,112.0],[387.0,153.0],[388.0,219.0]],[[-224.0,35.0],[-226.0,140.0],[-226.0,177.0],[-224.0,241.0],[-224.0,251.0]],[[268.0,452.0],[120.0,452.0],[36.0,453.0],[34.0,493.0],[17.0,495.0]],[[-512.0,315.0],[-512.0,312.0],[-513.0,258.0],[-513.0,250.0],[-513.0,240.0],[-512.0,169.0],[-512.0,140.0],[-512.0,106.0],[-512.0,62.0],[-512.0,45.0],[-512.0,32.0],[-468.0,33.0],[-438.0,33.0],[-428.0,33.0],[-344.0,34.0],[-287.0,35.0],[-224.0,35.0],[-211.0,35.0],[-145.0,36.0],[-115.0,36.0]],[[-429.0,148.0],[-429.0,189.0],[-428.0,240.0],[-428.0,250.0]],[[-341.0,240.0],[-394.0,189.0],[-429.0,189.0],[-462.0,189.0],[-513.0,240.0]],[[-320.0,74.0],[-320.0,113.0],[-320.0,140.0],[-320.0,175.0],[-320.0,206.0],[-288.0,206.0],[-256.0,206.0],[-256.0,176.0],[-256.0,140.0],[-256.0,112.0],[-256.0,74.0],[-287.0,74.0],[-320.0,74.0]],[[-288.0,149.0],[-288.0,156.0],[-288.0,176.0],[-288.0,196.0],[-288.0,206.0],[-287.0,240.0],[-287.0,250.0]],[[-337.0,589.0],[-337.0,587.0],[-337.0,571.0],[-337.0,545.0],[-338.0,517.0],[-339.0,414.0],[-341.0,258.0],[-341.0,250.0],[-341.0,240.0],[-342.0,175.0],[-343.0,140.0],[-344.0,34.0],[-345.0,-138.0],[-347.0,-219.0]],[[-337.0,587.0],[-352.0,587.0],[-619.0,587.0],[-619.0,521.0]],[[-335.0,905.0],[-300.0,906.0],[-109.0,908.0]],[[-624.0,870.0],[-335.0,866.0]],[[-109.0,955.0],[-109.0,908.0],[-110.0,830.0]],[[4.0,826.0],[4.0,831.0],[4.0,886.0],[4.0,955.0],[4.0,990.0]],[[-424.0,250.0],[-424.0,258.0],[-424.0,311.0],[-424.0,327.0],[-419.0,416.0],[-418.0,520.0]],[[-336.0,741.0],[-97.0,741.0],[-82.0,741.0]],[[-337.0,545.0],[-131.0,544.0],[-118.0,553.0],[-106.0,560.0],[-99.0,545.0],[-88.0,527.0],[-76.0,512.0],[-63.0,502.0],[-33.0,484.0],[-25.0,489.0],[-12.0,493.0]],[[-337.0,594.0],[-337.0,589.0]],[[-445.0,416.0],[-460.0,416.0],[-471.0,416.0],[-474.0,416.0]],[[-437.0,416.0],[-445.0,416.0]],[[-424.0,416.0],[-437.0,416.0]],[[261.0,609.0],[262.0,722.0],[262.0,744.0],[262.0,830.0],[94.0,831.0],[89.0,831.0],[62.0,831.0],[19.0,831.0],[4.0,831.0]],[[262.0,744.0],[224.0,744.0],[189.0,744.0],[141.0,743.0],[93.0,742.0],[89.0,742.0],[87.0,742.0]],[[87.0,742.0],[84.0,742.0]],[[-82.0,741.0],[-79.0,741.0]],[[400.0,610.0],[261.0,609.0],[104.0,607.0],[96.0,612.0],[90.0,620.0],[91.0,636.0],[93.0,742.0],[94.0,831.0],[94.0,888.0],[95.0,953.0]],[[-34.0,409.0],[-127.0,411.0],[-254.0,413.0],[-339.0,414.0],[-419.0,416.0],[-424.0,416.0]],[[-616.0,140.0],[-566.0,140.0],[-512.0,140.0],[-471.0,140.0],[-462.0,140.0],[-437.0,140.0]],[[218.0,-99.0],[219.0,-20.0]],[[-438.0,33.0],[-437.0,-22.0],[-437.0,-174.0]],[[-2.0,-134.0],[-77.0,-135.0],[-207.0,-136.0],[-345.0,-138.0]],[[-419.0,140.0],[-395.0,140.0],[-386.0,140.0],[-343.0,140.0],[-320.0,140.0],[-297.0,140.0]],[[-428.0,33.0],[-428.0,62.0],[-428.0,77.0],[-428.0,91.0],[-428.0,132.0]],[[-287.0,35.0],[-287.0,74.0],[-287.0,79.0]],[[-342.0,175.0],[-320.0,175.0],[-308.0,175.0],[-288.0,176.0],[-269.0,176.0],[-256.0,176.0],[-226.0,177.0]],[[-432.0,132.0],[-428.0,132.0],[-424.0,132.0],[-419.0,140.0],[-424.0,148.0],[-429.0,148.0],[-433.0,148.0],[-437.0,140.0],[-432.0,132.0]],[[-379.0,62.0],[-379.0,77.0],[-379.0,91.0],[-386.0,91.0],[-394.0,91.0],[-408.0,91.0],[-408.0,77.0],[-408.0,62.0],[-394.0,62.0],[-379.0,62.0]],[[-449.0,62.0],[-438.0,62.0],[-428.0,62.0],[-418.0,62.0],[-408.0,62.0]],[[-455.0,77.0],[-449.0,77.0],[-438.0,77.0],[-428.0,77.0],[-417.0,77.0],[-408.0,77.0],[-402.0,77.0]],[[-387.0,77.0],[-379.0,77.0],[-367.0,77.0]],[[-394.0,62.0],[-394.0,70.0]],[[-394.0,84.0],[-394.0,91.0],[-395.0,140.0],[-394.0,189.0]],[[-450.0,91.0],[-438.0,91.0],[-428.0,91.0],[-416.0,91.0],[-408.0,91.0]],[[-437.0,-22.0],[-470.0,-24.0],[-473.0,-10.0],[-475.0,12.0],[-468.0,33.0]],[[-293.0,132.0],[-290.0,130.0],[-287.0,130.0],[-284.0,131.0],[-282.0,132.0],[-280.0,134.0],[-278.0,137.0],[-278.0,140.0],[-279.0,143.0],[-280.0,146.0],[-282.0,148.0],[-285.0,149.0],[-288.0,149.0],[-291.0,149.0],[-294.0,147.0],[-296.0,145.0],[-297.0,142.0],[-297.0,140.0],[-297.0,136.0],[-295.0,134.0],[-293.0,132.0]],[[-278.0,140.0],[-256.0,140.0],[-226.0,140.0],[-131.0,140.0],[-117.0,140.0],[-112.0,140.0],[-88.0,140.0],[-46.0,140.0]],[[-320.0,113.0],[-303.0,113.0],[-272.0,113.0],[-256.0,112.0]],[[-296.0,79.0],[-296.0,94.0],[-297.0,102.0],[-303.0,101.0],[-303.0,113.0],[-304.0,123.0],[-287.0,123.0],[-272.0,123.0],[-272.0,113.0],[-272.0,102.0],[-279.0,102.0],[-279.0,95.0],[-278.0,79.0],[-287.0,79.0],[-296.0,79.0]],[[-296.0,94.0],[-279.0,95.0]],[[-287.0,130.0],[-287.0,123.0]],[[-308.0,165.0],[-308.0,175.0],[-308.0,186.0],[-297.0,196.0],[-288.0,196.0],[-279.0,196.0],[-269.0,187.0],[-269.0,176.0],[-269.0,166.0],[-279.0,156.0],[-288.0,156.0],[-297.0,156.0],[-308.0,165.0]],[[-207.0,-221.0],[-207.0,-136.0],[-211.0,35.0]],[[205.0,46.0],[197.0,114.0]],[[352.0,112.0],[353.0,154.0],[354.0,217.0]],[[321.0,-106.0],[311.0,-106.0],[232.0,-103.0],[218.0,-99.0],[200.0,-92.0],[192.0,-87.0],[58.0,-86.0]],[[286.0,46.0],[220.0,46.0],[205.0,46.0],[145.0,47.0]],[[219.0,-20.0],[219.0,-15.0],[219.0,-10.0]],[[359.0,-18.0],[355.0,-30.0],[346.0,-57.0],[343.0,-64.0],[334.0,-83.0],[322.0,-104.0],[321.0,-106.0],[314.0,-115.0],[299.0,-132.0],[276.0,-151.0],[245.0,-174.0],[213.0,-191.0],[187.0,-201.0],[150.0,-212.0],[113.0,-219.0],[68.0,-222.0],[5.0,-223.0],[-2.0,-223.0],[-10.0,-223.0],[-76.0,-222.0],[-207.0,-221.0],[-312.0,-220.0],[-347.0,-219.0],[-366.0,-209.0],[-388.0,-204.0],[-423.0,-193.0],[-455.0,-182.0],[-483.0,-165.0],[-511.0,-144.0],[-541.0,-112.0],[-564.0,-79.0],[-583.0,-45.0],[-598.0,-12.0],[-606.0,9.0],[-611.0,72.0],[-616.0,140.0],[-617.0,224.0],[-618.0,236.0],[-618.0,239.0],[-618.0,249.0],[-618.0,258.0],[-618.0,263.0],[-629.0,267.0],[-629.0,312.0],[-628.0,521.0],[-619.0,521.0],[-609.0,521.0],[-524.0,521.0],[-510.0,521.0],[-500.0,521.0],[-418.0,520.0],[-343.0,517.0],[-338.0,517.0]],[[399.0,953.0],[408.0,953.0]],[[408.0,953.0],[419.0,953.0]],[[406.0,248.0],[412.0,248.0]],[[399.0,153.0],[387.0,153.0],[353.0,154.0],[290.0,154.0],[197.0,156.0]],[[400.0,217.0],[388.0,219.0],[372.0,219.0]],[[314.0,113.0],[320.0,102.0],[319.0,83.0],[306.0,61.0],[305.0,51.0]],[[400.0,573.0],[357.0,573.0],[319.0,573.0],[286.0,572.0],[117.0,572.0],[119.0,490.0],[120.0,452.0],[121.0,340.0],[133.0,322.0],[167.0,308.0],[284.0,309.0]],[[-110.0,830.0],[-84.0,830.0],[-10.0,831.0],[4.0,831.0]],[[289.0,465.0],[288.0,492.0],[286.0,549.0],[286.0,572.0]],[[244.0,-191.0],[252.0,-196.0],[263.0,-199.0],[267.0,-200.0],[285.0,-196.0]],[[263.0,-199.0],[252.0,-209.0],[251.0,-213.0]],[[-336.0,731.0],[-377.0,732.0],[-381.0,733.0],[-384.0,740.0],[-384.0,746.0]],[[-0.0,-38.0],[4.0,-38.0],[8.0,-38.0],[9.0,-37.0],[15.0,-35.0],[22.0,-32.0],[28.0,-27.0],[32.0,-21.0],[36.0,-14.0],[38.0,-7.0],[39.0,0.0],[39.0,7.0],[37.0,14.0],[34.0,20.0],[30.0,26.0],[25.0,31.0],[20.0,35.0],[13.0,38.0],[7.0,39.0],[-0.0,40.0],[-6.0,40.0],[-11.0,39.0],[-16.0,37.0],[-21.0,35.0],[-26.0,31.0],[-31.0,26.0],[-35.0,20.0],[-38.0,14.0],[-39.0,7.0],[-40.0,0.0],[-39.0,-7.0],[-37.0,-14.0],[-33.0,-21.0],[-29.0,-26.0],[-23.0,-31.0],[-17.0,-35.0],[-10.0,-37.0],[-5.0,-38.0],[-0.0,-38.0]],[[14.0,-29.0],[21.0,-25.0],[26.0,-20.0],[30.0,-14.0],[33.0,-7.0],[34.0,0.0],[33.0,8.0],[31.0,15.0],[27.0,21.0],[23.0,26.0],[17.0,30.0],[12.0,33.0],[6.0,34.0],[-0.0,35.0],[-6.0,34.0],[-12.0,33.0],[-18.0,30.0],[-23.0,26.0],[-28.0,21.0],[-31.0,15.0],[-34.0,8.0],[-34.0,1.0],[-33.0,-6.0],[-31.0,-13.0],[-27.0,-20.0],[-22.0,-25.0],[-15.0,-29.0],[-8.0,-31.0],[-4.0,-32.0],[-0.0,-32.0],[3.0,-32.0],[7.0,-32.0],[8.0,-31.0],[14.0,-29.0]],[[-0.0,-45.0],[4.0,-45.0],[8.0,-44.0],[10.0,-44.0],[17.0,-41.0],[25.0,-37.0],[32.0,-32.0],[37.0,-25.0],[41.0,-17.0],[44.0,-9.0],[45.0,0.0],[44.0,8.0],[42.0,15.0],[39.0,23.0],[34.0,29.0],[29.0,34.0],[22.0,39.0],[15.0,42.0],[8.0,44.0],[-0.0,45.0],[-8.0,44.0],[-16.0,42.0],[-23.0,39.0],[-30.0,34.0],[-35.0,29.0],[-40.0,22.0],[-43.0,15.0],[-45.0,8.0],[-46.0,0.0],[-45.0,-8.0],[-42.0,-17.0],[-38.0,-24.0],[-33.0,-31.0],[-26.0,-37.0],[-19.0,-41.0],[-11.0,-44.0],[-6.0,-44.0],[-0.0,-45.0]],[[-627.0,956.0],[-614.0,956.0],[-334.0,954.0],[-109.0,955.0],[-11.0,955.0],[4.0,955.0],[19.0,954.0],[95.0,953.0],[399.0,953.0],[400.0,610.0],[400.0,588.0]],[[-97.0,741.0],[-96.0,635.0],[-96.0,625.0]],[[-337.0,625.0],[-156.0,625.0],[-96.0,625.0]],[[432.0,946.0],[431.0,946.0],[419.0,953.0]],[[289.0,113.0],[290.0,154.0],[288.0,249.0]],[[119.0,490.0],[288.0,492.0],[331.0,492.0],[357.0,492.0],[400.0,492.0]],[[357.0,573.0],[357.0,508.0],[357.0,492.0]],[[399.0,451.0],[310.0,452.0]],[[282.0,249.0],[284.0,309.0],[289.0,431.0]],[[262.0,722.0],[224.0,721.0]],[[224.0,744.0],[224.0,721.0],[224.0,704.0]],[[189.0,744.0],[190.0,719.0]],[[141.0,743.0],[142.0,719.0]],[[94.0,888.0],[19.0,886.0],[4.0,886.0]],[[-52.0,741.0],[-79.0,741.0]],[[3.0,794.0],[4.0,823.0]],[[54.0,741.0],[84.0,742.0]],[[2.0,659.0],[1.0,689.0]],[[-15.0,635.0],[-18.0,635.0],[-22.0,635.0],[-96.0,635.0]],[[91.0,636.0],[25.0,636.0],[17.0,636.0]],[[25.0,636.0],[25.0,624.0],[33.0,613.0],[38.0,603.0],[42.0,588.0],[41.0,577.0],[35.0,563.0],[29.0,555.0],[22.0,551.0],[16.0,549.0]],[[-22.0,635.0],[-22.0,623.0],[-31.0,613.0],[-39.0,602.0],[-41.0,593.0],[-39.0,577.0],[-29.0,563.0],[-21.0,555.0],[-10.0,550.0]],[[-77.0,-135.0],[-76.0,-222.0]],[[-629.0,312.0],[-512.0,312.0],[-424.0,311.0]],[[-106.0,560.0],[-100.0,587.0],[-100.0,588.0],[-98.0,603.0],[-96.0,625.0]],[[-116.0,72.0],[-84.0,72.0],[-84.0,76.0]],[[-88.0,134.0],[-88.0,140.0]],[[141.0,-13.0],[137.0,-13.0]],[[287.0,-15.0],[288.0,-10.0],[291.0,-10.0],[294.0,-10.0],[309.0,-11.0],[309.0,-1.0]],[[219.0,-10.0],[220.0,46.0]],[[107.0,35.0],[107.0,39.0]],[[137.0,-13.0],[102.0,-13.0]],[[107.0,35.0],[141.0,35.0],[141.0,-13.0],[141.0,-15.0],[219.0,-15.0],[253.0,-15.0],[287.0,-15.0],[287.0,-55.0]],[[-98.0,603.0],[-39.0,602.0]],[[-127.0,502.0],[-165.0,501.0],[-254.0,413.0]],[[-118.0,553.0],[-127.0,502.0],[-127.0,411.0]],[[-418.0,62.0],[-417.0,77.0],[-416.0,91.0]],[[-438.0,62.0],[-438.0,77.0],[-438.0,91.0]],[[-110.0,830.0],[-324.0,828.0]],[[-33.0,484.0],[-34.0,409.0],[-34.0,259.0]],[[-0.0,49.0],[0.0,127.0],[0.0,138.0],[4.0,497.0],[4.0,502.0],[4.0,506.0]],[[4.0,506.0],[3.0,553.0]],[[3.0,583.0],[3.0,620.0],[3.0,621.0],[2.0,656.0],[2.0,659.0]],[[-123.0,8.0],[-99.0,-47.0],[-87.0,-63.0],[-75.0,-77.0],[-50.0,-90.0],[-2.0,-110.0],[14.0,-104.0],[58.0,-86.0],[84.0,-65.0],[95.0,-45.0],[100.0,-25.0],[102.0,-13.0],[107.0,16.0],[107.0,35.0]],[[23.0,225.0],[23.0,236.0]],[[-347.0,-219.0],[-350.0,-226.0],[-355.0,-238.0]],[[-640.0,258.0],[-630.0,258.0],[-618.0,258.0],[-605.0,258.0],[-513.0,258.0],[-424.0,258.0],[-341.0,258.0],[-129.0,259.0],[-34.0,259.0]],[[-52.0,241.0],[-129.0,241.0],[-224.0,241.0],[-287.0,240.0],[-341.0,240.0],[-428.0,240.0],[-513.0,240.0],[-565.0,239.0],[-604.0,239.0],[-618.0,239.0],[-630.0,239.0],[-640.0,239.0]],[[343.0,-64.0],[320.0,-64.0]],[[425.0,39.0],[425.0,46.0],[431.0,46.0],[433.0,47.0]],[[115.0,251.0],[113.0,52.0]],[[-48.0,-62.0],[-87.0,-63.0]],[[-84.0,35.0],[-75.0,35.0]],[[78.0,35.0],[88.0,35.0]],[[107.0,31.0],[107.0,35.0]],[[-129.0,259.0],[-127.0,411.0]],[[-131.0,140.0],[-129.0,241.0],[-129.0,251.0],[-129.0,259.0]],[[359.0,-18.0],[362.0,-8.0]],[[-636.0,956.0],[-627.0,956.0]],[[-630.0,249.0],[-640.0,249.0]],[[-604.0,484.0],[-512.0,483.0],[-501.0,483.0],[-459.0,482.0],[-460.0,416.0],[-460.0,372.0],[-472.0,372.0],[-471.0,416.0]],[[-591.0,347.0],[-512.0,346.0],[-472.0,345.0],[-472.0,372.0]],[[-510.0,500.0],[-511.0,492.0]],[[-510.0,521.0],[-510.0,516.0]],[[-510.0,516.0],[-510.0,500.0]],[[-511.0,492.0],[-512.0,483.0]],[[-501.0,483.0],[-501.0,477.0]],[[-577.0,377.0],[-577.0,387.0],[-577.0,442.0],[-577.0,452.0],[-538.0,452.0],[-500.0,452.0],[-500.0,416.0],[-500.0,376.0],[-501.0,376.0],[-539.0,377.0],[-570.0,377.0],[-577.0,377.0]],[[-501.0,477.0],[-501.0,470.0]],[[-501.0,470.0],[-501.0,465.0]],[[-501.0,465.0],[-501.0,459.0]],[[-501.0,459.0],[-500.0,452.0]],[[-474.0,416.0],[-482.0,416.0]],[[-482.0,416.0],[-483.0,416.0],[-489.0,416.0]],[[-489.0,416.0],[-500.0,416.0],[-504.0,415.0],[-535.0,414.0]],[[-512.0,340.0],[-512.0,330.0]],[[-566.0,79.0],[-567.0,81.0],[-566.0,140.0],[-566.0,196.0],[-565.0,239.0],[-565.0,249.0]],[[-512.0,346.0],[-512.0,340.0]],[[-292.0,1017.0],[-624.0,1017.0]],[[-577.0,377.0],[-606.0,377.0]],[[-501.0,376.0],[-501.0,371.0]],[[-512.0,330.0],[-512.0,315.0]],[[-482.0,416.0],[-482.0,416.0]],[[-636.0,45.0],[-643.0,90.0],[-649.0,108.0],[-647.0,238.0],[-647.0,244.0],[-647.0,251.0],[-647.0,257.0]]],"water":[[[-552.5,358.2],[-475.0,358.1],[-474.9,415.9],[-474.9,476.9],[-500.9,476.9],[-570.0,476.9],[-570.1,469.6],[-501.0,469.6],[-482.0,469.4],[-481.8,415.9],[-481.9,364.3],[-552.5,364.4],[-552.5,358.2]]],"trees":[[-287.07,87.23],[-36.81,548.48]]}"""


if __name__ == "__main__":
    main()
