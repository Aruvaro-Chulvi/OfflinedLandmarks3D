"""
Tiananmen — the Gate of Heavenly Peace, Beijing (Q83973) — the gate of the Imperial City in front of the
Forbidden City, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: first built in 1420 (Ming dynasty, as Chengtianmen, a wooden paifang-like gate), burnt by
lightning in 1457 and rebuilt in 1465 as a gate tower nine bays wide and five deep with a double-eaved
hip-and-gable roof; burnt in 1644, rebuilt from 1645 and renamed Tiananmen on completion in 1651 (Qing
dynasty); taken down and rebuilt to the same design between December 1969 and March 1970 (reinforced concrete
foundations and earthquake-resistant frame; the outward appearance kept, the total height raised from 33.7 m to
34.7 m). Public domain.

What is modelled:
- The red platform (chengtai, 118 × 38.7 m in OpenStreetMap, ~12 m to the terrace, a grey parapet to 12.9 m) on
  its white marble Sumeru base (1.59 m), with its five arched passages through it (the central one the largest,
  for the emperor), the two long red boards on the front face.
- On the terrace: the gate tower on its stone base: an outer colonnade of red columns round the hall (nine bays
  by five, about 57 × 21 m inside, a 3 m corridor round it with a white marble balustrade), red walls with
  lattice doors, the blue-green painted bracket band, the double-eaved hip-and-gable roof (xieshan) of yellow
  glazed tiles with its red gables and ridge-end ornaments; 34.7 m in all. The two small gable-roofed halls at
  the rear corners of the terrace.
- In front: the Outer Golden Water River between stone kerbs and white marble balustrades, its five white
  marble humpback bridges (one for each passage; the central one, the Imperial Way bridge, wider), the two pairs
  of huabiao (carved marble columns with a cloud board and a crouching beast on top, ~11 m: one pair in front of
  the river, one behind the gate) and the two pairs of stone lions by the bridges.
- The red walls of the Imperial City (6 m, yellow-tiled coping) a stretch to each side (to ±150 m), the two
  reviewing stands in front of them, the lawns, the paving up to the kerb of Chang'an Avenue.
- Not modelled: interiors, the ridge beasts, the emblem between the eaves, inscriptions, lamps, flagpoles, the
  small modern booths, the ramps up the rear of the platform, the fountains in the river, Duanmen and the
  Forbidden City to the north (Q80290, its own model), the square to the south, the streets and the terrain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap (© OpenStreetMap contributors, ODbL): relation 8847697 (the platform outline and the
  building:parts of the gate tower: lower roof 65 × 36 m, upper roof 55 × 26 m, upper ridge part 49 × 20 m; the
  two rear halls ways 637830905/6), the river (way 523763740), the five bridges (ways 637833012–637833016), the
  huabiao (nodes 6013096562, 6013107811, 6015523774, 6015524394), the Imperial City walls (ways 685297727,
  685274596), the reviewing stands (ways 257208024/5), lawns (ways 227192158, 477732126), the Chang'an Avenue
  kerb (way 637831971). In the axes of heading 178.0° (the Beijing axis is turned ~2° anticlockwise).
  OSM puts the passages and the bridges ~3.5 m west of the middle of the platform outline and the rear huabiao
  ~10 m west; the gate is symmetric, so all of them are set symmetric about the platform's middle (±4 m).
- Heights: total 34.7 m since 1970 (33.7 m before; zh.wikipedia 天安门), Sumeru base 1.59 m, the tower 57.14 ×
  20.97 m (nine by five bays) with a ~3 m corridor round it, 60 columns (zh.wikipedia); the platform ~12.0 m to
  the terrace and 12.9 m to the parapet, the eaves and arches measured on near-frontal Commons photos scaled by
  the 30 m long boards on the front (zh.wikipedia) and by the OSM width (±0.5 m); the OSM tower parts (35 m to
  the ridge) are scaled by 0.96. The huabiao 11 m (OSM), the Imperial City wall 6 m (OSM).
Colours: purple-red platform and walls, vermilion columns, imperial yellow glazed tiles, blue-green painted
brackets, white marble base, balustrades and bridges, grey brick paving and parapet, the river water.

Axes (docs/MODEL_SPEC.md): +Y up, the main (south) face towards +Z, heading 178.0°; +X points to 88.0° (east).
Origin on the ground at the middle of the platform and the gate tower (OSM relation 8847697 centroid).
The Chinese-roof builder (roof, skirt, body, hall …) is copied from model_sources/Q80290_forbidden_city.py.

    python model_sources/Q83973_tiananmen.py   -> models/Q83973/model.glb (+ triangles and footprint in meta.json)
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

rng = np.random.default_rng(1651)
HEADING = 178.0

# ── Colours ──────────────────────────────────────────────────────────────────
YELLOW = (0.86, 0.64, 0.17)          # imperial yellow glazed tiles
YELLOW_D = (0.72, 0.50, 0.12)        # ridges
GREEN_T = (0.27, 0.48, 0.34)         # green glazed tiles
BLACK_T = (0.19, 0.20, 0.21)         # black glazed tiles (Wenyuan Ge)
GREY_T = (0.42, 0.43, 0.44)          # grey tiles of the service houses
RED = (0.66, 0.17, 0.12)             # vermilion walls and columns
RED_D = (0.44, 0.11, 0.08)           # lattice doors and windows
WALL_RED = (0.56, 0.20, 0.17)        # purple-red palace and city walls
TEAL = (0.17, 0.37, 0.40)            # painted brackets and beams under the eaves
GABLE = (0.60, 0.16, 0.12)           # red gables of the hip-and-gable roofs
MARBLE = (0.90, 0.89, 0.85)
MARBLE_D = (0.79, 0.78, 0.74)
STONE = (0.68, 0.67, 0.64)
BRICK = (0.52, 0.52, 0.51)           # grey brick: the top of the wall, the merlons
PAVE = (0.60, 0.59, 0.56)            # grey brick paving of the courtyards
PAVE_L = (0.76, 0.75, 0.71)          # the stone Imperial Way on the axis
WATER = (0.29, 0.41, 0.42)
LEAF = (0.22, 0.34, 0.17)
LEAF_L = (0.30, 0.42, 0.20)
GRASS = (0.40, 0.47, 0.27)
GOLD = (0.86, 0.68, 0.24)
DARK = (0.09, 0.07, 0.06)

FOUND = -2.5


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


# ── The Chinese roof (copied from Q80290_forbidden_city.py) ─────────────────────────────────────────────────────────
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


# ── Tiananmen ────────────────────────────────────────────────────────────────
# OSM coordinates below are in the axes of heading 178.0° about the centroid of relation 8847697; the model's
# origin is on the gate's axis, DX = 3.5 m west of that centroid (see the docstring), so x_model = x_osm + DX.
DX = 3.5
FLOOR = 12.0                         # the terrace on the platform
PARA = 12.9                          # top of the parapet
HX, HZ = 59.0, 19.35                 # half the platform (118 × 38.7 m)
SUMERU = 1.59                        # white marble Sumeru base
TB = 13.0                            # floor of the gate tower (its stone base on the terrace)
GREY = (0.71, 0.70, 0.67)            # the grey parapet band on top of the platform
BOARD = (0.78, 0.13, 0.10)           # the two long red boards
BOARD_F = (0.86, 0.75, 0.52)
LION_C = (0.80, 0.79, 0.75)
ARCHES = ((0.0, 5.6, 6.2), (13.7, 4.6, 5.2), (-13.7, 4.6, 5.2), (24.8, 4.0, 4.5), (-24.8, 4.0, 4.5))   # x, width, height

RIVER_N = [(-164.2, 39.3), (-115.8, 45.9), (-35.3, 54.8), (25.5, 54.5), (100.2, 46.9), (144.6, 39.7), (159.4, 38.2)]
RIVER_S = [(-164.2, 54.9), (-141.5, 57.4), (-122.2, 61.0), (-98.5, 63.5), (-68.4, 68.0), (-48.0, 69.8), (-34.6, 71.1),
           (25.9, 71.3), (86.9, 64.5), (116.6, 60.2), (144.5, 55.6), (159.1, 53.6)]
STAND_W = [(-146.0, 26.9), (-119.5, 30.4), (-52.0, 31.8)], [(-146.8, 39.8), (-119.8, 43.3), (-52.5, 44.8)]   # back, front
STAND_E = [(42.9, 31.1), (111.1, 30.9), (137.5, 27.4)], [(42.1, 42.6), (110.6, 43.8), (137.6, 40.1)]
LAWNS = [[(55.2, 77.3), (55.3, 70.7), (139.0, 60.1), (138.6, 73.1), (134.5, 77.1)],
         [(-63.2, 72.2), (-63.4, 77.9), (-141.6, 77.4), (-145.2, 74.0), (-145.6, 60.4)]]
XMAX = 150.0                         # how far the model reaches to each side
KERB_Z = 99.4                        # the edge of Chang'an Avenue (OSM way 637831971)


def sx_(P):
    return [(x + DX, z) for x, z in P]


def river_ring():
    n = [(x + DX, z) for x, z in RIVER_N]; s = [(x + DX, z) for x, z in RIVER_S]
    xs = np.arange(-XMAX, XMAX + 0.1, 5.0)
    zn = np.interp(xs, [p[0] for p in n], [p[1] for p in n])
    zs = np.interp(xs, [p[0] for p in s], [p[1] for p in s])
    return [(float(x), float(z)) for x, z in zip(xs, zn)] + [(float(x), float(z)) for x, z in zip(xs[::-1], zs[::-1])]


def river_at(x):
    n = [(px + DX, z) for px, z in RIVER_N]; s = [(px + DX, z) for px, z in RIVER_S]
    return (float(np.interp(x, [p[0] for p in n], [p[1] for p in n])), float(np.interp(x, [p[0] for p in s], [p[1] for p in s])))


def platform():
    """The red platform on its marble Sumeru base, the grey parapet, the terrace, the five arched passages."""
    out = []
    P = rect(-HX, HX, -HZ, HZ)
    # the Sumeru base: front and back interrupted by the passages
    for sz in (1, -1):
        edges = sorted([-HX - 0.25] + [x + s * w / 2 for x, w, _ in ARCHES for s in (-1, 1)] + [HX + 0.25])
        for k in range(0, len(edges), 2):
            x0, x1 = edges[k], edges[k + 1]
            z0, z1 = (HZ - 1.0, HZ + 0.25) if sz > 0 else (-HZ - 0.25, -HZ + 1.0)
            out.append(B(x0, x1, FOUND, SUMERU, z0, z1, MARBLE))
            out.append(B(x0, x1, SUMERU, SUMERU + 0.12, z0 + (0.1 if sz > 0 else 0), z1 - (0 if sz > 0 else 0.1), MARBLE_D))
    for sx in (1, -1):
        x0, x1 = (HX - 1.0, HX + 0.25) if sx > 0 else (-HX - 0.25, -HX + 1.0)
        out.append(B(x0, x1, FOUND, SUMERU, -HZ - 0.25, HZ + 0.25, MARBLE))
    out.append(walls(P, FOUND, 11.5, WALL_RED))
    out.append(walls(offset(P, 0.10), 11.42, 11.6, MARBLE))                     # the white line under the band
    out.append(walls(offset(P, 0.08), 11.6, PARA, GREY))
    Qi = offset(P, -0.8)
    out.append(cap(offset(P, 0.08), PARA, GREY, holes=[Qi]))
    out.append(walls(Qi, FLOOR, PARA, GREY, hole=True))
    out.append(cap(Qi, FLOOR, BRICK))
    # the passages: dark openings on both faces (and the tunnel walls just inside)
    for x, w, h in ARCHES:
        out.append(arch(x, 0, w, h, "+z", HZ))
        out.append(arch(x, 0, w, h, "-z", -HZ))
    # the two long red boards on the front face (30 × 2.2 m inside the frame)
    for cx in (-25.5, 25.5):
        out.append(B(cx - 15.6, cx + 15.6, 7.9, 11.1, HZ - 0.05, HZ + 0.10, BOARD_F))
        out.append(B(cx - 15.1, cx + 15.1, 8.15, 10.85, HZ - 0.05, HZ + 0.16, BOARD))
    return out


def tower():
    """The gate tower: stone base and balustrade, colonnade, red walls, double-eaved hip-and-gable roof."""
    out = []
    BL, BD = 62.0, 30.6
    out.append(B(-BL / 2, BL / 2, FLOOR - 0.2, TB, -BD / 2, BD / 2, MARBLE_D))
    R = rect(-BL / 2 + 0.3, BL / 2 - 0.3, -BD / 2 + 0.3, BD / 2 - 0.3)
    for i in range(4):
        p0, p1 = R[i], R[(i + 1) % 4]
        if abs(p0[1] - p1[1]) < 0.1:                                     # long sides: gaps for the doors in the middle
            for a, b in ((p0[0], -2.6 if p0[0] < 0 else 2.6), (2.6 if p0[0] > 0 else -2.6, p1[0])):
                out += balustrade((a, p0[1]), (b, p0[1]), TB, MARBLE, h=1.0, step=2.8)
        else:
            out += balustrade(p0, p1, TB, MARBLE, h=1.0, step=2.8)
    # lower eaves 65 × 35, inner walls 53 × 21, upper eaves 57.5 × 26.5; the ridge at 32.5, the ornaments to 34.7
    out += hall(0, 0, 0, 65.0, 35.0, TB, 19.2, 32.6, "xieshan", Lb=53.0, Db=21.0, plat=False,
                double=(22.0, 53.0, 21.0, 25.0, 57.5, 26.5), chiwen=True, detail=2)
    # the outer colonnade round the corridor (nine bays by five) and the painted beams on it
    CL, CD = 59.0, 27.0
    xs = np.linspace(-CL / 2, CL / 2, 10); zs = np.linspace(-CD / 2, CD / 2, 6)
    cols = {(round(x, 2), round(z, 2)) for x in xs for z in (zs[0], zs[-1])} | {(round(x, 2), round(z, 2)) for x in (xs[0], xs[-1]) for z in zs}
    for x, z in sorted(cols):
        out.append(cyl(0.42, 0.40, 20.6 - TB, RED, 8, caps=False).T(x, TB, z))
    out.append(walls(rect(-CL / 2 - 0.3, CL / 2 + 0.3, -CD / 2 - 0.3, CD / 2 + 0.3), 19.5, 20.7, TEAL))
    out.append(walls(rect(-CL / 2 - 0.25, CL / 2 + 0.25, -CD / 2 - 0.25, CD / 2 + 0.25), 19.5, 20.7, TEAL, hole=True))
    # corridor ceiling (seen from below through the colonnade)
    out.append(cap(rect(-CL / 2 - 0.3, CL / 2 + 0.3, -CD / 2 - 0.3, CD / 2 + 0.3), 20.6, TEAL, up=False))
    # the two small halls at the rear corners of the terrace (OSM ways 637830905/6)
    for cx in (-44.2, 44.2):
        out.append(B(cx - 7.0, cx + 7.0, FLOOR - 0.2, FLOOR + 0.35, -16.6, -8.6, MARBLE_D))
        out += hall(cx, -12.6, 0, 14.3, 8.6, FLOOR + 0.35, 15.3, 17.9, "gable", plat=False, detail=1)
    return out


def flat_arch(w, h, y0, seg=8):
    """A segmental (elliptic) arch opening, in the (u, y) plane: width w, rising h above y0."""
    return [(w / 2 * math.cos(t), y0 + h * math.sin(t)) for t in np.linspace(math.pi, 0, seg + 1)]


def prof_rail(x, zs, ys, h, th, c):
    """A balustrade rail of thickness th following the bridge profile (zs, ys) at x."""
    V, F = [], []
    lines = [(x - th / 2, 0), (x - th / 2, h), (x + th / 2, h), (x + th / 2, 0)]
    for z, y in zip(zs, ys):
        for xx, dy in lines:
            V.append((xx, y + dy, z))
    n = len(lines)
    for i in range(len(zs) - 1):
        for k in range(n - 1):
            a, b = i * n + k, (i + 1) * n + k
            F += [(a, b, b + 1), (a, b + 1, a + 1)]
    m = Mesh(V, F, c)
    return face_out(m, x, float(np.mean(zs)))


def bridge(cx, w, z0, z1, rise):
    """A white marble humpback bridge along z: deck, sides, balustrades with posts, an arch over the water."""
    out = []
    n = 16
    zs = np.linspace(z0, z1, n + 1)
    zm, L = (z0 + z1) / 2, z1 - z0
    ys = 0.22 + rise * (1 - (2 * (zs - zm) / L) ** 2)
    V = [(cx + sx * w / 2, y, z) for z, y in zip(zs, ys) for sx in (-1, 1)]
    F = [(2 * i, 2 * i + 2, 2 * i + 3) for i in range(n)] + [(2 * i, 2 * i + 3, 2 * i + 1) for i in range(n)]
    out.append(face_up(Mesh(V, F, MARBLE)))
    for sx in (-1, 1):
        x = cx + sx * w / 2
        V = [(x, FOUND, z) for z in zs] + [(x, y, z) for z, y in zip(zs, ys)]
        F = [(i, i + 1, n + 2 + i) for i in range(n)] + [(i, n + 2 + i, n + 1 + i) for i in range(n)]
        out.append(face_out(Mesh(V, F, MARBLE_D), cx, zm))
        xr = cx + sx * (w / 2 - 0.16)
        out.append(prof_rail(xr, zs, ys, 0.85, 0.26, MARBLE))
        for i in range(0, n + 1, 2):
            out.append(B(xr - 0.18, xr + 0.18, ys[i], ys[i] + 1.15, zs[i] - 0.18, zs[i] + 0.18, MARBLE))
        # the arch over the river, a dark opening on the side face
        rn, rs = river_at(cx)
        zc, wa = (rn + rs) / 2, min(9.0, (rs - rn) - 3.0)
        ha = float(np.interp(zc, zs, ys)) - 0.75 - 0.16
        P = flat_arch(wa, ha, 0.16)
        Va = [(x + sx * 0.04, y, zc + u) for u, y in P]
        Fa = [(0, i, i + 1) for i in range(1, len(Va) - 1)]
        out.append(face_out(Mesh(Va, Fa, DARK), cx, zc))
    return out


def huabiao(cx, cz):
    """A marble huabiao: plinth in a small balustraded enclosure, octagonal shaft, cloud board, disc and beast."""
    out = [B(cx - 1.3, cx + 1.3, FOUND, 0.9, cz - 1.3, cz + 1.3, MARBLE)]
    R = rect(cx - 2.6, cx + 2.6, cz - 2.6, cz + 2.6)
    for i in range(4):
        out += balustrade(R[i], R[(i + 1) % 4], 0.1, MARBLE, h=0.9, step=1.7)
    out.append(cyl(0.52, 0.46, 8.6, MARBLE, 8, caps=False).T(cx, 0.9, cz))
    out.append(B(cx - 0.18, cx + 0.18, 7.3, 8.3, cz - 1.25, cz + 1.25, MARBLE))           # the cloud board
    out.append(cyl(0.78, 0.78, 0.35, MARBLE, 10).T(cx, 9.5, cz))                         # the dew plate
    out.append(lathe([(0.45, 0), (0.5, 0.35), (0.42, 0.8), (0.3, 1.05), (0.0, 1.15)], MARBLE_D, 8).T(cx, 9.85, cz))   # the hou
    return out


def lion(cx, cz):
    """A stone lion seated on its pedestal, facing south (+z)."""
    c = LION_C
    out = [B(cx - 0.95, cx + 0.95, FOUND, 0.95, cz - 1.5, cz + 1.5, MARBLE_D),
           B(cx - 1.05, cx + 1.05, 0.95, 1.25, cz - 1.6, cz + 1.6, MARBLE),
           B(cx - 0.9, cx + 0.9, 1.25, 1.55, cz - 1.45, cz + 1.45, MARBLE_D)]
    out.append(B(cx - 0.6, cx + 0.6, 1.55, 2.45, cz - 1.3, cz + 0.1, c))                  # haunches
    out.append(B(cx - 0.55, cx + 0.55, 1.55, 3.05, cz - 0.3, cz + 0.75, c))               # chest and forelegs
    out.append(B(cx - 0.75, cx + 0.75, 2.85, 3.85, cz - 0.2, cz + 0.95, sc(c, 0.03)))     # mane and head
    out.append(B(cx - 0.45, cx + 0.45, 3.1, 3.6, cz + 0.95, cz + 1.25, c))                # muzzle
    out.append(lathe([(0.32, 0), (0.36, 0.3), (0.0, 0.62)], c, 8).T(cx + 0.55, 1.55, cz + 0.95))   # ball / cub under a paw
    return out


def stand(back, front):
    """A reviewing stand: red walls and grey tiers rising from the front (south) to the back."""
    out = []
    back = sx_(back); front = sx_(front)
    for k, h in enumerate((1.3, 2.1, 2.9, 3.7)):
        f = 1 - k / 4
        fr = [(bx + (fx - bx) * f, bz + (fz - bz) * f) for (bx, bz), (fx, fz) in zip(back, front)]
        P = back + fr[::-1]
        out.append(walls(P, FOUND, h, WALL_RED))
        out.append(cap(P, h, GREY))
    return out


def site():
    out, wat = [], []
    rv = river_ring()
    wat.append(cap(rv, 0.15, WATER))
    out.append(walls(rv, FOUND, 0.35, STONE, hole=True))
    out.append(cap(offset(rv, 0.45), 0.35, STONE, holes=[rv]))
    bridges = [(0.0, 9.8, 41.8, 82.9, 1.7), (14.0, 7.8, 44.8, 80.0, 1.45), (-14.0, 7.8, 44.8, 80.0, 1.45),
               (24.8, 6.4, 45.2, 79.6, 1.35), (-24.8, 6.4, 45.2, 79.6, 1.35)]
    for b in bridges:
        out += bridge(*b)
    on_bridge = lambda x: any(abs(x - cx) < w / 2 + 0.6 for cx, w, *_ in bridges)
    for a, b, nrm in ring_edges(rv):
        if abs(a[0] - b[0]) < 0.5:                       # the cut ends of the river at ±XMAX
            continue
        p0 = (a[0] + nrm[0] * 0.25, a[1] + nrm[1] * 0.25); p1 = (b[0] + nrm[0] * 0.25, b[1] + nrm[1] * 0.25)
        xs = np.linspace(p0[0], p1[0], 6); zs = np.linspace(p0[1], p1[1], 6)
        for i in range(5):                                # split at the bridges
            xm = (xs[i] + xs[i + 1]) / 2
            if not on_bridge(xm):
                out += balustrade((xs[i], zs[i]), (xs[i + 1], zs[i + 1]), 0.35, MARBLE, h=1.0, step=2.4, posts=(i % 2 == 0))
    # paving: in front up to the avenue's kerb (round the platform), behind the platform to the north
    front = [(-XMAX - 1, 15.0), (-HX, 15.0), (-HX, HZ), (HX, HZ), (HX, 15.0), (XMAX + 1, 15.0), (XMAX + 1, KERB_Z), (-XMAX - 1, KERB_Z)]
    out.append(cap(front, 0.08, PAVE, holes=[offset(rv, 0.45)]))
    out.append(cap(rect(-HX - 3, HX + 3, -46.0, -HZ), 0.08, PAVE))
    out.append(cap(rect(-5.0, 5.0, -46.0, -HZ), 0.11, PAVE_L))                         # the stone way on the axis
    out.append(cap(rect(-5.0, 5.0, HZ, 41.8), 0.11, PAVE_L))
    out.append(cap(rect(-5.0, 5.0, 82.9, KERB_Z), 0.11, PAVE_L))
    out.append(B(-XMAX - 1, XMAX + 1, FOUND, 0.22, KERB_Z, KERB_Z + 0.35, STONE))      # the kerb of Chang'an Avenue
    for P in LAWNS:
        out.append(cap(sx_(P), 0.14, GRASS))
    # the Imperial City walls to each side, the reviewing stands in front of them
    for s in (-1, 1):
        out += pwall((s * HX, 16.4), (s * XMAX, 16.4), 5.75, th=2.9)
    out += stand(*STAND_W) + stand(*STAND_E)
    # huabiao: one pair in front of the river, one behind the gate (OSM nodes, set symmetric about the axis)
    for cx, cz in ((-47.3, 78.5), (47.3, 78.5), (-26.3, -33.0), (26.3, -33.0)):
        out += huabiao(cx, cz)
    # the two pairs of stone lions by the bridges
    for cx, cz in ((-7.4, 38.5), (7.4, 38.5), (-33.0, 85.0), (33.0, 85.0)):
        out += lion(cx, cz)
    return out, wat


def main():
    out_dir = ROOT / "models" / "Q83973"
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = platform() + tower()
    ground, wat = site()
    parts = [("gate", merge(gate)), ("site", merge(ground)), ("water", merge(wat), {"material": "water"})]
    for _, m, *_ in parts:
        compact(_drop_degenerate(m))
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.85, materials={"water": {"metallic": 0.3, "roughness": 0.15}})
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}")
    for name, m, *_ in parts:
        print(f"  {name}: {m.tris:,}")
    fp = [(-XMAX - 1.5, KERB_Z + 1.0), (XMAX + 1.5, KERB_Z + 1.0), (XMAX + 1.5, 13.5), (HX + 3.5, 13.5), (HX + 3.5, -46.5),
          (-HX - 3.5, -46.5), (-HX - 3.5, 13.5), (-XMAX - 1.5, 13.5)]
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in fp]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
