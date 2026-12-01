"""
Madraza de Granada (Q4115057), Palacio de la Madraza, the madrasa of Yusuf I, Granada (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the first public madrasa of al-Andalus, founded by the Nasrid sultan Yusuf I (inaugurated 1349); given
to the city council in 1500, which added the Sala de los Caballeros XXIV and turned the oratory into a chapel
(1500–1513); almost rebuilt in the Baroque manner by José de Bada (1722–1729), who gave it the street front with its
painted ashlar and carved window frames; restored by the University of Granada (2006–2011). Public domain.

What is modelled:
- The Baroque front on Calle Oficios, facing the Capilla Real: the grey painted ashlar with its white joints, the
  carved cream window frames, the balconies with their iron railings, the barred windows of the ground floor, the
  portal in its stone frame, the coats of arms, the wooden eaves and the tiled hipped roofs.
- The ranges round the small courtyard (the patio with its pool, the galleries, and the glazed octagonal lantern
  over it, as seen on the orthophoto) and the Nasrid oratory at its back (south-east, the qibla side): the square
  room raised over the roofs, with its octagonal drum and the low tiled dome over the wooden lantern inside.
- Not modelled: the interiors (the mihrab, the plasterwork, the armadura of the Sala de los Caballeros XXIV).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 124074945 (702 m²) and its building:parts ways 1119144768–1119144772 (1–3 levels), in
  model x/z for heading 326.4° (python tools/osm.py way 124074945 --heading 326.4) (© OpenStreetMap contributors,
  ODbL). The patio is the notch of the OSM outline between the parts (x 0–11, z −6.5–4.6); it is included.
- Heights measured on Wikimedia Commons photographs scaled by the OSM widths (±10 %): front eaves 12.5 m (the
  three-storey range 13.3 m), back ranges 9 m and 6 m, the oratory 8.5 m with its dome to 11.6 m.
- PNOA orthophoto (IGN): the roofs, the glazed lantern over the patio, the round dome of the oratory.
- Ground: IGN MDT05: y = 0 is Calle Oficios in front of the portal (684.4 m); the ground rises 2 m towards the back.

Axes (docs/MODEL_SPEC.md): +Y up, the Calle Oficios front faces +Z (heading 326.4°, north-west, towards the Capilla
Real), +X points to 236.4° (south-west). Origin at the centroid of the OSM outline.

    python model_sources/Q4115057_madraza_de_granada.py   -> models/Q4115057/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import GLASS as GLASS_MAT, Mesh, merge, box, cyl, lathe, extrude, cap, triangulate, ring_area, write_glb  # noqa: E402

rng = np.random.default_rng(1349)

ASHLAR = (0.40, 0.41, 0.42)      # the grey painted ashlar of the front
JOINT = (0.86, 0.85, 0.82)
FRAME = (0.86, 0.80, 0.66)       # the cream stone of the window frames and the arms
MARBLE = (0.66, 0.66, 0.64)
WALL = (0.84, 0.80, 0.71)        # the plain walls of the back ranges
TILE = (0.60, 0.45, 0.36)
WOOD = (0.30, 0.19, 0.12)
DARK = (0.10, 0.09, 0.09)
GLASS = (0.20, 0.23, 0.26)
IRON = (0.09, 0.09, 0.10)
PAVE = (0.70, 0.66, 0.58)
WATER = (0.22, 0.33, 0.36)
FOUND = -3.0

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 326.4°) ──────
P68 = [(11.1, -12.69), (11.11, -8.35), (11.14, -6.38), (1.65, -6.46), (1.72, -15.51), (2.9, -15.6), (4.85, -15.75),
       (7.73, -15.5), (12.52, -15.07), (12.5, -12.87)]
P69 = [(1.65, -6.46), (-0.11, -6.47), (-14.37, -6.58), (-14.3, -15.29), (-2.54, -15.19), (1.72, -15.51)]
P70 = [(-0.14, -3.72), (-10.09, -3.67), (-10.2, 3.96), (-11.21, 3.94), (-11.18, 3.46), (-10.92, -1.1), (-16.45, -1.23),
       (-16.5, -6.6), (-14.37, -6.58), (-0.11, -6.47)]
P71 = [(2.63, 12.17), (-9.04, 12.29), (-9.08, 16.57), (-14.99, 16.32), (-14.59, 7.84), (-11.45, 7.97), (-11.21, 3.94),
       (-10.2, 3.96), (-10.09, -3.67), (-0.14, -3.72), (-0.2, 4.53), (2.69, 4.55)]
P72 = [(22.39, 12.18), (2.63, 12.17), (2.69, 4.55), (11.32, 4.63), (11.33, 2.25), (16.54, 2.17), (22.41, 2.09)]
PATIO = [(-0.11, -6.47), (11.14, -6.38), (11.32, 4.63), (-0.2, 4.53)]          # the notch of the outline

Y_FRONT, Y_HALL, Y_BACK, Y_LOW = 12.5, 13.3, 9.0, 6.0
OR_C = (5.8, -10.8)                                                          # the oratory


# ── Helpers ──────────────────────────────────────────────────────────────────
def tone(c, k=1.0, s=0.015):
    return tuple(np.clip(np.asarray(c) * k * (1 + rng.normal(0, s)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ccw(ring):
    return list(ring) if ring_area(ring) > 0 else list(ring)[::-1]


def hip(x0, x1, z0, z1, y0, y1, c):
    """Hipped roof over a rectangle."""
    dx, dz = x1 - x0, z1 - z0
    if dx >= dz:
        h = dz / 2
        a, b = (x0 + h, y1, (z0 + z1) / 2), (x1 - h, y1, (z0 + z1) / 2)
    else:
        h = dx / 2
        a, b = ((x0 + x1) / 2, y1, z0 + h), ((x0 + x1) / 2, y1, z1 - h)
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), a, b]
    if dx >= dz:
        f = [(0, 4, 5), (0, 5, 1), (1, 5, 2), (2, 5, 4), (2, 4, 3), (3, 4, 0)]
    else:
        f = [(0, 4, 1), (1, 4, 5), (1, 5, 2), (2, 5, 3), (3, 5, 4), (3, 4, 0)]
    m = Mesh(V, f, c)
    tri = m.v[m.f]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    m.f[nn[:, 1] < 0] = m.f[nn[:, 1] < 0][:, ::-1]
    return m


def lean(x0, x1, z0, z1, y_lo, y_hi, high_side, c):
    """A single-pitch roof over a rectangle, rising towards high_side ('+x', '-x', '+z', '-z')."""
    def y(x, z):
        t = {"+x": (x - x0) / (x1 - x0), "-x": (x1 - x) / (x1 - x0), "+z": (z - z0) / (z1 - z0), "-z": (z1 - z) / (z1 - z0)}[high_side]
        return y_lo + (y_hi - y_lo) * t
    V = [(x, y(x, z), z) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
    m = Mesh(V, [(0, 2, 1), (0, 3, 2)], c)
    if np.cross(np.subtract(V[2], V[0]), np.subtract(V[1], V[0]))[1] < 0:
        m.f = m.f[:, ::-1]
    return m


def fr(p, n):
    nn = np.array([n[0], 0.0, n[1]], float)
    nn /= np.linalg.norm(nn)
    return np.array([p[0], 0.0, p[1]], float), np.array([nn[2], 0.0, -nn[0]]), nn


def poly_on(F, pts, eps, c):
    o, t, n = F
    pts2, tris = triangulate(pts)
    oo = o + n * eps
    V = np.array([oo + u * t + np.array([0, v, 0]) for u, v in pts2])
    m = Mesh(V, tris, c)
    if len(tris):
        a, b, cc = V[tris[0, 0]], V[tris[0, 1]], V[tris[0, 2]]
        if np.dot(np.cross(b - a, cc - a), n) < 0:
            m.f = m.f[:, ::-1]
    return m


def rect_on(F, s, y0, w, h, eps, c):
    return poly_on(F, [(s - w / 2, y0), (s + w / 2, y0), (s + w / 2, y0 + h), (s - w / 2, y0 + h)], eps, c)


def wbox(F, s, y0, w, h, d0, d1, c):
    """A box on a wall: s along the wall, from d0 to d1 out of it."""
    o, t, n = F
    ctr = o + t * s + n * (d0 + d1) / 2
    m = box(w, h, d1 - d0, c)
    a = math.atan2(-t[2], t[0])
    return m.R(0, a, 0).T(ctr[0], y0, ctr[2])


# ── The Baroque front on Calle Oficios ───────────────────────────────────────
def ashlar(F, u0, u1, y0, y1, eps=0.03):
    """The painted ashlar: grey wall with the white joints (courses of 0.55 m, blocks of 1.1 m, staggered)."""
    ms = [rect_on(F, (u0 + u1) / 2, y0, u1 - u0, y1 - y0, eps * 0.5, tone(ASHLAR, 1.0, 0.01))]
    k = 0
    y = y0 + 0.55
    while y < y1 - 0.2:
        ms.append(rect_on(F, (u0 + u1) / 2, y, u1 - u0, 0.05, eps, JOINT))
        off = 0.55 if k % 2 else 0.0
        u = u0 + 0.6 + off
        while u < u1 - 0.3:
            ms.append(rect_on(F, u, y - 0.55, 0.05, 0.55, eps, JOINT))
            u += 1.1
        y += 0.55
        k += 1
    return ms


def bay(F, s, y_top, portal=False, arms=False):
    """One bay of the front: a barred window (or the portal) below, a balcony window with its carved frame above."""
    ms = []
    if portal:
        ms.append(wbox(F, s, 0.0, 3.6, 5.0, 0.0, 0.35, tone(MARBLE)))                # the marble frame
        ms.append(wbox(F, s, 4.9, 4.2, 0.4, 0.0, 0.55, tone(MARBLE, 1.05)))
        ms.append(wbox(F, s, 5.3, 2.6, 1.1, 0.0, 0.3, tone(FRAME)))                  # the broken pediment
        ms.append(rect_on(F, s, 0.0, 2.3, 4.0, 0.37, WOOD))
    else:
        ms.append(wbox(F, s, 1.0, 1.9, 2.6, 0.0, 0.12, tone(FRAME)))
        ms.append(rect_on(F, s, 1.2, 1.4, 2.2, 0.13, DARK))
        for k in range(6):                                                           # the grille
            ms.append(wbox(F, s - 0.6 + k * 0.24, 1.15, 0.04, 2.3, 0.13, 0.22, IRON))
    # main floor: balcony, window with the carved cream frame and its crest
    y0 = 6.0
    ms.append(wbox(F, s, y0 - 0.25, 2.6, 0.25, 0.0, 0.85, tone(FRAME, 0.97)))       # balcony slab
    ms.append(wbox(F, s, y0 - 0.9, 1.4, 0.65, 0.0, 0.5, tone(FRAME, 0.95)))         # its corbel
    ms.append(wbox(F, s, y0, 2.4, 0.06, 0.78, 0.83, IRON))
    ms.append(wbox(F, s, y0 + 1.0, 2.4, 0.06, 0.78, 0.83, IRON))
    for k in range(9):
        ms.append(wbox(F, s - 1.15 + k * 0.29, y0, 0.03, 1.0, 0.79, 0.82, IRON))
    for d in (-1, 1):
        ms.append(wbox(F, s + d * 1.18, y0, 0.06, 1.05, 0.0, 0.83, IRON))
    ms.append(wbox(F, s, y0, 2.3, 3.3, 0.0, 0.14, tone(FRAME)))
    ms.append(rect_on(F, s, y0, 1.6, 2.9, 0.15, WOOD))
    ms.append(rect_on(F, s, y0 + 0.2, 1.2, 2.4, 0.16, GLASS))
    ms.append(wbox(F, s, y0 + 3.3, 2.7, 0.35, 0.0, 0.3, tone(FRAME, 1.04)))         # lintel cornice
    ms.append(wbox(F, s, y0 + 3.65, 1.2, 0.9, 0.0, 0.2, tone(FRAME, 1.02)))         # crest
    # the little window of the upper storey
    ms.append(wbox(F, s, y_top - 2.4, 1.3, 1.3, 0.0, 0.1, tone(FRAME, 0.98)))
    ms.append(rect_on(F, s, y_top - 2.25, 0.9, 1.0, 0.11, DARK))
    if arms:
        for d in (-1, 1):
            ms.append(wbox(F, s + d * 2.4, 4.3, 1.2, 1.9, 0.0, 0.3, tone(FRAME, 1.05)))
            ms.append(sphere(0.45, tone(FRAME, 1.05), 8, 4).S(1, 1, 0.5).T(*(F[0] + F[1] * (s + d * 2.4) + F[2] * 0.3 + np.array([0, 5.5, 0]))))
    return ms


def front():
    ms = []
    # the long front (z = 12.2) from x −9.0 to 22.4 (the frame runs along +x: u = x)
    F = fr((0.0, 12.30), (0, 1))
    ms += ashlar(F, -9.0, 22.4, 0.0, Y_FRONT - 0.4)
    for x in (20.0, 15.6, 11.2, 7.0, -2.0, -6.6):
        ms += bay(F, x, Y_FRONT)
    ms += bay(F, 2.5, Y_FRONT, portal=True, arms=True)
    ms.append(wbox(F, 6.7, -0.5, 31.4, 0.7, 0.0, 0.25, tone(MARBLE, 0.9)))           # the plinth
    # the projecting range (the Sala de los Caballeros XXIV upstairs) on the south-west end
    F2 = fr((0.0, 16.58), (0, 1))
    ms += ashlar(F2, -15.0, -9.05, 0.0, Y_HALL - 0.4)
    ms += bay(F2, -12.0, Y_HALL)
    ms.append(wbox(F2, -12.0, -0.5, 6.0, 0.7, 0.0, 0.25, tone(MARBLE, 0.9)))
    F3 = fr((-9.03, 0.0), (1, 0))                                                     # its north-east side (u = −z)
    ms += ashlar(F3, -16.5, -12.25, 0.0, Y_HALL - 0.4)
    # the wooden eaves along the front
    for (a, b), y, n in ((((-9.04, 12.29), (22.39, 12.18)), Y_FRONT, (0, 1)),
                         (((-14.99, 16.32), (-9.08, 16.57)), Y_HALL, (0, 1)),
                         (((-9.08, 16.57), (-9.04, 12.29)), Y_HALL, (1, 0))):
        dx, dz = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dz)
        mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        m = box(L, 0.45, 0.9, tone(WOOD)).R(0, math.atan2(-dz, dx), 0).T(mx + n[0] * 0.35, y - 0.45, mz + n[1] * 0.35)
        ms.append(m)
    return ms


# ── Ranges, patio and oratory ────────────────────────────────────────────────
def ranges():
    S, D = [], []
    S.append(extrude(P71, FOUND, Y_FRONT, tone(WALL), top_c=TILE))
    S.append(extrude([(-14.99, 16.32), (-14.59, 7.84), (-11.45, 7.97), (-9.04, 12.29), (-9.08, 16.57)], Y_FRONT - 1,
                     Y_HALL, tone(WALL)))
    S.append(extrude(P72, FOUND, Y_FRONT, tone(WALL), top_c=TILE))
    S.append(extrude(P69, FOUND, Y_BACK, tone(WALL, 0.98), top_c=TILE))
    S.append(extrude(P70, FOUND, Y_LOW, tone(WALL, 0.98), top_c=TILE))
    S.append(extrude(P68, FOUND, Y_LOW, tone(WALL, 0.97), top_c=TILE))
    # tiled roofs
    S.append(hip(-15.0, 22.4, 4.6, 12.3, Y_FRONT, Y_FRONT + 2.6, tone(TILE)))
    S.append(hip(-15.0, -9.1, 7.9, 16.5, Y_HALL, Y_HALL + 2.4, tone(TILE, 0.97)))
    S.append(hip(-10.2, -0.2, -3.7, 6.0, Y_FRONT, Y_FRONT + 2.6, tone(TILE, 0.98)))
    S.append(hip(11.3, 22.4, 2.1, 7.0, Y_FRONT, Y_FRONT + 1.8, tone(TILE, 0.98)))
    S.append(hip(-14.35, 1.68, -15.3, -6.5, Y_BACK, Y_BACK + 2.2, tone(TILE, 0.96)))
    S.append(lean(-16.5, -10.15, -6.6, -1.15, Y_LOW, Y_LOW + 1.2, "+x", tone(TILE, 0.95)))
    S.append(lean(-10.15, -0.15, -6.5, -3.7, Y_LOW, Y_LOW + 1.0, "-z", tone(TILE, 0.95)))
    S.append(lean(1.7, 12.5, -15.6, -6.4, Y_LOW, Y_LOW + 1.0, "+z", tone(TILE, 0.95)))
    return S, D


def patio():
    """The small courtyard: its floor, the pool, the galleries on columns round it and the glazed lantern on top."""
    S, D, G = [], [], []
    x0, x1, z0, z1 = -0.15, 11.25, -6.45, 4.58
    S.append(extrude(PATIO, FOUND, 0.2, tone(PAVE), top_c=PAVE))
    S.append(B(3.2, 8.0, 0.2, 0.32, -2.9, 1.1, tone(FRAME, 0.95)))                  # the pool and its water
    S.append(B(3.5, 7.7, 0.32, 0.36, -2.6, 0.8, WATER))
    # walls round it (the backs of the ranges, and a party wall to the north-east neighbour)
    S.append(B(11.1, 11.35, FOUND, Y_BACK, z0, z1, tone(WALL, 0.97)))
    # galleries with columns on the four sides and their roofs
    for (a0, a1, side) in (((x0, x1), (z1 - 1.8, z1), "+z"), ((x0, x1), (z0, z0 + 1.8), "-z"),
                           ((x0, x0 + 1.8), (z0 + 1.8, z1 - 1.8), "-x"), ((x1 - 1.8, x1), (z0 + 1.8, z1 - 1.8), "+x")):
        S.append(lean(a0[0], a0[1], a1[0], a1[1], 4.6, 5.6, side, tone(TILE, 0.98)))
    for x in np.linspace(x0 + 1.8, x1 - 1.8, 4):
        for z in (z0 + 1.8, z1 - 1.8):
            D.append(cyl(0.15, 0.15, 4.4, tone(MARBLE), 8).T(x, 0.2, z))
    for z in np.linspace(z0 + 1.8, z1 - 1.8, 3)[1:-1]:
        for x in (x0 + 1.8, x1 - 1.8):
            D.append(cyl(0.15, 0.15, 4.4, tone(MARBLE), 8).T(x, 0.2, z))
    for x in (x0 + 1.8, x1 - 1.8):                                                  # the inner walls over the galleries
        S.append(B(x - 0.15, x + 0.15, 4.6, 9.0, z0 + 1.65, z1 - 1.65, tone(WALL, 1.02)))
    for z in (z0 + 1.8, z1 - 1.8):
        S.append(B(x0 + 1.65, x1 - 1.65, 4.6, 9.0, z - 0.15, z + 0.15, tone(WALL, 1.02)))
    # the glazed octagonal lantern over the patio
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    G.append(cap([(x0 + 1.65, z0 + 1.65), (x1 - 1.65, z0 + 1.65), (x1 - 1.65, z1 - 1.65), (x0 + 1.65, z1 - 1.65)], 9.0,
                 tone(WALL, 0.9)))
    G.append(cyl(3.4, 0.25, 1.9, GLASS, seg=8).R(0, math.pi / 8, 0).T(cx, 9.0, cz))
    for k in range(8):
        a = math.pi / 8 + 2 * math.pi * k / 8 + math.pi / 8
        D.append(B(-0.06, 0.06, 0.0, 3.9, -0.06, 0.06, JOINT).R(0, 0, -math.atan2(3.3, 1.9)).R(0, -a, 0).T(
            cx + 3.4 * math.cos(a) * 0.98, 9.0, cz + 3.4 * math.sin(a) * 0.98))
    return S, D, G


def oratory():
    """The Nasrid oratory (1349): a square room raised over the back range, its octagonal drum and low dome."""
    S, D = [], []
    cx, cz = OR_C
    h = 3.6
    S.append(B(cx - h, cx + h, FOUND, 8.5, cz - h, cz + h, tone(WALL, 1.03)))
    S.append(B(cx - h - 0.25, cx + h + 0.25, 8.2, 8.6, cz - h - 0.25, cz + h + 0.25, tone(WOOD)))
    S.append(hip(cx - h - 0.2, cx + h + 0.2, cz - h - 0.2, cz + h + 0.2, 8.6, 9.4, tone(TILE, 0.98)))
    S.append(cyl(2.7, 2.7, 1.2, tone(WALL, 1.05), seg=8).R(0, math.pi / 8, 0).T(cx, 9.0, cz))
    S.append(lathe([(2.95, 0.0), (2.95, 0.2), (2.6, 0.8), (1.9, 1.5), (1.0, 1.9), (0.0, 2.05)], tone(TILE, 1.04), 16).T(cx, 10.2, cz))
    D.append(sphere(0.18, FRAME, 6, 4).T(cx, 12.3, cz))
    for k in range(8):
        b = math.pi / 8 + 2 * math.pi * k / 8 + math.pi / 8
        F = fr((cx + 2.6 * math.cos(b), cz + 2.6 * math.sin(b)), (math.cos(b), math.sin(b)))
        D.append(rect_on(F, 0.0, 9.3, 0.5, 0.65, 0.05, DARK))
    return S, D


def main():
    out = ROOT / "models" / "Q4115057"
    out.mkdir(parents=True, exist_ok=True)
    S, D = ranges()
    s2, d2, glass = patio(); S += s2; D += d2
    s3, d3 = oratory(); S += s3; D += d3
    D += front()
    m = merge(S + D)
    g = merge(glass)
    tris, size = write_glb(out / "model.glb", [("madraza", m), ("lantern_glass", g, {"material": "glass"})],
                           roughness=0.9, materials={"glass": GLASS_MAT})
    allv = np.vstack([m.v, g.v])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
