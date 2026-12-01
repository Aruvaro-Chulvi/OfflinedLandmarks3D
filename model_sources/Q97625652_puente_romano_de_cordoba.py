"""
Puente romano de Córdoba (Q97625652) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the old bridge over the Guadalquivir, the city's only bridge for twenty centuries. Probably first built
under Augustus; rebuilt by the governor al-Samh about 720 and again and again after floods (in the caliphal period,
after 1236, in 1927); restored in 2006–2008. 16 arches (17 at first), some of them pointed, piers with pointed
cutwaters upstream and rounded buttresses downstream. At its city end the Puerta del Puente (1572, Hernán Ruiz III,
a Renaissance gate with Doric columns, Q1105932); in the middle of the downstream parapet the Triunfo de San Rafael
(1651, Bernabé Gómez del Río). The Torre de la Calahorra at the south end is a separate model (Q97625199): the bridge
stops at its face. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 403272673 (man_made=bridge, «Puente Romano»): 289.6 m from the north bank (x −143) to the face of
  the Calahorra (x 146.5), the deck 9.1 m wide in the middle (7.4–8.6 m at the ends, slightly bent), axis at 135.4°;
  the 15 piers seen from above, each with its pointed cutwater upstream (out to 4–11 m) and its rounded buttress
  downstream (out to 3–7 m); the rectangular downstream platform of the Triunfo de San Rafael at x 5.8–12.2. So 16
  arches of 7.6–12.3 m between the piers and the two banks.
- Way 86304862 (Puerta del Puente, building): 16.9 × 8.6 m, its long side at 63.2°, so its bridge face points to 153.2°;
  21 m beyond the north end of the bridge, across the little square.
- IGN MDT05 (tools/terrain.py -> terrain.json): the river at 87 m downstream and 89 m upstream of the bridge (the old
  weir), the square of the Puerta del Puente and the street at the Calahorra at 96 m, the deck at about 97.5 m in the
  middle. y = 0 is 88.0 m (the river under the bridge): the deck runs from +8.0 at the ends to +9.5 in the middle.
- Photos on Commons (heights by proportion, ±10 %): semicircular arches springing about 2 m over the water; the
  cutwaters and buttresses about 4 m high under conical / pyramidal caps reaching 6–6.3 m; parapets about 1.1 m;
  the Puerta del Puente about 13.5 m high: pedestals 2.5 m, four fluted Doric columns of 7.5 m, entablature 2.1 m and
  a segmental crown with the city's arms, a lintelled passage of 4 × 7 m, reliefs between the columns.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the river (88.0 m); the bridge runs along X (+X to 135.4°, south-east,
towards the Calahorra), the downstream (south-west) face faces +Z (225.4°); origin at the centroid of the OSM
outline, on the water under the middle of the bridge.

    python model_sources/Q97625652_puente_romano_de_cordoba.py   -> models/Q97625652/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, extrude, triangulate, fbm, normals, write_glb  # noqa: E402

STONE = np.array((0.80, 0.68, 0.49))      # the golden calcarenite ashlar, cleaned in 2008
STONE_D = np.array((0.70, 0.58, 0.41))    # lower courses, wet and older
VOUSS = np.array((0.84, 0.74, 0.56))
PAVING = np.array((0.66, 0.58, 0.55))     # the pink granite paving of 2008
LIGHT = np.array((0.88, 0.84, 0.75))      # the white stone of the triumph and the gate's sculpture
GATE = np.array((0.83, 0.74, 0.58))
DARK = np.array((0.16, 0.14, 0.12))
FOUND = -3.0
X_NW, X_SE = -143.0, 146.5

# deck edges from the OSM outline: upstream (−z) and downstream (+z)
UP = [(-143, -4.3), (-121, -5.5), (-112.4, -5.0), (-102.6, -4.4), (-93.3, -4.2), (-85, -3.6), (-75.7, -3.3),
      (-64.7, -3.3), (-54.9, -3.2), (-45.5, -3.3), (-35.9, -3.2), (-26.5, -3.3), (-16.1, -3.4), (-5.5, -3.5), (6, -3.4),
      (12.4, -3.2), (23.3, -3.4), (30.6, -3.6), (42.5, -3.4), (48.5, -3.2), (57.6, -3.3), (63.7, -3.4), (73.9, -3.6),
      (82.3, -3.8), (92.3, -4.1), (99.6, -4.2), (109.6, -4.8), (117.4, -5.1), (127.5, -5.6), (146.5, -5.7)]
DOWN = [(-143, -0.1), (-130.3, 2.0), (-122, 2.8), (-114.2, 3.5), (-103, 4.3), (-93.7, 5.1), (-84.8, 5.5), (-75.9, 5.8),
        (-64.1, 5.9), (-54.3, 6.2), (-45.5, 6.0), (-34.2, 6.1), (-26.2, 6.2), (-14.9, 6.1), (-5.1, 6.0), (5.8, 5.8),
        (12.2, 5.8), (23.5, 5.6), (30.6, 5.8), (42.6, 5.9), (49.1, 5.8), (58.4, 5.6), (65.2, 5.6), (74.8, 5.4),
        (83, 4.9), (93, 4.5), (100.7, 4.1), (110.8, 3.9), (119.3, 3.6), (129.6, 3.2), (137.4, 1.8), (146.5, 1.6)]

# the whole OSM outline (way 403272673) in model axes, for the cutwaters and buttresses
OUTLINE = [(-142.3, -4.3), (-141.5, -8.7), (-127.9, -6.7), (-124.9, -11.6), (-121.9, -14.9), (-121.0, -5.5), (-112.4, -5.0),
           (-111.6, -8.0), (-108.8, -11.9), (-105.9, -15.0), (-104.4, -11.9), (-102.9, -7.6), (-102.6, -4.4), (-93.3, -4.2),
           (-92.6, -6.9), (-90.7, -10.0), (-88.2, -13.1), (-86.9, -9.8), (-85.7, -6.6), (-85.0, -3.6), (-75.7, -3.3),
           (-74.3, -6.2), (-72.4, -8.6), (-69.8, -10.7), (-68.0, -8.5), (-66.0, -5.9), (-64.7, -3.3), (-54.9, -3.2),
           (-53.9, -6.7), (-51.7, -10.4), (-49.8, -12.9), (-47.8, -9.2), (-46.3, -6.3), (-45.5, -3.3), (-35.9, -3.2),
           (-35.3, -5.5), (-34.3, -7.6), (-32.9, -9.9), (-31.2, -12.7), (-29.3, -10.3), (-27.9, -7.9), (-26.8, -5.8),
           (-26.5, -3.3), (-16.1, -3.4), (-13.4, -9.8), (-11.1, -13.8), (-8.9, -10.7), (-6.6, -6.9), (-5.5, -3.5),
           (6.0, -3.4), (6.4, -6.0), (9.2, -10.4), (10.6, -8.5), (11.9, -5.7), (12.4, -3.2), (23.3, -3.4), (23.7, -5.0),
           (24.6, -6.9), (26.2, -9.6), (27.8, -8.0), (29.1, -5.7), (29.7, -4.0), (42.5, -3.4), (42.5, -4.5), (43.0, -6.4),
           (43.8, -7.8), (45.1, -8.8), (46.3, -7.9), (47.3, -6.9), (47.8, -6.2), (48.0, -5.3), (48.5, -3.2), (57.6, -3.3),
           (58.0, -5.7), (58.7, -7.1), (60.4, -8.5), (62.1, -7.3), (63.2, -5.6), (63.7, -3.4), (73.9, -3.6), (75.0, -6.3),
           (76.6, -9.0), (77.7, -10.4), (80.5, -7.4), (82.3, -3.8), (92.3, -4.1), (93.4, -7.8), (95.2, -10.8), (96.6, -9.8),
           (98.4, -7.6), (99.6, -4.2), (109.6, -4.8), (110.3, -7.4), (113.1, -10.5), (115.0, -8.8), (116.5, -7.4),
           (117.4, -5.1), (127.5, -5.6), (127.7, -8.6), (130.3, -13.2), (133.6, -10.0), (137.9, -14.1), (138.9, -15.1),
           (141.3, -13.4), (143.7, -11.7), (142.2, -9.1), (140.9, -7.9), (142.2, -5.6), (143.8, -5.6), (145.6, -5.7),
           (145.9, -2.2), (146.5, 1.4), (145.3, 1.7), (144.4, 1.7), (137.4, 1.8), (137.6, 4.2), (137.2, 5.6), (136.7, 6.7),
           (135.9, 7.8), (135.0, 8.5), (134.0, 8.6), (133.0, 8.5), (132.5, 8.2), (132.0, 7.8), (130.7, 6.4), (130.0, 4.7),
           (129.6, 3.2), (119.3, 3.6), (119.0, 4.8), (118.5, 6.1), (117.8, 7.5), (117.0, 8.6), (115.6, 9.7), (114.3, 9.1),
           (113.2, 7.8), (112.2, 6.5), (111.2, 5.0), (110.8, 3.9), (100.7, 4.1), (100.7, 5.3), (99.1, 8.3), (97.9, 10.0),
           (96.7, 9.2), (95.9, 8.5), (95.0, 7.5), (94.0, 6.0), (93.0, 4.5), (83.0, 4.9), (82.7, 6.0), (82.1, 7.3),
           (81.5, 8.4), (80.8, 9.4), (80.0, 10.1), (78.8, 10.3), (78.0, 9.5), (76.9, 8.5), (75.8, 7.1), (75.4, 6.3),
           (74.8, 5.4), (65.2, 5.6), (65.1, 6.8), (64.9, 7.8), (64.3, 8.6), (63.6, 9.3), (62.8, 9.8), (61.6, 10.0),
           (60.5, 9.9), (59.6, 9.3), (59.0, 8.2), (58.6, 7.0), (58.4, 5.6), (49.1, 5.8), (49.0, 6.5), (48.6, 7.5),
           (47.8, 8.4), (46.9, 9.1), (45.8, 9.4), (44.8, 9.3), (44.0, 8.8), (43.6, 8.3), (43.2, 7.7), (42.8, 7.0),
           (42.6, 5.9), (30.6, 5.8), (30.6, 6.9), (30.2, 7.9), (29.7, 8.8), (28.8, 9.5), (28.0, 9.8), (27.1, 9.9),
           (26.4, 9.9), (25.6, 9.5), (24.7, 8.9), (24.1, 8.1), (23.9, 7.5), (23.8, 6.9), (23.5, 5.6), (12.2, 5.8),
           (12.2, 9.4), (6.0, 9.4), (5.8, 5.8), (-5.1, 6.0), (-5.7, 7.9), (-6.9, 10.1), (-8.9, 11.4), (-11.4, 11.3),
           (-13.5, 9.9), (-14.3, 8.1), (-14.9, 6.1), (-26.2, 6.2), (-26.1, 8.1), (-26.3, 9.8), (-27.2, 11.1), (-29.3, 12.1),
           (-30.5, 12.0), (-31.9, 11.5), (-33.4, 10.2), (-34.2, 8.2), (-34.2, 6.1), (-45.5, 6.0), (-45.6, 7.9), (-45.8, 9.4),
           (-46.2, 10.6), (-47.0, 12.2), (-47.9, 13.0), (-49.2, 13.3), (-50.3, 13.1), (-50.9, 12.7), (-51.5, 12.2),
           (-52.4, 11.2), (-53.1, 10.1), (-53.6, 9.2), (-53.9, 8.1), (-54.3, 6.2), (-64.1, 5.9), (-64.2, 6.8), (-64.6, 7.6),
           (-65.2, 8.7), (-66.1, 9.7), (-66.9, 10.5), (-67.8, 11.1), (-69.0, 11.3), (-70.2, 11.3), (-71.6, 11.1),
           (-72.8, 10.5), (-73.9, 9.7), (-74.6, 9.0), (-75.2, 7.9), (-75.6, 6.8), (-75.9, 5.8), (-84.8, 5.5), (-85.2, 6.8),
           (-86.0, 8.0), (-86.7, 8.7), (-87.4, 9.1), (-88.2, 9.4), (-89.0, 9.6), (-90.0, 9.6), (-90.9, 9.3), (-91.7, 8.9),
           (-92.4, 8.2), (-93.1, 7.3), (-93.5, 6.7), (-93.6, 6.1), (-93.7, 5.1), (-103.0, 4.3), (-103.3, 6.1), (-104.0, 7.9),
           (-105.3, 9.5), (-107.2, 10.6), (-108.7, 10.6), (-110.2, 10.4), (-111.5, 9.6), (-112.6, 8.7), (-113.5, 6.8),
           (-113.9, 5.4), (-114.2, 3.5), (-121.9, 2.8), (-122.2, 3.7), (-122.8, 4.5), (-123.6, 5.3), (-124.7, 5.8),
           (-125.7, 5.9), (-126.7, 5.8), (-127.8, 5.4), (-128.6, 4.8), (-129.2, 4.2), (-129.7, 3.6), (-130.0, 2.8),
           (-130.3, 2.0), (-143.0, -0.1)]

# the 16 arches between the banks and the 15 piers (x of their two springings)
ARCHES = [(-140.5, -129.6), (-121.5, -113.9), (-102.8, -93.5), (-85.0, -75.8), (-64.4, -54.6), (-45.5, -34.2),
          (-26.4, -15.0), (-5.3, 5.9), (12.3, 23.4), (30.2, 42.5), (48.8, 58.0), (64.4, 74.3), (82.7, 92.7),
          (100.2, 110.3), (118.4, 128.6), (137.4, 145.0)]
DECK = [(-180.0, 8.0), (X_NW, 8.0), (-100.0, 8.8), (-50.0, 9.3), (0.0, 9.5), (50.0, 9.3), (100.0, 8.8), (X_SE, 8.0)]
PIER_TOP = 4.0                                   # cutwaters and buttresses, then their caps


def interp(tab, x):
    xs, ys = zip(*tab)
    return float(np.interp(x, xs, ys))


def deck(x):
    return interp(DECK, x)


def zu(x):
    return interp(UP, x)


def zd(x):
    return interp(DOWN, x)


def tint(c, v, seed, amp=0.10, freq=0.3):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10):
    m.c = tint(c, m.v, seed, amp)
    return m


def wet(m, seed):
    """Darker near the water, lighter higher up."""
    k = np.clip(0.86 + 0.05 * m.v[:, 1], 0.86, 1.04)[:, None]
    m.c = np.clip(m.c * k, 0, 1)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def prism_xy(poly, z0, z1, c):
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    ring = [tuple(p) for p in pts]
    area = sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = ring[i], ring[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


def bend(m):
    """Body built straight with z in −1..1 across the deck: bend it onto the OSM deck edges."""
    x = m.v[:, 0]
    u = np.interp(x, *zip(*UP)); d = np.interp(x, *zip(*DOWN))
    m.v[:, 2] = (u + d) / 2 + m.v[:, 2] * (d - u) / 2
    return m


def semi(xa, xb, ys, n=16, extra=0.0):
    xc, r = (xa + xb) / 2, (xb - xa) / 2 + extra
    return [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, n + 1)]


def springing(xa, xb):
    r = (xb - xa) / 2
    return min(2.0, deck((xa + xb) / 2) - 1.05 - r)


def loft(P, y0, y1, k, c):
    """A cap over the plan P from y0 up to y1, shrinking towards its centre to the scale k (cone / pyramid)."""
    P = np.asarray(P, float)
    cen = P.mean(0)
    Q = cen + (P - cen) * k
    n = len(P)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    V, F = [], []
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(P[i][0], y0, P[i][1]), (P[j][0], y0, P[j][1]), (Q[j][0], y1, Q[j][1]), (Q[i][0], y1, Q[i][1])]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)] if area > 0 else [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    side = Mesh(V, F, c)
    pts, tris = triangulate([tuple(q) for q in Q])
    top = Mesh([(p[0], y1, p[1]) for p in pts], tris[:, ::-1], c)
    m = merge([side, top])
    # wind every face outwards (away from the centre line of the cap)
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nr = np.cross(b - a, cc - a)
    ctr = (a + b + cc) / 3 - np.array([cen[0], (y0 + y1) / 2, cen[1]])
    inward = np.einsum("ij,ij->i", nr, ctr) < 0
    m.f[inward] = m.f[inward][:, ::-1]
    return m


# ── The body: arches, spandrels, deck, parapets ─────────────────────────────
def body():
    parts = []
    top = [(x, deck(x)) for x in np.arange(X_NW, X_SE, 3.0)] + [(X_SE, deck(X_SE))]
    bot = [(X_SE, FOUND)]
    for xa, xb in reversed(ARCHES):
        ys = springing(xa, xb)
        bot += [(xb, FOUND), (xb, ys)] + semi(xa, xb, ys, 18)[::-1][1:-1] + [(xa, ys), (xa, FOUND)]
    bot.append((X_NW, FOUND))
    m = prism_xy(top + bot, -1.0, 1.0, STONE)
    paint(m, STONE, 3)
    n = normals(m)
    up = n[:, 1] > 0.8
    m.c[up] = tint(PAVING, m.v[up], 4, 0.06)
    parts.append(wet(bend(m), 3))
    # voussoirs, a little proud of the faces
    for k, (xa, xb) in enumerate(ARCHES):
        ys = springing(xa, xb)
        ring = semi(xa, xb, ys, 18, 0.85) + semi(xa, xb, ys, 18)[::-1]
        parts.append(bend(paint(prism_xy(ring, -1.025, 1.025, VOUSS), VOUSS, 10 + k)))
        for x0, x1 in ((xa - 0.45, xa + 0.05), (xb - 0.05, xb + 0.45)):            # imposts
            parts.append(bend(B(x0, x1, ys - 0.3, ys, -1.03, 1.03, VOUSS * 1.03)))
    # string course under the parapets, the parapets with their coping
    xs = np.arange(X_NW, X_SE + 0.01, 3.0)
    for s in (-1, 1):
        band = [(x, deck(x) - 0.55) for x in xs] + [(x, deck(x) - 0.3) for x in xs[::-1]]
        parts.append(bend(prism_xy(band, *sorted((s * 1.0, s * 1.03)), VOUSS)))
        for xa, xb in ((X_NW, 5.8), (12.2, X_SE)) if s > 0 else ((X_NW, X_SE),):
            xx = np.linspace(xa, xb, max(3, int((xb - xa) / 3)))
            wall = [(x, deck(x) - 0.05) for x in xx] + [(x, deck(x) + 0.95) for x in xx[::-1]]
            parts.append(bend(paint(prism_xy(wall, *sorted((s * 0.9, s * 1.0)), STONE * 1.03), STONE * 1.03, 20)))
            cope = [(x, deck(x) + 0.95) for x in xx] + [(x, deck(x) + 1.12) for x in xx[::-1]]
            parts.append(bend(prism_xy(cope, *sorted((s * 0.88, s * 1.01)), VOUSS * 1.04)))
    # modern lamps along the parapets (low, every 15 m)
    for x in np.arange(X_NW + 8, X_SE - 5, 15.0):
        for s in (-1, 1):
            z = (zu(x) + zd(x)) / 2 + s * ((zd(x) - zu(x)) / 2 - 0.6)
            parts.append(cyl(0.09, 0.09, 1.0, DARK * 1.6, 6).T(x, deck(x), z))
    return parts


# ── Cutwaters (upstream) and buttresses (downstream), from the OSM outline ──
def piers():
    parts = []
    pts = OUTLINE
    n = len(pts)
    flags = []
    for x, z in pts:
        if z > zd(x) + 0.25:
            flags.append(1)
        elif z < zu(x) - 0.25:
            flags.append(-1)
        else:
            flags.append(0)
    runs, i = [], 0
    while i < n:
        if flags[i] == 0:
            i += 1; continue
        s, j = flags[i], i
        while j + 1 < n and flags[j + 1] == s:
            j += 1
        runs.append((s, i, j)); i = j + 1
    for k, (s, i, j) in enumerate(runs):
        a, b = pts[i - 1], pts[(j + 1) % n]
        poly = [pts[t] for t in range(i, j + 1)]
        base = lambda x: (zd(x) - 0.5) if s > 0 else (zu(x) + 0.5)
        P = [(a[0], base(a[0]))] + poly + [(b[0], base(b[0]))]
        xmin = min(p[0] for p in P); xmax = max(p[0] for p in P)
        if s > 0 and 5.0 < xmin and xmax < 13.0:           # the platform of the Triunfo de San Rafael
            parts += triunfo(P)
            continue
        c = STONE_D if s < 0 else STONE
        parts.append(wet(paint(extrude(P, FOUND, PIER_TOP, c, top=False), c, 40 + k), 40 + k))
        parts.append(paint(extrude(P, PIER_TOP - 0.3, PIER_TOP, VOUSS, top=False), VOUSS, 60 + k))
        hcap = 2.3 if s < 0 else 2.0
        parts.append(paint(loft(P, PIER_TOP, PIER_TOP + hcap, 0.22, STONE * 0.97), STONE * 0.97, 80 + k))
    return parts


# ── The Triunfo de San Rafael (1651) on its platform in the downstream parapet ──
def triunfo(P):
    parts = []
    yd = deck(9.0)
    parts.append(wet(paint(extrude(P, FOUND, yd - 0.02, STONE, top_c=PAVING), STONE, 90), 90))
    x0, x1 = 5.95, 12.05
    z0, z1 = zd(9.0) - 0.4, 9.25
    for xa, xb, za, zb in ((x0, x1, z1 - 0.4, z1), (x0, x0 + 0.4, z0, z1), (x1 - 0.4, x1, z0, z1)):
        parts.append(B(xa, xb, yd - 0.05, yd + 0.95, za, zb, STONE * 1.03))
        parts.append(B(xa - 0.05, xb + 0.05, yd + 0.95, yd + 1.12, za - 0.05, zb + 0.05, VOUSS * 1.04))
    xc, zc = 9.0, 7.9
    parts.append(B(xc - 1.0, xc + 1.0, yd, yd + 0.5, zc - 1.0, zc + 1.0, LIGHT * 0.95))           # steps
    parts.append(B(xc - 0.75, xc + 0.75, yd + 0.5, yd + 1.6, zc - 0.75, zc + 0.75, LIGHT))           # pedestal
    parts.append(B(xc - 0.5, xc + 0.5, yd + 1.6, yd + 3.6, zc - 0.5, zc + 0.5, LIGHT))                # its shaft
    parts.append(B(xc - 0.68, xc + 0.68, yd + 3.6, yd + 3.85, zc - 0.68, zc + 0.68, LIGHT * 1.03))     # cornice
    y = yd + 3.85                                                                                      # the archangel
    robe = lathe([(0.38, 0.0), (0.34, 0.5), (0.27, 1.2), (0.25, 1.45), (0.2, 1.6), (0.0, 1.65)], LIGHT, 12)
    parts.append(robe.T(xc, y, zc))
    parts.append(sphere(0.14, LIGHT, 10, 6).T(xc, y + 1.78, zc))
    for s in (-1, 1):                                                                                  # wings
        w = Mesh([(0, 0, 0), (s * 0.15, 0.9, -0.05), (s * 0.55, 0.35, -0.2)], [(0, 1, 2), (0, 2, 1)], LIGHT)
        parts.append(w.T(xc, y + 1.0, zc - 0.2))
    parts.append(cyl(0.025, 0.025, 1.9, LIGHT * 0.9, 5).T(xc + 0.4, y, zc + 0.1))                      # staff
    return parts


# ── The Puerta del Puente (1572), across the square at the north end ────────
def puerta_del_puente():
    parts = []
    W, D, Y = 8.45, 4.3, 8.0                  # half width, half depth, the square's level
    body = []
    # the block pierced by the lintelled passage (4.0 × 7.0 m), up to the entablature
    hole = [(-2.0, Y), (-2.0, Y + 7.0), (2.0, Y + 7.0), (2.0, Y)]
    poly = [(-W, Y - 3.0), (-2.0, Y - 3.0)] + hole + [(2.0, Y - 3.0), (W, Y - 3.0), (W, Y + 11.4), (-W, Y + 11.4)]
    body.append(paint(prism_xy(poly, -D + 0.6, D - 0.6, GATE), GATE, 100))
    body.append(B(-2.0, 2.0, Y - 3.0, Y + 0.02, -D, D, PAVING))
    for s in (-1, 1):                         # both faces (the bridge face +z, the city face −z)
        zf = s * (D - 0.6)

        def zb(a, b):
            return sorted((zf + s * a, zf + s * b))

        for xa, xb in ((-W, -2.0), (2.0, W)):
            body.append(B(xa, xb, Y - 3.0, Y + 2.5, *zb(0.0, 0.6), GATE * 0.97))                 # plinth
        for xc in (-7.2, -3.4, 3.4, 7.2):
            body.append(B(xc - 0.85, xc + 0.85, Y, Y + 2.5, *zb(0.0, 0.95), GATE * 1.02))        # pedestals
            body.append(B(xc - 0.95, xc + 0.95, Y + 2.35, Y + 2.55, *zb(0.0, 1.05), GATE * 1.06))
            col = lathe([(0.55, 0.0), (0.55, 0.25), (0.48, 0.35), (0.47, 6.8), (0.6, 6.95), (0.6, 7.3), (0.0, 7.3)], GATE * 1.05, 16)
            body.append(col.T(xc, Y + 2.55, zf + s * 0.55))
            for a in np.linspace(0, 2 * math.pi, 10, endpoint=False):                          # flutes (dark lines)
                body.append(B(-0.03, 0.03, 0.0, 6.2, -0.03, 0.03, GATE * 0.78).T(xc + 0.475 * math.cos(a), Y + 2.9, zf + s * 0.55 + 0.475 * math.sin(a)))
            body.append(B(xc - 0.75, xc + 0.75, Y + 9.85, Y + 10.1, *zb(-0.2, 1.3), GATE * 1.06))  # abacus
        for xa, xb, ya in ((-W, -2.0, Y + 2.5), (2.0, W, Y + 2.5), (-2.0, 2.0, Y + 7.0)):
            body.append(B(xa, xb, ya, Y + 9.85, *zb(0.0, 0.12), GATE))
        # the lintel of the passage in voussoirs, the inscription tablet, the reliefs between the columns
        body.append(B(-2.6, 2.6, Y + 7.0, Y + 7.9, *zb(0.1, 0.3), GATE * 1.08))
        body.append(B(-2.3, 2.3, Y + 8.1, Y + 9.6, *zb(0.1, 0.32), LIGHT * 0.95))
        for xc in (-5.3, 5.3):
            body.append(B(xc - 0.8, xc + 0.8, Y + 6.3, Y + 8.4, *zb(0.1, 0.3), LIGHT * 0.97))
            body.append(sphere(0.45, LIGHT, 8, 5).S(1.0, 1.4, 0.4).T(xc, Y + 7.35, zf + s * 0.32))
        # entablature (architrave, frieze, cornice), stepping out over each pair of columns
        body.append(B(-W, W, Y + 10.1, Y + 10.6, *zb(0.0, 1.35), GATE * 1.04))
        body.append(B(-W, W, Y + 10.6, Y + 11.4, *zb(0.0, 1.3), GATE))
        body.append(B(-W - 0.2, W + 0.2, Y + 11.4, Y + 11.8, *zb(-0.2, 1.6), GATE * 1.07))
        # the segmental crown with the arms, and the broken ends over the outer columns
        crown = [(3.4 * math.cos(a), Y + 11.8 + 1.8 * math.sin(a)) for a in np.linspace(0, math.pi, 13)]
        body.append(prism_xy(crown, *zb(0.2, 1.0), GATE * 1.03))
        body.append(sphere(0.6, LIGHT, 10, 6).S(0.9, 1.1, 0.4).T(0, Y + 12.6, zf + s * 1.0))
        for xc in (-7.2, 7.2):
            body.append(B(xc - 1.0, xc + 1.0, Y + 11.8, Y + 12.3, *zb(0.2, 1.2), GATE * 1.03))
            body.append(sphere(0.35, GATE * 1.05, 8, 5).T(xc, Y + 12.65, zf + s * 0.7))
    # the attic between the two faces
    body.append(B(-W, W, Y + 11.4, Y + 12.0, -D + 0.6, D - 0.6, GATE * 0.98))
    m = merge(body)
    # into the bridge's axes: the gate's bridge face (+z here) points to 153.2°, its centre at (−165.6, −9.25)
    ang = math.atan2(0.952, 0.306)
    m.R(0, ang, 0).T(-165.6, 0.0, -9.25)
    parts.append(m)
    return parts


def main():
    out = ROOT / "models" / "Q97625652"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(body() + piers() + puerta_del_puente())
    tris, size = write_glb(out / "model.glb", [("puente_romano_de_cordoba", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
