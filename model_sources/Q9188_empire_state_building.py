"""
Empire State Building (Q9188), Midtown Manhattan, New York — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Shreve, Lamb & Harmon (William F. Lamb, chief designer, died 1952; Richmond H. Shreve, died 1946;
Arthur Loomis Harmon, died 1958), built 1930–1931 for Empire State Inc. (John J. Raskob, Alfred E. Smith);
opened 1 May 1931. Rights: public domain in the United States (buildings finished before 1 December 1990 have no
architectural-work copyright, Architectural Works Copyright Protection Act 1990); marked "protected" in meta.json
because the repository counts 80 years from the architects' deaths (Lamb 1952, Harmon 1958).

Measurements (see meta.json for the sources):
- OpenStreetMap way 34633854 (the lot, height 443.2, 102 levels) and the building:part ways of the tower, in
  model x/z for heading 299.0 — the Fifth Avenue front (the short side of the lot) faces west-north-west, at
  right angles to the long axis of the lot (119.0°, the Manhattan street grid):
  · relation 10872054: the five-storey base filling the whole lot, 59.5 × 129.5 m (197 × 424 ft);
  · way 137425131: floors 6–20 (setback at the 6th floor, about 17.7 m back from Fifth Avenue and from the east
    end), with the side wings towards 33rd and 34th Streets; top 75 m;
  · way 137425133: floors 21–24, top 90 m;   way 137425128: floors 25–29, top 115 m;
  · way 137425127: the tower shaft, floors 30–71 (setback at the 30th floor), 115 → 255 m, about 41 × 56 m with
    the deep notches in the middle of the 33rd/34th Street faces;
  · way 137425129: floors 72–80, 255 → 290 m;   way 137425125: floors 81–85, 290 → 310 m;
  · way 137425144: the 86th floor, to 320 m (its roof is the open-air observatory, 1,050 ft = 320 m);
  · way 137425142: the glazed 86th-floor observatory block, to 330 m;
  · ways 265932618 / 137425145: the mooring mast and the antenna (octagons about 13 m and 8 m across).
  OSM's setbacks (6th, 21st, 25th, 30th, 72nd, 81st and 86th floors) agree with the published ones (6th, 25th,
  30th, 72nd and 81st floors, en.wikipedia).
- Published heights (en.wikipedia, Empire State Building): roof 1,250 ft = 381 m, top floor (102nd) 1,224 ft =
  373 m, antenna tip 1,454 ft = 443.2 m, 86th-floor observatory 320 m. The OSM tag of the base (17 m) is too low
  for five storeys with the three-storey-high lobby: the base is modelled 21 m high, an estimate (±15 %).
- Mast (332 → 381 m), read on Wikimedia Commons photographs (±1 m): the stepped glass and steel block on the deck, a
  round shaft with dark glazed strips, four stepped wings on its diagonals, the 102nd-floor ring, the open ring above
  it and the cap; then the lattice antenna, thinner in three stages.
- Cladding (from the photographs): Indiana limestone; the windows go in pairs, 5.7 m from pair to pair, between bright
  chrome-nickel mullions that run up the whole height and end in a fan, with aluminium spandrels; fluted limestone
  piers between them. One pane per floor stands for each pair of windows.

Axes (docs/MODEL_SPEC.md): +Y up, the Fifth Avenue front faces +Z (heading 299.0°), +X points to 209° (towards
33rd Street), origin = centroid of the OSM outline of the lot, y = 0 the ground there.

    python model_sources/Q9188_empire_state_building.py   -> models/Q9188/model.glb (+ footprint, triangles)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from meshkit import offset, ring_area  # noqa: E402

# ── OpenStreetMap (© OpenStreetMap contributors, ODbL), model metres for heading 299.0 and origin
#    40.748442, -73.9856588 (tools/osm.py way 34633854 --heading 299) ───────────────────────────────────────
LOT = [(29.73, 64.86), (29.75, -64.64), (-29.73, -64.84), (-29.75, 64.64), (-0.7, 64.73), (4.53, 64.75),
       (26.74, 64.85)]
P131 = [(-18.19, 46.76), (-18.18, 35.49), (-22.59, 35.46), (-22.55, 14.0), (-18.14, 14.03), (-18.12, 8.94),
        (-18.09, -9.2), (-18.08, -14.14), (-22.59, -14.16), (-22.55, -35.6), (-18.07, -35.58), (-18.05, -47.39),
        (23.15, -47.19), (23.13, -35.4), (27.88, -35.38), (27.84, -13.94), (23.14, -13.96), (23.13, -8.9),
        (23.1, 9.22), (23.09, 14.21), (27.89, 14.23), (27.85, 35.71), (23.02, 35.68), (23.0, 46.96)]
P133 = [(-22.55, -35.6), (-18.07, -35.58), (-4.46, -35.51), (-4.47, -33.92), (10.35, -33.85), (10.36, -35.46),
        (23.13, -35.4), (27.88, -35.38), (27.84, -13.94), (23.14, -13.96), (23.13, -8.9), (23.1, 9.22),
        (23.09, 14.21), (27.89, 14.23), (27.85, 35.71), (23.02, 35.68), (9.8, 35.62), (9.8, 34.09), (-4.59, 34.01),
        (-4.59, 35.56), (-18.18, 35.49), (-22.59, 35.46), (-22.55, 14.0), (-18.14, 14.03), (-18.12, 8.94),
        (-18.09, -9.2), (-18.08, -14.14), (-22.59, -14.16)]
P128 = [(-18.05, -27.86), (-11.69, -27.82), (-11.68, -33.97), (-4.47, -33.92), (10.35, -33.85), (16.59, -33.81),
        (16.58, -27.65), (23.17, -27.62), (23.14, -13.96), (23.13, -8.9), (23.1, 9.22), (23.09, 14.21),
        (23.05, 28.12), (16.41, 28.09), (16.4, 34.12), (9.8, 34.09), (-11.87, 33.97), (-11.86, 27.92),
        (-18.18, 27.89), (-18.14, 14.03), (-18.12, 8.94), (-18.09, -9.2), (-18.08, -14.14)]
P127 = [(-18.18, 27.89), (-18.14, 14.03), (-18.12, 8.94), (-11.83, 8.98), (-11.79, -9.16), (-18.09, -9.2),
        (-18.08, -14.14), (-18.05, -27.86), (-11.69, -27.82), (16.58, -27.65), (23.17, -27.62), (23.14, -13.96),
        (23.13, -8.9), (16.98, -8.94), (16.94, 9.19), (23.1, 9.22), (23.09, 14.21), (23.05, 28.12), (16.41, 28.09),
        (-11.86, 27.92)]
P129 = [(16.93, 11.19), (21.09, 11.21), (21.09, 13.99), (21.07, 26.09), (16.42, 26.07), (-11.86, 25.93),
        (-16.16, 25.91), (-16.14, 10.92), (-11.84, 10.94), (-11.83, 8.98), (-11.79, -9.16), (-11.79, -11.2),
        (-16.09, -11.23), (-16.08, -14.13), (-16.06, -25.83), (-11.7, -25.8), (16.58, -25.66), (21.16, -25.64),
        (21.14, -13.81), (21.14, -10.92), (16.99, -10.97), (16.98, -8.94), (16.94, 9.19)]
P125 = [(-9.97, 22.33), (14.98, 22.52), (16.9, 20.68), (16.93, 11.19), (16.94, 9.19), (16.98, -8.94),
        (16.99, -10.97), (17.02, -20.74), (15.36, -22.64), (-9.4, -22.82), (-11.76, -20.34), (-11.79, -11.2),
        (-11.79, -9.16), (-11.83, 8.98), (-11.84, 10.94), (-11.86, 20.24)]
P144 = [(-9.37, 21.34), (14.55, 21.5), (15.9, 20.19), (16.02, -20.16), (14.74, -21.64), (-8.09, -21.8),
        (-10.76, -19.13), (-10.88, 19.71)]
P142 = [(-6.29, 18.36), (11.61, 18.49), (12.92, 17.1), (13.02, -17.12), (11.5, -18.68), (-6.26, -18.79),
        (-7.78, -17.3), (-7.87, 16.82)]
MAST_C = (2.56, -0.45)               # centre of the mast octagons (ways 265932618, 137425145)


BASE, FOUND, DECK, TIP = 21.0, -4.0, 320.0, 443.2
# (outline, bottom, top, floors) — OSM building:part ways
TIERS = [(P131, BASE, 75.0, 15), (P133, 75.0, 90.0, 4), (P128, 90.0, 115.0, 5), (P127, 115.0, 255.0, 42), (P129, 255.0, 290.0, 9)]

ST, MT, AL, GL = "stone", "metal", "steel", "glass"
LIME, LIGHT, SHADE = (0.80, 0.76, 0.69), (0.86, 0.825, 0.755), (0.70, 0.665, 0.60)
GRANITE, ROOF_C = (0.42, 0.40, 0.38), (0.52, 0.49, 0.46)
ALU, CHROME, DULL = (0.42, 0.43, 0.445), (0.87, 0.88, 0.89), (0.60, 0.61, 0.62)
PANE, SHOP = (0.15, 0.18, 0.215), (0.10, 0.11, 0.125)
ANT = (0.36, 0.34, 0.34)
PITCH = 5.7                                            # from one pair of windows to the next
CX, CZ = MAST_C


def inside(x, z, P):
    c = False
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        if (z0 > z) != (z1 > z) and x < (x1 - x0) * (z - z0) / (z1 - z0) + x0:
            c = not c
    return c


def merged(P):
    """The outline without the points in the middle of a straight run."""
    out = []
    for i in range(len(P)):
        a, b, c = np.array(P[i - 1]), np.array(P[i]), np.array(P[(i + 1) % len(P)])
        u, v = b - a, c - b
        if abs(u[0] * v[1] - u[1] * v[0]) / max(np.hypot(*u) * np.hypot(*v), 1e-9) > 0.03:
            out.append(tuple(P[i]))
    return out


def bays(a, b, L):
    """Axes of the pairs of windows along a wall, on a lattice common to every tier."""
    k = 0 if abs(b[0] - a[0]) > abs(b[1] - a[1]) else 1
    if min(abs(b[0] - a[0]), abs(b[1] - a[1])) > 0.05 * L:
        return []
    s = 1 if b[k] > a[k] else -1
    out = []
    for i in range(-14, 15):
        u = ((MAST_C[k] + i * PITCH) - a[k]) * s - L / 2
        if abs(u) <= L / 2 - 2.0:
            out.append(u)
    return out or ([0.0] if L > 4.2 else [])


def hidden(a, b, L, u, y, solid):
    e = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
    t = u + L / 2
    x, z = a[0] + e[0] * t - e[1] * 0.4, a[1] + e[1] * t + e[0] * 0.4
    return any(y0 <= y < y1 and inside(x, z, P) for P, y0, y1, _ in solid)


def fan(u, y, s, w=0.42):
    """The bright fan at the head of the mullions."""
    flat(MT, [(u - 0.35 * s, y), (u + 0.35 * s, y), (u + 1.0 * s, y + 0.9 * s), (u + 0.55 * s, y + 1.35 * s), (u, y + 1.75 * s),
              (u - 0.55 * s, y + 1.35 * s), (u - 1.0 * s, y + 0.9 * s)], CHROME, w)


def column(u, y0, y1, n, w=1.72, head=True):
    """A pair of windows a floor, up the whole tier."""
    top = y1 - (2.6 if head else 0.6)
    rect(AL, u - w, u + w, y0 + 0.3, top, ALU, 0.05)
    h = (y1 - y0) / n
    for i in range(n):
        y = y0 + i * h
        if y + 2.6 > top:
            break
        rect(GL, u - w + 0.12, u + w - 0.12, y + 0.95, min(y + 2.75, top - 0.1), PANE, 0.1)
    for s, d in ((-1, 0.24), (0, 0.24), (1, 0.24)):
        bx(MT, u + s * w - 0.12, u + s * w + 0.12, y0 + 0.2, top + 0.35, 0.0, d, CHROME, "xXZ")
    if head:
        fan(u, top, 0.95, 0.3)


def tower():
    for k, (P, y0, y1, n) in enumerate(TIERS):
        R = merged(P)
        deck(ST, R, y1, ROOF_C)
        above = TIERS[k + 1:k + 2]
        for a, b, L in sides(R):
            with side(a, b):
                rect(ST, -L / 2, L / 2, y0, y1, LIME)
                ax = [u for u in bays(a, b, L) if not hidden(a, b, L, u, (y0 + y1) / 2, TIERS)]
                wide = L > 2.0
                free = [i for i in range(max(1, int(L / 1.4))) if not hidden(a, b, L, -L / 2 + (i + 0.5) * L / max(1, int(L / 1.4)), y1 + 0.5, above)
                        ]
                m = max(1, int(L / 1.4))
                i = 0
                while i < len(free):                                   # the coping where the roof is open
                    j = i
                    while j + 1 < len(free) and free[j + 1] == free[j] + 1:
                        j += 1
                    u0, u1 = -L / 2 + free[i] * L / m, -L / 2 + (free[j] + 1) * L / m
                    # is it the edge of the tier above that goes on in the same plane?
                    e = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
                    t = (u0 + u1) / 2 + L / 2
                    q = (a[0] + e[0] * t + e[1] * 0.5, a[1] + e[1] * t - e[0] * 0.5)
                    if not (above and inside(q[0], q[1], above[0][0])):
                        bx(ST, u0, u1, y1 - 0.9, y1 + 1.1, -0.45, 0.28, LIGHT, "xXzZYy")
                    i = j + 1
                for u in ax:
                    column(u, y0, y1, n)
                ed = [-L / 2 - 1.72] + ax + [L / 2 + 1.72]             # fluted piers between the pairs
                for u0, u1 in zip(ed, ed[1:]):
                    if not wide or not ax:
                        continue
                    w0, w1 = u0 + 1.72 + 0.35, u1 - 1.72 - 0.35
                    if w1 - w0 < 0.5 or hidden(a, b, L, (w0 + w1) / 2, (y0 + y1) / 2, TIERS):
                        continue
                    c = (w0 + w1) / 2
                    q = min((w1 - w0) / 2, 0.62)
                    bx(ST, c - q, c + q, y0, y1 - 1.0, 0.0, 0.32, LIGHT, "xXZ")
                    bx(ST, c - q * 0.42, c + q * 0.42, y0, y1 - 1.5, 0.32, 0.5, LIME, "xXZ")


def crown():
    """Floors 81 to 86: broad piers, three bays a side under bright fans, small windows above."""
    for P, y0, y1 in ((P125, 290.0, 310.0), (P144, 310.0, DECK)):
        R = merged(P)
        deck(ST, R, y1, ROOF_C)
        for a, b, L in sides(R):
            with side(a, b):
                rect(ST, -L / 2, L / 2, y0, y1, LIME)
                bx(ST, -L / 2, L / 2, y1 - 0.6, y1 + 1.2, -0.4, 0.2, LIGHT, "xXzZY")
                n = 5 if L > 30 else 3 if L > 18 else 0
                if not n:
                    if 5 < L:
                        bx(ST, -L / 2 + 0.8, L / 2 - 0.8, y0, y1 - 0.8, 0.0, 0.25, LIGHT, "xXZ")
                    continue
                g = L / n
                for i in range(n):
                    u = -L / 2 + (i + 0.5) * g
                    if y0 < 300:
                        rect(AL, u - 1.5, u + 1.5, y0, y0 + 13.4, ALU, 0.05)
                        for y in (0.9, 4.9, 8.9):
                            rect(GL, u - 1.4, u + 1.4, y0 + y, y0 + y + 2.4, PANE, 0.1)
                        for s in (-1, 0, 1):
                            bx(MT, u + s * 1.5 - 0.13, u + s * 1.5 + 0.13, y0, y0 + 13.6, 0.0, 0.3, CHROME, "xXZ")
                        for s, h in ((-1.1, 2.4), (1.1, 2.4), (-0.55, 4.0), (0.55, 4.0), (0.0, 5.3)):
                            slab(MT, [(u + s - 0.42, y0 + 13.4), (u + s + 0.42, y0 + 13.4), (u + s + 0.42, y0 + 13.0 + h), (u + s, y0 + 13.6 + h), (u + s - 0.42, y0 + 13.0 + h)],
                                 0.0, 0.62 - 0.22 * abs(s), CHROME, back=False, skip=(0,))
                    else:
                        rect(GL, u - 0.7, u + 0.7, y0 + 3.4, y0 + 5.8, PANE, 0.08)
                        slab(ST, [(u - 1.0, y0 + 5.9), (u + 1.0, y0 + 5.9), (u, y0 + 6.9)], 0.0, 0.3, LIGHT, back=False, skip=(0,))
                for i in range(n + 1):
                    u = min(max(-L / 2 + i * g, -L / 2 + 1.0), L / 2 - 1.0)
                    bx(ST, u - 1.0, u + 1.0, y0, y1 + 0.4, 0.0, 0.42, LIGHT, "xXZY")
                    bx(ST, u - 0.4, u + 0.4, y0, y1 + 0.7, 0.42, 0.68, LIME, "xXZY")
    R = offset(merged(P144) if ring_area(merged(P144)) > 0 else merged(P144)[::-1], -0.35)
    for a, b, L in sides(R):                                           # the safety fence of the deck
        with side(a, b):
            n = max(1, int(L / 2.6))
            for i in range(n):
                u = -L / 2 + (i + 0.5) * L / n
                bx(AL, u - 0.06, u + 0.06, DECK + 1.1, DECK + 3.6, -0.06, 0.06, DULL, "xXzZ")
            for y in (1.9, 2.75, 3.6):
                bx(AL, -L / 2, L / 2, DECK + y, DECK + y + 0.07, -0.05, 0.05, DULL, "zZY")


def glazed_block():
    """The stepped glass and steel block on the deck, under the mast."""
    R = merged(P142)
    x0, x1 = min(p[0] for p in R), max(p[0] for p in R)
    z0, z1 = min(p[1] for p in R), max(p[1] for p in R)
    S = [(R, DECK, 324.0)]
    for i, (k, y0, y1) in enumerate(((0.86, 324.0, 326.8), (0.73, 326.8, 329.4), (0.60, 329.4, 332.0))):
        hx = max((x1 - x0) / 2 * (k + 0.16), 7.6)
        hz = max((z1 - z0) / 2 * k, 7.6)
        c = 1.6
        S.append(([(CX - hx + c, CZ - hz), (CX + hx - c, CZ - hz), (CX + hx, CZ - hz + c), (CX + hx, CZ + hz - c), (CX + hx - c, CZ + hz),
                   (CX - hx + c, CZ + hz), (CX - hx, CZ + hz - c), (CX - hx, CZ - hz + c)], y0, y1))
    for P, y0, y1 in S:
        deck(AL, P, y1, DULL)
        for a, b, L in sides(P):
            with side(a, b):
                rect(GL, -L / 2, L / 2, y0 + 0.5, y1 - 0.7, PANE)
                rect(AL, -L / 2, L / 2, y0, y0 + 0.5, DULL, 0.05)
                bx(AL, -L / 2, L / 2, y1 - 0.75, y1 + 0.15, -0.3, 0.22, DULL, "zZYy")
                n = max(1, int(L / 2.4))
                for i in range(n + 1):
                    u = -L / 2 + i * L / n
                    rect(AL, u - 0.1, u + 0.1, y0 + 0.4, y1 - 0.7, CHROME, 0.08)


def mast():
    y0 = 332.0
    prism(MT, 5.15, 5.0, y0, 370.5, DULL, 16, CX, CZ, "")
    for i in range(4):
        with at(90 * i, CX, CZ):                                       # the glazed strips with their mullions
            rect(GL, -2.3, 2.3, y0 + 0.4, 369.6, SHOP, 5.32)
            for u in (-2.35, -1.2, 0.0, 1.2, 2.35):
                bx(MT, u - 0.17, u + 0.17, y0, 370.4, 5.0, 5.62, CHROME, "xXZ")
            bx(MT, -2.6, 2.6, 369.4, 370.4, 4.9, 5.7, CHROME, "xXZy")
        with at(45 + 90 * i - 90, CX, CZ):                             # the four wings, in steps
            prof = [(4.0, y0), (9.4, y0), (9.2, 338.4), (8.7, 339.4), (8.2, 339.4), (8.0, 345.2), (7.5, 346.4), (7.1, 346.4), (6.9, 352.2),
                    (6.4, 353.4), (6.1, 353.4), (5.9, 362.0), (5.2, 366.5), (4.0, 366.5)]
            slab(MT, prof, -0.45, 0.45, CHROME, skip=(0, 12, 13))
            slab(MT, [(4.0, y0), (8.2, y0), (8.0, 337.0), (7.0, 343.5), (6.2, 350.5), (5.4, 358.0), (4.0, 358.0)], -1.35, 1.35, (0.78, 0.79, 0.80), skip=(0, 5, 6))
    lat(MT, [(5.0, 370.4), (5.9, 370.9), (5.9, 371.7), (5.4, 372.0)], CHROME, 24, CX, CZ)
    lat(GL, [(5.25, 372.0), (5.25, 373.9)], PANE, 24, CX, CZ)
    for i in range(12):
        with at(30 * i + 15, CX, CZ):
            rect(MT, -0.13, 0.13, 372.0, 373.9, CHROME, 5.3)
    lat(MT, [(5.4, 373.9), (5.75, 374.2), (5.75, 374.7), (5.2, 375.1), (5.2, 376.0), (5.45, 376.2), (5.45, 376.6), (4.9, 377.0), (4.7, 378.2),
             (5.3, 379.5), (5.5, 379.6), (5.5, 380.2), (5.1, 380.2), (4.3, 379.0), (3.0, 380.4), (1.8, 381.0), (0.0, 381.0)], DULL, 24, CX, CZ)


def antenna():
    def lattice(r0, r1, y0, y1, n):
        for i in range(4):
            with at(90 * i, CX, CZ):
                add(AL, [(-r0, y0, r0), (-r0 + 0.24, y0, r0), (-r1 + 0.24, y1, r1), (-r1, y1, r1)], ANT, (0, 0, 1))
                add(AL, [(r0, y0, r0), (r0 - 0.24, y0, r0), (r1 - 0.24, y1, r1), (r1, y1, r1)], ANT, (0, 0, 1))
                for j in range(n):
                    a, b = j / n, (j + 1) / n
                    ra, rb = r0 + (r1 - r0) * a, r0 + (r1 - r0) * b
                    ya, yb = y0 + (y1 - y0) * a, y0 + (y1 - y0) * b
                    s = 1 if j % 2 else -1
                    P = [(-s * ra, ya, ra), (-s * ra, ya + 0.3, ra), (s * rb, yb, rb), (s * rb, yb - 0.3, rb)]
                    add(AL, P, ANT, (0, 0, 1)); add(AL, P, ANT, (0, 0, -1))
                    Q = [(-rb, yb - 0.1, rb), (rb, yb - 0.1, rb), (rb, yb + 0.1, rb), (-rb, yb + 0.1, rb)]
                    add(AL, Q, ANT, (0, 0, 1)); add(AL, Q, ANT, (0, 0, -1))
    prism(AL, 0.55, 0.5, 381.0, 419.0, ANT, 5, CX, CZ, "")
    lattice(1.45, 1.35, 381.0, 402.0, 8)
    lattice(1.15, 1.05, 402.0, 419.0, 7)
    lattice(0.62, 0.5, 419.8, 434.5, 7)
    prism(AL, 0.3, 0.25, 419.8, 434.5, ANT, 4, CX, CZ, "")
    prism(AL, 1.9, 1.9, 419.0, 419.8, ANT, 8, CX, CZ, "tb")
    prism(AL, 0.24, 0.05, 434.5, TIP, ANT, 5, CX, CZ)
    for a, y0, y1, r in ((40, 390, 402, 2.2), (130, 385, 396, 2.1), (220, 398, 408, 1.9), (310, 404, 415, 1.8), (85, 409, 417, 1.7)):
        with at(a, CX, CZ):                                            # the long white panels of the stations
            prism(MT, 0.24, 0.24, y0, y1, (0.80, 0.80, 0.79), 6, 0, r, "tb")
            bx(AL, -0.06, 0.06, y0 + 1, y0 + 1.15, 0.8, r, ANT, "yYxX")
            bx(AL, -0.06, 0.06, y1 - 1, y1 - 0.85, 0.8, r, ANT, "yYxX")


def base():
    R = merged(LOT)
    deck(ST, R, BASE, ROOF_C)
    for a, b, L in sides(R):
        with side(a, b):
            front, back = (a[1] + b[1]) / 2 > 60, (a[1] + b[1]) / 2 < -60
            mid = 0.0
            if front:
                mid = -(1.9 - (a[0] + b[0]) / 2) if b[0] < a[0] else 1.9 - (a[0] + b[0]) / 2
            hw = 6.4 if front else 0.0 if back else 4.2
            rect(ST, -L / 2, L / 2, 5.6, BASE, LIME)
            rect("sillares", -L / 2, L / 2, FOUND, 0.9, GRANITE, 0.12)
            rect(ST, -L / 2, L / 2, 0.9, 5.6, GRANITE)
            n = int((L - 1.6) / PITCH)
            ax = [(i - (n - 1) / 2) * PITCH for i in range(n)]
            for u in ax:
                if hw and abs(u - mid) < hw + 1.9:
                    continue
                rect(GL, u - 2.35, u + 2.35, 0.9, 4.7, SHOP, 0.06)
                for s in (-2.35, -0.8, 0.8, 2.35):
                    rect(MT, u + s - 0.06, u + s + 0.06, 0.9, 4.7, DULL, 0.1)
                bx(MT, u - 2.4, u + 2.4, 4.7, 5.0, 0.0, 0.3, DULL, "xXZYy")
                for y in (6.7, 10.3, 13.9):
                    for s in (-1.0, 1.0):
                        rect(GL, u + s - 0.72, u + s + 0.72, y, y + 2.2, PANE, 0.05)
                        bx(ST, u + s - 0.85, u + s + 0.85, y - 0.25, y, 0.0, 0.16, LIGHT, "ZYy")
                        rect(AL, u + s - 0.72, u + s + 0.72, y + 1.06, y + 1.16, ALU, 0.08)
                for s in (-1.0, 1.0):
                    rect(GL, u + s - 0.6, u + s + 0.6, 17.6, 19.3, PANE, 0.05)
                bx(ST, u - 0.2, u + 0.2, 6.2, 16.6, 0.0, 0.28, LIGHT, "xXZY")
            for i in range(n + 1):                                     # broad fluted piers
                u = (i - n / 2) * PITCH
                if hw and abs(u - mid) < hw + 0.8 or abs(u) > L / 2 - 0.7:
                    continue
                for s in (-0.42, 0.0, 0.42):
                    bx(ST, u + s - 0.15, u + s + 0.15, 6.0, 16.9, 0.0, 0.3, LIGHT, "xXZY")
            cornice(ST, -L / 2, L / 2, 5.3, 0.7, 0.35, LIGHT)
            cornice(ST, -L / 2, L / 2, 16.9, 0.45, 0.35, LIGHT)
            bx(ST, -L / 2, L / 2, BASE - 0.7, BASE + 1.1, -0.45, 0.3, LIGHT, "xXzZYy")
            if front:
                with at(0, mid):
                    entrance()
            elif not back:
                with at(0, mid):
                    bx(ST, -4.2, 4.2, 0.0, 14.5, 0.0, 0.7, LIGHT, "xXZY")
                    rect(GL, -2.9, 2.9, 0.0, 10.5, SHOP, 0.76)
                    for u in (-2.9, -1.0, 1.0, 2.9):
                        rect(MT, u - 0.09, u + 0.09, 4.6, 10.5, CHROME, 0.8)
                    for y in (6.4, 8.4, 10.5):
                        rect(MT, -2.9, 2.9, y - 0.07, y + 0.07, CHROME, 0.8)
                    bx(MT, -3.4, 3.4, 4.0, 4.6, 0.7, 3.0, CHROME, "xXZYy")


def entrance():
    """The Fifth Avenue front: stepped fluted pylons with the eagles, the tall window and the gilded name."""
    hole = op(0.0, 5.8, 0.0, 15.6, 0.0)
    wall(ST, -6.3, 6.3, 0.0, 23.6, LIGHT, 1.3, [hole])
    recess(ST, hole, 1.1, SHADE, SHOP, 1.3, 1.0, True, GL)
    bx(ST, -6.3, 6.3, 23.0, 23.6, -0.5, 1.3, LIGHT, "xXzY")
    for s in (-1, 1):
        add(ST, [(s * 6.3, 0, 0), (s * 6.3, 0, 1.3), (s * 6.3, 23.6, 1.3), (s * 6.3, 23.6, 0)], LIGHT, (s, 0, 0))
        for i, (u, h) in enumerate(((3.5, 19.0), (4.25, 19.8), (5.0, 19.0), (5.75, 17.8))):
            bx(ST, s * u - 0.3, s * u + 0.3, 0.0, h, 1.3, 1.95 - 0.12 * i, LIGHT, "xXZY")
        slab(ST, [(s * 4.4 - 0.75, 19.8), (s * 4.4 + 0.75, 19.8), (s * 4.4 + 0.65, 21.2), (s * 4.4 + 0.2, 22.2), (s * 4.4 - 0.4, 22.4), (s * 4.4 - 0.7, 21.4)], 1.3, 2.0, LIGHT, back=False)
        rect(GL, s * 1.35 - 0.7, s * 1.35 + 0.7, 17.2, 19.2, PANE, 1.36)
        band(AL, op(s * 1.35, 1.4, 17.2, 19.2, 0.0), 0.12, (0.45, 0.16, 0.14), 1.38)
    for u in (-0.97, 0.97):
        bx(MT, u - 0.14, u + 0.14, 4.6, 15.6, 0.2, 0.55, CHROME, "xXZ")
    for k in range(3):                                                 # leads in lozenges
        u = (k - 1) * 1.95
        for j in range(3):
            y = 5.2 + j * 3.4
            for q in ((u - 0.8, y, u, y + 1.7), (u + 0.8, y, u, y + 1.7), (u, y + 1.7, u - 0.8, y + 3.4), (u, y + 1.7, u + 0.8, y + 3.4)):
                bar(MT, q[:2], q[2:], 0.09, CHROME, 0.26)
    bx(MT, -3.6, 3.6, 4.0, 4.6, 0.3, 4.0, CHROME, "xXZYy")
    for i, w in enumerate((0.5, 0.62, 0.42, 0.2, 0.5, 0.5, 0.0, 0.42, 0.5, 0.55, 0.5, 0.5)):   # EMPIRE STATE
        if w:
            rect("gilt", -3.3 + i * 0.6, -3.3 + i * 0.6 + w * 0.75, 20.6, 21.4, (0.80, 0.62, 0.26), 1.35)


def main():
    for f in (base, tower, crown, glazed_block, mast, antenna):
        f()
    save("Q9188", [[round(x, 1), round(z, 1)] for x, z in offset(LOT if ring_area(LOT) > 0 else LOT[::-1], 1.0)], vary=0.05, freq=0.02, plain=("gilt", "metal"))


if __name__ == "__main__":
    main()
