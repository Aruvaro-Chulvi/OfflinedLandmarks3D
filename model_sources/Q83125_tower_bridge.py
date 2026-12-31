"""
Tower Bridge (Q83125), London — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The bridge: architect Sir Horace Jones (died 1887), engineer Sir John Wolfe Barry (died 1918), with Henry Marc
Brunel; after Jones's death George D. Stevenson gave the towers their Victorian Gothic stone dress. Built
1886–1894, opened 30 June 1894. Public domain (see meta.json "rights").

Measurements (see meta.json for the sources):
- OpenStreetMap relation 5641637 (Tower Bridge, Q83125), its building:parts, and the bridge outline way
  378541210. Heading from the centres of the two towers (ways 367652791 and 367652787, 80.5 m apart on a
  bearing of 22.9°; the long axis of the bridge outline is 22.6–23.3°). In model axes: the deck 19–20 m wide
  (x −9.8…9.3), the inner faces of the main towers and the ends of the walkways at z ±36.2, the tower bodies
  10.5 m along the bridge (z 36.2…46.7) and 20 m across, with small round corner turrets reaching z 35.0 and
  47.9; the walkways x −9.8…−5.5 and 5.0…9.2 at 40–45 m; the piers with rounded cutwaters 45 m across
  (x ±23) and ~20 m along the bridge (z 31…51); the tower roofs: a pyramidal roof 47–65 m, a gable across the
  river faces 39–54 m and one across the road faces 47–57 m; the abutment towers at z −142.6…−135.4 and
  134.7…141.7, 22.5 m across, 22 m of stone and a hipped roof to 30 m; the deck parts 7–9 m; the ends of the
  bridge outline at z −157.5 and +163.5.
- Wikipedia (en) «Tower Bridge»: towers 213 ft (65 m) high; central span 200 ft (61 m) between the piers;
  side suspension spans 270 ft (82 m); total length 940 ft (290 m); piers 185 × 70 ft (56 × 21 m, the size
  set by the Act, foundations included); walkways 143 ft (44 m) above high water, each cantilevered 55 ft
  (16.8 m) from its tower with girders spanning 120 ft (36.6 m) between the cantilever ends — so the tower
  faces are 70.1 m apart (OSM 72.4 m); clearance 29 ft (8.8 m) above Trinity high water with the bascules
  closed; deck 60 ft (18.3 m) between parapets, 49 ft (14.9 m) across the opening span; Cornish granite and
  Portland stone over the steel frame; the blue and white paint (restored in 2008–2012; red, white and blue
  only from 1977).
- EU-DEM 25 m via OpenTopoData along the axis: the river at 2.5 m, the north bank (Tower Hill side) 8–11 m
  above the water at z 120…160, the south bank (Shad Thames side) 4–5.5 m above the water at z −140…−160.
- Storeys, windows, turrets, the road arch (11 m wide, apex 17.8 m), the crescent-shaped chains and the lattice of
  the bascules: read on Wikimedia Commons photographs from the south bank and from the roadway, scaled with the
  heights above (±0.5–1 m). The abutment towers are more simplified than the main ones.
- Estimated: the roadway at 10.0 m over the river spans and the grades to the ends (7.4 m south, 11.0 m north, ±1 m).

Axes (docs/MODEL_SPEC.md): +Y up; +Z points along the bridge towards the north bank (the City, the Tower of
London side; heading 22.9°), +X points to 292.9° (west-north-west, upstream). A bridge has no main façade:
the axis was chosen so that the model runs along +Z. Origin at the middle of the opening span, on the water,
half-way between the two tower centres: y = 0 is the Thames at high water (the DEM water level, 2.5 m, is
taken as y = 0; mean high water springs at Tower Pier is about 1 m higher — within the ±1 m of the road
levels). meta.json gives "ground": "keep", so the banks at the two ends (4–11 m above the water) stay as
they are, and the abutments and approaches go down to y = −4 into them; the piers go down to y = −6.

    python model_sources/Q83125_tower_bridge.py   -> models/Q83125/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

GRAN = (0.60, 0.58, 0.54)               # the rough granite of the walls
PORT = (0.76, 0.735, 0.685)             # Portland stone dressings
SHADE = (0.48, 0.465, 0.435)
PIERC, WET = (0.55, 0.53, 0.49), (0.30, 0.31, 0.27)
SLATE = (0.40, 0.435, 0.41)
BLUE, NAVY, WHITE = (0.40, 0.62, 0.72), (0.17, 0.27, 0.46), (0.84, 0.86, 0.86)
ASPH, WALK, LINE = (0.25, 0.25, 0.265), (0.58, 0.57, 0.54), (0.86, 0.86, 0.82)
GLASS, DARK, GOLD = (0.13, 0.15, 0.18), (0.07, 0.07, 0.075), (0.80, 0.63, 0.28)
MA, SI, PZ, SL = "mamposteria", "arenisca", "pizarra", "steel"

Z_PIER, Z_PB = 30.5, 51.5               # faces of the piers
Z0, Z1, TX = 36.2, 46.7, 9.6            # walls of the main towers
Z_A0, Z_A1 = 135.0, 142.2               # abutment towers
Z_S, Z_N = -160.0, 163.5
W_MAIN, W_SIDE, CH_X = 7.45, 9.15, 9.75
WK_X, WK_HW = 7.4, 2.0
ROAD = [(Z_S, 7.4), (-Z_A1, 8.4), (-Z_PB, 10.0), (Z_PB, 10.0), (Z_A1, 10.6), (Z_N, 11.0)]
DEEP, BANK = -6.0, -4.0


def road_y(z):
    return float(np.interp(z, [p[0] for p in ROAD], [p[1] for p in ROAD]))


def beam(p, q, w, h, c, mat=SL, faces="tbsS"):
    """A straight bar from p to q, w wide on the level and h deep."""
    p, q = np.array(p, float), np.array(q, float)
    t = (q - p) / np.linalg.norm(q - p)
    a = np.cross([0, 1, 0], t)
    a = np.array([1.0, 0, 0]) if np.linalg.norm(a) < 1e-6 else a / np.linalg.norm(a)
    b = np.cross(t, a)
    for k, n, m, hw, hh in (("t", b, a, h, w), ("b", -b, a, h, w), ("s", a, b, w, h), ("S", -a, b, w, h)):
        if k in faces:
            o, e = n * hw / 2, m * hh / 2
            add(mat, [tuple(v) for v in (p + o - e, p + o + e, q + o + e, q + o - e)], c, tuple(n))


# ── Piers ────────────────────────────────────────────────────────────────────
def pier(s):
    za, zb = sorted((s * Z_PIER, s * Z_PB))
    zc, hz, X = (za + zb) / 2, (zb - za) / 2, 15.5
    for y0, y1, c in ((DEEP, 1.6, WET), (1.6, 9.3, PIERC), (9.3, 9.9, PORT)):
        e = 0.25 if c is PORT else 0.0
        for k in range(4):
            hw, d = (X, hz) if k % 2 == 0 else (hz, X)
            with at(k * 90, 0, zc):
                rect("sillares", -hw - e, hw + e, y0, y1, c, d + e)
    deck("sillares", [(-X - 0.25, za - 0.25), (X + 0.25, za - 0.25), (X + 0.25, zb + 0.25), (-X - 0.25, zb + 0.25)], 9.9, PORT)
    for q in (-1, 1):                                      # the cutwaters, with their half-cone tops
        P = [(X, -9.0), (18.6, -8.0), (21.2, -5.2), (22.8, 0.0), (21.2, 5.2), (18.6, 8.0), (X, 9.0)]
        P = [(q * x, zc + z) for x, z in P]
        for a, b in zip(P, P[1:]):
            m = ((a[0] + b[0]) / 2 - q * 14, (a[1] + b[1]) / 2 - zc)
            for y0, y1, c in ((DEEP, 1.6, WET), (1.6, 3.6, PIERC)):
                add("sillares", [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], c, (m[0], 0, m[1]))
            add("sillares", [(a[0], 3.6, a[1]), (b[0], 3.6, b[1]), (q * X, 7.2, zc)], PIERC, (m[0], 6, m[1]))
        # the control cabins and the railing over the end of the pier
        for z in (zc - 7.0, zc + 7.0):
            with at(0, q * 13.0, z):
                bx("madera", -1.9, 1.9, 9.9, 10.7, -1.9, 1.9, BLUE, "xXzZ")
                bx("glass", -1.8, 1.8, 10.7, 12.2, -1.8, 1.8, GLASS, "xXzZ")
                bx("madera", -2.2, 2.2, 12.2, 12.6, -2.2, 2.2, (0.36, 0.33, 0.30), "xXzZYy")
        for y in (10.5, 11.0):
            beam((q * X, y, za), (q * X, y, zb), 0.07, 0.07, BLUE)
        for k in range(8):
            z = za + (zb - za) * k / 7
            beam((q * X, 9.9, z), (q * X, 11.05, z), 0.08, 0.08, BLUE, faces="tbsS")


# ── Main towers ──────────────────────────────────────────────────────────────
def lights(u, y0, y1, n, w=0.8, w0=0.0, head=0.35, t=0.18, mat=SI):
    """A Tudor window: n lights with pointed heads, a transom, white dressings with their quoins."""
    W = n * w + (n + 1) * t
    a, b = u - W / 2, u + W / 2
    rect("glass", a, b, y0, y1, GLASS, w0 + 0.05)
    for i in range(n + 1):
        x = a + i * (w + t)
        bx(mat, x, x + t, y0, y1, w0, w0 + 0.2, PORT, "xXZ")
    for i in range(n):
        x = a + t + i * (w + t)
        flat(mat, [(x, y1), (x, y1 - head), (x + w / 2, y1), (x, y1)][:3], PORT, w0 + 0.16)
        flat(mat, [(x + w, y1), (x + w / 2, y1), (x + w, y1 - head)], PORT, w0 + 0.16)
    m = (y0 + y1) / 2
    rect(mat, a, b, m - 0.09, m + 0.09, PORT, w0 + 0.17)
    bx(mat, a - 0.12, b + 0.12, y1, y1 + 0.28, w0, w0 + 0.32, PORT, "xXyYZ")
    bx(mat, a - 0.12, b + 0.12, y0 - 0.25, y0, w0, w0 + 0.3, PORT, "xXyYZ")
    for k in range(int((y1 - y0) / 0.75)):                 # quoins
        if k % 2 == 0:
            for q, x in ((-1, a), (1, b)):
                p, r = sorted((x, x + q * 0.42))
                rect(mat, p, r, y0 + k * 0.75, y0 + (k + 1) * 0.75, PORT, w0 + 0.06)


def balcony(u, w, y0, y1, d=0.9, w0=0.0):
    """A pierced balcony on corbels."""
    bx(SI, u - w / 2, u + w / 2, y0, y0 + 0.3, w0, w0 + d, PORT, "xXyYZ")
    bx(SI, u - w / 2, u + w / 2, y1 - 0.22, y1, w0 + d - 0.3, w0 + d, PORT, "xXyYZz")
    n = max(2, int(w / 0.75))
    for i in range(n + 1):
        x = u - w / 2 + 0.1 + i * (w - 0.2) / n
        bx(SI, x - 0.09, x + 0.09, y0 + 0.3, y1 - 0.2, w0 + d - 0.22, w0 + d - 0.04, PORT, "xXZ")
    for i in range(n):
        x = u - w / 2 + 0.1 + (i + 0.5) * (w - 0.2) / n
        ring(SI, x, (y0 + y1) / 2, 0.14, 0.26, PORT, w0 + d - 0.1, 6)
    for i in range(3):
        x = u + (i - 1) * (w / 2 - 0.4)
        for (a, ya), (b, yb) in (((d, y0), (d * 0.55, y0 - 0.55)), ((d * 0.55, y0 - 0.55), (0, y0 - 1.0))):
            add(SI, [(x - 0.25, ya, w0 + a), (x + 0.25, ya, w0 + a), (x + 0.25, yb, w0 + b), (x - 0.25, yb, w0 + b)], SHADE, (0, -0.6, 1))
        for q in (-1, 1):
            add(SI, [(x + q * 0.25, y0, w0), (x + q * 0.25, y0, w0 + d), (x + q * 0.25, y0 - 0.55, w0 + d * 0.55), (x + q * 0.25, y0 - 1.0, w0)], SHADE, (q, 0, 0))


def gablet(u, w, y0, ye, yt, d, w0, n, wy0, wy1):
    """A gable that stands over the parapet: windows, blind tracery, crockets and its little roof behind."""
    a, b = u - w / 2, u + w / 2
    flat(SI, [(a, y0), (b, y0), (b, ye), (u, yt), (a, ye)], PORT, w0)
    for q, x in ((-1, a), (1, b)):
        add(SI, [(x, y0, w0), (x, y0, w0 - d), (x, ye, w0 - d), (x, ye, w0)], SHADE, (q, 0, 0))
        add(PZ, [(x, ye, w0 - 0.3), (u, yt - 0.35, w0 - 0.3), (u, yt - 0.35, w0 - d - 2.5), (x, ye, w0 - d)], SLATE, (q, 1, 0))
        bar(SI, (x, ye), (u, yt), 0.32, PORT, w0 + 0.16)
        for k in range(1, 5):
            t = k / 5
            px, py = x + (u - x) * t, ye + (yt - ye) * t
            bx(SI, px - 0.13, px + 0.13, py + 0.08, py + 0.45, w0 - 0.2, w0 + 0.12, PORT, "xXZY")
        pinnacle(SI, x, w0 - 0.15, ye - 0.6, 0.32, 1.5, PORT, gab=False)
    lights(u, wy0, wy1, n, 0.85, w0)
    for i in (-1, 0, 1):
        ring(SI, u + i * 0.8, wy1 + 0.95 + (0.6 if i == 0 else 0), 0.25, 0.42, PORT, w0 + 0.1, 8)
    lat(SI, [(0.14, yt - 0.2), (0.12, yt + 0.6), (0.34, yt + 0.8), (0.1, yt + 1.05), (0.0, yt + 1.5)], PORT, 6, u, w0 - 0.15)


def turret(x, z):
    """A corner turret: slim shaft, the corbel petals, the wider upper shaft and its spire with a cross."""
    c = np.array(PORT) * 0.93
    r = 1.62
    prism(SI, r + 0.25, r + 0.25, 9.8, 12.0, PORT, 8, x, z, turn=22.5)
    prism(SI, r, r, 12.0, 34.6, c, 8, x, z, turn=22.5)
    prism(SI, r, r + 0.42, 34.6, 36.6, SHADE, 8, x, z, turn=22.5)
    prism(SI, r + 0.42, r + 0.42, 36.6, 51.0, c, 8, x, z, turn=22.5)
    for y in (13.6, 22.6, 29.6, 38.8, 47.4):
        d = 0.42 if y > 36 else 0.0
        prism(SI, r + d + 0.18, r + d + 0.18, y, y + 0.35, PORT, 8, x, z, turn=22.5)
    prism(SI, r + 0.42, r + 0.85, 51.0, 51.5, PORT, 8, x, z, turn=22.5)
    prism(PZ, r + 0.85, 0.16, 51.5, 58.4, SLATE, 8, x, z, turn=22.5)
    lat(SI, [(0.28, 58.2), (0.3, 58.7), (0.09, 58.9), (0.09, 60.9)], PORT, 6, x, z)
    bx(SI, x - 0.5, x + 0.5, 59.8, 60.05, z - 0.08, z + 0.08, PORT)
    bx(SI, x - 0.08, x + 0.08, 59.8, 60.05, z - 0.5, z + 0.5, PORT)
    for k in range(8):
        with at(k * 45, x, z):
            w = (r + 0.42) * math.cos(math.pi / 8)
            rect(SI, -0.35, 0.35, 48.4, 50.4, SHADE, w + 0.03)
            band(SI, op(0, 0.7, 48.4, 50.4, 0.3), 0.12, PORT, w + 0.09, True, n=2)


def main_tower(s):
    zc, hz = s * (Z0 + Z1) / 2, (Z1 - Z0) / 2
    S0, S1, S2, S3, TOP = 22.4, 29.6, 38.8, 47.4, 48.2
    for k in range(4):
        road = k % 2 == 0
        hw, d = (TX, hz) if road else (hz, TX)
        with at(k * 90, 0, zc):
            A = [op(0, 11.0, 9.8, 17.8, 4.9)] if road else []
            small = [op(q * 7.0, 1.3, 9.8, 12.6, 0.5) for q in (-1, 1)] if road else [op(0, 1.5, 9.9, 12.4, 0.6)]
            for u0, u1, al in ((-hw, -5.9, small[:1]), (-5.9, 5.9, A), (5.9, hw, small[1:])) if road else ((-hw, hw, small),):
                wall(MA, u0, u1, 9.0, S1, GRAN, d, al, n=8)
            for o in small:
                recess(SI, o, 0.6, PORT, DARK, d, n=8)
                band(SI, o, 0.25, PORT, d + 0.08, n=8)
            rect(MA, -hw, hw, S1, TOP, GRAN, d)
            for y in (13.6, S0, S1, S2, S3):
                if y > 14 or not road:
                    cornice(SI, -hw, hw, y, 0.35, 0.22, PORT, d)
            if road:
                for i in range(4):                          # the stepped mouldings of the arch
                    e = 0.38 * i
                    o = op(0, 11.0 + 2 * e, 9.8, 17.8 + e, 4.9 + e * 0.8)
                    band(SI, o, 0.38, PORT if i % 2 == 0 else SHADE, d + 0.1 + 0.1 * i, n=8)
                rect(SI, -hw, hw, S0 - 1.1, S0, PORT, d + 0.05)
                for i in range(15):
                    u = (i - 7) * 1.06
                    bx(SI, u - 0.22, u + 0.22, S0 - 0.85, S0 - 0.1, d, d + 0.4, PORT, "xXyZ")
                lights(0, S0 + 1.1, S0 + 4.8, 4, 0.82, d, 0.4)
                for q in (-1, 1):
                    lights(q * 3.75, S0 + 1.1, S0 + 3.9, 2, 0.75, d)
                    ni = op(q * 6.1, 0.9, S0 + 1.2, S0 + 3.6, 0.45)
                    flat(SI, shape(ni, 0, 3), SHADE, d + 0.03)
                    band(SI, ni, 0.22, PORT, d + 0.18, True, n=3)
                    lat(SI, [(0.35, S0 + 0.2), (0.6, S0 + 1.0), (0.3, S0 + 1.2), (0.28, S0 + 2.6), (0.0, S0 + 3.0)], PORT, 6, q * 6.1, d + 0.15)
                    flat(SI, [(q * 6.1 - 0.8, S0 + 3.6), (q * 6.1 + 0.8, S0 + 3.6), (q * 6.1, S0 + 5.2)], PORT, d + 0.2)
                balcony(0, 4.6, S1 - 1.0, S1 + 0.7, 0.95, d)
                g = op(0, 3.7, S1 + 0.9, S1 + 5.3, 1.75)
                flat("glass", shape(g, 0, 6), GLASS, d + 0.05)
                band(SI, g, 0.45, PORT, d + 0.2, n=6)
                for x in (-0.93, 0.0, 0.93):
                    rect(SI, x - 0.08, x + 0.08, g[2], g[3] - (0.35 if x else 0.0), PORT, d + 0.14)
                for y in (g[2] + 1.4, g[2] + 2.7):
                    rect(SI, -1.85, 1.85, y - 0.07, y + 0.07, PORT, d + 0.13)
                for q in (-1, 1):
                    lights(q * 5.1, S1 + 1.3, S1 + 3.8, 2, 0.7, d)
                balcony(0, 4.8, S2 + 1.5, S2 + 3.1, 0.95, d)
                for x in (-3.6, -1.25, 1.25, 3.6):
                    lights(x, S2 + 3.3, S2 + 6.4, 2, 0.72, d)
                gablet(0, 5.6, S3, 52.6, 56.8, 3.4, d + 0.25, 4, 49.0, 52.2)
            else:
                rect("glass", -2.0, 2.0, 14.6, 19.6, GLASS, d + 0.04)
                for i in range(6):
                    x = -2.0 + i * 0.8
                    bx(SI, x - 0.1, x + 0.1, 14.4, 19.8, d, d + 0.2, PORT, "xXZ")
                for y in (14.4, 16.0, 17.6, 19.4):
                    rect(SI, -2.3, 2.3, y, y + 0.4, PORT, d + 0.22)
                bx(SI, -0.95, 0.95, 14.2, 20.6, d, d + 0.45, PORT, "xX")
                rect("glass", -0.8, 0.8, 14.6, 20.2, GLASS, d + 0.45)
                for x in (-0.95, -0.1, 0.75):
                    rect(SI, x, x + 0.2, 14.2, 20.6, PORT, d + 0.5)
                flat(SI, [(-1.2, 20.4), (1.2, 20.4), (0, 21.9)], PORT, d + 0.5)
                lights(0, S0 + 1.2, S0 + 4.4, 4, 0.72, d)
                flat(SI, [(-0.6, S0 + 4.7), (0.6, S0 + 4.7), (0, S0 + 6.1)], PORT, d + 0.25)
                lights(-1.25, S1 + 2.0, S1 + 4.6, 2, 0.72, d)
                lights(1.25, S1 + 2.0, S1 + 4.6, 2, 0.72, d)
                rect(SI, -hw, hw, 36.0, 37.2, PORT, d + 0.3)
                for i in range(9):
                    u = (i - 4) * 0.95
                    bx(SI, u - 0.2, u + 0.2, 35.3, 36.1, d, d + 0.32, SHADE, "xXyZ")
                balcony(0, 3.4, S2 + 1.5, S2 + 3.1, 0.95, d)
                lights(0, S2 + 3.3, S2 + 6.4, 4, 0.78, d)
                gablet(0, 4.0, S3, 52.0, 55.4, 3.4, d + 0.25, 3, 49.0, 51.6)
            h2 = 2.9 if road else 2.1                      # battlements on each side of the gable
            for q in (-1, 1):
                a_, b_ = sorted((q * h2, q * (hw - 1.6)))
                rect(SI, a_, b_, TOP, TOP + 0.7, PORT, d + 0.2)
                merlons(SI, a_, b_, TOP + 0.7, 0.75, 0.75, 0.6, 0.4, PORT, d + 0.2)
    for x in (-TX + 0.6, TX - 0.6):
        for z in (zc - hz + 0.5, zc + hz - 0.5):
            turret(x, z)
    # the passage
    with at(0, 0, zc):
        o = op(0, 11.0, 9.8, 17.8, 4.9)
        P = shape(o, 0, 8)
        for a, b in zip(P, P[1:] + P[:1]):
            if a[1] < 9.9 and b[1] < 9.9:
                continue
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            add(SI, [(a[0], a[1], -hz), (b[0], b[1], -hz), (b[0], b[1], hz), (a[0], a[1], hz)], SHADE, (-m[0], 12.5 - m[1], 0))
        for z in (-3.4, 0.0, 3.4):
            band(SL, op(0, 10.6, 9.8, 17.5, 4.8), 0.0 + 0.25, BLUE, z, n=8)
    # the steep slate roof, its lead platform and the gilded crown
    lo = [(-TX + 0.4, zc - hz + 0.4), (TX - 0.4, zc - hz + 0.4), (TX - 0.4, zc + hz - 0.4), (-TX + 0.4, zc + hz - 0.4)]
    hi = [(-1.9, zc - 1.2), (1.9, zc - 1.2), (1.9, zc + 1.2), (-1.9, zc + 1.2)]
    for i in range(4):
        a, b, c, d = lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]
        up(PZ, [(a[0], TOP, a[1]), (b[0], TOP, b[1]), (c[0], 61.0, c[1]), (d[0], 61.0, d[1])], SLATE)
    with at(0, 0, zc):
        bx(SI, -2.2, 2.2, 61.0, 61.9, -1.5, 1.5, (0.33, 0.33, 0.31), "xXzZyY")
        for q in (-1, 1):
            for x in (-2.0, -0.7, 0.7, 2.0):
                lat("gilt", [(0.12, 61.9), (0.1, 62.9), (0.2, 63.1), (0.0, 63.6)], GOLD, 5, x, q * 1.35)
            bar("gilt", (-2.0, 62.6), (2.0, 62.6), 0.12, GOLD, q * 1.35)
        lat("gilt", [(1.5, 61.9), (1.0, 62.8), (0.35, 64.2), (0.3, 65.0), (0.12, 65.2), (0.1, 67.2)], GOLD, 6)
        bx("gilt", -0.5, 0.5, 66.2, 66.4, -0.06, 0.06, GOLD)


# ── Walkways ─────────────────────────────────────────────────────────────────
def walkways():
    A = Z0 + 0.2
    for q in (-1, 1):
        x = q * WK_X
        with at(0, x, 0):
            bx(SL, -WK_HW, WK_HW, 40.0, 40.35, -A, A, (0.42, 0.50, 0.54), "xXyY")
            bx(SL, -WK_HW - 0.15, WK_HW + 0.15, 40.35, 41.3, -A, A, BLUE, "xX")
            bx("glass", -WK_HW + 0.35, WK_HW - 0.35, 41.2, 44.3, -A, A, (0.34, 0.42, 0.47), "xX")
            bx(SL, -WK_HW - 0.15, WK_HW + 0.15, 44.0, 44.5, -A, A, BLUE, "xXyY")
            bx(SL, -WK_HW + 0.3, WK_HW - 0.3, 44.5, 45.0, -A, A, (0.62, 0.64, 0.65), "xXY")
            for i in range(17):                            # lattice of the underside
                z = -A + (i + 0.5) * 2 * A / 17
                beam((-WK_HW, 39.95, z - 2), (WK_HW, 39.95, z + 2), 0.2, 0.1, WHITE, faces="b")
                beam((WK_HW, 39.94, z - 2), (-WK_HW, 39.94, z + 2), 0.2, 0.1, WHITE, faces="b")
        for e in (-1, 1):
            with at(90 * e, x + e * (WK_HW + 0.15), 0):
                n = 8
                g = 2 * A / n
                for i in range(n + 1):
                    u = min(max(-A + i * g, -A + 0.4), A - 0.4)
                    bx(SL, u - 0.4, u + 0.4, 40.35, 44.7, -0.2, 0.18, BLUE, "xXZY")
                for i in range(n):
                    a, m = -A + i * g + 0.4, 4
                    k = (g - 0.8) / m
                    for j in range(m):
                        for y0, y1 in ((41.3, 44.0), (44.0, 41.3)):
                            bar(SL, (a + j * k, y0), (a + (j + 1) * k, y1), 0.2, WHITE if y0 < y1 else BLUE, 0.0 if y0 < y1 else -0.05)
                        rect(SL, a + j * k + 0.15, a + (j + 1) * k - 0.15, 40.55, 41.1, WHITE, 0.03)
                if q == e:                                 # the arms of the City in the middle
                    flat(SL, [(-1.1, 40.4), (1.1, 40.4), (1.1, 45.2), (0, 46.3), (-1.1, 45.2)], BLUE, 0.3)
                    flat("gilt", [(-0.6, 42.0), (0, 41.3), (0.6, 42.0), (0.6, 44.2), (-0.6, 44.2)], (0.72, 0.52, 0.42), 0.36)
                    lat("gilt", [(0.4, 45.6), (0.3, 46.3), (0.0, 47.1)], GOLD, 6, 0, 0.1)
        for z in (-A, A):                                  # stone corbels under the ends
            with at(0 if z < 0 else 180, x, z):
                slab(SI, [(-1.5, 37.6), (1.5, 37.6), (1.8, 40.0), (-1.8, 40.0)], 0.0, 0.9, PORT)
    for z, c in ((-9.0, (0.70, 0.16, 0.18)), (9.0, WHITE)):
        beam((WK_X, 45, z), (WK_X, 51.5, z), 0.1, 0.1, WHITE)
        add("plaster", [(WK_X, 50.0, z), (WK_X, 50.0, z + 2.3), (WK_X, 51.4, z + 2.3), (WK_X, 51.4, z)], c, (1, 0, 0))
        add("plaster", [(WK_X - 0.03, 50.0, z), (WK_X - 0.03, 50.0, z + 2.3), (WK_X - 0.03, 51.4, z + 2.3), (WK_X - 0.03, 51.4, z)], c, (-1, 0, 0))


# ── Deck ─────────────────────────────────────────────────────────────────────
def ribbon(x0, x1, zs, dy, c, mat="stone"):
    for a, b in zip(zs, zs[1:]):
        up(mat, [(x0, road_y(a) + dy, a), (x1, road_y(a) + dy, a), (x1, road_y(b) + dy, b), (x0, road_y(b) + dy, b)], c)


def edge(x, zs, y0, y1, n, c, mat=SL):
    """A vertical strip at x that follows the road."""
    for a, b in zip(zs, zs[1:]):
        add(mat, [(x, road_y(a) + y0, a), (x, road_y(b) + y0, b), (x, road_y(b) + y1, b), (x, road_y(a) + y1, a)], c, (n, 0, 0))


def stations(z0, z1, step):
    k = sorted([z0, z1] + [p[0] for p in ROAD if z0 < p[0] < z1])
    return [float(v) for a, b in zip(k, k[1:]) for v in np.linspace(a, b, max(1, int(round((b - a) / step))) + 1)[:-1]] + [z1]


def parapet(x, z0, z1):
    """The dark blue parapet with its white pierced panels, seen from both sides."""
    zs = stations(z0, z1, 30)
    for q in (-1, 1):
        edge(x + q * 0.14, zs, 0.1, 1.4, q, NAVY)
        n = int((z1 - z0) / 2.4)
        g = (z1 - z0) / n
        for i in range(n):
            a, b = z0 + (i + 0.13) * g, z0 + (i + 0.87) * g
            ya, yb, w = road_y(a), road_y(b), x + q * 0.17
            add(SL, [(w, ya + 0.5, a), (w, yb + 0.5, b), (w, yb + 1.12, b), (w, ya + 1.12, a)], WHITE, (q, 0, 0))
            m = (a + b) / 2
            for e in (-1, 1):
                c = m + e * (b - a) / 4
                y = road_y(c)
                add(SL, [(w + q * 0.02, y + 0.81, c - 0.33), (w + q * 0.02, y + 0.6, c), (w + q * 0.02, y + 0.81, c + 0.33), (w + q * 0.02, y + 1.02, c)], NAVY, (q, 0, 0))
    ribbon(x - 0.2, x + 0.2, zs, 1.42, BLUE, SL)


def decks():
    for z0, z1, hw in ((Z_S, -Z_PIER, W_SIDE), (-Z_PIER, Z_PIER, W_MAIN), (Z_PIER, Z_N, W_SIDE)):
        zs = stations(z0, z1, 60)
        k = 5.2
        ribbon(-k, k, zs, 0.0, ASPH)
        for q in (-1, 1):
            ribbon(*sorted((q * k, q * hw)), zs, 0.18, WALK)
            edge(q * k, zs, 0.0, 0.18, -q, WALK, "stone")
        for z in np.arange(z0 + 1.5, z1 - 3.5, 6.0):
            ribbon(-0.08, 0.08, [z, z + 3.0], 0.03, LINE)
    for s in (-1, 1):
        # one leaf of the opening span: lattice girders under the edges, plain ones inside
        n = 8
        P = []
        for i in range(n + 1):
            t = i / n
            P.append((s * Z_PIER * t, 10.0 - 0.4, 10.0 - 0.4 - 1.0 - 3.6 * t ** 1.7))
        for x in (-W_MAIN, W_MAIN):
            for (za, ta, ba), (zb, tb, bb) in zip(P, P[1:]):
                beam((x, ba, za), (x, bb, zb), 0.5, 0.45, BLUE)
                beam((x, ta, za), (x, ba, za), 0.35, 0.3, BLUE)
                beam((x, ta - 0.2, za), (x, bb, zb), 0.3, 0.3, BLUE) if ta - ba > 1.2 else None
            edge(x + (0.26 if x > 0 else -0.26), sorted([0.0, s * Z_PIER]), -0.9, 0.12, 1 if x > 0 else -1, BLUE)
        for x in (-2.6, 2.6):
            for (za, ta, ba), (zb, tb, bb) in zip(P, P[1:]):
                for q in (-1, 1):
                    add(SL, [(x + q * 0.2, ba, za), (x + q * 0.2, bb, zb), (x + q * 0.2, tb, zb), (x + q * 0.2, ta, za)], np.array(BLUE) * 0.8, (q, 0, 0))
        add(SL, [(-W_MAIN, 9.45, 0), (W_MAIN, 9.45, 0), (W_MAIN, 9.45, s * Z_PIER), (-W_MAIN, 9.45, s * Z_PIER)], NAVY, (0, -1, 0))
        # the side span: plate girders and floor beams
        za, zb = sorted((s * Z_PB, s * Z_A0))
        zs = stations(za, zb, 45)
        for q in (-1, 1):
            edge(q * (W_SIDE + 0.45), zs, -1.6, 0.1, q, NAVY)
            edge(q * (W_SIDE + 0.5), zs, -0.25, 0.1, q, BLUE)
            for a, b in zip(zs, zs[1:]):
                add(SL, [(q * 8.4, road_y(a) - 1.6, a), (q * 8.4, road_y(b) - 1.6, b), (q * (W_SIDE + 0.45), road_y(b) - 1.6, b), (q * (W_SIDE + 0.45), road_y(a) - 1.6, a)], NAVY, (0, -1, 0))
        for a, b in zip(zs, zs[1:]):
            add(SL, [(-W_SIDE, road_y(a) - 0.6, a), (W_SIDE, road_y(a) - 0.6, a), (W_SIDE, road_y(b) - 0.6, b), (-W_SIDE, road_y(b) - 0.6, b)], NAVY, (0, -1, 0))
        for z in np.arange(za + 2.75, zb, 5.5):
            beam((-W_SIDE, road_y(z) - 1.0, z), (W_SIDE, road_y(z) - 1.0, z), 0.35, 0.9, np.array(NAVY) * 1.15, faces="bsS")
        for q in (-1, 1):
            parapet(q * (W_SIDE + 0.3), za, zb)
            parapet(q * (W_MAIN + 0.1), *sorted((0.0, s * (Z_PIER + 0.2))))
        for z in np.arange(Z_PB + 8.0, Z_A0 - 2.0, 15.0):
            for x in (-W_SIDE + 0.4, W_SIDE - 0.4):
                y = road_y(s * z) + 0.18
                lat("hierro", [(0.2, y), (0.1, y + 0.8), (0.07, y + 4.0), (0.2, y + 4.2)], (0.13, 0.19, 0.25), 5, x, s * z)
                lat("plaster", [(0.16, y + 4.2), (0.3, y + 4.55), (0.16, y + 4.95), (0.0, y + 5.1)], (0.88, 0.86, 0.78), 6, x, s * z)


# ── The chains ───────────────────────────────────────────────────────────────
def chains():
    U = Z_A0 - Z1
    K = 0.66 * U                                           # the low pin where the long and the short chain meet
    long_ = lambda e: (lambda u: 12.9 + 27.4 * (1 - u / K) ** e)  # noqa: E731
    short = lambda e: (lambda u: 12.9 + 8.4 * ((u - K) / (U - K)) ** e)  # noqa: E731
    for s in (-1, 1):
        for x in (-CH_X, CH_X):
            for f, g, a, b, n in ((long_(1.42), long_(2.35), 0.0, K, 11), (short(1.15), short(2.1), K, U, 6)):
                u = np.linspace(a, b, n + 1)
                pt = lambda h, v: (x, float(h(v)), s * (Z1 - 0.4 + v))  # noqa: E731,B023
                for i in range(n):
                    beam(pt(f, u[i]), pt(f, u[i + 1]), 0.75, 0.55, BLUE)
                    beam(pt(g, u[i]), pt(g, u[i + 1]), 0.75, 0.55, BLUE)
                    if i:
                        beam(pt(f, u[i]), pt(g, u[i]), 0.3, 0.3, WHITE)
                    if 0 < i < n - 1:
                        beam(pt(f, u[i]), pt(g, u[i + 1]), 0.22, 0.22, WHITE) if i % 2 else beam(pt(g, u[i]), pt(f, u[i + 1]), 0.22, 0.22, WHITE)
                    if i and g(u[i]) - road_y(s * (Z1 + u[i])) > 1.7:
                        p = pt(g, u[i])
                        beam(p, (x, road_y(p[2]) + 1.3, p[2]), 0.2, 0.2, WHITE)
            with at(90 if x > 0 else -90, x, s * (Z1 - 0.4 + K)):
                disc(SL, 0, 12.9, 0.75, (0.62, 0.17, 0.16), 0.42, 12)
                ring(SL, 0, 12.9, 0.7, 1.0, BLUE, 0.45, 12)
            z0, z1 = s * Z_A1, s * (Z_A1 + 13.5)           # the backstays behind the abutment towers
            y1 = road_y(z1)
            beam((x, 21.0, z0), (x, y1 + 0.9, z1), 0.75, 0.55, BLUE)
            beam((x, 18.9, z0), (x, y1 + 0.3, s * (Z_A1 + 11.0)), 0.75, 0.55, BLUE)


# ── Abutment towers and approaches ───────────────────────────────────────────
def abutment(s):
    zc, hz, X, T = s * (Z_A0 + Z_A1) / 2, (Z_A1 - Z_A0) / 2, 10.6, 22.0
    yr = road_y(zc)
    o = op(0, 11.4, yr - 0.1, yr + 7.8, 4.6)
    for k in range(4):
        road = k % 2 == 0
        hw, d = (X, hz) if road else (hz, X)
        with at(k * 90, 0, zc):
            wall(MA, -hw, hw, BANK, T, GRAN, d, [o] if road else [], n=7)
            rect("sillares", -hw, -5.8 if road else hw, BANK, yr, PIERC, d + 0.1)
            if road:
                rect("sillares", 5.8, hw, BANK, yr, PIERC, d + 0.1)
                for i in range(3):
                    e = 0.38 * i
                    band(SI, op(0, 11.4 + 2 * e, yr - 0.1, yr + 7.8 + e, 4.6 + 0.8 * e), 0.38, PORT if i % 2 == 0 else SHADE, d + 0.1 + 0.08 * i, n=7)
                for u in (-7.6, 7.6):
                    lights(u, yr + 8.6, yr + 10.8, 2, 0.6, d)
                gablet(0, 4.4, T - 2.0, 24.2, 27.0, 2.6, d + 0.25, 3, 21.4, 23.6)
                for q in (-1, 1):
                    a, b = sorted((q * 2.3, q * (hw - 1.3)))
                    merlons(SI, a, b, T + 0.5, 0.7, 0.75, 0.6, 0.4, PORT, d + 0.15)
            else:
                lights(0, yr + 1.6, yr + 4.2, 2, 0.6, d)
                lights(0, yr + 7.4, yr + 10.0, 3, 0.6, d)
                merlons(SI, -hw + 1.2, hw - 1.2, T + 0.5, 0.7, 0.75, 0.6, 0.4, PORT, d + 0.15)
            cornice(SI, -hw, hw, T - 0.2, 0.7, 0.3, PORT, d)
            cornice(SI, -hw, hw, yr + (8.9 if road else 6.0), 0.3, 0.2, PORT, d) if not road else None
    with at(0, 0, zc):
        P = shape(o, 0, 7)
        for a, b in zip(P, P[1:] + P[:1]):
            if a[1] < yr and b[1] < yr:
                continue
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            add(SI, [(a[0], a[1], -hz), (b[0], b[1], -hz), (b[0], b[1], hz), (a[0], a[1], hz)], SHADE, (-m[0], yr + 3 - m[1], 0))
    hip(PZ, [(-X + 0.5, zc + hz - 0.5), (X - 0.5, zc + hz - 0.5), (X - 0.5, zc - hz + 0.5), (-X + 0.5, zc - hz + 0.5)], T + 0.4, 7.4, SLATE, (4.2, 4.2))
    for x in (-X, X):
        for z in (zc - hz, zc + hz):
            prism(SI, 1.2, 1.2, BANK, 24.6, np.array(PORT) * 0.93, 8, x, z, turn=22.5)
            prism(SI, 1.45, 1.45, 24.6, 25.0, PORT, 8, x, z, turn=22.5)
            prism(PZ, 1.45, 0.1, 25.0, 29.2, SLATE, 8, x, z, turn=22.5)
            lat(SI, [(0.2, 29.0), (0.22, 29.4), (0.07, 29.6), (0.0, 30.6)], PORT, 5, x, z)
    # the masonry approach with its parapets
    za, zb = sorted((s * Z_A1, Z_N if s > 0 else Z_S))
    zs = stations(za, zb, 30)
    for q in (-1, 1):
        for x, n in ((W_SIDE + 0.6, 1), (W_SIDE - 0.1, -1)):
            for a, b in zip(zs, zs[1:]):
                add("sillares", [(q * x, BANK if n > 0 else road_y(a), a), (q * x, BANK if n > 0 else road_y(b), b), (q * x, road_y(b) + 1.2, b), (q * x, road_y(a) + 1.2, a)], PIERC, (q * n, 0, 0))
        ribbon(*sorted((q * (W_SIDE - 0.15), q * (W_SIDE + 0.7))), zs, 1.22, PORT, SI)
    e = zb if s > 0 else za
    add("sillares", [(-W_SIDE - 0.6, BANK, e), (W_SIDE + 0.6, BANK, e), (W_SIDE + 0.6, road_y(e), e), (-W_SIDE - 0.6, road_y(e), e)], PIERC, (0, 0, s))
    zf = s * Z_A0
    with at(0, 0, zf - s * 1.5):
        bx("sillares", -X, X, BANK, road_y(zf) - 1.7, -1.5, 1.5, PIERC, "xXzZY")


def footprint():
    hw, pw = 13.0, 24.0
    right = [(hw, Z_S - 0.5), (hw, -Z_PB - 1.0), (pw, -Z_PB - 1.0), (pw, -Z_PIER + 0.5), (hw, -Z_PIER + 0.5),
             (hw, Z_PIER - 0.5), (pw, Z_PIER - 0.5), (pw, Z_PB + 1.0), (hw, Z_PB + 1.0), (hw, Z_N + 0.5)]
    return [[x, z] for x, z in right + [(-x, z) for x, z in reversed(right)]]


def main():
    for s in (-1, 1):
        pier(s)
        main_tower(s)
        abutment(s)
    walkways()
    decks()
    chains()
    save("Q83125", footprint=footprint(), freq=0.08)


if __name__ == "__main__":
    main()
