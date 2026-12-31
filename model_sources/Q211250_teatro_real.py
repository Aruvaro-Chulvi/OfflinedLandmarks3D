"""
Teatro Real (Q211250), Madrid — the opera house between the Plaza de Oriente and the Plaza de Isabel II, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: designed by Antonio López Aguado (1764–1831) from 1818, finished by Custodio Teodoro Moreno (1780–1854) and
opened in 1850; rebuilt as an opera house again in 1988–1997 by José Manuel González-Valcárcel (died 1992) and Francisco
Rodríguez de Partearroyo: the roofs and the stage tower are of that time.

Measurements (see meta.json for the sources):
- OpenStreetMap way 4328975 and its building:parts: plan of the outer range, the porch and the stage tower.
- IGN surface model (MDS 5 m and the 2.5 m building heights): roofs of the outer range 33–35 m over the street, stage
  tower 55 m. OpenStreetMap gives 30 and 40 m, which the photographs below do not bear out.
- «222 Teatro Real (Madrid), angle nord-oest…» (Wikimedia Commons): its camera was solved from the plan (22 points,
  6 px of error): capitals of the porch 6.2 m, of the main order 16.4 m and of the upper order 25.9 m.
- «Fachada Este - Teatro Real - Madrid 01.jpg»: ground storey 9.2 m, second cornice 20 m, attic colonnade up to 28.4 m;
  «Madrid-panorama-170116.jpg» for the stage tower and the round lead roofs, «Madrid Opera House.JPG» for the long sides.
Estimated: number of bays on the long sides. The posters of the east front are left out.

Axes (docs/MODEL_SPEC.md): +Y up, the Plaza de Oriente front faces +Z, +X points south, origin on the ground at the centroid
of the OSM outline.

    python model_sources/Q211250_teatro_real.py   -> models/Q211250/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, band, bx, column, curve, deck, disc, flat, grow, limb, mould, op, pilaster, recess, rect,  # noqa: E402
                     ring, save, side, sides, strip, up, wall)

G = np.array((0.80, 0.79, 0.765))          # granite of the old walls
GD = G * 0.9
W = np.array((0.91, 0.895, 0.86))          # rendered walls and the Plaza de Oriente front
S = (0.94, 0.925, 0.885)
LEAD = np.array((0.58, 0.61, 0.64))
GL = (0.30, 0.34, 0.38)
IRON = (0.24, 0.25, 0.26)
SAND = (0.80, 0.74, 0.64)
FND = -5.0
Y1, Y2, Y3, Y4 = 9.2, 20.0, 21.7, 29.0     # string, second cornice, foot and top of the attic (long sides and east)
P1, P2, P3 = 7.6, 17.9, 27.9               # porch, main and upper cornices of the Plaza de Oriente front

A, B, C, F = (-18.75, -52.2), (23.16, -50.4), (37.26, -16.73), (-34.95, -18.95)
DS, DN = (18.75, 42.0), (-22.65, 42.0)
STAGE = [(-21.64, 7.57), (-20.47, -18.60), (18.00, -16.86), (16.84, 9.32)]
AUDIT = [(-18.24, 27.5), (-16.98, 6.0), (14.49, 7.0), (13.23, 29.2)]
ARC = [(-20.25, 54.31), (-17.54, 53.94), (-14.53, 53.64), (-10.62, 53.30), (-6.42, 53.15), (-3.11, 53.14), (0.62, 53.14), (3.35, 53.27), (5.98, 53.48), (8.29, 53.72), (10.61, 53.95), (12.62, 54.20), (14.77, 54.48)]
PORCH = [(-19.05, 60.29), (-16.75, 59.94), (-13.69, 59.48), (-10.84, 59.25), (-7.06, 58.96), (-3.76, 58.94), (0.61, 58.94), (4.73, 59.17), (8.96, 59.65), (12.94, 60.29)]
XB = [-3.05 + 5.55 * k for k in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)]


def rail(u0, u1, y, h, w, step=0.3):
    rect("hierro", u0, u1, y + h - 0.07, y + h, IRON, w); rect("hierro", u0, u1, y + 0.08, y + 0.13, IRON, w)
    n = max(2, int((u1 - u0) / step))
    for i in range(n + 1):
        u = u0 + i * (u1 - u0) / n
        rect("hierro", u - 0.02, u + 0.02, y, y + h, IRON, w)


def pane(mat, o, d, c, w=0.0, bars=(2, 3)):
    b = recess(mat, o, d, np.array(c) * 0.9, GL, w, 1.0, True, "glass")
    u, wd, y0, ap, r = b
    for i in range(1, bars[0]):
        x = u - wd / 2 + wd * i / bars[0]
        rect("hierro", x - 0.04, x + 0.04, y0, ap, IRON, w - d + 0.03)
    for i in range(1, bars[1]):
        y = y0 + (ap - r - y0) * i / bars[1]
        rect("hierro", u - wd / 2, u + wd / 2, y - 0.04, y + 0.04, IRON, w - d + 0.03)


# ── Long sides and the attic ─────────────────────────────────────────────────
def bays(L, n, u0=None, u1=None, mat="sillares", c=G):
    """Two rows of windows below, balconies and small square windows above; n bays between u0 and u1."""
    u0, u1 = -L / 2 if u0 is None else u0, L / 2 if u1 is None else u1
    p = (u1 - u0) / n
    U = [u0 + (i + 0.5) * p for i in range(n)]
    lo = [op(u, 1.25, 1.5, 4.2, 0) for u in U] + [op(u, 1.0, 6.2, 7.8, 0) for u in U]
    hi = [op(u, 1.5, 9.9, 13.8, 0) for u in U] + [op(u, 1.3, 16.2, 17.7, 0) for u in U]
    wall("sillares", u0, u1, FND, Y1, G, 0, lo); wall(mat, u0, u1, Y1, 19.0, c, -0.12, hi)
    for i, u in enumerate(U):
        pane("sillares", lo[i], 0.35, G); band("sillares", lo[i], 0.2, G * 1.06, 0.05, True)
        pane("sillares", lo[n + i], 0.35, G, bars=(2, 2)); bx("sillares", u - 0.75, u + 0.75, 5.95, 6.15, 0, 0.2, G * 1.05, "xXZYy")
        pane(mat, hi[i], 0.35, c, -0.12); band("sillares", hi[i], 0.28, G * 1.06, -0.02)
        bx("sillares", u - 1.0, u + 1.0, 14.15, 14.6, -0.12, 0.05, G, "xXZ"); bx("sillares", u - 1.25, u + 1.25, 14.6, 14.85, -0.12, 0.4, G * 1.05, "xXZYy")
        pane(mat, hi[n + i], 0.3, c, -0.12, (2, 2)); band("sillares", hi[n + i], 0.26, G * 1.06, -0.04, True)
        rail(u - 1.15, u + 1.15, 9.5, 1.05, 0.42)
    return U


def inset(p):
    """How much shorter a side gets at corner p, per metre it is set back."""
    R = [A, B, C, DS, DN, F]
    i = R.index(p)
    u, v = np.subtract(R[i - 1], p), np.subtract(R[(i + 1) % 6], p)
    if p in (DS, DN):
        return 0.0
    t = math.acos(float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
    return 1 / math.tan(t / 2)


def range_side(a, b, n, cols, ends=5.0, detail=False):
    """One stretch of the outer range from a to b: old walls, and the modern attic set back over the cornice."""
    L = math.dist(a, b)
    with side(a, b):
        if detail:
            east(L)
        else:
            bays(L, n, mat="plaster", c=W * 0.9)
        # attic: low wall with slots, white ends, the colonnade in front of the glass, entablature
        w = -1.6
        ia, ib = inset(a), inset(b)
        e = L / 2 - ends
        rect("plaster", -L / 2 + 0.8 * ia, L / 2 - 0.8 * ib, Y2, Y3, W, -0.8)
        up("plaster", [(-L / 2 + 0.8 * ia, Y3, -0.8), (L / 2 - 0.8 * ib, Y3, -0.8), (L / 2 - 3 * ib, Y3, -3.0), (-L / 2 + 3 * ia, Y3, -3.0)], W * 0.95)
        for q in (-1, 1):
            bx("plaster", *sorted((q * e, q * (L / 2 - 1.6 * (ib if q > 0 else ia)))), Y3, 27.4, w - 1.3, w, W, "xXZ")
        rect("glass", -e, e, Y3, 27.4, GL, w - 1.2)
        for y in (23.1, 24.5, 25.9):
            rect("hierro", -e, e, y - 0.04, y + 0.04, IRON, w - 1.17)
        g = 2 * e / cols
        for i in range(cols):
            u = -e + (i + 0.5) * g
            column("sillares", u, w - 0.35, Y3, 27.4, 0.31, G * 1.06, "ionic" if detail else "tuscan", 8, "sillares", S)
            if not detail:
                bx("plaster", u + g / 2 - 0.55, u + g / 2 + 0.55, 20.55, 21.1, -0.79, -0.78, (0.35, 0.35, 0.35), "Z") if i < cols - 1 else None
            rect("hierro", u + g / 2 - 0.05, u + g / 2 + 0.05, Y3, 27.4, IRON, w - 1.16)


def outer():
    range_side(A, F, 7, 10)
    range_side(B, A, 0, 14, 7.0, True)
    range_side(C, B, 7, 10)
    range_side(DS, C, 12, 22)
    range_side(F, DN, 12, 22)
    R = [A, B, C, DS, DN, F]
    sk = lambda R_: [i for i in range(len(R_)) if max(tuple(grow(R_, 0)[i])[1], tuple(grow(R_, 0)[(i + 1) % len(R_)])[1]) > 41 and min(tuple(grow(R_, 0)[i])[1], tuple(grow(R_, 0)[(i + 1) % len(R_)])[1]) > 41]  # noqa: E731
    s = sk(R)
    mould("sillares", R, [(0, Y1 - 0.2), (0.12, Y1 - 0.15), (0.45, Y1 + 0.05), (0.45, Y1 + 0.3), (-0.12, Y1 + 0.32)], G * 1.04, skip=s)
    mould("sillares", R, [(-0.12, 18.2), (0.05, 18.25), (0.05, 18.5), (-0.05, 18.55), (-0.05, 19.0), (0.3, 19.2), (0.85, 19.5), (0.95, 19.95), (0.95, Y2), (-0.85, Y2 + 0.1)], G * 1.04, skip=s)
    mould("sillares", R, [(-1.6, 27.4), (-1.55, 28.0), (-1.3, 28.1), (-0.95, 28.35), (-0.95, 28.5), (-1.7, 28.55), (-1.7, Y4)], W, skip=s)
    # the round lead roof and the flat top
    Q = [A, B, C, (15.6, 52.6), (-20.8, 52.6), F]
    mould("plaster", Q, [(-1.7, P3 - 0.3), (-1.7, Y4)], W)
    mould("lead", Q, [(-1.7, Y4), (-2.3, Y4 - 0.1), (-2.35, 30.6), (-2.9, 32.0), (-3.9, 33.2), (-5.4, 34.1), (-7.4, 34.65), (-10.0, 34.8)], [LEAD * k for k in (0.9, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06)], top=LEAD * 1.04)
    for P in ([(-17.0, -33.5), (17.0, -32.5), (17.0, -20.0), (-17.0, -20.0)], [(-14.0, 33.0), (10.5, 33.0), (6.5, 44.0), (-12.5, 44.0)]):
        mould("plaster", P, [(0.3, 34.8), (0.3, 35.2), (0, 35.2)], W * 0.95); deck("suelo", P, 34.95, SAND)
    for x, z in ((-12, -29), (2, -30), (12, -28), (-8, 39), (3, 37)):
        bx("plaster", x - 1.4, x + 1.4, 34.95, 36.3, z - 0.9, z + 0.9, W * 0.92)


def east(L):
    """The Plaza de Isabel II front: five arches between columns, the fluted Ionic order above."""
    X = [-13.4, -8.04, -2.68, 2.68, 8.04, 13.4]
    m = [(a + b) / 2 for a, b in zip(X, X[1:])]
    H = 14.3
    w = 0.55
    for q in (-1, 1):
        with at(0, q * (H + (L / 2 - H) / 2)):
            e = (L / 2 - H)
            o = op(0, 1.9, 3.2, 6.9, 0.95)
            wall("sillares", -e / 2, e / 2, FND, Y1, G, 0, [o]); recess("sillares", o, 0.6, GD, G * 0.95, 0, 1.0); bx("sillares", -1.3, 1.3, 2.9, 3.2, 0, 0.2, G * 1.05, "xXZYy")
            a, b = op(0, 1.6, 9.9, 13.6, 0), op(0, 1.3, 16.0, 17.5, 0)
            wall("sillares", -e / 2, e / 2, Y1, 19.0, G, -0.12, [a, b])
            pane("sillares", a, 0.35, G, -0.12); band("sillares", a, 0.3, G * 1.06, 0.0); bx("sillares", -1.6, 1.6, 14.5, 14.85, -0.12, 0.4, G * 1.05, "xXZYy")
            pane("sillares", b, 0.3, G, -0.12, (2, 2)); band("sillares", b, 0.3, G * 1.06, 0.0, True); rail(-1.5, 1.5, 9.5, 1.05, 0.42)
    arches = [op(u, 3.75, FND, 6.75, 1.875) for u in m]
    wall("sillares", -H, H, FND, Y1, G, w, arches, n=6)
    for u, o in zip(m, arches):
        recess("sillares", o, 1.1, GD, GL, w, 1.0, True, "glass", n=6)
        strip("sillares", curve(3.75, 6.75, 1.875, u, 6), curve(4.55, 7.15, 2.275, u, 6), G * 1.08, w + 0.08)
        for y in (2.6, 4.9):
            rect("hierro", u - 1.87, u + 1.87, y - 0.08, y + 0.08, IRON, w - 1.05)
        for x in (-1.0, 0.0, 1.0):
            rect("hierro", u + x - 0.06, u + x + 0.06, 0, 4.9, IRON, w - 1.05)
        for q in (-1, 1):
            bx("sillares", *sorted((u + q * 1.8, u + q * 2.2)), 4.7, 4.95, w - 0.5, w + 0.14, G * 1.06, "xXZYy")
            rail(*sorted((u + q * 1.2, u + q * 1.86)), 0, 4.6, w - 0.1, 0.22)
        a, b = op(u, 1.7, 9.9, 13.9, 0), op(u, 1.4, 16.0, 17.4, 0)
        pw = 5.36
        wall("plaster", u - pw / 2, u + pw / 2, Y1, 18.1, W, 0.25, [a, b]); pane("plaster", a, 0.35, W, 0.25); band("sillares", a, 0.3, G * 1.06, 0.33)
        bx("sillares", u - 1.4, u + 1.4, 14.5, 14.8, 0.25, 0.7, G * 1.05, "xXZYy"); pane("plaster", b, 0.3, W, 0.25, (2, 2)); band("sillares", b, 0.25, G * 1.06, 0.33, True); rail(u - 1.7, u + 1.7, 9.55, 1.05, 0.95)
    for q in (-1, 1):
        bx("plaster", *sorted((q * 13.4, q * H)), Y1, 18.1, -0.12, 0.25, W, "xXZ"); bx("sillares", *sorted((q * (H - 0.01), q * H)), FND, Y1, 0, w, G, "xX")
    for x in X:
        bx("sillares", x - 0.72, x + 0.72, FND, 0.75, w, w + 1.25, G, "xXZY")
        column("sillares", x, w + 0.55, 0.75, 7.55, 0.5, G * 1.05, "tuscan", 14)
        bx("sillares", x - 0.72, x + 0.72, Y1 + 0.3, 11.6, 0.25, 1.35, G, "xXZ"); bx("sillares", x - 0.8, x + 0.8, 11.6, 11.85, 0.25, 1.43, G * 1.05, "xXZYy")
        column("sillares", x, 0.7, 11.85, 18.0, 0.47, G * 1.07, "ionic", 12, "marmol", S, flutes=True)
    bx("sillares", -H - 0.3, H + 0.3, 7.55, 8.3, w - 0.1, w + 1.05, G, "xXZy"); bx("sillares", -H - 0.4, H + 0.4, 8.3, 8.9, w - 0.1, w + 0.95, G, "xXZ"); bx("sillares", -H - 0.8, H + 0.8, 8.9, Y1 + 0.35, 0, w + 1.5, G * 1.05, "xXZYy")
    bx("sillares", -H, H, 18.0, 18.7, 0, 1.2, G, "xXZy"); bx("sillares", -H, H, 18.7, 19.2, 0, 1.12, G, "xXZ"); bx("sillares", -H - 0.4, H + 0.4, 19.2, 19.6, 0, 1.6, G * 1.03, "xXZy"); bx("sillares", -H - 0.65, H + 0.65, 19.6, Y2 + 0.1, 0, 1.9, G * 1.05, "xXZYy")


# ── Plaza de Oriente front ───────────────────────────────────────────────────
zb = lambda x: float(np.interp(x, [p[0] for p in ARC], [p[1] for p in ARC]))          # noqa: E731
zp = lambda x: float(np.interp(x, [p[0] for p in PORCH], [p[1] for p in PORCH]))      # noqa: E731


def ressaut(nodes, d, half):
    """A plan line through the nodes [(x, z)] that breaks forward by d over each of the inner ones."""
    out = []
    for i, (x, z) in enumerate(nodes):
        if i in (0, len(nodes) - 1):
            q = 1 if i == 0 else -1
            out += [(x, z + d), (x + q * half, z + d), (x + q * half, z)][::q]
        else:
            out += [(x - half, z), (x - half, z + d), (x + half, z + d), (x + half, z)]
    return out


def west():
    N = [(-20.25, zb(-20.25))] + [(x, zb(x)) for x in XB] + [(14.77, zb(14.77))]
    back = [DS, DN]
    # storeys between the orders
    for i, (a, b) in enumerate(zip(N, N[1:])):
        L = math.dist(a, b)
        with side(a, b):
            if L < 5:
                rect("plaster", -L / 2, L / 2, P1 - 0.4, P3 - 1.8, W, 0)
                bx("plaster", -L / 2 + 0.9, L / 2 - 0.9, 9.2, 16.0, 0, 0.08, W * 0.96); bx("plaster", -L / 2 + 0.9, L / 2 - 0.9, 20.0, 25.4, 0, 0.08, W * 0.96)
                continue
            d = op(0, 1.55, P1 + 0.1, 10.7, 0)
            wall("plaster", -L / 2, L / 2, P1 - 0.4, P2 - 1.4, W, 0, [d]); pane("plaster", d, 0.35, W); band("marmol", d, 0.25, S, 0.07); bx("marmol", -1.25, 1.25, 11.0, 11.25, 0, 0.3, S, "xXZYy")
            c0, c1 = curve(3.1, 13.4, 1.55, 0, 6), curve(3.7, 13.7, 1.85, 0, 6)
            strip("marmol", [(1.55, 8.0)] + c0 + [(-1.55, 8.0)], [(1.85, 8.0)] + c1 + [(-1.85, 8.0)], S, 0.1)
            for x, y, r in ((-1.3, 13.9, 0.32), (-0.75, 14.15, 0.3), (0, 14.1, 0.42), (0.75, 14.15, 0.3), (1.3, 13.9, 0.32), (-1.65, 13.4, 0.22), (1.65, 13.4, 0.22)):
                ball("marmol", x, y, 0.06, r, S, 6, (1.2, 0.8, 0.6))
            disc("glass", 0, 15.45, 0.42, GL, 0.05, 12); ring("marmol", 0, 15.45, 0.42, 0.68, S, 0.1, 12)
            o = op(0, 2.35, 20.5, 25.0, 0)
            wall("plaster", -L / 2, L / 2, P2 - 1.4, P3 - 1.8, W, 0, [o]); pane("plaster", o, 0.45, W, bars=(1, 5)); band("marmol", o, 0.35, S, 0.09)
            bx("marmol", -1.75, 1.75, 25.35, 25.65, 0, 0.35, S, "xXZYy"); bx("marmol", -1.5, 1.5, 20.2, 20.5, 0, 0.2, S, "xXZYy")
    for x, z in N:                                              # the two orders of engaged columns
        x += 0.5 if x < -20 else -0.5 if x > 14 else 0
        bx("plaster", x - 0.68, x + 0.68, P1, 9.0, z - 0.2, z + 1.1, W, "xXZY"); column("plaster", x, z + 0.42, 9.0, 16.45, 0.46, W, "ionic", 12, "marmol", S)
        bx("plaster", x - 0.66, x + 0.66, P2, 19.8, z - 0.2, z + 1.05, W, "xXZY"); column("plaster", x, z + 0.42, 19.8, 25.95, 0.42, W, "corinthian", 12, "marmol", S)
        bx("plaster", x - 0.55, x + 0.55, P3, P3 + 1.6, z - 0.55, z + 0.5, W); bx("marmol", x - 0.65, x + 0.65, P3 + 1.6, P3 + 1.8, z - 0.65, z + 0.6, S)
    # sides of this block
    for a, b in ((N[-1], DS), (DN, N[0])):
        L = math.dist(a, b)
        with side(a, b):
            bx("sillares", -L / 2, L / 2, FND, P1, -0.6, 0.15, G, "xXZ")
            bx("plaster", -L / 2, L / 2, P1, P3 - 1.8, -0.6, 0.15, W, "xXZ")
            for u in (-L / 2 + 0.7, -L / 6, L / 6, L / 2 - 0.7):
                pilaster("plaster", u, 9.0, 16.45, 0.95, 0.25, W, 0.15, "ionic", "marmol", S); pilaster("plaster", u, 19.8, 25.95, 0.9, 0.25, W, 0.15, "corinthian", "marmol", S)
            for u in (-L / 3, 0, L / 3):
                bx("plaster", u - 1.0, u + 1.0, 9.6, 15.4, 0.15, 0.2, W * 0.95, "xXZYy"); disc("plaster", u, 14.4, 0.5, W * 0.8, 0.22, 10); bx("plaster", u - 1.0, u + 1.0, 20.4, 25.2, 0.15, 0.2, W * 0.95, "xXZYy")
    b1, b2 = (DS[0] + 0.15, DS[1]), (DN[0] - 0.15, DN[1])
    E = ressaut([(N[0][0] - 0.1, N[0][1])] + N[1:-1] + [(N[-1][0] + 0.1, N[-1][1])], 0.85, 0.72) + [b1, b2]
    n = len(E)
    P = grow(E, 0)
    sk = [i for i in range(n) if max(P[i][1], P[(i + 1) % n][1]) < 42.5]
    mould("plaster", E, [(0.0, 16.45), (0.0, 17.0), (0.08, 17.05), (0.15, 17.2), (0.7, 17.5), (0.75, P2), (0.0, P2)], W, skip=sk, top=W * 0.95)
    mould("plaster", E, [(0.0, 25.95), (0.0, 26.5), (0.08, 26.55), (0.08, 27.0), (0.95, 27.4), (1.0, P3 - 0.05), (1.0, P3), (0.0, P3 + 0.02)], W, skip=sk, top=LEAD)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        L = math.dist(a, b)
        if L < 1.0 or i in sk:
            continue
        with side(a, b):
            k = max(1, int(L / 0.95))
            for j in range(k):
                u = (-0.5 + (j + 0.5) / k) * L
                bx("marmol", u - 0.16, u + 0.16, 26.75, 27.25, 0, 0.75, S, "xXZy")
    for a, b in list(zip(N, N[1:])) + [(N[-1], b1), (b2, N[0])]:   # balustrade
        L = math.dist(a, b)
        with side(a, b):
            bx("marmol", -L / 2, L / 2, P3, P3 + 0.25, -0.35, 0.0, S, "zZ"); bx("marmol", -L / 2, L / 2, P3 + 1.05, P3 + 1.25, -0.4, 0.05, S, "zZYy")
            k = int(L / 0.42)
            for j in range(k):
                u = (-0.5 + (j + 0.5) / k) * L
                bx("marmol", u - 0.09, u + 0.09, P3 + 0.25, P3 + 1.05, -0.25, -0.07, S, "xXzZ")
    # porch
    Q = [(PORCH[0][0], zp(PORCH[0][0]))] + [(x, zp(x)) for x in XB] + [(PORCH[-1][0], zp(PORCH[-1][0]))]
    for a, b in zip(Q, Q[1:]):
        L = math.dist(a, b)
        with side(a, b):
            if L < 5:
                rect("sillares", -L / 2, L / 2, FND, 6.3, G)
                continue
            o = op(0, 3.6, FND, 5.7, 1.8)
            wall("sillares", -L / 2, L / 2, FND, 6.3, G, 0, [o], n=6); recess("sillares", o, 1.4, GD, GL, 0, 1.0, True, "glass", n=6)
            strip("sillares", curve(3.6, 5.7, 1.8, 0, 6), curve(4.4, 6.1, 2.2, 0, 6), G * 1.08, 0.08)
            for y in (3.1, 3.9):
                rect("hierro", -1.8, 1.8, y - 0.07, y + 0.07, IRON, -1.35)
            for x in (-0.95, 0.95):
                rect("hierro", x - 0.05, x + 0.05, 0, 3.9, IRON, -1.35)
            for q in (-1, 1):
                rail(*sorted((q * 1.1, q * 1.78)), 0, 3.8, -0.15, 0.2); bx("sillares", *sorted((q * 1.75, q * 2.2)), 3.65, 3.9, -0.5, 0.14, G * 1.06, "xXZYy")
    for x in XB:
        z = zp(x)
        bx("sillares", x - 0.7, x + 0.7, FND, 0.7, z - 0.2, z + 1.15, G, "xXZY"); column("sillares", x, z + 0.45, 0.7, 6.3, 0.48, G * 1.05, "tuscan", 14)
    for a, b in ((Q[-1], N[-1]), (N[0], Q[0])):
        L = math.dist(a, b)
        with side(a, b):
            o = op(0, 2.6, FND, 5.3, 1.3)
            wall("sillares", -L / 2, L / 2, FND, 6.3, G, 0, [o], n=5); recess("sillares", o, 1.0, GD, GL, 0, 1.0, True, "glass", n=5); rail(-1.3, 1.3, 0, 3.6, -0.3, 0.25)
            for u in (-L / 2 + 0.6, L / 2 - 0.6):
                pilaster("sillares", u, 0.7, 6.3, 0.95, 0.25, G * 1.04, 0, "tuscan")
    K = [(x, z + 0.75) for x, z in Q] + [(N[-1][0], N[-1][1] - 0.5), (N[0][0], N[0][1] - 0.5)]
    mould("sillares", K, [(0, 6.3), (0, 6.95), (0.1, 7.0), (0.6, 7.3), (0.65, P1)], G * 1.04, top=G)
    for i, (x, z) in enumerate(Q):
        bx("plaster", x - 0.6, x + 0.6, P1, P1 + 1.25, z - 0.1, z + 0.9, W); bx("marmol", x - 0.7, x + 0.7, P1 + 1.25, P1 + 1.4, z - 0.2, z + 1.0, S)
        if i < len(Q) - 1:
            with side((x, z + 0.5), (Q[i + 1][0], Q[i + 1][1] + 0.5)):
                L = math.dist((x, z), Q[i + 1])
                rail(-L / 2 + 0.6, L / 2 - 0.6, P1 + 0.05, 1.05, 0, 0.28)
    for x, bands in ((-5.0, ((0.80, 0.14, 0.13),) * 3), (-3.05, ((0.78, 0.12, 0.12), (0.93, 0.76, 0.16), (0.78, 0.12, 0.12))), (-1.1, ((0.55, 0.10, 0.18),) * 3)):
        z = zp(x) + 0.6
        limb("hierro", (x, P1, z), (x, P1 + 6.0, z + 1.6), 0.05, 0.04, IRON, 4)
        for k, c in enumerate(bands):
            for s in (1, -1):
                add("tela", [(x - 0.42 + 0.28 * k, P1 + 3.0, z + 1.2), (x - 0.14 + 0.28 * k, P1 + 3.0, z + 1.35), (x - 0.02 + 0.03 * k, P1 + 5.7, z + 1.55), (x - 0.06 + 0.03 * k, P1 + 5.7, z + 1.5)], c, (0, 0, s))


# ── Stage tower ──────────────────────────────────────────────────────────────
def tower():
    R = [tuple(p) for p in STAGE]
    y0, ye, yr = 34.0, 45.8, 54.2
    P = [tuple(p) for p in grow(R, 0)]
    for a, b, L in sides(R):
        with side(a, b):
            gable = L > 30
            o = op(0, 3.0, 37.0, 47.2, 1.5)
            if gable:
                wall("plaster", -L / 2, L / 2, y0, 0, W, 0, [op(0, 3.0, 36.5, 48.2, 1.5)], n=6, top=lambda u, L=L: ye + (yr - ye) * (1 - abs(u) / (L / 2)))
                recess("plaster", op(0, 3.0, 36.5, 48.2, 1.5), 0.6, W * 0.9, GL, 0, 1.0, True, "glass", n=6); band("marmol", op(0, 3.0, 36.5, 48.2, 1.5), 0.35, S, 0.1, n=6)
                for q in (-1, 1):
                    for k in range(4):
                        u = q * (3.6 + k * (L / 2 - 4.2) / 3.6)
                        bx("plaster", u - 1.35 + 0.2 * q, u + 1.35 + 0.2 * q, 37.6, 44.2, 0, 0.12, S, "xXZYy")
                    x = sorted((q * 1.9, q * (L / 2 + 0.3)))
                    bx("plaster", x[0], x[1], ye - 0.5, ye, 0, 0.45, W, "xXZYy")
                    h = L / 2 + 0.6
                    A_ = [(0, yr + 0.35), (q * h, ye + 0.05)]
                    B_ = [(0, yr - 0.45), (q * h, ye - 0.65)]
                    strip("plaster", A_, B_, W, 0.7)
                    add("plaster", [(B_[0][0], B_[0][1], 0), (B_[1][0], B_[1][1], 0), (B_[1][0], B_[1][1], 0.7), (B_[0][0], B_[0][1], 0.7)], W * 0.9, (0, -1, 0))
                    add("lead", [(A_[0][0], A_[0][1], -L), (A_[1][0], A_[1][1], -L)][:0] or [(A_[0][0], A_[0][1], 0.7), (A_[1][0], A_[1][1], 0.7), (A_[1][0], A_[1][1], -0.4), (A_[0][0], A_[0][1], -0.4)], LEAD, (0, 1, 0))
            else:
                rect("plaster", -L / 2, L / 2, y0, ye, W)
                n = 6
                for k in range(n):
                    u = (-0.5 + (k + 0.5) / n) * L
                    bx("plaster", u - 1.35, u + 1.35, 37.6, 44.2, 0, 0.12, S, "xXZYy")
                bx("plaster", -L / 2 - 0.6, L / 2 + 0.6, ye - 0.6, ye, 0, 0.7, W, "xXZYy")
            bx("plaster", -L / 2 - 0.35, L / 2 + 0.35, 36.0, 36.45, 0, 0.35, W, "xXZYy"); rail(-L / 2, L / 2, 36.45, 0.9, 0.33, 1.2)
    E = grow([(-21.64, 7.57), (-20.47, -18.60), (18.00, -16.86), (16.84, 9.32)], 0.6)
    pts = sorted([tuple(p) for p in E], key=lambda p: p[0])
    l = sorted(pts[:2], key=lambda p: p[1]); r = sorted(pts[2:], key=lambda p: p[1])
    m0, m1 = ((l[0][0] + r[0][0]) / 2, (l[0][1] + r[0][1]) / 2), ((l[1][0] + r[1][0]) / 2, (l[1][1] + r[1][1]) / 2)
    yk = yr + 0.35
    for e in (l, r):
        up("lead", [(e[0][0], ye + 0.05, e[0][1]), (e[1][0], ye + 0.05, e[1][1]), (m1[0], yk, m1[1]), (m0[0], yk, m0[1])], LEAD)
    # the lantern on the ridge
    ax = np.array((m1[0] - m0[0], m1[1] - m0[1])); ax /= np.linalg.norm(ax)
    with at(math.degrees(math.atan2(ax[0], ax[1])), (m0[0] + m1[0]) / 2, (m0[1] + m1[1]) / 2):
        bx("lead", -3.6, 3.6, 52.6, 55.4, -8.5, 8.5, LEAD * 0.95, "xXzZ")
        for q in (-1, 1):
            for k in range(8):
                z = -7.4 + k * 2.1
                add("glass", [(q * 3.62, 54.1, z - 0.8), (q * 3.62, 54.1, z + 0.8), (q * 3.62, 55.2, z + 0.8), (q * 3.62, 55.2, z - 0.8)], GL, (q, 0, 0))
            up("lead", [(q * 4.1, 55.35, -9), (q * 4.1, 55.35, 9), (0, 56.6, 9), (0, 56.6, -9)], LEAD * 1.03)
            add("lead", [(-3.6, 55.35, q * 8.5), (3.6, 55.35, q * 8.5), (0, 56.5, q * 8.5)], LEAD * 0.95, (0, 0, q))
    # the lower roof of the auditorium
    mould("plaster", AUDIT, [(0, 34.5), (0, 35.7), (0.3, 35.75), (0.3, 36.0)], W, top=LEAD)
    a = [tuple(p) for p in AUDIT]
    mid0, mid1 = ((a[0][0] + a[3][0]) / 2, (a[0][1] + a[3][1]) / 2), ((a[1][0] + a[2][0]) / 2, (a[1][1] + a[2][1]) / 2)
    for p, q in ((a[0], a[1]), (a[3], a[2])):
        up("lead", [(p[0], 36.0, p[1]), (q[0], 36.0, q[1]), (mid1[0], 36.9, mid1[1]), (mid0[0], 36.9, mid0[1])], LEAD * 1.02)
    add("lead", [(a[0][0], 36.0, a[0][1]), (a[3][0], 36.0, a[3][1]), (mid0[0], 36.9, mid0[1])], LEAD, (0, 0, 1))


outer(); west(); tower()
save("Q211250", vary=0.07, look={"lead": {"roughness": 0.6}})
