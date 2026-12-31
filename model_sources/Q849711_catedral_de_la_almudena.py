"""
Catedral de Santa María la Real de la Almudena (Q849711), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Francisco de Cubas (1826–1899), first stone 1883 (crypt, neo-Romanesque; apse, neo-Gothic);
Enrique María Repullés (1845–1922) finished the crypt; Fernando Chueca Goitia (1911–2004) and Carlos Sidro
completed it after the 1950 competition (the classical north façade, the dome, the nave); consecrated 1993.
Protected (see meta.json).

Measurements (see meta.json for the sources):
- OpenStreetMap relation 75658 (outline, two courtyards) and its building:part ways, in model x/z for heading 4.9°:
  façade and towers at z 34.5–41.7, nave to z −4.3, crossing to z −32, apse to z −49.7, chapels to z −59.7; the axis
  of the church at x 8.7 (© OpenStreetMap contributors, ODbL).
- IGN surface model (MDS05, 5 m) and bare earth (MDT05), against the Plaza de la Armería (640 m): wings 16, corner
  pavilions 17, aisles and chapels 17–18 with their roofs to 22, nave and transept ridges about 31, crossing platform
  34–35; the lantern of the dome above 60. The ground is 7–8 m lower round the apse and 2 m higher in Calle Bailén.
- Commons «Almudena 2022 - front view.jpg» for the north front (scale: the 39.1 m between the outer faces of the
  towers): portico floor 2.4, lower cornice 15.1, main cornice 27.3, crest 39, belfries 32–39, cross 52.8 m.
- A long-distance photograph from the west for the dome (scale: the 20.9 m drum): drum cornice 45, lantern 54–60, ball
  66, cross 71 m (es.wikipedia gives 73 m) (±1.5 m). PNOA orthophoto for the roofs, flyers and turrets.
Cream Novelda limestone (nave, crossing, drum, apse), grey granite with white limestone (north front, towers, wings,
the Calle Bailén front of the transept), slate roofs, red tiles over the east wing.

Axes (docs/MODEL_SPEC.md): +Y up, the main (north) façade faces +Z, +X points west, origin on the ground at the
centroid of the OSM outline.

    python model_sources/Q849711_catedral_de_la_almudena.py   -> models/Q849711/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from archkit import op  # noqa: E402
from meshkit import offset, ring_area  # noqa: E402

GR, ST, SL, LE, GL, FE, BR, TI = "sillares", "stone", "pizarra", "lead", "glass", "hierro", "bronce", "teja"
GREY, GREY_L, GREY_D = (0.80, 0.795, 0.78), (0.85, 0.845, 0.825), (0.66, 0.655, 0.64)
WHITE, MARBLE = (0.895, 0.875, 0.825), (0.93, 0.915, 0.88)
CREAM, CREAM_L, CREAM_D = (0.885, 0.825, 0.72), (0.92, 0.88, 0.79), (0.79, 0.74, 0.65)
SLATE, SLATE_D, LEAD = (0.33, 0.35, 0.385), (0.26, 0.28, 0.315), (0.50, 0.53, 0.56)
PANE, BRONZE, IRON = (0.13, 0.15, 0.18), (0.25, 0.215, 0.17), (0.12, 0.12, 0.13)
TILE, GOLD, PAVE = (0.74, 0.47, 0.37), (0.92, 0.70, 0.26), (0.70, 0.67, 0.62)
XC, ZF, WALL_Z = 8.7, 41.65, 38.2          # axis of the church; plane of the portico; the wall behind it

# ── OSM outlines (model x/z, heading 4.9°, origin 40.4157623, -3.7144271) ───
OUTLINE = [(75.54, 41.10), (63.52, 41.09), (63.52, 36.65), (28.38, 36.56), (28.32, 41.74), (21.03, 41.66),
           (15.39, 41.67), (8.08, 41.64), (5.02, 41.64), (1.69, 41.62), (-3.73, 41.61), (-10.77, 41.58),
           (-10.74, 36.37), (-46.64, 36.34), (-46.65, 41.12), (-58.36, 41.12), (-58.35, 27.30), (-58.34, 2.09),
           (-58.33, -5.64), (-25.43, -5.69), (-25.52, -11.26), (-25.61, -24.95), (-25.65, -25.56), (-25.73, -31.19),
           (-25.76, -35.14), (-23.92, -35.16), (-23.91, -34.38), (-18.73, -34.40), (-18.81, -36.52), (-18.12, -36.51),
           (-18.08, -44.97), (-15.54, -47.57), (-11.86, -47.71), (-9.80, -45.86), (-9.03, -46.02), (-8.18, -48.77),
           (-5.58, -50.11), (-5.70, -50.93), (-4.86, -52.18), (-4.12, -52.23), (-3.51, -55.11), (-0.64, -57.19),
           (1.40, -56.94), (2.18, -56.85), (2.48, -57.54), (4.01, -58.04), (4.71, -57.78), (6.93, -59.63),
           (10.37, -59.73), (12.51, -57.76), (13.06, -58.12), (14.64, -57.65), (15.06, -56.98), (18.11, -57.27),
           (20.74, -55.19), (21.30, -52.36), (22.23, -52.11), (23.03, -51.07), (22.89, -50.23), (25.44, -48.62),
           (26.40, -46.09), (27.16, -45.83), (29.23, -47.84), (32.76, -47.76), (35.38, -44.95), (35.35, -36.79),
           (36.00, -36.75), (35.93, -32.40), (36.59, -32.41), (36.58, -32.24), (39.21, -32.25), (44.25, -32.28),
           (44.29, -24.97), (44.26, -11.27), (44.24, -4.19), (43.08, -4.19), (43.09, -1.38), (34.09, -1.37),
           (34.09, -4.30), (27.44, -4.29), (27.58, 25.56), (30.11, 25.57), (30.11, 27.04), (63.48, 27.15),
           (63.69, 25.86), (75.68, 25.98)]
COURT_1 = [(-12.46, 27.32), (-25.42, 27.34), (-25.43, -4.21), (-10.40, -4.23), (-10.38, 24.76), (-12.47, 24.76)]
COURT_2 = [(-32.14, 20.23), (-32.19, 1.86), (-50.66, 1.93), (-50.61, 20.29)]

WING_W = [(30.11, 27.04), (28.39, 27.05), (28.40, 34.68), (28.38, 36.56), (63.52, 36.65), (63.52, 41.10),
          (75.54, 41.10), (75.68, 25.99), (63.69, 25.87), (63.48, 27.16)]
WING_E = [(-10.73, 27.33), (-12.46, 27.33), (-25.42, 27.34), (-25.43, -5.69), (-58.33, -5.63), (-58.36, 41.12),
          (-46.65, 41.12), (-46.64, 36.34), (-10.74, 36.37)]
AISLE_E = [(-3.85, -11.41), (-3.74, -4.24), (1.88, -4.28), (1.92, 34.53), (-3.69, 34.52), (-10.73, 34.49),
           (-10.73, 27.33), (-12.46, 27.33), (-12.47, 24.76), (-10.38, 24.76), (-10.40, -4.22)]
AISLE_W = [(21.05, -11.17), (21.19, -4.46), (15.63, -4.42), (15.73, 34.58), (21.12, 34.60), (28.40, 34.68),
           (28.39, 27.05), (30.11, 27.04), (30.12, 25.57), (27.59, 25.56), (27.44, -4.28)]
NAVE = [(15.73, 34.56), (15.63, -4.35), (1.88, -4.35), (1.92, 34.56)]
CROSSING = [(21.19, -4.40), (-3.74, -4.30), (-3.85, -11.41), (-3.96, -32.05), (20.84, -32.35), (21.05, -11.17)]
TRANS_W = [(20.88, -24.82), (21.05, -11.17), (44.26, -11.26), (44.29, -24.96)]
TRANS_E = [(-3.85, -11.41), (-3.93, -25.10), (-25.61, -24.94), (-25.52, -11.25)]
DRUM = [(15.36, -7.93), (19.06, -11.31), (19.00, -25.02), (15.36, -28.78), (1.58, -28.60), (-1.83, -24.93),
        (-1.69, -11.37), (1.93, -7.94)]
APSE = [(0.45, -31.96), (0.28, -37.48), (0.42, -42.38), (1.02, -45.14), (1.89, -46.71), (5.20, -48.84),
        (7.36, -49.69), (10.50, -49.72), (12.39, -49.12), (14.88, -47.13), (15.96, -45.54), (16.74, -43.13),
        (16.98, -32.12)]
# 12 m bodies around the crossing and the apse (sacristies, chapels): flat roofs
SIDE_FLAT = [
    [(-3.85, -11.41), (-10.40, -4.22), (-25.43, -4.21), (-25.43, -5.69), (-25.52, -11.25)],
    [(21.05, -11.17), (27.44, -4.28), (34.09, -4.29), (34.09, -1.36), (43.09, -1.38), (43.09, -4.18), (44.24, -4.18), (44.26, -11.26)],
    [(-3.93, -25.10), (-3.96, -32.05), (-9.97, -32.01), (-18.71, -31.96), (-18.72, -34.39), (-23.91, -34.37), (-23.92, -35.15), (-25.76, -35.14), (-25.73, -31.18), (-25.65, -25.55), (-25.61, -24.94)],
    [(44.25, -32.28), (44.29, -24.96), (20.88, -24.82), (20.84, -32.35), (28.29, -32.38), (35.93, -32.39), (36.59, -32.40), (36.58, -32.24), (39.21, -32.25)],
    [(0.45, -31.96), (0.28, -37.48), (0.42, -42.38), (-4.14, -43.15), (-4.50, -42.17), (-6.75, -42.20), (-9.03, -46.01), (-9.80, -45.86), (-9.97, -32.01), (-3.96, -32.05)],
    [(16.98, -32.12), (16.74, -43.13), (23.25, -42.98), (26.40, -46.09), (27.16, -45.83), (27.45, -33.20), (28.27, -33.23), (28.29, -32.38), (20.84, -32.35)],
]
# radiating and corner chapels: pyramidal roofs
CHAPELS = [
    [(35.93, -32.39), (28.29, -32.38), (28.27, -33.23), (27.45, -33.20), (27.16, -45.83), (29.23, -47.83), (32.77, -47.76), (35.38, -44.95), (35.35, -36.79), (36.00, -36.74)],
    [(-18.72, -34.39), (-18.71, -31.96), (-9.97, -32.01), (-9.80, -45.86), (-11.86, -47.71), (-15.53, -47.56), (-18.08, -44.97), (-18.11, -36.51), (-18.81, -36.51)],
    [(10.50, -49.72), (12.51, -57.76), (10.37, -59.72), (6.93, -59.63), (4.72, -57.78), (7.36, -49.69)],
    [(26.40, -46.09), (23.25, -42.98), (16.74, -43.13), (15.96, -45.54), (20.92, -49.00), (22.89, -50.22), (25.44, -48.61)],
    [(14.88, -47.13), (21.31, -52.36), (20.74, -55.18), (18.11, -57.27), (15.06, -56.97), (12.39, -49.12)],
    [(5.20, -48.84), (2.18, -56.85), (1.41, -56.94), (-0.63, -57.19), (-3.51, -55.10), (-4.12, -52.23), (1.89, -46.71)],
    [(-5.57, -50.11), (1.02, -45.14), (0.42, -42.38), (-4.14, -43.15), (-4.50, -42.17), (-6.75, -42.20), (-9.03, -46.01), (-8.18, -48.76)],
]
# flying-buttress walls between the radiating chapels: 21 m at the apse, 10 m at the outer end
BUTTRESS_WALLS = [
    [(15.96, -45.54), (20.92, -49.00), (22.89, -50.22), (23.03, -51.07), (22.23, -52.10), (21.31, -52.36), (14.88, -47.13)],
    [(1.89, -46.71), (-4.12, -52.23), (-4.86, -52.18), (-5.69, -50.92), (-5.57, -50.11), (1.02, -45.14)],
    [(7.36, -49.69), (5.20, -48.84), (2.18, -56.85), (2.48, -57.53), (4.01, -58.03), (4.72, -57.78)],
    [(12.39, -49.12), (10.50, -49.72), (12.51, -57.76), (13.06, -58.12), (14.64, -57.65), (15.06, -56.97)],
]
DC = (8.62, -18.35)                         # centre of the dome


def inside(x, z, P):
    r = False
    for k in range(len(P)):
        (xi, zi), (xj, zj) = P[k], P[k - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            r = not r
    return r


FAC = [(-10.9, 34.5), (28.3, 34.5), (28.3, ZF), (-10.9, ZF)]
BODIES = [WING_W, WING_E, AISLE_E, AISLE_W, NAVE, CROSSING, TRANS_E, TRANS_W, APSE, FAC] + SIDE_FLAT + CHAPELS + BUTTRESS_WALLS


def free(a, b, R, lim=None):
    """Is the outer side of a wall open air (no other body there)?"""
    L = math.dist(a, b)
    n = ((a[1] - b[1]) / L, (b[0] - a[0]) / L)
    for s in (1, -1):
        m = ((a[0] + b[0]) / 2 + s * n[0] * 0.7, (a[1] + b[1]) / 2 + s * n[1] * 0.7)
        if not inside(*m, R):
            return not any(inside(*m, P) for P in (lim or BODIES) if P is not R)
    return False


def statue(u, y, w, h, c=MARBLE, mat="marmol"):
    s = h / 2.6
    lat(mat, [(0.44 * s, y), (0.36 * s, y + 0.9 * s), (0.42 * s, y + 1.55 * s), (0.40 * s, y + 1.95 * s), (0.14 * s, y + 2.12 * s), (0.20 * s, y + 2.35 * s), (0.0, y + 2.6 * s)], c, 8, u, w)
    bar(mat, (u + 0.30 * s, y + 1.7 * s), (u + 0.62 * s, y + 1.15 * s), 0.2 * s, c, w + 0.25 * s)


def urn(u, y, w, s=1.0, c=WHITE):
    lat(ST, [(0.34 * s, y), (0.20 * s, y + 0.25 * s), (0.40 * s, y + 0.7 * s), (0.34 * s, y + 1.0 * s), (0.14 * s, y + 1.12 * s), (0.24 * s, y + 1.4 * s), (0.0, y + 1.75 * s)], c, 8, u, w)


def pin(x, z, y, h=2.6, r=0.55, c=WHITE):
    """The white pointed finials over the buttresses."""
    prism(ST, r * 1.15, r * 1.15, y, y + 0.25, c, 4, x, z)
    prism(ST, r * 0.85, 0.12, y + 0.25, y + h, c, 4, x, z, "")


def oph(u, w, y, h, rise):
    return shape(op(u, w, y, y + h, rise))


def arched(u, y, w, h, c=WHITE, t=0.28, d=0.05, bars=False):
    flat(ST, oph(u, w + 2 * t, y - 0.15, h + t + 0.15, w / 2 + t), c, d)
    flat(GL, oph(u, w, y, h, w / 2), PANE, d + 0.05)
    if bars:
        rect(FE, u - 0.05, u + 0.05, y, y + h, (0.3, 0.31, 0.33), d + 0.08)
        rect(FE, u - w / 2, u + w / 2, y + h * 0.55, y + h * 0.55 + 0.08, (0.3, 0.31, 0.33), d + 0.08)


def window_(u, y, w, h, c=WHITE, t=0.25, d=0.04, bars=1):
    rect(ST, u - w / 2 - t, u + w / 2 + t, y - 0.15, y + h + t, c, d)
    rect(GL, u - w / 2, u + w / 2, y, y + h, PANE, d + 0.05)
    if bars:
        rect(ST, u - 0.05, u + 0.05, y, y + h, (0.8, 0.8, 0.78), d + 0.08)


def body(R, y0, y1, c, mat=GR, d=0.35, h=0.6, cc=CREAM_L, all_=False, lim=None):
    """Walls of a body on its mapped outline, with a cornice where it meets the open air."""
    for a, b, L in sides(R):
        f = all_ or free(a, b, R, lim)
        with side(a, b):
            rect(mat, -L / 2, L / 2, y0, y1, c)
            if f:
                cornice(ST, -L / 2 - d * 0.7, L / 2 + d * 0.7, y1 - h, h, d, cc, ends=True)


def ridge_roof(P, y, h, inset=(0.02, 0.02), c=SLATE):
    r = hip(SL, P, y, h, c, inset=inset)
    if r is not None:
        a, b = r
        L = math.dist(a, b)
        for p, q in ((a, b), (b, a)):
            with side(p, q):
                add(LE, [(-L / 2, y + h - 0.14, 0.22), (L / 2, y + h - 0.14, 0.22), (L / 2, y + h + 0.08, 0.0), (-L / 2, y + h + 0.08, 0.0)], LEAD, (0, 1, 1))


def flyer_wall(p, q, w, yp, yq, y0, c=CREAM, top=True):
    """A buttress wall from p (high, against the church) to q (low, outside), with its coping."""
    L = math.dist(p, q)
    with side(p, q):
        slab(GR, [(-L / 2, y0), (L / 2, y0), (L / 2, yq), (L / 2 - 0.9, yq), (-L / 2, yp)], -w / 2, w / 2, c)
        slab(ST, [(-L / 2, yp), (L / 2 - 0.9, yq), (L / 2 - 0.9, yq + 0.22), (-L / 2, yp + 0.22)], -w / 2 - 0.12, w / 2 + 0.12, CREAM_L)


# ── Wings on the Plaza de la Armería ─────────────────────────────────────────
def wings():
    E = 15.0
    for R, holes, F in ((WING_W, [], -13.0), (WING_E, [COURT_2], -3.0)):
        deck(LE, R, E, (0.44, 0.45, 0.47), holes=holes)
        for a, b, L in list(sides(R)):
            f = free(a, b, R)
            with side(a, b):
                rect(GR, -L / 2, L / 2, F, E, GREY)
                if not f:
                    continue
                bx(GR, -L / 2 - 0.1, L / 2 + 0.1, F, 1.1, -0.2, 0.18, GREY_D, "xXZY")
                for y in (5.6, 8.5):
                    bx(ST, -L / 2 - 0.05, L / 2 + 0.05, y, y + 0.3, 0.0, 0.14, WHITE, "xXZYy")
                cornice(ST, -L / 2 - 0.4, L / 2 + 0.4, E - 0.85, 0.85, 0.6, WHITE, ends=True)
                bx(ST, -L / 2, L / 2, E, E + 0.3, -0.4, 0.05, WHITE, "zZY")
                if L > 9:
                    balustrade(ST, -L / 2, L / 2, E + 0.3, 0.95, WHITE, -0.15, 0.6, 0.3)
                else:
                    bx(ST, -L / 2, L / 2, E + 0.3, E + 1.25, -0.4, 0.05, WHITE, "zZY")
                if L < 3.4:
                    continue
                n = max(1, round((L - 1) / 4.4))
                for k in range(n):
                    u = (k - (n - 1) / 2) * (L - 0.8) / n
                    window_(u, 1.7, 1.4, 2.5)
                    for v in (-0.35, 0.0, 0.35):
                        rect(FE, u + v - 0.03, u + v + 0.03, 1.7, 4.2, IRON, 0.14)
                    window_(u, 6.45, 1.1, 0.9, bars=0)
                    window_(u, 9.5, 1.4, 2.6)
                    bx(ST, u - 1.05, u + 1.05, 12.35, 12.6, 0.0, 0.3, WHITE, "xXZYy")
                    if k and L > 9:
                        v = (k - n / 2) * (L - 0.8) / n
                        bx(ST, v - 0.35, v + 0.35, E + 0.3, E + 1.4, -0.45, 0.12, WHITE, "xXzZY")
                for s in (-1, 1):
                    bx(GR, *sorted((s * (L / 2 - 0.9), s * L / 2)), 1.1, E - 0.8, 0.0, 0.16, GREY_L, "xXZ")
    for a, b, L in list(sides(COURT_2)):
        with side(b, a):
            rect(GR, -L / 2, L / 2, 0.0, E, GREY_L)
            for k in range(4):
                u = (k - 1.5) * L / 4.3
                arched(u, 2.0, 2.2, 4.2); window_(u, 9.3, 1.3, 2.4)
            cornice(ST, -L / 2, L / 2, E - 0.5, 0.5, 0.35, WHITE)
    deck("empedrado", COURT_2, 2.0, PAVE)
    deck("jardin", COURT_1, -6.0, (0.50, 0.50, 0.40))
    out = [(-57.7, -5.0), (-26.0, -5.0), (-26.0, 26.7), (-57.7, 26.7)]    # the red roof round the east courtyard
    inn = [(-51.0, 1.5), (-31.8, 1.5), (-31.8, 20.6), (-51.0, 20.6)]
    mid = [((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in zip(out, inn)]
    for A in (out, inn):
        for k in range(4):
            j = (k + 1) % 4
            up(TI, [(A[k][0], E + 0.1, A[k][1]), (A[j][0], E + 0.1, A[j][1]), (mid[j][0], E + 1.9, mid[j][1]), (mid[k][0], E + 1.9, mid[k][1])], TILE)
    for x0, x1 in ((63.5, 75.5), (-58.3, -46.7)):                      # raised attic of the corner pavilions
        with side((x0, 40.4), (x1, 40.4)):
            bx(ST, -5.3, 5.3, E + 0.3, E + 1.9, -3.4, 0.0, WHITE, "xXzZY")


# ── The north front ──────────────────────────────────────────────────────────
def column(u, w, y0, y1, r, ionic=False):
    bx(ST, u - r * 1.35, u + r * 1.35, y0, y0 + 0.35, w - r * 1.35, w + r * 1.35, WHITE, "xXzZY")
    lat(GR if not ionic else ST, [(r * 1.15, y0 + 0.35), (r * 1.15, y0 + 0.6), (r, y0 + 0.7), (r * 0.97, y0 + (y1 - y0) * 0.4), (r * 0.84, y1 - 0.75)], GREY_L, 14, u, w)
    lat(ST, [(r * 0.86, y1 - 0.75), (r * 0.98, y1 - 0.65), (r * 0.98, y1 - 0.55), (r * 1.25, y1 - 0.3)], WHITE, 14, u, w)
    bx(ST, u - r * 1.35, u + r * 1.35, y1 - 0.3, y1, w - r * 1.35, w + r * 1.35, WHITE, "xXzZy")
    if ionic:
        for s in (-1, 1):
            disc(ST, u + s * r * 1.05, y1 - 0.5, 0.26, WHITE, w + r * 1.4, 10)


def front():
    H = 12.45                                                          # half the width between the towers
    a, b = (XC - H, ZF), (XC + H, ZF)
    D = WALL_Z - ZF
    with side(a, b):
        for k in range(12):                                            # the steps
            y = 2.4 - 0.2 * k
            bx(GR, -20.0, 20.0, y - 0.2 if k < 11 else -1.5, y, 0.39 * k - 0.05, 0.39 * (k + 1), GREY_L, "xXZY")
        bx(GR, -H, H, -3.0, 2.4, D, 0.0, GREY_L, "ZY")
        rect(GR, -H, H, 2.4, 26.9, GREY, D)
        for x in (-10.4, -6.4, -2.3, 2.3, 6.4, 10.4):
            column(x, -0.75, 2.4, 12.3, 0.72)
            column(x, -0.75, 16.5, 24.8, 0.58, True)
        for y0, y1, top in ((12.3, 14.5, 15.1), (24.8, 26.6, 27.3)):   # entablatures and their soffits
            bx(GR, -H, H, y0, y1, D, 0.0, GREY_L, "Zy")
            bx(ST, -H, H, y0 + 0.75, y0 + 0.92, -0.1, 0.1, WHITE, "ZYy")
            cornice(ST, -H, H, y1 - 0.1, top - y1 + 0.1, 0.55, WHITE)
            for k in range(41):                                        # dentils
                u = -H + 0.35 + k * (2 * H - 0.7) / 40
                rect(ST, u - 0.14, u + 0.14, y1 - 0.42, y1 - 0.1, WHITE, 0.1)
            deck_y = top
            add(GR, [(-H, deck_y, D), (H, deck_y, D), (H, deck_y, 0.5), (-H, deck_y, 0.5)], GREY_L, (0, 1, 0))
        for y, w in ((15.1, -0.1), (27.3, 0.1)):
            balustrade(ST, -H, H, y, 1.25, WHITE, w, 0.45, 0.32)
            for x in (-10.4, -6.4, -2.3, 2.3, 6.4, 10.4):
                bx(ST, x - 0.6, x + 0.6, y, y + 1.4, w - 0.55, w + 0.18, WHITE, "xXzZY")
        for x in (-10.4, -6.4, 6.4, 10.4):
            statue(x, 28.7, -0.1, 3.7)
        # doors, bronze reliefs, niches with their saints
        for x, w, h in ((0, 3.0, 6.0), (-8.4, 2.2, 4.7), (8.4, 2.2, 4.7)):
            rect(ST, x - w / 2 - 0.35, x + w / 2 + 0.35, 2.4, 2.4 + h + 0.35, WHITE, D + 0.06)
            rect(BR, x - w / 2, x + w / 2, 2.4, 2.4 + h, BRONZE, D + 0.12)
            for i in range(2):
                for j in range(3):
                    rect(BR, x - w / 2 + 0.15 + i * w / 2, x - 0.15 + i * w / 2, 2.7 + j * h / 3, 2.3 + (j + 1) * h / 3, (0.34, 0.29, 0.21), D + 0.16)
        for x in (0.0, -4.35, 4.35, -8.4, 8.4):
            rect(ST, x - 1.4, x + 1.4, 9.0, 11.4, WHITE, D + 0.05)
            rect(BR, x - 1.2, x + 1.2, 9.2, 11.2, BRONZE, D + 0.1)
            if x:
                flat(ST, oph(x, 1.9, 16.7, 3.6, 0.95), WHITE, D + 0.05)
                flat(GR, oph(x, 1.3, 17.0, 3.0, 0.65), GREY_D, D + 0.09)
                statue(x, 17.1, D + 0.4, 2.3)
                rect(ST, x - 1.35, x + 1.35, 21.2, 23.3, MARBLE, D + 0.08)
                rect("marmol", x - 1.1, x + 1.1, 21.45, 23.05, WHITE, D + 0.14)
        window_(0, 16.7, 2.1, 3.3, d=D + 0.05)
        flat("marmol", oph(0, 3.0, 20.7, 3.2, 1.5), MARBLE, D + 0.08)
        disc("marmol", 0, 22.0, 0.8, WHITE, D + 0.2, 10)
        # the crest with the Virgin
        half = [(6.4, 28.5)] + [(3.55 + 2.85 * (1 - t) ** 2.2, 28.5 + 5.6 * t) for t in np.linspace(0.12, 1, 7)] + [(3.55, 35.0)]
        for s in (-1, 1):
            P = [(s * x, y) for x, y in half] + [(s * 1.45, 35.0), (s * 1.45, 28.5)]
            slab(ST, P, -1.75, -0.55, GREY_L)
            bx(ST, *sorted((s * 1.75, s * 3.3)), 28.5, 34.4, -0.55, -0.25, WHITE, "xXZ")
            bx(ST, *sorted((s * 2.25, s * 2.8)), 29.2, 34.0, -0.25, -0.12, GREY_L, "xXZ")
            ring(ST, s * 4.6, 29.35, 0.35, 0.7, WHITE, -0.5, 10)
        arc = [(1.45 * math.cos(t), 32.9 + 1.45 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
        slab(ST, [(1.45, 35.0)] + arc + [(-1.45, 35.0)], -1.75, -0.55, GREY_L)
        cornice(ST, -4.0, 4.0, 34.9, 0.75, 0.7, WHITE, -0.6, ends=True)
        cornice(ST, -4.0, 4.0, 34.9, 0.75, 0.1, WHITE, -1.75, ends=True)
        up_ = [(2.7, 35.6), (2.7, 37.1), (1.55, 37.5), (1.55, 38.2), (0.8, 38.9)]
        slab(ST, up_ + [(-x, y) for x, y in up_[::-1]], -1.6, -0.7, WHITE)
        disc(ST, 0, 36.9, 0.8, GREY_L, -0.64, 12)
        for x in (-2.4, 2.4):
            urn(x, 37.2, -1.15, 0.7)
        urn(0, 38.8, -1.15, 0.8)
        bx(ST, -0.8, 0.8, 28.5, 29.3, -1.4, -0.1, WHITE, "xXzZY")
        statue(0, 29.3, -0.8, 3.3)
        ring("gilt", 0, 32.5, 0.42, 0.52, GOLD, -0.95, 12)
    for a, b, d in (((XC + H, 34.6), (XC - H, 34.6), 0),):             # the back of the front over the nave
        with side(a, b):
            rect(GR, -H, H, 15.0, 27.3, GREY)
    deck(LE, [(XC - H, 34.6), (XC + H, 34.6), (XC + H, WALL_Z), (XC - H, WALL_Z)], 27.3, LEAD)


def towers():
    for s in (-1, 1):
        cx, cz, h = XC + s * 15.99, 38.05, 3.6
        T = lambda k: [(cx - k, cz - k), (cx + k, cz - k), (cx + k, cz + k), (cx - k, cz + k)]
        for f, (a, b, L) in enumerate(sides(T(h))):
            with side(a, b):
                fr = abs((a[1] + b[1]) / 2 - cz - h) < 0.1
                rect(GR, -h, h, -8.0, 26.6, GREY)
                bx(GR, -h - 0.15, h + 0.15, -8.0, 2.4, -0.2, 0.2, GREY_D, "xXZY")
                for q in (-1, 1):
                    for y0, y1 in ((2.4, 14.4), (15.1, 26.5)):
                        bx(ST, *sorted((q * (h - 1.15), q * (h + 0.16))), y0, y1, 0.0, 0.18, GREY_L, "xXZ")
                        bx(ST, *sorted((q * (h - 1.25), q * (h + 0.22))), y1 - 0.55, y1, 0.0, 0.28, WHITE, "xXZy")
                cornice(ST, -h - 0.4, h + 0.4, 14.4, 0.75, 0.6, WHITE, ends=True)
                cornice(ST, -h - 0.45, h + 0.45, 26.5, 0.85, 0.65, WHITE, ends=True)
                if fr:                                                 # royal arms, an angel, a window, a clock-like disc
                    rect("marmol", -2.1, 2.1, 9.2, 12.7, MARBLE, 0.1)
                    slab("marmol", [(-0.9, 9.8), (0.9, 9.8), (1.1, 11.6), (0.5, 12.4), (-0.5, 12.4), (-1.1, 11.6)], 0.1, 0.35, WHITE, back=False)
                    bx("marmol", -1.4, 1.4, 2.9, 3.4, 0.0, 0.6, MARBLE, "xXZYy")
                    statue(0, 3.4, 0.3, 4.2)
                    for q in (-1, 1):
                        flat("marmol", [(q * 0.3, 6.6), (q * 1.25, 7.2), (q * 1.2, 4.6), (q * 0.7, 4.2)], MARBLE, 0.15)
                window_(0, 16.6, 1.7, 3.5)
                disc(ST, 0, 23.6, 1.15, WHITE, 0.06, 16); disc(ST, 0, 23.6, 0.8, GREY_L, 0.12, 16)
        k = 3.35                                                       # plain stage
        for a, b, L in sides(T(k)):
            with side(a, b):
                rect(GR, -k, k, 27.2, 31.6, GREY_L)
                rect(GL, -0.35, 0.35, 28.9, 29.9, PANE, 0.05)
                for q in (-1, 1):
                    rect(ST, *sorted((q * (k - 0.9), q * k)), 27.3, 31.4, GREY, 0.1)
                cornice(ST, -k - 0.3, k + 0.3, 31.4, 0.5, 0.45, WHITE, ends=True)
        k = 2.75                                                       # the belfry, open on its four sides
        for a, b, L in sides(T(k)):
            with side(a, b):
                o = op(0, 2.1, 33.1, 37.1, 1.05)
                wall(GR, -k, k, 31.9, 38.4, GREY_L, 0.0, [o])
                recess(GR, o, 0.6, GREY, GREY_D, pane=None)
                band(ST, o, 0.28, WHITE, 0.06)
                for q in (-1, 1):
                    bx(ST, *sorted((q * 1.95, q * 2.95)), 31.9, 38.2, 0.0, 0.34, GREY_L, "xXZ")
                    bx(ST, *sorted((q * 1.85, q * 3.05)), 37.7, 38.2, 0.0, 0.46, WHITE, "xXZy")
                bx(ST, -1.2, 1.2, 32.75, 33.1, 0.0, 0.5, WHITE, "xXZYy")
                balustrade(ST, -1.05, 1.05, 33.1, 0.75, WHITE, -0.1, 0.3, 0.2)
                cornice(ST, -k - 0.55, k + 0.55, 38.2, 0.65, 0.85, WHITE, ends=True)
                slab(ST, [(-2.3, 38.85), (2.3, 38.85), (0, 40.0)], -0.2, 0.75, WHITE, back=False)
        deck(ST, T(k), 32.0, GREY_D)
        lat(BR, [(0.95, 33.7), (0.75, 34.4), (0.55, 35.3), (0.25, 35.8), (0.0, 35.85)], (0.36, 0.30, 0.20), 12, cx, cz)
        k = 2.5
        for a, b, L in sides(T(k)):
            with side(a, b):
                rect(GR, -k, k, 38.7, 41.4, GREY_L)
                bx(ST, -1.5, 1.5, 40.0, 40.9, 0.0, 0.12, WHITE, "xXZYy")
                for i in range(6):
                    rect(GR, -1.25 + i * 0.44, -1.02 + i * 0.44, 40.1, 40.8, GREY_D, 0.15)
                cornice(ST, -k - 0.2, k + 0.2, 41.3, 0.5, 0.4, WHITE, ends=True)
        prev = (2.62, 41.8)
        for r, y in ((2.05, 42.5), (1.55, 43.4), (1.25, 44.2)):
            prism(SL, prev[0], r, prev[1], y, SLATE, 4, cx, cz, "")
            prev = (r, y)
        for i in range(4):
            with at(90 * i, cx, cz):
                bx(SL, -0.38, 0.38, 42.2, 43.0, 1.2, 2.3, SLATE_D, "xXZ")
                slab(SL, [(-0.5, 43.0), (0.5, 43.0), (0, 43.45)], 1.2, 2.38, SLATE_D, back=False)
                rect(GL, -0.2, 0.2, 42.3, 42.9, PANE, 2.33)
        for r0, r1, y0, y1, m, c in ((1.95, 1.95, 44.2, 44.5, ST, WHITE), (1.45, 1.3, 44.5, 45.4, SL, SLATE), (1.6, 1.6, 45.4, 45.65, LE, LEAD), (1.15, 1.0, 45.65, 46.3, SL, SLATE), (1.25, 1.2, 46.3, 46.5, LE, LEAD), (0.85, 0.16, 46.5, 49.0, SL, SLATE)):
            prism(m, r0, r1, y0, y1, c, 4, cx, cz)
        cross(cx, cz, 48.9, 0.55, 53.0)


def cross(x, z, y, r, y1, w=1.3):
    lat("gilt", [(0, y), (r * 0.75, y + r * 0.3), (r, y + r), (r * 0.75, y + r * 1.7), (0, y + 2 * r)], GOLD, 10, x, z)
    prism(FE, 0.11, 0.08, y + 1.9 * r, y1, IRON, 4, x, z)
    with at(0, x, z):
        h = y1 - w * 0.75
        bx(FE, -w / 2, w / 2, h - 0.07, h + 0.07, -0.05, 0.05, IRON, "xXzZYy")
        bx(FE, -w * 0.62, w * 0.5, h - w * 0.95, h - w * 0.87, -0.04, 0.04, IRON, "xXzZYy")
        rect(FE, w * 0.12, w * 0.5, h - w * 1.05, h - w * 0.77, IRON, 0.06); rect(FE, w * 0.12, w * 0.5, h - w * 1.05, h - w * 0.77, IRON, -0.06)


# ── Nave, transept, crossing ─────────────────────────────────────────────────
NE, NR = 27.4, 31.0                                                    # eaves and ridge of nave and transept


def lunette(u, y, r, w=0.04):
    P = lambda k: [(u + k * math.cos(t), y + k * math.sin(t)) for t in np.linspace(0, math.pi, 13)]
    flat(ST, P(r + 0.35), CREAM_L, w); flat(GL, P(r), PANE, w + 0.05)
    for v in (-r / 3, r / 3):
        rect(ST, u + v - 0.09, u + v + 0.09, y, y + r * 0.93, CREAM_L, w + 0.09)


def nave():
    for R, s, F in ((AISLE_E, -1, -8.0), (AISLE_W, 1, -10.0)):
        body(R, F, 17.4, CREAM)
        xo, xi = (-10.6, 1.9) if s < 0 else (27.5, 15.7)
        xm = -3.9 if s < 0 else 21.2
        up(SL, [(xo + s * 0.4, 17.4, -4.3), (xo + s * 0.4, 17.4, 34.5), (xm, 18.4, 34.5), (xm, 18.4, -4.3)], SLATE)
        up(SL, [(xm, 18.4, -4.3), (xm, 18.4, 34.5), (xi, 20.0, 34.5), (xi, 20.0, -4.3)], SLATE)
        a, b = ((xo, -4.2), (xo, 27.0 if s < 0 else 25.5)) if s < 0 else ((xo, 25.5), (xo, -4.2))
        L = math.dist(a, b)
        with side(a, b):                                               # outer wall: buttresses and arched windows
            n = 5
            g = L / n
            cornice(ST, -L / 2, L / 2, 8.6, 0.4, 0.25, CREAM_L)
            for k in range(n):
                u = -L / 2 + (k + 0.5) * g
                arched(u, 10.0, 1.8, 5.2, CREAM_L, bars=True); arched(u, 2.2, 1.8, 4.4, CREAM_L, bars=True)
                if k:
                    v = -L / 2 + k * g
                    bx(GR, v - 0.65, v + 0.65, F, 14.0, 0.0, 1.9, CREAM, "xXZ")
                    add(ST, [(v - 0.65, 14.0, 1.9), (v + 0.65, 14.0, 1.9), (v + 0.65, 16.4, 0.0), (v - 0.65, 16.4, 0.0)], CREAM_L, (0, 1, 1))
                    for e in (-1, 1):
                        add(GR, [(v + e * 0.65, 14.0, 0.0), (v + e * 0.65, 14.0, 1.9), (v + e * 0.65, 16.4, 0.0)], CREAM, (e, 0, 0))
                    bx(ST, v - 0.45, v + 0.45, 17.4, 18.0, -0.7, 0.2, CREAM_L, "xXzZY")
        for x, z in [(xo + s * 0.1, (-4.2 + k * g) if s < 0 else (25.5 - k * g)) for k in range(1, n)]:
            pin(x, z, 18.0, 2.0, 0.5)
    for s, x in ((-1, 1.88), (1, 15.68)):
        a, b = ((x, -4.35), (x, 34.56)) if s < 0 else ((x, 34.56), (x, -4.35))
        L = 38.9
        with side(a, b):
            rect(GR, -L / 2, L / 2, 16.0, NE, CREAM)
            cornice(ST, -L / 2, L / 2, NE - 0.8, 0.8, 0.5, CREAM_L)
            for k in range(6):
                u = -L / 2 + (k + 0.5) * L / 6
                disc(ST, u, 23.4, 1.95, CREAM_L, 0.04, 18); disc(GL, u, 23.4, 1.5, PANE, 0.1, 18)
                rect(ST, u - 0.07, u + 0.07, 21.9, 24.9, CREAM_L, 0.14); rect(ST, u - 1.5, u + 1.5, 23.33, 23.47, CREAM_L, 0.14)
        for k in range(7):                                             # the flyers, with a finial at each end
            z = -3.6 + k * 6.35
            flyer_wall((x, z), (x + s * 6.0, z), 1.1, 25.6, 21.0, 16.5)
            pin(x + s * 5.45, z, 21.0, 2.2, 0.6)
            with at(0, x + s * 0.35, z):
                bx(ST, -0.45, 0.45, NE - 0.2, NE + 0.7, -0.45, 0.45, CREAM_L, "xXzZY")
                urn(0, NE + 0.7, 0, 0.75)
    ridge_roof([(1.45, -4.35), (1.45, 34.6), (16.1, 34.6), (16.1, -4.35)], NE, NR - NE)


def transept():
    for R, F in ((TRANS_E, -4.0), (TRANS_W, -12.0)):
        body(R, 10.0, NE, CREAM, d=0.5, h=0.8, lim=[CROSSING])
    ridge_roof([(-25.2, -10.8), (-3.9, -10.8), (-3.9, -25.4), (-25.2, -25.4)], NE, NR - NE)
    ridge_roof([(20.9, -10.8), (43.9, -10.8), (43.9, -25.4), (20.9, -25.4)], NE, NR - NE)
    for z, n in ((-11.3, 1), (-24.95, -1)):                            # half-round windows over the side bodies
        for x0, x1 in ((-25.0, -4.4), (21.4, 43.8)):
            a, b = ((x0, z), (x1, z)) if n > 0 else ((x1, z), (x0, z))
            L = x1 - x0
            with side(a, b):
                for u in (-L / 3, 0.0, L / 3):
                    lunette(u, 22.6, 1.8)
    # the side bodies, with the buttress walls that cross their roofs
    for k, R in enumerate(SIDE_FLAT):
        top = 20.6 if k < 4 else 18.6
        body(R, (-4.0, -12.0, -5.0, -12.0, -11.0, -11.0)[k], top, CREAM)
        deck(SL, R, top + 0.03, SLATE)
        for a, b, L in sides(R):
            if L > 3.4 and free(a, b, R) and abs((a[0] + b[0]) / 2 + 25.5) > 0.6:
                with side(a, b):
                    n = max(1, round(L / 5.5))
                    for i in range(n):
                        u = (i - (n - 1) / 2) * L / n
                        arched(u, 11.0, 1.5, 5.6, CREAM_L, bars=True)
    for xs, z0, z1 in (((-18.7, -10.6), -25.2, -31.2), ((28.3, 36.3), -25.2, -31.4), ((-18.7, -10.6), -11.0, -6.0), ((28.3, 36.3), -11.0, -5.0)):
        for x in xs:
            flyer_wall((x, z0), (x, z1), 1.1, 26.0, 21.6, 19.0)
            pin(x, z1 + (0.5 if z1 < z0 else -0.5), 21.6, 2.4, 0.6)
    east_front()
    west_front()


def pediment_window(u, y, w, h, c=WHITE):
    window_(u, y, w, h, c, 0.35, 0.08)
    cornice(ST, u - w / 2 - 0.75, u + w / 2 + 0.75, y + h + 0.6, 0.35, 0.45, c, ends=True)
    slab(ST, [(u - w / 2 - 0.8, y + h + 0.95), (u + w / 2 + 0.8, y + h + 0.95)] + [(u + (w / 2 + 0.8) * math.cos(t), y + h + 0.95 + 0.8 * math.sin(t)) for t in (0.75, 1.57, 2.39)], 0.0, 0.4, c, back=False)


def east_front():
    """The granite front on Calle Bailén: a wide lower storey, a temple front above, volutes, spikes and a cross."""
    a, b = (-25.86, -35.1), (-25.86, -5.7)
    L = 29.4
    u0 = (-18.1) - (a[1] + b[1]) / 2                                   # the axis of the transept
    with side(a, b):
        rect(GR, -L / 2, L / 2, -4.0, 17.2, GREY, 0.06)
        bx(GR, -L / 2 - 0.1, L / 2 + 0.1, -4.0, 4.0, -0.2, 0.2, GREY_D, "xXZY")
        cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 14.6, 0.5, 0.35, GREY_L, ends=True)
        cornice(ST, -L / 2 - 0.4, L / 2 + 0.4, 16.4, 0.8, 0.65, WHITE, ends=True)
        for i in range(12):                                            # banded corners
            for s in (-1, 1):
                rect(ST, *sorted((s * (L / 2 - 2.4), s * L / 2)), 4.1 + i * 0.87, 4.85 + i * 0.87, GREY_L, 0.14)
        for d in (3.6, 6.4):
            for s in (-1, 1):
                x = u0 + s * d
                bx(GR, x - 0.75, x + 0.75, 4.0, 13.4, 0.0, 0.32, GREY_L, "xXZ")
                bx(ST, x - 0.95, x + 0.95, 13.4, 14.2, 0.0, 0.5, WHITE, "xXZYy")
        for i in range(5):
            bx(GR, u0 - 8.5, u0 + 8.5, -4.0, 4.0 - 0.33 * i, 0.4 * i, 0.4 * i + 0.42, GREY_L, "xXZY")
        flat(ST, oph(u0, 4.0, 4.0, 9.6, 2.0), WHITE, 0.1)
        flat("marmol", oph(u0, 3.2, 9.6, 3.2, 1.6), MARBLE, 0.15)
        disc("marmol", u0, 11.0, 0.7, WHITE, 0.3, 10)
        rect(BR, u0 - 1.4, u0 + 1.4, 4.0, 9.2, (0.20, 0.25, 0.21), 0.16)
        for s in (-1, 1):
            x = u0 + s * 9.3
            if abs(x) < L / 2 - 1.2:
                rect(ST, x - 1.2, x + 1.2, 4.0, 9.4, WHITE, 0.1); rect(BR, x - 0.85, x + 0.85, 4.0, 7.4, (0.2, 0.16, 0.12), 0.15)
        # the upper storey
        W = 7.1
        wall(GR, u0 - W, u0 + W, 17.2, NE + 0.3, GREY, 0.02)
        for x in (-6.5, -3.6, 3.6, 6.5):
            bx(GR, u0 + x - 0.55, u0 + x + 0.55, 17.6, 25.6, 0.0, 0.26, GREY_L, "xXZ")
            bx(ST, u0 + x - 0.7, u0 + x + 0.7, 25.2, 25.8, 0.0, 0.4, WHITE, "xXZYy")
        pediment_window(u0, 19.0, 2.3, 4.0)
        for x in (-5.05, 5.05):
            flat(ST, oph(u0 + x, 1.6, 19.4, 3.4, 0.8), WHITE, 0.06); flat(GR, oph(u0 + x, 1.1, 19.7, 2.8, 0.55), GREY_D, 0.1)
            statue(u0 + x, 19.8, 0.3, 2.2)
        for s in (-1, 1):
            P = lambda x: u0 + x
            x1 = min(6.2, L / 2 - 7.1 - s * u0)
            Q = [(P(s * (7.1 + x1)), 17.2), (P(s * 7.1), 17.2), (P(s * 7.1), 24.6)] + [(P(s * (7.1 + x1 * (1 - math.cos(t)))), 18.6 + 6.0 * (1 - math.sin(t))) for t in np.linspace(0.3, math.pi / 2, 7)] + [(P(s * (7.1 + x1)), 18.6)]
            slab(GR, Q, -0.9, 0.05, GREY)
            for r0, r1 in ((0.75, 0.95), (0.35, 0.5)):
                flat(ST, [(P(s * 9.6) + r1 * 1.7 * math.cos(t), 18.5 + r1 * 0.8 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 15)[:-1]], WHITE if r0 > 0.5 else GREY_L, 0.1 + 0.03 * (r0 < 0.5))
        pediment(u0, NE + 0.3, W + 0.5, 3.5, GREY, WHITE)
        for s in (-1, 1):
            bx(ST, u0 + s * 6.6 - 0.9, u0 + s * 6.6 + 0.9, NE + 0.9, NE + 2.3, -0.9, 0.3, WHITE, "xXzZY")
            for d in (-0.45, 0.45):
                lat(ST, [(0, NE + 2.3), (0.36, NE + 2.5), (0.36, NE + 2.85), (0, NE + 3.1)], WHITE, 8, u0 + s * 6.6 + d, -0.3)
        bx(ST, u0 - 0.6, u0 + 0.6, 31.2, 32.4, -0.8, 0.3, WHITE, "xXzZY")
    cross(-25.9, -18.1, 32.3, 0.4, 35.2, 1.3)
    for z in (-34.3, -32.2, -8.0, -6.2):
        pin(-25.0, z, 17.2, 4.0, 0.75)


def pediment(u, y, w, h, c, ct):
    cornice(ST, u - w, u + w, y - 0.7, 0.8, 0.7, ct, ends=True)
    flat(GR, [(u - w, y), (u + w, y), (u, y + h)], c, 0.05)
    for s in (-1, 1):
        slab(ST, [(u + s * (w + 0.6), y), (u + s * (w + 0.6), y + 0.55), (u, y + h + 0.6), (u, y + h)], -0.6, 0.65, ct)


def west_front():
    """The plain cream front towards the Campo del Moro, between two round turrets."""
    a, b = (44.32, -11.2), (44.32, -25.0)
    with side(a, b):
        L = 13.8
        rect(GR, -L / 2, L / 2, -13.0, NE, CREAM, 0.05)
        cornice(ST, -L / 2, L / 2, 17.0, 0.6, 0.35, CREAM_L)
        for x in (-6.2, 6.2):
            bx(GR, x - 0.6, x + 0.6, 17.6, NE - 0.6, 0.0, 0.3, CREAM_L, "xXZ")
        cornice(ST, -L / 2 - 0.2, L / 2 + 0.2, 25.4, 0.4, 0.3, CREAM_L)
        pediment_window(0, 19.4, 2.4, 3.8, CREAM_L)
        arched(0, 8.0, 3.0, 6.5, CREAM_L, 0.4, bars=True)
        pediment(0, NE, L / 2 + 0.4, 3.6, CREAM, CREAM_L)
        bx(ST, -0.8, 0.8, 31.0, 32.3, -0.8, 0.3, CREAM_L, "xXzZY")
    cross(44.5, -18.1, 32.2, 0.4, 35.4, 1.4)
    for z in (-10.2, -26.0):
        prism(ST, 1.35, 1.35, -13.0, 30.2, CREAM, 14, 43.6, z, "")
        lat(ST, [(1.35, 30.0), (1.7, 30.2), (1.7, 30.6), (1.25, 30.9), (0.6, 31.7), (0.25, 32.0), (0.0, 33.2)], CREAM_L, 14, 43.6, z)
        for t in range(3):
            with at(90 + 60 * (t - 1), 43.6, z):
                rect(GL, -0.25, 0.25, 28.2, 29.4, PANE, 1.4)


CB = [(-3.9, -32.2), (21.0, -32.2), (21.0, -4.4), (-3.9, -4.4)]


def crossing():
    P0 = 34.4
    deck(ST, CB, P0, CREAM_D)
    for a, b, L in list(sides(CB)):
        with side(a, b):
            rect(GR, -L / 2, L / 2, 17.0, P0, CREAM)
            cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 28.6, 0.5, 0.35, CREAM_L, ends=True)
            cornice(ST, -L / 2 - 0.4, L / 2 + 0.4, P0 - 0.7, 0.7, 0.5, CREAM_L, ends=True)
            balustrade(ST, -L / 2, L / 2, P0, 1.3, WHITE, -0.1, 0.5, 0.33)
            for s in (-1, 1):
                for i in range(5):
                    rect(ST, *sorted((s * (L / 2 - 1.1), s * L / 2)), 29.2 + i * 0.9, 29.98 + i * 0.9, CREAM_L, 0.06)
                x = s * (L / 2 - 3.6)
                window_(x, 30.2, 1.3, 1.9, WHITE, 0.4)
                bx(ST, *sorted((s * (L / 2 - 1.1), s * (L / 2 + 0.05))), P0, P0 + 1.5, -1.1, 0.05, WHITE, "xXzZY")
                bx(ST, s * (L / 2 - 6.4) - 0.6, s * (L / 2 - 6.4) + 0.6, P0, P0 + 1.5, -0.8, 0.12, WHITE, "xXzZY")
                statue(s * (L / 2 - 6.4), P0 + 1.5, -0.35, 3.4, BRONZE, BR)        # the apostles in dark bronze
    for x, z in ((-3.3, -31.6), (20.4, -31.6), (20.4, -5.0), (-3.3, -5.0)):
        statue(x, P0 + 1.5, z, 3.4, BRONZE, BR)


def dome():
    cx, cz = DC
    Y, T = 34.4, 45.0
    R = 10.35                                                          # half the drum between opposite faces
    c = 3.55                                                           # the cut corners: four wide faces, four narrow
    O = [(-R, -R + c), (-R + c, -R), (R - c, -R), (R, -R + c), (R, R - c), (R - c, R), (-R + c, R), (-R, R - c)]
    O = [(cx + x, cz + z) for x, z in O]
    for a, b, L in list(sides(O)):
        with side(a, b):
            rect(GR, -L / 2, L / 2, Y, T, CREAM)
            cornice(ST, -L / 2 - 0.35, L / 2 + 0.35, T - 2.0, 0.35, 0.25, CREAM_L, ends=True)
            cornice(ST, -L / 2 - 0.5, L / 2 + 0.5, T - 0.9, 0.95, 0.95, CREAM_L, ends=True)
            if L > 8:                                                  # the great lunettes between dark panels
                rect(GL, -5.0, 5.0, 39.3, 42.8, (0.30, 0.31, 0.33), 0.04)
                P = lambda k: [(k * math.cos(t), 36.6 + k * 1.03 * math.sin(t)) for t in np.linspace(0, math.pi, 17)]
                flat(ST, P(5.35), CREAM_L, 0.12); flat(ST, P(4.75), WHITE, 0.2); flat(GL, P(4.3), PANE, 0.24)
                for x in (-1.45, 1.45):
                    bx(ST, x - 0.32, x + 0.32, 36.6, 40.6, 0.2, 0.42, CREAM_L, "xXZ")
                for y in (38.2, 39.6):
                    rect(FE, -3.9 if y < 39 else -3.0, 3.9 if y < 39 else 3.0, y, y + 0.09, (0.4, 0.41, 0.42), 0.28)
                rect(GR, -5.4, 5.4, Y, 36.6, CREAM_L, 0.1)
                slab(ST, [(-0.45, 41.2), (0.45, 41.2), (0.65, 43.2), (-0.65, 43.2)], 0.1, 0.5, WHITE, back=False)
                for s in (-1, 1):
                    bx(ST, *sorted((s * (L / 2 - 1.15), s * (L / 2 - 0.1))), Y, 43.0, 0.0, 0.35, CREAM_L, "xXZ")
                disc(ST, 0, T + 0.55, 0.85, WHITE, 0.55, 12)
            else:
                arched(0, 37.2, 1.35, 4.6, CREAM_L, 0.3)
                for s in (-1, 1):
                    bx(ST, *sorted((s * (L / 2 - 0.95), s * (L / 2 - 0.05))), Y, 43.0, 0.0, 0.5, CREAM_L, "xXZ")
    deck(ST, [(cx + (x - cx) * 1.05, cz + (z - cz) * 1.05) for x, z in O], T + 0.04, CREAM_L)
    for x, z in O:
        x, z = cx + (x - cx) * 0.985, cz + (z - cz) * 0.985
        prism(ST, 0.75, 0.75, T, T + 0.8, WHITE, 4, x, z)
        urn(x, T + 0.8, z, 1.15)
    # the slate dome on the same cut square
    B0, H = T + 0.2, 9.0
    ts = np.linspace(0, 1.27, 10)
    pts = lambda k: [(cx + (x - cx) * k, cz + (z - cz) * k) for x, z in O]
    prev = [(x, B0, z) for x, z in pts(0.945)]
    for t in ts[1:]:
        k, y = 0.945 * math.cos(t), B0 + H / math.sin(1.27) * math.sin(t)
        q = [(x, y, z) for x, z in pts(k)]
        for i in range(8):
            up(SL, [prev[i], prev[(i + 1) % 8], q[(i + 1) % 8], q[i]], SLATE)
        for i in range(8):                                             # lead ribs
            p0, p1 = np.array(prev[i]), np.array(q[i])
            d = np.array([p0[0] - cx, 0, p0[2] - cz]); d /= np.linalg.norm(d)
            e = np.array([-d[2], 0, d[0]]) * 0.24
            o = d * 0.10 + np.array([0, 0.08, 0])
            up(LE, [tuple(p0 + e + o), tuple(p0 - e + o), tuple(p1 - e + o), tuple(p1 + e + o)], LEAD)
        prev = q
    for i in range(4):
        with at(90 * i, cx, cz):
            lat_y, w = 49.0, 8.95
            bx(SL, -0.8, 0.8, lat_y - 0.9, lat_y + 0.8, w - 2.2, w, SLATE_D, "xXZY")
            ring(LE, 0, lat_y, 0.55, 1.0, LEAD, w + 0.08, 14); disc(GL, 0, lat_y, 0.56, PANE, w + 0.05, 14)
    lat(LE, [(3.6, 53.9), (3.1, 54.4), (2.5, 55.0), (2.2, 55.6)], LEAD, 8, cx, cz)
    prism(LE, 2.15, 2.05, 55.4, 59.0, (0.42, 0.45, 0.48), 8, cx, cz, "")
    for i in range(8):
        with at(45 * i, cx, cz):
            flat(GL, oph(0, 0.85, 56.0, 2.4, 0.42), (0.55, 0.60, 0.58), 2.02)
        with at(45 * i + 22.5, cx, cz):
            bx(LE, -0.2, 0.2, 55.4, 59.0, 1.95, 2.45, LEAD, "xXZ")
            lat("gilt", [(0, 60.0), (0.2, 60.2), (0, 60.45)], GOLD, 6, 0, 2.55)
    lat(LE, [(2.2, 58.9), (2.95, 59.2), (2.95, 59.6), (2.2, 60.0), (1.75, 60.9), (1.9, 61.0), (1.9, 61.25), (1.4, 61.5), (0.75, 63.6), (0.22, 65.8)], (0.45, 0.48, 0.51), 8, cx, cz)
    cross(cx, cz, 65.6, 0.62, 70.6, 1.9)


# ── The apse and its ring of chapels ─────────────────────────────────────────
AX, AZ = 8.7, -40.6


def buttress_(x, z, dx, dz, F, top, w=1.15, out=1.5):
    """A pier at a corner of the chapels: battered foot, set-back and white finial."""
    ang = math.degrees(math.atan2(dx, dz))
    with at(ang, x, z):
        bx(GR, -w / 2, w / 2, 2.2, top, -0.6, out, CREAM, "xXZY")
        bx(GR, -w / 2 - 0.12, w / 2 + 0.12, F, 0.9, -0.6, out + 0.7, CREAM_D, "xXZ")
        add(ST, [(-w / 2 - 0.12, 0.9, out + 0.7), (w / 2 + 0.12, 0.9, out + 0.7), (w / 2, 2.2, out), (-w / 2, 2.2, out)], CREAM_L, (0, 1, 1))
        for e in (-1, 1):
            add(GR, [(e * w / 2, 0.9, -0.6), (e * w / 2, 0.9, out + 0.7), (e * w / 2, 2.2, out), (e * w / 2, 2.2, -0.6)], CREAM, (e, 0, 0))
        bx(ST, -w / 2 - 0.12, w / 2 + 0.12, top, top + 0.3, -0.4, out + 0.12, CREAM_L, "xXzZYy")
        prism(ST, 0.62, 0.1, top + 0.3, top + 3.1, WHITE, 4, 0, out / 2, "")


def apse():
    E = 27.4
    body(APSE, 14.0, E, CREAM, d=0.5, h=0.8, all_=True)
    pts = [p for p in APSE]
    c0, c1 = (AX, -32.0), (AX, -41.5)
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        if a[1] > -33 and b[1] > -33:
            continue
        if min(a[1], b[1]) > -43.5 and abs(a[0] - b[0]) < 1.2:
            za, zb = max(a[1], -41.5), max(b[1], -41.5)
            up(SL, [(a[0], E, a[1]), (b[0], E, b[1]), (AX, NR, zb), (AX, NR, za)] if za != zb else [(a[0], E, a[1]), (b[0], E, b[1]), (AX, NR, za)], SLATE)
        else:
            up(SL, [(a[0], E, a[1]), (b[0], E, b[1]), (AX, NR, -41.5)], SLATE)
    prism(LE, 0.42, 0.42, NR - 0.4, NR + 0.7, LEAD, 8, AX, -41.5)
    spire(LE, AX, -41.5, NR + 0.7, 0.36, 3.2, LEAD)
    for a, b, L in list(sides(APSE)):
        if max(a[1], b[1]) < -40 and L > 2.0:
            with side(a, b):
                arched(0, 21.0, min(1.5, L * 0.45), 4.0, CREAM_L, 0.25)
                balustrade(ST, -L / 2, L / 2, E, 1.0, WHITE, 0.3, 0.45, 0.3)
    for p in APSE:
        if p[1] < -36:
            d = math.hypot(p[0] - AX, p[1] - AZ)
            pin(p[0] + (p[0] - AX) / d * 0.35, p[1] + (p[1] - AZ) / d * 0.35, E + 0.9, 2.6, 0.55)
    for s, x, x1 in ((-1, 0.35, -5.6), (1, 16.9, 22.8)):               # flyers on the straight part
        for z in (-35.6, -40.4):
            flyer_wall((x, z), (x1, z), 1.1, 25.2, 21.2, 17.0)
            pin(x1 - s * 0.5, z, 21.2, 2.3, 0.6)
    # the chapels
    for k, C in enumerate(CHAPELS):
        F, T = -12.0, 17.2
        cx = sum(p[0] for p in C) / len(C); cz = sum(p[1] for p in C) / len(C)
        big = k < 2
        for a, b, L in list(sides(C)):
            f = free(a, b, C)
            with side(a, b):
                rect(GR, -L / 2, L / 2, F, T, CREAM)
                if not f:
                    continue
                bx(GR, -L / 2, L / 2, F, 0.9, -0.2, 0.3, CREAM_D, "ZY")
                cornice(ST, -L / 2, L / 2, 4.6, 0.45, 0.3, CREAM_L)
                cornice(ST, -L / 2 - 0.2, L / 2 + 0.2, 15.4, 0.8, 0.55, CREAM_L, ends=True)
                bx(ST, -L / 2, L / 2, 16.2, T, -0.4, 0.05, CREAM_L, "zZY")
                balustrade(ST, -L / 2, L / 2, T, 1.05, WHITE, -0.05, 0.45, 0.3)
                if L > 2.4:
                    arched(0, 6.6, min(1.7, L * 0.42), 6.4, CREAM_L, 0.28, bars=True)
                    arched(0, -4.6, 1.3, 3.0, CREAM_L, 0.2)
        if big:
            x0, x1 = min(p[0] for p in C) + 0.6, max(p[0] for p in C) - 0.6
            hip(SL, [(x0, -47.2), (x0, -32.6), (x1, -32.6), (x1, -47.2)], T, 4.4, SLATE, inset=(3.8, 3.8))
            mx = (x0 + x1) / 2
            for z in (-43.4, -36.4):
                spire(LE, mx, z, T + 4.2, 0.3, 2.0, LEAD)
        else:
            ap = (AX + (cx - AX) * 1.0, AZ + (cz - AZ) * 1.0)
            fan(SL, C + C[:1], T, (ap[0], T + 4.6, ap[1]), SLATE)
            spire(LE, ap[0], ap[1], T + 4.4, 0.32, 2.2, LEAD)
        for (p, q, r) in zip(C, C[1:] + C[:1], C[-1:] + C[:-1]):       # a pier at every free corner
            if free(p, q, C) and free(r, p, C) and math.dist(p, r) > 1.2:
                d = math.hypot(p[0] - cx, p[1] - cz)
                buttress_(p[0], p[1], (p[0] - cx) / d, (p[1] - cz) / d, F, T + 0.6)
    for W in BUTTRESS_WALLS:                                           # the buttress walls that rise between them
        d = sorted(W, key=lambda p: math.hypot(p[0] - AX, p[1] - AZ))
        i, o = ((d[0][0] + d[1][0]) / 2, (d[0][1] + d[1][1]) / 2), ((d[-1][0] + d[-2][0]) / 2, (d[-1][1] + d[-2][1]) / 2)
        D = math.dist(i, o)
        u = ((o[0] - i[0]) / D, (o[1] - i[1]) / D)
        flyer_wall((i[0] - u[0] * 0.5, i[1] - u[1] * 0.5), (i[0] + u[0] * 6.4, i[1] + u[1] * 6.4), 1.3, 26.0, 20.6, 15.0)
        pin(i[0] + u[0] * 5.9, i[1] + u[1] * 5.9, 20.6, 3.0, 0.7)
        body(W, -12.0, 17.0, CREAM)
        deck(SL, W, 17.1, SLATE)
        buttress_(o[0], o[1], u[0], u[1], -12.0, 18.4, 1.5, 0.9)
    crypt()


def crypt():
    """The white Romanesque entrance to the crypt on the Cuesta de la Vega, under its battlements."""
    a, b = (15.6, -63.2), (1.8, -63.2)
    L = 13.8
    with side(a, b):
        bx(ST, -L / 2, L / 2, -13.0, -1.6, -5.5, 0.0, WHITE, "xXZ")
        bx(ST, -L / 2 - 0.5, L / 2 + 0.5, -1.6, -0.2, -5.5, 0.6, WHITE, "xXZYy")
        for i in range(26):
            u = -L / 2 + 0.3 + i * (L - 0.6) / 25
            bx(ST, u - 0.13, u + 0.13, -2.2, -1.6, 0.0, 0.5, WHITE, "xXZy")
        for i in range(7):
            u = -L / 2 + 0.3 + i * (L - 0.6) / 6
            bx(ST, u - 0.55, u + 0.55, -0.2, 1.0, 0.1, 0.6, MARBLE, "xXzZY")
        for us in ((-4.9, -3.9), (-1.0, 0.0, 1.0), (3.9, 4.9)):
            for u in us:
                arched(u, -5.6, 0.7, 2.2, MARBLE, 0.15)
        bx(ST, -L / 2, L / 2, -6.3, -6.0, 0.0, 0.25, MARBLE, "xXZYy")
        for u, w, h in ((-4.4, 1.9, 3.0), (0, 2.6, 4.2), (4.4, 1.9, 3.0)):
            for e in (0.9, 0.6, 0.3):
                flat(ST, oph(u, w + 2 * e, -11.0, h + e, w / 2 + e), MARBLE if e != 0.6 else CREAM_L, 0.2 - e * 0.15)
            flat(BR, oph(u, w, -11.0, h, w / 2), (0.16, 0.13, 0.10), 0.2)


def footprint():
    """The OSM outline with the front steps and the crypt entrance, grown by 1 m."""
    steps = [(28.38, 36.56), (28.75, 36.56), (28.75, 46.35), (-11.25, 46.35), (-11.25, 36.37), (-10.74, 36.37)]
    i0, i1 = OUTLINE.index((28.38, 36.56)), OUTLINE.index((-10.74, 36.37))
    return [[round(x, 2), round(z, 2)] for x, z in offset(OUTLINE[:i0] + steps + OUTLINE[i1 + 1:], 1.0)]


def main():
    for f in (wings, front, towers, nave, transept, crossing, dome, apse):
        f()
    save("Q849711", None, vary=0.07, freq=0.05)


if __name__ == "__main__":
    main()
