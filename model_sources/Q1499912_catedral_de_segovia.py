"""
Catedral de Segovia (Q1499912), Nuestra Señora de la Asunción y San Frutos, Segovia (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the last great Gothic cathedral of Spain, begun in 1525 at its west end by Juan Gil de Hontañón and
carried on by his son Rodrigo Gil de Hontañón (died 1577); the head was closed in the 17th century, the crossing
dome by Pedro de Brizuela (finished 1630), the stone top of the tower after the lightning fire of 1614; consecrated
in 1768. The cloister of the old cathedral (Juan Guas, 15th century) was moved here stone by stone. Public domain.

What is modelled: the three stepped tiers of the body and of the head (chapels, aisles and ambulatory, nave and Capilla
Mayor), each with its real windows (paired in the chapels, in threes under an arch in the aisles and the clerestory),
its openwork parapet and its crocketed pinnacles; the flying buttresses; the round stair turrets of the head; the
transept with its rose windows and the Puerta de San Frutos in its deep arch; the west front with the Puerta del Perdón;
the crossing on its square base with four pinnacles, the banded stone dome, the lantern with its spike; the tower with
its panelled storeys, bell openings, corner pinnacles, octagon, dome and lantern; the cloister with its traceried
arches, garden and tiled galleries; the west range, the Sagrario with its slate roof and lantern, the chapter rooms and
the sacristies behind the head.
Not modelled: interiors, sculpture, the railings of the esplanade.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 16786106 and way 1138015768 (the tower) (© OpenStreetMap contributors, ODbL); piers,
  roofs, stair turrets and chapels from the PNOA orthophoto (© IGN, CC BY 4.0).
- Heights: building heights of the IGN (mdsn_e025, LiDAR, 1 m steps): nave 35 m at the eaves and 38 at the ridge,
  aisles 24–26, chapels 15–16, chapter rooms 17–19, west range 15–18, cloister 9–11; OSM: tower 88 m. Crossing, tower
  storeys and Sagrario measured on Wikimedia Commons photographs scaled with those (±1 m).
- Ground: IGN MDT05: the esplanade at the west front (1003 m) is y = 0; the walls go 8 m down.

Axes (docs/MODEL_SPEC.md): +Y up, the west front (Puerta del Perdón) faces +Z (heading 315°), +X points to 225° (the
tower and the cloister are on the +X side). Origin at the centroid of OSM relation 16786106.

    python model_sources/Q1499912_catedral_de_segovia.py   -> models/Q1499912/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

STONE = (0.784, 0.728, 0.637)      # the golden limestone of Segovia
LIGHT = (0.82, 0.77, 0.684)      # pinnacles, parapets, mouldings
SHADE = (0.609, 0.562, 0.491)
DOME = (0.723, 0.688, 0.623)        # weathered stone domes
TILE = (0.56, 0.385, 0.305)
TILE_D = (0.50, 0.40, 0.32)
SLATE = (0.34, 0.37, 0.41)
GLASS = (0.13, 0.135, 0.15)
DARK = (0.09, 0.08, 0.075)
GRASS = (0.32, 0.42, 0.22)
HEDGE = (0.20, 0.31, 0.16)
GRAVEL = (0.72, 0.67, 0.57)
IRON = (0.32, 0.33, 0.34)
ST, TE, PZ = "arenisca", "teja", "pizarra"

FOOT = -8.0
AX = -13.5                       # x of the nave axis
NW, AW, CW0, CW1 = 7.5, 17.5, 28.0, 25.9                       # half widths from the axis: nave, aisles, chapels north / south
WEST, TR0, TR1, HEAD = 50.0, -2.0, -19.0, -32.0
R_APSE, R_AMB, R_CHAP = 7.5, 17.5, 26.0
Y_CH, Y_AI, Y_NA = 14.6, 23.8, 34.6                            # foot of the three parapets
PIERS = [49.2, 38.4, 27.6, 16.9, 6.0]
N_AP = 7


# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 315°) ──────
OUT = [(47.8, 50.7), (46.4, 49.2), (40.7, 49.3), (37.8, 49.4), (32.9, 49.5), (30.0, 49.6), (27.1, 49.6), (14.9, 49.8),
       (12.4, 49.9), (2.9, 50.0), (-7.7, 50.3), (-22.8, 50.5), (-33.9, 50.8), (-37.8, 49.2), (-44.1, 50.0),
       (-46.4, 46.4), (-43.0, 43.3), (-43.3, -10.0), (-43.3, -32.6), (-45.7, -32.6), (-45.7, -37.6), (-42.6, -37.6),
       (-41.4, -41.4), (-38.5, -48.0), (-26.5, -57.6), (-19.8, -58.7), (-15.6, -59.2), (-12.9, -56.2), (-8.5, -57.7),
       (-3.8, -54.7), (-2.0, -54.5), (20.3, -62.9), (30.9, -35.2), (41.8, -35.6), (45.4, -37.9), (45.4, -34.8),
       (46.7, -34.9), (47.0, -19.4), (13.7, -18.9), (13.8, -17.6), (11.1, -17.6), (11.4, -5.2), (12.7, -5.2),
       (12.7, -3.8), (51.3, -4.5), (51.5, 4.6), (50.8, 4.6), (51.5, 35.3), (50.1, 35.4), (48.8, 37.7), (48.7, 48.2)]
GARTH = [(16.2, 30.8), (16.1, 7.1), (39.8, 7.0), (39.8, 30.7)]
TOWER = (12.4, 30.3, 33.9, 49.9)                  # x0, x1, z0, z1 of OSM way 1138015768 (height 88 m)



def poly(r, n=N_AP, c=(AX, HEAD)):
    """Half polygon behind the centre, from the north side round to the south one, as seen from above."""
    return [(c[0] - r * math.cos(math.pi * k / n), c[1] - r * math.sin(math.pi * k / n)) for k in range(n + 1)]


def pin(x, z, y, s, h, crock=4, ang=0.0):
    small = s < 0.4
    pinnacle(ST, x, z, y, s, h, LIGHT, crock=1 if small else min(crock, 4), ang=ang, fin=not small)


def rail(u0, u1, y, w=0.25, h=1.35, step=1.9):
    """The openwork parapet: the pierced panels are drawn as dark quatrefoils between posts."""
    bx(ST, u0, u1, y - 0.35, y, w - 0.55, w + 0.12, LIGHT, "ZyY")
    bx(ST, u0, u1, y + h - 0.22, y + h, w - 0.4, w + 0.05, LIGHT, "ZzYy")
    n = max(1, int(round((u1 - u0) / step)))
    g = (u1 - u0) / n
    for i in range(n):
        u = u0 + (i + 0.5) * g
        slab(ST, [(u - g * 0.5, y), (u - g * 0.30, y), (u + g * 0.5, y + h * 0.62), (u + g * 0.5, y + h - 0.2), (u + g * 0.3, y + h - 0.2), (u - g * 0.5, y + h * 0.22)], w - 0.28, w - 0.05, LIGHT, skip=(0, 2, 3, 5))
        slab(ST, [(u + g * 0.5, y), (u + g * 0.5, y + h * 0.22), (u + g * 0.12, y + h * 0.52), (u + g * 0.02, y + h * 0.34), (u + g * 0.3, y)], w - 0.28, w - 0.05, LIGHT, skip=(0, 4))
        slab(ST, [(u - g * 0.5, y + h - 0.2), (u - g * 0.5, y + h * 0.62), (u - g * 0.12, y + h * 0.36), (u - g * 0.02, y + h * 0.54), (u - g * 0.3, y + h - 0.2)], w - 0.28, w - 0.05, LIGHT, skip=(0, 4))


def three(u, y0, w, h, gap=0.35, mould=True):
    """Three round lights, the middle one higher, under a wide arch: (openings, function that dresses them)."""
    a = w * 0.40
    b = w * 0.24
    al = [op(round(u, 4), a, y0, y0 + h, a / 2)] + [op(round(u + q * (a / 2 + gap + b / 2), 4), b, y0, y0 + h * 0.70, b / 2) for q in (-1, 1)]

    def dress():
        for o in al:
            recess(ST, o, 0.6, STONE, GLASS, k=0.86, n=3)
            band(ST, o, 0.16, LIGHT, 0.05, n=3)
        if mould:
            W = w + 2 * gap + 0.5
            band(ST, op(u, W, y0 + h * 0.55, y0 + h + 0.75, W * 0.42), 0.3, LIGHT, 0.08, n=4)
    return al, dress


def pair(u, y0, w, h, gap=0.55):
    al = [op(round(u + q * (w + gap) / 2, 4), w, y0, y0 + h, w / 2) for q in (-1, 1)]

    def dress():
        for o in al:
            recess(ST, o, 0.55, STONE, GLASS, k=0.86, n=3)
            band(ST, o, 0.2, LIGHT, 0.05, n=3)
    return al, dress


def tier(a, b, y0, y1, groups, parapet=True, string=True):
    """One stretch of wall with its groups of windows, string course and parapet."""
    L = math.dist(a, b)
    with side(a, b):
        al = [o for g in groups for o in g[0]]
        wall(ST, -L / 2, L / 2, y0, y1, STONE, 0.0, al, n=3)
        for g in groups:
            g[1]()
        if string:
            cornice(ST, -L / 2, L / 2, y1 - 0.75, 0.4, 0.22, LIGHT)
        if parapet:
            rail(-L / 2, L / 2, y1)


def lean(a, b, c, d, ya, yb, col=TILE_D):
    """A lean-to roof from the parapet a-b (ya) up to the next wall c-d (yb)."""
    up(TE, [(a[0], ya, a[1]), (b[0], ya, b[1]), (d[0], yb, d[1]), (c[0], yb, c[1])], col)


# ── Nave, aisles, chapels ───────────────────────────────────────────────────
def body():
    for s, cw in ((-1, CW0), (1, CW1)):
        xc, xa, xn = AX + s * cw, AX + s * AW, AX + s * NW
        ends = [WEST] + PIERS[1:] + [TR0]
        for i in range(5):
            z1, z0 = ends[i], ends[i + 1]
            tower_bay = s > 0 and z0 > 28
            sq = (lambda x: ((x, z0), (x, z1))) if s < 0 else (lambda x: ((x, z1), (x, z0)))       # left to right seen from outside
            short = z1 - z0 < 9
            if not tower_bay and s < 0:
                tier(*sq(xc), FOOT, Y_CH, [pair(0.0, 5.2, 1.5, 4.6)])
            elif not tower_bay:
                tier(*sq(xc), 6.0, Y_CH, [])
            tier(*sq(xa), Y_CH - 1, Y_AI, [three(0.0, Y_CH + 2.3, 4.0 if short else 5.0, 4.4)] if not (s > 0 and z0 > 32) else [])
            tier(*sq(xn), Y_AI - 1, Y_NA, [three(0.0, Y_AI + 2.6, 4.2 if short else 5.4, 5.6)])
            if not tower_bay:
                lean((xc - s * 0.5, z1), (xc - s * 0.5, z0), (xa, z1), (xa, z0), Y_CH + 0.15, Y_CH + 1.7)
            lean((xa - s * 0.5, z1), (xa - s * 0.5, z0), (xn, z1), (xn, z0), Y_AI + 0.15, Y_AI + 2.2)
        for k, z in enumerate(PIERS[1:]):
            south = s > 0 and z > 33
            if not south:
                chapel_pier(xc, z, 90 * s, s < 0)
            aisle_pier(xa, z, 90 * s, NW - AW, low=south)
            with at(90 * s, xn, z):                                              # shafts on the high wall
                bx(ST, -0.55, 0.55, Y_AI, Y_NA + 0.9, 0.0, 0.55, LIGHT, "xXZY")
            pin(xn + s * 0.1, z, Y_NA + 0.9, 0.55, 5.6, 3)
        hip(TE, [(AX - NW + 0.4, WEST - 0.6), (AX - NW + 0.4, TR0 - 1), (AX + NW - 0.4, TR0 - 1), (AX + NW - 0.4, WEST - 0.6)], Y_NA + 0.15, 3.9, TILE, (0, 0)) if s < 0 else None


def chapel_pier(x, z, ang, foot=True):
    with at(ang, x, z):
        bx(ST, -0.75, 0.75, FOOT if foot else 8.0, Y_CH + 0.8, -0.3, 1.5, STONE, "xXZY")
        for q in (-1, 1):
            pin(q * 0.72, 1.55, 8.4, 0.3, 5.4, 3)
        pin(0.0, 0.5, Y_CH + 0.8, 0.72, 7.0)


def aisle_pier(x, z, ang, dw, low=False, inner=None, y0=None):
    """The buttress over the chapels with its big pinnacle and the flying buttress over the aisle roof."""
    with at(ang, x, z):
        bx(ST, -0.7, 0.7, Y_CH, Y_AI + 1.6, -0.3, 1.9, STONE, "xXZY")
        for q in (-1, 1):
            pin(q * 0.68, 1.95, Y_CH + 3.4, 0.3, 5.6, 3)
        pin(0.0, 0.7, Y_AI + 1.6, 0.8, 8.4)
        flyer(ST, 0.0, (0.2, Y_AI + 3.0), (dw, Y_AI + 6.0), 0.42, STONE, 0.75, 0.10, 6)


def head():
    # the straight bay of the presbytery and its aisles, both sides
    for s, cw in ((-1, R_CHAP), (1, R_CHAP)):
        sq = (lambda x: ((x, HEAD), (x, TR1))) if s < 0 else (lambda x: ((x, TR1), (x, HEAD)))
        xc, xa, xn = AX + s * cw, AX + s * AW, AX + s * NW
        if s < 0:
            tier(*sq(xc), FOOT, Y_CH, [pair(q * 3.2, 5.2, 1.4, 4.6) for q in (-1, 1)])
        tier(*sq(xa), Y_CH - 1, Y_AI, [three(0.0, Y_CH + 2.3, 5.0, 4.4)])
        tier(*sq(xn), Y_AI - 1, Y_NA, [three(0.0, Y_AI + 2.6, 5.4, 5.6)])
        lean((xc - s * 0.5, HEAD), (xc - s * 0.5, TR1), (xa, HEAD), (xa, TR1), Y_CH + 0.15, Y_CH + 1.7)
        lean((xa - s * 0.5, HEAD), (xa - s * 0.5, TR1), (xn, HEAD), (xn, TR1), Y_AI + 0.15, Y_AI + 2.2)
        aisle_pier(xa, HEAD, 90 * s, NW - AW)
        pin(xn + s * 0.1, HEAD, Y_NA + 0.9, 0.55, 5.6, 3)
        with at(0, AX + s * (R_CHAP - 1.2), HEAD - 3.0):                          # the round stair turrets with their little parapet
            lat(ST, [(2.0, FOOT), (2.0, Y_CH + 1.6), (2.5, Y_CH + 2.3), (2.5, Y_CH + 2.7)], STONE, 18)
            deck(ST, [(2.5 * math.sin(t), 2.5 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 19)[:-1]], Y_CH + 2.7, SHADE)
            lat(ST, [(2.35, Y_CH + 2.7), (2.35, Y_CH + 3.8), (2.05, Y_CH + 3.8), (2.05, Y_CH + 2.7)], LIGHT, 18)
            lat(ST, [(1.3, Y_CH + 2.7), (1.3, Y_CH + 4.4), (1.55, Y_CH + 4.6), (0.9, Y_CH + 5.6), (0.0, Y_CH + 6.2)], LIGHT, 12)
    P0, P1, P2 = poly(R_CHAP), poly(R_AMB), poly(R_APSE)
    ang = lambda k: math.degrees(math.atan2(-math.cos(math.pi * k / N_AP), -math.sin(math.pi * k / N_AP)))       # noqa: E731
    for k in range(N_AP):
        tier(P0[k + 1], P0[k], FOOT, Y_CH, [pair(q * 2.6, 5.2, 1.4, 4.4, 0.9) for q in (0,)] )
        tier(P1[k + 1], P1[k], Y_CH - 1, Y_AI, [three(0.0, Y_CH + 2.3, 4.2, 4.4)])
        w = 1.5
        o = op(0.0, w, Y_AI + 3.0, Y_AI + 8.0, w / 2)
        tier(P2[k + 1], P2[k], Y_AI - 1, Y_NA, [([o], lambda o=o: (recess(ST, o, 0.5, STONE, GLASS, k=0.86, n=3), band(ST, o, 0.2, LIGHT, 0.05, n=3)))])
        q = lambda P, r, i: (AX + (P[i][0] - AX) * r, HEAD + (P[i][1] - HEAD) * r)       # noqa: E731
        lean(q(P0, 0.98, k), q(P0, 0.98, k + 1), P1[k], P1[k + 1], Y_CH + 0.15, Y_CH + 1.7)
        lean(q(P1, 0.97, k), q(P1, 0.97, k + 1), P2[k], P2[k + 1], Y_AI + 0.15, Y_AI + 2.2)
        # a small pinnacle half way along each chapel
        m = ((P0[k][0] + P0[k + 1][0]) / 2, (P0[k][1] + P0[k + 1][1]) / 2)
        a = (ang(k) + ang(k + 1)) / 2 if abs(ang(k) - ang(k + 1)) < 180 else 180.0
        chapel_pier(m[0] + 3.9 * math.cos(math.radians(a)), m[1] - 3.9 * math.sin(math.radians(a)), a)
        chapel_pier(m[0] - 3.9 * math.cos(math.radians(a)), m[1] + 3.9 * math.sin(math.radians(a)), a)
        if 0 < k:
            aisle_pier(*P1[k], ang(k), R_APSE - R_AMB)
            pin(*P2[k], Y_NA + 0.9, 0.55, 5.6, 3, ang(k))
            with at(ang(k), *P2[k]):
                bx(ST, -0.4, 0.4, Y_AI, Y_NA + 0.9, -0.2, 0.5, LIGHT, "xXZY")
    r = NW - 0.4
    hip(TE, [(AX - r, TR1), (AX - r, HEAD), (AX + r, HEAD), (AX + r, TR1)], Y_NA + 0.15, 3.9, TILE, (0, 0))
    fan(TE, [(AX + (x - AX) * 0.95, HEAD + (z - HEAD) * 0.95) for x, z in P2], Y_NA + 0.15, (AX, Y_NA + 4.05, HEAD), TILE)


def transept():
    X0, X1 = AX - CW0, AX + CW1
    zc, hw = (TR0 + TR1) / 2, (TR0 - TR1) / 2
    for (a, b) in (((X0, TR0), (AX - NW, TR0)), ((AX + NW, TR0), (X1, TR0)), ((AX - NW, TR1), (X0, TR1)), ((X1, TR1), (AX + NW, TR1))):
        L = math.dist(a, b)
        o = op(3.0 if (a[0] < AX) == (a[1] == TR0) else -3.0, 2.6, Y_AI + 3.2, Y_AI + 7.6, 1.3)
        o = op(-L / 2 + 5.4 if (a == (X0, TR0) or a == (X1, TR1)) else L / 2 - 5.4, *o[1:])
        tier(a, b, FOOT, Y_NA, [([o], lambda o=o: (recess(ST, o, 0.7, STONE, GLASS, k=0.85, n=4), band(ST, o, 0.3, LIGHT, 0.06, n=4)))])
    for (x0, x1, i0, i1) in ((X0 + 0.8, AX - NW, hw - 0.4, 0), (AX + NW, X1 - 0.8, 0, hw - 0.4)):
        hip(TE, [(x0, TR0 - 0.5), (x1, TR0 - 0.5), (x1, TR1 + 0.5), (x0, TR1 + 0.5)], Y_NA + 0.15, 3.6, TILE, (i0, i1))
    # the two fronts: rose window; on the north the great arch of San Frutos
    for s, x in ((-1, X0), (1, X1)):
        with at(90 * s, x, zc):
            gb = lambda u: Y_NA + 0.8 + 2.2 * (1 - abs(u) / hw)                        # noqa: E731
            if s < 0:
                o = op(0.0, 9.0, FOOT, 17.0, 4.5)
                wall(ST, -hw, hw, FOOT, 0, STONE, 0.0, [], top=lambda u: 1e-3 + gb(u))
                bx(ST, -hw, hw, FOOT, FOOT, 0, 1, STONE, "")
                wall(ST, -6.6, 6.6, FOOT, 20.6, STONE, 4.4, [o], n=7)
                recess(ST, o, 4.35, STONE, SHADE, 4.4, k=0.94, n=7)
                band(ST, o, 0.45, LIGHT, 4.46, n=7)
                bx(ST, -6.6, 6.6, FOOT, 20.6, 0.0, 4.4, STONE, "xXY")
                with at(0, 0, 4.4):
                    cornice(ST, -6.7, 6.7, 19.9, 0.7, 0.4, LIGHT, ends=True)
                    rail(-6.6, 6.6, 20.6)
                for u, w, y0, y1, d in ((-2.7, 0.7, 0, 7.4, 0.9), (2.7, 0.7, 0, 7.4, 0.9), (0, 6.6, 7.4, 8.3, 1.1), (-1.9, 0.5, 8.3, 12.4, 0.7), (1.9, 0.5, 8.3, 12.4, 0.7), (0, 4.8, 12.4, 13.0, 0.8)):
                    bx(ST, u - w / 2, u + w / 2, y0, y1, 0.1, d, (0.70, 0.68, 0.63), "xXZYy")
                add(ST, [(-2.4, 13.0, 0.7), (2.4, 13.0, 0.7), (0, 14.6, 0.7)], (0.70, 0.68, 0.63), (0, 0, 1))
                rect(ST, -1.7, 1.7, 0, 6.2, (0.24, 0.15, 0.10), 0.2); rect(ST, -0.9, 0.9, 8.5, 11.4, DARK, 0.2)
            else:
                wall(ST, -hw, hw, FOOT, 0, STONE, 0.0, [], top=gb)
            y = 27.6 if s < 0 else 26.0
            with at(0, 0, 0, 0):
                disc(ST, 0, y, 2.0, GLASS, 0.05, 20); ring(ST, 0, y, 1.9, 2.5, LIGHT, 0.12, 20)
                for k in range(4):
                    ring(ST, math.cos(k * math.pi / 2) * 0.95, y + math.sin(k * math.pi / 2) * 0.95, 0.62, 0.86, LIGHT, 0.10, 8)
            for q in (-1, 1):                                                  # cresting on the low gable
                a, b = (q * hw, gb(hw)), (0.0, gb(0.0))
                slab(ST, [a, b, (b[0], b[1] + 0.35), (a[0], a[1] + 0.35)], -0.5, 0.35, LIGHT)
                for i in range(9):
                    f = (i + 0.5) / 9
                    u, yy = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f + 0.3
                    slab(ST, [(u - 0.38, yy), (u + 0.38, yy), (u, yy + 1.0)], -0.2, 0.0, LIGHT, skip=(0,))
        for z in (TR0, TR1):
            prism(ST, 1.55, 1.55, FOOT, Y_NA + 1.5, STONE, 8, x, z)
            for y in (Y_CH, Y_AI, Y_NA - 0.4):
                prism(ST, 1.72, 1.72, y, y + 0.45, LIGHT, 8, x, z)
            if s < 0:
                for a in range(0, 360, 90):
                    pin(x + 1.35 * math.sin(math.radians(a + 45)), z + 1.35 * math.cos(math.radians(a + 45)), Y_NA - 5.0, 0.42, 9.0, 4, a)
            pin(x, z, Y_NA + 1.5, 1.05, 12.0 if s < 0 else 8.5, 6)


def west():
    with at(0, AX, WEST):
        gb = lambda u: Y_NA + 0.7 + 3.4 * (1 - abs(u) / NW)                            # noqa: E731
        o = op(0.0, 2.9, 25.0, 31.0, 1.45)
        d = op(0.0, 7.6, 0.0, 12.2, 5.6)
        wall(ST, -NW, NW, FOOT, 0, STONE, 0.0, [d, o], n=5, top=gb)
        recess(ST, o, 0.9, STONE, GLASS, k=0.84, n=5); band(ST, o, 0.45, LIGHT, 0.08, n=5)
        for k in range(4):                                                     # the stepped jambs of the Puerta del Perdón
            f = 1 - k * 0.11
            q = op(0.0, 7.6 * f, 0.0, 12.2 - k * 0.75, 5.6 * f)
            recess(ST, q, 0.65, np.array(STONE) * (0.98 - 0.05 * k), SHADE, -0.65 * k, k=1.0, pane=False, n=5)
            r = op(0.0, 7.6 * (f - 0.11), 0.0, 12.2 - (k + 1) * 0.75, 5.6 * (f - 0.11))
            a, b = shape(q, 0, 5), shape(r, 0, 5)
            strip(ST, [a[-1] if i < 0 else a[i] for i in range(1, len(a))] + [a[0]], b[1:] + [b[0]], STONE, -0.65 * (k + 1))
        q = op(0.0, 7.6 * 0.56, 0.0, 12.2 - 3.0, 5.6 * 0.56)
        flat(ST, shape(q, 0, 5), SHADE, -2.65)
        for s in (-1, 1):
            rect(ST, s * 1.05 - 0.85, s * 1.05 + 0.85, 0, 4.7, (0.26, 0.16, 0.10), -2.6)
        rect(ST, -2.2, 2.2, 4.8, 5.2, LIGHT, -2.55)
        band(ST, d, 0.4, LIGHT, 0.08, n=5)
        cornice(ST, -NW, NW, 14.2, 0.5, 0.3, LIGHT); cornice(ST, -NW, NW, 23.0, 0.5, 0.3, LIGHT)
        cornice(ST, -NW, NW, Y_NA - 0.2, 0.6, 0.35, LIGHT); rail(-NW, NW, Y_NA + 0.5, 0.35, 1.0)
        for q in (-1, 1):
            a, b = (q * NW, gb(NW)), (0.0, gb(0.0))
            slab(ST, [a, b, (b[0], b[1] + 0.4), (a[0], a[1] + 0.4)], -0.7, 0.2, LIGHT)
            for i in range(9):
                f = (i + 0.5) / 9
                u, yy = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f + 0.35
                slab(ST, [(u - 0.35, yy), (u + 0.35, yy), (u, yy + 0.9)], -0.4, -0.2, LIGHT, skip=(0,))
        pin(0, -0.3, gb(0) + 0.3, 0.35, 2.6, 2)
        # the aisles
        for s, cw in ((-1, CW0), (1, CW1)):
            u0, u1 = sorted((s * NW, s * (AW if s > 0 else AW)))
            o = op(s * 12.6, 2.4, Y_CH + 1.6, Y_CH + 6.2, 1.2)
            dd = op(s * 12.6, 3.0, 0.0, 7.4, 2.3)
            wall(ST, u0, u1, FOOT, Y_AI, STONE, 0.0, [dd, o], n=4)
            recess(ST, o, 0.7, STONE, GLASS, k=0.85); band(ST, o, 0.35, LIGHT, 0.06)
            recess(ST, dd, 0.9, STONE, (0.24, 0.15, 0.10), k=0.8); band(ST, dd, 0.45, LIGHT, 0.08)
            cornice(ST, u0, u1, 9.6, 0.4, 0.22, LIGHT); cornice(ST, u0, u1, Y_AI - 0.75, 0.4, 0.22, LIGHT); rail(u0, u1, Y_AI)
            for u, y, h in ((s * NW, Y_NA + 0.6, 10.5), (s * AW, Y_AI + 1.4, 8.0)):
                bx(ST, u - 1.0, u + 1.0, FOOT, y, -0.6, 1.9, STONE, "xXZY")
                for yy in (9.6, 23.0):
                    if yy < y - 2:
                        bx(ST, u - 1.12, u + 1.12, yy, yy + 0.4, 0, 2.02, LIGHT)
                for q in (-1, 1):
                    for yy in (y - 7.0, y - 14.5):
                        pin(u + q * 0.95, 1.9, yy, 0.32, 6.2, 3)
                pin(u, 0.7, y, 0.95, h, 5)
        wall(ST, -CW0, -AW, FOOT, Y_CH, STONE, 0.0, [op(-23.0, 1.8, 5.0, 9.4, 0.9)], n=3)
        o = op(-23.0, 1.8, 5.0, 9.4, 0.9); recess(ST, o, 0.6, STONE, GLASS, k=0.85, n=3); band(ST, o, 0.25, LIGHT, 0.05, n=3)
        rail(-CW0, -AW, Y_CH)
    with at(0, -43.0, 46.6):                                                   # the round turret at the north-west corner
        lat(ST, [(2.4, FOOT), (2.4, Y_CH + 3.6), (2.8, Y_CH + 4.0), (2.8, Y_CH + 4.4), (2.0, Y_CH + 5.6), (0.0, Y_CH + 7.6)], STONE, 18)
        for a in range(0, 360, 45):
            pin(2.45 * math.sin(math.radians(a)), 2.45 * math.cos(math.radians(a)), Y_CH - 1.5, 0.28, 6.0, 2, a)


# ── Domes ──────────────────────────────────────────────────────────────────
def banded(x, z, r, y0, h, r1, n=9, seg=32):
    """A stone dome of overlapping courses, closing on the lantern."""
    P = []
    t1 = math.acos(r1 / r)
    for i in range(n):
        a, b = t1 * i / n, t1 * (i + 1) / n
        f = lambda t: (r * math.cos(t), y0 + h * math.sin(t) / math.sin(t1))            # noqa: E731
        p, q = f(a), f(b)
        P += [(p[0], p[1]), (q[0] + 0.17, q[1] - 0.05)]
    P.append((r1, y0 + h))
    lat(ST, P, DOME, seg, x, z)


def lantern(x, z, y0, r, h1, h2, h3, n=8, col=LIGHT, mat=ST):
    """Foot, open drum with pilasters and scrolls, cornice, little dome and the crocketed spike."""
    prism(mat, r * 1.28, r * 1.28, y0 - 0.3, y0 + 0.35, col, n, x, z)
    prism(mat, r * 1.12, r * 1.0, y0 + 0.35, y0 + 0.2 * h1, col, n, x, z)
    for i in range(n):
        a = 360.0 * i / n
        s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
        with at(a, x + r * 0.8 * s, z + r * 0.8 * c):
            hw = r * 0.8 * math.tan(math.pi / n)
            o = op(0.0, hw * 0.95, y0 + 0.24 * h1, y0 + 0.82 * h1, hw * 0.47)
            wall(mat, -hw, hw, y0 + 0.2 * h1, y0 + h1, col, 0.0, [o], n=2)
            recess(mat, o, 0.25, col, DARK, n=2)
        with at(a + 180.0 / n, x, z):
            bx(mat, -0.13 * r, 0.13 * r, y0 + 0.2 * h1, y0 + h1, 0.7 * r, 1.02 * r, col, "xXZ")
    prism(mat, r * 0.95, r * 1.3, y0 + 0.93 * h1, y0 + h1, col, n, x, z)
    prism(mat, r * 1.3, r * 1.3, y0 + h1, y0 + h1 + 0.3, col, n, x, z)
    y = y0 + h1 + 0.3
    if h2:
        lat(mat, [(r * 1.0, y), (r * 1.05, y + 0.25 * h2), (r * 0.85, y + 0.55 * h2), (r * 0.55, y + 0.8 * h2), (r * 0.36, y + h2)], DOME if mat == ST else SLATE, 16, x, z)
        y += h2
    lat(mat, [(r * 0.42, y), (r * 0.42, y + 0.05 * h3), (r * 0.26, y + 0.12 * h3), (r * 0.32, y + 0.2 * h3), (r * 0.12, y + 0.65 * h3), (r * 0.16, y + 0.7 * h3), (0.0, y + h3)], col if mat == ST else SLATE, 8, x, z)


def cross(x, z, y, h):
    prism("gilt", 0.07, 0.05, y - 0.3, y + h, IRON, 4, x, z)
    with at(0, x, z):
        bx("gilt", -0.28 * h, 0.28 * h, y + 0.6 * h, y + 0.6 * h + 0.12, -0.05, 0.05, IRON)


def crossing():
    z = (TR0 + TR1) / 2
    H = 7.8
    Y = 41.8
    for k in range(4):
        with at(90 * k, AX, z):
            with at(0, 0, H):
                al = [op(q * 3.2, 1.5, Y_NA + 3.6, Y_NA + 6.0, 0.75) for q in (-1, 1)]
                wall(ST, -H, H, Y_NA - 1, Y, STONE, 0.0, al, n=3)
                for o in al:
                    recess(ST, o, 0.4, STONE, GLASS, n=3); band(ST, o, 0.2, LIGHT, 0.05, n=3)
                cornice(ST, -H, H, Y - 0.7, 0.5, 0.3, LIGHT); rail(-H, H, Y, 0.2, 1.1)
    deck(ST, [(AX - H, z - H), (AX + H, z - H), (AX + H, z + H), (AX - H, z + H)], Y, SHADE)
    for sx in (-1, 1):
        for sz in (-1, 1):
            x_, z_ = AX + sx * (H - 0.3), z + sz * (H - 0.3)
            prism(ST, 0.95, 0.95, Y_NA, Y, STONE, 8, x_, z_, caps="")
            pin(x_, z_, Y, 0.95, 8.4, 5)
            for q in ((1.1, 0), (0, 1.1)):
                pin(x_ + sx * q[0] * 0.9, z_ + sz * q[1] * 0.9, Y - 4.6, 0.3, 6.0, 3)
    lat(ST, [(6.9, Y), (6.9, Y + 0.9), (6.6, Y + 1.0)], LIGHT, 32, AX, z)
    banded(AX, z, 6.6, Y + 1.0, 7.0, 2.6)
    lantern(AX, z, Y + 8.0, 2.35, 6.0, 2.4, 5.4)
    cross(AX, z, Y + 22.0, 2.2)


def tower():
    x0, x1, z0, z1 = TOWER
    cx, cz, hw = (x0 + x1) / 2, (z0 + z1) / 2, 8.45
    TOP = 58.5
    LV = [0.0, 12.0, 27.5, 43.5, TOP]
    for k in range(4):
        with at(90 * k, cx, cz):
            with at(0, 0, hw):
                bells = [op(q * 3.05, 2.0, 45.0, 54.2, 1.0) for q in (-1, 1)]
                mid = [op(q * 3.05, 1.5, 30.4, 34.6, 0.75) for q in (-1, 1)] if k in (0, 2) else []
                wall(ST, -hw, hw, FOOT, TOP, STONE, 0.0, mid + bells, n=4)
                for o in bells:
                    recess(ST, o, 1.4, STONE, DARK, k=0.95, n=4); band(ST, o, 0.35, LIGHT, 0.07, n=4)
                    lat("gilt", [(0.0, 50.6), (0.35, 50.4), (0.45, 49.6), (0.75, 48.6)], (0.25, 0.27, 0.24), 10, o[0], -0.9)
                for o in mid:
                    recess(ST, o, 0.8, STONE, DARK, n=4); band(ST, o, 0.25, LIGHT, 0.06, n=4)
                for y in LV[1:-1]:
                    cornice(ST, -hw, hw, y - 0.25, 0.5, 0.28, LIGHT)
                # the panels: two tall arches between thin shafts on every storey
                for i in range(4):
                    a, b = LV[i], LV[i + 1]
                    for u in (-6.2, 0.0, 6.2):
                        bx(ST, u - 0.32, u + 0.32, a + 0.25, b - 0.25, 0.0, 0.42, LIGHT, "xXZ")
                    if i < 3:
                        for q in (-1, 1):
                            for v in (-1, 1):
                                o = op(q * 3.05 + v * 1.45, 2.5, a + 1.0, b - 1.2, 1.25)
                                band(ST, o, 0.2, LIGHT, 0.08, n=3)
                    else:
                        for q in (-1, 1):
                            for v in (-1, 0, 1):
                                band(ST, op(q * 3.05 + v * 1.9, 1.7, b - 3.2, b - 1.0, 0.85), 0.18, LIGHT, 0.08, n=2)
                for u, y in ((0.0, 50.0), (-6.2, 50.0), (6.2, 50.0), (0.0, 33.0)):
                    pin(u, 0.5, y, 0.34, 6.6, 3)
                cornice(ST, -hw, hw, TOP - 0.6, 0.6, 0.35, LIGHT); rail(-hw, hw, TOP, 0.25, 1.3)
        with at(90 * k, cx, cz):                                               # corner buttresses
            prism(ST, 1.35, 1.35, FOOT, TOP + 0.8, STONE, 8, hw - 0.3, hw - 0.3)
            for y in LV[1:]:
                prism(ST, 1.52, 1.52, y - 0.25, y + 0.25, LIGHT, 8, hw - 0.3, hw - 0.3)
            for q in ((1.35, 0.2), (0.2, 1.35)):
                for y in (22.0, 37.0, 51.0):
                    pin(hw - 0.3 + q[0], hw - 0.3 + q[1], y, 0.32, 6.6, 3)
            pin(hw - 0.4, hw - 0.4, TOP + 0.8, 1.15, 12.6, 6)
            for a in range(0, 360, 90):
                b = math.radians(a)
                pin(hw - 0.4 + 1.25 * math.sin(b), hw - 0.4 + 1.25 * math.cos(b), TOP + 0.6, 0.36, 7.2, 3)
    deck(ST, [(cx - hw, cz - hw), (cx + hw, cz - hw), (cx + hw, cz + hw), (cx - hw, cz + hw)], TOP, SHADE)
    R8, YO = 6.75, 70.4
    w = R8 * math.tan(math.pi / 8)
    for i in range(8):
        a = 45 * i
        with at(a, cx + R8 * math.sin(math.radians(a)), cz + R8 * math.cos(math.radians(a))):
            o = op(0.0, 1.5, TOP + 2.4, TOP + 8.6, 0.75)
            wall(ST, -w, w, TOP, YO, STONE, 0.0, [o], n=3)
            recess(ST, o, 0.8, STONE, DARK, n=3); band(ST, o, 0.25, LIGHT, 0.06, n=3)
            rect(ST, -w, w, TOP + 6.9, TOP + 7.2, LIGHT, 0.05) if i % 2 else None
            cornice(ST, -w - 0.2, w + 0.2, YO - 0.9, 0.9, 0.55, LIGHT)
            bx(ST, -w, w, YO, YO + 1.2, -0.15, 0.1, LIGHT, "zZY")
        b = math.radians(a + 22.5)
        r = R8 / math.cos(math.pi / 8)
        lat(ST, [(0.42 * math.sin(t), YO + 1.65 - 0.42 * math.cos(t)) for t in np.linspace(0, math.pi, 6)], LIGHT, 8, cx + r * math.sin(b), cz + r * math.cos(b))
    prism(ST, R8, R8, YO - 0.1, YO, SHADE, 8, cx, cz)
    lat(ST, [(5.7, YO), (5.7, YO + 1.5)], DOME, 32, cx, cz)
    banded(cx, cz, 5.7, YO + 1.5, 6.0, 2.0, 8)
    lantern(cx, cz, YO + 7.5, 1.65, 4.6, 1.6, 4.2)
    cross(cx, cz, 88.6, 1.6)


# ── Cloister and annexes ─────────────────────────────────────────────────────
def cloister():
    gx0, gx1, gz0, gz1 = 16.1, 39.8, 7.0, 30.8
    ox0, ox1, oz0, oz1 = 11.6, 51.3, -4.2, 37.6
    rx0, rx1, rz0, rz1 = 12.4, 47.4, -0.4, 34.2
    E, R_, O = 8.2, 11.2, 9.6
    G = [(gx0, gz0), (gx1, gz0), (gx1, gz1), (gx0, gz1)]
    RR = [(rx0, rz0), (rx1, rz0), (rx1, rz1), (rx0, rz1)]
    OO = [(ox0, oz0), (ox1, oz0), (ox1, oz1), (ox0, oz1)]
    for k in range(4):
        a, b = k, (k + 1) % 4
        up(TE, [(G[a][0], E, G[a][1]), (G[b][0], E, G[b][1]), (RR[b][0], R_, RR[b][1]), (RR[a][0], R_, RR[a][1])], TILE)
        up(TE, [(OO[a][0], O, OO[a][1]), (OO[b][0], O, OO[b][1]), (RR[b][0], R_, RR[b][1]), (RR[a][0], R_, RR[a][1])], TILE)
    for a, b, L in sides(OO):
        with side(a, b):
            wall(ST, -L / 2, L / 2, FOOT, O, STONE, 0.0, [])
            if a[0] > 40 and b[0] > 40 or a[1] < 0 and b[1] < 0:
                for i in range(int(L // 5.5)):
                    u = (i - (int(L // 5.5) - 1) / 2) * 5.5
                    buttress(ST, u, 0.5, [(1.3, FOOT, 7.4)], STONE)
    for b, a, L in sides(G):                                                   # the arches with their tracery, seen from the garden
        with side(a, b):
            n = 5
            g = L / n
            al = [op(round((i - 2) * g, 4), g * 0.70, 0.95, 6.9, g * 0.42) for i in range(n)]
            wall(ST, -L / 2, L / 2, -1.5, E, STONE, 0.0, al, n=4)
            for o in al:
                recess(ST, o, 0.7, STONE, DARK, n=4)
                tracery(ST, o, LIGHT, -0.4, 4, 0.13, True, n=2)
                band(ST, o, 0.22, LIGHT, 0.05, n=4)
            for i in range(n + 1):
                u = -L / 2 + i * g
                if 0 < i < n:
                    buttress(ST, u, 0.38, [(1.1, -1.5, 7.2)], STONE)
                    pin(u, 0.35, 7.2, 0.3, 3.4, 2)
            cornice(ST, -L / 2, L / 2, E - 0.5, 0.45, 0.3, LIGHT)
    deck("cesped", G, 0.0, GRASS)
    mx, mz = (gx0 + gx1) / 2, (gz0 + gz1) / 2
    bx("stone", gx0, gx1, 0.0, 0.05, mz - 1.0, mz + 1.0, GRAVEL, "Y"); bx("stone", mx - 1.0, mx + 1.0, 0.0, 0.06, gz0, gz1, GRAVEL, "Y")
    for x0_, x1_, z0_, z1_ in ((gx0, gx1, gz0, gz0 + 2), (gx0, gx1, gz1 - 2, gz1), (gx0, gx0 + 2, gz0, gz1), (gx1 - 2, gx1, gz0, gz1)):
        bx("stone", x0_, x1_, 0, 0.04, z0_, z1_, GRAVEL, "Y")
    prism(ST, 3.0, 3.0, 0.0, 0.1, GRAVEL, 8, mx, mz); prism(ST, 0.9, 0.9, 0.0, 1.0, LIGHT, 8, mx, mz)
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = mx + sx * 5.4, mz + sz * 5.4
            for q0, q1, q2, q3 in ((-3.4, 3.4, -3.4, -2.8), (-3.4, 3.4, 2.8, 3.4), (-3.4, -2.8, -2.8, 2.8), (2.8, 3.4, -2.8, 2.8)):
                bx("jardin", x + q0, x + q1, 0, 0.7, z + q2, z + q3, HEDGE)
    for x, z, h in ((21.5, 25.5, 9.5), (24.5, 12.0, 7.0), (35.0, 11.5, 10.5), (32.5, 26.0, 6.5)):   # its trees
        prism("jardin", 0.18, 0.12, 0, h * 0.4, (0.30, 0.24, 0.17), 6, x, z)
        m = lathe([(0.0, h * 0.28), (h * 0.17, h * 0.38), (h * 0.25, h * 0.58), (h * 0.18, h * 0.82), (0.0, h)], HEDGE, 9)
        m.v += (np.random.default_rng(int(h * 10)).random(m.v.shape) - 0.5) * h * 0.09
        mesh("jardin", m.T(x, 0, z))
    # the west range on the esplanade
    X0, X1, Z0, Z1, Y = 29.6, 51.0, 37.7, 49.6, 14.4
    for a, b, L in sides([(X0, Z0), (X1, Z0), (X1, Z1), (X0, Z1)]):
        with side(a, b):
            al = [op(round(u, 3), 1.1, y, y + 2.0, h) for u in np.arange(-L / 2 + 2.6, L / 2 - 1.5, 4.0) for y, h in ((4.0, 0.0), (10.0, 0.55))]
            wall(ST, -L / 2, L / 2, FOOT, Y, STONE, 0.0, al, n=2)
            for o in al:
                recess(ST, o, 0.4, STONE, DARK, n=2)
            cornice(ST, -L / 2, L / 2, Y - 0.4, 0.4, 0.3, LIGHT)
    hip(TE, [(X0, Z1 + 0.4), (X1 + 0.4, Z1 + 0.4), (X1 + 0.4, Z0 - 0.3), (X0, Z0 - 0.3)], Y, 3.2, TILE, (0, 0))
    with at(90, X1, (Z0 + Z1) / 2):
        add(ST, [(-6.0, Y, 0), (6.0, Y, 0), (0, Y + 3.2, 0)], STONE, (0, 0, 1))


def annexes():
    # the Sagrario: a cube with a parapet, the octagon, the slate roof and its lantern
    X0, X1, Z0, Z1, Y = 29.8, 46.8, -36.0, -19.4, 20.4
    cx, cz = (X0 + X1) / 2, (Z0 + Z1) / 2
    for a, b, L in sides([(X0, Z0), (X1, Z0), (X1, Z1), (X0, Z1)]):
        with side(a, b):
            o = op(0.0, 2.2, 9.6, 14.6, 1.1)
            wall(ST, -L / 2, L / 2, FOOT, Y, STONE, 0.0, [o], n=4)
            recess(ST, o, 0.8, STONE, GLASS, k=0.8); band(ST, o, 0.3, LIGHT, 0.06)
            cornice(ST, -L / 2, L / 2, Y - 0.6, 0.6, 0.4, LIGHT); rail(-L / 2, L / 2, Y, 0.3)
            cornice(ST, -L / 2, L / 2, 7.0, 0.4, 0.2, LIGHT)
    deck(ST, [(X0, Z0), (X1, Z0), (X1, Z1), (X0, Z1)], Y, SHADE)
    for x in (X0, X1):
        for z in (Z0, Z1):
            prism(ST, 0.75, 0.75, FOOT, Y + 0.8, STONE, 8, x, z); pin(x, z, Y + 0.8, 0.62, 5.4, 4)
    r, YO = 7.1, 27.4
    w = r * math.tan(math.pi / 8)
    for i in range(8):
        a = 45 * i
        with at(a, cx + r * math.sin(math.radians(a)), cz + r * math.cos(math.radians(a))):
            al = [op(0.0, 1.5, Y + 1.0, Y + 3.8, 0.75)] + [op(0.0, 0.8, Y + 5.0, Y + 5.8, 0.4)]
            wall("plaster", -w, w, Y, YO, (0.76, 0.63, 0.47), 0.0, al, n=3)
            for o in al:
                recess(ST, o, 0.4, STONE, GLASS, n=3); band(ST, o, 0.2, LIGHT, 0.05, n=3)
            cornice(ST, -w - 0.1, w + 0.1, YO - 0.4, 0.4, 0.5, LIGHT)
    prism(PZ, r + 0.7, r * 0.6, YO, YO + 2.1, SLATE, 8, cx, cz, caps=""); prism(PZ, r * 0.6, 2.4, YO + 2.1, YO + 4.0, SLATE, 8, cx, cz)
    lantern(cx, cz, YO + 4.2, 1.85, 5.2, 2.0, 5.0, 8, SLATE, PZ)
    cross(cx, cz, YO + 16.6, 2.0)
    # the chapter rooms between the Sagrario and the transept
    A, B, C, E = (5.0, Z1), (X0, Z1), (X0, Z0 + 1.0), (5.0, Z0 + 1.0)
    for a, b in ((B, A)[::-1], (C, E)):
        L = math.dist(a, b)
        with side(a, b):
            al = [op(round((i - 1) * 7.4, 3), 1.8, 7.4, 11.4, 0.9) for i in range(3)]
            wall(ST, -L / 2, L / 2, FOOT, 16.4, STONE, 0.0, al, n=3)
            for o in al:
                recess(ST, o, 0.6, STONE, GLASS, k=0.85, n=3); band(ST, o, 0.25, LIGHT, 0.05, n=3)
            cornice(ST, -L / 2, L / 2, 15.9, 0.5, 0.3, LIGHT); rail(-L / 2, L / 2, 16.4)
    hip(TE, [(4.5, Z1 - 0.5), (X0, Z1 - 0.5), (X0, Z0 + 1.5), (4.5, Z0 + 1.5)], 16.5, 3.0, TILE, (None, 0))
    # the yard between them and the cloister
    P = [(13.7, -18.9), (47.0, -19.4), (46.7, -4.4), (13.7, -4.4)]
    deck("stone", P, -0.6, GRAVEL)
    with side((47.0, -4.4), (47.0, -19.4)):
        bx(ST, -7.5, 7.5, FOOT, 4.2, -0.8, 0.0, STONE, "zZY")
    # the sacristies behind the head: two tiled ranges
    S1 = [(6.0, -36.0), (6.5, -55.0), (18.6, -61.6), (18.8, -36.0)]
    S2 = [(18.8, -36.0), (18.6, -61.6), (20.3, -62.6), (30.6, -35.8)]
    for P, y, h in ((S1, 11.4, 3.4), (S2, 10.4, 0.0)):
        for a, b, L in sides(P):
            with side(a, b):
                n = int(L // 5)
                al = [op(round((i - (n - 1) / 2) * 5.0, 3), 1.2, 4.6, 7.0, 0.0) for i in range(n)]
                wall(ST, -L / 2, L / 2, FOOT, y, STONE, 0.0, al, n=1)
                for o in al:
                    recess(ST, o, 0.35, STONE, DARK, n=1)
                cornice(ST, -L / 2, L / 2, y - 0.4, 0.4, 0.3, LIGHT)
        if h:
            r0, r1 = (12.4, -41.0), (13.6, -53.5)
            up(TE, [(P[0][0], y, P[0][1]), (P[1][0], y, P[1][1]), (r1[0], y + h, r1[1]), (r0[0], y + h, r0[1])], TILE)
            up(TE, [(P[3][0], y, P[3][1]), (P[2][0], y, P[2][1]), (r1[0], y + h, r1[1]), (r0[0], y + h, r0[1])], TILE)
            up(TE, [(P[0][0], y, P[0][1]), (P[3][0], y, P[3][1]), (r0[0], y + h, r0[1])], TILE)
            up(TE, [(P[1][0], y, P[1][1]), (P[2][0], y, P[2][1]), (r1[0], y + h, r1[1])], TILE)
        else:
            up(TE, [(18.8, 12.2, -36.0), (18.6, 12.2, -61.6), (20.3, 10.4, -62.6), (30.9, 10.2, -35.8)], TILE)
            add(ST, [(18.8, 10.0, -36.0), (18.6, 10.0, -61.6), (18.6, 12.2, -61.6), (18.8, 12.2, -36.0)], STONE, (-1, 0, 0))
            add(ST, [(18.8, 10.2, -35.95), (30.9, 10.2, -35.95), (18.8, 12.2, -35.95)], STONE, (0, 0, 1))


def main():
    for f in (body, head, transept, west, crossing, tower, cloister, annexes):
        f()
    save("Q1499912", freq=0.08)


if __name__ == "__main__":
    main()
