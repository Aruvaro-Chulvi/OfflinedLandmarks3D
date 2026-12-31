"""
Catedral del Salvador de Ávila (Q1402296), Ávila — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the chevet by master Fruchel (Giral Fruchel, documented 1172–1192), the nave, towers, cloister and
flying buttresses of the 13th–14th centuries, the Puerta de los Apóstoles moved from the west front to the north
side by Juan Guas (died 1496) in the 15th century, the west portal remade in the 18th century; no single author.
Public domain.

What is modelled: the cimorro (the apse built as a great tower of the city wall: half columns and slits, the heavy
machicolation on corbels, two rings of battlements), the high choir with its battlements and its double flying
buttresses, the transept with its rose windows, the nave with its great traceried windows and brick eaves, aisles,
flyers and pinnacled piers; the north tower with its pairs of stepped buttresses edged with granite balls, its paired
openings, steep gables, diamond frieze, battlements and stone spire; the unfinished south tower; the west front with
the deep portal, the tier of statues and the great window; the chapel of San Segundo with its giant pilasters, oval
windows and balustrade; the Puerta de los Apóstoles; the octagonal chapel; and the cloister with its garden and its
Renaissance cresting.
Not modelled: interiors, sculpture (only suggested), the lions and chains of the square.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap ways 50694497 (outline and building:parts) and 242626759 (the cloister); the nave runs at 90.6°;
  roofs, flyers and piers also from the PNOA orthophoto (© IGN, CC BY 4.0).
- Heights: building heights of the IGN (mdsn_e025, LiDAR, 1 m steps): nave and transept 30–31 m at the ridge, choir 27,
  north tower 42, south tower 29, aisles 13–16, cloister 8, octagonal chapel 18 and 26, the ring of the cimorro 17–20.
  Storeys and openings read on Wikimedia Commons photographs scaled with those (±0.5–1 m).
- Ground: IGN MDT05: 1131 m on the Plaza de la Catedral (y = 0), 1128.5 m outside the cimorro.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z (heading 270.6°), +X to the south (cloister side);
origin on the ground at the centroid of the OSM outline of the cathedral.

    python model_sources/Q1402296_catedral_de_avila.py   -> models/Q1402296/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from meshkit import offset, ring_area  # noqa: E402

# OpenStreetMap © OpenStreetMap contributors, ODbL; metres in the model axes
OUTLINE = [(20.8, -25.1), (20.8, -13.6), (34.8, -13.5), (34.8, 6.4), (21.6, 6.3), (21.6, 15.6), (16.1, 15.6),
           (16.0, 50.5), (13.7, 50.5), (13.7, 48.9), (7.2, 48.9), (7.2, 50.6), (4.9, 50.6), (4.9, 47.4), (0.7, 47.3),
           (-3.4, 47.2), (-3.4, 49.2), (-5.7, 49.3), (-5.6, 47.0), (-12.1, 46.8), (-12.1, 48.7), (-14.2, 48.7),
           (-14.2, 46.7), (-22.1, 46.6), (-22.2, 16.7), (-21.1, 16.7), (-21.1, 15.2), (-20.2, 15.2), (-16.6, 15.2),
           (-16.5, 6.8), (-20.3, 6.8), (-22.1, 6.7), (-22.2, -1.5), (-24.6, -1.5), (-24.6, -3.6), (-22.8, -3.6),
           (-22.7, -11.4), (-24.6, -11.5), (-24.6, -12.5), (-32.5, -12.6), (-32.7, -28.9), (-17.9, -29.0),
           (-17.8, -32.2), (-17.0, -35.5), (-15.4, -38.5), (-13.3, -41.2), (-10.6, -43.8), (-7.0, -46.0),
           (-4.4, -47.0), (-1.9, -47.6), (1.0, -48.0), (3.8, -47.9), (6.7, -47.5), (9.0, -46.7), (11.2, -45.6),
           (13.1, -44.4), (14.6, -42.9), (16.0, -41.4), (17.4, -39.6), (18.5, -37.6), (19.6, -35.1), (20.7, -30.0)]
APSE_ARC = OUTLINE[41:] + [OUTLINE[0]]                      # the cimorro, north end -> south end
CLOISTER_OUT = [(16.0, 49.4), (16.1, 6.4), (57.2, 6.6), (57.1, 20.2), (57.0, 46.7), (26.7, 46.3), (26.7, 50.4),
                (18.0, 50.3), (18.0, 49.4)]
GARTH = [(21.7, 11.6), (52.1, 11.7), (52.0, 40.8), (21.7, 40.4)]
OCTAGON = [(-30.83, -18.2), (-30.88, -23.44), (-27.02, -27.14), (-22.14, -27.07), (-18.54, -23.48), (-18.48, -18.3),
           (-21.97, -14.46), (-26.91, -14.55)]

STONE = (0.80, 0.775, 0.725)        # grey granite of Ávila
LIGHT = (0.87, 0.845, 0.795)
SHADE = (0.665, 0.64, 0.60)
CREAM = (0.80, 0.765, 0.69)          # the limestone of the portals
BRICK = (0.585, 0.44, 0.365)
TILE, TILE_D = (0.55, 0.375, 0.295), (0.47, 0.34, 0.28)
LEAD = (0.47, 0.50, 0.53)
GLASS, DARK, DOOR = (0.13, 0.14, 0.16), (0.075, 0.07, 0.065), (0.24, 0.16, 0.10)
GRASS, HEDGE, GRAVEL = (0.32, 0.42, 0.22), (0.20, 0.31, 0.16), (0.70, 0.66, 0.58)
ST, BR, TE = "sillares", "ladrillo", "teja"
FOOT, OUTG = -6.0, -2.5                 # foot of the walls; the ground outside the cimorro
NX0, NX1 = -5.5, 6.6                    # the central vessel
NXC, NW = (NX0 + NX1) / 2, (NX1 - NX0) / 2
ZT0, ZT1, ZN = -13.6, -1.5, 35.4        # the transept; the west end of the nave between the towers
FLY = (6.9, 17.0, 27.4)


def south(x, z0, z1):
    return side((x, z1), (x, z0))


def north(x, z0, z1):
    return side((x, z0), (x, z1))


def balls(u, w, y0, y1, step=0.85, s=0.17, q=1):
    """The granite balls along the edge u of a buttress whose face is at w."""
    n = int((y1 - y0) / step)
    for i in range(n):
        y = y0 + (i + 0.5) * step
        a, b, t = (u, y - s * 1.3, w), (u, y + s * 1.3, w), (u + q * s, y, w + s)
        add(ST, [a, (u - q * s * 1.5, y, w), t], LIGHT, (0, -0.2, 1))
        add(ST, [b, (u - q * s * 1.5, y, w), t], LIGHT, (0, 0.6, 1))
        add(ST, [a, (u, y, w - s * 1.5), t], LIGHT, (q, -0.2, 0))
        add(ST, [b, (u, y, w - s * 1.5), t], LIGHT, (q, 0.6, 0))


# ── The cimorro ─────────────────────────────────────────────────────────────
def grow(P, d, c):
    """An open line pushed d away from the centre c (each point along the mean normal)."""
    P = np.array(P, float)
    t = np.gradient(P, axis=0)
    n = np.stack([t[:, 1], -t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]
    n[(n * (P - np.array(c))).sum(1) < 0] *= -1
    return [tuple(p) for p in P + n * d]


def resample(P, step):
    P = np.array(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.linspace(0, s[-1], int(round(s[-1] / step)) + 1)
    return [(float(np.interp(v, s, P[:, 0])), float(np.interp(v, s, P[:, 1]))) for v in q]


def cimorro():
    C = (1.4, -29.0)
    arc = resample(APSE_ARC, 2.3)
    if arc[0][0] < arc[-1][0]:
        arc = arc[::-1]                                    # from the south round to the north: left to right outside
    y1, y2, y3, y4 = OUTG + 10.6, OUTG + 14.6, OUTG + 17.2, OUTG + 18.6
    low = list(zip(arc, arc[1:]))
    for i, (a, b) in enumerate(low):
        with side(a, b):
            L = math.dist(a, b)
            o = [op(0, 0.85, OUTG + 4.4, OUTG + 7.4, 0.42)] if i % 4 == 2 else []
            wall(ST, -L / 2 - 0.02, L / 2 + 0.02, FOOT, y1, STONE, 0.0, o, n=2)
            for q in o:
                recess(ST, q, 0.6, LIGHT, DARK, k=0.7, n=2)
                band(ST, q, 0.25, LIGHT, 0.05, n=2)
            for k in (-0.6, 0.6):                          # the corbels of the machicolation
                with at(0, k):
                    P = [(0.0, y1 - 1.5), (0.55, y1 - 0.95), (0.95, y1 - 0.4), (0.95, y1), (0.0, y1)]
                    for q in (-1, 1):
                        add(ST, [(q * 0.27, y, w) for w, y in P], SHADE, (q, 0, 0))
                    for (w0, ya), (w1, yb) in zip(P[:3], P[1:4]):
                        add(ST, [(-0.27, ya, w0), (0.27, ya, w0), (0.27, yb, w1), (-0.27, yb, w1)], LIGHT, (0, -0.6, 1))
    for i in range(2, len(arc) - 1, 4):                    # half columns
        p = grow(arc, 0.05, C)[i]
        lat(ST, [(0.6, FOOT), (0.6, OUTG + 1.2), (0.4, OUTG + 1.4), (0.4, y1 - 2.0), (0.6, y1 - 1.5)], LIGHT, 8, p[0], p[1])

    def crown(P, ya, yb, top, inner, ws=0.0):
        """A wall ring from ya to yb with its walk behind and the pointed merlons."""
        for a, b in zip(P, P[1:]):
            L = math.dist(a, b)
            with side(a, b):
                rect(ST, -L / 2 - 0.02, L / 2 + 0.02, ya, yb, STONE)
                add(ST, [(-L / 2, yb, -0.6), (L / 2, yb, -0.6), (L / 2, yb, 0), (-L / 2, yb, 0)], LIGHT, (0, 1, 0))
                n = max(1, int(round(L / 2.1)))
                for k in range(n):
                    u = (k + 0.5) * L / n - L / 2
                    merlons(ST, u - 0.55, u + 0.55, yb, top - yb, 1.1, 0.0, 0.6, STONE, cap_h=0.55)
        Q = grow(P, -0.6, C)
        for a, b in zip(Q[::-1], Q[::-1][1:]):             # the inside of the parapet
            L = math.dist(a, b)
            with side(a, b):
                rect(ST, -L / 2, L / 2, inner, yb, SHADE)

    P1 = grow(arc, 0.95, C)
    for a, b in zip(P1, P1[1:]):
        L = math.dist(a, b)
        with side(a, b):
            add(ST, [(-L / 2, y1, 0), (L / 2, y1, 0), (L / 2, y1, -1.0), (-L / 2, y1, -1.0)], SHADE, (0, -1, 0))
    crown(P1, y1, y2, y2 + 1.0, y2 - 1.3)
    P2 = grow(arc, -2.3, C)
    for a, b in zip(P2, P2[1:]):
        L = math.dist(a, b)
        with side(a, b):
            rect(ST, -L / 2 - 0.02, L / 2 + 0.02, y2 - 1.4, y3, STONE)
            n = max(1, int(L / 0.95))
            for k in range(n):
                u = (k + 0.5) * L / n - L / 2
                add(ST, [(u - 0.2, y3 - 0.7, 0), (u + 0.2, y3 - 0.7, 0), (u + 0.2, y3, 0.5), (u - 0.2, y3, 0.5)], SHADE, (0, -0.6, 1))
            add(ST, [(-L / 2, y3, 0), (L / 2, y3, 0), (L / 2, y3, 0.5), (-L / 2, y3, 0.5)], SHADE, (0, -1, 0))
    crown(grow(arc, -1.8, C), y3, y4, y4 + 1.4, y4 - 1.3)
    deck(ST, grow(arc, 0.4, C), y2 - 1.3, SHADE)
    deck(ST, [(16.4, ZT0), (-14.2, ZT0)] + grow(arc, -2.4, C)[::-1], y4 - 1.3, SHADE)
    # the straight walls back to the transept, over the chapels
    for x, sd in ((16.4, south), (-14.2, north)):
        with sd(x, -31.0 if x > 0 else -30.0, ZT0):
            L = (-31.0 if x > 0 else -30.0) - ZT0
            rect(ST, L / 2, -L / 2, 8.0, y4 - 1.3, STONE)
    with south(20.8, -26.0, ZT0):
        rect(ST, -6.2, 6.2, FOOT, 13.0, STONE)
    up(TE, [(20.8, 13.0, -26.0), (20.8, 13.0, ZT0), (16.4, 15.4, ZT0), (16.4, 15.4, -26.0)], TILE)


def choir():
    zc, E = -28.0, 25.6
    semi = [(NXC + NW * math.cos(a), zc - NW * math.sin(a)) for a in np.linspace(0, math.pi, 8)]
    ring_ = [(NX1, ZT0)] + [(NX1, zc)] + semi[1:-1] + [(NX0, zc), (NX0, ZT0)]
    for a, b, L in sides(ring_, False):
        with side(a, b):
            if L > 9:
                al = [op((i - 1.5) * 3.6, 1.9, 17.6, 23.2, 1.5) for i in range(4)]
            else:
                al = [op(0, 1.5, 17.6, 23.2, 1.2)]
            wall(ST, -L / 2, L / 2, 14.0, E, STONE, 0.0, al, n=2)
            for o in al:
                window(ST, o, 0.6, LIGHT, GLASS, 2 if L > 9 else 0, 0.16, 0.2, n=2)
            cornice(ST, -L / 2, L / 2, E - 0.5, 0.5, 0.35, LIGHT)
            merlons(ST, -L / 2, L / 2, E, 1.5, 0.95, 0.75, 0.5, STONE, 0.3, 0.35)
    # the grey roof behind the battlements
    up("lead", [(NX1 - 0.3, E, ZT0), (NX1 - 0.3, E, zc), (NXC, 27.4, zc), (NXC, 27.4, ZT0)], LEAD)
    up("lead", [(NX0 + 0.3, E, ZT0), (NX0 + 0.3, E, zc), (NXC, 27.4, zc), (NXC, 27.4, ZT0)], LEAD)
    fan("lead", [(NXC + (x - NXC) * 0.95, zc + (z - zc) * 0.95) for x, z in semi], E, (NXC, 27.4, zc), np.array(LEAD) * 0.94)

    def buttr(px, pz, ang, reach, y):
        """A pier of the chevet at reach metres from the wall point (px, pz), with its two flyers."""
        with at(ang, px, pz):
            slab(ST, [(-0.6, 13.0), (0.6, 13.0), (0.6, y), (-0.6, y)], reach - 1.0, reach + 1.0, STONE, skip=(0, 2))
            add(ST, [(-0.7, y, reach + 1.1), (0.7, y, reach + 1.1), (0.7, y + 1.0, reach - 1.0), (-0.7, y + 1.0, reach - 1.0)], LIGHT, (0, 1, 0.4))
            pinnacle(ST, 0, reach + 0.3, y + 0.2, 0.42, 2.6, LIGHT, gab=False)
            flyer(ST, 0, (reach - 0.9, y - 0.6), (0.0, 23.6), 0.4, STONE, 0.8, 0.35, 5)
            flyer(ST, 0, (reach - 0.9, y - 4.2), (0.0, 19.8), 0.4, SHADE, 0.7, 0.3, 4)

    for z in (-17.2, -20.9, -24.6, -28.2):
        buttr(NX1, z, 90, 8.6, 21.4)
        buttr(NX0, z, -90, 7.4, 21.4)
    for a in (28, 62, 90, 118, 152):
        t = math.radians(a)
        buttr(NXC + NW * math.cos(t), zc - NW * math.sin(t), 90 + a, 8.2, 21.0)


# ── Nave and transept ────────────────────────────────────────────────────────
def screen(o, d, c):
    """The great windows of the nave: a row of lights, and above it the net of circles of the head."""
    u, w, y0, ap, r = o
    b = recess(ST, o, d, c, GLASS, k=0.94, n=5)
    W, t, z = b[1], 0.15, -d + 0.12
    ys = ap - r
    n = max(3, int(round(W / 1.15)))
    g = W / n
    band(ST, o, 0.5, LIGHT, 0.08, n=5)
    for i in range(1, n):
        x = u - W / 2 + i * g
        rect(ST, x - t / 2, x + t / 2, y0, ys, LIGHT, z)
    for i in range(n):
        x = u - W / 2 + (i + 0.5) * g
        strip(ST, curve(g, ys, g * 0.5, x, 2), curve(g * 0.8, ys - 0.16, g * 0.4, x, 2), LIGHT, z)
    rect(ST, u - W / 2, u + W / 2, ys, ys + 0.2, LIGHT, z + 0.02)
    rect(ST, u - W / 2, u + W / 2, y0 + 1.4, y0 + 1.6, LIGHT, z + 0.02)
    R = g * 0.5
    h, r2 = W / 2, b[4]
    k = (r2 * r2 + h * h) / (2 * h)                        # radius of the two arcs of the head
    for j in range(int(r2 / (g * 0.87)) + 1):
        y = ys + 0.2 + R + j * g * 0.87
        for i in range(-n, n + 1):
            x = (i + (0.5 if (j + n) % 2 == 0 else 0.0)) * g
            if (abs(x) + k - h) ** 2 + (y - ys) ** 2 < (k - R * 0.75) ** 2:
                ring(ST, u + x, y, R * 0.68, R, LIGHT, z, 8)


def nave():
    E, R = 28.4, 30.8
    bays = [(ZT1, FLY[0])] + list(zip(FLY, FLY[1:])) + [(FLY[2], ZN)]
    for x, sd, zs in ((NX1, south, 1), (NX0, north, -1)):
        with sd(x, ZT1, ZN):
            L, zm = ZN - ZT1, (ZN + ZT1) / 2
            uz = lambda z: (zm - z) * zs                   # noqa: E731
            al = [op(round(uz((a + b) / 2), 3), min(8.2, b - a - 2.0), 15.2, 25.2, min(8.2, b - a - 2.0) * 0.62) for a, b in bays]
            wall(ST, -L / 2, L / 2, 12.0, 26.0, STONE, 0.0, al, n=5)
            for o in al:
                screen(o, 0.8, STONE)
            rect(BR, -L / 2, L / 2, 26.0, E, BRICK, 0.04)
            cornice(BR, -L / 2, L / 2, E - 0.3, 0.3, 0.35, BRICK)
            for z in FLY:
                u = uz(z)
                s = 1.05
                with at(0, u, 0):                          # the pier over the aisle, its flyer and its pinnacle
                    w0, w1 = 7.0, 9.6
                    yp = 25.6
                    bx(ST, -s, s, FOOT, yp, w0, w1, STONE, "xXzZ")
                    cornice(ST, -s, s, yp - 0.4, 0.4, 0.25, LIGHT, w1)
                    deck(ST, [(-s, w0), (s, w0), (s, w1), (-s, w1)], yp, LIGHT)
                    pinnacle(ST, 0, (w0 + w1) / 2, yp, 0.95, 7.0, LIGHT, 0.25, crock=6)
                    flyer(ST, 0, (w0, 23.2), (0.0, 25.6), 0.55, STONE, 0.9, 0.35, 6)
    hip(TE, [(NX0 - 0.45, ZN), (NX0 - 0.45, ZT0 + 6), (NX1 + 0.45, ZT0 + 6), (NX1 + 0.45, ZN)], E, R - E, TILE, (0, 0))
    # the aisles
    with south(16.1, ZT1, ZN):
        L = ZN - ZT1
        al = [op(round((L / (len(bays))) * (i - 1.5), 2), 1.6, 9.2, 12.0, 1.0) for i in range(4)]
        wall(ST, -L / 2, L / 2, FOOT, 13.2, STONE, 0.0, al, n=2)
        for o in al:
            window(ST, o, 0.5, LIGHT, GLASS, 0, n=2)
        cornice(ST, -L / 2, L / 2, 12.8, 0.4, 0.3, LIGHT)
    up(TE, [(16.5, 13.1, ZT1), (16.5, 13.1, ZN), (NX1, 15.2, ZN), (NX1, 15.2, ZT1)], TILE)
    up(TE, [(-13.6, 13.6, ZT1), (-13.6, 13.6, ZN), (NX0, 15.2, ZN), (NX0, 15.2, ZT1)], TILE)


def transept():
    E, R = 28.6, 31.0
    x0, x1 = -22.7, 24.0
    for a, b, y in (((NX0, ZT1), (x0, ZT1), 0), ((x1, ZT1), (NX1, ZT1), 0), ((x0, ZT0), (-14.2, ZT0), 1), ((NX1, ZT0), (x1, ZT0), 1),
                    ((-14.2, ZT0), (NX0, ZT0), 1)):
        a, b = (b, a) if y == 0 else (b, a)
        L = math.dist(a, b)
        with side(a, b):
            rect(ST, -L / 2, L / 2, FOOT, 25.6, STONE)
            rect(BR, -L / 2, L / 2, 25.6, E, BRICK, 0.03)
            cornice(BR, -L / 2, L / 2, E - 0.3, 0.3, 0.35, BRICK)
    zc, hw = (ZT0 + ZT1) / 2, (ZT1 - ZT0) / 2
    for x, sd, sg in ((x1, south, 1), (x0, north, -1)):
        with sd(x, ZT0, ZT1):
            if sg > 0:                                     # the great rose of the south
                y, r = 22.6, 3.3
                al = [op(0, 7.6, 18.8, 26.4, 3.8)]
                wall(ST, -hw, hw, FOOT, 26.6, STONE, 0.0, al, n=6)
                recess(ST, al[0], 0.7, STONE, SHADE, n=6)
                for k in range(3):
                    ring(ST, 0, y, r + 0.45 * k, r + 0.45 * k + 0.36, LIGHT, -0.68 + 0.25 * k, 24)
                rose(ST, 0, y, r, LIGHT, GLASS, -0.66, 12, 0.2)
                for i in range(12):
                    a = 2 * math.pi * (i + 0.5) / 12
                    ring(ST, 0.62 * r * math.cos(a), y + 0.62 * r * math.sin(a), 0.32, 0.45, LIGHT, -0.5, 8)
            else:
                al = [op(q * 1.75, 2.5, 13.6, 20.6, 2.0) for q in (-1, 1)]
                wall(ST, -hw, hw, FOOT, 26.6, STONE, 0.0, al, n=3)
                for o in al:
                    window(ST, o, 0.6, LIGHT, GLASS, 2, 0.17, 0.35, n=3)
                ring(ST, 0, 23.6, 1.7, 2.2, LIGHT, 0.08, 16)
                rose(ST, 0, 23.6, 1.7, LIGHT, GLASS, 0.03, 8, 0.15, seg=16)
            rect(BR, -hw, hw, 26.6, E, BRICK, 0.03)
            cornice(BR, -hw, hw, E - 0.3, 0.3, 0.35, BRICK)
            for q in (-1, 1):                              # the corner buttresses with their brick caps
                a, b = sorted((q * hw, q * (hw - 2.5)))
                bx(ST, a, b, FOOT, 26.0, -0.4, 1.7, STONE, "xXzZ")
                bx(BR, a, b, 26.0, 28.9, -0.4, 1.7, BRICK, "xXzZ")
                for y in (9.0, 17.5, 25.6):
                    cornice(ST, a, b, y, 0.35, 0.18, LIGHT, 1.7, True)
                hip(TE, [(a - 0.3, 2.0), (b + 0.3, 2.0), (b + 0.3, -0.7), (a - 0.3, -0.7)], 28.9, 0.7, TILE)
    hip(TE, [(x0 - 0.5, ZT1 + 0.4), (x1 + 0.5, ZT1 + 0.4), (x1 + 0.5, ZT0 - 0.4), (x0 - 0.5, ZT0 - 0.4)], E, R - E, TILE, (3.0, 3.0))
    # the sacristies south of the transept
    for (a, b, c, e), y, h in (((16.1, 34.8, ZT1, 6.4), 13.0, 2.4), ((24.0, 34.8, -13.5, ZT1), 12.4, 2.0)):
        for p, q, L in sides([(a, c), (b, c), (b, e), (a, e)]):
            with side(p, q):
                al = [op((i - 1) * 5.0, 1.0, 5.0, 6.8, 0) for i in range(3)] if L > 10 else []
                wall(ST, -L / 2, L / 2, FOOT, y, STONE, 0.0, al, n=1)
                for o in al:
                    recess(ST, o, 0.35, LIGHT, DARK, n=1)
                cornice(ST, -L / 2, L / 2, y - 0.35, 0.35, 0.35, LIGHT)
        hip(TE, [(a - 0.4, e + 0.4), (b + 0.4, e + 0.4), (b + 0.4, c - 0.4), (a - 0.4, c - 0.4)], y, h, TILE_D)


def octagon():
    """The chapel of the Velada: a plain square block, the brick octagon with its round windows and the lead roof."""
    P = [(-32.7, -28.9), (-16.5, -28.9), (-16.5, -12.6), (-32.7, -12.6)]
    for a, b, L in sides(P):
        with side(a, b):
            al = [op(0, 1.7, 11.0, 13.8, 0)]
            wall(ST, -L / 2, L / 2, FOOT, 17.2, STONE, 0.0, al, n=1)
            recess(ST, al[0], 0.5, LIGHT, DARK, n=1)
            band(ST, al[0], 0.3, LIGHT, 0.05, True, n=1)
            cornice(ST, -L / 2, L / 2, 16.6, 0.8, 0.55, LIGHT, 0.0, True)
            for q in (-1, 1):
                a_, b_ = sorted((q * L / 2, q * (L / 2 - 1.2)))
                rect(ST, a_, b_, FOOT, 16.6, LIGHT, 0.14)
    deck("lead", P, 17.35, LEAD)
    O = OCTAGON
    c = np.mean(np.array(O), 0)
    for a, b, L in sides(O):
        with side(a, b):
            rect(BR, -L / 2, L / 2, 17.3, 23.4, BRICK)
            for q in (-1, 1):
                a_, b_ = sorted((q * L / 2, q * (L / 2 - 0.5)))
                rect(ST, a_, b_, 17.3, 23.4, LIGHT, 0.08)
            disc(ST, 0, 20.6, 1.35, DARK, 0.05, 14)
            ring(ST, 0, 20.6, 1.3, 1.85, LIGHT, 0.12, 14)
            cornice(ST, -L / 2, L / 2, 23.0, 0.7, 0.6, LIGHT, 0.0, True)
    Q = [tuple(c + (np.array(p) - c) * 1.09) for p in O]
    fan("lead", Q + Q[:1], 23.7, (c[0], 26.6, c[1]), LEAD)
    lat(ST, [(0.35, 26.3), (0.2, 27.0), (0.4, 27.4), (0.0, 28.2)], LIGHT, 6, c[0], c[1])


# ── The west ─────────────────────────────────────────────────────────────────
def pair(y0, y1, w, u=2.0, gable=0.0, cm=LIGHT, rings=2):
    return [op(q * u, w, y0, y1, w * 0.6) for q in (-1, 1)]


def tower_opening(o, gab=0.0):
    recess(ST, o, 1.2, STONE, DARK, k=0.92, n=3)
    for k in range(3):
        band(ST, (o[0], o[1] + 0.5 * k, o[2], o[3] + 0.3 * k, o[4] * (1 + 0.5 * k / o[1])), 0.16, LIGHT if k % 2 == 0 else SHADE, 0.2 - 0.05 * k, n=3)
    if gab:
        h, y = o[1] * 0.72, o[3] - 0.6
        for q in (-1, 1):
            bar(ST, (o[0] + q * h, y), (o[0], y + gab), 0.34, LIGHT, 0.22)


def corner(u0, u1, w, top, bal=True, strings=(10.0, 18.0, 25.6, 33.0), pin=True, y0=FOOT):
    """One buttress of a tower: shaft, strings, balls on both edges and its pinnacle."""
    bx(ST, u0, u1, y0, top, 0.0, w, STONE, "xXzZY")
    for y in strings:
        if y < top - 2:
            cornice(ST, u0, u1, y, 0.35, 0.16, LIGHT, w, True)
    if bal:
        for u, q in ((u0, -1), (u1, 1)):
            balls(u, w, 13.0, top - 0.5, q=q)
    if pin:
        m, r = (u0 + u1) / 2, (u1 - u0) / 2
        cornice(ST, u0, u1, top - 0.4, 0.4, 0.2, LIGHT, w, True)
        pinnacle(ST, m, w / 2 + 0.1, top, r * 0.72, 4.4, LIGHT, 0.12, crock=6)


def north_tower():
    x0, x1, z0, z1, T = -14.2, -3.4, ZN, 46.9, 40.6
    F = [((x0, z1), (x1, z1)), ((x1, z1), (x1, z0)), ((x1, z0), (x0, z0)), ((x0, z0), (x0, z1))]
    for i, (a, b) in enumerate(F):
        L = math.dist(a, b)
        with side(a, b):
            al = pair(14.6, 19.8, 1.9) + pair(27.0, 32.6, 1.9)
            wall(ST, -L / 2, L / 2, FOOT, T, STONE, 0.0, al, n=3)
            for o in al:
                tower_opening(o, 3.9 if o[2] > 20 else 0.0)
            y0, y1 = 37.4, 39.9                            # the frieze of lozenges
            rect(ST, -L / 2 + 1, L / 2 - 1, y0, y1, SHADE, 0.03)
            n, k = 9, (L - 2) / 9
            for j in range(-1, n + 1):
                for s in (-1, 1):
                    ua = -L / 2 + 1 + (j + 0.5) * k
                    ub = ua + s * k * 1.25
                    ca, cb = max(min(ua, L / 2 - 1), -L / 2 + 1), max(min(ub, L / 2 - 1), -L / 2 + 1)
                    if abs(ca - cb) > 0.1:
                        f = lambda u: y0 + (y1 - y0) * (u - ua) / (ub - ua)  # noqa: E731
                        bar(ST, (ca, f(ca)), (cb, f(cb)), 0.2, LIGHT, 0.14 + 0.01 * s)
            for y in (y0 - 0.25, y1):
                cornice(ST, -L / 2, L / 2, y, 0.3, 0.2, LIGHT)
            merlons(ST, -L / 2 + 0.4, L / 2 - 0.4, T, 1.5, 0.95, 0.8, 0.55, STONE, 0.1, 0.3)
            if i == 0:
                disc("plaster", 0, 23.3, 1.0, (0.62, 0.66, 0.68), 0.12, 20)
                ring(ST, 0, 23.3, 1.0, 1.2, LIGHT, 0.16, 20)
                bar("hierro", (0, 23.3), (0.45, 23.7), 0.08, DARK, 0.15)
                bar("hierro", (0, 23.3), (-0.1, 24.1), 0.07, DARK, 0.15)
            for q in (-1, 1):
                a_, b_ = sorted((q * L / 2, q * (L / 2 - 2.6)))
                corner(a_, b_, 2.3, 41.0, y0=FOOT if i in (0, 3) else 12.0)
    deck(ST, [(x0 + 0.5, z0 + 0.5), (x1 - 0.5, z0 + 0.5), (x1 - 0.5, z1 - 0.5), (x0 + 0.5, z1 - 0.5)], T - 0.2, SHADE)
    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
    prism(ST, 2.6, 2.6, T - 0.2, T + 1.2, STONE, 8, xm, zm)
    prism(ST, 2.4, 0.12, T + 1.2, 48.2, STONE, 8, xm, zm)
    bx("hierro", xm - 0.05, xm + 0.05, 48.0, 51.0, zm - 0.05, zm + 0.05, DARK)
    bx("hierro", xm - 0.6, xm + 0.6, 49.7, 49.82, zm - 0.05, zm + 0.05, DARK)


def south_tower():
    x0, x1, z0, z1, T = 5.5, 16.0, ZN, 48.6, 27.0
    F = [((x0, z1), (x1, z1)), ((x1, z1), (x1, z0)), ((x1, z0), (x0, z0))]
    for i, (a, b) in enumerate(F):
        L = math.dist(a, b)
        with side(a, b):
            al = pair(14.8, 19.8, 1.9, 1.9) if i < 2 else []
            wall(ST, -L / 2, L / 2, FOOT, T, STONE, 0.0, al, n=3)
            for o in al:
                tower_opening(o)
            wn = [op((k - 1) * 3.2, 2.4, T + 0.3, T + 1.25, 0) for k in range(3)]
            wall(BR, -L / 2, L / 2, T, 28.6, BRICK, 0.03, wn, n=1)
            for o in wn:
                recess(BR, o, 0.5, BRICK, DARK, 0.03, n=1)
            if i < 2:
                for q in ((1,) if i == 0 else (-1, 1)):
                    a_, b_ = sorted((q * L / 2, q * (L / 2 - 2.5)))
                    corner(a_, b_, 1.9, 27.6, False, (13.0, 20.5), False)
                    bx(BR, a_, b_, 27.6, 29.0, 0.0, 1.9, BRICK, "xXzZ")
                    hip(TE, [(a_ - 0.3, 2.2), (b_ + 0.3, 2.2), (b_ + 0.3, -0.3), (a_ - 0.3, -0.3)], 29.0, 0.7, TILE)
    hip(TE, [(x0 - 0.4, z1 + 0.4), (x1 + 0.4, z1 + 0.4), (x1 + 0.4, z0 - 0.4), (x0 - 0.4, z0 - 0.4)], 28.6, 2.0, TILE)


def statue(x, w, y, h, c=CREAM):
    lat(ST, [(0.24 * h / 1.8, y), (0.2 * h / 1.8, y + 0.55 * h), (0.27 * h / 1.8, y + 0.76 * h), (0.08 * h, y + 0.84 * h), (0.09 * h, y + 0.92 * h), (0.0, y + h)], c, 6, x, w)


def front():
    x0, x1, z = -3.4, 4.9, 47.1
    xm = (x0 + x1) / 2
    with at(0, xm, z):
        h = (x1 - x0) / 2
        P = op(0, 7.9, 0.0, 11.6, 6.0)
        W = op(0, 6.8, 17.3, 24.2, 3.6)
        # portal, tier of statues and window, one above the other
        wall(ST, -h, h, FOOT, 12.6, CREAM, 0.0, [P], n=7)
        o = P
        for k in range(6):                                 # the archivolts step inwards
            d = 0.42
            b = recess(ST, o, 0.02, CREAM, CREAM, -d * k, 1.0, False, n=7)
            nxt = (0, o[1] - 0.72, 0.0, o[3] - 0.5, (o[4]) * (o[1] - 0.72) / o[1])
            recess(ST, o, d, CREAM if k % 2 else LIGHT, CREAM, -d * k, 1.0, False, n=7)
            strip(ST, shape(o, 0, 7)[1:] + shape(o, 0, 7)[:1], shape(nxt, 0, 7)[1:] + shape(nxt, 0, 7)[:1], CREAM if k % 2 else SHADE, -d * (k + 1))
            o = nxt
        with at(0, 0, -0.42 * 6):
            D_ = op(0, 2.5, 0.0, 5.6, 1.25)
            flat(ST, shape(o, 0, 7), CREAM, -0.02)
            flat("madera", shape(D_, 0, 5), DOOR, 0.03)
            band(ST, D_, 0.3, LIGHT, 0.08, n=5)
            for k in range(5):
                ring(ST, (k - 2) * 0.55, 6.6 + 0.35 * (2 - abs(k - 2)), 0.16, 0.26, LIGHT, 0.05, 8)
        for q in (-1, 1):
            statue(q * 1.7, -1.6, 2.2, 2.3)
            for k in range(5):
                lat(ST, [(0.11, 1.4), (0.11, 5.2), (0.18, 5.6)], LIGHT, 5, q * (3.75 - 0.36 * k), -0.2 - 0.42 * k)
        rect(ST, -h, h, 12.6, 17.2, CREAM, -0.05)
        cornice(ST, -h, h, 12.3, 0.45, 0.35, LIGHT)
        cornice(ST, -h, h, 16.7, 0.55, 0.45, LIGHT)
        for k in range(7):
            u = (k - 3) * 1.12
            q = op(u, 0.78, 13.2, 16.0, 0.3)
            flat(ST, shape(q, 0, 3), SHADE, -0.02)
            band(ST, q, 0.1, LIGHT, 0.06, n=3)
            statue(u, 0.1, 13.3, 2.2)
        wall(ST, -h, h, 17.2, 26.0, STONE, -0.05, [W], n=7)
        for k in range(3):
            band(ST, (0, W[1] + 0.8 * k, W[2], W[3] + 0.4 * k, W[4] * (1 + 0.8 * k / W[1])), 0.24, LIGHT if k % 2 == 0 else SHADE, 0.12 - 0.04 * k, n=7)
        with at(0, 0, -0.05):
            screen(W, 0.8, LIGHT)
        lat(ST, [(0.9, 17.0), (0.8, 18.6), (0.3, 19.2)], CREAM, 6, 0, 0.0)
        for q in (-1, 1):
            statue(q * 1.5, 0.0, 17.2, 1.9)
        statue(0, 0.0, 19.2, 2.0)
        wn = [op((k - 2.5) * 1.35, 0.6, 26.9, 27.6, 0) for k in range(6)]
        wall(BR, -h, h, 26.0, 28.4, CREAM, 0.0, wn, n=1)
        for o in wn:
            recess(BR, o, 0.3, BRICK, DARK, n=1)
        for k in range(12):
            bx(BR, (k - 5.7) * 0.7, (k - 5.7) * 0.7 + 0.35, 28.0, 28.4, 0.0, 0.35, BRICK, "xXZy")
        up(TE, [(-h, 28.4, 0.6), (h, 28.4, 0.6), (h, 30.6, -5.8), (-h, 30.6, -5.8)], TILE)
        up(TE, [(-h, 28.4, -11.8), (h, 28.4, -11.8), (h, 30.6, -5.8), (-h, 30.6, -5.8)], TILE)
    # the tall buttress between the front and the south tower
    bx(ST, 4.9, 7.4, FOOT, 27.0, ZN, 50.4, STONE, "xXzZ")
    bx(BR, 4.9, 7.4, 27.0, 30.0, 40.0, 50.4, BRICK, "xXzZ")
    for y in (12.6, 18.0, 25.8):
        with at(0, 6.15, 50.4):
            cornice(ST, -1.25, 1.25, y, 0.35, 0.18, LIGHT, 0.0, True)
    hip(TE, [(4.6, 50.7), (7.7, 50.7), (7.7, 39.7), (4.6, 39.7)], 30.0, 0.8, TILE)


def san_segundo():
    """The chapel of San Segundo along the north side, and the Puerta de los Apóstoles in its recess."""
    x, z0, z1, T = -22.2, 15.25, 46.6, 11.6
    with north(x, z0, z1):
        L = z1 - z0
        rect(ST, -L / 2, L / 2, FOOT, T, STONE)
        for k in range(5):
            u = -L / 2 + 0.8 + k * (L - 1.6) / 4
            bx(ST, u - 0.65, u + 0.65, FOOT, T - 0.5, 0.0, 0.32, LIGHT, "xXZ")
            bx(ST, u - 0.85, u + 0.85, FOOT, 1.2, 0.0, 0.5, LIGHT, "xXZY")
            bx(ST, u - 0.8, u + 0.8, T - 1.5, T - 0.5, 0.0, 0.5, LIGHT, "xXZy")
        for k in range(3 + 1):
            u = -L / 2 + 0.8 + (k + 0.5) * (L - 1.6) / 4
            t = np.linspace(0, 2 * math.pi, 17)
            E1, E2 = [[(u + a * math.cos(q), 7.6 + b * math.sin(q)) for q in t] for a, b in ((0.95, 1.35), (1.25, 1.7))]
            flat(ST, E1[:-1], DARK, 0.04)
            strip(ST, E1, E2, LIGHT, 0.12)
    for a, b in (((x, z0), (x, z1)), ((x, z1), (-14.2, z1)), ((-16.55, z0), (x, z0))):
        L = math.dist(a, b)
        with side(a, b):
            if a[0] != b[0]:
                o = op(0, 1.3, 2.4, 4.9, 0)
                wall(ST, -L / 2, L / 2, FOOT, T, STONE, 0.0, [o], n=1)
                recess(ST, o, 0.4, LIGHT, DARK, n=1)
                band(ST, o, 0.25, LIGHT, 0.05, True, n=1)
            cornice(ST, -L / 2, L / 2, T - 0.5, 0.9, 0.7, LIGHT, 0.0, True)
            balustrade(ST, -L / 2, L / 2, T + 0.4, 1.2, LIGHT, 0.0, 0.7)
    deck("lead", [(x, z0), (-13.6, z0), (-13.6, z1), (x, z1)], T + 0.35, LEAD)
    with north(-13.6, z0, ZN):
        rect(ST, -(ZN - z0) / 2, (ZN - z0) / 2, T, 13.6, STONE)
    prism(ST, 1.7, 1.7, T + 0.3, T + 2.6, STONE, 8, -18.2, 20.0)
    lat("lead", [(1.95, T + 2.6), (1.5, T + 3.6), (0.5, T + 4.2), (0.35, T + 5.2), (0.0, T + 6.0)], LEAD, 8, -18.2, 20.0)
    # the chapel between the porch and the transept
    for a, b in (((x, ZT1), (x, 6.75)), ((x, 6.75), (-16.55, 6.75))):
        L = math.dist(a, b)
        with side(a, b):
            al = [op(0, 1.7, 5.0, 9.6, 1.4)] if L > 7 else []
            wall(ST, -L / 2, L / 2, FOOT, 12.8, STONE, 0.0, al, n=3)
            for o in al:
                window(ST, o, 0.5, LIGHT, GLASS, 2, 0.16, 0.3, n=3)
            cornice(ST, -L / 2, L / 2, 12.3, 0.5, 0.4, LIGHT, 0.0, True)
            balustrade(ST, -L / 2, L / 2, 12.8, 1.2, LIGHT, 0.0, 0.8)
    deck("lead", [(x, ZT1), (-13.6, ZT1), (-13.6, 6.75), (x, 6.75)], 12.9, LEAD)
    with north(-13.6, ZT1, 6.75):
        rect(ST, -4.2, 4.2, 12.8, 13.6, STONE)
    with north(-16.55, 6.75, z0):
        h, o = (z0 - 6.75) / 2, op(0, 6.6, 0.0, 9.4, 4.4)
        wall(ST, -h, h, FOOT, 13.6, CREAM, 0.0, [o], n=6)
        band(ST, o, 0.4, LIGHT, 0.1, n=6)
        for k in range(5):
            nxt = (0, o[1] - 0.66, 0.0, o[3] - 0.46, o[4] * (o[1] - 0.66) / o[1])
            recess(ST, o, 0.4, CREAM if k % 2 else LIGHT, CREAM, -0.4 * k, 1.0, False, n=6)
            strip(ST, shape(o, 0, 6)[1:] + shape(o, 0, 6)[:1], shape(nxt, 0, 6)[1:] + shape(nxt, 0, 6)[:1], CREAM if k % 2 else SHADE, -0.4 * (k + 1))
            for q in (-1, 1):
                statue(q * (o[1] / 2 - 0.25), -0.4 * k - 0.2, 2.0, 2.0)
            o = nxt
        flat(ST, shape(o, 0, 6), CREAM, -2.02)
        for q in (-1, 1):
            flat("madera", shape(op(q * 0.8, 1.35, 0.0, 3.9, 0.35), 0, 3), DOOR, -1.98)
        cornice(ST, -h, h, 13.2, 0.4, 0.4, LIGHT)
        up(TE, [(-h, 13.6, 0.4), (h, 13.6, 0.4), (h, 15.0, -3.2), (-h, 15.0, -3.2)], TILE)


# ── The cloister ─────────────────────────────────────────────────────────────
def cresting(L, y, s=4.6):
    """The Renaissance cresting: scrolls between small balusters and a tall candelabrum on each pier."""
    n = max(1, int(round(L / s)))
    g = L / n
    for i in range(n + 1):
        u = -L / 2 + i * g
        lat(ST, [(0.42, y), (0.42, y + 0.7), (0.16, y + 0.9), (0.5, y + 1.35), (0.16, y + 1.6), (0.32, y + 2.0), (0.0, y + 2.7)], LIGHT, 6, min(max(u, -L / 2 + 0.4), L / 2 - 0.4), -0.35)
    for i in range(n):
        u = -L / 2 + (i + 0.5) * g
        for q in (-1, 1):
            flat(ST, [(u + q * a, y + b) for a, b in ((0, 0), (g * 0.42, 0), (g * 0.42, 0.3), (g * 0.3, 0.65), (g * 0.2, 0.4), (g * 0.1, 0.75), (0, 1.25))][::q], LIGHT, -0.2)
            with at(180):
                flat(ST, [(-u - q * a, y + b) for a, b in ((0, 0), (g * 0.42, 0), (g * 0.42, 0.3), (g * 0.3, 0.65), (g * 0.2, 0.4), (g * 0.1, 0.75), (0, 1.25))][::-q], LIGHT, 0.45)


def cloister():
    E = 7.9
    O = [(16.0, 6.5), (57.1, 6.6), (57.1, 46.6), (26.7, 46.4), (26.7, 50.3), (17.9, 50.3), (17.9, 48.6), (16.0, 48.6)]
    x0, x1, z0, z1 = 21.7, 52.05, 11.65, 40.6
    for a, b, L in sides(O):
        with side(a, b):
            n = max(1, int(round(L / 4.6)))
            al = [op((i - (n - 1) / 2) * L / n, 1.1, 4.2, 6.2, 0.55) for i in range(0, n, 2)] if L > 12 and a[0] != 16.0 and b[0] != 16.0 else []
            wall(ST, -L / 2, L / 2, FOOT, E, STONE, 0.0, al, n=2)
            for o in al:
                recess(ST, o, 0.4, LIGHT, GLASS, n=2)
                band(ST, o, 0.22, LIGHT, 0.05, True, n=2)
            cornice(ST, -L / 2, L / 2, E - 0.8, 0.8, 0.35, LIGHT)
            if L > 5:
                cresting(L, E)
                for i in range(n + 1):
                    u = min(max(-L / 2 + i * L / n, -L / 2 + 0.5), L / 2 - 0.5)
                    bx(ST, u - 0.45, u + 0.45, FOOT, E - 0.8, 0.0, 0.7, LIGHT, "xXZY")
    G = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    deck("lead", O, E - 0.3, LEAD, holes=[G])
    for a, b, L in ((G[1], G[0], x1 - x0), (G[2], G[1], z1 - z0), (G[3], G[2], x1 - x0), (G[0], G[3], z1 - z0)):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        c = ((x0 + x1) / 2, (z0 + z1) / 2)
        with at(math.degrees(math.atan2(c[0] - m[0], c[1] - m[1])), *m):
            n = 6
            g = L / n
            al = [op((i - 2.5) * g, g - 1.5, 0.3, 5.6, 2.4) for i in range(n)]
            wall(ST, -L / 2, L / 2, -2.0, E, STONE, 0.0, al, n=4)
            for o in al:
                b_ = recess(ST, o, 0.5, LIGHT, DARK, n=4)
                tracery(ST, b_, LIGHT, -0.35, 4, 0.16, True)
                rect(ST, o[0] - o[1] / 2, o[0] + o[1] / 2, 0.3, 1.1, SHADE, -0.3)
            cornice(ST, -L / 2, L / 2, E - 0.8, 0.8, 0.3, LIGHT)
            cresting(L, E, g)
            for i in range(n + 1):
                u = min(max(-L / 2 + i * g, -L / 2 + 0.5), L / 2 - 0.5)
                bx(ST, u - 0.42, u + 0.42, -2.0, E - 0.8, 0.0, 0.8, LIGHT, "xXZ")
    y = -0.6
    deck("cesped", G, y, GRASS)
    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
    for a, b, c, e in ((x0, x1, zm - 1, zm + 1), (xm - 1, xm + 1, z0, z1), (x0, x1, z0, z0 + 1.4), (x0, x1, z1 - 1.4, z1), (x0, x0 + 1.4, z0, z1), (x1 - 1.4, x1, z0, z1)):
        deck("stone", [(a, c), (b, c), (b, e), (a, e)], y + (0.05 if a == x0 and b == x1 else 0.08), GRAVEL)
    prism(ST, 1.5, 1.5, y, y + 0.9, LIGHT, 8, xm, zm)
    for x, z, h, r in ((xm - 7, zm - 6, 7.5, 2.8), (xm + 6, zm + 6, 8.5, 3.0), (xm + 8, zm - 7, 6.5, 2.4), (xm - 7, zm + 7, 6.8, 2.6)):
        prism("madera", 0.2, 0.15, y, y + h * 0.5, (0.35, 0.29, 0.23), 5, x, z)
        lat("jardin", [(0.0, y + h * 0.35), (r * 0.8, y + h * 0.42), (r, y + h * 0.62), (r * 0.7, y + h * 0.86), (0.0, y + h)], HEDGE, 8, x, z)


def main():
    for f in (cimorro, choir, nave, transept, octagon, north_tower, south_tower, front, san_segundo, cloister):
        f()
    save("Q1402296", freq=0.08)


if __name__ == "__main__":
    main()
