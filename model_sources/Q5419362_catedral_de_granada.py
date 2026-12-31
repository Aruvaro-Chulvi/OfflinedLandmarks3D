"""
Catedral de Granada (Q5419362), Santa Iglesia Catedral Metropolitana de la Encarnación, Granada (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: begun in 1523 to a late-Gothic plan by Enrique Egas (died 1534), redesigned in the Renaissance manner
by Diego de Siloé (died 1563) from 1528 — the round Capilla Mayor opening onto a five-aisled body — and carried on by
Juan de Maeda, Ambrosio de Vico and others; the west front by Alonso Cano (died 1667), designed in 1667 and finished
by others in 1692. Public domain.

What is modelled: the round Capilla Mayor with its two tiers of windows, stepped buttresses, finials, the roof of
glazed tiles in three stages and the bell turret; the ambulatory with its triple windows and its ring of buttresses;
the outer ring of chapels with its parapet; the nave, the transverse nave and the cross roofs over the aisles, all
with hipped tile roofs, dormers and finials; Alonso Cano's front as a triumphal arch of three deep porches between
piers, with doors, round windows, medallions, statues and attic; the unfinished tower (Doric, Ionic and Corinthian
storeys) with its belfry windows; the Puerta del Perdón and the Puerta de San Jerónimo (simplified).
Not included: the Capilla Real (its own model, Q429192), the Sagrario church and the Lonja (left to the map), the
interior, sculpture (only suggested).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap ways 124069145 (outline, 8366 m²) and 438126631 (the tower); roofs, drum, buttresses and
  finials read on the PNOA orthophoto (© IGN, CC BY 4.0) in model axes for heading 227.2°.
- Heights: building heights of the IGN (mdsn_e025, LiDAR): tower 54 m, nave ridge 36, attic of the front 37–38. Over
  the head the IGN ground is wrong (it takes low roofs for ground), so the drum (39 m), the lanterns (53 m), the
  ambulatory (19 m) and the parapet of the chapels (13.5 m) come from Wikimedia Commons photographs taken from the
  Alhambra, scaled with the tower and the diameter of the drum (±1 m).
- Ground: IGN MDT05: y = 0 is the Plaza de las Pasiegas (682.0 m); platform of the front 1.5 m higher; the ground
  rises to 684 m along the sides and 687 m behind the head.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z (heading 227.2°, south-west), +X points to 137.2°
(south-east, towards the Capilla Real). Origin at the centroid of the OSM outline, in the central nave.

    python model_sources/Q5419362_catedral_de_granada.py   -> models/Q5419362/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

# OpenStreetMap © OpenStreetMap contributors, ODbL; metres in the model axes
OUTLINE = [(33.72, -46.23), (35.3, -38.68), (33.87, -36.54), (34.05, -29.27), (32.24, -29.32), (32.1, -28.44),
           (31.4, -28.22), (31.53, -17.31), (35.38, -17.35), (35.5, 10.5), (35.54, 18.75), (35.9, 41.21),
           (35.94, 53.85), (35.97, 55.91), (35.97, 58.64), (33.98, 60.51), (31.5, 60.48), (20.39, 60.39),
           (14.66, 60.35), (9.86, 60.37), (6.49, 60.24), (1.56, 60.18), (-3.46, 60.12), (-7.25, 60.08),
           (-16.77, 59.78), (-18.58, 59.72), (-28.53, 59.72), (-28.53, 58.77), (-27.55, 58.78), (-27.55, 56.27),
           (-28.58, 56.28), (-28.57, 52.97), (-28.4, 47.15), (-27.3, 47.16), (-27.26, 44.52), (-28.35, 44.5),
           (-28.33, 43.35), (-29.28, 43.34), (-29.26, 42.32), (-32.43, 42.27), (-32.44, 43.28), (-36.78, 43.23),
           (-36.59, -1.16), (-38.41, -1.4), (-38.41, -3.03), (-36.72, -3.04), (-36.69, -10.91), (-36.68, -14.83),
           (-38.54, -14.83), (-38.54, -17.12), (-36.77, -17.12), (-37.13, -18.56), (-37.38, -20.55), (-37.5, -23.54),
           (-37.46, -25.03), (-37.28, -27.02), (-36.81, -30.0), (-36.23, -32.94), (-35.76, -34.88), (-34.65, -38.73),
           (-32.93, -43.45), (-31.69, -46.19), (-30.2, -48.78), (-29.06, -50.43), (-28.14, -51.62), (-25.85, -54.28),
           (-23.36, -56.74), (-21.05, -58.66), (-18.56, -60.35), (-15.49, -62.05), (-12.75, -63.26), (-9.91, -64.27),
           (-7.98, -64.79), (-6.52, -65.1), (-4.54, -65.42), (-3.04, -65.58), (0.46, -65.78), (3.97, -65.69),
           (5.45, -65.55), (7.43, -65.28), (10.39, -64.65), (13.24, -63.76), (15.1, -63.01), (16.92, -62.16),
           (19.99, -60.5), (22.54, -58.87), (24.91, -57.05), (27.46, -54.63), (28.8, -53.15), (30.08, -51.63),
           (30.96, -50.42), (31.86, -49.22)]

STONE = (0.755, 0.715, 0.645)           # the calcarenite of Santa Pudia
LIGHT = (0.83, 0.79, 0.72)
SHADE = (0.62, 0.585, 0.525)
TILE, TILE_D = (0.52, 0.405, 0.335), (0.45, 0.355, 0.30)
GLAZED, RIB = (0.42, 0.485, 0.455), (0.74, 0.74, 0.70)
GLASS, DARK, DOOR = (0.13, 0.135, 0.15), (0.075, 0.07, 0.065), (0.27, 0.17, 0.11)
IRON, PAVE = (0.12, 0.12, 0.13), (0.66, 0.63, 0.575)
ST, TE = "arenisca", "teja"
FOOT, FL = -4.0, 1.5
C = (1.5, -29.0)                        # the centre of the head
R_DR, R_AM = 12.6, 29.0
Y_CH, Y_AM, Y_DR = 13.4, 19.0, 39.0     # parapet of the chapels, eaves of the ambulatory and of the drum


def finial(x, z, y, s=1.0):
    """A pedestal with a baluster that ends in a round cap, over almost every buttress."""
    prism(ST, 0.75 * s, 0.62 * s, y, y + 0.9 * s, LIGHT, 4, x, z)
    lat(ST, [(0.42 * s, y + 0.9 * s), (0.5 * s, y + 1.3 * s), (0.26 * s, y + 1.9 * s), (0.3 * s, y + 2.5 * s), (0.58 * s, y + 2.75 * s), (0.5 * s, y + 3.0 * s), (0.0, y + 3.15 * s)], LIGHT, 7, x, z)


def polar(ang, r):
    t = math.radians(ang)
    return (C[0] + r * math.sin(t), C[1] + r * math.cos(t))


def arched(o, c=GLASS, d=0.55, t=0.35, n=5, grid=True):
    """A round-headed window with its moulding and its iron grid."""
    b = recess(ST, o, d, LIGHT, c, n=n)
    band(ST, o, t, LIGHT, 0.1, True, n=n)
    if grid:
        k = max(1, int(o[1] / 1.2))
        for i in range(1, k + 1):
            u = o[0] - b[1] / 2 + i * b[1] / (k + 1)
            rect("hierro", u - 0.04, u + 0.04, o[2], o[3] - o[4] * 0.35, IRON, -d + 0.05)
        for y in np.arange(o[2] + 1.2, o[3] - o[4] * 0.6, 1.2):
            rect("hierro", o[0] - b[1] / 2, o[0] + b[1] / 2, y - 0.035, y + 0.035, IRON, -d + 0.06)


def arch(u, w, y0, top):
    return op(u, w, y0, top, w / 2)


def entab(u0, u1, y, h=1.0, d=0.55, w=0.0):
    """Architrave, frieze and cornice."""
    rect(ST, u0, u1, y - h * 1.1, y - h * 0.95, LIGHT, w + 0.12)
    cornice(ST, u0, u1, y - h * 0.45, h * 0.45, d, LIGHT, w, True)


def pilaster(u, w0, y0, y1, w=0.9, d=0.3, c=LIGHT, orders=True):
    bx(ST, u - w / 2, u + w / 2, y0, y1, w0, w0 + d, c, "xXZ")
    if orders:
        bx(ST, u - w * 0.62, u + w * 0.62, y1 - 0.7, y1, w0, w0 + d + 0.14, c, "xXZy")
        bx(ST, u - w * 0.62, u + w * 0.62, y0, y0 + 0.6, w0, w0 + d + 0.12, c, "xXZY")


def dormer(x, z, y, ang):
    with at(ang, x, z):
        bx("madera", -0.55, 0.55, y - 0.6, y + 0.55, -1.2, 0.0, (0.30, 0.24, 0.19), "xXZ")
        add(TE, [(-0.8, y + 0.5, 0.35), (0.8, y + 0.5, 0.35), (0.8, y + 0.95, -1.8), (-0.8, y + 0.95, -1.8)], TILE_D, (0, 1, 0.2))


# ── The head ─────────────────────────────────────────────────────────────────
def drum():
    ed = [180 + 36 * k + 18 for k in range(-5, 5)]
    for a in ed:                                           # the ten faces
        m = a + 18
        p, q = polar(a, R_DR + 0.6), polar(a + 36, R_DR + 0.6)
        L = math.dist(p, q)
        d = abs((m - 180 + 180) % 360 - 180)
        with side(p, q):
            up_ = arch(0, 3.9, 28.6, 34.4)
            lo = [arch(k, 2.2, 21.2, 25.8) for k in (-1.45, 1.45)] if d < 40 else [arch(0, 2.4, 21.2, 25.8)]
            al = ([up_] if d < 170 else []) + (lo if d < 120 else [])
            wall(ST, -L / 2, L / 2, 15.0, Y_DR, STONE, 0.0, al, n=6)
            for o in al:
                arched(o, n=6)
            cornice(ST, -L / 2, L / 2, 27.0, 0.6, 0.45, LIGHT, 0.0, True)
            cornice(ST, -L / 2, L / 2, 35.6, 0.35, 0.25, LIGHT, 0.0, True)
            cornice(ST, -L / 2, L / 2, Y_DR - 0.8, 0.8, 0.6, LIGHT, 0.0, True)
    Y = [(R_DR + 1.1, Y_DR), (5.1, 45.0), (4.4, 45.0), (4.4, 46.6), (5.0, 46.5), (2.3, 49.0), (1.9, 49.0), (1.9, 50.2), (2.4, 50.1), (0.25, 52.6)]
    for (r0, y0), (r1, y1) in zip(Y, Y[1:]):               # the roof of glazed tiles in three stages
        vert = abs(r0 - r1) < 0.1
        prism("teja" if not vert else ST, r0, r1, y0, y1, LIGHT if vert else np.array(GLAZED) * (1 if y0 < 45 else 0.93), 10, C[0], C[1], turn=18)
    for a in ed:
        for (r0, y0), (r1, y1) in ((Y[0], Y[1]), (Y[4], Y[5]), (Y[8], Y[9])):
            (xa, za), (xb, zb) = polar(a, r0), polar(a, r1)
            t = math.radians(a)
            dx, dz = 0.17 * math.cos(t), -0.17 * math.sin(t)
            up(ST, [(xa - dx, y0 + 0.07, za - dz), (xa + dx, y0 + 0.07, za + dz), (xb + dx, y1 + 0.07, zb + dz), (xb - dx, y1 + 0.07, zb - dz)], RIB)
    for k in range(10):                                    # the slits of the lantern
        with at(k * 36, C[0], C[1]):
            for q in (-0.7, 0.0, 0.7):
                rect("glass", q - 0.18, q + 0.18, 45.2, 46.2, DARK, 4.22)
    lat("hierro", [(0.3, 52.5), (0.45, 53.0), (0.1, 53.5), (0.06, 55.8)], IRON, 6, *C)
    with at(30, *C):
        bx("hierro", -0.6, 0.6, 54.7, 54.82, -0.05, 0.05, IRON)
    for a in (18, 54, 90, 126):                            # the stepped buttresses
        for q in (-1, 1):
            with at(180 + q * a, *C):
                r, w = R_DR + 0.2, 1.15
                P = [(r - 1, 14.0), (r + 5.2, 14.0), (r + 5.2, 23.0), (r + 4.4, 24.6), (r + 4.4, 27.0), (r + 3.4, 30.0), (r + 3.4, 32.0), (r + 2.4, 34.4), (r + 2.4, 37.6), (r - 1, 37.6)]
                for s in (-1, 1):
                    add(ST, [(s * w, y, x) for x, y in P], STONE, (s, 0, 0))
                for (x0, y0), (x1, y1) in zip(P[1:-1], P[2:]):
                    flatish = y1 == y0
                    add(ST, [(-w, y0, x0), (w, y0, x0), (w, y1, x1), (-w, y1, x1)], LIGHT if x0 != x1 else STONE, (0, 1, 0) if flatish else (0, 0.5 if x0 != x1 else 0, 1))
                for x, y in ((r + 5.2, 22.4), (r + 4.4, 26.6), (r + 3.4, 31.6), (r + 2.4, 37.0)):
                    cornice(ST, -w, w, y, 0.55, 0.28, LIGHT, x, True)
            finial(*polar(180 + q * a, R_DR + 1.6), 37.6, 1.15)
    # the square stair turrets on both sides of the arch; the northern one carries the bell turret
    for a in (126, -126):
        x, z = polar(180 + a, R_DR + 1.0)
        for k in range(4):
            with at(k * 90, x, z):
                rect(ST, -2.3, 2.3, 28.0, 41.0, STONE, 2.3)
                cornice(ST, -2.3, 2.3, 40.4, 0.6, 0.35, LIGHT, 2.3, True)
        deck(ST, [(x - 2.3, z - 2.3), (x + 2.3, z - 2.3), (x + 2.3, z + 2.3), (x - 2.3, z + 2.3)], 41.0, SHADE)
        if x < 0:
            for k in range(4):
                with at(k * 90, x, z):
                    o = arch(0, 1.5, 43.4, 47.6)
                    wall(ST, -1.7, 1.7, 41.0, 49.6, LIGHT, 1.7, [o], n=5)
                    recess(ST, o, 0.7, STONE, DARK, 1.7, n=5)
                    cornice(ST, -1.7, 1.7, 49.0, 0.6, 0.5, LIGHT, 1.7, True)
                    cornice(ST, -1.7, 1.7, 42.6, 0.35, 0.2, LIGHT, 1.7, True)
            prism("pizarra", 3.0, 0.25, 49.6, 52.6, (0.40, 0.40, 0.41), 4, x, z)
            bx("hierro", x - 0.05, x + 0.05, 52.5, 55.0, z - 0.05, z + 0.05, IRON)
            bx("hierro", x - 0.45, x + 0.45, 54.1, 54.2, z - 0.05, z + 0.05, IRON)


def ambulatory():
    A = [-112, -97, -82, -61, -47, -25.5, -10.5, 10.5, 25.5, 47, 61, 82, 97, 112]
    for a, b in zip(A, A[1:]):
        p, q = polar(180 + a, R_AM), polar(180 + b, R_AM)
        L = math.dist(p, q)
        with side(p, q):
            al = [arch(0, 3.2, 14.6, 18.0), arch(-3.0, 1.9, 14.6, 17.2), arch(3.0, 1.9, 14.6, 17.2)] if b - a > 18 else [arch(0, 2.4, 14.6, 17.4)]
            wall(ST, -L / 2, L / 2, 12.0, Y_AM, STONE, 0.0, al, n=5)
            for o in al:
                arched(o, d=0.45, t=0.25)
            cornice(ST, -L / 2, L / 2, Y_AM - 0.5, 0.5, 0.4, LIGHT, 0.0, True)
        for (r0, y0), (r1, y1), c in (((R_AM + 0.4, Y_AM), (21.8, 22.6), TILE), ((21.8, 22.6), (R_DR, 20.6), TILE_D)):
            P = [polar(180 + a, r0), polar(180 + b, r0), polar(180 + b, r1), polar(180 + a, r1)]
            up(TE, [(P[0][0], y0, P[0][1]), (P[1][0], y0, P[1][1]), (P[2][0], y1, P[2][1]), (P[3][0], y1, P[3][1])], c)
        dormer(*polar(180 + (a + b) / 2, 25.4), 20.9, 180 + (a + b) / 2)
    for a in A[1:-1]:
        with at(180 + a, *C):
            bx(ST, -1.0, 1.0, 10.0, 19.6, R_AM - 0.6, R_AM + 1.7, STONE, "xXZY")
            cornice(ST, -1.0, 1.0, 18.9, 0.7, 0.3, LIGHT, R_AM + 1.7, True)
            for s, k in ((1.35, 19.6), (1.0, 20.5)):
                bx(ST, -s * 0.75, s * 0.75, k, k + 0.9, R_AM + 0.5 - s * 0.75, R_AM + 0.5 + s * 0.75, LIGHT)
        finial(*polar(180 + a, R_AM + 0.5), 21.4, 0.95)


def chapels():
    """The outer ring: a plain, faceted wall with a parapet, round windows and its low roof behind."""
    k0, k1 = OUTLINE.index((-36.77, -17.12)), len(OUTLINE)
    arc = (OUTLINE[k0:k1] + OUTLINE[:1])[::2]
    arc = arc + [(35.3, -38.68), (33.87, -36.54), (34.05, -29.27), (31.4, -28.22), (31.53, -17.31)]
    for i, (b, a, L) in enumerate(sides(arc, False)):
        with side(a, b):
            rect(ST, -L / 2 - 0.02, L / 2 + 0.02, FOOT, Y_CH, STONE)
            cornice(ST, -L / 2 - 0.1, L / 2 + 0.1, 11.7, 0.6, 0.5, LIGHT, 0.0, True)
            cornice(ST, -L / 2, L / 2, 8.6, 0.25, 0.14, LIGHT)
            add(ST, [(-L / 2, Y_CH, 0), (L / 2, Y_CH, 0), (L / 2, Y_CH, -0.6), (-L / 2, Y_CH, -0.6)], LIGHT, (0, 1, 0))
            rect(ST, -L / 2, L / 2, 6.0, 6.6, LIGHT, 0.1)
            if L > 4 and i % 3 == 1:
                disc("glass", 0, 9.9 if i % 2 else 7.9, 0.75, DARK, 0.04, 14)
                ring(ST, 0, 9.9 if i % 2 else 7.9, 0.75, 1.25, LIGHT, 0.12, 14)
            elif L > 4:
                rect("glass", -0.35, 0.35, 10.2, 11.0, DARK, 0.04)
        P = []
        for x, z in (a, b):
            d = np.array([x - C[0], z - C[1]])
            r = max(np.linalg.norm(d), R_AM + 0.5)
            P.append(C + d / np.linalg.norm(d) * (R_AM - 0.8))
        up(TE, [(a[0], Y_CH - 0.9, a[1]), (b[0], Y_CH - 0.9, b[1]), (P[1][0], 14.3, P[1][1]), (P[0][0], 14.3, P[0][1])], TILE)
    deck(TE, [(-36.7, -18.5), (-20, -18.5), (-27.5, -29), (-37.3, -29)], 12.6, TILE)


# ── The body ─────────────────────────────────────────────────────────────────
def block(x0, x1, z0, z1, y0, y1, ridge, faces="nsew", wins=None, c=STONE, ins=(None, None), tile=TILE, but=()):
    """A nave with its walls, cornice, windows, buttresses with finials and hipped roof."""
    F = {"w": ((x0, z1), (x1, z1)), "s": ((x1, z1), (x1, z0)), "e": ((x1, z0), (x0, z0)), "n": ((x0, z0), (x0, z1))}
    for k, (a, b) in F.items():
        if k not in faces:
            continue
        L = math.dist(a, b)
        with side(a, b):
            al = (wins or {}).get(k, [])
            wall(ST, -L / 2, L / 2, y0, y1, c, 0.0, al, n=5)
            for o in al:
                arched(o, d=0.45, t=0.28)
            cornice(ST, -L / 2, L / 2, y1 - 0.6, 0.6, 0.45, LIGHT, 0.0, True)
            for u in dict(but).get(k, []):
                bx(ST, u - 0.75, u + 0.75, y0, y1 + 0.2, 0.0, 1.0, STONE, "xXZY")
                cornice(ST, u - 0.75, u + 0.75, y1 - 0.45, 0.65, 0.25, LIGHT, 1.0, True)
                finial(u, 0.35, y1 + 0.2, 0.85)
    e = 0.5
    hip(TE, [(x0 - e, z1 + e), (x1 + e, z1 + e), (x1 + e, z0 - e), (x0 - e, z0 - e)], y1, ridge - y1, tile, ins)


def triple(u, y0, y1, w=1.7, g=2.4):
    return [arch(u, w, y0, y1), arch(u - g, w * 0.62, y0 + 0.2, y1 - 0.7), arch(u + g, w * 0.62, y0 + 0.2, y1 - 0.7)]


def body():
    ZW = 53.0
    # the high nave, 71 m long, and the transverse nave
    L = ZW + 18
    us = [-(-18 + L * 0.5) + z for z in (4.0, 15.0, 36.5, 46.5)]
    lw = lambda sg: [o for u in us for o in (arch(sg * u, 2.6, 28.4, 30.9),)]  # noqa: E731
    bt = [-(-18 + L * 0.5) + z for z in (9.5, 19.5, 32.0, 42.0)]
    block(-7.5, 9.5, -18.0, ZW, 24.0, 32.2, 36.4, "nse", {"s": lw(-1), "n": lw(1)}, but=(("s", [-u for u in bt]), ("n", bt)))
    T = 68.0 / 2
    bu = [-24.0, -12.0, 12.0, 24.0]
    tw = {"n": triple(0, 23.0, 28.0) , "s": triple(0, 23.0, 28.0), "w": [arch(u, 2.4, 26.6, 29.4) for u in (-28, -19, 19, 28)],
          "e": [o for u in (-28, -18.5, 18.5, 28) for o in (arch(u, 2.6, 23.6, 28.4),)]}
    block(-36.6, 31.4, -18.2, -2.0, 8.0, 31.0, 34.9, "nsew", tw, but=(("n", [-7.2, 7.2]), ("s", [-7.2, 7.2]), ("w", bu), ("e", bu)))
    with side((-36.6, -18.2), (-36.6, -2.0)):
        rect(ST, -8.1, 8.1, FOOT, 8.0, STONE)
    # cross roofs in the middle of the body, and the aisles before and behind them
    block(-17.5, -7.5, 19.8, 31.6, 20.0, 30.6, 33.8, "nwe", {"n": triple(0, 26.0, 29.2, 1.5, 2.1)}, but=(("n", [-5.2, 5.2]),))
    block(9.5, 20.5, 19.8, 31.6, 20.0, 30.6, 33.8, "swe", {"s": triple(0, 26.0, 29.2, 1.5, 2.1)}, but=(("s", [-5.2, 5.2]),))
    for x0, x1, f in ((-28.0, -17.5, "n"), (20.5, 31.2, "s")):
        n = 5
        W = [arch(q * (-27.5 + 11 * (i + 0.5)), 2.6, 20.4, 24.6) for i in range(n) for q in (1,)]
        W = [o for w in W for o in (w, arch(w[0] - 2.9, 1.3, 20.6, 23.4), arch(w[0] + 2.9, 1.3, 20.6, 23.4))]
        block(x0, x1, -2.0, ZW, 14.0, 26.5, 29.8, f + "e" + "w", {f: W}, but=((f, [-27.0, -16.5, -5.5, 5.5, 16.5, 27.0]),))
    for x0, x1 in ((-17.5, -7.5), (9.5, 20.5)):
        for z0, z1 in ((-2.0, 19.8), (31.6, ZW)):
            block(x0, x1, z0, z1, 20.0, 26.3, 29.2, "", tile=TILE_D)
    for x, z, y, a in [(-7.7 + 1.6, z, 33.5, -90) for z in (3, 12, 38, 46)] + [(9.7 - 1.6, z, 33.5, 90) for z in (3, 12, 38, 46)] + \
            [(-26.0, z, 27.9, -90) for z in (6, 16, 28, 40)] + [(29.2, z, 27.9, 90) for z in (6, 16, 28, 40)] + \
            [(-26, -4.4, 32.3, 0), (-14, -4.4, 32.3, 0), (22, -4.4, 32.3, 0), (-26, -15.8, 32.3, 180), (-14, -15.8, 32.3, 180), (24, -15.8, 32.3, 180)]:
        dormer(x, z, y, a)


def north_side():
    """The chapels on the Calle Cárcel Baja and their two portals."""
    z0, z1, x, T = -2.0, 43.2, -36.7, 17.2
    L = z1 - z0
    with side((x, z0), (x, z1)):
        n = 4
        g = L / n
        al = [arch((i - 1.5) * g, 2.6, 9.2, 13.8) for i in range(n) if i != 2]
        wall(ST, -L / 2, L / 2, FOOT, T, STONE, 0.0, al, n=5)
        for o in al:
            arched(o)
        cornice(ST, -L / 2, L / 2, 7.4, 0.5, 0.3, LIGHT, 0.0, True)
        entab(-L / 2, L / 2, T, 1.2, 0.7)
        for i in range(n + 1):
            u = min(max((i - 2) * g, -L / 2 + 0.9), L / 2 - 0.9)
            bx(ST, u - 0.9, u + 0.9, FOOT, T, 0.0, 0.8, STONE, "xXZY")
            for y in (7.4, T - 0.55):
                cornice(ST, u - 0.9, u + 0.9, y, 0.55, 0.35, LIGHT, 0.8, True)
            finial(u, 0.1, T, 0.9)
        portal(0.5 * g, 3.0, 6.2, 8.2, 14.6)
    up(TE, [(x - 0.2, T, z0), (x - 0.2, T, z1), (-28.0, 20.0, z1), (-28.0, 20.0, z0)], TILE)
    add(ST, [(x, T, z1), (-28.0, T, z1), (-28.0, 20.0, z1)], STONE, (0, 0, 1))
    with side((-36.6, -18.2), (-36.6, -2.0)):
        portal(0.0, 4.2, 9.0, 11.5, 20.5)
        for q in (-1, 1):
            bx(ST, q * 7.3 - 0.95, q * 7.3 + 0.95, FOOT, 30.6, 0.0, 1.8, STONE, "xXZY")
            for y in (11.8, 20.8, 30.0):
                cornice(ST, q * 7.3 - 0.95, q * 7.3 + 0.95, y, 0.6, 0.35, LIGHT, 1.8, True)


def portal(u, w, h, y1, y2):
    """A Renaissance portal in two storeys: door between pairs of columns, and a niche with its pediment."""
    o = arch(u, w, FL, h)
    flat("madera", shape(o, 0, 6), DOOR, 0.05)
    band(ST, o, 0.5, LIGHT, 0.25, n=6)
    for q in (-1, 1):
        for k in (0.95, 2.1):
            with at(0, u + q * (w / 2 + k), 0.55):
                lat(ST, [(0.42, FL - 0.3), (0.42, FL + 0.9), (0.3, FL + 1.0), (0.27, y1 - 1.6), (0.42, y1 - 1.0)], LIGHT, 7)
        flat(ST, shape(arch(u + q * (w / 2 + 1.5), 0.9, y1 + 1.0, y1 + 3.4), 0, 4), SHADE, 0.16)
    a, b = u - w / 2 - 2.8, u + w / 2 + 2.8
    bx(ST, a, b, y1 - 1.0, y1, 0.0, 0.95, LIGHT, "xXyYZ")
    cornice(ST, a, b, y1 - 0.3, 0.35, 0.3, LIGHT, 0.95, True)
    bx(ST, a + 0.6, b - 0.6, y1, y2 - 1.0, 0.0, 0.14, LIGHT, "xXZ")
    n = arch(u, w * 0.62, y1 + 0.9, y2 - 1.8)
    flat(ST, shape(n, 0, 5), SHADE, 0.18)
    band(ST, n, 0.3, LIGHT, 0.3, True, n=5)
    lat(ST, [(0.4, y1 + 0.9), (0.3, y1 + 2.2), (0.4, y1 + 2.9), (0.16, y1 + 3.2), (0.0, y1 + 3.7)], LIGHT, 6, u, 0.35)
    for q in (-1, 1):
        pilaster(u + q * w * 0.62, 0.14, y1 + 0.2, y2 - 1.0, 0.5, 0.25)
        pilaster(u + q * (w / 2 + 2.0), 0.14, y1 + 0.2, y2 - 1.0, 0.5, 0.25)
    bx(ST, a + 0.4, b - 0.4, y2 - 1.0, y2 - 0.3, 0.0, 0.6, LIGHT, "xXyYZ")
    flat(ST, [(a + 0.4, y2 - 0.3), (b - 0.4, y2 - 0.3), (u, y2 + 1.4)], LIGHT, 0.5)
    for q, e in ((-1, a + 0.4), (1, b - 0.4)):
        bar(ST, (e, y2 - 0.25), (u, y2 + 1.5), 0.3, LIGHT, 0.65)


def south_side():
    z0, z1, x = 10.5, 53.0, 35.5
    with side((x, z1), (x, z0)):
        L = z1 - z0
        rect(ST, -L / 2, L / 2, FOOT, 16.4, STONE)
        cornice(ST, -L / 2, L / 2, 15.8, 0.6, 0.4, LIGHT)
    up(TE, [(x + 0.2, 16.4, z1), (x + 0.2, 16.4, z0), (31.2, 18.0, z0), (31.2, 18.0, z1)], TILE)
    with side((x, z0), (31.2, z0)):
        rect(ST, -2.15, 2.15, FOOT, 16.4, STONE)
    with side((31.3, z0), (31.3, -18.2)):                   # behind the Capilla Real
        rect(ST, -14.35, 14.35, FOOT, 14.2, STONE)


# ── The front by Alonso Cano ─────────────────────────────────────────────────
def statue(x, w, y, h):
    lat(ST, [(0.2 * h, y), (0.13 * h, y + 0.5 * h), (0.17 * h, y + 0.76 * h), (0.06 * h, y + 0.84 * h), (0.09 * h, y + 0.92 * h), (0.0, y + h)], LIGHT, 6, x, w)


def vault(u, w, spring, crown, d, c, w0, n=9):
    """The coffered soffit of a deep arch, d metres deep behind w0."""
    r, h = w / 2, crown - spring
    P = [(u - r * math.cos(t), spring + h * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        N = (u - m[0], spring - m[1], 0)
        add(ST, [(a[0], a[1], w0), (b[0], b[1], w0), (b[0], b[1], w0 - d), (a[0], a[1], w0 - d)], np.array(c) * (1.0 if i % 2 else 0.93), N)


def front():
    ax, D, Y1 = 1.0, 3.4, 21.4                             # axis, depth of the porches, top of the first cornice
    PIER = [(-20.6, 1.5), (-9.2, 1.75), (9.2, 1.75), (20.6, 1.5)]
    with at(0, ax, 60.0):
        for u, s in PIER:                                  # the four piers
            top = 38.4 if s > 1.6 else 31.0
            wb = -7.0
            bx(ST, u - s, u + s, FOOT, Y1, wb, 0.0, STONE, "xXZ")
            bx(ST, u - s - 0.35, u + s + 0.35, FOOT, FL + 2.2, -D, 0.35, LIGHT, "xXZY")
            entab(u - s, u + s, Y1, 2.0, 0.8)
            for q in (-1, 1):
                pilaster(u + q * (s - 0.35), 0.0, FL + 2.2, Y1 - 2.2, 0.62, 0.28)
            E = [(u + 0.62 * math.cos(t), 17.4 + 0.95 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 15)]
            flat(ST, E[:-1], SHADE, 0.1)
            strip(ST, E, [(u + (x - u) * 1.45, 17.4 + (y - 17.4) * 1.4) for x, y in E], LIGHT, 0.32)
            statue(u, -0.55, Y1, 2.9)
            bx(ST, u - s + 0.25, u + s - 0.25, Y1, top, wb, -1.1, STONE, "xXZ")
            for q in (-1, 1):
                pilaster(u + q * (s - 0.7), -1.1, Y1 + 1.0, (28.8 if s > 1.6 else 25.0), 0.55, 0.25)
            for y in ((28.8, 37.6) if s > 1.6 else (25.0, 30.3)):
                cornice(ST, u - s + 0.25, u + s - 0.25, y, 0.8, 0.5, LIGHT, -1.1, True)
        for u, w, spring, crown, dw, dh, y0c in ((-14.95, 8.3, 25.8, 29.6, 2.9, 7.4, 31.0), (0.0, 14.9, 29.2, 36.4, 4.6, 10.6, 38.4), (14.95, 8.3, 25.8, 29.6, 2.9, 7.4, 31.0)):
            big = w > 10
            a, b = u - w / 2, u + w / 2
            d = arch(u, dw, FL, dh)
            wall(ST, a - 0.3, b + 0.3, FOOT, Y1, STONE, -D, [d], n=7)
            recess("madera", d, 0.7, LIGHT, DOOR, -D, n=7)
            band(ST, d, 0.7 if big else 0.5, LIGHT, -D + 0.3, n=7)
            for q in (-1, 1):                              # tall strips on both sides of the door
                for k in ((0.29, 0.42) if big else (0.40,)):
                    pilaster(u + q * w * k, -D, FL + 1.6, Y1 - 2.2, 0.7, 0.35)
                statue(u + q * (dw / 2 + 1.0), -D + 0.55, FL + 2.2, 2.4) if big else None
            y, r = (14.6, 1.85) if big else (15.6, 1.2)
            disc(ST if big else "glass", u, y, r, SHADE if big else DARK, -D + 0.08, 22)
            ring(ST, u, y, r, r + 0.5, LIGHT, -D + 0.3, 22)
            if big:
                statue(u, -D + 0.3, y - 1.5, 2.8)
            else:
                flat(ST, [(u - 1.1, 9.2), (u + 1.1, 9.2), (u + 1.2, 13.4), (u - 1.2, 13.4)], LIGHT, -D + 0.16)
                lat(ST, [(0.2, 9.4), (0.75, 10.6), (0.55, 11.6), (0.8, 12.4), (0.0, 13.3)], LIGHT, 6, u, -D + 0.1)
            rect(ST, a, b, Y1 - 3.0, Y1 - 2.2, LIGHT, -D + 0.12)
            entab(a, b, Y1, 2.0, 0.7, -D)
            add(ST, [(a, Y1, -D + 0.7), (b, Y1, -D + 0.7), (b, Y1, -D), (a, Y1, -D)], LIGHT, (0, 1, 0))
            # upper storey: the wall behind, the round window and the deep arch
            back = -1.1 - 3.8
            rect(ST, a - 0.4, b + 0.4, Y1, crown + 0.3, np.array(STONE) * 0.95, back)
            add(ST, [(a, Y1, -D), (b, Y1, -D), (b, Y1, back), (a, Y1, back)], SHADE, (0, 1, 0))
            y, r = (26.0, 2.0) if big else (24.2, 1.1)
            disc("glass", u, y, r, GLASS, back + 0.05, 22)
            ring(ST, u, y, r, r + 0.55, LIGHT, back + 0.25, 22)
            if big:
                for k in range(12):
                    t = 2 * math.pi * k / 12
                    bar(ST, (u + 0.5 * math.cos(t), y + 0.5 * math.sin(t)), (u + r * math.cos(t), y + r * math.sin(t)), 0.22, LIGHT, back + 0.16)
                ring(ST, u, y, 0.25, 0.7, LIGHT, back + 0.2, 12)
            rect(ST, a, b, spring - 0.6, spring, LIGHT, back + 0.2)
            vault(u, w, spring, crown, 3.8, LIGHT, -1.1)
            o = op(u, w, Y1, crown, crown - spring)
            pts = [(u - w / 2 * math.cos(t), spring + (crown - spring) * math.sin(t)) for t in np.linspace(0, math.pi, 17)]
            top = y0c - 0.8
            strip(ST, pts, [(x, top) for x, y in pts], STONE, -1.1)
            strip(ST, pts, [(u + (x - u) * 1.07, spring + (y - spring) * 1.07 + 0.05) for x, y in pts], LIGHT, -0.95)
            cornice(ST, a, b, top, 0.8, 0.6, LIGHT, -1.1)

        for a, b, y in ((-22.1, -10.8, 31.0), (-10.8, 10.8, 38.4), (10.8, 22.1, 31.0)):
            add(ST, [(a, y, -1.1), (b, y, -1.1), (b, y, -7.0), (a, y, -7.0)], LIGHT, (0, 1, 0))
        with at(180, 0, -7.0):
            rect(ST, -10.8, 10.8, 30.0, 38.4, SHADE)
            rect(ST, 10.8, 22.1, 24.0, 31.0, SHADE)
            rect(ST, -22.1, -10.8, 24.0, 31.0, SHADE)
        with at(90, 10.6, -4.0):
            rect(ST, -2.9, 3.0, 31.0, 38.4, STONE, 0.2)
        with at(-90, -10.6, -4.0):
            rect(ST, -3.0, 2.9, 31.0, 38.4, STONE, 0.2)
        for u, y, s in ((-20.6, 31.0, 1.35), (-13.5, 31.0, 1.1), (13.5, 31.0, 1.1), (20.6, 31.0, 1.35), (-9.2, 38.4, 1.4), (9.2, 38.4, 1.4)):
            with at(0, u, -2.0):
                finial(0, 0, y, s)
        with at(0, 0, -2.0):
            prism(ST, 0.9, 0.5, 38.4, 39.8, LIGHT, 4)
            bx("hierro", -0.07, 0.07, 39.8, 42.6, -0.07, 0.07, IRON)
            bx("hierro", -0.75, 0.75, 41.5, 41.64, -0.07, 0.07, IRON)
    # the lower ends of the front, up to the tower and to the Sagrario
    for x0, x1, z in ((-28.6, -21.0, 58.6), (23.0, 35.6, 58.6)):
        with side((x0, z), (x1, z)):
            L = x1 - x0
            o = arch(0.6 if x0 > 0 else 0, 2.6, FL, 6.4)
            wall(ST, -L / 2, L / 2, FOOT, 23.2, STONE, 0.0, [o], n=6)
            recess("madera", o, 0.6, LIGHT, DOOR, n=6)
            band(ST, o, 0.4, LIGHT, 0.15, n=6)
            disc("glass", o[0], 16.4, 1.15, DARK, 0.05, 18)
            ring(ST, o[0], 16.4, 1.15, 1.65, LIGHT, 0.2, 18)
            for q in (-0.36, 0.36):
                pilaster(q * L, 0.0, FL + 1.0, Y1 - 2.2, 0.8, 0.3)
            entab(-L / 2, L / 2, Y1, 1.8, 0.6)
            cornice(ST, -L / 2, L / 2, 22.7, 0.5, 0.3, LIGHT)
        hip(TE, [(x0, z), (x1, z), (x1, 52.6), (x0, 52.6)], 23.2, 1.4, TILE)
    with side((35.6, 58.6), (35.6, 52.6)):
        rect(ST, -3, 3, FOOT, 23.2, STONE)
    with side((35.6, 52.6), (31.0, 52.6)):
        rect(ST, -2.3, 2.3, 15.0, 23.2, STONE)
    # platform, steps and railing
    x0, x1 = -27.5, 34.0
    for k in range(6):
        z, y = 64.4 + 0.45 * k, FL - 0.25 * k
        deck("stone", [(x0, z - 0.45 if k else 56.0), (x1, z - 0.45 if k else 56.0), (x1, z), (x0, z)], y, PAVE)
        with side((x0, z), (x1, z)):
            rect("stone", -(x1 - x0) / 2, (x1 - x0) / 2, y - 0.25 if k < 5 else FOOT, y, PAVE)
    for x, a in ((x0, -90), (x1, 90)):
        with at(a, x, 61.6):
            rect("stone", -5.1, 5.1, FOOT, FL, PAVE)
    with side((-22, 63.4), (24, 63.4)):
        for y in (FL + 0.2, FL + 1.7):
            bx("hierro", -23, 23, y, y + 0.07, -0.03, 0.04, IRON, "ZzY")
        for k in range(93):
            u = -23 + k * 0.5
            rect("hierro", u - 0.025, u + 0.025, FL, FL + 1.95, IRON, 0.0)


# ── The tower ────────────────────────────────────────────────────────────────
def tower():
    x, z = -36.45, 51.4
    for k in range(4):
        with at(k * 90, x, z):
            # Doric storey
            h = 8.45
            rect(ST, -h, h, FOOT, 19.6, STONE, h)
            for u in (-7.6, -5.4, 5.4, 7.6):
                pilaster(u, h, FL, 17.2, 1.1, 0.3)
            rect(ST, -h, h, FOOT, FL, LIGHT, h + 0.45)
            add(ST, [(-h, FL, h + 0.45), (h, FL, h + 0.45), (h, FL, h), (-h, FL, h)], LIGHT, (0, 1, 0))
            entab(-h, h, 19.6, 2.2, 1.0, h)
            for q in range(9):
                u = (q - 4) * 1.75
                bx(ST, u - 0.28, u + 0.28, 17.55, 18.5, h, h + 0.2, LIGHT, "xXZ")
            for y in (5.0, 8.6, 12.2):
                for u in (-3.2, 3.2):
                    rect("glass", u - 0.4, u + 0.4, y, y + 1.3, DARK, h + 0.03)
                    band(ST, op(u, 0.8, y, y + 1.3, 0), 0.22, LIGHT, h + 0.12, True)
            deck(ST, [(-9.3, -9.3), (9.3, -9.3), (9.3, 9.3), (-9.3, 9.3)], 19.6, LIGHT) if k == 0 else None
            # Ionic storey: a great blind arch
            h = 7.95
            o = arch(0, 9.0, 21.6, 32.0)
            wall(ST, -h, h, 19.6, 35.2, STONE, h, [o], n=9)
            recess(ST, o, 0.45, LIGHT, np.array(STONE) * 0.96, h, n=9)
            band(ST, o, 0.55, LIGHT, h + 0.12, n=9)
            for u in (-7.1, -5.5, 5.5, 7.1):
                pilaster(u, h, 20.8, 33.0, 0.95, 0.28)
            cornice(ST, -h, h, 20.2, 0.6, 0.3, LIGHT, h, True)
            entab(-h, h, 35.2, 2.0, 0.95, h)
            rect(ST, -3.0, 3.0, 26.9, 27.2, LIGHT, h - 0.3)
            for y in (22.4, 24.6, 28.0, 30.0):
                rect("glass", -0.35, 0.35, y, y + 1.2, DARK, h - 0.42)
                band(ST, op(0, 0.7, y, y + 1.2, 0), 0.18, LIGHT, h - 0.34, True)
            # Corinthian storey: the belfry
            h = 7.3
            G = op(0, 7.6, 39.0, 49.2, 3.8)
            wall(ST, -h, h, 35.2, 54.0, STONE, h, [G], n=9)
            recess(ST, G, 0.8, LIGHT, STONE, h, 1.0, False, n=9)
            S = [arch(0, 1.9, 39.2, 45.2), arch(-2.55, 1.2, 39.2, 43.4), arch(2.55, 1.2, 39.2, 43.4)]
            wall(ST, -3.8, 3.8, 39.0, 45.4, STONE, h - 0.8, S, n=5)
            flat(ST, [(-3.8, 45.4), (3.8, 45.4)] + [(3.8 * math.cos(t), 45.4 + 3.8 * math.sin(t)) for t in np.linspace(0, math.pi, 13)][1:-1], STONE, h - 0.8)
            for q in S:
                recess(ST, q, 1.0, SHADE, DARK, h - 0.8, n=5)
                band(ST, q, 0.2, LIGHT, h - 0.65, n=5)
                bx("hierro", q[0] - 0.03, q[0] + 0.03, q[3] - 1.4, q[3] - 0.7, h - 1.3, h - 1.25, IRON)
                with at(0, q[0], h - 1.35):
                    s = q[1] / 1.9
                    lat("bronce", [(0.62 * s, q[3] - 1.3 - 1.5 * s), (0.42 * s, q[3] - 1.3 - 0.9 * s), (0.34 * s, q[3] - 1.4), (0.0, q[3] - 1.2)], (0.17, 0.165, 0.15), 8)
            rect(ST, -3.8, 3.8, 45.3, 45.8, LIGHT, h - 0.6)
            disc("glass", 0, 47.4, 0.7, DARK, h - 0.74, 14)
            ring(ST, 0, 47.4, 0.7, 1.05, LIGHT, h - 0.62, 14)
            band(ST, G, 0.55, LIGHT, h + 0.14, True, n=9)
            bx(ST, -h, h, 35.2, 36.4, h, h + 0.6, LIGHT, "ZY")
            for q in (-1, 1):
                bx(ST, q * 6.0 - 1.0, q * 6.0 + 1.0, 36.4, 38.6, h, h + 0.75, LIGHT, "xXZY")
                with at(0, q * 6.0, h + 0.15):
                    lat(ST, [(0.62, 38.6), (0.52, 39.2), (0.46, 48.8), (0.7, 50.2)], LIGHT, 8)
                bx(ST, q * 6.0 - 0.95, q * 6.0 + 0.95, 50.2, 53.0, h, h + 0.85, LIGHT, "xXZy")
                cornice(ST, q * 6.0 - 0.95, q * 6.0 + 0.95, 53.0, 1.0, 0.6, LIGHT, h + 0.85, True)
            rect(ST, -h, h, 50.2, 50.7, LIGHT, h + 0.12)
            cornice(ST, -h, h, 53.1, 0.9, 0.85, LIGHT, h, True)
    q = 7.6
    deck(ST, [(x - 8.4, z - 8.4), (x + 8.4, z - 8.4), (x + 8.4, z + 8.4), (x - 8.4, z + 8.4)], 35.2, LIGHT)
    deck(ST, [(x - q, z - q), (x + q, z - q), (x + q, z + q), (x - q, z + q)], 54.0, SHADE)
    for k in range(4):
        with at(k * 90, x + 5.2, z - 5.6):
            rect(ST, -1.3, 1.3, 54.0, 56.2, STONE, 1.3)
    prism(TE, 2.2, 0.1, 56.2, 57.0, TILE, 4, x + 5.2, z - 5.6)


def main():
    for f in (drum, ambulatory, chapels, body, north_side, south_side, front, tower):
        f()
    save("Q5419362", freq=0.08)


if __name__ == "__main__":
    main()
