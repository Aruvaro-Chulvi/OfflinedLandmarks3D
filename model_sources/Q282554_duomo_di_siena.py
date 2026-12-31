"""
Siena Cathedral — Duomo di Siena, Cattedrale di Santa Maria Assunta (Q282554), with its campanile, the Baptistery of
San Giovanni under the choir, the unfinished Duomo Nuovo (the «Facciatone» and the right aisle, now the Museo
dell'Opera) and the Piazza del Duomo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: the cathedral 1215–1263 (dome finished 1263–1264), the lower façade by Giovanni Pisano (1284–1297),
continued by Camaino di Crescentino (to 1317) and Giovanni di Cecco (upper façade, about 1360–1370); the campanile
(finished 1313); the extension of the choir over the new Baptistery (1317–1325, baptistery façade by Domenico di
Agostino, 1355–1382, unfinished); the Duomo Nuovo by Lando di Pietro and Giovanni di Agostino (1339–1357,
abandoned); Bernini's lantern (1666). Public domain.

What is modelled: the marble walls with their thin bands of dark serpentine (even bands on the campanile, the
clerestories and the transept); the front with its three deep porches, gables, twisted colonnettes and pillars, the
round window in its square frame of busts, the galleries, the three gables with gold mosaics, the corner towers with
their tabernacles and pinnacles; the aisles, clerestory, transept and choir with its buttresses; the dome on its
drum with two galleries and Bernini's lantern; the campanile with its orders of one to six lights; the front of the
Baptistery 9.6 m below the square; the sagrato and the Scalinata; the unfinished Duomo Nuovo (the arcade of the
Museo dell'Opera, the piers of the left side and the Facciatone).
- Not modelled: the Ospedale di Santa Maria della Scala opposite the façade (OSM way 275972216, left to the
  buildings Offlined draws from the map, so that the footprint stays on the cathedral group), the Palazzo Reale
  (but for its front bay over the left aisle), the Palazzo Arcivescovile, the houses round the squares, the
  interiors, the inlaid floors.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 418912842 (outline) and its building:parts: the nave and aisles (417853131, 27 m wide,
  aisles 26 m with the roof, eaves at 22 m), the central nave (417853121, 13.4 m wide, 35.6 m), the transept
  (417908901), the dome (417853057, Ø 21 m, 35.5–49 m), its drum and galleries (419452373, 419452374, 417853081,
  417853104), the lantern to 57.5 m (419452369), the campanile (418895856 base, 417908872 shaft 8.7 × 9.3 m and its
  striped bands, 417852971, 266179135 spire 67–75.8 m, 417853000 finial to 82 m), the buttresses and gables of the
  choir (419461323–419461332), the façade parts (418895855 central gable 29–38 m and the others); the steps (way
  417908943), squares 276418649, 276415636, 276034260, the Scalinata 48377943 (50 steps), the Museo dell'Opera
  1561093140 (21 m), the Facciatone 1328188276.
- Heights also from it.wikipedia (campanile 77 m, the choir over the baptistery, eleven steps) and Wikimedia
  Commons photos scaled by the OSM widths (±10 %): the Facciatone about 36 m above the square, the baptistery
  façade to 20.4 m (30 m above Piazza San Giovanni), its portals and windows.

Axes (docs/MODEL_SPEC.md): +Y up, +Z points to heading 216.4° (the façade faces south-west, along the nave axis
of the OSM parts), +X to 126.4° (south-east: the campanile and the Duomo Nuovo stand at +X). Origin on the ground
under the centre of the dome (OSM part 417853057); y = 0 is the Piazza del Duomo in front of the façade.

    python model_sources/Q282554_duomo_di_siena.py   -> models/Q282554/model.glb (+ triangles in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from meshkit import Mesh, merge, box, extrude  # noqa: E402

WHITE = (0.785, 0.77, 0.725)            # Montagnola marble, weathered
LIGHT = (0.84, 0.825, 0.785)
SHADE = (0.64, 0.625, 0.585)
FRONT = (0.80, 0.765, 0.705)            # the warmer marble of the front
PINK = (0.69, 0.545, 0.485)             # rosso di Gerfalco
DARKB = (0.20, 0.215, 0.205)            # serpentine
TILE, TILE_D = (0.565, 0.40, 0.325), (0.50, 0.355, 0.29)
LEAD, LEAD_D = (0.50, 0.525, 0.555), (0.41, 0.435, 0.465)
BRICK, BRICK_D = (0.565, 0.415, 0.34), (0.49, 0.36, 0.30)
OCHRE = (0.74, 0.66, 0.53)
DARK, GLASS = (0.075, 0.075, 0.08), (0.15, 0.18, 0.21)
GOLD, WOOD, BRONZE = (0.76, 0.61, 0.32), (0.36, 0.23, 0.145), (0.23, 0.29, 0.25)
PAVE, PAVE_B, SAGRATO, WHITE_SH = (0.58, 0.55, 0.51), (0.58, 0.48, 0.41), (0.75, 0.73, 0.68), (0.66, 0.64, 0.60)
IRON = (0.15, 0.15, 0.16)
MA, ST, BR, TE = "marmol", "arenisca", "ladrillo", "teja"
FOUND, FOUND_E, FLOOR = -4.0, -13.0, 1.8
PSG, BAP_TOP = -9.6, 20.4

XC, AW, NW = -0.25, 13.8, 6.7           # axis; half-widths of the aisle walls and of the clerestory
ZF, Z_CH = 49.0, -41.7                  # the front; the choir end
AISLE_H, LEAN_H, CLER_H, RIDGE = 22.0, 25.2, 31.3, 35.4
T_BL, T_BR, T_FR, T_FL = (-26.6, -16.9), (26.7, -19.7), (26.6, 6.6), (-26.6, 9.3)      # the skewed transept
T_CW = 6.9


def tz(x, front=True):
    a, c = (T_FL, T_FR) if front else (T_BL, T_BR)
    return a[1] + (c[1] - a[1]) * (x - a[0]) / (c[0] - a[0])


def tmid(x):
    return (tz(x) + tz(x, False)) / 2


# ── Striped walls ────────────────────────────────────────────────────────────
def half(o, y, m):
    """Half the width of an opening at the height y (0 above and below it), with a margin m for its frame."""
    u, w, y0, ap, r = o
    if y < y0 - m or y > ap + m:
        return 0.0
    k = 0.0 if r <= 0 or y < ap - r else (y - (ap - r)) / (r + m)
    return (w / 2 + m) * math.sqrt(max(0.0, 1 - k ** 2))


def stripes(u0, u1, y0, y1, ops=(), p=1.55, d=0.3, w=0.0, m=0.35):
    """Bands of serpentine, cut round the openings."""
    n = max(1, int(round((y1 - y0) / p)))
    for i in range(n):
        y = y0 + (i + 0.5) * (y1 - y0) / n
        cuts = sorted((o[0] - half(o, y, m), o[0] + half(o, y, m)) for o in ops if half(o, y, m) > 0)
        a = u0
        for c0, c1 in cuts + [(u1, u1)]:
            if c0 - a > 0.12:
                rect(MA, a, min(c0, u1), y - d / 2, y + d / 2, DARKB, w + 0.03)
            a = max(a, c1)


def pointed(u, w, y0, y1):
    return op(u, w, y0, y1, w * 0.8)


def gothic(o, w0=0.0, hood=True, lights=2):
    """A two-light Gothic window under a pointed hood."""
    window(MA, o, 0.5, LIGHT, GLASS, lights, 0.14, 0.22, w0=w0, n=3)
    if hood:
        u, w, y0, y1, r = o
        for q in (-1, 1):
            bar(MA, (u + q * (w * 0.5 + 0.55), y1 - r * 0.55), (u, y1 + 1.35), 0.24, LIGHT, w0 + 0.22)
            bx(MA, u + q * (w / 2 + 0.55) - 0.14, u + q * (w / 2 + 0.55) + 0.14, y0, y1 - r * 0.5, w0, w0 + 0.22, LIGHT, "xXZ")
        lat(MA, [(0.12, y1 + 1.2), (0.26, y1 + 1.6), (0.0, y1 + 2.1)], LIGHT, 5, u, w0 + 0.12)


def flank(a, b, y0, y1, n, ww=1.9, yw=(10.6, 18.4), string=9.6, p=1.6, d=0.27, lat_=True, corb=True):
    """One side of the church: bands, pilaster strips, windows with hoods, corbelled cornice."""
    L = math.dist(a, b)
    with side(a, b):
        g = L / max(n, 1)
        al = [pointed(-L / 2 + (i + 0.5) * g, ww, *yw) for i in range(n)]
        wall(MA, -L / 2, L / 2, y0, y1, WHITE, 0.0, al, n=3)
        stripes(-L / 2, L / 2, max(y0, PSG), y1 - 1.0, al, p, d)
        for o in al:
            gothic(o)
        if string:
            cornice(MA, -L / 2, L / 2, string, 0.35, 0.22, LIGHT)
        if lat_:
            for i in range(n + 1):
                u = min(max(-L / 2 + i * g, -L / 2 + 0.5), L / 2 - 0.5)
                bx(MA, u - 0.45, u + 0.45, max(y0, FOUND), y1 - 0.9, 0.0, 0.3, WHITE, "xXZ")
                stripes(u - 0.45, u + 0.45, max(y0, FOUND), y1 - 1.0, (), p, d, 0.3)
        cornice(MA, -L / 2, L / 2, y1 - 0.5, 0.5, 0.45, LIGHT)
        if corb:
            k = max(2, int(L / 0.95))
            for i in range(k):
                u = -L / 2 + (i + 0.5) * L / k
                add(MA, [(u - 0.2, y1 - 1.05, 0.02), (u + 0.2, y1 - 1.05, 0.02), (u + 0.2, y1 - 0.5, 0.35), (u - 0.2, y1 - 0.5, 0.35)], SHADE, (0, -0.6, 1))


def statue(x, z, y, h=2.0, c=LIGHT):
    lat(MA, [(0.17 * h, y), (0.12 * h, y + 0.5 * h), (0.16 * h, y + 0.76 * h), (0.05 * h, y + 0.84 * h), (0.08 * h, y + 0.92 * h), (0.0, y + h)], c, 5, x, z)


def lean(a, b, c, d, y0, y1):
    """A lean-to roof: a, b on the eaves, c, d on the wall."""
    up(TE, [(a[0], y0, a[1]), (b[0], y0, b[1]), (c[0], y1, c[1]), (d[0], y1, d[1])], TILE)


def clerestory(a, b, y0, n, skip=()):
    L = math.dist(a, b)
    with side(a, b):
        g = L / n
        al = [pointed(-L / 2 + (i + 0.5) * g, 1.8, 26.2, 30.0) for i in range(n) if i not in skip]
        wall(MA, -L / 2, L / 2, y0, CLER_H, WHITE, 0.0, al, n=3)
        stripes(-L / 2, L / 2, y0, CLER_H - 0.6, al, 0.98, 0.46, m=0.3)
        for o in al:
            window(MA, o, 0.4, LIGHT, GLASS, 2, 0.13, 0.25, n=3)
        cornice(MA, -L / 2, L / 2, CLER_H - 0.45, 0.45, 0.4, LIGHT)
        for i in range(1, n):
            u = -L / 2 + i * g
            bx(MA, u - 0.3, u + 0.3, y0, CLER_H - 0.45, 0, 0.22, WHITE, "xXZ")


def leadroof(p, q, hw0, hw1, axis):
    """The lead roof of a vessel from p to q (points of its axis)."""
    (x0, z0), (x1, z1) = p, q
    for s in (-1, 1):
        o = (0, s) if axis == "x" else (s, 0)
        up("lead", [(x0 + o[0] * (hw0 + 0.4), CLER_H, z0 + o[1] * (hw0 + 0.4)), (x1 + o[0] * (hw1 + 0.4), CLER_H, z1 + o[1] * (hw1 + 0.4)), (x1, RIDGE, z1), (x0, RIDGE, z0)], LEAD)


# ── The body ─────────────────────────────────────────────────────────────────
def nave():
    zf = ZF - 0.3
    for s in (-1, 1):
        x = XC + s * AW
        za = tz(x) if s < 0 else 17.1
        P = ((x, zf), (x, za))
        a, b = P if s > 0 else P[::-1]
        flank(a, b, FOUND, AISLE_H, 6 if s < 0 else 5)
        xi = XC + s * NW
        lean((x + s * 0.45, zf), (x + s * 0.45, tz(x) - 0.5), (xi, tz(xi) - 0.5), (xi, zf), AISLE_H - 0.05, LEAN_H)
        P = ((xi, zf), (xi, 8.0))
        clerestory(*(P if s > 0 else P[::-1]), LEAN_H - 0.3, 6)
        for z in np.linspace(zf, za, 7 if s < 0 else 6)[1:]:
            statue(x + s * 0.1, z, AISLE_H, 1.9)
    leadroof((XC, zf), (XC, 0.0), NW, NW, "z")


def transept():
    for a, b, n in ((T_FR, T_BR, 3), (T_BL, T_FL, 3)):
        flank(a, b, FOUND, AISLE_H, n, 2.0)
    al = (XC - AW, tz(XC - AW))
    flank(T_FL, al, FOUND, AISLE_H, 1, 2.0)
    flank((21.1, tz(21.1)), T_FR, FOUND, AISLE_H, 1, 1.8, lat_=False)
    flank(T_BR, (14.45, tz(14.45, False)), FOUND, AISLE_H, 1, 1.8, lat_=False)
    flank((XC - 14.25, tz(XC - 14.25, False)), T_BL, FOUND, AISLE_H, 1, 1.8, lat_=False)
    xl, xr = T_BL[0] + 0.6, T_BR[0] - 0.6
    for s in (-1, 1):
        fr = s > 0
        o0, o1 = (T_FL, T_FR) if fr else (T_BL, T_BR)
        i0, i1 = (xl, tmid(xl) + s * T_CW), (xr, tmid(xr) + s * T_CW)
        lean((o0[0], o0[1] + s * 0.4), (o1[0], o1[1] + s * 0.4), i1, i0, AISLE_H - 0.05, LEAN_H)
        for x0, x1 in ((xl, -9.0), (9.0, xr)):
            p, q = (x0, tmid(x0) + s * T_CW), (x1, tmid(x1) + s * T_CW)
            clerestory(*((p, q) if fr else (q, p)), LEAN_H - 0.3, 3)
    leadroof((xl, tmid(xl)), (0, tmid(0)), T_CW, T_CW, "x")
    leadroof((xr, tmid(xr)), (0, tmid(0)), T_CW, T_CW, "x")
    for x, s in ((xl, -1), (xr, 1)):                       # the striped gables at both ends
        with at(90 * s, x, tmid(x)):
            rect(MA, -T_CW, T_CW, AISLE_H - 0.2, CLER_H, WHITE)
            stripes(-T_CW, T_CW, LEAN_H - 1.5, CLER_H - 0.4, [op(0, 3.0, 26.4, 29.4, 1.5)], 0.98, 0.46)
            disc("glass", 0, 27.9, 1.25, GLASS, 0.05, 16)
            ring(MA, 0, 27.9, 1.25, 1.75, LIGHT, 0.15, 16)
            flat(MA, [(-T_CW, CLER_H), (T_CW, CLER_H), (0, RIDGE + 0.3)], WHITE)
            for i in range(4):
                y = CLER_H + 0.5 + i * 0.95
                h = T_CW * (1 - (y + 0.45 - CLER_H) / (RIDGE + 0.3 - CLER_H))
                if h > 0.4:
                    rect(MA, -h, h, y, y + 0.45, DARKB, 0.03)
            for q in (-1, 1):
                bar(MA, (q * (T_CW + 0.4), CLER_H), (0, RIDGE + 0.6), 0.5, LIGHT, 0.2)
                flat(MA, [(q * T_CW, AISLE_H - 0.1), (q * (T_CW + 6.3), AISLE_H - 0.1), (q * T_CW, LEAN_H)], WHITE, -0.1)
            statue(0, 0.0, RIDGE + 0.6, 2.2)


def choir():
    xl, xr = XC - 14.25, 14.45
    zb = tz(XC, False)
    for x, s in ((xl, -1), (xr, 1)):
        P = ((x, tz(x, False)), (x, Z_CH - 0.6))
        flank(*(P if s > 0 else P[::-1]), FOUND_E, AISLE_H, 3, 2.0)
        xi = XC + s * NW
        lean((x + s * 0.45, zb + 1), (x + s * 0.45, Z_CH), (xi, Z_CH), (xi, zb + 1), AISLE_H - 0.05, LEAN_H)
        P = ((xi, zb), (xi, Z_CH + 0.2))
        clerestory(*(P if s > 0 else P[::-1]), LEAN_H - 0.3, 3)
        for z in (-20.3, -27.3, -34.6, Z_CH + 0.9):        # the great wedge-shaped buttresses
            with at(0, 0, z):
                e = x - s * 0.1
                slab(MA, [(xi, CLER_H), (xi, AISLE_H - 0.3), (e, AISLE_H - 0.3), (e, AISLE_H + 1.2)], -0.65, 0.65, WHITE)
                t = 0.75
                for q in (-1, 1):
                    for i in range(5):
                        y = LEAN_H - 1.0 + i * 1.15
                        k = (CLER_H - y) / (CLER_H - AISLE_H - 1.2)
                        rect(MA, *sorted((xi, xi + (e - xi) * max(0, k - 0.07))), y, y + 0.42, DARKB, 0.68) if q > 0 else None
                        with at(180):
                            rect(MA, *sorted((-xi, -xi - (e - xi) * max(0, k - 0.07))), y, y + 0.42, DARKB, 0.68) if q < 0 else None
                add(MA, [(xi, CLER_H + 0.05, -t), (e, AISLE_H + 1.25, -t), (e, AISLE_H + 1.25, t), (xi, CLER_H + 0.05, t)], LIGHT, (0, 1, 0))
    leadroof((XC, zb + 5), (XC, Z_CH + 1), NW, NW, "z")
    # the east end over the Baptistery: striped aisle ends and the plastered gable with Duccio's round window
    with side((xr, Z_CH - 0.6), (xl, Z_CH)):
        h = (xr - xl) / 2
        flat(MA, [(-h, BAP_TOP), (h, BAP_TOP), (h, AISLE_H), (NW, LEAN_H), (-NW, LEAN_H), (-h, AISLE_H)], WHITE)
        stripes(-h, h, BAP_TOP, AISLE_H + 0.3, (), 0.98, 0.46)
        W = NW + 0.5
        slab("plaster", [(-W, BAP_TOP), (W, BAP_TOP), (W, CLER_H + 0.6), (0, RIDGE + 1.4), (-W, CLER_H + 0.6)], -1.2, 0.35, OCHRE)
        disc("glass", 0, 26.0, 2.8, GLASS, 0.4, 24)
        ring(MA, 0, 26.0, 2.8, 3.4, LIGHT, 0.6, 24)
        for u in (-0.95, 0.95):
            rect(MA, u - 0.08, u + 0.08, 23.4, 28.6, LIGHT, 0.45)
            rect(MA, -2.6, 2.6, 26 + u - 0.08, 26 + u + 0.08, LIGHT, 0.46)
        for q in (-1, 1):
            bar("plaster", (q * W, CLER_H + 0.7), (0, RIDGE + 1.6), 0.5, SHADE, 0.5)
    for P, h in (([(20.6, -26.4), (20.6, -19.0), (14.4, -19.0), (14.4, -26.1)], 13.0), ([(29.3, -20.0), (29.3, -17.4), (20.6, -17.6), (20.6, -20.3)], 11.0),
                 ([(-14.4, -23.8), (-14.4, -17.0), (-23.5, -17.0), (-23.5, -23.9)], 12.0)):
        for a, b, L in sides(P):
            with side(a, b):
                rect(MA, -L / 2, L / 2, FOUND_E + 3, h, WHITE)
                stripes(-L / 2, L / 2, PSG, h - 0.6, (), 1.6, 0.27)
                cornice(MA, -L / 2, L / 2, h - 0.4, 0.4, 0.3, LIGHT)
        hip(TE, P, h, 1.6, TILE_D)


# ── The front ────────────────────────────────────────────────────────────────
def crest(p, q, w0, n=6, c=LIGHT):
    """A sloping moulding with crockets."""
    bar(MA, p, q, 0.42, c, w0 + 0.12)
    for k in range(1, n):
        t = k / n
        x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
        bx(MA, x - 0.15, x + 0.15, y + 0.12, y + 0.55, w0 - 0.2, w0 + 0.12, c, "xXZY")


def twisted(u, w, y0, y1, r=0.17):
    lat(MA, [(r * 1.7, y0), (r * 1.7, y0 + 0.3), (r, y0 + 0.45), (r, y1 - 0.5), (r * 1.8, y1 - 0.1), (r * 1.8, y1)], LIGHT, 6, u, w)


def tower_top(u, w, y, r, h, s=1.0):
    """A tabernacle: four little gables, corner pinnacles and an octagonal spire."""
    prism(MA, r * 0.8, r * 0.8, y, y + 2.0 * s, FRONT, 8, u, w)
    for k in range(4):
        with at(k * 90, u, w):
            flat(MA, [(-r * 0.7, y), (r * 0.7, y), (0, y + 1.7 * s)], LIGHT, r * 0.95)
    for a in (-1, 1):
        for b in (-1, 1):
            pinnacle(MA, u + a * r * 0.85, w + b * r * 0.85, y - 0.4, 0.26 * s, 2.6 * s, LIGHT, gab=False)
    prism(MA, r * 0.95, r * 0.95, y + 2.0 * s, y + 2.25 * s, LIGHT, 8, u, w)
    prism(MA, r * 0.72, 0.08, y + 2.25 * s, h, FRONT, 8, u, w)
    lat(MA, [(0.1, h - 0.4), (0.24, h), (0.0, h + 0.6)], LIGHT, 5, u, w)


def front():
    F, C1, C2 = 1.6, 18.0, 30.0
    with at(0, XC, ZF):
        # the porches
        bays = ((-7.45, 5.0), (0.0, 6.0), (7.35, 5.0))
        A = [op(u, w, FLOOR, 12.3 + w / 2, w / 2) for u, w in bays]
        wall(MA, -11.0, 11.0, FOUND, C1, FRONT, F, A, n=8)
        for (u, w), o in zip(bays, A):
            big, q = w > 5.5, o
            for k in range(5):
                nx = op(u, q[1] - 0.44, FLOOR, q[3] - 0.22, (q[1] - 0.44) / 2)
                recess(MA, q, 0.34, FRONT if k % 2 else PINK, FRONT, F - 0.34 * k, 1.0, False, n=8)
                P, Q = shape(q, 0, 8), shape(nx, 0, 8)
                strip(MA, P[1:] + P[:1], Q[1:] + Q[:1], LIGHT if k % 2 else PINK, F - 0.34 * (k + 1))
                for e in (-1, 1):
                    twisted(u + e * (q[1] / 2 - 0.17), F - 0.34 * k - 0.17, FLOOR, 12.2, 0.12)
                q = nx
            b = F - 0.34 * 5
            wall(MA, u - q[1] / 2, u + q[1] / 2, FLOOR, 12.3, FRONT, b)
            flat(MA, shape(q, 0, 8), FRONT, b + 0.02)
            dw, dh = q[1] - 0.7, 9.4
            rect("bronce" if big else "madera", u - dw / 2, u + dw / 2, FLOOR, dh, BRONZE if big else WOOD, b + 0.06)
            for i in range(1, 6 if big else 4):
                y = FLOOR + i * (dh - FLOOR) / (6 if big else 4)
                rect("bronce" if big else "madera", u - dw / 2, u + dw / 2, y - 0.05, y + 0.05, np.array(BRONZE if big else WOOD) * 0.6, b + 0.08)
            rect(MA, u - 0.04, u + 0.04, FLOOR, dh, DARK, b + 0.09)
            for x in (-1, 1):
                rect(MA, *sorted((u + x * dw / 2, u + x * (dw / 2 + 0.35))), FLOOR, dh + 0.35, LIGHT, b + 0.12)
            bx(MA, u - dw / 2 - 0.35, u + dw / 2 + 0.35, dh, dh + 0.6, b, b + 0.4, LIGHT, "yYZxX")
            rect(MA, u - q[1] / 2, u + q[1] / 2, 11.6, 12.1, DARKB, b + 0.05)
            if big:                                        # the sun of San Bernardino
                disc("gilt", u, 13.4, 0.5, GOLD, b + 0.1, 12)
                for i in range(12):
                    t = math.pi * i / 6
                    bar("gilt", (u + 0.5 * math.cos(t), 13.4 + 0.5 * math.sin(t)), (u + 1.0 * math.cos(t), 13.4 + 1.0 * math.sin(t)), 0.13, GOLD, b + 0.08)
            else:
                ring(MA, u, 13.4, 0.4, 0.7, LIGHT, b + 0.12, 14)
                disc(MA, u, 13.4, 0.4, SHADE, b + 0.1, 10)
            # the gable over the arch
            g, top = w / 2 + 0.55, 21.6 if big else 20.6
            y0 = 12.3 + w * 0.36
            arc = [(u + (w / 2 + 0.1) * math.cos(t), 12.3 + (w / 2 + 0.1) * math.sin(t)) for t in np.linspace(math.radians(38), math.radians(142), 11)]
            hi = [(x, min(top - (top - y0) * abs(x - u) / g, top)) for x, _ in arc]
            strip(MA, arc, hi, FRONT, F + 0.22)
            for e in (-1, 1):
                crest((u + e * g, y0), (u, top), F + 0.25)
            ring(MA, u, 12.3 + w / 2 + 1.7, 0.55, 0.85, LIGHT, F + 0.34, 14)
            disc(MA, u, 12.3 + w / 2 + 1.7, 0.55, PINK, F + 0.3, 12)
            statue(u, F - 0.1, top + 0.1, 1.7)
        for a, b in ((-11, -10.2), (-4.7, -3.2), (3.2, 4.6), (10.1, 11.0)):  # inlaid fields between the gables
            m = (a + b) / 2
            for y0, y1, c in ((13.6, 14.6, PINK), (15.0, 17.6, DARKB)):
                rect(MA, a + 0.12, b - 0.12, y0, y1, c, F + 0.03)
            rect(MA, m - 0.22, m + 0.22, 15.4, 17.2, LIGHT, F + 0.06)
        for u in (-11.0, -3.95, 3.9, 11.0):                # the four pillars and their column
            with at(0, u, F + 0.35):
                prism(MA, 0.62, 0.62, FOUND, 12.0, FRONT, 8)
                for y in (FLOOR, 6.6, 11.6):
                    prism(MA, 0.86, 0.86, y, y + 0.55, LIGHT, 8)
                prism(MA, 0.5, 0.5, 12.0, C1, FRONT, 6)
                statue(0, 0.75, 12.3, 2.3)
                pinnacle(MA, 0, 0.35, C1 + 0.5, 0.42, 3.6, LIGHT)
        cornice(MA, -11.0, 11.0, C1, 0.75, 0.65, LIGHT, F)
        deck(MA, [(-11, -0.8), (11, -0.8), (11, F + 0.6), (-11, F + 0.6)], C1 + 0.75, LIGHT)
        for i in range(26):
            u = -10.7 + i * 0.856
            bx(MA, u - 0.16, u + 0.16, C1 - 0.45, C1, F, F + 0.35, SHADE, "xXyZ")
        # the round window in its frame of busts
        w = 0.5
        rect(MA, -5.7, 5.7, C1, C2, FRONT, w)
        for a, c, e in ((5.5, LIGHT, 0.06), (5.2, PINK, 0.1), (4.35, FRONT, 0.14)):
            rect(MA, -a, a, 24.6 - a, 24.6 + a, c, w + e)
        for i in range(7):
            for q in (-1, 1):
                t = -4.78 + i * 1.593
                for x, y in ((t, 24.6 + q * 4.78), (q * 4.78, 24.6 + t)):
                    disc(MA, x, y, 0.36, LIGHT, w + 0.26, 8)
                    ring(MA, x, y, 0.36, 0.52, DARKB, w + 0.16, 8)
        disc("glass", 0, 24.6, 3.3, (0.24, 0.33, 0.37), w + 0.2, 32)
        for k in range(3):
            ring(MA, 0, 24.6, 3.3 + 0.32 * k, 3.3 + 0.32 * (k + 1), LIGHT if k % 2 == 0 else FRONT, w + 0.3 + 0.12 * k, 32)
        for t in (-1.95, -0.65, 0.65, 1.95):
            h = math.sqrt(3.3 ** 2 - t * t)
            rect("hierro", t - 0.05, t + 0.05, 24.6 - h, 24.6 + h, IRON, w + 0.23)
            rect("hierro", -h, h, 24.6 + t - 0.05, 24.6 + t + 0.05, IRON, w + 0.24)
        for i in range(9):
            statue(-4.6 + i * 1.15, 1.35, C1 + 0.75, 1.5)
        # the central gable with its mosaic
        cornice(MA, -5.9, 5.9, C2, 0.8, 0.6, LIGHT, w)
        slab(MA, [(-5.9, C2 + 0.8), (5.9, C2 + 0.8), (0, 39.4)], w - 1.0, w + 0.1, FRONT)
        flat("gilt", [(-4.5, C2 + 1.35), (4.5, C2 + 1.35), (0, 37.6)], GOLD, w + 0.16)
        for (x, y, a, b, c) in ((-0.55, 32.3, 0.6, 1.5, (0.30, 0.36, 0.50)), (0.6, 32.4, 0.6, 1.5, (0.58, 0.27, 0.24)), (0.0, 34.6, 0.5, 0.8, (0.42, 0.34, 0.42)),
                                (-2.4, 31.9, 0.7, 0.8, (0.46, 0.30, 0.27)), (2.4, 31.9, 0.7, 0.8, (0.33, 0.38, 0.42))):
            flat("plaster", [(x + a * math.cos(t), y + b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)[:-1]], c, w + 0.2)
        for q in (-1, 1):
            crest((q * 6.1, C2 + 0.6), (0, 39.6), w + 0.1, 11)
        statue(0, w - 0.3, 39.6, 2.6)
        for q in (-1, 1):
            add("bronce", [(q * 0.15, 41.2, w - 0.35), (q * 1.1, 42.3, w - 0.5), (q * 0.9, 41.0, w - 0.5)], BRONZE, (0, 0, 1))
        for q in (-1, 1):
            u = q * 6.45                                   # the inner towers
            bx(MA, u - 0.85, u + 0.85, C1, 33.0, -0.9, w + 0.7, FRONT, "xXzZ")
            for y in (21.4, 24.8, 28.4, 32.5):
                for k in range(4):
                    with at(k * 90, u, (w + 0.7 - 0.9) / 2):
                        cornice(MA, -0.85, 0.85, y, 0.35, 0.2, LIGHT, 0.85 if k % 2 else 0.8, True)
            for y in (19.2, 22.2, 25.6, 29.2):
                n = op(u, 0.7, y, y + 2.0, 0.55)
                flat(MA, shape(n, 0, 3), PINK if y < 25 else SHADE, w + 0.73)
                band(MA, n, 0.14, LIGHT, w + 0.82, True, n=3)
            statue(u, w + 1.0, 19.0, 1.7)
            tower_top(u, -0.1, 33.0, 0.95, 38.6)
            # the gallery and the small gable
            a, b = sorted((q * 7.3, q * 11.0))
            m, n = (a + b) / 2, 4
            g = (b - a) / n
            rect(MA, a, b, C1, 25.0, FRONT, -0.6)
            rect(MA, a, b, 19.9, 24.2, DARK, -0.55)
            al = [op(a + (i + 0.5) * g, g - 0.2, 20.2, 23.6, g * 0.55) for i in range(n)]
            wall(MA, a, b, 23.0, 25.0, FRONT, w - 0.1, [], n=2)
            for i, o in enumerate(al):
                flat(MA, shape(op(o[0], o[1], 22.4, 23.7, g * 0.6), 0, 3), DARK, w - 0.06)
                band(MA, op(o[0], o[1] - 0.05, 22.9, 23.75, g * 0.6), 0.1, LIGHT, w, n=3)
            for i in range(n + 1):
                twisted(a + i * g if 0 < i < n else a + i * g + (0.15 if i == 0 else -0.15), w - 0.35, 19.9, 23.1, 0.11)
            bx(MA, a, b, C1 + 0.7, 19.9, -0.6, w, FRONT, "YZ")
            cornice(MA, a, b, 24.6, 0.5, 0.35, LIGHT, w - 0.1)
            slab(MA, [(a, 25.1), (b, 25.1), (m, 29.4)], w - 0.9, w, FRONT)
            flat("gilt", [(a + 0.55, 25.5), (b - 0.55, 25.5), (m, 28.5)], GOLD, w + 0.05)
            for x, c in ((-0.45, (0.33, 0.38, 0.48)), (0.45, (0.52, 0.30, 0.26))):
                flat("plaster", [(m + x + 0.38 * math.cos(t), 26.3 + 0.75 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)[:-1]], c, w + 0.09)
            for x in (a, b):
                crest((x, 25.1), (m, 29.5), w, 6)
            statue(m, w - 0.4, 29.6, 1.6)
            for x in (m - 1.0, m + 1.0):
                statue(x, 1.0, C1 + 0.75, 1.7)
            # the corner towers
            u = q * 12.45
            bx(MA, u - 1.42, u + 1.42, FOUND, 26.0, -1.6, F - 0.1, FRONT, "xXzZY")
            zc, hz = (F - 1.7) / 2, (F + 1.5) / 2
            for k in range(4):
                road = k % 2 == 0
                h, d = (1.42, hz) if road else (hz, 1.42)
                with at(k * 90, u, zc):
                    stripes(-h, h, FOUND, 11.8, (), 1.6, 0.27, d)
                    for y in (11.8, C1, 25.5):
                        cornice(MA, -h, h, y, 0.55, 0.35, LIGHT, d, True)
                    if k == 2:
                        continue
                    for y0, y1 in ((13.0, 17.0), (19.6, 24.4)):
                        o = op(0, 1.15, y0, y1, 0.9)
                        flat(MA, shape(o, 0, 3), DARK if y0 > 18 else PINK, d + 0.03)
                        band(MA, o, 0.2, LIGHT, d + 0.16, True, n=3)
                        for e in (-1, 1):
                            bar(MA, (e * 0.95, y1 - 0.5), (0, y1 + 1.0), 0.2, LIGHT, d + 0.2)
                            twisted(e * 0.98, d + 0.12, y0, y1 - 0.5, 0.1)
                    statue(0, d + 0.55, 12.35, 2.2)
                    statue(-0.7 if k == 0 else 0.7, d + 0.3, 18.55, 1.9)
            tower_top(u, zc, 26.0, 1.45, 32.8, 1.15)
    # the outer flanks of the front, up to the aisle walls, and its back
    with at(180, XC, ZF - 0.5):
        flat(MA, [(-NW - 0.4, 25.0), (NW + 0.4, 25.0), (NW + 0.4, C2), (0, 39.0), (-NW - 0.4, C2)], WHITE, 0.0)


def platform():
    n, h, d = 9, FLOOR / 9, 0.42
    for k in range(n):
        e, y = k * d, (k + 1) * h
        P = [(-20.5 + e, 48.4), (-20.5 + e, 62.4 - e), (26.4 - e, 61.2 - e), (26.4 - e, 17.0), (13.0, 17.0), (13.0, 48.4)]
        c = SAGRATO if k % 2 else np.array(SAGRATO) * 0.93
        for a, b in zip(P[:3], P[1:4]):
            with side(a, b):
                L = math.dist(a, b)
                rect("stone", -L / 2, L / 2, y - h if k else FOUND, y, c)
        Q = [(x + s * d, z) for (x, z), s in zip(P, (1, 1, -1, -1, 0, 0))]
        if k < n - 1:
            I = [(-20.5 + e + d, 48.4), (-20.5 + e + d, 62.4 - e - d), (26.4 - e - d, 61.2 - e - d), (26.4 - e - d, 17.0)]
            for i in range(3):
                up("stone", [(P[i][0], y, P[i][1]), (P[i + 1][0], y, P[i + 1][1]), (I[i + 1][0], y, I[i + 1][1]), (I[i][0], y, I[i][1])], c)
        else:
            deck("stone", P, y, SAGRATO)
    lat(MA, [(0.6, FLOOR), (0.6, FLOOR + 0.5), (0.34, FLOOR + 0.7), (0.3, FLOOR + 5.4), (0.55, FLOOR + 6.0)], LIGHT, 8, -16.0, 53.0)
    bx("bronce", -16.7, -15.3, FLOOR + 6.3, FLOOR + 6.9, 52.8, 53.2, BRONZE)


# ── Dome and campanile ───────────────────────────────────────────────────────
def dome():
    R1, R2 = 11.6, 10.9
    for y0, y1, R, g0, g1 in ((AISLE_H, 33.0, R1, 27.2, 31.9), (34.6, 38.8, R2, 35.2, 38.1)):
        ap = R * math.cos(math.pi / 12)
        h = R * math.sin(math.pi / 12)
        for k in range(12):
            with at(k * 30):
                rect(MA, -h - 0.02, h + 0.02, y0, y1, WHITE, ap)
                rect(BR, -h + 0.1, h - 0.1, g0, g1, (0.30, 0.20, 0.17), ap + 0.03)
                n = 4
                g = 2 * h / n
                for i in range(n):
                    u = -h + (i + 0.5) * g
                    band(MA, op(u, g - 0.3, g0, g1, g * (0.55 if R > 11 else 0.42)), 0.15, LIGHT, ap + 0.24, n=3)
                    flat(BR, shape(op(u, g - 0.5, g0, g1 - 0.4, g * 0.5), 0, 3), DARK, ap + 0.06)
                if R > 11:
                    stripes(-h, h, AISLE_H + 2, g0 - 0.4, (), 0.98, 0.46, ap)
                cornice(MA, -h, h, y1 - 0.5, 0.5, 0.5, LIGHT, ap, True)
                cornice(MA, -h, h, g0 - 0.35, 0.35, 0.3, LIGHT, ap, True)
    t = 15
    prism("lead", R1 + 0.5, 10.7, 33.0, 35.0, LEAD_D, 12, turn=t)
    prism("lead", R2 + 0.5, 10.1, 38.8, 40.3, LEAD_D, 12, turn=t)
    th = np.linspace(0, math.acos(2.3 / 10.2), 10)
    P = [(10.2 * math.cos(a), 40.2 + 9.0 * math.sin(a) / math.sin(th[-1])) for a in th]
    lat("lead", P, LEAD, 24)
    for k in range(24):
        a = 2 * math.pi * k / 24
        tx, tz_ = -math.sin(a), math.cos(a)
        for (r0, y0), (r1, y1) in zip(P, P[1:]):
            w = 0.15 if k % 2 == 0 else 0.07
            q = [((r + 0.09) * math.cos(a) + s * w * tx, y + 0.04, (r + 0.09) * math.sin(a) + s * w * tz_) for r, y, s in ((r0, y0, -1), (r0, y0, 1), (r1, y1, 1), (r1, y1, -1))]
            add("lead", q, np.array(LEAD) * (1.12 if k % 2 == 0 else 0.86), (math.cos(a), 0.5, math.sin(a)))
    y = P[-1][1] - 0.2                                     # Bernini's lantern
    prism(MA, 2.8, 2.8, y, y + 0.6, LIGHT, 12)
    for k in range(8):
        with at(k * 45):
            o = op(0, 0.75, y + 0.9, y + 3.1, 0.37)
            wall(MA, -0.85, 0.85, y + 0.6, y + 3.5, WHITE, 1.95, [o], n=4)
            recess(MA, o, 0.3, SHADE, DARK, 1.95, n=4)
        with at(k * 45 + 22.5):
            lat(MA, [(0.26, y + 0.6), (0.2, y + 0.9), (0.18, y + 3.0), (0.3, y + 3.4)], LIGHT, 6, 0, 2.45)
    prism(MA, 2.8, 2.9, y + 3.4, y + 3.9, LIGHT, 16)
    lat("lead", [(2.6, y + 3.9), (2.0, y + 4.6), (1.1, y + 5.3), (0.5, y + 6.3), (0.35, y + 6.9)], LEAD_D, 12)
    lat("gilt", [(0.3, y + 6.8), (0.65, y + 7.4), (0.5, y + 8.0), (0.1, y + 8.2), (0.08, 58.6)], GOLD, 8)
    bx("gilt", -0.5, 0.5, 57.7, 57.85, -0.05, 0.05, GOLD)


CX, CZ, CHX, CHZ = 15.25, 10.9, 4.35, 4.6


def campanile():
    base = [(9.4, 5.0), (21.0, 4.8), (21.2, 17.0), (9.5, 17.2)]
    for a, b, L in sides(base):                            # the block among the roofs, with the door on the flank
        with side(a, b):
            face = min(a[0], b[0]) > 20
            south = face or min(a[1], b[1]) > 16
            al = [pointed(0, 2.1, 10.6, 18.4)] if south else []
            if face:
                al.append(op(0, 2.0, FLOOR, 6.4, 0))
            wall(MA, -L / 2, L / 2, FOUND, AISLE_H + 0.3, WHITE, 0.0, al, n=3)
            stripes(-L / 2, L / 2, FOUND, AISLE_H - 0.8, al, 1.6, 0.27)
            for o in al:
                if o[4]:
                    gothic(o)
                else:
                    recess("madera", o, 0.4, LIGHT, BRONZE)
                    band(MA, o, 0.35, LIGHT, 0.15)
                    ring(MA, 0, 7.6, 0.6, 0.9, LIGHT, 0.12, 12)
            cornice(MA, -L / 2, L / 2, 9.6, 0.35, 0.22, LIGHT)
            cornice(MA, -L / 2, L / 2, AISLE_H - 0.3, 0.6, 0.45, LIGHT)
    hip(TE, base, AISLE_H + 0.3, 2.0, TILE)
    Y = [24.0 + 7 * k for k in range(7)]
    for k in range(4):
        h, d = (CHX, CHZ) if k % 2 == 0 else (CHZ, CHX)
        with at(k * 90, CX, CZ):
            al = []
            for i in range(6):                             # one light in the first order, six in the last
                n = i + 1
                w = min(1.15 + 0.92 * (n - 1), 2 * h - 2.6)
                al.append(op(0, w, Y[i] + 1.7, Y[i] + 5.2, 0.35))
            wall(MA, -h, h, AISLE_H, 67.2, WHITE, d, al, n=2)
            stripes(-h, h, AISLE_H, 66.2, al, 1.08, 0.52, d, 0.12)
            for i, o in enumerate(al):
                n, w = i + 1, o[1]
                recess(MA, o, 1.1, SHADE, DARK, d, 1.0, n=2)
                g = w / n
                for j in range(1, n):
                    x = -w / 2 + j * g
                    lat(MA, [(0.18, o[2]), (0.1, o[2] + 0.25), (0.1, o[3] - 1.0), (0.2, o[3] - 0.7)], LIGHT, 5, x, d - 0.4)
                for j in range(n):
                    x = -w / 2 + (j + 0.5) * g
                    r = g * 0.42
                    arc = [(x - r * math.cos(t), o[3] - 0.7 + min(r, 0.6) * math.sin(t)) for t in np.linspace(0, math.pi, 7)]
                    strip(MA, arc, [(a, o[3] + 0.02) for a, _ in arc], LIGHT, d - 0.22)
                bx(MA, -w / 2 - 0.2, w / 2 + 0.2, o[2] - 0.25, o[2], d, d + 0.18, LIGHT, "xXyYZ")
                y = Y[i + 1] - 0.55                        # the corbelled string over each order
                cornice(MA, -h, h, y, 0.35, 0.22, LIGHT, d, True)
                for j in range(12):
                    u = -h + (j + 0.5) * 2 * h / 12
                    rect(MA, u - 0.17, u + 0.17, y - 0.42, y, DARK, d + 0.05)
            cornice(MA, -h, h, 66.6, 0.7, 0.4, LIGHT, d, True)
    deck(MA, [(CX - CHX, CZ - CHZ), (CX + CHX, CZ - CHZ), (CX + CHX, CZ + CHZ), (CX - CHX, CZ + CHZ)], 67.2, SHADE)
    prism(MA, 3.7, 3.7, 67.2, 68.0, WHITE, 8, CX, CZ, turn=22.5)
    R = [(3.9, 68.0), (2.95, 70.2), (1.95, 72.6), (0.95, 74.8), (0.3, 75.9)]
    for i, ((r0, y0), (r1, y1)) in enumerate(zip(R, R[1:])):
        prism(MA, r0, r1, y0, y1, WHITE if i % 2 == 0 else SHADE, 8, CX, CZ, turn=22.5)
    lat(MA, [(0.45, 75.8), (0.55, 76.2), (0.15, 76.5), (0.0, 77.4)], LIGHT, 8, CX, CZ)
    bx("hierro", CX - 0.05, CX + 0.05, 77.2, 81.6, CZ - 0.05, CZ + 0.05, IRON)
    bx("hierro", CX - 0.7, CX + 0.7, 80.2, 80.32, CZ - 0.05, CZ + 0.05, IRON)
    for a in (-1, 1):
        for b in (-1, 1):
            x, z = CX + a * (CHX - 0.6), CZ + b * (CHZ - 0.6)
            for i in range(3):
                prism(MA, 0.78, 0.78, 67.2 + i * 0.75, 67.2 + (i + 1) * 0.75, WHITE if i % 2 == 0 else DARKB, 4, x, z, turn=0)
            prism(MA, 0.95, 0.95, 69.45, 69.7, LIGHT, 4, x, z)
            prism(MA, 0.8, 0.06, 69.7, 74.0, WHITE, 4, x, z)


# ── The Baptistery front ─────────────────────────────────────────────────────
def baptistery():
    xl, xr = XC - 14.25, 14.45
    with side((xr, Z_CH - 1.4), (xl, Z_CH - 0.8)):
        h = (xr - xl) / 2
        bays = ((-9.4, 4.6), (0.0, 5.6), (9.4, 4.6))
        A = [op(u, w, PSG, PSG + 9.6 + w / 2 - 0.4, w / 2) for u, w in bays]
        B = [op(u, 2.6, PSG + 22.6, PSG + 28.0, 2.0) for u, _ in bays]
        for u0, u1, al in ((-h, -4.7, (A[0], B[0])), (-4.7, 4.7, (A[1], B[1])), (4.7, h, (A[2], B[2]))):
            wall(MA, u0, u1, FOUND_E, BAP_TOP, WHITE, 0.0, al, n=6)
            stripes(u0, u1, PSG, PSG + 18.2, al[:1], 1.5, 0.26, m=1.2)
            stripes(u0, u1, PSG + 22.2, BAP_TOP - 0.8, al[1:], 1.5, 0.26, m=0.7)
        for (u, w), o in zip(bays, A):
            q = o
            for k in range(4):
                nx = op(u, q[1] - 0.6, PSG, q[3] - 0.3, (q[1] - 0.6) / 2)
                recess(MA, q, 0.3, PINK if k % 2 else LIGHT, WHITE, -0.3 * k, 1.0, False, n=6)
                P, Q = shape(q, 0, 6), shape(nx, 0, 6)
                strip(MA, P[1:] + P[:1], Q[1:] + Q[:1], LIGHT if k % 2 else PINK, -0.3 * (k + 1))
                q = nx
            flat(MA, shape(q, 0, 6), WHITE, -1.18)
            rect("madera", u - q[1] / 2 + 0.25, u + q[1] / 2 - 0.25, PSG, PSG + 6.6, WOOD, -1.12)
            bx(MA, u - q[1] / 2, u + q[1] / 2, PSG + 6.6, PSG + 7.2, -1.2, -0.95, LIGHT, "yYZ")
            band(MA, o, 0.4, LIGHT, 0.2, n=6)
            y, t = o[3] - w * 0.16, o[3] + 4.6
            for e in (-1, 1):
                crest((u + e * (w / 2 + 0.8), y), (u, t), 0.1, 6)
            ring(MA, u, o[3] + 1.9, 0.55, 0.85, PINK, 0.15, 12)
        for u in (-h + 1.0, -4.75, 4.75, h - 1.0):         # the four great pilasters
            bx(MA, u - 1.0, u + 1.0, FOUND_E, BAP_TOP + 0.6, 0, 1.4, WHITE, "xXZY")
            with at(0, u, 0):
                stripes(-1.0, 1.0, PSG, BAP_TOP, (), 1.5, 0.26, 1.4)
                for y in (PSG + 9.0, PSG + 18.6, BAP_TOP - 0.1):
                    cornice(MA, -1.0, 1.0, y, 0.6, 0.25, LIGHT, 1.4, True)
        for y in (PSG + 18.4, PSG + 21.4, BAP_TOP - 0.6):
            cornice(MA, -h, h, y, 0.6, 0.45, LIGHT)
        n = 18
        for i in range(n):                                 # the hanging gallery of small gables
            u = -h + (i + 0.5) * 2 * h / n
            o = op(u, 0.95, PSG + 19.1, PSG + 20.6, 0.6)
            flat(MA, shape(o, 0, 2), SHADE, 0.03)
            for e in (-1, 1):
                bar(MA, (u + e * 0.72, PSG + 20.0), (u, PSG + 21.4), 0.16, LIGHT, 0.12)
        for i, o in enumerate(B):
            if i == 1:
                recess(MA, o, 0.35, LIGHT, SHADE, n=6)
            else:
                window(MA, o, 0.6, LIGHT, GLASS, 2, 0.15, 0.3, n=6)
            band(MA, o, 0.4, LIGHT, 0.12, True, n=6)
            for e in (-1, 1):
                crest((o[0] + e * 2.1, o[3] - 1.6), (o[0], o[3] + 1.6), 0.08, 5)
    deck(MA, [(xl, Z_CH - 0.8), (xr, Z_CH - 1.4), (xr, Z_CH), (xl, Z_CH)], BAP_TOP, SHADE)
    for x, s in ((xl, -1), (xr, 1)):
        with at(90 * s, x, Z_CH - 0.4):
            rect(MA, -0.9, 0.9, FOUND_E, BAP_TOP, WHITE)


# ── The Duomo Nuovo ──────────────────────────────────────────────────────────
MF0, MF1 = (28.6, -4.8), (85.4, -8.2)
BACK = ((28.6, -14.2), (84.8, -16.9))


def arcade(xs, W0, top, R0, wins, mat_wall, c):
    """Striped piers and great round arches walled up; the local origin is on the wall."""
    for u in xs:
        bx(MA, u - 1.05, u + 1.05, FOUND, top, 0, 1.0, WHITE, "xXZY")
        with at(0, u, 0):
            stripes(-1.05, 1.05, 0.0, 13.2, (), 1.5, 0.3, 1.0)
            cornice(MA, -1.05, 1.05, 13.4, 0.8, 0.3, LIGHT, 1.0, True)
    for a, b in zip(xs, xs[1:]):
        m, r = (a + b) / 2, (b - a) / 2 - 1.0
        if r < 3:
            continue
        k = min(1.0, (top - 1.0 - 14.2) / (r + 0.9))
        P = lambda q: [(m - q * math.cos(t), 14.2 + q * k * math.sin(t)) for t in np.linspace(0, math.pi, 15)]  # noqa: E731,B023
        for i in range(3):
            strip(MA, P(r + 0.3 * i), P(r + 0.3 * (i + 1)), LIGHT if i % 2 == 0 else DARKB, 0.55 - 0.12 * i)
        arcd = P(r)
        for p, q in zip(arcd, arcd[1:]):
            add(MA, [(p[0], p[1], 0), (q[0], q[1], 0), (q[0], q[1], 0.55), (p[0], p[1], 0.55)], SHADE, (m - p[0], 14.2 - p[1], 0))
        for y0, y1 in wins:
            for u in (m - r * 0.55, m, m + r * 0.55):
                rect("glass", u - 0.55, u + 0.55, y0, y1, DARK, 0.05)
                band(mat_wall, op(u, 1.1, y0, y1, 0), 0.16, np.array(c) * 1.15, 0.12, True)


def museo():
    L = math.dist(MF0, MF1)
    with side(MF0, MF1):
        rect(BR, -L / 2, L / 2, FOUND, 18.6, BRICK)
        S = lambda x: (x - MF0[0]) * L / (MF1[0] - MF0[0]) - L / 2  # noqa: E731
        arcade([S(x) for x in (29.7, 39.3, 51.3, 63.1, 75.8, 81.0)], 0, 18.2, 0, ((3.0, 5.0), (7.5, 9.5), (11.5, 13.5)), BR, BRICK)
        cornice(MA, -L / 2, L / 2, 18.0, 0.6, 0.9, LIGHT)
    for a, b in ((MF1, BACK[1]), (BACK[1], BACK[0]), (BACK[0], MF0)):
        l = math.dist(a, b)
        with side(a, b):
            rect(BR, -l / 2, l / 2, FOUND_E + 4, 18.6, BRICK)
            n = int(l / 5)
            for i in range(n):
                for y in (4.0, 9.0, 13.5):
                    u = (i - (n - 1) / 2) * 5
                    rect("glass", u - 0.5, u + 0.5, y, y + 1.8, DARK, 0.05)
            cornice(BR, -l / 2, l / 2, 18.1, 0.5, 0.35, BRICK_D)
    hip(TE, [(28.2, -3.6), (85.6, -7.0), (85.2, -17.4), (28.2, -14.7)], 18.6, 2.5, TILE, (0.0, 0.0))
    # the left side: the piers and arches in the wall of the Palazzo Reale
    with side((81.4, 16.0), (51.3, 16.2)):
        rect("plaster", -15.05, 15.05, FOUND, 18.6, OCHRE)
        arcade([-14.0, -5.0, 2.0, 14.0], 0, 17.0, 0, ((2.5, 4.7), (6.5, 8.7), (10.5, 12.7)), "plaster", OCHRE)
    for a, b in (((51.3, 16.2), (51.3, 21.0)), ((51.3, 21.0), (81.4, 21.0)), ((81.4, 21.0), (81.4, 16.0))):
        l = math.dist(a, b)
        with side(a, b):
            rect("plaster", -l / 2, l / 2, FOUND, 18.6, OCHRE)
    hip(TE, [(51.0, 21.4), (81.6, 21.4), (81.6, 15.0), (51.0, 15.0)], 18.6, 1.4, TILE, (0.0, 0.0))
    bx(MA, 38.1, 40.5, -1.0, 0.8, 13.8, 16.2, SHADE)


def facciatone():
    x0, x1, zl, zr, T = 81.6, 85.6, -3.3, 16.3, 36.0
    zm, h = (zl + zr) / 2, (zr - zl) / 2
    G = op(0, 4.2, 17.2, 33.4, 1.6)
    with at(-90, x0, zm):                                  # the inner face, dressed in marble under its great arch
        wall(BR, -h, h, 24.0, T, BRICK, 0.0, [op(0, 4.2, 24.0, 33.4, 1.6)], n=5)
        wall(MA, -h, h, FOUND, 24.0, WHITE, 0.0, [op(0, 4.2, 17.2, 24.0, 0)], n=1)
        stripes(-h, h, 0.0, 23.6, [op(0, 4.2, 17.2, 24.0, 0), op(0, 6.4, 0, 13.4, 0)], 1.5, 0.3)
        rect(MA, -3.2, 3.2, 0, 13.4, LIGHT, 0.05)
        cornice(MA, -h, h, 23.7, 0.5, 0.35, LIGHT)
        for i in range(3):
            P = [[(-q * math.cos(t), 24.0 + q * math.sin(t)) for t in np.linspace(0, math.pi, 17)] for q in (8.0 + 0.35 * i, 8.35 + 0.35 * i)]
            strip(MA, *P, LIGHT if i % 2 == 0 else DARKB, 0.3 - 0.08 * i)
        for e in (-1, 1):                                  # white fields of the lunette on both sides of the window
            xs = np.linspace(2.5, 8.0, 8)
            strip(MA, [(e * x, 24.2) for x in xs], [(e * x, 24.0 + math.sqrt(max(0, 64 - x * x))) for x in xs], WHITE, 0.05)
        band(MA, G, 0.45, LIGHT, 0.25, True, n=5)
        for u in (-0.7, 0.7):
            lat(MA, [(0.28, 17.2), (0.16, 17.6), (0.16, 22.4), (0.3, 22.9)], LIGHT, 6, u, -1.0)
        bx(MA, -2.1, 2.1, 23.2, 24.2, -1.6, 0.3, LIGHT, "yYZz")
        cornice(BR, -h, h, T - 0.5, 0.5, 0.3, BRICK_D, 0.0, True)
    with at(90, x1, zm):                                   # the outer face, bare brick
        wall(BR, -h, h, FOUND, T, BRICK, 0.0, [G], n=5)
        cornice(BR, -h, h, 17.0, 0.5, 0.3, BRICK_D)
        for q in (-1, 1):
            bx(BR, q * (h - 1.2) - 1.2, q * (h - 1.2) + 1.2, FOUND, 30.0, 0, 1.0, BRICK, "xXZY")
        P = shape(G, 0, 5)                                 # the thickness of the great window
        d = x1 - x0
        for a, b in zip(P, P[1:] + P[:1]):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            add(BR, [(a[0], a[1], 0), (b[0], b[1], 0), (b[0], b[1], -d), (a[0], a[1], -d)], BRICK_D, (-m[0], 25 - m[1], 0))
    for a, b in (((x1, zl), (x0, zl)), ((x0, zr), (x1, zr))):
        with side(a, b):
            rect(BR, -2, 2, FOUND, T, BRICK)
    deck(BR, [(x0, zl), (x1, zl), (x1, zr), (x0, zr)], T, BRICK_D)
    # the bay of the aisle on the left, lower, with its open pointed arch
    y0, y1, a0, a1 = zr, 27.0, x0 + 0.4, x1 - 0.4
    O = op(0, 5.0, 13.0, 21.4, 4.0)
    m, k = (y0 + y1) / 2, (y1 - y0) / 2
    for ang, x in ((-90, a0), (90, a1)):
        with at(ang, x, m):
            wall(MA if ang < 0 else BR, -k, k, FOUND, 24.0, WHITE if ang < 0 else BRICK, 0.0, [O], n=5)
            if ang < 0:
                stripes(-k, k, 0, 23.4, [O], 1.5, 0.3, m=0.6)
                P = shape(O, 0, 5)
                for a, b in zip(P, P[1:] + P[:1]):
                    c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                    add(MA, [(a[0], a[1], 0), (b[0], b[1], 0), (b[0], b[1], a0 - a1), (a[0], a[1], a0 - a1)], SHADE, (-c[0], 17 - c[1], 0))
            band(MA, O, 0.45, LIGHT, 0.15, True, n=5)
    with side((a0, y1), (a1, y1)):
        rect(BR, (a0 - a1) / 2, (a1 - a0) / 2, FOUND, 24.0, BRICK)
    deck(BR, [(a0, y0), (a1, y0), (a1, y1), (a0, y1)], 24.0, BRICK_D)
    for x in (x0 + 0.3, x1 - 0.3):                         # the railing of the panoramic walk
        bx("hierro", x - 0.03, x + 0.03, T + 1.05, T + 1.12, zl + 0.3, zr - 0.3, IRON)
        for z in np.linspace(zl + 0.3, zr - 0.3, 14):
            bx("hierro", x - 0.03, x + 0.03, T, T + 1.1, z - 0.03, z + 0.03, IRON)


# ── The squares ──────────────────────────────────────────────────────────────
OSM = json.loads(r"""{
"piazza":[[-28.0,40.7],[-16.2,38.7],[-16.1,62.3],[26.1,61.1],[26.7,26.9],[30.4,26.8],[30.2,17.7],[30.2,15.8],[43.3,15.4],[51.3,16.6],[52.8,42.9],[54.2,70.3],[52.3,75.8],[52.1,77.2],[51.2,77.0],[49.9,81.5],[49.3,84.6],[50.4,84.7],[49.3,89.5],[39.3,89.8],[36.9,90.0],[7.7,90.9],[1.7,90.0],[-3.9,89.3],[-10.2,88.1],[-22.1,85.1],[-21.7,81.0],[-22.8,76.5]],
"pjdq":[[51.3,16.6],[53.1,16.5],[53.1,17.4],[63.9,17.5],[63.5,16.0],[65.3,15.9],[65.4,16.9],[75.4,16.6],[75.5,15.7],[77.1,15.6],[77.2,16.5],[81.2,16.3],[81.0,13.2],[81.0,1.1],[80.7,1.1],[80.5,-3.0],[32.8,-0.9],[30.0,-0.7],[30.2,15.8],[43.3,15.4]],
"psg":[[-26.0,-46.0],[-31.6,-47.9],[-29.3,-49.0],[-24.8,-51.2],[-17.7,-55.0],[-11.9,-58.6],[-5.4,-63.8],[-1.3,-67.6],[2.2,-70.9],[4.2,-72.7],[6.8,-68.6],[18.0,-42.4],[14.4,-42.3],[-14.5,-41.2],[-11.3,-36.1],[-17.8,-36.1],[-20.2,-38.7],[-19.9,-39.8],[-21.4,-41.7]],
"scal":[[12.5,-50.2],[20.0,-31.6],[21.1,-29.4],[22.6,-27.2],[25.4,-24.2]]
}""")



def squares():
    parts = []
    parts.append(extrude([tuple(p) for p in OSM["piazza"]], -8.0, 0.02, PAVE, top_c=PAVE))
    parts.append(extrude([tuple(p) for p in OSM["pjdq"]], -8.0, 0.04, PAVE, top_c=PAVE))
    parts.append(extrude([tuple(p) for p in OSM["psg"]], PSG - 6.0, PSG + 0.02, PAVE_B, top_c=PAVE_B))
    # ground between the Duomo Nuovo and the choir, at the top of the Scalinata
    parts.append(extrude([(14.6, -26.3), (20.7, -26.6), (26.0, -24.6), (30.2, -24.0), (30.2, -0.7), (26.6, -0.7), (26.6, -20.2), (20.8, -20.2)],
                         -3.0, 0.03, PAVE, top_c=PAVE))
    # the Scalinata di Piazza San Giovanni: 50 steps from Piazza San Giovanni up to the Duomo Nuovo
    P = np.array(OSM["scal"])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    Ltot = float(seg.sum())
    n = 50
    sb = []
    for k in range(n):
        u = (k + 0.5) / n * Ltot
        i = int(np.searchsorted(np.cumsum(seg), u))
        i = min(i, len(seg) - 1)
        u0 = float(np.cumsum(seg)[i] - seg[i])
        p = P[i] + (P[i + 1] - P[i]) * (u - u0) / seg[i]
        d = (P[i + 1] - P[i]) / seg[i]
        y = PSG + (k + 1) * (-PSG) / n
        st = box(5.0, y - PSG + 2.0, Ltot / n + 0.05, SAGRATO if k % 2 else WHITE_SH).R(0, math.atan2(d[0], d[1]), 0).T(p[0], PSG - 2.0, p[1])
        sb.append(st)
    parts.append(merge(sb))
    # brick retaining walls along the Scalinata (OSM 397077635, 397077636)
    for a, c in (((19.0, -34.0), (25.0, -25.8)), ((29.8, -37.4), (30.2, -24.0))):
        d = np.array(c) - np.array(a)
        L = float(np.linalg.norm(d))
        parts.append(box(0.6, 4.5 - PSG, L, BRICK).R(0, math.atan2(d[0], d[1]), 0).T((a[0] + c[0]) / 2, PSG - 1.0, (a[1] + c[1]) / 2))
    return parts


def main():
    for f in (nave, transept, choir, front, platform, dome, campanile, baptistery, museo, facciatone):
        f()
    mesh("stone", merge(squares()))
    save("Q282554", freq=0.08)


if __name__ == "__main__":
    main()
