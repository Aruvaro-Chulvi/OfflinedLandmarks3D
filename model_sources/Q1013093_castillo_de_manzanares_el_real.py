"""
Castillo nuevo de Manzanares el Real (Q1013093), the castle of the Mendoza, Manzanares el Real (Madrid) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: begun in 1475 for Diego Hurtado de Mendoza, first Duke of the Infantado, on the site of a
Romanesque-Mudéjar church whose apse it kept; the Isabelline Gothic upper works (the southern gallery, the
pearl-studded "caballeros" on the towers) are by Juan Guas (died 1496). Granite. Restored 1965–1975.
Public domain.

What is modelled:
- The square main body (≈32 × 34 m) around its small porticoed courtyard, with flat roof terraces; the
  corbelled machicolation band and the crenellated parapet all round; the three round corner towers (west,
  north and south corners) each with its band of machicolation, crenellated parapet and a narrower round
  "caballero" studded with granite balls, its decorated frieze and merlons; the square keep (Torre del Homenaje)
  at the east-south corner, with its arcaded gallery and its octagonal ball-studded caballero; the southern
  gallery of Juan Guas (an arcaded loggia on top of the south front, under a tile roof); hanging matacanes in
  the middle of the fronts; small windows; the castle door on the west front.
- The eastern body: the thick walls of the ruined upper floors over the chapel (the old church, roofed here
  with a flat cover at the level of its vaults) and the old Romanesque-Mudéjar apse as a round tower.
- The barrier (barrera): the low crenellated outer wall with round bastions concentric with the towers and a
  bulge round the apse, its gate on the west side between two small round turrets with corbelled crowns; the
  liza (the level ground between barrier and castle) as a paved/earth floor; outside, the barrier stands on a
  short earth bank (terraplén) that falls with the knoll.
- Not modelled: interiors, the courtyard arcades in detail, coats of arms, the tracery itself (the openings are
  plain dark arches), the gardens around.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 1266539 (outer way 84686467, courtyard way 84686469), the eastern body way
  84686470 and the barrier way 55261701 (barrier=city_wall) (© OpenStreetMap contributors, ODbL). Round towers
  fitted to the OSM arcs: r ≈ 4.0–4.5 m; barrier bastions r ≈ 9.0 m round the same centres; apse r ≈ 4.8 m.
- Heights: IGN lidar surface (liza 923 m, flat roofs 937–938, corner towers about 944, keep 947 averaged over
  5 m cells, chapel 930–932, ruined walls up to 940) and photographs of the west and south fronts with the 8–9 m
  towers as the scale: machicolation of the curtains 14.6–16.1 m, merlons to 18 m; towers 19.6 m, their
  caballeros 26.4 m; keep 21 m with its gallery, its octagon 28 m. Barrier 5–6 m high outside.
- Ground: the terrain of the game (tools/seat.py); y = 0 is the liza.

Axes (docs/MODEL_SPEC.md): +Y up, the south front (with the gallery of Juan Guas, towards the Santillana
reservoir) faces +Z (heading 156.1°), +X points to 66.1° (the eastern body and the apse). Origin at the
centroid of OSM relation 1266539.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, column, deck, flat, grow, lat, leafy, op, prism, recess, rect, save, sides, side, slab, up, wall  # noqa: E402

rng = np.random.default_rng(1475)
RB, GR = np.array((0.86, 0.79, 0.69)), np.array((0.67, 0.65, 0.61))          # warm rubble, grey dressed granite
PV, TL, DK, BK = np.array((0.80, 0.74, 0.65)), np.array((0.76, 0.62, 0.52)), np.array((0.10, 0.09, 0.09)), np.array((0.78, 0.64, 0.50))
SM = "mamposteria"
# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes ──────────────────
D = json.loads(r"""{"84686467": [[-16.07, 14.46], [-17.0, 14.51], [-18.14, 15.11], [-19.21, 16.45], [-19.61, 18.13], [-19.58, 19.12], [-18.92, 20.47], [-17.6, 21.51], [-16.26, 22.13], [-15.33, 22.29], [-14.18, 22.02], [-13.19, 21.57], [-12.37, 20.77], [-11.9, 20.02], [-11.4, 18.82], [-11.56, 17.51], [4.46, 17.19], [4.69, 19.71], [13.83, 19.61], [13.64, 15.36], [16.49, 15.23], [16.47, 10.44], [16.51, 7.02], [16.25, -6.05], [16.39, -10.09], [16.49, -12.55], [17.96, -12.63], [18.79, -13.08], [19.71, -13.63], [20.46, -15.04], [20.73, -16.29], [20.45, -17.91], [19.81, -18.98], [18.75, -19.99], [17.63, -20.63], [16.17, -21.02], [14.39, -20.89], [12.86, -20.09], [11.96, -18.61], [11.66, -16.89], [-11.78, -16.98], [-11.89, -17.71], [-12.37, -18.72], [-13.78, -19.76], [-15.54, -20.34], [-16.84, -20.23], [-17.78, -19.67], [-18.81, -18.75], [-19.48, -17.37], [-19.62, -15.73], [-19.17, -14.45], [-18.08, -13.03], [-16.84, -12.51], [-15.42, -12.3]], "84686469": [[-8.35, -2.19], [1.62, -2.37], [1.81, 6.82], [-8.16, 6.99]], "55261701": [[-22.74, -22.8], [-24.23, -21.11], [-25.15, -18.99], [-25.49, -16.23], [-25.14, -13.74], [-23.87, -11.23], [-22.49, -9.64], [-20.96, -8.48], [-21.0, -4.84], [-21.05, 0.68], [-21.04, 6.64], [-21.04, 10.04], [-21.72, 10.62], [-23.42, 12.35], [-24.7, 14.96], [-25.2, 18.01], [-24.85, 20.4], [-23.38, 22.98], [-22.28, 24.32], [-20.44, 25.62], [-17.45, 26.69], [-14.59, 26.67], [-11.95, 25.76], [-10.04, 24.32], [-8.33, 22.16], [-4.58, 22.19], [-4.48, 25.46], [20.21, 25.63], [20.3, 14.57], [40.32, 14.74], [40.38, 9.33], [41.57, 8.69], [43.03, 7.52], [43.99, 6.34], [45.03, 4.71], [45.67, 3.11], [46.12, 0.99], [46.22, -0.58], [45.82, -2.73], [45.17, -4.75], [43.96, -6.66], [42.62, -8.01], [41.66, -8.92], [40.54, -9.4], [40.67, -16.53], [24.29, -16.75], [24.11, -18.89], [23.44, -20.64], [21.89, -22.86], [19.21, -24.86], [15.88, -25.77], [12.41, -25.3], [9.49, -23.75], [7.78, -21.78], [-9.49, -22.02], [-10.89, -23.48], [-13.32, -24.88], [-16.08, -25.39], [-18.51, -25.22], [-21.02, -24.34]], "84686470": [[16.39, -10.09], [35.26, -10.37], [35.77, -4.7], [37.38, -4.63], [39.79, -3.99], [41.1, -3.07], [42.21, -1.74], [42.64, 0.34], [42.11, 2.06], [41.01, 3.39], [39.44, 4.42], [37.7, 4.7], [35.79, 4.69], [35.5, 10.58], [16.47, 10.44], [16.51, 7.02], [30.57, 7.01], [30.81, -5.85], [16.25, -6.05]]}""")


def R(i):
    return [tuple(p) for p in D[str(i)]]


TOWERS = {"sw": (-15.5, 18.2, 4.1), "ne": (16.1, -16.6, 4.45), "nw": (-15.7, -16.3, 4.05)}
BODY = [(-15.7, 17.45), (4.5, 17.2), (16.5, 17.2), (16.5, -16.9), (-15.7, -16.9)]
COURT = [(-8.3, 7.0), (1.7, 6.9), (1.7, -2.3), (-8.3, -2.3)]
KEEP = [(4.6, 19.65), (13.7, 19.6), (16.5, 15.3), (16.5, 7.0), (4.6, 7.0)]
KEEP = [(4.6, 19.65), (13.7, 19.65), (13.7, 15.3), (16.5, 15.3), (16.5, 7.0), (4.6, 7.0)]
KC = (9.9, 13.2)
BARRIER = R(55261701)
FOUND = -4.0
WM, WP = 14.6, 17.1                            # curtains: foot of the machicolation, top of the parapet
TM, TP = 15.5, 18.5                            # round towers
CT = 25.2                                      # parapet of the caballeros


# ── Pieces ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def corbels(L, y, d, step=0.62, h=1.45, back=None):
    """A stretch of the corbelled machicolation: two rows of stepped corbels and the little arches they carry."""
    n = max(1, int(round(L / step)))
    g = L / n
    rect(SM, -L / 2, L / 2, y, y + h, (RB if back is None else back) * 0.62, 0.01)
    for i in range(n):
        u = -L / 2 + (i + 0.5) * g
        c = GR * rng.uniform(0.9, 1.08)
        for q0, q1, w1 in ((0.0, 0.30, 0.42), (0.34, 0.62, 0.74)):
            bx("stone", u - g * 0.24, u + g * 0.24, y + q0 * h, y + q1 * h, 0, d * w1, c, "xXZy")
            c = c * 1.05
    # the arches: a band with a notch over each gap
    y0, y1 = y + 0.62 * h, y + h
    for i in range(n):
        a, b = -L / 2 + i * g, -L / 2 + (i + 1) * g
        flat("stone", [(a, y1), (a, y0 + 0.16 * h), (a + g * 0.26, y0), (b - g * 0.26, y0), (b, y0 + 0.16 * h), (b, y1)], GR, d)
    add("stone", [(-L / 2, y0, 0), (L / 2, y0, 0), (L / 2, y0, d), (-L / 2, y0, d)], GR * 0.45, (0, -1, 0))


def merlon(u, w, y, h, th, cap=True, c=RB, mat=SM):
    bx(mat, u - w / 2, u + w / 2, y, y + h, -th, 0, c * rng.uniform(0.93, 1.06), "xXzZ" + ("" if cap else "Y"))
    if cap:                                                     # a weathered stone coping
        g = GR * rng.uniform(0.92, 1.05)
        bx("stone", u - w / 2 - 0.05, u + w / 2 + 0.05, y + h, y + h + 0.12, -th - 0.05, 0.05, g, "xXzZy")
        q = (y + h + 0.12, y + h + 0.42)
        for s, w0 in ((1, 0.05), (-1, -th - 0.05)):
            add("stone", [(u - w / 2 - 0.05, q[0], w0), (u + w / 2 + 0.05, q[0], w0), (u + w / 2 - 0.05, q[1], -th / 2), (u - w / 2 + 0.05, q[1], -th / 2)], g, (0, 1, s))
        for s in (-1, 1):
            add("stone", [(u + s * (w / 2 + 0.05), q[0], 0.05), (u + s * (w / 2 + 0.05), q[0], -th - 0.05), (u + s * (w / 2 - 0.05), q[1], -th / 2)], g, (s, 0.3, 0))


def drum(x, z, r, y0, y1, c=RB, seg=28, mat=SM):
    lat(mat, [(r, y0), (r, y1)], c, seg, x, z)


def crown(x, z, r, y, h, d, yp, mh=1.0, step=0.62, n=None, mw=0.6, deck_y=None, cap=False):
    """The crown of a round tower: corbels, parapet and merlons."""
    n = n or int(round(2 * math.pi * r / step))
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n
        with at(math.degrees(a), x + r * math.sin(a) * math.cos(math.pi / n), z + r * math.cos(a) * math.cos(math.pi / n)):
            corbels(2 * r * math.sin(math.pi / n) * 1.05, y, d, 9, h)
    R1 = r + d
    lat(SM, [(R1, y + h - 0.02), (R1, yp)], RB, 28, x, z)
    lat(SM, [(R1 - 0.6, yp), (R1 - 0.6, y + h)], RB * 0.85, 28, x, z)
    lat("stone", [(R1, yp), (R1 - 0.6, yp)], GR, 28, x, z)
    lat("losas", [(R1 - 0.6, y + h if deck_y is None else deck_y), (0, y + h if deck_y is None else deck_y)], PV * 0.92, 20, x, z)
    m = max(6, int(round(2 * math.pi * R1 / 2.0)))
    for i in range(m):
        a = 2 * math.pi * (i + 0.5) / m
        with at(math.degrees(a), x + R1 * math.sin(a) * 0.992, z + R1 * math.cos(a) * 0.992):
            merlon(0, 2 * math.pi * R1 / m * mw, yp, mh, 0.55, cap)


def stud(u, y, r, c, w=0.0):
    """A granite ball let into the wall."""
    t = [math.pi / 3 * i for i in range(7)]
    a = [(u + r * math.cos(q), y + r * math.sin(q), w) for q in t]
    b = [(u + r * 0.72 * math.cos(q), y + r * 0.72 * math.sin(q), w + r * 0.66) for q in t]
    p = (u, y, w + r * 0.95)
    for i in range(6):
        m = (t[i] + t[i + 1]) / 2
        n = (math.cos(m), math.sin(m), 0.6)
        add("stone", [a[i], a[i + 1], b[i + 1], b[i]], c * (0.92 + 0.12 * math.sin(m)), n)
        add("stone", [b[i], b[i + 1], p], c * (1.0 + 0.08 * math.sin(m)), (n[0] * 0.4, n[1] * 0.4, 1))


def hole(u, w, y, h, f=0.2, bars=True):
    """A small window with its dressed granite surround."""
    rect("stone", u - w / 2 - f, u + w / 2 + f, y - f, y + h + f, GR * rng.uniform(0.95, 1.08), 0.03)
    rect("hierro", u - w / 2, u + w / 2, y, y + h, DK, 0.045)
    if bars:
        rect("hierro", u - 0.02, u + 0.02, y, y + h, DK * 3, 0.055)
        rect("hierro", u - w / 2, u + w / 2, y + h * 0.55, y + h * 0.55 + 0.04, DK * 3, 0.055)


def loop(u, y):
    """A cross-and-orb arrow loop on its grey blocks."""
    for a, b, p, q in ((-0.28, 0.28, -0.75, 0.75), (-0.55, 0.55, 0.1, 0.5)):
        rect("stone", u + a, u + b, y + p, y + q, GR * 1.05, 0.03)
    rect("hierro", u - 0.045, u + 0.045, y - 0.45, y + 0.6, DK, 0.045)
    rect("hierro", u - 0.2, u + 0.2, y + 0.26, y + 0.34, DK, 0.045)
    A.disc("hierro", u, y - 0.5, 0.12, DK, 0.046, 8)


def garita(y, ytop, r=1.35):
    """The little half-round turret hung in the middle of a front, on its cone of mouldings."""
    lat("stone", [(0.12, y - 2.3), (0.3, y - 2.1), (0.34, y - 1.75), (0.62, y - 1.5), (0.66, y - 1.2), (0.95, y - 0.95), (1.0, y - 0.6), (r * 0.94, y - 0.3), (r, y)], GR, 14)
    lat("stone", [(r, y), (r, y + 0.15), (r + 0.14, y + 0.35), (r + 0.14, y + 0.6), (r, y + 0.8)], GR * 1.05, 14)
    lat(SM, [(r, y + 0.8), (r, ytop)], RB, 14)
    lat("stone", [(r + 0.08, ytop - 0.02), (r + 0.08, ytop + 0.14), (0, ytop + 0.14)], GR, 14)


# ── The body ───────────────────────────────────────────────────────────────────────────────────────────────────────
WIN = {"W": [(0, 9.7, 1.1, 1.35), (-10.2, 6.7, 0.9, 1.0), (10.2, 6.9, 0.9, 1.0)], "S": [(-6.2, 8.3, 1.0, 1.4), (3.6, 7.9, 0.9, 1.3)],
       "N": [(-6.0, 9.2, 1.0, 1.3), (1.0, 5.6, 0.8, 1.0), (7.5, 9.2, 1.0, 1.3)], "E": [(3.0, 11.2, 0.9, 1.2)]}


def curtain(a, b, key, gallery=False, h0=FOUND):
    L = math.dist(a, b)
    with side(a, b):
        rect(SM, -L / 2, L / 2, h0, WM, RB, 0)
        for u, y, w, h in WIN.get(key, ()):
            hole(u, w, y, h)
        corbels(L, WM, 0.55)
        yb = WM + 1.45
        if not gallery:
            bx(SM, -L / 2, L / 2, yb, WP, -0.1, 0.55, RB, "zZ")
            up("stone", [(-L / 2, WP, 0.55), (L / 2, WP, 0.55), (L / 2, WP, -0.1), (-L / 2, WP, -0.1)], GR)
            n = int(round(L / 1.95))
            for i in range(n):
                merlon(-L / 2 + (i + 0.5) * L / n, 1.12, WP, 0.95, 0.55, True) if False else None
                with at(0, 0, 0.55):
                    merlon(-L / 2 + (i + 0.5) * L / n, 1.12, WP, 0.95, 0.6)


def loggia(a, b, yb, h=2.45, step=2.05, dep=2.2, ends=(0.0, 0.0)):
    """The gallery of Juan Guas: a parapet storey with cusped openings under a tiled lean-to."""
    L = math.dist(a, b)
    with side(a, b):
        n = max(1, int(round(L / step)))
        g = L / n
        al = [op(-L / 2 + (i + 0.5) * g, g * 0.52, yb + 0.85, yb + 2.1, 0.38) for i in range(n)]
        wall(SM, -L / 2, L / 2, yb, yb + h, RB, 0.55, al, n=3)
        for o in al:
            recess("stone", o, 0.4, GR, DK * 1.6, 0.55, n=3, pmat="hierro")
            band("stone", o, 0.14, GR * 1.08, 0.58, True, n=3)
            for s in (-1, 1):                                    # the cusps of the head
                add("stone", [(o[0] + s * o[1] / 2, o[3] - 0.62, 0.42), (o[0] + s * o[1] * 0.14, o[3] - 0.40, 0.42), (o[0] + s * o[1] / 2, o[3] - 0.1, 0.42)], GR * 1.12, (0, 0, 1))
            A.ring("stone", o[0], o[3] - 0.22, 0.07, 0.17, GR * 1.12, 0.43, 8)
        rect(SM, -L / 2, L / 2, yb, yb + h, RB * 0.9, -0.1)
        bx("stone", -L / 2, L / 2, yb + h, yb + h + 0.2, 0.5, 0.75, GR, "xXZyY")
        e0, e1 = ends
        up("teja", [(-L / 2, yb + h + 0.2, 0.78), (L / 2, yb + h + 0.2, 0.78), (L / 2 - e1, yb + h + 0.95, -dep), (-L / 2 + e0, yb + h + 0.95, -dep)], TL)
        with at(180, 0, -dep):
            rect(SM, -L / 2 + e1, L / 2 - e0, yb, yb + h + 0.95, RB * 0.92, 0)


def body():
    P = BODY
    curtain(P[4], P[0], "W")
    curtain((16.5, -16.9), (-15.7, -16.9), "N")
    curtain((16.5, 7.0), (16.5, -16.9), "E")
    curtain(P[0], (4.6, 17.35), "S", True)
    loggia((-13.2, 17.45), (4.0, 17.3), WM + 1.45)
    with side(P[4], P[0]):
        garita(WM + 0.55, WP + 0.15)
        bx(SM, -0.75, 0.75, WP + 0.1, WP + 1.35, 0.75, 1.35, RB, "xXzZY")
        for o, c, w in ((op(0, 2.5, -0.2, 4.2, 1.25), GR, 0.04),):
            flat("stone", A.shape(o, 0.45, 6), c, w)
            flat("madera", A.shape(o, 0, 6), (0.33, 0.24, 0.16), w + 0.03)
    with side(P[0], (4.6, 17.35)):
        garita(WM + 0.55, WM + 4.1)
        for t in (-50, 0, 50):
            with at(t):
                with at(0, 0, 1.33):
                    o = op(0, 0.6, WM + 2.4, WM + 3.5, 0.25)
                    flat("stone", A.shape(o, 0.12, 3), GR * 1.08, 0.03)
                    flat("hierro", A.shape(o, 0, 3), DK, 0.05)
    with side((16.5, -16.9), (-15.7, -16.9)):
        garita(WM + 0.55, WP + 0.15)
    # wall walk and the tiled slopes down to the courtyard
    I = [(-14.2, 15.6), (14.8, 15.6), (14.8, -15.4), (-14.2, -15.4)]
    deck("losas", [(-15.7, 17.4), (16.5, 17.4), (16.5, -16.9), (-15.7, -16.9)], WM + 0.75, PV, holes=[I])
    ya, yc = WM + 1.2, WM - 0.9
    C = [(-8.75, 7.45), (2.15, 7.35), (2.15, -2.75), (-8.75, -2.75)]
    for i in range(4):
        j = (i + 1) % 4
        up("teja", [(I[i][0], ya, I[i][1]), (I[j][0], ya, I[j][1]), (C[j][0], yc, C[j][1]), (C[i][0], yc, C[i][1])], TL * (1, 0.96, 1.02, 0.98)[i])
    for a, b, L in sides(I):
        with side(a, b):
            rect(SM, -L / 2, L / 2, WM + 0.7, ya, RB, 0)
    # the courtyard: two galleries of pointed segmental arches on octagonal columns
    deck("losas", COURT, 0.15, PV * 0.95)
    for i in range(4):
        a, b = COURT[(i + 1) % 4], COURT[i]                     # seen from inside
        L = math.dist(a, b)
        n = 4
        with side(a, b):
            for y0, y1, yt, sill in ((0.15, 5.2, 4.3, 0.15), (5.2, 9.9, 9.0, 5.2), (9.9, yc + 0.1, 11.9, 10.8)):
                if sill < 10:
                    al = [op(-L / 2 + (k + 0.5) * L / n, L / n - 0.42, sill, yt, 0.75) for k in range(n)]
                    wall("stone", -L / 2, L / 2, y0, y1, GR * 1.08, 0, al, n=4)
                    for o in al:
                        recess("stone", o, 0.45, GR, DK * 1.7, 0, n=4, pmat="hierro")
                    if sill > 1:
                        for o in al:
                            rect("stone", o[0] - o[1] / 2, o[0] + o[1] / 2, sill, sill + 1.0, GR * 1.12, -0.12)
                            for t in (-0.28, 0.28):
                                A.ring("stone", o[0] + t * o[1], sill + 0.52, 0.18, 0.28, GR * 0.8, -0.11, 8)
                else:
                    rect(SM, -L / 2, L / 2, y0, y1, RB, 0)
                    for k in range(3):
                        hole(-L / 2 + (k + 0.5) * L / 3, 0.8, sill, 1.1)
            bx("stone", -L / 2, L / 2, 5.0, 5.2, 0, 0.12, GR * 1.1, "Zy")
            bx("teja", -L / 2, L / 2, yc - 0.05, yc + 0.1, -0.5, 0.35, TL, "ZyY")


def round_tower(x, z, r, ang):
    drum(x, z, r, FOUND, TM)
    crown(x, z, r, TM, 1.6, 0.6, TP, 0.95, deck_y=TM + 1.4)
    for da, y, w, h in ((-14, 9.6, 0.75, 1.0), (22, 6.7, 0.75, 0.95), (95, 8.0, 0.6, 0.9)):
        a = math.radians(ang + da)
        with at(ang + da, x + r * math.sin(a) * 0.985, z + r * math.cos(a) * 0.985):
            hole(0, w, y, h)
    with at(ang, x + r * math.sin(math.radians(ang)) * 0.99, z + r * math.cos(math.radians(ang)) * 0.99):     # the shield
        flat("stone", [(-0.36, 14.75), (-0.36, 14.3), (-0.2, 14.02), (0, 13.9), (0.2, 14.02), (0.36, 14.3), (0.36, 14.75)], GR * 1.2, 0.09)
    c = 2.85
    drum(x, z, c, TM + 1.4, CT - 2.2, seg=24)
    for k, y in enumerate((TP + 0.35, TP + 1.15, TP + 1.95, TP + 2.75, TP + 3.55, TP + 4.3)):
        for i in range(15):
            a = 2 * math.pi * (i + 0.5 * (k % 2)) / 15
            with at(math.degrees(a), x + c * math.sin(a) * 0.99, z + c * math.cos(a) * 0.99):
                stud(0, y, 0.25, GR * rng.uniform(0.92, 1.12))
    crown(x, z, c, CT - 2.2, 1.3, 0.38, CT, 1.1, 0.52)
    with at(ang + 40, x + c * math.sin(math.radians(ang + 40)), z + c * math.cos(math.radians(ang + 40))):
        hole(0, 0.75, TP + 0.2, 1.3, 0.12, False)
    A.limb("hierro", (x, CT, z), (x, CT + 4.2, z), 0.04, 0.025, DK * 5, 4)


def keep():
    ky = 15.2
    for k, (a, b, L) in enumerate(sides(KEEP)):
        with side(a, b):
            rect(SM, -L / 2, L / 2, FOUND, ky, RB * 1.01, 0)
            for s in (-1, 1):                                   # dressed quoins, long and short
                for i in range(22):
                    y = FOUND + 4 + i * 0.52
                    if y < ky - 0.5:
                        rect("stone", *sorted((s * L / 2, s * (L / 2 - (0.75 if i % 2 else 0.42)))), y, y + 0.48, GR * rng.uniform(0.95, 1.12), 0.025)
            corbels(L, ky, 0.55, h=1.5)
    G = grow(KEEP, 0.0)
    for a, b, L in sides(KEEP):
        loggia(a, b, ky + 1.5, 2.7, 2.0, 1.6)
    for x, z in KEEP:                                            # the corners of the gallery
        prism("stone", 0.62, 0.62, ky + 1.5, ky + 4.45, GR, 8, x, z)
    deck("losas", KEEP, ky + 4.0, PV)
    with side((4.6, 19.65), (13.7, 19.65)):                      # the twin window with its tracery, to the south
        o = op(-0.3, 1.6, 9.6, 12.0, 0.0)
        rect("stone", -1.4, 0.8, 9.3, 12.3, GR * 1.12, 0.03)
        rect("hierro", -1.1, 0.5, 9.6, 12.0, DK, 0.045)
        for u in (-1.1, -0.3, 0.5):
            bx("stone", u - 0.06, u + 0.06, 9.6, 12.0, 0.03, 0.14, GR * 1.2, "xXZ")
        for u in (-0.7, 0.1):
            A.ring("stone", u, 11.45, 0.2, 0.34, GR * 1.2, 0.1, 8)
            rect("stone", u - 0.4, u + 0.4, 11.75, 12.0, GR * 1.2, 0.1)
        hole(2.4, 0.7, 5.6, 0.9)
    with side((16.5, 15.3), (16.5, 7.0)):
        hole(0.5, 0.9, 9.5, 1.3)
    # the octagon, studded all over
    x, z, r, y0, yt = KC[0], KC[1], 4.35, ky + 4.0, 26.9
    prism(SM, r, r, y0, yt - 2.4, RB, 8, x, z, caps="")
    for i in range(8):
        a = math.radians(45 * i)
        L = 2 * r * math.tan(math.pi / 8)
        with at(45 * i, x + r * math.sin(a), z + r * math.cos(a)):
            for j, y in enumerate(np.arange(y0 + 0.6, yt - 2.7, 0.74)):
                m = 5 if j % 2 else 4
                for q in range(m):
                    stud((q + 0.5 - m / 2) * L / 5.0, y, 0.24, GR * rng.uniform(0.92, 1.12))
            corbels(L * 1.06, yt - 2.4, 0.4, 0.5, 1.35)
            L2 = L * (r + 0.4) / r
            bx(SM, -L2 / 2, L2 / 2, yt - 1.05, yt, -0.1, 0.4, RB, "zZ")
            up("stone", [(-L2 / 2, yt, 0.4), (L2 / 2, yt, 0.4), (L2 / 2 - 0.2, yt, -0.1), (-L2 / 2 + 0.2, yt, -0.1)], GR)
            with at(0, 0, 0.4):
                for u in (-L2 / 2 + 0.05, 0.0):
                    merlon(u if u else 0, 0.95, yt, 1.15, 0.5, False)
            if i in (0, 2):
                hole(0.6, 0.6, y0 + 1.6, 1.0, 0.12, False)
    prism("losas", r + 0.1, r + 0.1, yt - 1.2, yt - 1.1, PV * 0.92, 8, x, z)
    A.limb("hierro", (x, yt - 1, z), (x, yt + 5.2, z), 0.05, 0.03, DK * 5, 4)


def ruin(a, b, h0, h1, th=1.5, wins=(), c=RB, mat=SM, y0=FOUND, seed=0):
    """A thick broken wall from a to b, its ragged top between the heights h0 and h1."""
    r = np.random.default_rng(seed)
    L = math.dist(a, b)
    n = max(3, int(L / 1.7))
    u = np.linspace(-L / 2, L / 2, n + 1)
    y = np.linspace(h0, h1, n + 1) + r.uniform(-0.9, 0.9, n + 1)
    with side(a, b):
        slab(mat, [(-L / 2, y0), (L / 2, y0)] + [(float(p), float(q)) for p, q in zip(u[::-1], y[::-1])], -th, 0.0, c, skip=(0,))
        for u, y, w, h in wins:
            hole(u, w, y, h)


def chapel():
    """The church: the outer walls of its lost upper floors, its three naves under the floor of a terrace, and the apse."""
    x0, x1, zN, zS = 16.5, 35.6, -10.3, 10.5
    ruin((x0, zS), (x1, zS), 12.5, 15.5, wins=[(-5, 8.4, 1.0, 1.6), (0.5, 8.6, 1.0, 1.6), (6, 8.4, 1.0, 1.6), (-2, 3.2, 0.6, 1.2)], seed=3)
    ruin((x1, zN), (x0, zN), 11.0, 14.2, wins=[(-4, 7.6, 1.0, 1.5), (3, 7.8, 1.0, 1.5)], seed=5)
    ruin((x1, zS), (x1, 4.9), 15.0, 13.4, seed=7)
    ruin((x1, -4.9), (x1, zN), 13.0, 11.0, seed=9)
    ruin((x1, 4.9), (x1, -4.9), 13.6, 13.0, seed=11)
    deck("losas", [(x0, zS - 1.4), (x1 - 1.4, zS - 1.4), (x1 - 1.4, zN + 1.4), (x0, zN + 1.4)], 7.4, PV)
    for z in (-4.0, 3.6):                                          # the arcades between the naves
        for i in range(3):
            xc = x0 + 2.6 + 5.0 * i + 1.0
            o = op(0, 3.9, 7.4, 10.4, 1.2)
            for s, zz in ((0, z + 0.4), (180, z - 0.4)):
                with at(s, xc, zz):
                    wall("stone", -2.5, 2.5, 7.4, 10.9, GR * 1.1, 0, [o], n=4)
                    if s == 0:
                        recess("stone", o, 0.8, GR, GR, 0, pane=False, n=4)
            bx("stone", xc - 2.5, xc + 2.5, 10.9, 11.0, z - 0.45, z + 0.45, GR * 1.12, "xXzZY")
    # the Romanesque-Mudéjar apse, crowned later as a round tower
    a = [(-90 + 180 * i / 10) for i in range(11)]
    P = [(36.9 + 5.2 * math.cos(math.radians(t)), 4.9 * math.sin(math.radians(t))) for t in a][::-1]
    P = [(x1, 4.9)] + P + [(x1, -4.9)]
    for k, (p, q) in enumerate(zip(P, P[1:])):
        L = math.dist(p, q)
        with side(p, q):
            rect("ladrillo", -L / 2, L / 2, FOUND, 10.2, BK, 0)
            rect(SM, -L / 2, L / 2, FOUND, 1.6, RB, 0.05)
            if 0 < k < len(P) - 2:                                # blind arches in brick
                for y in (2.4, 6.0):
                    o = op(0, L * 0.62, y, y + 2.7, L * 0.31)
                    band("ladrillo", o, 0.12, BK * 0.8, 0.03, n=3)
                    band("ladrillo", o, 0.05, BK * 1.12, 0.045, n=3)
            corbels(L * 1.03, 10.2, 0.42, 0.55, 1.2)
            bx(SM, -L / 2 * 1.06, L / 2 * 1.06, 11.4, 12.0, -0.1, 0.42, RB, "zZY")
            if k % 2 == 0:
                with at(0, 0, 0.42):
                    merlon(0, min(1.0, L * 0.7), 12.0, 0.8, 0.5, False)
    deck("losas", P, 11.4, PV)


# ── The barrier ────────────────────────────────────────────────────────────────────────────────────────────────────
BT = 2.7


def barrier():
    P = [p for p in BARRIER if math.dist(p, (-21.0, 0.7)) > 2.5] if False else list(BARRIER)
    if A.ring_area(P) > 0:
        P = P[::-1]
    I = grow(P, -1.5)
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        L = math.dist(a, b)
        if L < 0.05:
            continue
        gate = a[0] < -20.5 and b[0] < -20.5 and -7 < (a[1] + b[1]) / 2 < 5
        with side(a, b):
            if gate:
                wall(SM, -L / 2, L / 2, -7.0, BT, RB, 0, [])
            else:
                rect(SM, -L / 2, L / 2, -7.0, BT, RB, 0)
            m = max(1, int(round(L / 2.35))) if L > 1.6 else 1
            if not gate:
                for k in range(m):
                    merlon(-L / 2 + (k + 0.5) * L / m, min(1.45, L / m * 0.64), BT, 0.95, 0.62)
                if i % 2 == 0 and L < 6:
                    loop(0, 0.35)
                elif L > 6:
                    for k in range(int(L / 4.5)):
                        loop(-L / 2 + (k + 0.5) * L / int(L / 4.5), 0.35)
        q, r = I[i], I[(i + 1) % n]
        with side(tuple(r), tuple(q)):
            L2 = math.dist(q, r)
            rect(SM, -L2 / 2, L2 / 2, -0.3, BT, RB * 0.95, 0)
        up("losas", [(a[0], BT, a[1]), (b[0], BT, b[1]), (r[0], BT, r[1]), (q[0], BT, q[1])], PV * 0.95)
    deck("suelo", [tuple(p) for p in I], 0.0, (0.80, 0.735, 0.64))
    # the gate: a round-headed door between two corbelled turrets, its shield, and the stair up to it
    gz = 1.0
    with at(-90, -21.1, gz):
        o = op(0, 1.9, -1.0, 2.0, 0.95)
        flat("stone", A.shape(o, 0.5, 6), GR * 1.05, 0.05)
        flat("hierro", A.shape(o, 0, 6), DK * 1.4, 0.08)
        bx(SM, -1.6, 1.6, 2.3, 3.6, -0.6, 0.35, RB, "zZY")
        corbels(3.0, 2.5, 0.6, 0.55, 1.1)
        flat("stone", [(-0.3, 2.45), (-0.3, 2.1), (0, 1.8), (0.3, 2.1), (0.3, 2.45)], GR * 1.25, 0.4)
        for s in (-1, 1):
            x, z = s * 3.15, 0.7
            drum(x, z, 1.85, -7.0, 4.0, seg=20)
            with at(0, x, z):
                m = 20
                for i in range(m):
                    a = 2 * math.pi * (i + 0.5) / m
                    with at(math.degrees(a), 1.83 * math.sin(a), 1.83 * math.cos(a)):
                        corbels(2 * 1.85 * math.sin(math.pi / m) * 1.06, 4.0, 0.42, 9, 1.35)
            lat("stone", [(2.27, 5.33), (2.27, 5.7), (1.8, 5.7), (1.8, 5.0), (0, 5.0)], GR, 20, x, z)
            with at(0, x, z + 1.82):
                loop(0, -0.4)
        for k in range(12):                                      # the wide granite stair
            q = 0.42 * k
            bx("losas", -1.9 - 0.16 * k, 1.9 + 0.16 * k, -7.0, -1.02 - 0.16 * k, 0.0, 1.6 + q, GR * 1.2 * (0.97 + 0.03 * (k % 2)), "xXZY")


def main():
    body()
    for k, (x, z, r) in TOWERS.items():
        round_tower(x, z, r, {"sw": -45, "ne": 135, "nw": -135}[k])
    keep()
    chapel()
    barrier()
    save("Q1013093", footprint=None, vary=0.14, freq=0.12)


if __name__ == "__main__":
    main()
