"""
Cathédrale Notre-Dame de Paris (Q2981), Île de la Cité, Paris — built by code, as restored and reopened
on 7–8 December 2024.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: begun 1163 under bishop Maurice de Sully; west façade c. 1200–1250; transept façades by Jean de
Chelles (north, c. 1250) and Pierre de Montreuil (south, from 1258); chevet flying buttresses by Jean Ravy
(14th c.); restored 1844–1864 by Jean-Baptiste Lassus and Eugène Viollet-le-Duc (spire 1859, sacristy
1845–1850, apostles by Adolphe-Victor Geoffroy-Dechaume); after the fire of 15 April 2019 the roofs, the
spire and the vaults were rebuilt identically (chief architect Philippe Villeneuve). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 201611261 (outline of the cathedral with the sacristy) and its building:parts, in model
  x/z for heading 295.2° and the origin at the centre of the spire (python tools/osm.py way 201611261
  --heading 295.2 --origin 48.8529922,2.3499552): the clerestory body of the nave, choir and transept
  (201611272, walls ±8.2 m from the axis, transept ±26 m), the tribune/inner-aisle ring (201772730, ±14 m),
  the chapels to ±24.5 m, the chevet (apse centre z −40.3), the west massif (201611270, «Galerie des
  chimères», 45 m), the towers (201754180 Tour Nord, 201611269 Tour Sud, 69 m), the projecting lower
  façade (201754177, «Galerie de la Vierge», 25 m), the stair turrets, the transept corner turrets, the 28
  flying buttresses (skillion strips 2010667xx, 2210117xx, 6841222xx) and their 28 piers (26 m in the nave,
  30 m with pinnacles round the choir), the nave and transept roofs (1299835415/1299835414: eaves 33 m),
  the apse half-cone (1524308825), the spire (1299835416: 96 m, octagon ~6 m across) and the sacristy
  (1340842277, 201611264 18 m, 201611266 12 m).
  The mappers drew the aisle roofs with roof:direction 25.3° / 205.2°, i.e. an axis at 115.2–115.3°; the
  tower faces give 295.7°, the nave ridge 294.7°: heading 295.2° (±0.5°).
- Wikipedia (fr/en): length 128 m, width 48 m, vaults 33 m high inside, towers 69 m, spire 96 m, west façade
  41 m wide, west rose 9.6 m across, north and south roses 12.9 m across, 28 kings in the Gallery of Kings,
  16 copper statues (12 apostles + 4 evangelist symbols) at the foot of the spire, roof ridge ~43 m (the
  «forêt» ~10 m high above the vaults; OSM gives 45 m), lead roofs, Lutetian limestone.
- Façade levels estimated from elevation drawings and frontal photos, scaled by the 41 m width (±5 %):
  portals to ~15 m (central portal of the Last Judgement the largest), Gallery of Kings 18.6–23.6 m,
  balustrade of the Galerie de la Vierge at 25 m, rose centred at 31.5 m, the Grande Galerie (chimeras)
  38–45 m, belfry lancets 47–63.5 m, tower tops 69 m. Chapel walls 14 m, tribune walls 22 m (±15 %).
Light cream limestone (cleaned during the restoration), light-grey new lead roofs, a darker lead spire,
dark bronze apostles, gilded cross, ball and rooster.

Not modelled: the parvis (a separate public square) and the Square Jean-XXIII east of the chevet (a public
garden; Offlined draws its trees). Axes (docs/MODEL_SPEC.md): +Y up, the west façade faces +Z, +X points to
205.2° (the south side, where the sacristy is), origin on the ground under the spire.

    python model_sources/Q2981_notre_dame_de_paris.py   -> models/Q2981/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403


STONE = (0.82, 0.778, 0.695)       # Lutetian limestone, cleaned in 2019–2024
LIGHT = (0.864, 0.826, 0.745)
SHADE = (0.64, 0.602, 0.535)
LEAD = (0.565, 0.585, 0.615)       # new lead
LEAD_L = (0.63, 0.65, 0.675)
SPIRE_C = (0.285, 0.295, 0.32)
GLASS, DARK = (0.12, 0.125, 0.155), (0.085, 0.08, 0.08)
DOOR = (0.25, 0.16, 0.10)
BRONZE = (0.17, 0.165, 0.15)
GOLD = (0.74, 0.57, 0.24)
ST, PB = "arenisca", "lead"

FOOT = -3.0
CH, TRI0, TRI, CLE0, EAVE, RIDGE = 14.0, 16.2, 22.0, 25.4, 33.0, 43.0
XC, XT, XN = 24.0, 14.0, 8.2                    # chapels, tribune, clerestory (half widths; radii in the chevet)
ZA = -40.3
NAVE = [8.8, 14.25, 19.85, 25.4, 31.0, 36.65, 42.7, 48.85, 53.8]
CHOIR = [-9.5, -14.8, -20.3, -25.6, -31.0, -36.2, ZA]
RAD = [-90.0, -63.5, -26.0, 26.0, 63.5, 90.0]   # directions of the flying buttresses of the chevet (0 = east)


def pin(x, z, y, s, h, crock=2, ang=0.0, mat=ST, c=LIGHT):
    small = s < 0.4
    pinnacle(mat, x, z, y, s, h, c, crock=min(crock, 1) if small else crock, ang=ang, fin=not small)


def rail(u0, u1, y, w=0.2, h=1.1, step=1.1, c=LIGHT):
    balustrade(ST, u0, u1, y, h, c, w, step, 0.24)


def figure(x, z, y, h, c, mat=ST, r=None, n=5):
    r = r or h * 0.15
    lat(mat, [(r * 1.05, y), (r, y + 0.45 * h), (r * 0.85, y + 0.76 * h), (r * 0.3, y + 0.82 * h), (r * 0.52, y + 0.9 * h), (0.0, y + h)], c, n, x, z)


# ── The body: chapels, tribunes, clerestory ─────────────────────────────────
def storey(a, b, y0, y1, o, lights, gable=0.0, t=0.2, parapet=True):
    L = math.dist(a, b)
    with side(a, b):
        wall(ST, -L / 2, L / 2, y0, y1, STONE, 0.0, [o] if o else [], n=4)
        if o:
            window(ST, o, 0.65, STONE, GLASS, lights, t, 0.28, 0.86, cm=LIGHT)
        cornice(ST, -L / 2, L / 2, y1 - 0.55, 0.45, 0.3, LIGHT)
        if parapet:
            rail(-L / 2, L / 2, y1 - 0.1)
        if gable:
            g = o[1] / 2 + 0.75
            for q in (-1, 1):
                slab(ST, [(q * g, o[3] - 1.6), (q * (g - 0.55), o[3] - 1.6), (0, y1 + gable - 0.8), (0, y1 + gable)], 0.0, 0.42, LIGHT, back=True)
            ring(ST, 0, y1 + 0.35 * gable, 0.42, 0.62, LIGHT, 0.3, 8)
            pin(0, 0.2, y1 + gable - 0.4, 0.2, 1.8, 0)


def lean(a, b, c, d, ya, yb):
    up(PB, [(a[0], ya, a[1]), (b[0], ya, b[1]), (d[0], yb, d[1]), (c[0], yb, c[1])], LEAD)


def pier(ang, x, z, top, r_out, r_in, choir):
    """The buttress of the chapels with its pinnacle and the great flying arch over the tribunes; local w = outwards from the
    pier's inner face."""
    d = r_out - r_in
    with at(ang, x, z):
        bx(ST, -0.75, 0.75, FOOT, CH + 1.0, -0.2, d + 0.85, STONE, "xXZY")
        add(ST, [(-0.75, CH + 1.0, d + 0.85), (0.75, CH + 1.0, d + 0.85), (0.75, CH + 2.2, d), (-0.75, CH + 2.2, d)], LIGHT, (0, 1, 1))
        bx(ST, -0.75, 0.75, CH, top, 0.0, d, STONE, "xXzZ")
        slab(ST, [(-0.95, top), (0.95, top), (0, top + 1.7)], -0.15, d + 0.15, LIGHT)
        for y in (18.5, top - 0.5):
            bx(ST, -0.88, 0.88, y, y + 0.35, -0.12, d + 0.14, LIGHT, "xXzZYy")
        if choir:
            pin(0, d - 0.75, top + 0.3, 0.7, 8.2, 3)
        else:
            pin(0, d - 0.6, top + 0.5, 0.5, 4.6, 2)
        bx(ST, -0.17, 0.17, top - 1.3, top - 0.95, d, d + 1.8, SHADE, "xXZYy")                    # gargoyle
    e = r_in - XN
    s, c_ = math.sin(math.radians(ang)), math.cos(math.radians(ang))
    with at(ang, x - e * s, z - e * c_):                                                        # origin on the high wall
        flyer(ST, 0.0, (e + 0.1, top - 1.6), (0.0, EAVE - 0.8), 0.42, STONE, 0.85, 0.12, 8)
        bx(ST, -0.55, 0.55, CLE0 - 1.5, EAVE + 0.2, -0.1, 0.5, STONE, "xXZY")
        pin(0, 0.3, EAVE + 0.2, 0.34, 3.0, 1)


def body():
    for s in (-1, 1):
        sq = (lambda x, a, b: ((s * x, min(a, b)), (s * x, max(a, b))) if s < 0 else ((s * x, max(a, b)), (s * x, min(a, b))))
        for Z, choir in ((NAVE, False), (CHOIR, True)):
            for i in range(len(Z) - 1):
                a, b = Z[i], Z[i + 1]
                g = abs(b - a)
                if not (s > 0 and choir and -34.4 < (a + b) / 2 < -9):                       # the sacristy's passages hide those
                    storey(*sq(XC, a, b), FOOT, CH, op(0.0, 3.5, 3.2, 12.6, 3.0), 3 if choir else 2, 3.6 if choir else 0.0)
                else:
                    storey(*sq(XC, a, b), FOOT, CH, op(0.0, 3.5, 6.2, 12.6, 3.0), 2, 3.6)
                storey(*sq(XT, a, b), CH, TRI, op(0.0, 3.2, 16.9, 21.0, 2.4), 2, 0.0, 0.16)
                storey(*sq(XN, a, b), TRI, EAVE, op(0.0, min(3.9, g - 1.5), CLE0 + 0.7, EAVE - 0.7, 3.3), 2, 0.0, 0.2)
                lean((s * (XC - 0.3), a), (s * (XC - 0.3), b), (s * XT, a), (s * XT, b), CH - 0.2, TRI0)
                lean((s * (XT - 0.3), a), (s * (XT - 0.3), b), (s * XN, a), (s * XN, b), TRI - 0.2, CLE0)
            for z in Z[1:-1]:
                pier(90 * s, s * 21.4, z, 30.0 if choir else 26.0, 24.1, 21.4, choir)
    # the chevet: every sector with three chapels, one great window above each
    P = lambda r, a: (-r * math.sin(math.radians(a)), ZA - r * math.cos(math.radians(a)))             # noqa: E731
    for a0, a1 in zip(RAD, RAD[1:]):
        n = 3 if a1 - a0 > 40 else 2
        A = np.linspace(a0, a1, n + 1)
        for r, y0, y1, m_ in ((XC + 0.1, FOOT, CH, n), (XT, CH, TRI, n if n == 2 else 2), (XN, TRI, EAVE, 1)):
            B_ = np.linspace(a0, a1, m_ + 1)
            for p, q in zip(B_, B_[1:]):
                a, b = P(r, p), P(r, q)
                L = math.dist(a, b)
                if r > 20:
                    storey(a, b, y0, y1, op(0.0, min(3.1, L - 1.6), 3.2, 12.6, 2.6), 2, 3.4)
                elif r > 10:
                    storey(a, b, y0, y1, op(0.0, min(2.6, L - 0.8), 16.9, 21.0, 2.0), 2, 0.0, 0.14)
                else:
                    storey(a, b, y0, y1, op(0.0, min(3.0, L - 0.9), CLE0 + 0.7, EAVE - 0.7, 2.6), 2, 0.0, 0.18)
        for p, q in zip(A, A[1:]):
            lean(P(XC - 0.2, p), P(XC - 0.2, q), P(XT, p), P(XT, q), CH - 0.2, TRI0); lean(P(XT - 0.3, p), P(XT - 0.3, q), P(XN, p), P(XN, q), TRI - 0.2, CLE0)
        for p in A[1:-1]:
            x, z = P(XC - 0.3, p)
            with at(180 + p, x, z):
                bx(ST, -0.55, 0.55, FOOT, CH + 0.8, 0, 1.3, STONE, "xXZY"); pin(0, 0.6, CH + 0.8, 0.42, 4.6, 2)
    for a in RAD[1:-1]:
        x, z = P(21.0, a)
        pier(180 + a, x, z, 30.0, 23.6, 21.0, True)
    for a in (RAD[0], RAD[-1]):
        x, z = P(21.4, a)
        pier(180 + a, x, z, 30.0, 24.1, 21.4, True)


def roofs():
    hw = 7.9
    for s in (-1, 1):
        for a, b in ((ZA, 53.8),):
            up(PB, [(s * hw, EAVE + 0.1, a), (s * hw, EAVE + 0.1, b), (0, RIDGE, b), (0, RIDGE, a)], LEAD)
        up(PB, [(-25.2, EAVE + 0.1, 0.0 + s * 7.9), (25.2, EAVE + 0.1, 0.0 + s * 7.9), (25.2, RIDGE - 0.05, 0.0), (-25.2, RIDGE - 0.05, 0.0)], LEAD)
    E_ = [(-hw * math.sin(math.radians(a)), ZA - hw * math.cos(math.radians(a))) for a in np.linspace(-90, 90, 11)]
    fan(PB, E_, EAVE + 0.1, (0, RIDGE, ZA), LEAD)
    # the openwork cresting of the ridges, the dormers
    for ang, w0, w1 in ((0, ZA, -3.0), (0, 3.0, 53.0), (90, -25.0, -3.0), (90, 3.0, 25.0)):
        with at(ang - 90, 0, 0):
            a, b = w0, w1
            bx(PB, a, b, RIDGE - 0.1, RIDGE + 0.12, -0.12, 0.12, LEAD_L, "zZY")
            n = int((b - a) / 1.3)
            for i in range(n):
                u = a + (i + 0.5) * (b - a) / n
                for f in (0.02, -0.02):
                    add(PB, [(u - 0.45, RIDGE + 0.1, f), (u + 0.45, RIDGE + 0.1, f), (u + 0.3, RIDGE + 0.7, f), (u, RIDGE + 1.0, f), (u - 0.3, RIDGE + 0.7, f)], LEAD_L, (0, 0, f))
    for s in (-1, 1):
        for z in (-32.0, -20.0, 20.0, 33.0, 46.0):
            with at(90 * s, s * 6.4, z):
                bx(PB, -0.45, 0.45, 34.6, 35.8, -1.4, 0.1, LEAD_L, "xXZ"); slab(PB, [(-0.6, 35.8), (0.6, 35.8), (0, 36.9)], -2.0, 0.2, LEAD_L); rect(PB, -0.3, 0.3, 34.8, 35.7, DARK, 0.13)
    prism("gilt", 0.12, 0.03, RIDGE, RIDGE + 3.4, GOLD, 5, 0, ZA)


# ── The transept fronts ──────────────────────────────────────────────────────
def transept():
    hw, X = 8.7, 26.0
    for s in (-1, 1):
        for z, q in ((hw, 1), (-hw, -1)):                                       # its side walls over the roofs
            a, b = ((XN, z), (X, z)) if (s > 0) == (q > 0) else ((X, z), (XN, z))
            a, b = ((s * a[0], a[1]), (s * b[0], b[1]))
            L = math.dist(a, b)
            with side(a, b):
                al = [op(round(u, 3), 3.4, CLE0 + 0.7, EAVE - 0.7, 3.0) for u in (-L * 0.24, L * 0.24)]
                wall(ST, -L / 2, L / 2, CH - 2, EAVE, STONE, 0.0, al, n=4)
                for o in al:
                    window(ST, o, 0.6, STONE, GLASS, 2, 0.2, 0.26, 0.86, cm=LIGHT)
                cornice(ST, -L / 2, L / 2, EAVE - 0.5, 0.45, 0.35, LIGHT); rail(-L / 2, L / 2, EAVE - 0.1)
                buttress(ST, 0.0, 0.55, [(1.2, CH, EAVE - 0.6)], STONE); pin(0.0, 0.5, EAVE - 0.6, 0.4, 4.4, 2)
        with at(90 * s, s * X, 0.0 if s > 0 else 0.6):
            gb = lambda u: EAVE + 14.2 * (1 - abs(u) / 7.4) if abs(u) < 7.4 else EAVE                # noqa: E731
            d = op(0.0, 6.6, FOOT + 3.0, 11.6, 5.0)
            wall(ST, -hw, hw, FOOT, EAVE, STONE, 0.0, [d], n=5)
            for k in range(3):                                                   # the portal
                f = 1 - 0.13 * k
                recess(ST, op(0, 6.6 * f, 0, 11.6 - 0.8 * k, 5.0 * f), 0.55, np.array(STONE) * (0.97 - 0.05 * k), SHADE, -0.55 * k, pane=False, n=5)
                p, q = shape(op(0, 6.6 * f, 0, 11.6 - 0.8 * k, 5.0 * f), 0, 5), shape(op(0, 6.6 * (f - 0.13), 0, 11.6 - 0.8 * (k + 1), 5.0 * (f - 0.13)), 0, 5)
                strip(ST, p[1:] + p[:1], q[1:] + q[:1], LIGHT if k % 2 else STONE, -0.55 * (k + 1))
            flat(ST, shape(op(0, 6.6 * 0.61, 0, 9.2, 5.0 * 0.61), 0, 5), SHADE, -1.65)
            for q in (-1, 1):
                rect(ST, q * 0.98 - 0.8, q * 0.98 + 0.8, 0, 4.9, DOOR, -1.6)
            rect(ST, -2.0, 2.0, 5.0, 5.5, LIGHT, -1.55); rect(ST, -0.16, 0.16, 0, 5.0, LIGHT, -1.5)
            for q in (-1, 1):
                slab(ST, [(q * 4.4, 8.4), (q * 3.8, 8.4), (0, 17.2), (0, 18.4)], 0.0, 0.7, LIGHT)
                for u in (5.4, 7.2):                                             # blind arcade with statues beside the portal
                    o = op(q * u, 1.35, 4.0, 10.2, 1.1)
                    flat(ST, shape(o, 0, 3), SHADE, 0.05); band(ST, o, 0.2, LIGHT, 0.12, n=3); figure(q * u, 0.35, 4.0, 2.6, LIGHT)
                    slab(ST, [(q * u - 0.9, 9.4), (q * u + 0.9, 9.4), (q * u, 12.6)], 0.0, 0.3, LIGHT)
            pin(0, 0.35, 18.0, 0.22, 1.8, 1)
            # the glazed gallery and the great rose
            cornice(ST, -hw, hw, 13.2, 0.4, 0.3, LIGHT)
            rect(ST, -6.9, 6.9, 13.8, 16.4, GLASS, 0.06)
            for i in range(17):
                u = -6.9 + 13.8 * i / 16
                rect(ST, u - 0.1, u + 0.1, 13.8, 16.4, LIGHT, 0.16)
            rect(ST, -6.9, 6.9, 15.9, 16.6, LIGHT, 0.14)
            for q in (-1, 1):                                                    # glazed corners under the rose
                add(ST, [(q * 6.7, 16.6, 0.06), (q * 6.7, 20.4, 0.06), (q * 3.0, 16.6, 0.06)], GLASS, (0, 0, 1))
            rose(ST, 0.0, 23.2, 6.45, LIGHT, GLASS, 0.10, 16, 0.24, 0.45, 32); ring(ST, 0, 23.2, 6.4, 7.0, LIGHT, 0.3, 32)
            cornice(ST, -hw, hw, 30.4, 0.6, 0.55, LIGHT); rail(-hw, hw, 31.0, 0.5)
            # gable
            slab(ST, [(-7.4, EAVE - 0.8), (7.4, EAVE - 0.8), (7.4, EAVE), (0, EAVE + 14.2), (-7.4, EAVE)], -1.3, -0.5, STONE)
            rose(ST, 0.0, 38.0, 2.0, LIGHT, GLASS, -0.42, 8, 0.16, 0.4, 16)
            for q in (-1, 1):
                strip(ST, [(q * 7.4, EAVE), (0, EAVE + 14.6)], [(q * 6.7, EAVE), (0, EAVE + 13.1)], LIGHT, -0.40)
                for i in range(8):
                    f = (i + 0.5) / 8
                    u, y = q * 7.4 * (1 - f), EAVE + 14.2 * f
                    slab(ST, [(u - 0.3, y), (u + 0.3, y), (u + q * 0.55, y + 0.8)], -1.0, -0.7, LIGHT)
                disc(ST, q * 3.6, 34.6, 0.7, DARK, -0.42, 8); ring(ST, q * 3.6, 34.6, 0.7, 0.95, LIGHT, -0.36, 8)
            figure(0, -0.9, EAVE + 14.0, 2.4, LIGHT)
            for q in (-1, 1):                                                    # the corner turrets
                u = q * 7.7
                prism(ST, 1.25, 1.25, FOOT, 36.0, STONE, 8, u, -0.6)
                for y in (13.2, 21.0, 30.4, 35.6):
                    prism(ST, 1.42, 1.42, y, y + 0.4, LIGHT, 8, u, -0.6)
                for i in range(8):
                    with at(45 * i, u, -0.6):
                        flat(ST, shape(op(0, 0.5, 36.6, 40.0, 0.4), 0, 2), DARK, 1.09)
                prism(ST, 1.05, 1.05, 36.0, 40.6, STONE, 8, u, -0.6); prism(ST, 1.25, 1.25, 40.6, 41.0, LIGHT, 8, u, -0.6); prism(ST, 1.0, 0.06, 41.0, 48.6, LIGHT, 8, u, -0.6)
                prism(ST, 0.25, 0.0, 48.3, 49.4, LIGHT, 4, u, -0.6)


# ── The west front ───────────────────────────────────────────────────────────
XB = [(-21.2, -18.9), (-7.85, -5.85), (6.3, 8.3), (18.5, 20.7)]                  # the four buttresses
BAYS = [(-18.9, -7.85), (-5.85, 6.3), (8.3, 18.5)]
ZL, ZU, ZB = 69.9, 67.4, 70.8                                                    # lower wall, upper wall, buttresses


def west():
    x0, x1, z0 = -21.2, 20.7, 53.8
    # portals: seven stepped archivolts in a deep splay
    for (a, b), w, h in zip(BAYS, (8.4, 9.8, 8.4), (13.6, 15.4, 13.6)):
        with at(0, (a + b) / 2, ZL):
            L = b - a
            o = op(0.0, w, 0.0, h, w * 0.72)
            wall(ST, -L / 2, L / 2, FOOT, 18.4, STONE, 0.0, [o], n=6)
            band(ST, o, 0.35, LIGHT, 0.12, n=6)
            n = 5
            for k in range(n):
                f, g = 1 - 0.09 * k, 1 - 0.09 * (k + 1)
                p = op(0, w * f, 0, h - 0.62 * k, w * 0.72 * f)
                q = op(0, w * g, 0, h - 0.62 * (k + 1), w * 0.72 * g)
                recess(ST, p, 0.42, np.array(STONE) * (1 - 0.05 * k), SHADE, -0.42 * k, pane=False, n=6)
                P, Q = shape(p, 0, 6), shape(q, 0, 6)
                strip(ST, P[1:] + P[:1], Q[1:] + Q[:1], LIGHT if k % 2 == 0 else np.array(SHADE) * 1.08, -0.42 * (k + 1))
                if k < 4:
                    for s in (-1, 1):
                        figure(s * w * (f + g) / 4, -0.42 * (k + 1) + 0.22, 1.7, 2.7, LIGHT)
            g = 1 - 0.09 * n
            d = -0.42 * n
            flat(ST, shape(op(0, w * g, 0, h - 0.62 * n, w * 0.72 * g), 0, 6), np.array(SHADE) * 1.1, d)
            W = w * g
            for s in (-1, 1):
                rect(ST, s * (W / 4 + 0.05) - W / 4 + 0.18, s * (W / 4 + 0.05) + W / 4 - 0.18, 0, 5.9, DOOR, d + 0.05)
            bx(ST, -0.22, 0.22, 0, 6.0, d, d + 0.35, LIGHT, "xXZ"); figure(0, d + 0.5, 1.6, 2.6, LIGHT)
            for y in (6.0, 7.7):                                                  # lintels with rows of figures, Christ above
                bx(ST, -W / 2 + 0.1, W / 2 - 0.1, y, y + 0.25, d, d + 0.3, LIGHT, "ZY")
                m_ = 7 if y < 7 else 5
                for i in range(m_):
                    figure((i - (m_ - 1) / 2) * W * 0.13, d + 0.15, y + 0.25, 1.2, LIGHT, n=4)
            figure(0, d + 0.15, 9.4, 1.9, LIGHT)
    # the gallery of Kings: a dark recess behind little columns and arches, 28 statues
    def across(y0, y1, c, zl, zb, faces="xXZ"):
        for a, b in BAYS:
            rect_at(a, b, y0, y1, zl, c)
        for a, b in XB:
            bx(ST, a, b, y0, y1, z0, zb, c, faces)

    def rect_at(a, b, y0, y1, z, c):
        with at(0, 0, z):
            rect(ST, a, b, y0, y1, c)
    for a, b in XB:
        bx(ST, a, b, FOOT, 18.4, z0, ZB, STONE, "xXZ")
        with at(0, (a + b) / 2, ZB):                                              # the niches of the buttresses
            o = op(0, 1.3, 9.0, 13.6, 1.0)
            flat(ST, shape(o, 0, 3), SHADE, 0.04); band(ST, o, 0.22, LIGHT, 0.12, n=3); figure(0, 0.3, 9.0, 2.7, LIGHT)
            slab(ST, [(-0.95, 13.2), (0.95, 13.2), (0, 15.4)], 0.0, 0.35, LIGHT)
    F = [(a, b, ZL) for a, b in BAYS] + [(a, b, ZB) for a, b in XB]
    for a, b, z in F:
        with at(0, 0, z):
            cornice(ST, a, b, 17.6, 0.8, 0.45, LIGHT, ends=True)
            rect(ST, a, b, 18.4, 23.7, SHADE, -0.9)
            bx(ST, a, b, 18.3, 18.4, -0.9, 0.0, LIGHT, "Y")
            n = max(2, int(round((b - a) / 1.44)))
            g = (b - a) / n
            for i in range(n + 1):
                u = a + i * g
                prism(ST, 0.11, 0.11, 18.4, 22.4, LIGHT, 5, min(max(u, a + 0.12), b - 0.12), -0.15, caps="")
            for i in range(n):
                u = a + (i + 0.5) * g
                figure(u, -0.5, 18.6, 3.5, LIGHT, r=0.40, n=6)
                strip(ST, [(u - g / 2, 23.7), (u, 23.7), (u + g / 2, 23.7)], [(u - g / 2, 22.3), (u, 23.2), (u + g / 2, 22.3)], LIGHT, 0.0)
            cornice(ST, a, b, 23.7, 1.0, 0.5, LIGHT, ends=True); rail(a, b, 24.7, 0.35, 1.2, 0.8)
            bx(ST, a, b, 24.6, 24.7, -4.0, 0.4, LIGHT, "Y")
    # the rose storey
    for (a, b), k in zip(BAYS, range(3)):
        with at(0, (a + b) / 2, ZU):
            L = b - a
            if k == 1:
                rect(ST, -L / 2, L / 2, 24.6, 37.6, STONE)
                o = op(0, 11.0, 24.7, 37.0, 5.6)
                band(ST, o, 0.5, LIGHT, 0.45, n=8); band(ST, op(0, 10.0, 24.7, 36.4, 5.0), 0.5, STONE, 0.25, n=8)
                rose(ST, 0, 31.4, 4.8, LIGHT, GLASS, 0.06, 12, 0.24, 0.42, 32); ring(ST, 0, 31.4, 4.8, 5.15, LIGHT, 0.3, 32)
                for s in (-1, 1):
                    figure(s * 1.5, 1.9, 25.0, 2.6, LIGHT)
                figure(0, 1.9, 25.0, 3.6, LIGHT)
            else:
                al = [op(s * 2.0, 2.3, 26.2, 32.0, 1.7) for s in (-1, 1)]
                wall(ST, -L / 2, L / 2, 24.6, 37.6, STONE, 0.0, al, n=4)
                for o in al:
                    recess(ST, o, 0.9, STONE, GLASS, k=0.86); band(ST, o, 0.4, LIGHT, 0.12)
                band(ST, op(0, 8.2, 26.2, 36.6, 5.2), 0.45, LIGHT, 0.2, n=6)
                disc(ST, 0, 34.0, 1.15, GLASS, 0.06, 12); ring(ST, 0, 34.0, 1.1, 1.5, LIGHT, 0.14, 12)
                for i in range(3):
                    bar(ST, (-1.1 * math.cos(i * 1.047), 34.0 - 1.1 * math.sin(i * 1.047)), (1.1 * math.cos(i * 1.047), 34.0 + 1.1 * math.sin(i * 1.047)), 0.16, LIGHT, 0.12)
                figure(0, 0.9, 25.0, 2.8, LIGHT)
            for s in (-1, 1):
                ring(ST, s * (L / 2 - 1.1), 35.8, 0.42, 0.72, LIGHT, 0.08, 8)
            cornice(ST, -L / 2, L / 2, 37.2, 0.8, 0.5, LIGHT)
    for a, b in XB:
        m_ = (a + b) / 2
        bx(ST, a, b, 24.6, 38.0, z0, ZU + 1.0, STONE, "xXZ")
        bx(ST, a + 0.1, b - 0.1, 24.6, 29.4, ZU, ZU + 2.6, STONE, "xXZ"); slab_z = [(a - 0.05, 29.4), (b + 0.05, 29.4), (m_, 31.4)]
        with at(0, 0, ZU):
            slab(ST, slab_z, 0.9, 2.75, LIGHT); pin(m_, 2.3, 31.0, 0.22, 1.8, 1); cornice(ST, a, b, 37.2, 0.8, 0.5, LIGHT, w=1.0, ends=True)
    # the great gallery: slender columns carrying crossed arches, open between the towers
    def gallery(a, b, back=None):
        n = max(2, int(round((b - a) / 1.25)))
        g = (b - a) / n
        if back is not None:
            rect(ST, a, b, 38.0, 44.2, DARK, back)
        for i in range(n + 1):
            u = min(max(a + i * g, a + 0.12), b - 0.12)
            prism(ST, 0.12, 0.12, 38.0, 41.8, LIGHT, 5, u, -0.2, caps="")
        for i in range(n):
            u = a + (i + 0.5) * g
            for w in ((0.0, -0.4) if back is None else (0.0,)):
                strip(ST, [(u - g / 2, 41.7), (u - g * 0.28, 42.7), (u, 43.4), (u + g * 0.28, 42.7), (u + g / 2, 41.7)], [(u - g / 2, 42.6), (u - g * 0.2, 43.5), (u, 44.0), (u + g * 0.2, 43.5), (u + g / 2, 42.6)], LIGHT, w)
        rect(ST, a, b, 44.0, 44.4, LIGHT, 0.0)
        cornice(ST, a, b, 44.2, 0.8, 0.55, LIGHT, ends=True); rail(a, b, 45.0, 0.45, 1.2, 0.9)
    for (a, b), k in zip(BAYS, range(3)):
        with at(0, 0, ZU):
            gallery(a, b, None if k == 1 else -0.8)
    with at(0, 0, 54.6):
        with at(180):
            gallery(-6.3, 5.85)
    deck(ST, [(-6.2, 54.2), (7.0, 54.2), (7.0, ZU), (-6.2, ZU)], 38.0, SHADE)
    for a, b in XB:
        bx(ST, a, b, 38.0, 45.0, z0, ZU + 1.0, STONE, "xX")
        with at(0, 0, ZU + 1.0):
            gallery(a, b, -0.7)
        bx(ST, a, b, 44.9, 45.0, ZU - 2, ZU + 1.4, LIGHT, "Y")
        with at(0, 0, ZU + 1.0):
            for u in (a + 0.25, b - 0.25):                                       # the chimeras
                bx(ST, u - 0.22, u + 0.22, 46.1, 47.0, -0.2, 0.55, SHADE, "xXZYz"); bx(ST, u - 0.16, u + 0.16, 46.8, 47.3, 0.45, 0.85, SHADE, "xXZYyz")
    # the flanks and the back
    for s, x in ((-1, x0), (1, x1)):
        with at(90 * s, x, 0):
            f = lambda z: -s * z                                                 # noqa: E731 (local u of a plan z)
            u0, u1 = sorted((f(z0), f(ZU)))
            al = [op(round(f(z), 3), 1.6, 30.0, 36.0, 1.3) for z in (58.0, 63.0)]
            wall(ST, u0, u1, FOOT, 45.0, STONE, 0.0, al, n=3)
            for o in al:
                recess(ST, o, 0.6, STONE, DARK, n=3); band(ST, o, 0.25, LIGHT, 0.06, n=3)
            for y in (17.6, 24.0, 37.4, 44.2):
                cornice(ST, u0, u1, y, 0.6, 0.4, LIGHT)
            n = 7
            for i in range(n):                                                   # the gallery goes round
                o = op(round(u0 + (i + 0.5) * (u1 - u0) / n, 3), 1.1, 38.6, 43.6, 0.9)
                flat(ST, shape(o, 0, 3), DARK, 0.05); band(ST, o, 0.18, LIGHT, 0.1, n=3)
            rail(u0, u1, 45.0, 0.3, 1.2, 0.9)
            for z in (54.9, 66.0):                                                # two great buttresses, stepped
                u = f(z)
                buttress(ST, u, 1.05, [(3.8, FOOT, 17.5), (3.4, 17.5, 30.0), (2.0, 30.0, 42.5)], STONE)
                for y, d in ((17.4, 3.5), (30.0, 2.2)):
                    slab(ST, [(u - 1.15, y - 0.6), (u + 1.15, y - 0.6), (u, y + 1.8)], d - 0.4, d + 0.25, LIGHT)
            u = f(60.2)                                                          # the stair turret with its stone roof
            prism(ST, 2.3, 2.3, FOOT, 33.0, STONE, 8, u, 0.6); prism(ST, 2.5, 2.5, 32.4, 33.0, LIGHT, 8, u, 0.6); prism(ST, 2.3, 0.1, 33.0, 38.4, LIGHT, 8, u, 0.6)
            for y in (8.0, 16.0, 24.0):
                rect(ST, u - 0.15, u + 0.15, y, y + 1.8, DARK, 2.95)
    rect_b = [(-21.2, -6.2), (7.0, 20.7)]
    with at(180, 0, z0):
        for a, b in rect_b:
            rect(ST, -b, -a, TRI, 45.0, STONE)
        rect(ST, -7.0, 6.2, RIDGE - 10, 38.0, STONE, -0.4)
    for (tx0, tx1), out in zip(((-20.5, -6.2), (7.0, 20.3)), (-1, 1)):
        tower(tx0, tx1, 54.2, 66.9, out)


def tower(x0, x1, z0, z1, out):
    cx, cz, hx, hz = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2
    deck(ST, [(x0 - 0.8, z0), (x1 + 0.5, z0), (x1 + 0.5, z1 + 0.6), (x0 - 0.8, z1 + 0.6)], 45.02, SHADE)
    for k in range(4):
        h, d = (hx, hz) if k % 2 == 0 else (hz, hx)
        with at(90 * k, cx, cz):
            with at(0, 0, d - 0.9):
                al = [op(q * 2.02, 2.3, 46.0, 62.6, 2.0) for q in (-1, 1)]
                wall(ST, -h + 0.9, h - 0.9, 45.0, 67.0, STONE, 0.0, al, n=5)
                for o in al:
                    recess(ST, o, 1.5, STONE, DARK, k=0.9, n=5)
                    for y in np.arange(48.4, 60.5, 2.7):                         # the louvres of the belfry
                        add("madera", [(o[0] - 1.02, y, -1.3), (o[0] + 1.02, y, -1.3), (o[0] + 1.02, y - 0.8, -0.4), (o[0] - 1.02, y - 0.8, -0.4)], (0.23, 0.215, 0.20), (0, 1, 1))
                    for t_, w_ in ((0.0, 0.16), (0.38, 0.34), (0.76, 0.52)):       # three rolls of the arch
                        P, Q = shape(o, t_, 5), shape(o, t_ + 0.3, 5)
                        strip(ST, P[1:] + P[:1], Q[1:] + Q[:1], LIGHT if t_ != 0.38 else STONE, w_)
                for u in (-0.02,):
                    prism(ST, 0.3, 0.3, 45.0, 60.0, LIGHT, 6, u, 0.35, caps="")
                cornice(ST, -h + 0.9, h - 0.9, 65.3, 0.7, 0.9, LIGHT)
                for i in range(12):                                              # leaves under the cornice
                    u = (i - 5.5) * (2 * h - 2.4) / 12
                    bx(ST, u - 0.25, u + 0.25, 64.5, 65.5, 0.0, 0.45, LIGHT, "xXZy")
            for q in (-1, 1):                                                    # clustered shafts at the corners, with crockets
                for u, w, r in ((q * (h - 0.9), d - 0.25, 0.42), (q * (h - 1.9), d - 0.5, 0.32), (q * (h - 0.15), d - 0.95, 0.36)):
                    prism(ST, r, r, 45.0, 64.2, STONE, 6, u, w, caps="")
                    prism(ST, r * 1.5, r * 1.5, 63.4, 64.2, LIGHT, 6, u, w)
                for y in np.arange(47.5, 63.0, 2.6):
                    bx(ST, q * (h - 1.38) - 0.14, q * (h - 1.38) + 0.14, y, y + 0.4, d - 0.6, d - 0.05, LIGHT, "xXZYy")
        with at(90 * k, cx, cz):
            hh, dd = h - 0.9, d - 0.9
            prism(ST, 1.05, 1.05, 45.0, 65.0, STONE, 8, hh, dd, caps=""); pin(hh + 0.75, dd + 0.75, 63.6, 0.3, 4.2, 1); pin(hh, dd + 1.05, 63.2, 0.26, 3.6, 0); pin(hh + 1.05, dd, 63.2, 0.26, 3.6, 0)
            prism(ST, 1.25, 1.25, 65.0, 67.2, LIGHT, 8, hh, dd)
            bx(ST, -h - 0.15, h + 0.15, 66.0, 67.2, d - 1.0, d + 0.1, LIGHT, "ZYy"); rail(-h, h, 67.2, d, 1.7, 1.0)
    deck(ST, [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], 67.2, SHADE)
    prism(PB, 5.0, 0.6, 67.2, 69.2, LEAD, 8, cx, cz)
    x, z = (x0 + 1.4 if out < 0 else x1 - 1.4), z0 + 2.4
    prism(ST, 1.25, 1.25, 67.2, 70.4, STONE, 8, x, z); prism(ST, 1.45, 1.45, 70.4, 70.8, LIGHT, 8, x, z); lat(ST, [(1.35, 70.8), (0.8, 72.4), (0.2, 74.4), (0.35, 74.8), (0.0, 75.4)], LIGHT, 8, x, z)


# ── The spire of Viollet-le-Duc, rebuilt in 2023 ───────────────────────────────
def fleche():
    M_ = PB
    c, l_ = np.array(SPIRE_C), np.array(SPIRE_C) * 1.35
    prism(M_, 3.1, 3.0, 37.0, 46.2, np.array(LEAD) * 0.88, 8); prism(M_, 3.45, 3.45, 46.2, 46.7, l_, 8)
    for y0, y1, r, h in ((46.7, 53.2, 2.75, 3.0), (54.2, 60.2, 2.05, 2.6)):
        w = r * math.tan(math.pi / 8)
        prism(M_, r * 0.42, r * 0.42, y0, y1, c, 6, caps="")
        prism(M_, r + 0.45, r + 0.45, y1, y1 + 0.5, l_, 8)
        for i in range(8):
            with at(45 * i, 0, 0):
                o = op(0, w * 1.45, y0, y1 - 0.3, w * 1.2)
                P, Q = shape(o, 0, 3), [(w, y0), (w, y1 - 1.6), (w * 0.8, y1 - 0.8), (w * 0.5, y1), (0, y1), (-w * 0.5, y1), (-w * 0.8, y1 - 0.8), (-w, y1 - 1.6), (-w, y0)]
                for ww in (r, r - 0.25):
                    strip(M_, P[1:] + P[:1], Q[:len(P)] if len(P) <= len(Q) else Q + [Q[-1]] * (len(P) - len(Q)), c, ww)
                slab(M_, [(-w * 0.95, y1 - 1.2), (w * 0.95, y1 - 1.2), (0, y1 + h)], r + 0.1, r + 0.3, l_)
                bx(M_, -w - 0.15, w + 0.15, y0, y0 + 0.8, r + 0.18, r + 0.3, l_, "zZY")
            with at(45 * i + 22.5, 0, 0):
                k = r / math.cos(math.pi / 8)
                bx(M_, -0.17, 0.17, y0, y1 + 0.6, k - 0.2, k + 0.35, c, "xXZ"); pin(0, k + 0.2, y1 + 0.4, 0.26, 5.4, 1, mat=M_, c=c)
    y0, y1, r0 = 60.4, 91.5, 1.75
    prism(M_, r0, 0.12, y0, y1, c, 8)
    for j in range(12):
        y = y0 + 2.0 + j * 2.4
        r = r0 * (1 - (y - y0) / (y1 - y0)) + 0.1
        prism(M_, r + 0.16, r + 0.2, y, y + 0.28, l_, 8)
        for i in range(8):
            with at(45 * i + 22.5, 0, 0):
                k = r / math.cos(math.pi / 8)
                add(M_, [(0, y - 0.1, k), (0, y + 0.55, k), (0, y + 0.35, k + 0.55)], l_, (1, 0, 0)); add(M_, [(0, y - 0.1, k), (0, y + 0.55, k), (0, y + 0.35, k + 0.55)], l_, (-1, 0, 0))
    G = "gilt"
    prism(G, 0.1, 0.42, 91.2, 91.8, GOLD, 6); prism(G, 0.42, 0.1, 91.8, 92.5, GOLD, 6); prism(G, 0.08, 0.06, 92.4, 95.6, GOLD, 4)
    bx(G, -0.75, 0.75, 94.0, 94.2, -0.06, 0.06, GOLD, "xXzZYy")
    slab(G, [(-0.6, 95.9), (-0.2, 95.5), (0.3, 95.6), (0.6, 96.3), (0.35, 96.2), (0.0, 95.95), (-0.45, 96.5)], -0.06, 0.06, GOLD)
    # the sixteen bronze statues going down the four valleys on their stepped posts
    for sx in (-1, 1):
        for sz in (-1, 1):
            for j, f in enumerate((0.44, 0.56, 0.68, 0.82)):
                x, z = sx * f * 7.9, sz * f * 7.9
                y = RIDGE - 10 * f
                bx(PB, x - 0.32, x + 0.32, y - 0.6, y + 1.5, z - 0.32, z + 0.32, np.array(LEAD) * 0.85, "xXzZ"); bx(PB, x - 0.5, x + 0.5, y + 1.5, y + 1.75, z - 0.5, z + 0.5, LEAD_L, "xXzZYy")
                figure(x, z, y + 1.75, 3.3 if j < 3 else 1.9, BRONZE, "gilt", r=0.42, n=6)


# ── The sacristy ─────────────────────────────────────────────────────────────
def sacristy():
    def block(x0, x1, z0, z1, y, h, sill, top, step=3.4, along="x", inset=(None, None)):
        for a, b, L in sides([(x0, z0), (x1, z0), (x1, z1), (x0, z1)]):
            with side(a, b):
                n = max(1, int(round(L / step)))
                g = L / n
                al = [op(round((i - (n - 1) / 2) * g, 3), min(1.7, g - 1.4), sill, top, 1.4) for i in range(n)]
                wall(ST, -L / 2, L / 2, FOOT, y, STONE, 0.0, al, n=3)
                for o in al:
                    window(ST, o, 0.4, STONE, GLASS, 2, 0.12, 0.2, 0.88, cm=LIGHT, n=3)
                cornice(ST, -L / 2, L / 2, y - 0.5, 0.45, 0.3, LIGHT); rail(-L / 2, L / 2, y)
                for i in range(n + 1):
                    u = -L / 2 + i * g
                    buttress(ST, u, 0.36, [(0.9, FOOT, y - 0.6)], STONE); pin(u, 0.35, y - 0.4, 0.28, 3.0, 1)
        P = [(x0, z1), (x1, z1), (x1, z0), (x0, z0)] if along == "x" else [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]
        hip(PB, P, y + 0.1, h, LEAD, inset)
    block(24.4, 45.0, -20.2, -11.0, 7.6, 3.6, 2.6, 6.4)                         # the galleries of the cloister
    block(34.6, 44.9, -39.6, -20.2, 8.4, 5.0, 2.6, 6.8, along="z")
    block(37.6, 52.2, -34.9, -25.2, 11.0, 7.0, 3.2, 9.4)                        # the hall
    block(24.4, 34.6, -34.4, -29.4, 7.0, 3.0, 2.6, 5.8)
    prism(PB, 0.7, 0.7, 17.0, 20.2, SPIRE_C, 8, 44.9, -30.0); prism(PB, 0.95, 0.04, 20.2, 25.4, SPIRE_C, 8, 44.9, -30.0)


def main():
    for f in (body, roofs, transept, west, fleche, sacristy):
        f()
    save("Q2981", freq=0.08)


if __name__ == "__main__":
    main()
