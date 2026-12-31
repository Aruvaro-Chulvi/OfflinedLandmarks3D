"""
Monasterio de Santa María de El Paular (Q1752772), Rascafría (Madrid) — the charterhouse, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Carthusian monastery founded in 1390 by King John I of Castile; the church, its portal and atrium
and the templete of the great cloister are attributed to Juan Guas (died 1496); the Baroque Sagrario and
Transparente behind the high altar by Francisco Hurtado Izquierdo (died 1725), begun 1718; the bell tower
and the roofs of the church were rebuilt in the 18th–20th centuries. Benedictine monastery since 1954.
Public domain.

What is modelled:
- The church: the long granite nave with its low seamed metal roof, buttresses and square windows, the west porch, the bell
  tower on the north side with its slate cap and lantern; the octagonal Transparente with its arched windows and the
  Sagrario beyond it (four arms, an octagonal drum, a dome); the tiled side chapels to the south, the slate halls to the north.
- The great cloister of the monks with its pointed windows between buttresses, its garden and the octagonal temple of the
  fountain; the claustrillo with its low rubble walls; the Patio del Ave María (the inn) with its gallery of granite columns
  under a brick storey, its paving and fountain; the small courts and the long south range.
- Not modelled: interiors, the cells' gardens, the outer precinct walls, the Puente del Perdón, the farm buildings.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relations 531354 and 531355 (© OpenStreetMap contributors, ODbL).
- Heights: IGN lidar surface over the ground of the great cloister (1154 m, y = 0), with photographs for the details: cloister
  ranges 8 m to the eaves and 11.3 m to the ridge, nave 19.6 m and 22.3 m, tower 30 m to its cornice and 41.5 m to the
  cross, Transparente 20 m and 24 m, Sagrario arms 13.5 m, dome 19.5 m, claustrillo ridge 3 m (its court lies at −2 m).

Axes (docs/MODEL_SPEC.md): +Y up, the west front of the church (the portal of Juan Guas, towards the atrium)
faces +Z (heading 253.1°, along the axis of the nave); +X points to 163.1° (south-south-east). Origin at the
centroid of OSM relation 531354.

    python model_sources/Q1752772_monasterio_de_el_paular.py   -> models/Q1752772/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
from archkit import add, at, ball, band, bx, clump, column, deck, disc, fir, flat, lat, leafy, limb, op, pinnacle, prism, recess, rect, ring, save, side, wall  # noqa: E402
from villakit import GS  # noqa: E402

rng = np.random.default_rng(1390)
ASH, ASL, RUB = np.array((0.86, 0.815, 0.735)), np.array((0.89, 0.855, 0.785)), np.array((0.80, 0.745, 0.65))
BRK, PLA, TIL = np.array((0.77, 0.55, 0.44)), np.array((0.89, 0.865, 0.81)), np.array((0.70, 0.485, 0.385))
MET, SLA, DK = np.array((0.52, 0.565, 0.60)), np.array((0.42, 0.45, 0.49)), np.array((0.17, 0.155, 0.14))
WD, YE, GR, PV = np.array((0.33, 0.25, 0.18)), np.array((0.87, 0.78, 0.59)), np.array((0.38, 0.49, 0.25)), np.array((0.73, 0.70, 0.63))
S, R = "stone", "mamposter"
FOUND = -7.0

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes ───────────────────
D = json.loads(r"""{"53011735": [[0.45, 86.48], [-1.52, 83.38], [-3.92, 80.16], [20.87, 62.36], [12.04, 12.94], [-4.83, 13.34], [-4.98, 53.82], [-16.95, 58.13], [-17.72, 35.62], [-64.05, 35.02], [-64.16, 44.44], [-68.31, 44.57], [-67.82, 40.63], [-74.91, 41.08], [-75.43, -22.62], [-79.81, -22.34], [-79.8, -23.11], [-79.72, -27.11], [-79.58, -34.62], [-77.36, -34.6], [-15.43, -34.08], [-15.24, -45.06], [-17.56, -45.03], [-23.59, -44.97], [-23.28, -58.81], [-19.26, -59.04], [-13.13, -59.41], [-13.18, -61.49], [-4.89, -61.45], [-4.9, -63.67], [-4.07, -63.67], [2.65, -63.72], [2.73, -70.37], [2.8, -76.16], [2.82, -76.92], [22.0, -76.82], [21.58, -63.48], [32.44, -63.15], [32.12, -45.76], [31.98, -38.3], [31.67, -26.08], [35.42, -26.07], [60.57, -25.27], [68.51, -25.02], [69.26, -25.0], [71.4, -25.09], [68.93, 12.04], [66.15, 12.14], [61.1, 17.0], [63.94, 22.15], [75.42, 41.75], [30.11, 66.32]], "928933129": [[4.93, -9.72], [17.7, -10.36], [17.68, -49.64], [14.1, -53.69], [15.64, -55.72], [15.66, -58.36], [13.5, -61.98], [9.27, -62.33], [6.47, -59.75], [6.15, -55.17], [7.9, -53.24], [5.47, -50.86]], "53011736": [[35.42, -26.07], [31.67, -26.08], [31.98, -38.3], [32.12, -45.76], [35.32, -45.8], [35.42, -49.39], [60.89, -48.66], [60.86, -45.38], [68.31, -45.67], [68.51, -25.02], [60.57, -25.27]], "53011738": [[40.95, -28.89], [41.21, -43.78], [56.18, -43.55], [55.91, -28.66]], "53011748": [[-62.21, 22.01], [-61.98, -21.01], [-19.5, -20.39], [-19.21, 22.31]], "53011750": [[-6.62, -10.46], [-6.52, -1.2], [4.07, -1.58], [4.17, -7.11], [4.12, -9.29], [-2.37, -8.92], [-2.57, -10.78]], "53011739": [[19.33, 6.5], [19.16, -14.51], [34.3, -14.5], [35.26, 3.8]], "53011747": [[52.09, -3.0], [52.29, -10.47], [57.6, -10.34], [57.41, -2.87]], "53011745": [[34.88, 52.6], [28.92, 19.67], [56.32, 15.04], [60.23, 38.72]], "928933130": [[-43.13, 4.36], [-43.28, 0.73], [-40.33, -1.81], [-37.64, -1.46], [-35.29, 0.51], [-35.12, 3.52], [-37.55, 5.9], [-40.74, 6.18]]}""")


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if A.ring_area(P) > 0 else P[::-1]


def ordered(P):
    """The quad as NW, NE, SE, SW (x to the right, z down)."""
    c = np.mean(np.array(P), 0)
    f = lambda sx, sz: max(P, key=lambda p: sx * (p[0] - c[0]) + sz * (p[1] - c[1]))  # noqa: E731
    return [f(-1, -1), f(1, -1), f(1, 1), f(-1, 1)]


# ── Windows, eaves, roofs ──────────────────────────────────────────────────────────────────────────────────────────
def window(u, yc, w, h, c=ASL, d=0.0, bars=True, t=0.18, mat=S):
    rect("glass", u - w / 2, u + w / 2, yc - h / 2, yc + h / 2, GS * rng.uniform(0.8, 1.3), d + 0.02)
    if bars:
        rect("madera", u - 0.04, u + 0.04, yc - h / 2, yc + h / 2, WD, d + 0.035)
        rect("madera", u - w / 2, u + w / 2, yc + h * 0.1, yc + h * 0.1 + 0.07, WD, d + 0.036)
    for s in (-1, 1):
        a, b = sorted((u + s * w / 2, u + s * (w / 2 + t)))
        bx(mat, a, b, yc - h / 2 - t, yc + h / 2 + t, d, d + 0.06, c, "Zx" if s > 0 else "ZX")
    bx(mat, u - w / 2, u + w / 2, yc + h / 2, yc + h / 2 + t, d, d + 0.06, c, "Zy")
    bx(mat, u - w / 2, u + w / 2, yc - h / 2 - t, yc - h / 2, d, d + 0.14, c, "ZY")


def plane(mat, P, c):
    """A roof plane through four or three points, facing up."""
    v = np.array(P, float)
    n = np.cross(v[1] - v[0], v[2] - v[0])
    add(mat, P, np.asarray(c) * rng.uniform(0.96, 1.05), n if n[1] > 0 else -n)


def chimney(x, z, y0, y1, w=0.8):
    c = BRK * rng.uniform(0.92, 1.05)
    bx("ladrillo", x - w / 2, x + w / 2, y0, y1, z - w / 2, z + w / 2, c, "xXzZ")
    bx("ladrillo", x - w / 2 - 0.1, x + w / 2 + 0.1, y1, y1 + 0.18, z - w / 2 - 0.1, z + w / 2 + 0.1, c, "xXzZyY")
    A.hip("teja", [(x - w / 2, z - w / 2), (x + w / 2, z - w / 2), (x + w / 2, z + w / 2), (x - w / 2, z + w / 2)], y1 + 0.18, 0.4, TIL, (0.3, 0.3))


def facade(a, b, y0, e, style, g=0.0, ov=0.35):
    """One wall between plan points; its outside to the right of a → b as side() has it."""
    L = math.dist(a, b)
    with side(a, b):
        h = L / 2
        if style == "patio":                                            # the inn: granite columns, a brick storey over a timber lintel
            y = g + 3.7
            rect("plaster", -h, h, g, y, YE, -2.6)
            up = A.up
            up("madera", [(-h, y - 0.01, -2.6), (h, y - 0.01, -2.6), (h, y - 0.01, 0), (-h, y - 0.01, 0)], WD * 0.8)
            add("losas", [(-h, g + 0.05, 0), (h, g + 0.05, 0), (h, g + 0.05, -2.6), (-h, g + 0.05, -2.6)], PV, (0, 1, 0))
            n = max(2, int(round(L / 3.3)))
            for i in range(n + 1):
                column(S, -h + L * i / n, -0.25, g, y - 0.35, 0.24, ASL, "tuscan", 8)
                if i < n:
                    u = -h + L * (i + 0.5) / n
                    window(u, y + 1.9, 1.05, 1.35, BRK * 0.88, 0, mat="ladrillo")
                    if i % 2:
                        rect("madera", u - 0.6, u + 0.6, g + 0.05, g + 2.3, WD * 0.8, -2.57)
                bx("ladrillo", max(-h, -h + L * i / n - 0.25), min(h, -h + L * i / n + 0.25), y + 0.2, e - 0.35, 0, 0.09, BRK, "xXZ")
            bx("madera", -h, h, y - 0.35, y, -0.5, 0.06, WD, "xXzZyY")
            rect("ladrillo", -h, h, y, e, BRK, 0)
            bx("ladrillo", -h, h, y, y + 0.2, 0, 0.1, BRK * 0.92, "xXZyY")
        elif style == "gothic":                                         # the great cloister: pointed windows between buttresses
            n = max(2, int(round(L / 3.9)))
            q = L / n
            ops = [op(-h + q * (i + 0.5), 1.5, g + 1.1, g + 3.6, None) for i in range(n)]
            wall(R, -h, h, y0, e, RUB, 0, ops, n=4)
            for i, o in enumerate(ops):
                recess(S, o, 0.4, ASL, GS, 0, n=4)
                band(S, o, 0.22, ASL, 0.07, True, n=4)
                bx(S, o[0] - 0.05, o[0] + 0.05, g + 1.1, g + 3.3, -0.4, -0.28, ASL, "xXZ")
                window(o[0], e - 1.35, 0.85, 1.1, ASL)
            for i in range(1, n):
                u = -h + q * i
                bx(S, u - 0.33, u + 0.33, y0, g + 4.4, 0, 0.75, ASH, "xXZ")
                add(S, [(u - 0.33, g + 4.4, 0.75), (u + 0.33, g + 4.4, 0.75), (u + 0.33, g + 5.2, 0), (u - 0.33, g + 5.2, 0)], ASL, (0, 1, 1))
            bx(S, -h, h, g + 5.2, g + 5.4, 0, 0.12, ASL, "xXZyY")
        elif style == "low":                                            # the claustrillo: rubble, small pointed openings, one storey
            n = max(2, int(round(L / 4.4)))
            q = L / n
            ops = [op(-h + q * (i + 0.5), 0.95, g + (0.0 if i == n // 2 else 0.9), g + 2.5, None) for i in range(n)]
            wall(R, -h, h, y0, e, RUB, 0, ops, n=4)
            for o in ops:
                recess(S, o, 0.6, ASL, DK, 0, n=4)
                band(S, o, 0.28, ASL, 0.05, True, n=4)
        elif style == "arcade":
            n = max(2, int(round(L / 4.2)))
            q = L / n
            ops = [op(-h + q * (i + 0.5), 3.1, g, g + 3.9, 1.55) for i in range(n)]
            wall(S, -h, h, y0, g + 4.6, ASH, 0, ops, n=6)
            for o in ops:
                recess(S, o, 2.4, ASH, YE * 0.9, 0, sill=PV, n=6)
                window(o[0], g + 1.7, 1.0, 1.3, ASL, -2.36)
            rect("ladrillo", -h, h, g + 4.6, e, BRK, 0)
            bx(S, -h, h, g + 4.5, g + 4.7, 0, 0.15, ASL, "xXZyY")
            for o in ops:
                window(o[0], (g + 4.7 + e) / 2, 1.0, 1.1, ASL)
        else:                                                           # plain walls: rubble or lime render with their two rows of windows
            m, c = {"plaster": ("plaster", PLA), "rubble": (R, RUB), "ashlar": (S, ASH)}[style]
            rect(m, -h, h, y0, e, c, 0)
            if style == "plaster":
                rect(R, -h, h, y0, g + 0.9, RUB, 0.03)
            if L > 4:
                n = max(1, int(round(L / 4.3)))
                for i in range(n):
                    u = -h + L * (i + 0.5) / n
                    if e - g > 6:
                        window(u, g + 2.2, 0.95, 1.4)
                    window(u, e - 1.6 if e - g > 4 else (e + g) / 2, 0.95, 1.35 if e - g > 6 else 0.9)
        m = "ladrillo" if style in ("patio", "arcade", "plaster") else S
        bx(m, -h - ov, h + ov, e - 0.3, e, 0, ov * 0.7, BRK * 0.95 if m != S else ASL, "xXZy")


def gable(P, e, r, y0, st, mat="teja", c=TIL, inset=(0, 0), g=0.0, ov=0.35, off=0.5):
    """A range on the quad P = [A, B, C, D], A-B and D-C its long walls: its ridge, gables or hips. st: styles of AB, BC, CD, DA."""
    a, b, cc, d = (np.asarray(p, float) for p in P)
    if A.ring_area([tuple(p) for p in (a, b, cc, d)]) < 0:
        raise ValueError(P)
    u = (b - a) / np.linalg.norm(b - a)
    m0, m1 = a + (d - a) * off + u * inset[0], b + (cc - b) * off - u * inset[1]
    na, nd = (a - d) / np.linalg.norm(a - d) * ov, (d - a) / np.linalg.norm(d - a) * ov
    E = lambda p, y: (float(p[0]), y, float(p[1]))  # noqa: E731
    k = r / max(np.linalg.norm(d - a) * off, 0.1) * ov
    k2 = r / max(np.linalg.norm(d - a) * (1 - off), 0.1) * ov
    h0, h1 = (u * ov if s else u * 0 for s in inset)
    plane(mat, [E(a + na - h0, e - k), E(b + na + h1, e - k), E(m1, e + r), E(m0, e + r)], c)
    plane(mat, [E(d + nd - h0, e - k2), E(cc + nd + h1, e - k2), E(m1, e + r), E(m0, e + r)], c)
    for i, (p, q, m, s) in enumerate(((d, a, m0, inset[0]), (b, cc, m1, inset[1]))):
        if s:
            v = -u * ov if i == 0 else u * ov
            w0, w1 = (nd, na) if i == 0 else (na, nd)
            plane(mat, [E(p + v + w0, e - k), E(q + v + w1, e - k), E(m, e + r)], c)
    Q = [a, b, cc, d]
    for i, s in enumerate(st):
        if not s:
            continue
        p, q = Q[(i + 1) % 4], Q[i]
        facade(tuple(p), tuple(q), y0, e, s, g, ov if (i % 2 == 0 or inset[1 if i == 1 else 0]) else 0.02)
        if i % 2 == 1 and not inset[0 if i == 3 else 1]:
            m = m0 if i == 3 else m1
            n = np.array([-(q - p)[1], (q - p)[0]])
            add({"ashlar": S, "plaster": "plaster"}.get(s, R), [E(p, e), E(q, e), E(m, e + r)], {"ashlar": ASH, "plaster": PLA}.get(s, RUB), (n[0], 0, n[1]))


def ringroof(O, I, e, r, st_o, st_i, y0, g, f=0.5, ei=None):
    """A closed range round a court: O and I as NW, NE, SE, SW; styles per side N, E, S, W."""
    ei = e if ei is None else ei
    O, I = ([np.asarray(p, float) for p in q] for q in (O, I))
    M = [o + (i - o) * f for o, i in zip(O, I)]
    cen = np.mean(I, 0)
    out = lambda p, s: p + np.sign(p - cen) * s  # noqa: E731
    E = lambda p, y: (float(p[0]), y, float(p[1]))  # noqa: E731
    for i in range(4):
        j = (i + 1) % 4
        plane("teja", [E(out(O[i], 0.35), e - 0.15), E(out(O[j], 0.35), e - 0.15), E(M[j], e + r), E(M[i], e + r)], TIL)
        plane("teja", [E(out(I[i], -0.35), ei - 0.15), E(out(I[j], -0.35), ei - 0.15), E(M[j], e + r), E(M[i], e + r)], TIL)
        if st_o[i]:
            facade(tuple(O[j]), tuple(O[i]), y0, e, st_o[i], g, 0.3)
        if st_i[i]:
            facade(tuple(I[i]), tuple(I[j]), y0, ei, st_i[i], g, 0.3)


# ── The church ─────────────────────────────────────────────────────────────────────────────────────────────────────
def seams(P, c, step=1.5):
    """The standing seams of a metal roof plane: P = eave a, eave b, ridge b, ridge a."""
    a, b, d, e = (np.asarray(p, float) for p in P)
    n = max(1, int(np.linalg.norm(b - a) / step))
    for i in range(1, n):
        p, q = a + (b - a) * i / n, e + (d - e) * i / n
        limb("lead", p + (0, 0.03, 0), q + (0, 0.03, 0), 0.045, 0.045, c, 3)


def octo(x, z, r, ap=True):
    r = r / math.cos(math.pi / 8) if ap else r
    return [(x + r * math.sin(math.pi / 8 + k * math.pi / 4), z + r * math.cos(math.pi / 8 + k * math.pi / 4)) for k in range(8)]


def vane(x, z, y, h, r=0.35):
    ball("lead", x, y + r, z, r, SLA * 0.8, 8)
    limb("hierro", (x, y + r, z), (x, y + h, z), 0.07, 0.04, (0.16, 0.16, 0.17), 4)
    bx("hierro", x - 0.05, x + 0.05, y + h * 0.72, y + h * 0.72 + 0.1, z - h * 0.16, z + h * 0.16, (0.16, 0.16, 0.17))


def church():
    x0, x1, z0, z1, e, r = 5.1, 17.7, -49.8, -10.0, 19.6, 2.7
    xm, zc = (x0 + x1) / 2, -51.8
    # the nave, its polygonal end and its front gable
    W = [(x0, z1), (x0, z0), (8.0, -53.6), (14.6, -53.6), (x1, z0), (x1, z1)]
    for i, (b, a) in enumerate(zip(W, W[1:])):
        L = math.dist(a, b)
        with side(a, b):
            rect(S, -L / 2, L / 2, FOUND, e, ASH, 0)
            bx(S, -L / 2 - 0.2, L / 2 + 0.2, e - 0.45, e, 0, 0.32, ASL, "xXZyY")
            bx(S, -L / 2, L / 2, 11.6, 11.85, 0, 0.12, ASL, "xXZyY")
            if L > 20:
                n = 6
                q = L / n
                for k in range(n):
                    u = -L / 2 + q * (k + 0.5)
                    big = k == (2 if i == 0 else 3)
                    window(u, 14.9, 2.1 if big else 1.25, 3.4 if big else 2.1, ASL)
                    if big:
                        for v in (-0.5, 0.5):
                            rect("hierro", u + v - 0.03, u + v + 0.03, 13.2, 16.6, (0.2, 0.2, 0.2), 0.04)
                for k in range(n + 1):
                    u = -L / 2 + q * k
                    a_, b_ = max(-L / 2, u - 0.5), min(L / 2, u + 0.5)
                    bx(S, a_, b_, FOUND, 17.2, 0, 0.8, ASH * 1.02, "xXZ")
                    add(S, [(a_, 17.2, 0.8), (b_, 17.2, 0.8), (b_, 18.6, 0), (a_, 18.6, 0)], ASL, (0, 1, 1))
            else:
                o = op(0, 1.3, 13.6, 16.4, 0.65)
                flat("glass", A.shape(o, 0, 5), GS, 0.03)
                band(S, o, 0.25, ASL, 0.1, True, n=5)
    with side((x0, z1), (x1, z1)):
        h = (x1 - x0) / 2
        add(S, [(-h, 8.0, 0), (h, 8.0, 0), (h, e, 0), (0, e + r + 0.5, 0), (-h, e, 0)], ASH, (0, 0, 1))
        for s in (-1, 1):
            A.slab(S, [(s * (h + 0.3), e - 0.1), (0, e + r + 0.45), (0, e + r + 0.95), (s * (h + 0.3), e + 0.45)][::s and -s], -0.6, 0.25, ASL)
            pinnacle(S, s * (h - 0.35), -0.3, e, 0.45, 3.0, ASL)
        ring(S, 0, 17.4, 1.15, 1.55, ASL, 0.18, 20)
        disc("glass", 0, 17.4, 1.15, GS, 0.04, 20)
        limb(S, (0, e + r + 0.9, -0.2), (0, e + r + 2.4, -0.2), 0.12, 0.1, ASL, 5)
        bx(S, -0.5, 0.5, e + r + 1.7, e + r + 1.9, -0.3, -0.1, ASL)
    E, Y, o = 0.45, e + r, 0.1
    for sx in (-1, 1):
        x = xm + sx * ((x1 - x0) / 2 + E)
        P = [(x, e - o, z1 - 0.1), (x, e - o, z0), (xm, Y, z0 + 4.2), (xm, Y, z1 - 0.1)]
        plane("lead", P, MET)
        seams(P, MET * 0.82)
        xs = xm + sx * 3.4
        plane("lead", [(x, e - o, z0), (xs, e - o, -54.0), (xm, Y, z0 + 4.2)], MET * 0.96)
    plane("lead", [(xm - 3.4, e - o, -54.0), (xm + 3.4, e - o, -54.0), (xm, Y, z0 + 4.2)], MET * 0.94)
    limb("lead", (xm, Y, z1), (xm, Y, z0 + 4.2), 0.14, 0.14, MET * 0.85, 5)
    # the porch in front, with the portal of Juan Guas
    gable([(17.7, -10.0), (17.7, 3.2), (6.0, 3.2), (6.0, -10.0)], 12.0, 3.0, FOUND, ("ashlar", "ashlar", "ashlar", None), "slate", SLA, (0, 4.0), -0.8)
    with side((6.0, -10.0), (6.0, 3.2)):                                # the door to the atrium
        o = op(0.6, 2.6, -0.4, 4.6, None)
        flat("madera", A.shape(o, 0, 6), WD * 0.85, 0.1)
        band(S, o, 0.65, ASL, 0.35, True, n=6)
        band(S, op(0.6, 3.9, -0.4, 5.6, None), 0.3, ASL, 0.45, True, n=6)
        for s in (-1, 1):
            pinnacle(S, 0.6 + s * 2.9, 0.35, -0.8, 0.35, 7.6, ASL, 0.7)


def tower(x=3.4, z=-37.6, h=3.35):
    """The bell tower: plain below, a belfry with an arch on each face, a slate cap with its dormers and an open lantern."""
    for ang in (0, 90, 180, 270):
        with at(ang, x, z):
            with at(0, 0, h):
                o = op(0, 1.7, 23.6, 27.6, 0.85)
                rect(S, -h, h, FOUND, 21.9, ASH, 0)
                bx(S, -h - 0.3, h + 0.3, 21.4, 21.9, 0, 0.3, ASL, "xXZyY")
                k = h - 0.35
                with at(0, 0, -0.35):
                    wall(S, -k, k, 21.9, 29.9, ASH, 0, [o], n=6)
                    recess(S, o, 1.0, ASL, DK, 0, n=6)
                    band(S, o, 0.3, ASL, 0.1, True, n=6)
                    lat("lead", [(0.62, 0), (0.42, 0.35), (0.34, 0.8), (0, 1.05)], (0.42, 0.40, 0.33), 8, 0, -0.5, 25.0)
                    for s in (-1, 1):
                        u = s * (k - 0.45)
                        bx(S, u - 0.42, u + 0.42, 22.0, 29.0, 0, 0.16, ASL, "xXZ")
                        A.slab(S, [(s * (k + 0.05), 21.9), (s * (k + 0.35), 22.2), (s * (k + 0.05), 24.0)][::s], -0.3, 0.1, ASL)
                    bx(S, -k - 0.2, k + 0.2, 28.9, 29.2, 0, 0.22, ASL, "xXZyY")
                    bx(S, -k - 0.55, k + 0.55, 29.6, 30.0, 0, 0.57, ASL, "xXZyY")
                    window(0, 22.7, 0.5, 0.6, bars=False)
                # the cap, curving in
                Y = [(30.0, h + 0.15), (30.7, h - 0.55), (31.9, h - 1.45), (33.4, h - 2.05), (34.5, h - 2.25)]
                for (ya, a), (yb, b) in zip(Y, Y[1:]):
                    add("slate", [(-a, ya, a - h), (a, ya, a - h), (b, yb, b - h), (-b, yb, b - h)], SLA, (0, (a - b) / (yb - ya), 1))
                with at(0, 0, -1.0):                                    # its dormer
                    rect("glass", -0.32, 0.32, 31.3, 32.3, DK, 0.28)
                    bx("lead", -0.5, 0.5, 31.0, 32.4, -1.0, 0.26, SLA * 0.85, "xXZ")
                    for s in (-1, 1):
                        plane("lead", [(s * 0.65, 32.35, 0.4), (s * 0.65, 32.35, -1.0), (0, 32.95, -1.0), (0, 32.95, 0.4)], SLA)
                    add("lead", [(-0.6, 32.35, 0.38), (0.6, 32.35, 0.38), (0, 32.9, 0.38)], SLA * 1.1, (0, 0, 1))
                a = h - 2.15
                bx("lead", -a, a, 34.5, 34.8, a - h - 0.4, a - h + 0.05, SLA * 0.85, "xXZyY")
                for s in (-1, 1):
                    bx("lead", s * (a - 0.2) - 0.16, s * (a - 0.2) + 0.16, 34.8, 36.7, a - h - 0.35, a - h, SLA * 0.9, "xXzZ")
                bx("lead", -a - 0.1, a + 0.1, 36.7, 37.0, a - h - 0.5, a - h + 0.15, SLA * 0.85, "xXZyY")
    lat("lead", [(1.45, 37.0), (0.95, 37.4), (0.55, 38.0), (0.2, 38.8), (0.14, 39.3)], SLA, 8, x, z)
    vane(x, z, 39.1, 3.6, 0.38)


def sanctuary():
    """The Transparente and the Sagrario of Hurtado Izquierdo."""
    x, z, r, e = 11.3, -57.9, 5.1, 20.2
    P = octo(x, z, r)
    for a, b, *_ in A.sides(P):
        L = math.dist(a, b)
        with side(a, b):
            o = op(0, 1.7, 14.2, 17.9, 0.85)
            wall(S, -L / 2, L / 2, FOUND, e, ASH, 0, [o], n=6)
            recess(S, o, 0.5, ASL, GS, 0, n=6)
            band(S, o, 0.24, ASL, 0.1, True, n=6)
            bx(S, -L / 2, L / 2, 12.4, 12.8, 0, 0.25, ASL, "xXZyY")
            bx(S, -L / 2 - 0.15, L / 2 + 0.15, e - 0.55, e - 0.25, 0, 0.3, ASL, "xXZy")
            bx(S, -L / 2 - 0.25, L / 2 + 0.25, e - 0.25, e, 0, 0.55, ASL, "xXZyY")
    lat("lead", [((r + 0.5) / math.cos(math.pi / 8), e), (3.0, e + 2.2), (0.25, e + 4.0)], MET, 8, x, z)
    vane(x, z, e + 3.9, 2.6, 0.4)
    # the Sagrario: corner pieces, four arms, the drum and its dome
    X, Z = 13.0, -70.0
    q = [(X - 7.9, Z - 6.8), (X + 7.9, Z - 6.8), (X + 7.9, Z + 5.6), (X - 7.9, Z + 5.6)]
    for a, b, *_ in A.sides(A.grow(ccw(q), 0)):
        L = math.dist(a, b)
        with side(a, b):
            rect(S, -L / 2, L / 2, FOUND, 8.6, ASH, 0)
            bx(S, -L / 2 - 0.2, L / 2 + 0.2, 8.1, 8.6, 0, 0.35, ASL, "xXZyY")
    A.hip("slate", A.grow(ccw(q), 0.35), 8.6, 4.0, SLA, (4.5, 4.5))
    for ang, d in ((0, 6.0), (90, 8.3), (180, 7.2), (270, 8.3)):
        with at(ang, X, Z):
            for s in (-1, 1):
                with at(90 * s, s * 2.9, d / 2):
                    rect(S, -d / 2, d / 2, 7.0, 13.4, ASH, 0)
                    bx(S, -d / 2 - 0.2, d / 2 + 0.2, 12.9, 13.4, 0, 0.35, ASL, "xXZyY")
            with at(0, 0, d):
                rect(S, -2.9, 2.9, FOUND, 13.4, ASH, 0)
                window(0, 10.3, 1.9, 2.7)
                if ang != 0:
                    window(0, 2.0, 1.3, 2.2)
                for s in (-1, 1):
                    bx(S, s * 2.55 - 0.35, s * 2.55 + 0.35, FOUND, 12.9, 0, 0.18, ASL, "xXZ")
                bx(S, -3.1, 3.1, 12.9, 13.4, 0, 0.35, ASL, "xXZyY")
            a, k = 3.25, d + 0.35
            plane("slate", [(-a, 13.4, k), (a, 13.4, k), (0.9, 15.6, k - 2.6), (-0.9, 15.6, k - 2.6)], SLA)
            for s in (-1, 1):
                plane("slate", [(s * a, 13.4, k), (s * a, 13.4, 2), (s * 0.9, 15.6, 2), (s * 0.9, 15.6, k - 2.6)], SLA)
            plane("slate", [(-0.9, 15.6, k - 2.6), (0.9, 15.6, k - 2.6), (0.9, 15.6, 2), (-0.9, 15.6, 2)], SLA)
    P = octo(X, Z, 4.7)
    for a, b, *_ in A.sides(P):
        L = math.dist(a, b)
        with side(a, b):
            rect(S, -L / 2, L / 2, 12.0, 16.9, ASH, 0)
            window(0, 15.9, 0.8, 0.8, bars=False)
            bx(S, -L / 2 - 0.2, L / 2 + 0.2, 16.5, 17.0, 0, 0.5, ASL, "xXZyY")
        ball(S, a[0], 17.5, a[1], 0.33, ASL, 6)
        lat(S, [(0.2, 0), (0.12, 0.3)], ASL, 6, a[0], a[1], 17.0)
    t = np.linspace(0, 1.42, 7)
    lat("lead", [(5.0, 17.0)] + [(4.6 * math.cos(v), 17.1 + 3.0 * math.sin(v)) for v in t], MET, 16, X, Z)
    for k in range(8):
        a = math.pi / 4 * k
        for i, j in zip(t[::2], t[2::2]):
            limb("lead", *[(X + 4.63 * math.cos(v) * math.sin(a), 17.13 + 3.0 * math.sin(v), Z + 4.63 * math.cos(v) * math.cos(a)) for v in (i, j)], 0.09, 0.09, MET * 0.82, 3)
    prism("lead", 0.7, 0.55, 20.0, 20.9, MET * 0.9, 8, X, Z)
    vane(X, Z, 20.8, 2.2, 0.32)


# ── The monastery ──────────────────────────────────────────────────────────────────────────────────────────────────
GC = ordered(D["53011748"])
CI, CN, CS_ = ordered(D["53011738"]), ordered(D["53011745"]), ordered(D["53011747"])


def ranges():
    q4 = lambda x0, x1, z0, z1: [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]  # noqa: E731
    along_z = lambda x0, x1, z0, z1: [(x1, z0), (x1, z1), (x0, z1), (x0, z0)]  # noqa: E731
    # the great cloister
    ringroof([(-75.4, -34.4), (-5.0, -34.1), (-4.9, 35.6), (-75.0, 35.2)], GC, 7.9, 3.3, ("rubble", "rubble", "plaster", "plaster"), ("gothic",) * 4, FOUND, -0.2)
    gable(along_z(-74.9, -64.1, 35.2, 44.4), 7.9, 2.9, FOUND, ("plaster", "plaster", "plaster", None), g=0.0)
    gable(along_z(-17.6, -4.9, 35.6, 55.5), 7.4, 3.0, FOUND, ("plaster", "plaster", "plaster", None), g=0.0, inset=(0, 4))
    # the halls north of the church, in slate
    gable(along_z(-13.6, -2.0, -46.5, -8.8), 8.8, 3.3, FOUND, ("ashlar", "ashlar", None, "ashlar"), "slate", SLA, (0, 0), -1.0)
    gable(along_z(-2.0, 5.0, -22.5, -10.6), 9.0, 2.6, FOUND, (None, "ashlar", None, "ashlar"), "slate", SLA, (2.5, 2.5), -1.0)
    gable(along_z(-0.6, 5.6, -58.0, -42.0), 6.8, 2.4, FOUND, (None, None, "ashlar", "ashlar"), "slate", SLA, (2.5, 0), -2.5)
    gable([(-23.4, -58.9), (-0.6, -58.9), (-0.6, -45.0), (-23.4, -45.0)], 4.6, 3.6, FOUND, ("rubble", None, "rubble", "rubble"), g=-2.0, inset=(6.5, 0))
    # west of the church: the range between the two cloisters
    gable([(-5.0, 1.2), (20.0, 1.2), (20.0, 13.2), (-5.0, 13.2)], 7.8, 2.9, FOUND, ("plaster", None, "plaster", None), g=-0.8)
    # the side chapels: two lean-to roofs in steps
    for xa, xb, ya, yb, za, zb in ((17.7, 24.2, 10.6, 8.3, -58.0, -21.5), (24.2, 31.9, 7.4, 4.0, -61.8, -26.0)):
        plane("teja", [(xa, ya, za - 0.3), (xa, ya, zb), (xb + 0.35, yb - 0.1, zb), (xb + 0.35, yb - 0.1, za - 0.3)], TIL)
        facade((xb, zb), (xb, za), FOUND, yb, "rubble", -2.6)
        with side((xb, za), (xa, za)):
            h = (xb - xa) / 2
            add(R, [(-h, FOUND, 0), (h, FOUND, 0), (h, ya - 0.1, 0), (-h, yb - 0.1, 0)], RUB, (0, 0, 1))
            window(0, yb - 2.2, 1.0, 1.3)
    with side((24.2, -26.0), (24.2, -61.8)):
        rect(R, -17.9, 17.9, 3.0, 8.3, RUB, 0)
    for z in (-54.0, -44.0, -33.0):
        bx(R, 31.8, 33.4, FOUND, 1.6, z - 0.5, z + 0.5, RUB, "xXzZY")
    # the claustrillo
    ringroof([(35.4, -49.2), (61.0, -48.7), (61.2, -25.4), (35.4, -25.8)], CI, 0.9, 2.1, ("rubble", "rubble", None, "rubble"), ("low",) * 4, FOUND, -2.2)
    # the southern ranges, their small court
    gable([(18.6, -25.6), (48.0, -25.6), (48.0, -14.5), (18.6, -14.5)], 6.6, 2.6, FOUND, ("plaster", None, "plaster", None), g=-1.6)
    ringroof([(35.0, -25.6), (69.2, -25.0), (69.0, 9.0), (35.4, 4.4)], CS_, 6.6, 2.7, ("plaster", "plaster", None, "arcade"), ("plaster",) * 4, FOUND, -1.6)
    # the inn, round the Patio del Ave Maria
    ringroof([(12.2, 7.0), (65.5, 1.6), (75.3, 41.8), (24.6, 64.6)], CN, 7.0, 3.2, ("plaster", "plaster", "plaster", "plaster"), ("patio",) * 4, FOUND, -1.0, 0.5)
    gable([(-3.9, 80.2), (24.0, 60.2), (30.0, 66.3), (0.4, 86.5)], 6.0, 2.4, FOUND, ("plaster", None, "plaster", "plaster"), g=1.2)
    with side((75.3, 41.8), (65.5, 1.6)):                               # the great arch of the entrance
        o = op(-2.0, 4.2, -1.2, 5.0, 2.1)
        flat("madera", A.shape(o, 0, 8), DK * 1.3, 0.12)
        band(S, o, 0.9, ASL, 0.4, True, n=8)
        bx(S, -5.8, -4.95, FOUND, 6.6, 0, 0.5, ASH, "xXZ")
        bx(S, 0.95, 1.8, FOUND, 6.6, 0, 0.5, ASH, "xXZ")
        bx(S, -6.0, 2.0, 6.2, 6.7, 0, 0.65, ASL, "xXZyY")
    for x, z in ((-68.6, -26.5), (-68.6, -17), (-68.6, -8), (-68.6, 2), (-68.6, 11), (-68.6, 20), (-60, 29.0), (-50, 29.0), (-41, 29.0), (-32, 29.0), (-23, 29.0), (-58, -27.3), (-49, -27.3),
                 (-40, -27.3), (-31, -27.3), (-22, -27.3), (-11, 24), (-11.6, 46), (19.5, 20), (21, 29), (22.5, 38), (24.5, 47), (26.5, 55), (45, -8), (63, -14), (48, 9), (68, 24), (12, 72)):
        chimney(x, z, 8.5, 12.2)
    lat("slate", [(1.6, 10.5), (1.5, 12.4), (1.7, 12.5), (1.2, 13.4), (0.5, 14.2), (0, 14.6)], SLA, 8, -11.0, 5.0)     # the little clock turret


def cypress(x, z, h, y):
    r = h * 0.12
    for i, k in enumerate((0.16, 0.36, 0.56, 0.74, 0.9)):
        clump(x, y + h * k, z, r * (1.15 - abs(k - 0.35) * 1.3), (0.20, 0.31, 0.17), int(abs(x * 7 + z * 3)) + i, 6, 2.0)


def courts():
    for k, y, m, c in (("53011748", -0.3, "jardin", GR), ("53011750", -0.9, "losas", PV), ("53011739", -1.3, "losas", PV), ("53011747", -1.7, "losas", PV),
                       ("53011745", -1.05, "losas", PV * 0.97), ("53011738", -2.25, "jardin", GR * 1.02)):
        deck(m, ccw(D[k]), y, c)
    # the great cloister: crossing walks, box hedges, cypresses, the temple
    cx, cz = -40.7, 0.8
    T = (-39.2, 2.1)
    for x0, x1, z0, z1 in ((-62, -19.4, T[1] - 0.9, T[1] + 0.9), (T[0] - 0.9, T[0] + 0.9, -21, 22.2)):
        A.up("losas", [(x0, -0.24, z0), (x1, -0.24, z0), (x1, -0.24, z1), (x0, -0.24, z1)], PV)
        for s in (-1, 1):
            if x1 - x0 > 5:
                for a, b in ((x0 + 1.5, T[0] - 6), (T[0] + 6, x1 - 1.5)):
                    bx("jardin", a, b, -0.3, 0.45, (z0 + z1) / 2 + s * 1.5 - 0.3, (z0 + z1) / 2 + s * 1.5 + 0.3, GR * 0.6, "xXzZY")
            else:
                for a, b in ((z0 + 1.5, T[1] - 6), (T[1] + 6, z1 - 1.5)):
                    bx("jardin", (x0 + x1) / 2 + s * 1.5 - 0.3, (x0 + x1) / 2 + s * 1.5 + 0.3, -0.3, 0.45, a, b, GR * 0.6, "xXzZY")
    for x, z, h in ((-58, -16, 8), (-23, -17, 9), (-46, -15, 8), (-33, -16, 7), (-58, 7, 9), (-24, 6, 8), (-23, 18, 9), (-46, 13, 10), (-34, 12, 9), (-58, 18, 8)):
        cypress(x, z, h, -0.3)
    for x, z, r in ((-52, -13, 1.6), (-28, -12, 1.4), (-52, 10, 1.7), (-28, 10, 2.0), (-53, 17, 1.4), (-29, 18, 1.5)):
        clump(x, 0.6 + r * 0.5, z, r, GR * 0.7, int(-x * 3), 8, 1.1)
    P = ccw(D["928933130"])
    x, z = np.mean(np.array(P), 0)
    P = octo(x, z, 3.75)
    A.mould(S, A.grow(P, 0.45), [(0, -1.0), (0, 0.2)], ASL, ASL)
    for i, (a, b, *_) in enumerate(A.sides(P)):
        L = math.dist(a, b)
        with side(a, b):
            o = op(0, 1.35, 0.2 if i % 2 == 0 else 1.0, 4.1, None)
            wall(S, -L / 2, L / 2, -0.3, 9.6, ASH, 0, [o], n=5)
            recess(S, o, 0.7, ASL, DK, 0, n=5)
            band(S, o, 0.28, ASL, 0.12, True, n=5)
            bx(S, -L / 2 - 0.1, L / 2 + 0.1, 5.1, 5.45, 0, 0.25, ASL, "xXZyY")
            bx(S, -L / 2 - 0.2, L / 2 + 0.2, 9.3, 9.7, 0, 0.4, ASL, "xXZyY")
            rect("glass", -0.12, 0.12, 7.0, 7.9, DK, 0.02)
        lat(S, [(0.42, -0.3), (0.42, 5.2), (0.3, 5.6), (0.3, 9.6)], ASL, 6, a[0], a[1])
        lat(S, [(0.22, 9.7), (0.14, 10.0)], ASL, 6, a[0], a[1])
        ball(S, a[0], 10.25, a[1], 0.33, ASL, 6)
    lat("slate", [(4.35, 9.7), (2.0, 11.0), (0.35, 11.9)], SLA, 8, x, z)
    lat("lead", [(0.35, 11.9), (0.2, 12.4), (0.55, 12.9), (0.5, 13.3), (0.12, 13.8)], SLA * 0.9, 8, x, z)
    vane(x, z, 13.7, 1.7, 0.2)
    # the claustrillo and its walks, two trees
    x, z = np.mean(np.array(CI), 0)
    for a, b, c, d in ((41.2, 56.1, z - 0.7, z + 0.7), (x - 0.7, x + 0.7, -43.6, -28.8)):
        A.up("losas", [(a, -2.2, c), (b, -2.2, c), (b, -2.2, d), (a, -2.2, d)], PV)
    cypress(45.0, -39.5, 7.5, -2.25)
    leafy(52.8, -33.0, -2.25, 8.0, 2.6, (0.24, 0.35, 0.18), 7, 14)
    # the Patio del Ave Maria: radial strips and the round fountain
    c = np.mean(np.array(CN), 0)
    for k in range(4):
        a = math.pi / 4 * k + 0.14
        d = np.array((math.cos(a), math.sin(a)))
        n = np.array((-d[1], d[0])) * 0.4
        ends = [s * 14.0 for s in (-1, 1)]
        A.up("losas", [(*(c + d * ends[0] - n),), (*(c + d * ends[1] - n),), (*(c + d * ends[1] + n),), (*(c + d * ends[0] + n),)] and
             [(float(p[0]), -0.99 + 0.004 * k, float(p[1])) for p in (c + d * ends[0] - n, c + d * ends[1] - n, c + d * ends[1] + n, c + d * ends[0] + n)], PV * 1.12)
    x, z = 41.0, 30.5
    lat(S, [(2.5, -1.1), (2.4, -0.95), (2.3, -0.2), (2.45, -0.1), (2.45, 0.02), (2.1, 0.02), (2.1, -0.2)], ASL, 16, x, z)
    disc_y = [(x + 2.1 * math.cos(t), z + 2.1 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)[:-1]]
    deck("water", disc_y, -0.16, (0.25, 0.34, 0.35))
    lat(S, [(0.45, -0.3), (0.3, 0.2), (0.25, 1.1), (1.1, 1.5), (1.15, 1.62), (0.2, 1.55), (0.15, 2.1), (0.28, 2.3), (0, 2.5)], ASL, 12, x, z)
    leafy(24.5, -8.5, -1.3, 8.5, 2.8, (0.25, 0.37, 0.18), 5, 14)


def main():
    church()
    tower()
    sanctuary()
    ranges()
    courts()
    outer = ccw(D["53011735"])
    ring = [tuple(map(float, p)) for p in A.grow(outer, 0.6)]
    i = min(range(len(ring)), key=lambda k: math.dist(ring[k], (60.6, -25.9)))
    j = min(range(len(ring)), key=lambda k: math.dist(ring[k], (33.1, -63.7)))
    assert i < j                                                        # the small south-east cloister, a building of its own on the map
    ring = ring[:i] + [(62.0, -25.9), (62.0, -49.9), (32.9, -49.9)] + ring[j:]
    save("Q1752772", footprint=[list(p) for p in ring], vary=0.10, freq=0.08)


if __name__ == "__main__":
    main()
