"""
Palacio de las Cortes / Congreso de los Diputados (Q9054619), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Narciso Pascual y Colomer (1814–1870), 1843–1850, public domain. Pediment relief and the two
bronze lions by Ponciano Ponzano (1813–1877); the lions were cast in 1866.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 4545711 (the historic palace only, without the modern extensions): 55.6 m of front, 60.6 m deep,
  a rear projection of 29.7 × 5.6 m, the portico, the light wells and the hemicycle (half circle of 14.6 m radius).
- Heights from a near-frontal photograph («Congreso de los Diputados (España) 17.jpg», ±5 %): string course 9.6 m, main
  cornice 15–16.3 m, coping 19.1 m, columns from 2.6 to 13 m, apex of the pediment 20.9 m; checked on the IGN building
  heights (2.5 m), which give 21–23 m for the ridges and 25 m for the skylight of the chamber.
- Spacing of the columns (the middle one is wider), windows, relief and lions from «Congreso de los Diputados (España) 14»
  and the other photographs in meta.json. Roofs from the PNOA orthophoto (IGN, CC BY 4.0).
Estimated: windows of the back and the walls of the light wells.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade (portico) faces +Z, +X points to 109.4° (calle de Fernanflor), origin on
the ground at the centroid of the OSM outline.

    python model_sources/Q9054619_palacio_de_las_cortes.py   -> models/Q9054619/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, band, bx, column, deck, flat, hip, limb, mould, op, person, pilaster, recess, rect, save,  # noqa: E402
                     side, strip, up, wall)

G = np.array((0.80, 0.79, 0.765))          # grey granite
J = G * 0.72
S = np.array((0.93, 0.895, 0.82))          # the light limestone of cornices, surrounds and attic
M = (0.95, 0.94, 0.90)
LEAD = np.array((0.68, 0.70, 0.715))
GL = (0.27, 0.33, 0.34)
IRON = (0.16, 0.19, 0.19)
BRZ = (0.21, 0.23, 0.21)
DOOR = np.array((0.56, 0.44, 0.24))
FND, STR, CO, AT, TOP = -5.0, 9.4, 15.0, 16.35, 19.15
POD, CT, PB, PA = 2.6, 13.0, 15.9, 20.9    # portico: floor, top of the columns, foot and apex of the pediment
F0 = 30.6
RING = [(-27.8, F0), (27.8, F0), (27.8, -30.05), (14.82, -30.05), (14.82, -35.6), (-14.85, -35.6), (-14.85, -30.0), (-27.8, -30.0)]
CZ, CR = -10.05, 14.6                       # the chamber
COLS = (-8.3, -5.1, -1.93, 1.93, 5.1, 8.3)

FONT = {
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
}


def pane(o, d=0.3, bars=(2, 3)):
    b = recess("sillares", o, d, S * 0.92, GL, 0.0, 1.0, True, "glass")
    u, w, y0, ap, _ = b
    for i in range(bars[0] + 1):
        x = u - w / 2 + w * i / bars[0]
        rect("hierro", max(x - 0.06, u - w / 2), min(x + 0.06, u + w / 2), y0, ap, IRON, 0.04 - d)
    for i in range(bars[1] + 1):
        y = y0 + (ap - y0) * i / bars[1]
        rect("hierro", u - w / 2, u + w / 2, max(y - 0.06, y0), min(y + 0.06, ap), IRON, 0.04 - d)


def facade(L, U, joints=True, door=None, lo_skip=(), pil=None):
    """A whole wall: rusticated ground floor, main floor between pilasters, attic; U = centres of the bays."""
    lo = [op(u, 1.5, 3.7, 6.75, 0) for u in U if u not in lo_skip]
    if door is not None:
        lo = [o if abs(o[0] - door) > 0.1 else op(door, 2.4, FND, 5.2, 0) for o in lo]
    mid = [op(u, 1.5, 10.6, 13.3, 0) for u in U]
    hi = [op(u, 1.45, 16.55, 18.05, 0) for u in U]
    wall("sillares", -L / 2, L / 2, FND, STR, G, 0, lo); wall("sillares", -L / 2, L / 2, STR, CO, G, 0, mid)
    wall("sillares", -L / 2, L / 2, AT, 18.75, G, -0.05, hi)
    if joints:
        for k in range(12):
            y = 1.7 + 0.62 * k
            cuts = [(-L / 2, -L / 2)] + sorted((o[0] - o[1] / 2 - 0.35, o[0] + o[1] / 2 + 0.35) for o in lo if o[2] - 0.7 < y < o[3] + 1.0) + [(L / 2, L / 2)]
            for (_, a), (b, _) in zip(cuts, cuts[1:]):
                if b - a > 0.1:
                    rect("sillares", a, b, y, y + 0.07, J, 0.02)
    for o in lo:
        u = o[0]
        pane(o); band("sillares", o, 0.28, S, 0.07)
        bx("sillares", u - 1.05, u + 1.05, o[3] + 0.28, o[3] + 0.62, 0, 0.12, S, "xXZ"); bx("sillares", u - 1.3, u + 1.3, o[3] + 0.62, o[3] + 0.85, 0, 0.42, S, "xXZYy")
        if o[2] > 0:
            bx("sillares", u - 1.15, u + 1.15, 3.45, 3.7, 0, 0.22, S, "xXZYy")
    for o in mid:
        u = o[0]
        pane(o); band("sillares", o, 0.32, S, 0.07)
        bx("sillares", u - 1.1, u + 1.1, 13.62, 13.95, 0, 0.12, S, "xXZ"); bx("sillares", u - 1.35, u + 1.35, 13.95, 14.2, 0, 0.45, S, "xXZYy")
        bx("sillares", u - 1.25, u + 1.25, 9.85, 10.35, 0, 0.12, S, "xXZ"); bx("sillares", u - 1.35, u + 1.35, 10.35, 10.6, 0, 0.24, S, "xXZYy")
    for o in hi:
        pane(o, 0.3, (2, 2)); band("sillares", o, 0.22, S, 0.02)
    rect("sillares", -L / 2, L / 2, 18.3, 18.75, S, 0.0)
    for u in pil if pil is not None else [(a + b) / 2 for a, b in zip(U, U[1:])] + [-L / 2 + 0.6, L / 2 - 0.6]:
        pilaster("sillares", u, 9.85, CO, 0.85, 0.16, S, 0, "tuscan"); bx("sillares", u - 0.42, u + 0.42, AT, 18.75, -0.05, 0.07, S, "xXZ")


def body():
    L = 55.6
    with side(RING[0], RING[1]):
        facade(L, [-25.0, -20.7, -16.4, -11.6, 11.6, 16.4, 20.7, 25.0], pil=[q * u for q in (-1, 1) for u in (27.2, 22.85, 18.55, 13.9)])
    n = 13
    for a, b, d in ((RING[1], RING[2], None), (RING[7], RING[0], 0.0)):
        L = math.dist(a, b)
        with side(a, b):
            facade(L, [(i - 6) * 4.33 for i in range(n)], door=d)
    for a, b in ((RING[2], RING[3]), (RING[6], RING[7])):
        with side(a, b):
            facade(math.dist(a, b), [-3.9, 0.0, 3.9])
    with side(RING[4], RING[5]):
        facade(math.dist(RING[4], RING[5]), [-12.2 + 4.88 * i for i in range(6)])
    for a, b in ((RING[3], RING[4]), (RING[5], RING[6])):
        with side(a, b):
            facade(math.dist(a, b), [0.0])
    mould("sillares", RING, [(0.14, FND), (0.14, 1.05), (0, 1.1)], G * 0.93)
    mould("sillares", RING, [(0, STR - 0.1), (0.1, STR - 0.05), (0.26, STR + 0.15), (0.26, STR + 0.38), (0, STR + 0.45)], S)
    mould("sillares", RING, [(0, CO), (0.1, CO + 0.03), (0.1, 15.3), (0.16, 15.32), (0.16, 15.6), (0.3, 15.7), (0.72, 15.95), (0.76, 16.28), (-0.05, AT + 0.02)], S)
    mould("sillares", RING, [(0, 18.72), (0.1, 18.76), (0.3, 18.92), (0.3, 19.1), (-0.45, TOP), (-0.45, 18.95), (-0.9, 18.95)], [S] * 5 + [LEAD * 0.9])


# ── Roofs ────────────────────────────────────────────────────────────────────
def pit(x0, x1, z0, z1, y0, y1):
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    c = ((x0 + x1) / 2, (z0 + z1) / 2)
    for a, b in zip(P, P[1:] + P[:1]):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        add("sillares", [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], S * 0.85, (c[0] - m[0], 0, c[1] - m[1]))
    deck("suelo", P, y0, G * 0.85)
    return P


def roofs():
    yr, yd = 21.5, 19.7
    o = [(-26.95, 29.75), (26.95, 29.75), (26.95, -29.2), (-26.95, -29.2)]
    i = [(-19.7, 22.4), (19.7, 22.4), (19.7, -25.0), (-19.7, -25.0)]
    for k in range(4):
        a, b, c, d = o[k], o[(k + 1) % 4], i[(k + 1) % 4], i[k]
        up("lead", [(a[0], 18.95, a[1]), (b[0], 18.95, b[1]), (c[0], yr, c[1]), (d[0], yr, d[1])], LEAD * (1, 0.97, 1, 0.97)[k])
        m = ((c[0] + d[0]) / 2, (c[1] + d[1]) / 2)
        add("sillares", [(d[0], yd, d[1]), (c[0], yd, c[1]), (c[0], yr, c[1]), (d[0], yr, d[1])], S * 0.9, (-m[0], 0, -1.3 - m[1]))
    H = []
    for q in (-1, 1):
        for x0, x1, z0, z1, y in ((7.6, 14.2, 3.6, 17.7, 12.5), (14.8, 19.1, 12.0, 17.7, 6.0), (15.2, 19.3, -16.6, -9.1, 6.0)):
            H.append(pit(*sorted((q * x0, q * x1)), z0, z1, y, yd))
    xs = sorted({p[0] for h in H for p in h} | {-19.7, 19.7}); zs = sorted({p[1] for h in H for p in h} | {-25.0, 22.4})
    for z0, z1 in zip(zs, zs[1:]):                              # the flat roof round the light wells
        a = None
        for x0, x1 in zip(xs, xs[1:]):
            m = ((x0 + x1) / 2, (z0 + z1) / 2)
            hole = any(h[0][0] < m[0] < h[1][0] and h[0][1] < m[1] < h[2][1] for h in H)
            a = x0 if a is None and not hole else a
            if a is not None and (hole or x1 == xs[-1]):
                e = x0 if hole else x1
                up("lead", [(a, yd, z0), (e, yd, z0), (e, yd, z1), (a, yd, z1)], LEAD * 0.95); a = None
    hip("lead", [(-14.1, -25.0), (14.1, -25.0), (14.1, -34.9), (-14.1, -34.9)], 18.95, 2.55, LEAD)
    hip("lead", [(-7.3, 21.5), (-7.3, -1.0), (7.3, -1.0), (7.3, 21.5)], 20.4, 2.5, LEAD, inset=(7.0, 0.5))
    hip("lead", [(-18.5, 3.3), (18.5, 3.3), (18.5, -2.5), (-18.5, -2.5)], 20.4, 1.1, LEAD * 0.98)
    for ring in ([(-7.0, 21.2), (7.0, 21.2), (7.0, -0.8), (-7.0, -0.8)], [(-18.2, 3.0), (18.2, 3.0), (18.2, -2.4), (-18.2, -2.4)]):
        mould("sillares", ring, [(0, yd), (0, 20.45)], S)
    # the chamber: half a dome behind, the same line drawn out as a vault in front, and the glazed fan
    P = [(CR, 19.7), (CR, 20.7), (12.2, 21.6), (9.2, 22.45), (6.2, 23.0), (4.4, 23.2)]
    A = [math.pi * k / 18 for k in range(19)]
    pt = lambda r, y, t: (r * math.cos(t), y, CZ - r * math.sin(t))                        # noqa: E731
    for k, ((r0, y0), (r1, y1)) in enumerate(zip(P, P[1:])):
        mat, c = ("sillares", S) if k == 0 else ("lead", LEAD * (0.96 + 0.015 * k))
        for a, b in zip(A, A[1:]):
            t = (a + b) / 2
            add(mat, [pt(r0, y0, a), pt(r0, y0, b), pt(r1, y1, b), pt(r1, y1, a)], c, (math.cos(t), 0.0 if k == 0 else 3.0, -math.sin(t)))
        for q in (-1, 1):
            add(mat, [(q * r0, y0, CZ), (q * r0, y0, -2.5), (q * r1, y1, -2.5), (q * r1, y1, CZ)], c, (q, 0.0 if k == 0 else 3.0, 0))
    up("lead", [(-4.4, 23.2, CZ), (4.4, 23.2, CZ), (4.4, 23.2, -2.5), (-4.4, 23.2, -2.5)], LEAD)
    with at(0, 0, -2.5):
        flat("sillares", [(q * r, y) for q, R in ((1, P), (-1, P[::-1])) for r, y in R], S * 0.95, 0)
    for a, b in zip(A, A[1:]):
        t = (a + b) / 2
        add("glass", [pt(4.4, 23.2, a), pt(4.4, 23.2, b), pt(1.0, 24.7, b), pt(1.0, 24.7, a)], (0.42, 0.50, 0.53), (math.cos(t), 3, -math.sin(t)))
        add("lead", [pt(1.0, 24.7, a), pt(1.0, 24.7, b), (0, 25.0, CZ)], LEAD, (0, 1, 0))
        limb("hierro", pt(4.4, 23.23, a), pt(1.0, 24.73, a), 0.06, 0.05, (0.5, 0.52, 0.53), 3)
    add("lead", [(-4.4, 23.2, CZ), (4.4, 23.2, CZ), (1.0, 24.7, CZ), (-1.0, 24.7, CZ)], LEAD * 0.95, (0, 0, 1))
    for k in range(9):
        t = math.pi * (k + 0.5) / 9
        with at(math.degrees(t) + 90, 10.4 * math.cos(t), CZ - 10.4 * math.sin(t)):
            bx("lead", -0.55, 0.55, 21.6, 22.75, -0.45, 0.45, LEAD * 0.9, "xXzZ"); bx("glass", -0.55, 0.55, 22.75, 22.8, -0.45, 0.45, (0.42, 0.50, 0.53), "Y")
    # the skylight behind the portico
    bx("sillares", -4.3, 4.3, 19.4, 21.9, 22.5, 27.6, S, "xXzZ")
    hip("glass", [(-4.6, 27.9), (4.6, 27.9), (4.6, 22.2), (-4.6, 22.2)], 21.9, 1.3, (0.42, 0.50, 0.53))


# ── Portico ──────────────────────────────────────────────────────────────────
def lion(x, z, y, q):
    """A seated bronze lion looking to the side q, one paw on a globe."""
    b = "bronce"
    P = lambda a, h, d: (x + q * a, y + h, z + d)                                          # noqa: E731
    bx(b, x - 1.25, x + 1.25, y, y + 0.16, z - 0.6, z + 0.6, BRZ)
    y += 0.16
    ball(b, *P(-0.62, 0.42, 0), 0.52, BRZ, 10, (1.05, 0.85, 0.85))
    limb(b, P(-0.55, 0.45, 0), P(0.2, 1.3, 0), 0.5, 0.42, BRZ, 9)
    ball(b, *P(0.14, 1.3, 0), 0.56, np.array(BRZ) * 0.9, 10, (0.95, 1.1, 0.95)); ball(b, *P(0.16, 1.78, 0), 0.5, np.array(BRZ) * 0.9, 10, (0.8, 0.95, 1.0))
    ball(b, *P(0.45, 1.8, 0.04), 0.31, BRZ, 10, (1.0, 1.05, 0.85)); ball(b, *P(0.72, 1.7, 0.05), 0.19, BRZ, 8, (1.0, 0.85, 1.0))
    for d in (-0.2, 0.28):
        ball(b, *P(0.36, 2.1, d * 0.8), 0.07, BRZ, 6)
    limb(b, P(0.3, 1.1, -0.25), P(0.45, 0.05, -0.28), 0.2, 0.13, BRZ, 7); ball(b, *P(0.55, 0.08, -0.28), 0.17, BRZ, 6, (1.3, 0.6, 1))
    limb(b, P(0.3, 1.1, 0.25), P(0.85, 0.62, 0.28), 0.2, 0.13, BRZ, 7); ball(b, *P(0.9, 0.31, 0.28), 0.31, BRZ, 12)
    for d in (-0.42, 0.42):
        ball(b, *P(-0.45, 0.36, d), 0.36, BRZ, 8, (1.15, 1.0, 0.55)); ball(b, *P(0.02, 0.09, d), 0.17, BRZ, 6, (1.5, 0.6, 0.9))
    limb(b, P(-1.0, 0.12, 0.1), P(-0.5, 0.1, 0.6), 0.07, 0.09, BRZ, 5)


def letters(text, y, w, px):
    x = -(len(text) * 6 - 1) * px / 2
    for ch in text:
        for r, row in enumerate(FONT.get(ch, [])):
            a = None
            for k, bit in enumerate(row + "0"):
                if bit == "1" and a is None:
                    a = k
                if bit == "0" and a is not None:
                    rect("hierro", x + a * px, x + k * px, y + (3 - r) * px, y + (4 - r) * px, (0.2, 0.19, 0.18), w); a = None
        x += 6 * px


def portico():
    W, zc, ze, w0 = 9.0, 33.0, 33.75, 10.35
    bx("sillares", -9.45, 9.45, FND, POD - 0.2, F0, 34.3, G, "xXZ"); bx("sillares", -9.5, 9.5, POD - 0.2, POD, F0, 34.35, S, "xXZY")
    n = 11
    for k in range(n):
        y = POD - (k + 1) * 0.24
        bx("sillares", -9.45, 9.45, y - 0.24 if k < n - 1 else FND, y, 34.3, 34.6 + 0.31 * k, G * (1.0 if k % 2 else 0.96), "ZY")
    for q in (-1, 1):
        a = sorted((q * 9.45, q * 11.75))
        bx("sillares", a[0], a[1], FND, POD - 0.3, F0, 37.2, G); bx("sillares", a[0] - 0.12, a[1] + 0.12, POD - 0.3, POD, F0, 37.32, S)
        lion(q * 10.6, 35.7, POD, q)
    with at(0, 0, F0):                                          # the wall behind: door, string course, pilasters
        d = op(0, 2.35, POD, 7.35, 0)
        band("sillares", d, 0.5, S, 0.1); bx("sillares", -2.1, 2.1, 7.9, 8.4, 0, 0.55, S, "xXZYy")
        rect("bronce", -1.17, 1.17, POD, 7.35, DOOR * 0.75, 0.06)
        for q in (-1, 1):
            for y0, y1 in ((2.75, 3.6), (3.75, 4.1), (4.25, 5.5), (5.65, 6.0), (6.15, 7.2)):
                bx("bronce", *sorted((q * 0.12, q * 1.05)), y0, y1, 0.06, 0.13, DOOR, "xXZYy")
                if y1 - y0 > 0.5:
                    ball("bronce", q * 0.585, (y0 + y1) / 2, 0.13, 0.24, DOOR * 0.85, 6, (1, 1, 0.4))
        for x in COLS:
            pilaster("sillares", x, POD, 12.6, 1.0, 0.25, G, 0, "corinthian", "marmol", S)
        rect("sillares", -W, W, STR, STR + 0.5, S, 0.27)
    for x in COLS:
        column("sillares", x, zc, POD, CT, 0.58, G * 1.05, "corinthian", 16, "marmol", S, flutes=True)
    # entablature
    R = [(-W, ze), (W, ze), (W, F0 - 0.1), (-W, F0 - 0.1)]
    mould("sillares", R, [(0, CT), (0, 13.45), (0.06, 13.46), (0.06, 13.85), (0.15, 13.95), (0.02, 13.97), (0.02, 14.95), (0.15, 15.0), (0.2, 15.2), (0.35, 15.25), (0.35, 15.45), (1.1, 15.5), (1.2, 15.8), (1.35, PB)], S, skip=(2,))
    deck("sillares", R, 13.02, S * 0.8)
    add("sillares", [(-W, CT, ze), (W, CT, ze), (W, CT, F0), (-W, CT, F0)], S * 0.85, (0, -1, 0))
    for x in COLS:                                              # beams of the ceiling
        bx("sillares", x - 0.45, x + 0.45, 12.7, CT, F0, zc, S * 0.95, "xXy")
    for k in range(27):
        u = -9.75 + 19.5 * k / 26
        bx("marmol", u - 0.15, u + 0.15, 15.25, 15.48, ze + 0.35, ze + 1.0, S, "xXZy")
    for q in (-1, 1):
        for k in range(4):
            z = F0 + 0.45 + k * 0.85
            bx("marmol", *sorted((q * (W + 0.35), q * (W + 1.0))), 15.25, 15.48, z - 0.15, z + 0.15, S, "xXzZy")
    with at(0, 0, ze):
        bx("marmol", -5.35, 5.35, 13.35, 14.85, 0, 0.17, M, "xXZYy"); letters("CONGRESO DE LOS DIPUTADOS", 14.05, 0.2, 0.065)
        # pediment: raking cornice, tympanum and relief
        k = (PA - PB) / w0
        A, B = [(-w0, PB), (0, PA), (w0, PB)], None
        for d0, d1, w, c in ((0.0, 0.42, 1.35, S), (0.42, 0.62, 1.05, S * 0.93), (0.62, 1.25, 0.25, S * 0.97)):
            top = [(-w0 + 0.0, PB), (0, PA), (w0, PB)]
            hi = [(-w0 + d0 / k, PB), (0, PA - d0), (w0 - d0 / k, PB)]
            lo = [(-w0 + d1 / k, PB), (0, PA - d1), (w0 - d1 / k, PB)]
            strip("sillares", hi, lo, c, w)
            for (a, b), q in zip(zip(lo, lo[1:]), (1, -1)):
                add("sillares", [(a[0], a[1], w), (b[0], b[1], w), (b[0], b[1], 0), (a[0], a[1], 0)], c * 0.85, (0.3 * q, -1, 0))
        flat("sillares", [(-w0 + 1.25 / k, PB), (w0 - 1.25 / k, PB), (0, PA - 1.25)], S * 0.86, 0)
        for j in range(12):
            for q in (-1, 1):
                x = q * (0.55 + j * 0.62)
                y = PA - 0.62 - abs(x) * k
                add("marmol", [(x - 0.14, y - 0.22, 0.95), (x + 0.14, y - 0.22, 0.95), (x + 0.14, y + 0.02 - 0.14 * k * q, 0.95), (x - 0.14, y + 0.02 + 0.14 * k * q, 0.95)], S, (0, 0, 1))
        bx("marmol", -1.35, 1.35, PB, PB + 0.55, 0, 0.75, M, "xXZY")
        person("marmol", 0.25, PB + 0.55, 0.35, 3.3, M, 0, "sit", 1); person("marmol", -0.75, PB + 0.35, 0.5, 2.1, M, 15, "sit")
        for x, h, a, pose, arm in ((-2.0, 2.45, 10, "stand", 1), (1.65, 2.35, -10, "stand", 0), (-3.05, 2.1, 20, "sit", 0), (-3.95, 2.0, 10, "stand", 1), (2.6, 1.9, -20, "sit", 0), (3.5, 2.1, -10, "stand", -1),
                                   (-4.8, 1.85, 25, "sit", 0), (4.45, 1.85, -25, "sit", 1), (-5.75, 1.6, 35, "sit", 1), (5.45, 1.65, -30, "sit", 0), (6.35, 1.35, -45, "sit", 0), (-6.6, 1.25, 45, "sit", 0)):
            person("marmol", x, PB, 0.4, min(h * 1.35, (PA - 1.3 - abs(x) * k - PB) * (1.0 if pose == "stand" else 1.33)), M, a, pose, arm)
        for q in (-1, 1):
            limb("marmol", (q * 7.0, PB + 0.18, 0.4), (q * 7.9, PB + 0.1, 0.4), 0.17, 0.08, M, 6)
    for q in (-1, 1):
        up("lead", [(q * (w0 + 0.05), PB, ze + 1.4), (0, PA + 0.05, ze + 1.4), (0, PA + 0.05, 27.0), (q * (w0 + 0.05), PB, 27.0)], LEAD)
    limb("hierro", (0, 20.6, 31.5), (0, 27.0, 31.5), 0.07, 0.05, (0.75, 0.75, 0.75), 5)
    X = [0, -0.8, -1.7, -2.6, -3.3]
    D = [0, 0.25, -0.1, 0.25, 0.05]
    for y0, y1, c in ((24.8, 25.3, (0.78, 0.12, 0.12)), (25.3, 26.3, (0.93, 0.76, 0.16)), (26.3, 26.8, (0.78, 0.12, 0.12))):
        for a, b, d, e, i in zip(X, X[1:], D, D[1:], range(4)):
            for s in (1, -1):
                add("tela", [(a, y0 - 0.08 * i, 31.5 + d), (b, y0 - 0.08 * (i + 1), 31.5 + e), (b, y1 - 0.08 * (i + 1), 31.5 + e), (a, y1 - 0.08 * i, 31.5 + d)], c, (0, 0, s))


body(); roofs(); portico()
save("Q9054619", vary=0.07, look={"lead": {"roughness": 0.6}})
