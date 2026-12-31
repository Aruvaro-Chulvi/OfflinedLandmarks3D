"""
Puerta de Hierro (Q962107), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Francisco Moradillo (died 1776), sculpture by Juan Domingo Olivieri (died 1762), 1751–1753,
public domain. Dismantled stone by stone in 1991 and set up again on a traffic island near its first place.

Measurements (see meta.json for the sources):
- OpenStreetMap way 568626354: outline 22.18 × 3.78 m, long axis at 67.7°; the south face looks to 157.7°.
- Heights and widths measured on the frontal photo «Puerta de Hierro (Madrid) 03.jpg», scaled by the 22.18 m of the
  outline (±3 %): central body 11.7 m wide, arch 3.7 m wide with its crown at 7.2 m, cornice 9.0–9.7 m, apex of the
  pediment 11.5 m, crown of the royal arms 14.4 m, cross 14.9 m; end piers to 5.8 m, their urns to 7.7 m; gate leaves
  3.9 m and its crest 5.8 m; side railings 2.6 m.
- The walls are grey granite; pilasters, archivolt, cornices, corner stones and sculpture are white limestone.
Both faces are alike. Sculpture is stylised.

Axes (docs/MODEL_SPEC.md): +Y up, the south face faces +Z, +X to the east-north-east, origin on the ground in the
middle of the arch.

    python model_sources/Q962107_puerta_de_hierro.py   -> models/Q962107/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (at, ball, band, bx, curve, lat, limb, mould, op, person, recess, rect, ring, save, slab, strip, wall)  # noqa: E402

G = np.array((0.80, 0.785, 0.755))        # grey granite
S = np.array((0.94, 0.925, 0.885))        # white limestone
M = np.array((0.96, 0.95, 0.915))         # sculpture
IRON = (0.13, 0.13, 0.14)
FND = -2.5
R, YS, AP = 1.84, 5.35, 7.19              # the arch: half width, springing, crown
DL, DU = 1.25, 1.05                       # half depths of the lower and the upper body


def cone(x, y, z, r, h, mat="marmol", c=M, seg=5):
    lat(mat, [(r, 0), (0.0, h)], c, seg, x, z, y)


def urn(x, y):
    """Urn with rams' heads and a flame."""
    lat("marmol", [(0.36, 0), (0.36, 0.1), (0.14, 0.25), (0.13, 0.4), (0.3, 0.6), (0.4, 0.9), (0.28, 0.98), (0.27, 1.12), (0.45, 1.2),
                   (0.3, 1.32), (0.1, 1.42), (0.17, 1.58), (0.11, 1.78), (0.0, 1.95)], M, 10, x, 0, y)
    for q in (-1, 1):
        ball("marmol", x + q * 0.4, y + 0.85, 0, 0.12, M, 5)


def quoins(x0, x1, z, y0, y1, n):
    """Courses of white limestone with a shadow line between them, all round a pier."""
    h = (y1 - y0) / n
    for k in range(n):
        bx("marmol", x0, x1, y0 + k * h, y0 + (k + 1) * h - 0.035, -z, z, S * (1 - 0.025 * (k % 2)), "xXzZ")


def pier(x0, x1, z, top, n):
    bx("sillares", x0 - 0.04, x1 + 0.04, FND, 1.7, -z - 0.04, z + 0.04, G, "xXzZY")
    bx("sillares", x0 + 0.03, x1 - 0.03, 1.7, top, -z + 0.03, z - 0.03, G * 0.72, "xXzZ")
    quoins(x0, x1, z, 1.7, top, n)
    Q = [(x0, -z), (x1, -z), (x1, z), (x0, z)]
    mould("marmol", Q, [(0.0, top), (0.05, top + 0.06), (0.14, top + 0.16), (0.14, top + 0.28), (0.0, top + 0.32)], S)
    mould("sillares", Q, [(-0.02, top + 0.28), (-0.06, top + 0.42), (-0.28, top + 0.62)], G, top=G)


def trophy(u, w):
    """A hanging trophy of the hunt: straps, shield, quiver, horn and game, in relief on its white panel."""
    bx("marmol", u - 0.42, u + 0.42, 1.75, 5.05, w, w + 0.05, S * 0.97, "xXZYy")
    z = w + 0.09
    for a in (-0.24, 0.0, 0.24):
        limb("marmol", (u + a * 0.4, 3.9, z), (u + a * 1.4, 4.85, z), 0.05, 0.03, M, 4)
    ring("marmol", u, 3.62, 0.0, 0.31, M, w + 0.16, 12); ring("marmol", u, 3.62, 0.31, 0.38, M * 0.9, w + 0.10, 12)
    limb("marmol", (u - 0.33, 3.1, z), (u + 0.3, 4.3, z), 0.07, 0.06, M, 5); limb("marmol", (u + 0.33, 2.95, z), (u - 0.3, 4.2, z), 0.05, 0.05, M, 4)
    for v, d, r in ((3.0, 0.14, 0.17), (2.72, -0.12, 0.19), (2.42, 0.1, 0.16), (2.12, -0.06, 0.13)):
        ball("marmol", u + d, v, z, r, M, 6, (1, 1.2, 0.55))
    limb("marmol", (u, 3.2, z), (u, 1.95, z), 0.05, 0.03, M, 4)


def face():
    o = op(0, 2 * R, FND, AP, R)
    # lower body beside the arch (granite) with its trophies, up to the string at the springing
    for q in (-1, 1):
        a, b = sorted((q * 3.9, q * 4.75))
        rect("sillares", a, b, FND, 5.3, G, DL)
        trophy(q * 4.18, DL)
    wall("sillares", -3.9, 3.9, FND, 8.3, G, DL - 0.0, [o], n=10)
    # archivolt with its beads, imposts, mask on the keystone
    for r0, r1, w, c in ((0.0, 0.2, DL + 0.06, S), (0.2, 0.42, DL + 0.12, S * 1.02)):
        strip("marmol", curve(2 * (R + r0), AP + r0, R + r0, 0, 10), curve(2 * (R + r1), AP + r1, R + r1, 0, 10), c, w)
    for k in range(15):
        t = math.pi * (0.04 + 0.92 * k / 14)
        ball("marmol", (R + 0.48) * math.cos(t), YS + (R + 0.48) * math.sin(t), DL + 0.08, 0.085, M, 5)
    ball("marmol", 0, AP + 0.42, DL + 0.2, 0.3, M, 8, (1, 0.95, 0.7)); ball("marmol", 0, AP + 0.32, DL + 0.38, 0.11, M, 5)
    for q in (-1, 1):
        ball("marmol", q * 0.3, AP + 0.52, DL + 0.15, 0.13, M, 5)
        bx("marmol", *sorted((q * 1.78, q * 2.26)), 5.05, 5.36, DL - 0.6, DL + 0.13, S, "xXZYy")
        # fluted pilaster on its pedestal
        x0, x1 = sorted((q * 2.27, q * 3.15)); m = (x0 + x1) / 2
        bx("sillares", x0 - 0.15, x1 + 0.15, FND, 1.62, DL, DL + 0.38, G, "xXZY"); bx("marmol", x0 - 0.17, x1 + 0.17, 1.62, 1.88, DL, DL + 0.42, S, "xXZYy")
        bx("marmol", x0, x1, 1.88, 7.55, DL, DL + 0.24, S, "xXZ")
        for k in range(5):
            u = m + (k - 2) * 0.155
            rect("marmol", u - 0.035, u + 0.035, 2.15, 7.3, S * 0.74, DL + 0.245)
        bx("marmol", x0 - 0.06, x1 + 0.06, 7.5, 7.62, DL, DL + 0.31, S, "xXZYy"); bx("marmol", x0 - 0.12, x1 + 0.12, 7.62, 7.85, DL, DL + 0.38, S, "xXZYy")
        # string over the trophies
        bx("marmol", *sorted((q * 3.16, q * 4.75)), 5.28, 5.6, DL - 0.1, DL + 0.12, S, "xXZYy")
        # triglyphs and mutules on the wings of the entablature
    for k in range(-5, 6):
        u = k * 0.79
        if abs(k) == 5:
            u = math.copysign(3.72, k)
        for d in (-0.13, 0.0, 0.13):
            bx("marmol", u + d - 0.05, u + d + 0.05, 8.36, 8.98, DL + 0.12, DL + 0.2, S, "xXZ")
        bx("marmol", u - 0.24, u + 0.24, 9.03, 9.2, DL + 0.12, DL + 0.62, S, "xXZy")
    # tympanum with flags, drums and a helmet; raking cornice
    slab("sillares", [(-3.6, 9.6), (3.6, 9.6), (0, 11.2)], 0.2, DL + 0.02, G * 0.95, back=False)
    w = DL + 0.08
    ball("marmol", 0, 10.05, w, 0.3, M, 8, (1, 1.1, 0.6))
    for q in (-1, 1):
        for a, L in ((20, 0.85), (48, 1.15), (68, 1.6), (80, 2.0)):
            s, c = math.sin(math.radians(a)) * q, math.cos(math.radians(a))
            limb("marmol", (0, 9.85, w), (s * L, 9.85 + c * L * 0.85, w), 0.05, 0.09, M, 4)
        for x, r in ((0.75, 0.2), (1.35, 0.17), (1.9, 0.12)):
            ball("marmol", q * x, 9.72 + r, w, r, M, 6, (1.2, 1, 0.6))
        for t0, t1, h, d in ((0.0, 0.0, 0.24, 0.62), (0.24, 0.24, 0.16, 0.78)):
            P = [(q * 4.68, 9.42 + t0), (0, 11.18 + t0), (0, 11.18 + t0 + h), (q * 4.68, 9.42 + t0 + h)]
            slab("marmol", P if q > 0 else P[::-1], 0.0, DL + d, S, back=False)
        for k in range(1, 5):                                # mutules under the raking cornice
            x = k * 0.82; y = 11.18 - x * 1.76 / 4.68
            slab("marmol", [(q * x - 0.2, y - 0.2 - 0.07 * q), (q * x + 0.2, y - 0.2 - 0.07 * -q - 0.14 * q), (q * x + 0.2, y + 0.02), (q * x - 0.2, y + 0.02)], DL, DL + 0.5, S, back=False)


def body():
    recess("sillares", op(0, 2 * R, FND, AP, R), 2 * DL, G * 0.95, G, DL, 1.0, False, n=10)
    for q in (-1, 1):
        # end stones of the lower body, with their urns
        pier(*sorted((q * 4.75, q * 5.85)), DL + 0.12, 5.3, 9)
        urn(q * 5.3, 5.92)
        # the shoulder curving up to the upper body, and the flank of this
        C = [(3.88 + 1.05 * (1 - math.sin(t)), 5.6 + 2.15 * (1 - math.cos(t))) for t in np.linspace(0, math.pi / 2, 9)]
        P = [(3.8, 5.55), (4.93, 5.55)] + C + [(3.8, 7.75)]
        P = [(q * x, y) for x, y in P]
        slab("sillares", P if q > 0 else P[::-1], -DU, DU, G)
        with at(90 * q, q * 3.9):
            rect("sillares", -DL, DL, 5.5, 8.3, G)
        E = [(q * x + q * 0.02, y) for x, y in C]
        for (xa, ya), (xb, yb) in zip(E, E[1:]):
            limb("marmol", (xa, ya, 0), (xb, yb, 0), 0.09, 0.09, S, 4)
        # loose end piers, with the buttress on their outer side
        pier(*sorted((q * 9.55, q * 10.95)), 0.75, 5.25, 9)
        urn(q * 10.25, 5.87)
        a, b = sorted((q * 10.95, q * 11.55)); bx("sillares", a, b, FND, 3.4, -0.45, 0.45, G, "xXzZ"); bx("marmol", min(a, b) - 0.06, max(a, b) + 0.06, 3.4, 3.62, -0.55, 0.55, S)
        Q = [(q * 10.95, 3.62), (q * 11.45, 3.62), (q * 11.1, 3.9), (q * 10.95, 4.5)]
        slab("sillares", Q if q > 0 else Q[::-1], -0.4, 0.4, G)
        railing(q)
    Q = [(-3.92, -DL - 0.02), (3.92, -DL - 0.02), (3.92, DL + 0.02), (-3.92, DL + 0.02)]
    mould("marmol", Q, [(0.0, 7.85), (0.1, 7.86), (0.1, 8.05), (0.16, 8.07), (0.16, 8.25), (0.24, 8.3), (0.24, 8.36), (0.1, 8.36)], S)
    mould("sillares", Q, [(0.1, 8.36), (0.1, 9.0)], G)
    mould("marmol", Q, [(0.1, 8.98), (0.2, 9.03), (0.2, 9.2), (0.62, 9.2), (0.62, 9.42), (0.72, 9.46), (0.78, 9.64), (0.3, 9.68)], S, top=G)
    # roof between the pediments
    from archkit import add
    for q in (-1, 1):
        n = np.array((q * 1.76, 4.68, 0)); n = n / np.linalg.norm(n)
        add("lead", [(0, 11.59, -DL - 0.76), (0, 11.59, DL + 0.76), (q * 4.68, 9.83, DL + 0.76), (q * 4.68, 9.83, -DL - 0.76)], (0.62, 0.62, 0.61), n)


def railing(q):
    a, b = sorted((q * 5.95, q * 9.5))
    bx("sillares", a, b, FND, 0.12, -0.2, 0.2, G * 0.95, "zZY")
    for y in (0.35, 0.95, 2.4):
        bx("hierro", a, b, y, y + 0.07, -0.03, 0.03, IRON, "zZYy")
    for k in range(23):
        x = a + (b - a) * (k + 0.5) / 23
        bx("hierro", x - 0.018, x + 0.018, 0.12, 2.58, -0.018, 0.018, IRON, "xXzZ")
    for x in (a + 0.05, b - 0.05):
        bx("hierro", x - 0.05, x + 0.05, 0, 2.7, -0.05, 0.05, IRON)


def scroll(cx, cy, r, a0, a1, n=9):
    P = [(cx + r * (1 - 0.55 * k / n) * math.cos(a0 + (a1 - a0) * k / n), cy + r * (1 - 0.55 * k / n) * math.sin(a0 + (a1 - a0) * k / n), 0) for k in range(n + 1)]
    for p, s in zip(P, P[1:]):
        limb("hierro", p, s, 0.035, 0.035, IRON, 4)


def gate():
    """Two leaves under an arched rail, with a crest of scrolls round the royal cypher."""
    top = lambda x: 3.85 + (0.62 * math.cos(min(abs(x) / 1.05, 1) * math.pi / 2) if abs(x) < 1.05 else 0.0)  # noqa: E731
    X = np.linspace(-R + 0.05, R - 0.05, 25)
    for x in X:
        bx("hierro", x - 0.02, x + 0.02, 0.05, top(x), -0.02, 0.02, IRON, "xXzZ")
    for y in (0.1, 0.85, 1.05):
        bx("hierro", -R, R, y, y + 0.07, -0.035, 0.035, IRON, "zZYy")
    for a, b in zip(X, X[1:]):
        limb("hierro", (a, top(a), 0), (b, top(b), 0), 0.06, 0.06, IRON, 4)
    for x in (-R + 0.05, 0, R - 0.05):
        bx("hierro", x - 0.05, x + 0.05, 0.0, top(x), -0.05, 0.05, IRON)
    for q in (-1, 1):
        P = [(q * 0.88, 4.35), (q * 0.7, 4.75), (q * 0.42, 4.95), (q * 0.5, 5.35), (q * 0.2, 5.5), (0, 5.72)]
        for a, b in zip(P, P[1:]):
            limb("hierro", (*a, 0), (*b, 0), 0.04, 0.04, IRON, 4)
        scroll(q * 1.35, 4.12, 0.24, 0 if q > 0 else math.pi, (7.0 if q > 0 else math.pi - 7.0)); scroll(q * 0.55, 5.2, 0.17, 0, q * 6.5); scroll(q * 0.3, 4.72, 0.18, 0, -q * 6.5)
        ball("hierro", q * 1.75, 4.45, 0, 0.08, IRON, 5); limb("hierro", (q * 1.75, 3.9, 0), (q * 1.75, 4.45, 0), 0.03, 0.03, IRON, 4)
    ring("hierro", 0, 5.18, 0.14, 0.2, IRON, 0.0, 10)
    with at(180):
        ring("hierro", 0, 5.18, 0.14, 0.2, IRON, 0.0, 10)
    limb("hierro", (0, 4.4, 0), (0, 5.95, 0), 0.03, 0.02, IRON, 4); ball("hierro", 0, 5.78, 0, 0.09, IRON, 5)


def sphinx(q):
    """A sphinx lying on her stepped granite base, looking outwards."""
    x, y = q * 2.95, 10.62
    a = lambda u: x + q * u  # noqa: E731
    for u0, u1, y0, y1, z in ((-1.0, 1.0, 9.6, 10.3, 1.0), (-0.8, 0.95, 10.3, 10.62, 0.85)):
        bx("sillares", *sorted((a(u0), a(u1))), y0, y1, -z, z, G * 0.94)
    ball("marmol", a(-0.45), y + 0.24, 0, 0.27, M, 8, (1.2, 0.95, 1.15)); limb("marmol", (a(-0.5), y + 0.25, 0), (a(0.45), y + 0.3, 0), 0.23, 0.22, M, 7)
    for z in (-0.17, 0.17):
        limb("marmol", (a(0.3), y + 0.1, z), (a(0.92), y + 0.07, z), 0.1, 0.08, M, 5); limb("marmol", (a(-0.55), y + 0.12, z * 1.6), (a(-0.1), y + 0.08, z * 1.7), 0.12, 0.08, M, 5)
    limb("marmol", (a(0.4), y + 0.2, 0), (a(0.52), y + 0.72, 0), 0.25, 0.17, M, 7); ball("marmol", a(0.55), y + 0.88, 0, 0.16, M, 8, (1, 1.2, 1))
    lat("marmol", [(0.25, 0), (0.23, 0.22), (0.14, 0.4), (0.0, 0.46)], M, 8, a(0.49), 0, y + 0.66)
    limb("marmol", (a(-0.7), y + 0.2, 0.1), (a(-0.3), y + 0.42, 0.3), 0.05, 0.03, M, 4)


def arms():
    """The royal arms with crown and cross on a pedestal, among flags, lances, drums and cannon."""
    bx("sillares", -0.72, 0.72, 11.2, 12.45, -0.62, 0.62, G)
    for s in (0, 180):
        with at(s):
            bx("marmol", -0.45, 0.45, 11.65, 12.15, 0.62, 0.72, S, "xXZYy")
            for q in (-1, 1):
                ball("marmol", q * 0.45, 12.1, 0.68, 0.14, M, 5)
            H = [(0.5 * math.cos(t) * (1 + 0.12 * math.cos(2 * t)), 13.05 + 0.72 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)[:-1]]
            slab("marmol", H, 0.0, 0.26, M, back=False)
            I = [(x * 0.72, 13.05 + (y - 13.05) * 0.74) for x, y in H]
            slab("marmol", I, 0.26, 0.32, M * 0.9, back=False)
            for q in (-1, 1):
                for v in (12.5, 13.55):
                    ball("marmol", q * 0.44, v, 0.12, 0.14, M, 5)
    lat("marmol", [(0.3, 0), (0.46, 0.08), (0.44, 0.24), (0.54, 0.44), (0.4, 0.52), (0.2, 0.62), (0.0, 0.66)], M, 10, 0, 0, 13.78)
    ball("marmol", 0, 14.5, 0, 0.14, M, 7)
    bx("hierro", -0.025, 0.025, 14.6, 15.0, -0.025, 0.025, IRON); bx("hierro", -0.14, 0.14, 14.8, 14.85, -0.025, 0.025, IRON)
    for q in (-1, 1):
        for a, L, z in ((20, 1.75, 0.0), (33, 1.75, 0.3), (33, 1.7, -0.3), (48, 1.75, 0.0), (62, 1.6, 0.25), (62, 1.6, -0.25)):
            s, c = q * math.sin(math.radians(a)), math.cos(math.radians(a))
            p = (q * 0.35, 11.45, z); e = (p[0] + s * L, p[1] + c * L, z)
            limb("marmol", p, e, 0.05, 0.03, M, 4); cone(e[0], e[1] - 0.02, z, 0.06, 0.2, "hierro", IRON, 4)
            f = lambda t: (p[0] + s * L * t, p[1] + c * L * t, z)  # noqa: E731
            limb("marmol", f(0.25), f(0.88), 0.27, 0.12, M * (0.96 if z else 1.0), 5)          # the furled cloth
        for x, y, z, r in ((0.95, 11.5, 0.42, 0.24), (0.95, 11.5, -0.42, 0.24), (1.45, 11.28, 0.2, 0.2), (1.45, 11.28, -0.25, 0.2)):
            ball("marmol", q * x, y, z, r, M, 6)
        limb("marmol", (q * 0.9, 11.4, 0.1), (q * 1.85, 11.25, 0.15), 0.15, 0.12, M, 6)


face()
with at(180):
    face()
body(); gate(); arms(); sphinx(1); sphinx(-1)
bx("empedrado", -2.6, 2.6, FND, 0.02, -2.6, 2.6, (0.80, 0.79, 0.76))
save("Q962107")
