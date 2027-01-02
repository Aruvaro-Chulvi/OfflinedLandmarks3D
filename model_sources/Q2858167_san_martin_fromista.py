"""
San Martín de Tours (Q2858167), Frómista — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The model church of the Romanesque of the Way of Saint James, 1066: three naves, three apses, the octagonal lantern over the crossing, two round
turrets on the front and more than three hundred carved corbels under its eaves.

Plan: OpenStreetMap way 378368403. Heights: IGN lidar. Axes: the west front faces +Z (241.2°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2858167"
K.meta(Q, "San Martín de Tours de Frómista", 42.266751, -4.4068956, 241.2, "https://www.openstreetmap.org/way/378368403", [("Manuel Aníbal Álvarez", 1930)], 1066,
       [("OpenStreetMap way 378368403 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/378368403"),
        ("Iglesia de San Martín de Tours (Frómista) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Iglesia_de_San_Martín_de_Tours_(Frómista)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TI = np.array((0.78, 0.66, 0.48)), np.array((0.86, 0.75, 0.57)), np.array((0.62, 0.48, 0.37))
M = "sillares"
C = -0.45                                                     # the axis of the church


def corbels(L, y, step=0.75):
    A.cornice("arenisca", -L / 2, L / 2, y, 0.3, 0.42, LT)
    n = int(L / step)
    for i in range(n):
        u = (i - (n - 1) / 2) * step
        A.bx("arenisca", u - 0.1, u + 0.1, y - 0.32, y, 0, 0.3, LT * 0.97, "xXZy")


def wall(L, y0, y1, us=(), w=0.85, sill=5.0, h=2.3, check=()):
    """A wall with its round windows on small columns, the chequered courses and the corbel table."""
    al = [A.op(u, w, sill, sill + h, w / 2) for u in us]
    A.wall(M, -L / 2, L / 2, y0, y1, ST, 0, al)
    for u, *_ in al:
        o = A.op(u, w, sill, sill + h, w / 2)
        A.recess(M, o, 0.45, LT, K.DARK * 1.4, pmat="stone")
        A.band("dovelas", (u, w + 0.5, sill, sill + h + 0.25, w / 2 + 0.25), 0.3, LT, 0.1)
        for s in (-1, 1):
            A.column("arenisca", u + s * (w / 2 + 0.17), 0.12, sill, sill + h - w / 2, 0.1, LT, "corinthian", 6)
    for y in check:
        A.bx("arenisca", -L / 2, L / 2, y, y + 0.22, 0, 0.13, LT, "ZYy")
    corbels(L, y1 - 0.3)


X0, X1 = C - 8.3, C + 8.3
# ── Aisles, nave and transept ─────────────────────────────────────────────────
for s, x in ((1, X1), (-1, X0)):
    with A.side((x, 16.4), (x, -0.4)) if s > 0 else A.side((x, -0.4), (x, 16.4)):
        wall(16.8, -2, 8.0, (-6.2, -2.0, 2.2) if s > 0 else (-2.2, 2.0, 6.2), check=(4.6, 6.3))
        for u in (-4.1, 0.1, 4.3):
            A.buttress(M, u * s, 0.45, [(0.55, -2, 7.6)], ST)
        K.door(6.6 * s if s > 0 else -6.6, 1.5, 3.0, LT, y=0.1, frame=0.5, kind="round") if s > 0 else None
    P = sorted((x + 0.4 * s, C + 3.3 * s))
    hi, lo = 9.9, 8.0
    A.up("teja", [(P[0], hi if s > 0 else lo, -0.4), (P[1], lo if s > 0 else hi, -0.4), (P[1], lo if s > 0 else hi, 16.8), (P[0], hi if s > 0 else lo, 16.8)], TI)
    with A.side((C + 3.3 * s, 16.4), (C + 3.3 * s, -0.4)) if s > 0 else A.side((C + 3.3 * s, -0.4), (C + 3.3 * s, 16.4)):
        A.rect(M, -8.4, 8.4, 9.5, 10.6, ST)
K.gable_roof(C - 3.3, C + 3.3, -0.4, 16.4, 10.6, 1.9, TI, "teja", "z", 0.35, ends=ST)
for s, x in ((1, X1 + 0.35), (-1, X0 - 0.35)):
    with A.side((x, -0.4), (x, -7.4)) if s > 0 else A.side((x, -7.4), (x, -0.4)):
        wall(7.0, -2, 11.0, (0,), 1.0, 7.0, 2.6, check=(4.6, 6.6))
        for u in (-3.0, 3.0):
            A.buttress(M, u, 0.5, [(0.55, -2, 9.6)], ST)
        A.slab(M, [(-3.5, 11.0), (3.5, 11.0), (0, 12.9)], -0.3, 0.0, ST)
for z, a in ((-0.4, 0), (-7.4, 180)):
    with A.at(a, C, z):
        for s in (-1, 1):
            A.wall(M, *sorted((s * 3.3, s * 8.65)), -2, 11.0, ST)
            A.cornice("arenisca", *sorted((s * 3.3, s * 8.65)), 10.7, 0.3, 0.42, LT)
K.gable_roof(X0 - 0.35, X1 + 0.35, -7.4, -0.4, 11.0, 1.9, TI, "teja", "x", 0.35, ends=ST)
# ── The octagonal lantern ─────────────────────────────────────────────────────
O = K.octagon(C, -3.9, 3.9)
A.deck(M, K.rc(C - 3.9, C + 3.9, -7.8, 0), 12.4, ST)
for a, b, L in A.sides(O):
    with A.side(a, b):
        wall(L, 10.0, 16.6, (0,), 0.8, 13.2, 1.9, check=(12.9,))
        A.column("arenisca", -L / 2, 0.0, 12.9, 16.2, 0.16, LT, "corinthian", 6)
K.hip_roof(O, 16.6, 1.9, TI, "teja", 0.45)
A.ball("arenisca", C, 18.6, -3.9, 0.22, LT, 6)
# ── The three apses ───────────────────────────────────────────────────────────
for cx, r, zc, y1, n, h in ((C, 3.35, -10.0, 9.6, 3, 2.3), (C - 5.9, 2.35, -8.6, 7.6, 3, 1.8), (C + 5.9, 2.35, -8.6, 7.6, 3, 1.8)):
    t = np.linspace(0, np.pi, 13)
    P = [(cx + r, -7.4)] + [(cx + r * np.cos(k), zc - r * np.sin(k)) for k in t] + [(cx - r, -7.4)]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        with A.side(a, b):
            win = i in (2, 6, 7, 11) and False
            A.wall(M, -L / 2, L / 2, -2, y1, ST)
            corbels(L, y1 - 0.3, max(L * 0.99, 0.5) if L < 1.1 else 0.6)
            for y in (3.4, y1 - 2.9):
                A.bx("arenisca", -L / 2, L / 2, y, y + 0.22, 0, 0.14, LT, "ZYy")
    for k in (np.pi * 0.2, np.pi / 2, np.pi * 0.8):
        with A.at(90 + np.degrees(k), cx, zc):
            o = A.op(0, 0.7, 3.9, 3.9 + h, 0.35)
            A.flat("stone", A.shape(o), K.DARK * 1.4, r + 0.03)
            A.band("dovelas", (0, 1.1, 3.9, 4.15 + h, 0.55), 0.3, LT, r + 0.14)
            for s in (-1, 1):
                A.column("arenisca", s * 0.52, r + 0.1, 3.9, 3.9 + h - 0.35, 0.1, LT, "corinthian", 6)
    for k in (np.pi * 0.35, np.pi * 0.65):
        with A.at(90 + np.degrees(k), cx, zc):
            A.column("arenisca", 0, r + 0.08, -1, y1 - 0.5, 0.2, LT, "corinthian", 7)
    A.fan("teja", [(cx + (x - cx) * 1.13, zc + (z - zc) * 1.13 if z < zc else z) for x, z in P], y1, (cx, y1 + 1.7, -7.45), TI)
# ── The west front ────────────────────────────────────────────────────────────
with A.at(0, C, 16.4):
    A.wall(M, -8.3, 8.3, -2, 8.0, ST)
    A.slab(M, [(-8.3, 8.0), (8.3, 8.0), (3.3, 10.6), (0, 12.6), (-3.3, 10.6)], -0.4, 0.0, ST)
    K.door(0, 1.9, 3.5, LT, y=0.1, frame=0.5, kind="round", out=0.25)
    A.band("dovelas", A.op(0, 3.1, 0.1, 4.2, 1.55), 0.4, LT, 0.12, foot=True)
    for u in (-3.3, 3.3):
        A.buttress(M, u, 0.5, [(0.6, -2, 9.4)], ST)
    for y in (4.9, 8.0):
        A.bx("arenisca", -8.3, 8.3, y, y + 0.22, 0, 0.14, LT, "ZYy")
    for u, y in ((0, 7.0), (-5.4, 5.2), (5.4, 5.2)):
        o = A.op(u, 0.9, y, y + 2.3, 0.45)
        A.flat("stone", A.shape(o), K.DARK * 1.4, 0.03)
        A.band("dovelas", o, 0.35, LT, 0.12, foot=True)
for x in (C - 8.0, C + 7.4):
    for y0, y1, r in ((-2, 4.9, 1.95), (4.9, 9.6, 1.85), (9.6, 13.4, 1.75)):
        A.prism(M, r, r, y0, y1, ST, 16, x, 17.1)
        A.prism("arenisca", r + 0.16, r + 0.16, y1 - 0.25, y1, LT, 16, x, 17.1)
    for k in range(8):
        with A.at(45 * k, x, 17.1):
            o = A.op(0, 0.5, 10.8, 12.6, 0.25)
            A.flat("stone", A.shape(o), K.DARK, 1.78)
            A.bx("arenisca", -0.08, 0.08, 13.0, 13.4, 1.7, 2.0, LT, "xXZy")
    A.lat("teja", [(2.15, 13.4), (0, 15.2)], TI, 16, x, 17.1)
A.save(Q, footprint=[(X0 - 1, -8), (-7, -11.3), (-4, -11.5), (-2.5, -13.9), (1.6, -13.9), (3.2, -11.5), (6.5, -11.3), (X1 + 1, -8), (X1 + 1, 15), (9.3, 17.1), (7, 19.4), (-8.5, 19.4), (-10.8, 17.1), (X0 - 1, 15)])
