"""
Basílica de Nuestra Señora del Pilar (Q810684), Zaragoza — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The church begun in 1681 to Francisco de Herrera the Younger's design, changed by Ventura Rodríguez (1750–1765); domes finished
in 1872 and the four towers between 1907 and 1961. What is modelled: the great brick hall with its ring of chapels and
balustrades, the eleven domes with their zigzags of glazed tile, and the four towers.

Plan: OpenStreetMap relation 1352311 and its parts. Heights: IGN lidar surface and the heights in OpenStreetMap.
Axes: the front on the Plaza del Pilar faces +Z (209.7°); y = 0 is the square.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q810684"
K.meta(Q, "Basílica del Pilar", 41.6567479, -0.8784981, 209.7, "https://www.openstreetmap.org/relation/1352311 (centre of the outline; the long sides give the heading)",
       [("Francisco de Herrera el Mozo", 1685), ("Ventura Rodríguez", 1785), ("Ricardo Magdalena", 1910)], 1872,
       [("OpenStreetMap relation 1352311 and its building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/relation/1352311"),
        ("Catedral-basílica de Nuestra Señora del Pilar — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral-basílica_de_Nuestra_Señora_del_Pilar_(Zaragoza)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The sculpture of the front is only suggested. Uncertain: the pattern of the tiles, drawn as rings of zigzag.",
       keep=True, ground_at=[-3, 40])
if "--meta" in sys.argv:
    sys.exit()

BR = np.array((0.80, 0.69, 0.55))            # the pale brick of Zaragoza
ST = np.array((0.87, 0.82, 0.73))
TI = np.array((0.74, 0.60, 0.46))
CU = np.array((0.47, 0.55, 0.54))            # the caps of the towers
ZIG = [np.array(c) for c in ((0.30, 0.42, 0.40), (0.86, 0.82, 0.70), (0.72, 0.56, 0.30), (0.25, 0.35, 0.50))]
X0, X1, Z0, Z1 = -68.6, 62.5, -35.9, 33.5
HX0, HX1, HZ0, HZ1 = -60.6, 54.4, -27.9, 25.5
K.site(Q)
rng = np.random.default_rng(1681)

# ── The ring of chapels ───────────────────────────────────────────────────────
H = 16.2
NS = [-52.8, -44.8, -36.9, -29.0, -21.2, -12.9, 5.9, 14.9, 23.0, 30.9, 38.9, 46.7]
with A.at(0, 0, Z1):
    w0 = -56.0
    us = [u for u in (-50.0, -37.0, -21.0, 14.5, 30.5, 43.5)]
    al = [A.op(u, 2.6, 5.2, 10.6, 1.3) for u in us] + [A.op(u, 3.2, 0.2, 5.6, 0) for u in (-11.0, 4.4)]
    A.wall("ladrillo", -58.5, 52.4, -1.5, H, BR, 0, al)
    for o in al:
        A.recess("arenisca", o, 0.6, ST, K.GLASS if o[2] > 1 else K.WOOD, 0, pmat="glass" if o[2] > 1 else "madera")
        A.band("arenisca", o, 0.4, ST, 0.12, foot=True)
    for u in (-57.5, -44, -42, -31, -29, -15.5, -13.7, 7.2, 9.0, 21, 22.8, 37, 38.8, 50.8):
        A.bx("arenisca", u - 0.75, u + 0.75, -1.5, H, 0, 0.5, ST, "xXZ")
    # the central portico: giant columns and a pediment
    for u in (-10.9 - 2.7, -8.6, -5.6, -0.9, 2.1, 7.0):
        A.column("arenisca", u, 1.0, 0.4, 13.4, 0.62, ST, "corinthian", 10)
    A.bx("arenisca", -14.6, 8.0, -1.5, 0.4, 0, 1.9, ST, "xXZY")
    A.bx("arenisca", -14.6, 8.0, 13.4, 15.2, 0, 1.8, ST, "xXZYy")
    A.cornice("arenisca", -14.9, 8.3, 15.2, 0.9, 0.7, ST, 1.8, True)
    A.add("arenisca", [(-9.5, 16.1, 1.6), (2.9, 16.1, 1.6), (-3.3, 19.4, 1.6)], ST, (0, 0, 1))
    for s in (-1, 1):
        A.add("arenisca", [(-3.3 + s * 6.8, 16.1, 2.1), (-3.3, 19.9, 2.1), (-3.3, 19.9, 0), (-3.3 + s * 6.8, 16.1, 0)], ST, (s, 2, 0))
        A.add("arenisca", [(-3.3 + s * 6.8, 16.1, 2.1), (-3.3, 19.9, 2.1), (-3.3, 19.4, 2.1), (-3.3 + s * 6.2, 16.1, 2.1)], ST, (0, 0, 1))
with A.at(180, -3, Z0):                                       # towards the Ebro
    K.facade(111, -2.5, H, [K.row(5.0, 2.2, 5.0, 9.2, "round")], BR, "ladrillo", ST)
    for u in np.arange(-50.6, 51, 9.2):
        A.bx("ladrillo", u - 0.7, u + 0.7, -2.5, H, 0, 0.45, BR * 1.05, "xXZ")
for s, x in ((1, X1), (-1, X0)):
    with A.at(90 * s, x, -1.2):
        K.facade(49.5, -2, H, [K.row(5.0, 2.2, 5.0, 8.0, "round")], BR, "ladrillo", ST)
        for u in np.arange(-20, 21, 8.0):
            A.bx("ladrillo", u - 0.7, u + 0.7, -2, H, 0, 0.45, BR * 1.05, "xXZ")
        A.bx("arenisca", -4, 4, -2, 9.5, 0, 0.9, ST, "xXZY")
        A.flat("madera", A.shape(A.op(0, 3.4, 0, 6.5, 1.7)), K.WOOD, 0.95)
OUT = K.rc(X0, X1, Z0, Z1)
for a, b, L in A.sides(OUT):
    with A.side(a, b):
        A.cornice("arenisca", -L / 2 + 8, L / 2 - 8, H - 0.9, 0.9, 0.9, ST)
        A.balustrade("arenisca", -L / 2 + 10.3, L / 2 - 10.3, H, 1.3, ST, 0.15, 1.6)
        n = round(L / 8)
        for i in range(1, n):
            u = -L / 2 + L * i / n
            if abs(u) < L / 2 - 11:
                A.lat("arenisca", [(0.32, H + 1.3), (0.42, H + 1.7), (0.2, H + 2.1), (0.3, H + 2.9), (0.14, H + 3.3), (0.0, H + 3.6)], ST, 7, u, 0)
A.deck("teja", OUT, H - 0.2, TI, [K.rc(HX0, HX1, HZ0, HZ1)])
for z, s in ((29.5, 1), (-31.9, -1)):                         # the spurs over the chapel walls and the small lanterns
    for x in (-44.9, -29.2, -13.3, 6.4, 21.8, 37.3):
        for d in (-1.1, 1.1):
            A.bx("ladrillo", x + d - 0.45, x + d + 0.45, H - 0.3, 20.5, min(z - 3.6, z + 3.6), max(z - 3.6, z + 3.6), BR, "xXzZ")
            A.up("teja", [(x + d - 0.55, 20.2, z + s * 3.8), (x + d + 0.55, 20.2, z + s * 3.8), (x + d + 0.55, 23.2, z - s * 3.8), (x + d - 0.55, 23.2, z - s * 3.8)], TI)
            A.add("ladrillo", [(x + d - 0.45, 20.2, z + s * 3.6), (x + d + 0.45, 20.2, z + s * 3.6), (x + d + 0.45, 20.5, z + s * 3.6), (x + d - 0.45, 20.5, z + s * 3.6)], BR, (0, 0, s))
    for x in (-36.5, -21.3, 14.2, 30.2):
        A.prism("ladrillo", 1.9, 1.9, H - 0.3, H + 2.2, BR, 12, x, z)
        K.dome(x, z, H + 2.2, 1.95, 1.3, TI, "teja", 0, seg=12, fin=0)

# ── The hall ──────────────────────────────────────────────────────────────────
E = 26.5
HALL = K.rc(HX0, HX1, HZ0, HZ1)
for i, (a, b, L) in enumerate(A.sides(HALL)):
    with A.side(a, b):
        K.facade(L, H - 0.3, E, [K.row(18.6, 2.6, 4.2, 7.9 if L > 80 else 8.6, "seg")], BR, "ladrillo", ST)
        A.cornice("arenisca", -L / 2 - 0.4, L / 2 + 0.4, E - 0.9, 0.9, 0.8, ST)
K.hip_roof(HALL, E, 5.4, TI, "teja", 0.5, slope=0.22)


def tiled(x, z, rx, rz, y0, yw, h, seg, lantern, k=5):
    """An elliptical dome on an octagonal drum: bands of zigzag tiles and a slender lantern."""
    P = [(x + rx * p[0], z + rz * p[1]) for p in K.octagon(0, 0, 1.0)]
    for a, b, L in A.sides(P):
        with A.side(a, b):
            o = A.op(0, L * 0.38, yw - 5.6, yw - 1.6, L * 0.19)
            A.wall("ladrillo", -L / 2, L / 2, y0, yw, BR, 0, [o])
            A.recess("arenisca", o, 0.4, ST, K.GLASS, 0, pmat="glass")
            A.band("arenisca", o, 0.28, ST, 0.06)
            A.bx("arenisca", -L / 2, -L / 2 + 0.5, y0, yw, 0, 0.3, ST, "XZ")
            A.bx("arenisca", L / 2 - 0.5, L / 2, y0, yw, 0, 0.3, ST, "xZ")
            A.cornice("arenisca", -L / 2 - 0.3, L / 2 + 0.3, yw - 0.7, 0.7, 0.7, ST)
    T = np.linspace(0, math.pi / 2 * 0.9, k + 1)
    n = seg
    for i in range(k):
        for j in range(n):
            a0, a1 = 2 * math.pi * j / n, 2 * math.pi * (j + 1) / n
            am = (a0 + a1) / 2
            R = [(math.cos(T[i]), yw + h * math.sin(T[i])), (math.cos(T[i + 1]), yw + h * math.sin(T[i + 1]))]
            p = lambda q, t: (x + rx * q[0] * math.sin(t), q[1], z + rz * q[0] * math.cos(t))  # noqa: E731
            c0, c1 = ZIG[i % 2], ZIG[(i + 1) % 2 if i != 2 else 2]
            nn = (math.sin(am), 0.6, math.cos(am))
            A.add("tejas_vidriadas", [p(R[0], a0), p(R[0], a1), p(R[1], am)], c0, nn)
            A.add("tejas_vidriadas", [p(R[0], a0), p(R[1], am), p(R[1], a0)], c1, nn)
            A.add("tejas_vidriadas", [p(R[0], a1), p(R[1], a1), p(R[1], am)], c1, nn)
    yt = yw + h * math.sin(T[-1])
    r = max(rx, rz) * math.cos(T[-1]) + 0.25
    A.prism("arenisca", r, r, yt - 0.3, yt + lantern * 0.5, ST, 8, x, z)
    for i in range(8):
        with A.at(45 * i, x, z):
            A.rect("glass", -r * 0.22, r * 0.22, yt + 0.25, yt + lantern * 0.42, K.GLASS, r + 0.02)
    A.lat("lead", [(r * 1.25, yt + lantern * 0.5), (r * 1.05, yt + lantern * 0.66), (r * 0.35, yt + lantern * 0.86), (0, yt + lantern)], CU, 12, x, z)
    K.cross(x, z, yt + lantern, 1.6)


for x in (-53.1, -20.9, 14.9, 46.7):
    for z in (-20.1, 18.0):
        tiled(x, z, 7.7, 7.7, E - 2, 34.3, 6.0, 20, 5.0)
for x in (-36.0, 30.6):
    tiled(x, -1.0, 7.9, 10.4, E, 39.0, 7.0, 24, 6.0)

# the central dome: lead on a tall round drum
CX, CZ = -3.3, -1.0
P = K.octagon(CX, CZ, 10.7, n=16)
for a, b, L in A.sides(P):
    with A.side(a, b):
        o = A.op(0, L * 0.5, 35.5, 41.5, L * 0.25)
        A.wall("ladrillo", -L / 2, L / 2, E + 1, 45.0, BR, 0, [o])
        A.recess("arenisca", o, 0.5, ST, K.GLASS, 0, pmat="glass")
        A.band("arenisca", o, 0.3, ST, 0.06)
        A.bx("arenisca", L / 2 - 0.45, L / 2 + 0.45, E + 1, 45, 0, 0.45, ST, "xXZ")
        A.cornice("arenisca", -L / 2 - 0.3, L / 2 + 0.3, 44.0, 1.0, 0.9, ST)
K.dome(CX, CZ, 45.0, 10.6, 12.5, (0.60, 0.63, 0.66), "lead", 16, seg=32, lantern=8.5, lc=ST, fin=2.4)


# ── The towers ────────────────────────────────────────────────────────────────
def belfry(x, z):
    with A.at(0, x, z):
        h = 5.05
        for k in range(4):
            with A.at(90 * k):
                with A.at(0, 0, h):
                    al = [A.op(0, 1.7, y, y + 3.6, 0.85) for y in (20.5, 29.0, 37.5)] + [A.op(0, 1.7, 6, 9.6, 0.85)]
                    A.wall("ladrillo", -h, h, -2.5, 47.0, BR, 0, al)
                    for o in al:
                        A.recess("arenisca", o, 0.5, ST, K.DARK * 1.3, 0, pmat="stone")
                        A.band("arenisca", o, 0.3, ST, 0.06, foot=True)
                    for s in (-1, 1):
                        A.bx("arenisca", s * (h - 0.75) - 0.75, s * (h - 0.75) + 0.75, -2.5, 47, 0, 0.35, ST, "xXZ")
                    for y in (16.2, 26.6, 35.2, 45.6):
                        A.cornice("arenisca", -h - 0.5, h + 0.5, y, 1.1, 0.8, ST)
                    A.balustrade("arenisca", -h - 0.3, h + 0.3, 47.0, 1.4, ST, 0.4, 1.3)
                for s in (-1, 1):
                    A.pinnacle("arenisca", h - 0.2, h - 0.2, 47.0, 0.55, 4.5, ST) if s > 0 else None
        A.deck("losas", K.rc(-h, h, -h, h), 47.0, ST)

        def lantern(r, y0, y1, oy, oh):
            for a, b, L in A.sides(K.octagon(0, 0, r)):
                with A.side(a, b):
                    o = A.op(0, L * 0.46, oy, oy + oh, L * 0.23)
                    A.wall("ladrillo", -L / 2, L / 2, y0, y1, BR, 0, [o])
                    A.recess("arenisca", o, 0.7, ST, K.DARK, 0, pmat="stone")
                    A.band("arenisca", o, 0.25, ST, 0.06)
                    for s in (-1, 1):
                        A.bx("arenisca", s * (L / 2 - 0.35) - 0.35, s * (L / 2 - 0.35) + 0.35, y0, y1, 0, 0.3, ST, "xXZ")
                    A.cornice("arenisca", -L / 2 - 0.3, L / 2 + 0.3, y1 - 0.9, 0.9, 0.8, ST)
        lantern(4.3, 47.0, 61.0, 50.0, 7.0)
        A.prism("losas", 4.9, 4.9, 60.9, 61.05, ST, 8)
        lantern(3.1, 61.0, 70.0, 62.6, 5.0)
        A.lat("lead", [(4.0, 70.0), (4.2, 70.9), (3.6, 72.6), (2.2, 74.6), (1.35, 75.6), (1.3, 76.6), (1.75, 77.8), (1.5, 79.0), (0.75, 80.6), (0.5, 84.0), (0.0, 90.0)], CU, 16)
        A.lat("lead", [(0.0, 86.0), (0.45, 86.4), (0.0, 86.8)], CU, 8)
        K.cross(0, 0, 89.8, 2.6)


for x in (-63.55, 57.4):
    for z in (-30.85, 28.5):
        belfry(x, z)
A.save(Q, footprint=K.rc(X0 - 1, X1 + 1, Z0 - 1, Z1 + 3))
