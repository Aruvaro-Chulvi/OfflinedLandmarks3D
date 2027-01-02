"""
La Seo, Catedral del Salvador (Q2196869), Zaragoza — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The cathedral of Zaragoza, raised on the great mosque from the 12th to the 18th century. What is modelled: the hall of five naves
under one low roof, the lantern tower of the crossing, the apse, the Mudéjar wall of the Parroquieta with its bricks and tiles, the
classical front and the Baroque bell tower of Gianbattista Contini.

Plan: OpenStreetMap relation 1352133 and its parts. Heights: IGN lidar. Axes: the front on the square faces +Z (323.4°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2196869"
K.meta(Q, "La Seo de Zaragoza", 41.65462, -0.8758, 323.4, "https://www.openstreetmap.org/relation/1352133 (the walls of the hall give the heading)",
       [("Gianbattista Contini", 1723), ("Julián Yarza", 1785)], 1767,
       [("OpenStreetMap relation 1352133 and its building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/relation/1352133"),
        ("Catedral del Salvador (Zaragoza) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_del_Salvador_(Zaragoza)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The interlaced bricks of the Mudéjar wall are drawn as bands of lozenges. Uncertain: the heights of the upper bodies of the tower.",
       keep=True, ground_at=[-5, 56])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
BR = np.array((0.72, 0.58, 0.44))
ST = np.array((0.86, 0.81, 0.72))
TI = np.array((0.68, 0.55, 0.43))
GR, BL, WH = np.array((0.25, 0.42, 0.36)), np.array((0.25, 0.36, 0.52)), np.array((0.88, 0.85, 0.76))

# ── The hall and the chapels round it ─────────────────────────────────────────
E = 21.5
HALL = K.rc(-30.6, 22.0, -21.0, 30.7)
K.block(HALL, E, [K.row(16.4, 1.9, 3.2, 8.4, "round")], BR, "ladrillo", ST, roof=7.6, rcol=TI, plinth=0, over=0.6)
K.block([(-48.8, 11.2), (-30.6, 11.2), (-30.6, 30.7), (-22.0, 30.7), (-22.0, 43.6), (-45.9, 43.2), (-47.9, 41.7)], 18.6, [], BR, "ladrillo", ST, roof=4.4, rcol=TI, plinth=0)
K.block([(-22.0, 30.7), (27.0, 30.7), (27.0, 36.0), (19.2, 36.0), (17.9, 43.4), (-22, 43.4)], 12.6, [K.row(5.5, 1.4, 2.6, 7.0, "round")], BR, "ladrillo", ST, roof=2.4, rcol=TI, plinth=0, no={0: [(-30, 30)]})
K.block(K.rc(22.0, 27.0, -27.2, 30.7), 12.2, [K.row(6.0, 1.4, 2.4, 7.0, "round")], BR, "ladrillo", ST, roof=1.4, rcol=TI, plinth=0)
K.block(K.rc(-31.0, 22.0, -27.8, -21.0), 13.0, [K.row(5.0, 1.4, 2.4, 7.0, "round")], BR, "ladrillo", ST, roof=1.6, rcol=TI, plinth=0)
for z, s in ((33.0, 1), (-23.0, -1)):                         # the spurs of the chapels and their lanterns
    for x in (-17.0, -8.5, 0.0, 8.5, 17.0):
        A.bx("ladrillo", x - 0.5, x + 0.5, 12, 19.0, min(z - s * 2.4, z + s * 2.0), max(z - s * 2.4, z + s * 2.0), BR, "xXzZY")
    for x in (-12.7, -4.2, 4.2, 12.7):
        A.prism("ladrillo", 1.6, 1.6, 12.6, 16.6, BR, 8, x, z + s * 3)
        K.dome(x, z + s * 3, 16.6, 1.7, 1.2, TI, "teja", 0, seg=12, fin=0)

# ── The apse and the sacristies towards the east ──────────────────────────────
AP = [(-39.0, -3.0), (-45.5, -2.0), (-50.0, 2.4), (-50.2, 8.6), (-46.6, 12.6), (-39.0, 12.6)]
for (a, b, L) in list(A.sides(AP)):
    with A.side(a, b):
        K.facade(L, -1.5, 25.0, [K.row(15.0, 1.3, 5.2, 3.2, "pt")], BR, "ladrillo", ST)
        for y in (4.0, 12.8, 21.2):
            A.bx("ladrillo", -L / 2, L / 2, y, y + 0.4, 0, 0.25, BR * 1.08, "ZYy")
        A.buttress("ladrillo", -L / 2, 0.7, [(0.9, -1.5, 23.5)], BR)
        A.cornice("ladrillo", -L / 2, L / 2, 24.3, 0.7, 0.6, BR * 1.05)
K.hip_roof(AP, 25.0, 2.6, TI, "teja", 0.6)
K.block([(-50.3, -45.0), (-31.2, -45.2), (-31.2, -2.6), (-50.0, -2.4)], 18.8, [K.row(5.0, 1.4, 2.5, 5.0), K.row(11.5, 1.4, 2.5, 5.0)], BR, "ladrillo", ST, roof=4.0, rcol=TI, plinth=0)
K.block([(-63.8, -18.9), (-50.2, -20.1), (-50.2, -2.4), (-63.2, -1.8)], 17.0, [K.row(4.5, 1.3, 2.4, 4.4), K.row(10.8, 1.3, 2.4, 4.4)], BR, "ladrillo", ST, roof=3.0, rcol=TI, plinth=0)

# ── The Mudéjar wall of the Parroquieta (north-east) ──────────────────────────
with A.side((-48.8, 11.2), (-47.9, 41.7)):
    L = 30.5
    for y0, y1, step, c in ((5.0, 7.4, 1.7, GR), (12.6, 15.0, 1.5, BL), (15.5, 17.4, 1.5, GR)):
        A.rect("tejas_vidriadas", -L / 2 + 0.6, L / 2 - 0.6, y0 - 0.25, y1 + 0.25, WH * 0.96, 0.05)
        n = int((L - 1.4) / step)
        for i in range(n):
            u = -L / 2 + 0.9 + step * (i + 0.5)
            m = (y0 + y1) / 2
            A.flat("tejas_vidriadas", [(u, y0), (u + step * 0.48, m), (u, y1), (u - step * 0.48, m)], c if i % 2 else BL * 0.5 + GR * 0.5, 0.08)
            A.flat("ladrillo", [(u, m - 0.4), (u + step * 0.2, m), (u, m + 0.4), (u - step * 0.2, m)], BR, 0.11)
    for y in (4.5, 7.8, 12.1, 17.9):
        A.bx("ladrillo", -L / 2, L / 2, y, y + 0.3, 0, 0.22, BR * 1.08, "ZYy")
    for i in range(5):
        o = A.op(-L / 2 + 3.2 + i * 6.0, 1.9, 8.4, 11.9, 1.5)
        A.flat("glass", A.shape(o), K.GLASS, 0.05)
        A.band("ladrillo", o, 0.4, BR * 1.1, 0.14, foot=True)
    for i in range(14):                                       # a blind arcade at the foot
        o = A.op(-L / 2 + 1.6 + i * 2.1, 1.3, 1.0, 4.0, 0.9)
        A.band("ladrillo", o, 0.22, BR * 1.1, 0.1, foot=True)

# ── The lantern tower ─────────────────────────────────────────────────────────
CX, CZ = -34.6, 4.3
for r, y0, y1, w in ((6.3, 17, 31.5, 2.0), (4.7, 31.5, 40.5, 1.5)):
    for a, b, L in A.sides(K.octagon(CX, CZ, r)):
        with A.side(a, b):
            o = A.op(0, w, y1 - 7.0, y1 - 1.9, w * 0.8)
            A.wall("ladrillo", -L / 2, L / 2, y0, y1, BR, 0, [o])
            A.window("ladrillo", o, 0.5, BR * 1.08, K.GLASS, lights=2, t=0.14, n=3)
            A.cornice("ladrillo", -L / 2 - 0.2, L / 2 + 0.2, y1 - 0.6, 0.6, 0.5, BR * 1.08)
            A.buttress("ladrillo", -L / 2, 0.55, [(1.1, y0, y1 - 2.4), (0.6, y1 - 2.4, y1)], BR)
    if r > 5:
        A.lat("teja", [(6.9, 31.4), (4.5, 33.0)], TI, 8, CX, CZ)
        for p in K.octagon(CX, CZ, 6.6):
            A.pinnacle("arenisca", p[0], p[1], 31.5, 0.4, 3.0, ST)
A.lat("teja", [(5.3, 40.4), (0.0, 44.4)], TI, 8, CX, CZ)
A.prism("arenisca", 0.8, 0.8, 43.4, 45.6, ST, 8, CX, CZ)
A.lat("teja", [(1.1, 45.6), (0, 47.4)], TI, 8, CX, CZ)
K.cross(CX, CZ, 47.2, 1.8)

# ── The front on the square ───────────────────────────────────────────────────
F0, F1, Z = -11.0, 7.2, 49.6
with A.at(0, (F0 + F1) / 2, Z):
    h = (F1 - F0) / 2
    A.wall("arenisca", -h, h, -1.5, 16.0, ST, 0, [])
    for u in (-h + 0.9, -3.4, 3.4, h - 0.9):
        A.bx("arenisca", u - 0.7, u + 0.7, -1.5, 13.6, 0, 0.55, ST * 1.04, "xXZ")
        A.bx("arenisca", u - 0.9, u + 0.9, 12.7, 13.6, 0, 0.75, ST * 1.06, "xXZy")
    A.cornice("arenisca", -h - 0.3, h + 0.3, 13.6, 1.5, 1.1, ST)
    A.slab("arenisca", [(-h, 15.1), (h, 15.1), (0, 19.0)], -0.5, 0.9, ST * 1.03)
    for u, w, t in ((-6.2, 2.0, 4.2), (0, 3.0, 6.0), (6.2, 2.0, 4.2)):
        K.door(u, w, t, ST * 1.05, y=0.0, frame=0.5, kind="round" if u == 0 else "sq")
        o = A.op(u, w * 0.75, t + 2.6, t + 5.4, 0.0 if u else w * 0.37)
        A.flat("stone", A.shape(o), K.DARK * 1.5, 0.05)
        A.band("arenisca", o, 0.35, ST * 1.06, 0.12, foot=True)
        A.person("arenisca", u, t + 2.8, 0.45, 2.0, ST * 1.05)
for s, x in ((-90, F0), (90, F1)):
    with A.at(s, x, Z - 4.2):
        A.rect("arenisca", -4.2, 4.2, -1.5, 16.0, ST, 0)
K.gable_roof(F0, F1, 41.0, Z, 15.6, 3.2, TI, "teja", "z", 0.2)

# ── The bell tower ────────────────────────────────────────────────────────────
TX, TZ = -16.9, 44.1


def stage(ring, y0, y1, c, win, pil=0.6, mat="ladrillo"):
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            al = [] if not win or L < win[0] + 1.2 else [A.op(0, win[0], y0 + win[1], y0 + win[1] + win[2], win[0] / 2)]
            A.wall(mat, -L / 2, L / 2, y0, y1, c, 0, al)
            for o in al:
                A.recess("arenisca", o, 0.7, ST, K.DARK, 0, pmat="stone")
                A.band("arenisca", o, 0.35, ST, 0.08, foot=True)
            for s in (-1, 1):
                A.bx("arenisca", s * (L / 2 - pil / 2) - pil / 2, s * (L / 2 - pil / 2) + pil / 2, y0, y1 - 1.2, 0, 0.35, ST, "xXZ")
            A.cornice("arenisca", -L / 2 - 0.5, L / 2 + 0.5, y1 - 1.2, 1.2, 0.95, ST)
    A.deck("losas", A.grow(ring, 0.9), y1, ST)


def chamfer(r, k):
    return [(TX + x * r, TZ + z * r) for x, z in ((-1, -k), (-k, -1), (k, -1), (1, -k), (1, k), (k, 1), (-k, 1), (-1, k))]


stage(chamfer(5.8, 0.82), -1.5, 26.0, BR, (2.0, 17.0, 4.4), 0.9)
stage(chamfer(5.1, 0.78), 26.0, 40.0, BR, (2.3, 4.0, 6.0), 0.8)
stage(chamfer(4.4, 0.66), 40.0, 53.0, BR * 1.03, (2.5, 3.2, 6.6), 0.7)
for s in (-1, 1):
    for q in (-1, 1):
        A.person("arenisca", TX + s * 4.2, 40.0, TZ + q * 4.2, 3.0, ST * 1.05)
        A.person("arenisca", TX + s * 3.6, 53.0, TZ + q * 3.6, 2.6, ST * 1.05)
stage(K.octagon(TX, TZ, 3.2), 53.0, 62.5, BR * 1.03, (1.3, 2.4, 4.6), 0.35)
A.lat("lead", [(4.1, 62.5), (4.3, 63.4), (3.9, 65.2), (2.6, 67.2), (1.5, 68.4), (1.2, 70.0), (1.2, 72.6), (1.6, 72.9), (1.2, 74.4), (0.45, 76.2), (0.3, 80.0), (0.0, 84.5)], (0.40, 0.43, 0.44), 16, TX, TZ)
A.ball("gilt", TX, 84.6, TZ, 0.45, (0.72, 0.58, 0.26))
K.cross(TX, TZ, 85.0, 2.6)
A.save(Q, footprint=[(-50.5, 44), (-50.6, -2), (-64, -2), (-64, -19), (-50.5, -20), (-50.5, -45.3), (-31, -45.3), (-31, -28.2), (27.3, -27.6), (27.3, 36.3), (18, 43.8), (7.6, 50), (-24, 50.5)])
