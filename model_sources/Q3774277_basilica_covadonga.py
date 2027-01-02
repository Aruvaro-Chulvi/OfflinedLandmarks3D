"""
Basílica de Santa María la Real de Covadonga (Q3774277) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The neo-Romanesque basilica of pink limestone raised between 1877 and 1901 on the Cueto hill, in the mountains where the kingdom of Asturias
began: two towers with stone spires, three naves, the transept and the apses, on its terrace over the valley.

Plan: OpenStreetMap way 94842350. Heights: IGN lidar. Axes: the front faces +Z (282°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q3774277"
K.meta(Q, "Basílica de Covadonga", 43.3089087, -5.0538047, 282, "https://www.openstreetmap.org/way/94842350 (middle of the front)",
       [("Roberto Frassinelli", 1887), ("Federico Aparici", 1917)], 1901,
       [("OpenStreetMap way 94842350 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/94842350"),
        ("Basílica de Santa María la Real de Covadonga — Wikipedia (es)", "https://es.wikipedia.org/wiki/Basílica_de_Santa_María_la_Real_de_Covadonga")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the height of the spires and the walls of the terrace on the valley side.",
       keep=True, ground_at=[0, 6], seat_steps=False)
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
PK, ST, TI = np.array((0.80, 0.63, 0.55)), np.array((0.86, 0.74, 0.66)), np.array((0.62, 0.36, 0.28))
M = "sillares"
TE = [(-15.5, 9), (18, 9), (18, -24), (20, -40), (13, -56), (-6, -58), (-17, -50), (-18, -24)]
K.curtain(TE, top=1.1, th=0.7, c=ST * 0.85, mat="mamposteria", closed=True, merl=None, walk=0, yin=-0.5, step=8)
A.deck("losas", TE, 0.05, K.PAVE)


def side_wall(L, y0, y1, n, w, sill, head, pair=False, corn=True):
    b = L / n
    al = [A.op(round(-L / 2 + b * (i + 0.5), 3), w, sill, head, w / 2) for i in range(n)]
    A.wall(M, -L / 2, L / 2, y0, y1, PK, 0, al)
    for o in al:
        A.window("arenisca", o, 0.5, ST, K.GLASS, lights=2 if pair else 1, t=0.14, n=3)
        A.band("arenisca", o, 0.35, ST, 0.12, foot=True)
    for i in range(n + 1):
        u = min(max(-L / 2 + b * i, -L / 2 + 0.45), L / 2 - 0.45)
        A.buttress(M, u, 0.9, [(0.8, y0, y1 - 1.0)], PK * 1.03)
    if corn:
        A.cornice("arenisca", -L / 2, L / 2, y1 - 0.5, 0.5, 0.5, ST)
        for i in range(int(L / 0.9)):
            A.bx("arenisca", -L / 2 + 0.3 + i * 0.9, -L / 2 + 0.6 + i * 0.9, y1 - 0.95, y1 - 0.5, 0, 0.35, ST, "xXZ")


for s in (1, -1):
    with A.at(90 * s, s * 10.3, -17.5):                       # aisles, then the clerestory over them
        side_wall(22, -1, 9.6, 5, 1.5, 3.2, 7.2)
    with A.at(90 * s, s * 5.6, -18.5):
        side_wall(20, 9, 16.4, 5, 1.6, 12.0, 15.0)
    A.up("teja", [(s * 10.9, 9.5, -6.5), (s * 10.9, 9.5, -28.5), (s * 5.6, 12.0, -28.5), (s * 5.6, 12.0, -6.5)], TI)
    with A.at(90 * s, s * 14.8, -33.5):                       # the transept
        o = [A.op(0, 1.5, 4, 9.5, 0.75)]
        A.wall(M, -5, 5, -1, 16.4, PK, 0, o)
        A.window("arenisca", o[0], 0.5, ST, K.GLASS, lights=2, t=0.14, n=3)
        A.band("arenisca", o[0], 0.4, ST, 0.12, foot=True)
        A.rose("arenisca", 0, 13.0, 1.5, ST, K.GLASS, 0.1, petals=8, seg=16)
        for u in (-4.5, 4.5):
            A.buttress(M, u, 1.0, [(0.9, -1, 15)], PK * 1.03)
    for z, a in ((-28.5, 0), (-38.5, 180)):
        with A.at(a, s * 10.2, z):
            side_wall(9.2, -1, 16.4, 1, 1.5, 6, 12)
K.gable_roof(-5.6, 5.6, -42, -6.0, 16.4, 5.4, TI, "teja", "z", 0.5, ends=PK, emat=M)
K.gable_roof(-14.8, 14.8, -38.5, -28.5, 16.4, 5.0, TI, "teja", "x", 0.5, ends=PK, emat=M)
# the crossing: a low lantern
K.block(K.octagon(0, -33.5, 4.6), 23.5, [K.row(20.6, 1.0, 1.8, 2.4, "round")], PK, M, ST, y0=17, roof=2.6, rcol=TI, plinth=0)


def apse(x, z, r, y1, n, win):
    T = np.linspace(-np.pi / 2, np.pi / 2, n + 1)
    P = [(x + r * np.sin(t), z - r * np.cos(t)) for t in T][::-1]
    P = [(x + r, z + 3)] + P + [(x - r, z + 3)]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        with A.side(a, b):
            al = [A.op(0, 1.1, y1 * 0.35, y1 * 0.72, 0.55)] if win and 0 < i < len(P) - 2 and i % 2 else []
            A.wall(M, -L / 2, L / 2, -1, y1, PK, 0, al)
            for o in al:
                A.window("arenisca", o, 0.4, ST, K.GLASS, lights=1, t=0.12, n=3)
                A.band("arenisca", o, 0.3, ST, 0.1, foot=True)
            A.cornice("arenisca", -L / 2 - 0.1, L / 2 + 0.1, y1 - 0.6, 0.6, 0.5, ST)
    A.fan("teja", A.grow(P[::-1], 0.5), y1, (x, y1 + r * 0.55, z), TI)


apse(0, -43.0, 5.2, 14.5, 10, True)
apse(-8.2, -42.5, 2.9, 10.0, 6, True)
apse(8.2, -42.5, 2.9, 10.0, 6, True)
for s in (1, -1):
    K.block(K.rc(*sorted((s * 5.2, s * 11.0)), -43, -38), 10, [], PK, M, ST, roof=1.4, rcol=TI, plinth=0)

# ── The front and its two towers ──────────────────────────────────────────────
with A.at(0, 0, -0.9):
    A.wall(M, -5.2, 5.2, -1, 17.0, PK, 0, [A.op(0, 4.2, 0, 6.6, 2.1)])
    o = A.op(0, 4.2, 0, 6.6, 2.1)
    for k in range(4):                                        # the stepped portal
        q = A.op(0, 4.2 - k * 0.5, 0, 6.6 - k * 0.25, 2.1 - k * 0.25)
        A.recess("arenisca", q, 0.45, ST * (1 - 0.04 * k), K.DARK, -0.45 * k, pane=False)
        A.band("arenisca", A.op(0, 3.7 - k * 0.5, 0, 6.35 - k * 0.25, 1.85 - k * 0.25), 0.25, ST * (0.97 - 0.04 * k), -0.45 * (k + 1))
    A.flat("madera", A.shape(A.op(0, 2.3, 0, 4.0, 0)), K.WOOD, -1.7)
    A.flat("arenisca", A.shape(o), ST * 0.9, -1.75)
    A.slab("arenisca", [(-3.1, 7.2), (3.1, 7.2), (0, 10.0)], 0, 0.5, ST)
    for u in (-1.9, 0, 1.9):
        q = A.op(u, 1.1, 10.8, 13.6, 0.55)
        A.flat("glass", A.shape(q), K.GLASS, 0.03)
        A.band("arenisca", q, 0.3, ST, 0.14, foot=True)
    A.slab(M, [(-5.2, 17), (5.2, 17), (0, 22.0)], -0.6, 0.0, PK)
    for s in (1, -1):
        A.strip("arenisca", (s * 5.2, 17.0), (0, 22.0), ST, 0.05) if False else None
    K.cross(0, -0.3, 22.0, 1.6)
K.gable_roof(-5.2, 5.2, -7, -1.4, 16.8, 5.0, TI, "teja", "z", 0.1)
for s in (-1, 1):
    x, z, h = s * 8.1, -3.0, 2.95
    ring = K.rc(x - h, x + h, z - h, z + h)
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            al = [A.op(0, 1.0, 4.0, 7.4, 0.5), A.op(0, 1.1, 11.0, 14.6, 0.55)]
            bl = [A.op(u, 1.3, 20.0, 24.4, 0.65) for u in (-1.05, 1.05)]
            A.wall(M, -L / 2, L / 2, -1, 18.0, PK, 0, al)
            A.wall(M, -L / 2, L / 2, 18.0, 26.0, PK, 0, bl)
            for o in al:
                A.window("arenisca", o, 0.45, ST, K.GLASS, lights=1, t=0.12, n=3)
                A.band("arenisca", o, 0.3, ST, 0.12, foot=True)
            for o in bl:
                A.recess("arenisca", o, 0.7, ST, K.DARK, pmat="stone")
                A.band("arenisca", o, 0.28, ST, 0.12, foot=True)
            for u in (-L / 2 + 0.5, L / 2 - 0.5):
                A.buttress(M, u, 1.0, [(0.7, -1, 17.0), (0.35, 17.0, 24.8)], PK * 1.03)
            for y in (9.2, 17.6, 25.4):
                A.cornice("arenisca", -L / 2, L / 2, y, 0.6, 0.6, ST)
            A.slab(M, [(-1.9, 26.0), (1.9, 26.0), (0, 29.4)], -0.5, 0.05, PK * 1.02)
            q = A.op(0, 0.9, 26.6, 28.0, 0.45)
            A.flat("stone", A.shape(q), K.DARK * 1.4, 0.08)
    A.deck("losas", A.grow(ring, 0.4), 26.0, ST)
    A.lat("sillares", [(2.9, 26.0), (1.35, 34.0), (0.0, 41.0)], PK * 0.97, 8, x, z)
    for y, r in ((30.0, 2.2), (34.0, 1.45)):
        A.lat("arenisca", [(r, y - 0.2), (r + 0.16, y), (r - 0.05, y + 0.25)], ST, 8, x, z)
    for a in (-1, 1):
        for b in (-1, 1):
            A.pinnacle("arenisca", x + a * 2.6, z + b * 2.6, 26.0, 0.5, 4.2, ST)
    K.cross(x, z, 40.8, 1.8)
with A.at(0, 0, 2.5):
    for i in range(4):
        A.bx("losas", -6.5, 6.5, -1, 0.6 - i * 0.15, -3.5 + i * 0.5, -3.0 + i * 0.5, K.PAVE, "xXZY")
A.save(Q, footprint=TE)
