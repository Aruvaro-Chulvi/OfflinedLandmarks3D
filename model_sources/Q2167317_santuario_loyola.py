"""
Santuario de Loyola (Q2167317), Azpeitia — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The birthplace of Saint Ignatius: the round basilica designed by Carlo Fontana, its curved portico and great stair, and the college whose
two wings spread like an eagle around the old tower house.

Plan: IGN orthophoto (OpenStreetMap has no outline). Heights: IGN lidar. Axes: the front faces +Z (56°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2167317"
K.meta(Q, "Santuario de Loyola", 43.1744862, -2.2825066, 56, "IGN orthophoto (middle of the long front)",
       [("Carlo Fontana", 1714), ("Ignacio de Ibero", 1766)], 1738,
       [("Santuario de Loyola — Wikipedia (es)", "https://es.wikipedia.org/wiki/Santuario_de_Loyola"), ("Santuario de Loyola — Wikidata", "https://www.wikidata.org/wiki/Q2167317")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The plan is read from the orthophoto, moved back for the lean of the tall parts. Uncertain: the windows of the rear wings.",
       keep=True, ground_at=[-5, 22])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, TR, TI = np.array((0.67, 0.61, 0.52)), np.array((0.76, 0.70, 0.60)), np.array((0.68, 0.45, 0.34))
DG = np.array((0.50, 0.50, 0.48))
M = "sillares"
R3 = [K.row(5.2, 1.3, 2.3, 4.4), K.row(10.0, 1.3, 2.2, 4.4), K.row(14.6, 1.2, 1.6, 4.4, mull=False)]
R2 = [K.row(s, w, h, 5.2, mull=False) for s, w, h in ((5.2, 1.3, 2.3), (10.0, 1.3, 2.2), (14.6, 1.2, 1.6))]


def wing(x0, x1, z0, z1, h=18.2, rows=R3, roof=3.2, **k):
    K.block(K.rc(x0, x1, z0, z1), h, rows, ST, M, TR, roof=roof, rcol=TI, plinth=1.0, **k)


CX = -5.0
# ── The college ───────────────────────────────────────────────────────────────
wing(-82, -64, -66, -11, rows=R2)                                       # the two ends
wing(54, 71, -66, -11, rows=R2)
for a, b in ((-82, -48.5), (37.5, 71)):                       # the taller bodies of the front
    wing(a, b, -11.5, -1.9, 22.4, R3 + [K.row(19.0, 1.0, 1.1, 4.4, "round")], 3.0)
    wing(a + 12 if a < 0 else a, b if a < 0 else b - 12, -28, -15, 22.0, R3[2:], 2.6)
wing(-64, -48.5, -34, -11, 16.8, [])
wing(37.5, 54, -34, -11, 16.8, [])
wing(-48.5, -20, -34, -2.1, 16.8, R3[:2] + [K.row(14.0, 1.1, 1.3, 4.4)])
wing(10, 37.5, -34, -2.1, 16.8, R3[:2] + [K.row(14.0, 1.1, 1.3, 4.4)])
wing(-64, -31, -66, -46, rows=R2)
wing(17, 54, -66, -46, rows=R2)
wing(-63.5, -28, -57, -47, 23.0, R3[2:], 3.0)
wing(17, 53.5, -57, -47, 23.0, R3[2:], 3.0)
wing(-31, 17, -50, -33.5, 18.2, R2)
wing(-31, -22, -68, -49, 17.6, R2)
wing(7.5, 17, -68, -49, 17.6, R2)
wing(-35.5, 19.5, -82, -66, 18.4, R2)
# the tower house of the Loyola family, of brick over stone, shut inside the college
HX0, HX1, HZ0, HZ1 = -46, -30, -27, -11
K.block(K.rc(HX0, HX1, HZ0, HZ1), 20.5, [], ST, "mamposteria", TR, y0=14, roof=3.4, rcol=TI, plinth=0)

# ── The basilica: drum, dome, lantern ─────────────────────────────────────────
DZ = -19.0
RD = 14.2
for a, b, L in A.sides(K.octagon(CX, DZ, RD, n=16)):
    with A.side(a, b):
        o = A.op(0, 2.2, 23.0, 28.2, 1.1)
        A.wall(M, -L / 2, L / 2, 15, 31.0, TR, 0, [o])
        A.window(M, o, 0.6, TR, K.GLASS, lights=2, t=0.16, n=3)
        A.band("arenisca", o, 0.4, TR * 1.08, 0.12, foot=True)
        A.bx("arenisca", -L / 2 - 0.5, -L / 2 + 0.5, 20, 30, 0, 0.45, TR * 1.05, "xXZ")
        A.cornice("arenisca", -L / 2 - 0.2, L / 2 + 0.2, 30.0, 1.3, 1.0, TR * 1.05)
K.dome(CX, DZ, 31.2, 13.9, 13.6, DG, "slate", 16, rib_c=DG * 1.2, seg=32, lantern=0, fin=0)
for i in range(8):
    t = 2 * np.pi * (i + 0.5) / 8
    A.pinnacle("arenisca", CX + 14.4 * np.sin(t), DZ + 14.4 * np.cos(t), 31.2, 0.55, 4.0, TR, gab=False)
for a, b, L in A.sides(K.octagon(CX, DZ, 2.9)):
    with A.side(a, b):
        o = A.op(0, 1.2, 45.6, 49.6, 0.6)
        A.wall("arenisca", -L / 2, L / 2, 44.0, 51.0, TR, 0, [o])
        A.flat("stone", A.shape(o), K.DARK * 1.4, -0.3)
        A.bx("arenisca", -L / 2 - 0.3, -L / 2 + 0.3, 44.0, 50.2, 0, 0.5, TR * 1.05, "xXZ")
        A.cornice("arenisca", -L / 2 - 0.2, L / 2 + 0.2, 50.2, 0.8, 0.7, TR)
for p in K.octagon(CX, DZ, 3.3):
    A.pinnacle("arenisca", p[0], p[1], 51, 0.35, 3.0, TR, gab=False)
A.lat("slate", [(3.0, 51.0), (2.6, 52.6), (1.5, 54.0), (0.7, 54.8), (0.6, 56.2), (0.9, 56.5), (0, 58.4)], DG, 16, CX, DZ)
K.cross(CX, DZ, 58.2, 2.4)
# the two bell turrets behind it
for s in (-1, 1):
    x, z = CX + s * 17.5, -29.0
    A.bx(M, x - 3.6, x + 3.6, 12, 22.0, z - 3.6, z + 3.6, TR, "xXzZY")
    for a, b, L in A.sides(K.octagon(x, z, 2.9)):
        with A.side(a, b):
            o = A.op(0, 1.2, 23.6, 27.0, 0.6)
            A.wall("arenisca", -L / 2, L / 2, 22.0, 28.4, TR, 0, [o])
            A.flat("stone", A.shape(o), K.DARK * 1.4, -0.3)
            A.cornice("arenisca", -L / 2 - 0.2, L / 2 + 0.2, 27.7, 0.7, 0.6, TR)
    for k in (-1, 1):
        for q in (-1, 1):
            A.pinnacle("arenisca", x + k * 3.0, z + q * 3.0, 22.0, 0.4, 3.4, TR, gab=False)
    A.lat("arenisca", [(2.9, 28.4), (2.3, 30.2), (1.1, 31.6), (0.5, 32.2), (0.45, 33.6), (0, 35.2)], TR, 12, x, z)
    K.cross(x, z, 35.0, 1.2)

# ── The portico and the great stair ───────────────────────────────────────────
F = [(-21.5, -3.0), (-19.6, 2.2), (-11.4, 7.0), (1.4, 7.0), (9.6, 2.2), (11.5, -3.0)]
Y0, H = 7.2, 21.0
for i, (a, b) in enumerate(zip(F, F[1:])):
    L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    with A.side(a, b):
        o = [A.op(0, 6.0 if i == 2 else 4.4, Y0, Y0 + (9.0 if i == 2 else 7.4), 3.0 if i == 2 else 2.2)] if 0 < i < 4 else []
        A.wall(M, -L / 2, L / 2, 0, H - 2.4, TR, 0, o)
        for q in o:
            A.recess("arenisca", q, 4.2, TR * 0.96, TR * 0.62, pmat=M)
            A.band("arenisca", q, 0.7, TR * 1.08, 0.18, foot=True)
            with A.at(0, 0, -4.1):
                K.door(0, 2.6, 4.6, TR, y=Y0)
                if i == 2:
                    A.person("marmol", 0, Y0 + 5.6, 0.5, 2.4, (0.85, 0.83, 0.79))
        for u in ((-L / 2 + 0.7, -L / 2 + 2.0, L / 2 - 2.0, L / 2 - 0.7) if i == 2 else (-L / 2 + 0.7, L / 2 - 0.7)):
            if i in (1, 2, 3):
                A.column("arenisca", u, 0.55, Y0, H - 2.4, 0.5, TR * 1.05, "corinthian", 10)
                A.bx("arenisca", u - 0.75, u + 0.75, 2, Y0, 0, 1.3, TR, "xXZY")
        A.bx("arenisca", -L / 2 - 0.3, L / 2 + 0.3, H - 2.4, H - 0.9, -0.6, 0.9, TR, "xXZy")
        A.cornice("arenisca", -L / 2 - 0.5, L / 2 + 0.5, H - 0.9, 1.0, 1.5, TR * 1.05)
        A.balustrade("arenisca", -L / 2, L / 2, H + 0.1, 1.3, TR * 1.06, 0.5)
        for u in (-L / 2 + 0.3, L / 2 - 0.3):
            A.ball("arenisca", u, H + 1.9, 0.5, 0.45, TR, 8)
A.deck("losas", F, H, TR * 0.9)
A.deck("losas", [(-20, 1.6), (-11.4, 6.9), (1.4, 6.9), (10, 1.6)], Y0, TR * 0.9)
with A.at(0, CX, 7.2):                                        # the broken pediment with the royal arms
    A.slab("arenisca", [(-6.6, H), (6.6, H), (6.6, H + 1.0), (0, H + 5.0), (-6.6, H + 1.0)], -1.2, 0.5, TR * 1.04)
    A.disc("marmol", 0, H + 2.2, 1.4, (0.86, 0.84, 0.80), 0.55)
    for s in (-1, 1):
        A.person("arenisca", s * 3.4, H + 2.9, 0, 2.2, TR * 1.06)
g = K.gy(CX, 27)
N = 14
for i in range(N):
    z0, z1, y = 7.0 + i * 1.25, 7.0 + (i + 1) * 1.25, Y0 - (Y0 - g - 0.2) * (i + 1) / N
    w = 6.6 + 1.6 * abs(np.sin(i / N * np.pi * 0.9)) + i * 0.1
    A.bx("arenisca", CX - w, CX + w, g - 1.5, y + (Y0 - g) / N * 0 + 0.0, z0, z1 + 0.25, TR * (0.95 + 0.03 * (i % 2)), "ZY")
for s in (-1, 1):
    Q0 = [(CX + s * 7.0, 7.0), (CX + s * 8.8, 12.5), (CX + s * 11.2, 14.6), (CX + s * 9.6, 20.0), (CX + s * 7.4, 24.8)]
    YY = [Y0 + 1.1, 5.9 + 0.8, 5.2 + 0.8, 4.4 + 0.5, 3.4 + 0.5]
    Q1 = [(x, z, y) for (x, z), y in zip(Q0, YY)]
    K.curtain([p[:2] for p in Q0], top=YY, th=0.6, c=TR, mat="arenisca", merl=None, walk=0)
    for (x, z), y in zip(Q0[1:], YY[1:]):
        A.bx("arenisca", x - 0.6, x + 0.6, 0, y + 0.5, z - 0.6, z + 0.6, TR * 1.04, "xXzZY")
        A.ball("arenisca", x, y + 1.0, z, 0.5, TR, 8)
    # the balustraded terraces in front of the wings
    K.curtain([(CX + s * 11.2, 14.6), (CX + s * 30, 13.5), (CX + s * 42, 13.5)], h=1.8, th=0.5, c=TR, mat="arenisca", merl=None, walk=0, step=20)
    x, z = CX + s * 11.5, 27.5
    A.limb("hierro", (x, g - 0.3, z), (x, g + 5.2, z), 0.14, 0.08, K.IRON)
    for u, v in ((0.9, 0), (-0.9, 0), (0, 0.9), (0, -0.9), (0, 0)):
        A.ball("glass", x + u, g + 5.3 + (0.6 if not (u or v) else 0), z + v, 0.26, (0.92, 0.90, 0.82), 6)
K.door(0, 0.1, 0.1, TR, y=1, out=-3)
A.save(Q, footprint=[(-82.5, -66.5), (-36, -66.5), (-36, -82.5), (20, -82.5), (20, -66.5), (71.5, -66.5), (71.5, -1.5), (12, -1.5), (4, 26), (-14, 26), (-22, -1.5), (-82.5, -1.5)])
