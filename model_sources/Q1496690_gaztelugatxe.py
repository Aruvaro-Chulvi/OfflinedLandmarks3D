"""
San Juan de Gaztelugatxe (Q1496690), Bermeo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The islet with its hermitage, the stair of 241 steps that winds up the rock and the stone bridge that ties it to the land.

Plan: OpenStreetMap way 28746138 and the IGN orthophoto. The rock comes from the IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1496690"
K.meta(Q, "San Juan de Gaztelugatxe", 43.447, -2.785, 180, "https://www.openstreetmap.org/way/28746138", [], 1053,
       [("OpenStreetMap way 28746138 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/28746138"),
        ("San Juan de Gaztelugatxe — Wikipedia (es)", "https://es.wikipedia.org/wiki/San_Juan_de_Gaztelugatxe")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The rock comes from the lidar surface. The hermitage of the 10th century burned in 1978 and was rebuilt in 1980 as it was. Left out: the two sea arches of the rock. Uncertain: the windows of the hermitage.",
       keep=True, ground_at=[0, 0], seat_plinth=False, seat_steps=False)
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
S = K.surface(Q)
ST, WH, TI = np.array((0.72, 0.64, 0.52)), np.array((0.86, 0.82, 0.74)), np.array((0.70, 0.43, 0.30))
GR, RO, DK = np.array((0.38, 0.43, 0.23)), np.array((0.56, 0.51, 0.44)), np.array((0.40, 0.37, 0.33))
SEA = -43.4


def colour(u, p):                                             # turf where it is level, bare strata on the cliffs
    t = np.clip((u - 0.62) / 0.2, 0, 1) * np.clip((p[1] + 26) / 12, 0, 1)
    wet = np.clip((p[1] + 43) / 6, 0, 1)
    return (RO * (1 - t) + GR * t) * wet + DK * (1 - wet)


TOP = [(1, -48), (26, -66), (39, -69), (43, -60), (40, -49), (28, -40), (6, -31), (0, -34)]
YT = 30.5
K.rock(S, [(-128, -12), (-70, -20), (-64, -98), (-36, -98), (-24, -72), (0, -72), (0, -124), (52, -126), (122, -118), (112, -72), (92, -60), (100, 20), (60, 64), (62, 128), (66, 158), (78, 178),
           (70, 187), (52, 182), (16, 182), (0, 176), (4, 132), (16, 100), (-20, 92), (-48, 62), (-84, 62), (-112, 88), (-128, 78)], 5.0, colour,
       cap=lambda x, z: YT - 0.6 if K.inside(TOP, x, z) else 29.5, jit=0.18, sea=SEA, sink=3.0)

# ── The terrace and the hermitage ─────────────────────────────────────────────
K.curtain(TOP, top=YT + 0.9, th=0.5, c=ST, mat="mamposteria", closed=True, merl=None, walk=0, yin=YT - 5)
A.deck("empedrado", TOP, YT, K.PAVE)
CH = [(7.0, -37.0), (25.2, -43.4), (21.0, -54.2), (6.4, -49.0), (3.0, -46.6), (2.6, -43.6), (5.4, -41.0)]
t = 19.4
with A.at(t, 15.6, -45.6):
    x0, x1, hz = -9.6, 9.6, 5.6
    for s in (1, -1):
        with A.at(0 if s > 0 else 180):
            K.facade(19.2, YT - 1, YT + 5.2, [K.row(YT + 2.0, 0.9, 1.5, 3.6, "round")], WH, "encalado", ST, us=(-6, -2, 2, 6), w0=hz)
            if s > 0:
                K.door(0, 1.5, 2.6, ST, y=YT, out=hz)
    K.gable_roof(x0, x1, -hz, hz, YT + 5.2, 3.0, TI, "teja", "x", 0.5, ends=WH, emat="encalado")
    for s in (-90, 90):
        with A.at(s, x1 if s > 0 else x0, 0):
            A.rect("encalado", -hz, hz, YT - 1, YT + 5.2, WH)
    with A.at(-90, x0 - 0.1, 0):                              # the bell gable with its rope
        A.bx("sillares", -1.6, 1.6, YT, YT + 9.0, 0, 0.8, ST, "xXzZ")
        for u in (-1.2, 1.2):
            A.bx("sillares", u - 0.4, u + 0.4, YT + 9.0, YT + 11.2, 0, 0.8, ST, "xXzZ")
        A.bx("sillares", -1.8, 1.8, YT + 11.2, YT + 11.7, -0.1, 0.9, ST, "xXzZYy")
        A.slab("sillares", [(-1.7, YT + 11.7), (1.7, YT + 11.7), (0, YT + 13)], 0, 0.8, ST)
        K.cross(0, 0.4, YT + 13, 0.9)
        A.lat("hierro", [(0.55, 9.6), (0.45, 10.0), (0.25, 10.7), (0, 10.9)], (0.35, 0.32, 0.25), 8, 0, 0.4, YT)
K.block([(29.5, -55.0), (37.6, -58.4), (36.0, -67.0), (27.4, -63.2)], YT + 3.4, [K.row(YT + 1.0, 0.9, 1.1, 2.8)], WH, "encalado", ST, y0=YT - 1, roof=1.7, rcol=TI, plinth=0)

# ── The stair, the causeway and the bridge ────────────────────────────────────
P = [(8, -33), (9, -26.5), (-4, -24.5), (-15, -20), (-24.5, -14), (-21, -10.5), (-12, -12.5), (-2, -7.5), (7, 1), (4, 14), (0.5, 30), (0, 34), (6, 24), (13, 12), (16.5, 24), (18, 44), (23, 46.5), (29.5, 60), (31, 82),
     (29, 102), (30.5, 111), (35, 116), (38, 134), (40, 150), (44, 155.5), (60, 172), (68, 179), (75, 187), (75.5, 197)]
pts = [np.array(P[0], float)]
for a, b in zip(P, P[1:]):
    a, b = np.array(a, float), np.array(b, float)
    n = max(1, int(np.hypot(*(b - a)) / 5))
    pts += [a + (b - a) * (i + 1) / n for i in range(n)]
Y = [max(S(p[0] + u, p[1] + v) for u in (-1, 0, 1) for v in (-1, 0, 1)) + 0.4 for p in pts]
Y[0] = YT
for _ in range(6):
    Y = [Y[0]] + [max(Y[i] * 0.4 + 0.3 * (Y[i - 1] + Y[i + 1]), (S(*pts[i]) + 0.3)) for i in range(1, len(Y) - 1)] + [Y[-1]]
D = [(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]) for i in range(len(pts))]
N = [np.array((-d[1], d[0])) / np.hypot(*d) for d in D]
for i in range(len(pts) - 1):
    a, b, ya, yb = pts[i], pts[i + 1], Y[i], Y[i + 1]
    L = [(a + N[i] * 1.5), (b + N[i + 1] * 1.5)]
    R = [(a - N[i] * 1.5), (b - N[i + 1] * 1.5)]
    A.up("losas", [(L[0][0], ya, L[0][1]), (L[1][0], yb, L[1][1]), (R[1][0], yb, R[1][1]), (R[0][0], ya, R[0][1])], K.PAVE * 1.05)
    for E, s, W in ((L, 1, N), (R, -1, N)):
        for o, y0, y1, k in ((0.35, -4.5, 0.95, 1), (0, 0, 0.95, -1)):
            p, q = E[0] + N[i] * s * o, E[1] + N[i + 1] * s * o
            A.add("mamposteria", [(p[0], ya + y0, p[1]), (q[0], yb + y0, q[1]), (q[0], yb + y1, q[1]), (p[0], ya + y1, p[1])], ST, (N[i][0] * s * k, 0, N[i][1] * s * k))
        p0, q0, p1, q1 = E[0], E[1], E[0] + N[i] * s * 0.35, E[1] + N[i + 1] * s * 0.35
        A.up("mamposteria", [(p0[0], ya + 0.95, p0[1]), (q0[0], yb + 0.95, q0[1]), (q1[0], yb + 0.95, q1[1]), (p1[0], ya + 0.95, p1[1])], ST * 1.1)
# the two arches over the sea
for (x, z), (x2, z2), ry in (((36.0, 120.0), (38.6, 138.0), -34.6), ((39.0, 141.0), (41, 152), -34.8)):
    a = np.array((x, z)); b = np.array((x2, z2)); d = b - a; L = float(np.hypot(*d))
    with A.at(float(np.degrees(np.arctan2(-d[1], d[0]))), *((a + b) / 2)):
        for s in (1, -1):
            with A.at(0 if s > 0 else 180):
                o = A.op(0, L * 0.62, SEA - 1, ry, None)
                A.wall("sillares", -L / 2, L / 2, SEA - 1, ry + 2.0, ST, 1.95, [o])
                A.recess("sillares", o, 1.95, ST * 0.8, K.DARK, 1.95, pane=False)
                A.band("dovelas", o, 0.5, ST * 1.08, 2.0)
A.save(Q, footprint=[(-75, -14), (-64, -96), (-38, -96), (-24, -70), (0, -70), (6, -118), (50, -122), (110, -112), (100, -66), (84, -58), (88, 10), (52, 50), (46, 100), (48, 150), (78, 178), (82, 198), (70, 198), (56, 180), (34, 158), (24, 100), (-6, 78), (-44, 50), (-74, 42), (-112, 80), (-124, 60), (-124, -8)])
