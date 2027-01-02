"""
Puente de Alcántara (Q996197) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Roman bridge over the Tagus (104-106), made by Gaius Julius Lacer: six unequal arches on five tall piers, the triumphal arch in the
middle of the road and the little temple at its southern end.

Plan: OpenStreetMap way 1275882833 and the orthophoto. Levels: IGN relief (water 0, road 48 m). Axes: +Z = upstream side seen from 226.7°.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q996197"
K.meta(Q, "Puente romano de Alcántara", 39.7224077, -6.8924446, 226.7, "https://www.openstreetmap.org/way/1275882833 (middle of the bridge)", [("Gaius Julius Lacer", 106)], 106,
       [("OpenStreetMap way 1275882833 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/1275882833"),
        ("Puente de Alcántara — Wikipedia (es)", "https://es.wikipedia.org/wiki/Puente_de_Alc%C3%A1ntara")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. There is no lidar of the bridge: its height over the water comes from the published measures.", keep=True, ground_at=[0, 0],
       ground_fit=False, seat_plinth=False, seat_steps=False)
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, DK = np.array((0.70, 0.63, 0.52)), np.array((0.78, 0.71, 0.59)), np.array((0.50, 0.45, 0.38))
M, W, Y = "sillares", 4.0, 47.0
X0, X1 = -95.5, 95.5
PX = [(-86.0, 9.0), (-64.0, 8.6), (-35.0, 9.2), (2.5, 9.6), (36.0, 9.2), (65.5, 8.6), (85.0, 7.0)]   # piers and the two abutments: axis, width
SP = [(-86.0 + 4.5, -64.0 - 4.3), (-64.0 + 4.3, -35 - 4.6), (-35 + 4.6, 2.5 - 4.8), (2.5 + 4.8, 36 - 4.6), (36 + 4.6, 65.5 - 4.3), (65.5 + 4.3, 85.0 - 3.5)]
al = []
for a, b in SP:
    c, w = (a + b) / 2, b - a
    foot = min(K.gy(a, 0), K.gy(c, 0), K.gy(b, 0)) - 3.0
    al.append((round(c, 3), w, max(-4.0, foot), 43.6, w / 2))
B = -4.0


def floor(x):
    return min(K.gy(x, z) for z in (-W, 0, W)) - 2.5


for s in (1, -1):                                             # the two faces: piers up to the spring of the arches, the spandrels over them
    with A.at(0 if s > 0 else 180):
        for c, w, y0, top, r in al:
            o = (s * c, w, top - r, top, r)
            A.wall(M, s * c - w / 2 - 0.001, s * c + w / 2 + 0.001, top - r, Y, ST, W, [o], n=12, top=None)
            A.band("dovelas", o, 1.5, LT, W + 0.08, n=12)
            if s > 0:                                         # the underside of the vault, from face to face
                T = np.linspace(0, np.pi, 25)
                for t0, t1 in zip(T, T[1:]):
                    p, q = (c - r * np.cos(t0), top - r + r * np.sin(t0)), (c - r * np.cos(t1), top - r + r * np.sin(t1))
                    m = (t0 + t1) / 2
                    A.add(M, [(p[0], p[1], W), (q[0], q[1], W), (q[0], q[1], -W), (p[0], p[1], -W)], ST * 0.9, (np.cos(m), -np.sin(m), 0))
        ed = [X0] + [v for q in al for v in (q[0] - q[1] / 2, q[0] + q[1] / 2)] + [X1]
        for i in range(0, len(ed), 2):
            a, b = ed[i], ed[i + 1]
            n = max(1, round((b - a) / 6))
            for k in range(n):
                u0, u1 = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                A.rect(M, min(s * u0, s * u1), max(s * u0, s * u1), max(B, min(floor(u0), floor(u1))), Y, ST, W)
for i, (c, w, y0, top, r) in enumerate(al):                   # the sides of the piers under the springing
    for x, d in ((c - w / 2, 1), (c + w / 2, -1)):
        with A.at(90 * d, x, 0):
            A.rect(M, -W, W, max(B, floor(x)), top - r + 0.02, ST * 0.93, 0)
# buttresses: square ones up to the road, sharp cutwaters and the long feet of the river piers
for x, w in PX:
    wet = abs(x) < 50
    g = max(B, floor(x))
    for s in (1, -1):
        h = w * (0.27 if wet else 0.27)
        with A.at(0 if s > 0 else 180):
            u = s * x
            A.bx(M, u - h, u + h, g, Y + 0.9, W, W + 2.3, ST, "xXZY")
            A.bx("arenisca", u - h - 0.25, u + h + 0.25, Y - 0.5, Y, W, W + 2.6, LT, "xXZYy")
            for y in (16.0, 30.0):
                if y > g + 6:
                    A.bx("arenisca", u - h - 0.2, u + h + 0.2, y, y + 0.6, W, W + 2.55, LT, "xXZYy")
        if wet:
            l, y1 = (11.0, 14.5) if s > 0 else (7.5, 20.0)
            e = w / 2 + 0.3
            P = [(x - e, s * W), (x - e, s * (W + l * 0.55)), (x, s * (W + l)), (x + e, s * (W + l * 0.55)), (x + e, s * W)] if s < 0 else [(x - e, W), (x - e + 1.2, W + l), (x + e - 1.2, W + l), (x + e, W)]
            P = P if s > 0 else P[::-1]
            for a, b in zip(P, P[1:]):
                with A.side(a, b):
                    L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                    A.rect(M, -L / 2, L / 2, B, y1, ST * 0.97)
                    A.bx("arenisca", -L / 2, L / 2, y1 - 0.6, y1, 0, 0.25, LT, "ZYy")
            A.fan(M, P, y1, (x, y1 + 4.5, s * (W + 1.6)), LT)
# cornice, parapets, road and ends
for s in (1, -1):
    with A.at(0 if s > 0 else 180):
        A.bx("arenisca", X0, X1, Y - 0.6, Y - 0.05, W, W + 0.35, LT, "ZYy")
        A.bx(M, X0, X1, Y - 0.05, Y + 1.25, W - 0.55, W + 0.02, ST * 1.03, "zZ")
        A.bx("arenisca", X0, X1, Y + 1.25, Y + 1.5, W - 0.65, W + 0.12, LT, "zZYy")
A.deck("empedrado", K.rc(X0, X1, -W + 0.5, W - 0.5), Y + 0.1, K.PAVE * 0.9)
for d, x in ((-1, X0), (1, X1)):
    with A.at(90 * d, x, 0):
        A.rect(M, -W, W, floor(x - d), Y + 0.1, ST, 0)
# ── The triumphal arch of Trajan ──────────────────────────────────────────────
for d in (90, -90):
    with A.at(d, 2.5, 0):
        o = (0, 4.2, Y, Y + 7.6, 2.1)
        A.wall(M, -W - 1.6, W + 1.6, Y, Y + 11.4, LT, 1.75, [o], n=10)
        A.band("dovelas", o, 0.8, LT * 1.04, 1.83, n=10)
        A.recess(M, o, 3.5, LT * 0.9, K.DARK, 1.75, pane=False, n=10)
        for s in (-1, 1):
            A.bx("arenisca", s * 3.9 - 1.3, s * 3.9 + 1.3, Y + 5.4, Y + 5.9, 1.75, 2.0, LT, "xXZYy")
        A.slab("marmol", [(-2.3, Y + 8.9), (2.3, Y + 8.9), (2.3, Y + 10.3), (-2.3, Y + 10.3)], 1.75, 1.88, (0.84, 0.81, 0.74))
        A.cornice("arenisca", -W - 1.6, W + 1.6, Y + 11.0, 0.8, 0.6, LT, w=1.75, ends=True)
        A.merlons("arenisca", -W - 1.6, W + 1.6, Y + 11.8, 1.1, 1.0, 0.9, 0.5, LT, w=1.9)
for s in (0, 180):
    with A.at(s, 2.5, 0):
        A.rect(M, -1.75, 1.75, Y, Y + 11.8, LT, W + 1.6)
A.deck("losas", K.rc(0.5, 4.5, -W - 1.8, W + 1.8), Y + 11.8, K.PAVE)
A.save(Q, footprint=K.rc(X0 - 11, X1 + 11, -W - 3, W + 3))   # past the ends: the game takes away the road and the bridge of the map inside it
