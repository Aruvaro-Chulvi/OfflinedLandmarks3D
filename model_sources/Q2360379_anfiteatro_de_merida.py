"""
Anfiteatro de Mérida — Amphitheatre of Augusta Emerita, Mérida (Q2360379) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: planned together with the theatre beside it and inaugurated in 8 BC (inscriptions of the tribunes);
abandoned in the 4th century, half buried until the excavations from 1919; the lower seats were partly rebuilt
by José Menéndez-Pidal in the mid 20th century. Architects unknown. The model shows the ruin as it stands today.
Public domain.

Measurements (see meta.json for the sources):
- Published (Wikipedia es/en): 126 × 102 m outside, arena 64 × 41 m. OpenStreetMap relation 1316311 and the PNOA
  orthophoto (IGN, CC BY 4.0) in the model's axes: the arena (about 39.4 × 63 m), the edge of the lower seats, the
  outer ring, every radial passage where it really is, the cross-shaped pit and today's timber decks.
- IGN MDT05 height model: the arena at 226.0 m, the pit about 2 m lower, the ruined ring 5–8 m above the arena and
  the ground outside: level with the ring on the north-east, 5 m lower on the side of the theatre.
- Photographs on Wikimedia Commons: the rebuilt seats on both sides of the south-east gate, with its portal, its two
  oblique stairs and the wall behind with small arches and brick panels; the podium of granite with its cornice and
  low doors; the tribune on the north-east side; the galleries of rubble with their brick arches; the ruined
  concrete of the upper seats, with grass.

Axes (docs/MODEL_SPEC.md): +Y up, the north-west end of the long axis faces +Z = heading 316°, +X to the south-west
(226°, towards the theatre). Origin at the centre of the arena, y = 0 on the arena.

    python model_sources/Q2360379_anfiteatro_de_merida.py   -> models/Q2360379/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import toledokit as T  # noqa: E402
import villakit as V  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q2360379"
rng = np.random.default_rng(8)
arr = np.array
SAND = arr((0.93, 0.835, 0.69))
GRAN = arr((0.90, 0.85, 0.755))        # granite ashlar
SEAT = arr((0.905, 0.865, 0.78))
RUB = arr((0.80, 0.745, 0.655))        # the brown concrete of the ruin
MOSS = arr((0.62, 0.62, 0.46))
EARTH = arr((0.79, 0.715, 0.61))
BRK = arr((0.84, 0.62, 0.50))
WOOD = arr((0.72, 0.665, 0.59))
DARK = arr((0.12, 0.11, 0.10))
IRON = arr((0.17, 0.17, 0.17))
S_, D_, M_ = "sillares", "arenisca", "mamposter"

TH = terrain_height(QID)
C0 = arr((0.6, -0.3))                  # centre of the arena
AX = arr((19.7, 31.5))                 # half axes of the arena; every ring is s metres further out
S1, S2 = 10.6, 28.6                    # back of the lower seats; outer face of the ring
N_ROW, Y_POD, ROW = 10, 2.0, 0.43
D_POD = 1.3                            # the walk behind the podium
Y1 = Y_POD + N_ROW * ROW               # 6.3, the walk behind the seats


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def pt(t, s):
    return C0[0] + (AX[0] + s) * math.cos(t), C0[1] + (AX[1] + s) * math.sin(t)


# ── The passages: axis from the inside to the outside, half width, where they begin (s) ──────────
GATES = [dict(p=(0.8, -31.0), q=(0.8, -62.0), w=1.9, s0=0.0, k="tunnel"),
         dict(p=(1.0, 31.0), q=(1.0, 62.0), w=2.3, s0=0.0, k="open"),
         dict(p=(20.0, -0.8), q=(52.0, -0.8), w=1.8, s0=0.0, k="open")]
PASS = [dict(p=p, q=q, w=1.25, s0=S1 + 1.4, k="slot") for p, q in (
    ((-29, -17), (-47, -20.5)), ((-31, -1.6), (-50, -1.6)), ((-30, 12), (-49.5, 17.6)), ((-23, 28), (-37, 40.0)),
    ((-14.5, 38), (-22.5, 50)), ((-22.5, -33), (-35, -44)), ((15.5, -42), (25, -57)), ((25.5, -34), (37, -44)),
    ((32, -16.5), (49, -21.5)), ((33, 11.8), (50.5, 16.4)), ((27, 27.5), (42, 41)), ((17.0, 38.5), (25.5, 51.0)))]


def edge(g, side, s):
    """The parameter t where the ring s cuts the side (−1, +1 of increasing t) of a passage."""
    p, q = arr(g["p"], float), arr(g["q"], float)
    u = (q - p) / np.linalg.norm(q - p)
    n = arr((-u[1], u[0]))                                                             # towards increasing t
    f = lambda t: float((arr(pt(t, s)) - p) @ n) - side * g["w"]                       # noqa: E731
    m = p + u * max(1.0, (s - g["s0"]) / S2 * np.linalg.norm(q - p))
    t0 = math.atan2((m[1] - C0[1]) / (AX[1] + s), (m[0] - C0[0]) / (AX[0] + s))
    a, b = t0 - 0.35, t0 + 0.35
    for _ in range(40):
        c = (a + b) / 2
        a, b = (c, b) if f(c) < 0 else (a, c)
    return (a + b) / 2


def mid(g):
    return edge(g, 0, 20.0) % (2 * math.pi)


def sectors(gs):
    """The stretches between passages: functions s -> (t0, t1)."""
    gs = sorted(gs, key=mid)
    out = []
    for i, g in enumerate(gs):
        h = gs[(i + 1) % len(gs)]

        def f(s, g=g, h=h):
            a, b = edge(g, 1, s), edge(h, -1, s)
            while b < a:
                b += 2 * math.pi
            while b - a > 2 * math.pi:
                b -= 2 * math.pi
            return a, b
        out.append((f, g, h))
    return out


def noise(x, z, k=1.0):
    return (math.sin(0.9 * x + 1.7 * z) + math.sin(1.9 * x - 0.7 * z + 1.3) + math.sin(0.45 * x + 0.31 * z + 4)
            + math.sin(3.1 * x + 2.3 * z)) / 4 * k


def out_ground(t):
    return gy(*pt(t, S2 + 2.0))


def floor_y(g, s):
    """The floor of a passage: from the arena (or the walk behind the seats) to the ground outside."""
    t = edge(g, 0, S2)
    o = out_ground(t)
    if g["k"] == "tunnel":
        o = 3.3
    if g["s0"] == 0:
        return 0.02 + (o - 0.02) * min(1, max(0, (s - 2) / (S2 - 2)))
    a = min(Y1 - 0.6, 5.2)
    e = min(o, 6.6) - 0.15
    return a + (e - a) * (s - g["s0"]) / (S2 - g["s0"])


def ring_y(x, z, s):
    """The top of the ruined ring: the height the IGN model gives, never lower than what stands."""
    k = min(1, max(0, (S2 - s) / 3.0))
    return max(gy(x, z), 3.6 + 1.6 * k) + 0.55 + noise(x, z, 0.55)


def quad(mat, P, c, n):
    A.add(mat, P, c, n)


# ── The arena ────────────────────────────────────────────────────────────────────
PIT = [(-10.6, -13.0), (-2.6, -12.6), (-2.6, -18.6), (4.4, -18.6), (4.4, -12.6), (10.2, -12.8), (10.8, -4.0), (13.4, -3.6), (13.4, 2.0),
       (12.6, 9.0), (9.0, 12.8), (4.8, 14.0), (4.8, 24.0), (-2.6, 24.0), (-2.8, 14.4), (-7.0, 13.4), (-10.8, 11.8), (-11.2, 0.0)]


def arena():
    n = 96
    ring = [pt(2 * math.pi * i / n, 0.02) for i in range(n)]
    pit = []                                                                           # its ragged edge
    for a, b in zip(PIT, PIT[1:] + PIT[:1]):
        L = math.dist(a, b)
        k = max(1, int(L / 2.0))
        for i in range(k):
            q = arr(a) + (arr(b) - arr(a)) * i / k
            straight = abs(a[0] - b[0]) < 0.4 and abs(a[0]) < 5
            pit.append(tuple(q + (0 if straight or i == 0 else rng.normal(0, 0.28, 2))))
    A.deck("suelo", ring, 0.0, SAND, [pit])
    r = pit if A.ring_area(pit) > 0 else pit[::-1]
    for a, b, L in A.sides(r):
        with A.side(b, a):
            A.rect(M_, -L / 2, L / 2, -2.0, 0.0, RUB * rng.uniform(0.95, 1.06))
    A.deck("suelo", r, -2.0, EARTH * 0.97)
    for a, b, L in A.sides(r):                                                         # the broken walls of the edge
        if L < 3 and rng.random() < 0.75:
            m, d = (arr(a) + arr(b)) / 2, (arr(b) - arr(a)) / L
            inw = arr((0.0, 0.0)) - m
            inw = inw / np.linalg.norm(inw)
            q = m + inw * rng.uniform(0.2, 0.8)
            h = rng.uniform(0.6, 1.2)
            A.boulder(M_, q[0], -1.7, q[1], h, RUB * rng.uniform(0.95, 1.08), int(rng.integers(9999)), 7, (1.0, rng.uniform(0.8, 1.7), 1.0))
    for a, b, c, d in ((-2.9, 4.5, -31.2, -18.4), (-2.8, 5.0, 23.8, 30.4), (13.2, 20.4, -2.7, 1.1)):               # timber decks
        along = d - c > b - a
        n = int((d - c if along else b - a) / 1.2)
        for i in range(n):
            q = (a, b, c + (d - c) * i / n, c + (d - c) * (i + 1) / n) if along else (a + (b - a) * i / n, a + (b - a) * (i + 1) / n, c, d)
            A.bx("madera", q[0], q[1], -0.2, 0.09 + 0.004 * (i % 2), q[2], q[3], WOOD * rng.uniform(0.96, 1.04), "xXzZY")
    A.rect(D_, -2.6, 4.4, -2.0, 0.0, GRAN, -18.55)
    for z in (-9.0, 8.0):                                                             # stumps in the pit
        for x in (-6.0, 6.5):
            A.bx(M_, x - 0.6, x + 0.6, -2.0, -1.0, z - 0.5, z + 0.5, RUB, "xXzZY")


# ── The lower seats ──────────────────────────────────────────────────────────────
def rebuilt(t):
    """1 on the seats rebuilt beside the south-east gate, 0 where only the concrete is left."""
    x, z = pt(t, 5)
    return z < -24 and -21 < x < 15.5


def cavea():
    for f, g, h in sectors(GATES):
        t0, t1 = f(0)
        n = max(2, int((t1 - t0) * 26 / 1.55))
        W = [i / n for i in range(n + 1)]
        E = {}

        def at(w, s):
            if s not in E:
                E[s] = f(s)
            a, b = E[s]
            return pt(a + (b - a) * w, s)
        nearw = lambda w: min(w, 1 - w) * n < 1.5                                      # noqa: E731
        tm = lambda w: (f(5)[0] + (f(5)[1] - f(5)[0]) * w)                             # noqa: E731
        for i in range(n):
            w0, w1 = W[i], W[i + 1]
            good = rebuilt(tm((w0 + w1) / 2)) or nearw((w0 + w1) / 2)
            c0 = arr(at((w0 + w1) / 2, 0))
            inn = (C0 - c0) / np.linalg.norm(C0 - c0)
            I = (inn[0], 0, inn[1])
            # the podium: a plinth, big slabs and its cornice
            P = [at(w0, 0), at(w1, 0)]
            low = any(abs(tm((w0 + w1) / 2) % (2 * math.pi) - (mid(GATES[0]) + e)) < 0.030 for e in (-0.24, 0.24))
            top = Y_POD - 0.28 if good or rng.random() < 0.8 else Y_POD - 0.28 - rng.uniform(0.2, 0.7)
            c = GRAN * rng.uniform(0.94, 1.05)
            quad(D_ if not low else "vidrio", [(P[0][0], -0.8, P[0][1]), (P[1][0], -0.8, P[1][1]), (P[1][0], top, P[1][1]), (P[0][0], top, P[0][1])], c if not low else DARK, I)
            K = [at(w0, -0.22), at(w1, -0.22)]
            if top > Y_POD - 0.3 and (good or rng.random() < 0.75):
                quad(D_, [(K[0][0], top, K[0][1]), (K[1][0], top, K[1][1]), (K[1][0], Y_POD, K[1][1]), (K[0][0], Y_POD, K[0][1])], GRAN * 1.04, I)
                quad(D_, [(K[0][0], top, K[0][1]), (K[1][0], top, K[1][1]), (P[1][0], top, P[1][1]), (P[0][0], top, P[0][1])], GRAN * 0.8, (0, -1, 0))
                yt, q = Y_POD, K
            else:
                yt, q = top, P
            R = [at(w0, D_POD), at(w1, D_POD)]
            quad(D_ if good else M_, [(q[0][0], yt, q[0][1]), (q[1][0], yt, q[1][1]), (R[1][0], Y_POD, R[1][1]), (R[0][0], Y_POD, R[0][1])], SEAT if good else RUB, (0, 1, 0))
            if yt < Y_POD:                                                             # the broken edge, closed on both sides
                for w, e, o in ((0, P[0], P[1]), (1, P[1], P[0])):
                    quad(M_, [(e[0], yt - 0.05, e[1]), (e[0], Y_POD, e[1]), (R[w][0], Y_POD, R[w][1])], RUB, (o[0] - e[0], 0, o[1] - e[1]))
            # the rows
            y = Y_POD
            stair = good and i % 7 == 3
            for k in range(N_ROW):
                s0 = D_POD + (S1 - D_POD) * k / N_ROW
                s1 = D_POD + (S1 - D_POD) * (k + 1) / N_ROW
                a, b, c_, d = at(w0, s0), at(w1, s0), at(w1, s1), at(w0, s1)
                ye = Y_POD + ROW * (k + 1)
                if good:
                    col, mat = SEAT * rng.uniform(0.95, 1.05), D_
                    if stair:
                        sm = (s0 + s1) / 2
                        e, g_ = at(w0, sm), at(w1, sm)
                        ym = y + ROW / 2
                        for pa, pb, y0_, y1_ in ((a, b, y, ym), (e, g_, ym, ye)):
                            quad(mat, [(pa[0], y0_, pa[1]), (pb[0], y0_, pb[1]), (pb[0], y1_, pb[1]), (pa[0], y1_, pa[1])], col, I)
                        quad(mat, [(a[0], ym, a[1]), (b[0], ym, b[1]), (g_[0], ym, g_[1]), (e[0], ym, e[1])], col, (0, 1, 0))
                        quad(mat, [(e[0], ye, e[1]), (g_[0], ye, g_[1]), (c_[0], ye, c_[1]), (d[0], ye, d[1])], col, (0, 1, 0))
                        y = ye
                        continue
                    h0 = h1 = ye
                else:                                                                  # worn concrete: the steps can hardly be told
                    m = MOSS if rng.random() < 0.28 else RUB
                    col, mat = m * rng.uniform(0.93, 1.07), M_
                    h0 = ye + noise(d[0], d[1], 0.32) - 0.05
                    h1 = ye + noise(c_[0], c_[1], 0.32) - 0.05
                f0 = y if good else y - 0.75
                r0, r1 = (ye, ye) if good else (ye - rng.uniform(0.0, 0.22), ye - rng.uniform(0.0, 0.22))
                quad(mat, [(a[0], f0, a[1]), (b[0], f0, b[1]), (b[0], r1, b[1]), (a[0], r0, a[1])], col * 0.97, I)
                quad(mat, [(a[0], r0, a[1]), (b[0], r1, b[1]), (c_[0], h1, c_[1]), (d[0], h0, d[1])], col, (0, 1, 0))
                if not good and rng.random() < 0.16:
                    u, w_ = rng.random(), rng.random()
                    x = a[0] + (b[0] - a[0]) * u + (d[0] - a[0]) * w_
                    z = a[1] + (b[1] - a[1]) * u + (d[1] - a[1]) * w_
                    r = rng.uniform(0.18, 0.42)
                    A.boulder(M_, x, ye, z, r, RUB * rng.uniform(0.95, 1.12), int(rng.integers(9999)), 5)
                y = ye
        # the ends, over the gates
        for g_, side in ((g, 1), (h, -1)):
            for k in range(N_ROW + 2):
                s0 = 0.0 if k == 0 else D_POD + (S1 - D_POD) * (k - 1) / N_ROW
                s1 = D_POD + (S1 - D_POD) * k / N_ROW if k <= N_ROW else S1 + 1.7
                yy = Y_POD + ROW * min(k, N_ROW)
                p, q = pt(edge(g_, side, s0), s0), pt(edge(g_, side, s1), s1)
                n = arr((-(q[1] - p[1]), q[0] - p[0])) * -side
                quad(D_, [(p[0], -0.8, p[1]), (q[0], -0.8, q[1]), (q[0], yy + 0.45, q[1]), (p[0], yy + 0.45, p[1])], GRAN * rng.uniform(0.95, 1.04), (n[0], 0, n[1]))
                w_ = n / np.linalg.norm(n) * -0.45                                      # the coping beside the opening
                quad(D_, [(p[0], yy + 0.45, p[1]), (q[0], yy + 0.45, q[1]), (q[0] + w_[0], yy + 0.45, q[1] + w_[1]), (p[0] + w_[0], yy + 0.45, p[1] + w_[1])], SEAT, (0, 1, 0))
                quad(D_, [(p[0] + w_[0], yy - 0.3, p[1] + w_[1]), (q[0] + w_[0], yy - 0.3, q[1] + w_[1]), (q[0] + w_[0], yy + 0.45, q[1] + w_[1]), (p[0] + w_[0], yy + 0.45, p[1] + w_[1])], GRAN, (-n[0], 0, -n[1]))


# ── The ruined ring ──────────────────────────────────────────────────────────────
def walk():
    """The walk behind the lower seats and the wall over it, with its small arches where it has been rebuilt."""
    for f, g, h in sectors(GATES):
        a, b = f(S1)
        n = max(2, int((b - a) * 36 / 2.2))
        for i in range(n):
            p, q = (pt(a + (b - a) * (i + e) / n, S1) for e in (0, 1))
            f0, f1 = f(S1 + 1.6)
            r, s = (pt(f0 + (f1 - f0) * (i + e) / n, S1 + 1.6) for e in (0, 1))
            tm = a + (b - a) * (i + 0.5) / n
            good = rebuilt(tm)
            quad("losas", [(p[0], Y1, p[1]), (q[0], Y1, q[1]), (s[0], Y1, s[1]), (r[0], Y1, r[1])], SEAT * 0.98 if pt(tm, 0)[0] < 0 or good else RUB, (0, 1, 0))


def balteus(f, y_of):
    """The wall behind the walk on one stretch of the ring: rubble; ashlar, brick and arches where it is rebuilt."""
    s = S1 + 1.6
    a, b = f(s)
    n = max(1, int((b - a) * 37 / 3.0))
    for i in range(n):
        p, q = pt(a + (b - a) * i / n, s), pt(a + (b - a) * (i + 1) / n, s)
        L = math.dist(p, q)
        good = rebuilt(a + (b - a) * (i + 0.5) / n)
        ya, yb = y_of(*p), y_of(*q)
        with A.side(q, p):                                  # facing the arena
            if good:
                y = Y1 + 2.5
                o = T.op("round", 0, 1.15, Y1 + 0.05, Y1 + 1.65, 6)
                ops = [o] if i % 2 == 1 else []
                T.wall(-L / 2, L / 2, Y1 - 0.4, y, RUB * 1.06, None, ops, course=0, mat=M_)
                if ops:
                    T.reveal(M_, o, 0.7, RUB * 0.9, DARK, pmat="vidrio")
                    T.arch("ladrillo", o, 0.26, BRK, 0.03, edge=0.03)
                else:
                    A.bx("ladrillo", -L / 2 + 0.2, L / 2 - 0.2, Y1 + 0.9, Y1 + 1.75, -0.1, 0.05, BRK, "xXyYZ")
                A.bx(M_, -L / 2, L / 2, y - 0.05, y + rng.uniform(0.1, 0.35), -0.7, 0.03, RUB, "xXzZY")
            else:
                A.add(M_, [(-L / 2, Y1 - 0.4, 0), (L / 2, Y1 - 0.4, 0), (L / 2, ya, 0), (-L / 2, yb, 0)], RUB * rng.uniform(0.94, 1.05), (0, 0, 1))


def ruin():
    sbase = S1 + 1.6
    for f, g, h in sectors(GATES + PASS):
        ns = 8
        S = [sbase + (S2 - sbase) * k / ns for k in range(ns + 1)]
        a, b = f((S1 + S2) / 2)
        nt = max(2, int((b - a) * 47 / 2.2))
        G = np.zeros((ns + 1, nt + 1, 3))
        wall = rng.uniform(0.2, 1.1, 2)                                                 # what the side walls stand over the fill
        for k, s in enumerate(S):
            t0, t1 = f(s)
            for i in range(nt + 1):
                x, z = pt(t0 + (t1 - t0) * i / nt, s)
                y = ring_y(x, z, s)
                if i in (0, nt):
                    e = 0 if i == 0 else 1
                    y = max(y, floor_y((g, h)[e], s) + 1.3) + wall[e] * (0.6 + 0.5 * math.sin(s * 1.3 + e))
                elif 0 < k < ns:
                    d = (math.sin(i * 2.1 + s) + math.cos(k * 1.7 + a * 5)) * 0.18
                    y += d - 0.15
                if k == ns:
                    y = max(y - 0.4, out_ground(t0 + (t1 - t0) * i / nt) + 0.5 + abs(noise(x, z, 1.2)))
                if k == 0:
                    y = max(y, Y1 + 0.6)
                G[k, i] = x, y, z
        for k in range(ns):
            for i in range(nt):
                P = [G[k, i], G[k, i + 1], G[k + 1, i + 1], G[k + 1, i]]
                m = sum(P) / 4
                gr = math.sin(0.23 * m[0] + 1.0) + math.sin(0.19 * m[2] + 0.4 * m[0]) + rng.normal(0, 0.5)
                c = (MOSS * 1.05 if gr > 1.15 else EARTH if gr < -0.6 else RUB) * rng.uniform(0.95, 1.05)
                mat = "suelo" if gr < -0.6 else M_
                if (i + k) % 2:
                    A.up(mat, [P[0], P[1], P[2]], c); A.up(mat, [P[0], P[2], P[3]], c)
                else:
                    A.up(mat, [P[0], P[1], P[3]], c); A.up(mat, [P[1], P[2], P[3]], c)
        balteus(f, lambda x, z: max(ring_y(x, z, sbase), Y1 + 0.6))
        for i in range(nt):                                                            # the outer face
            p, q = G[ns, i], G[ns, i + 1]
            n = (p + q) / 2 - arr((C0[0], 0, C0[1]))
            lo = min(gy(p[0], p[2]), gy(q[0], q[2])) - 2.0
            quad(M_, [(p[0], lo, p[2]), (q[0], lo, q[2]), tuple(q), tuple(p)], RUB * rng.uniform(0.95, 1.05), (n[0], 0, n[2]))
        for e, (gt, i) in enumerate(((g, 0), (h, nt))):                                # the walls of the passages
            for k in range(ns):
                p, q = G[k, i], G[k + 1, i]
                n = arr((-(q[2] - p[2]), q[0] - p[0])) * (-1 if e == 0 else 1)
                f0, f1 = floor_y(gt, S[k]) - 0.6, floor_y(gt, S[k + 1]) - 0.6
                quad(M_, [(p[0], f0, p[2]), (q[0], f1, q[2]), tuple(q), tuple(p)], RUB * rng.uniform(0.96, 1.08), (n[0], 0, n[1]))
        for _ in range(int((b - a) * 47 * 0.62)):                                      # lumps of fallen concrete
            s = rng.choice([S2 - rng.uniform(0.6, 2.4), rng.uniform(sbase + 0.8, S2 - 1)])
            t0, t1 = f(s)
            t = t0 + (t1 - t0) * rng.uniform(0.06, 0.94)
            x, z = pt(t, s)
            r, y = rng.uniform(0.45, 1.35), ring_y(x, z, s)
            A.boulder(M_, x, y, z, r, RUB * rng.uniform(0.94, 1.1), int(rng.integers(9999)), 8, (rng.uniform(0.8, 1.3), rng.uniform(0.6, 1.0), rng.uniform(0.8, 1.2)))
        for _ in range(int((b - a) * 3)):
            s = rng.uniform(sbase + 2, S2 - 1)
            t0, t1 = f(s)
            x, z = pt(t0 + (t1 - t0) * rng.uniform(0.1, 0.9), s)
            A.clump(x, ring_y(x, z, s) + 0.3, z, rng.uniform(0.4, 0.8), arr((0.47, 0.50, 0.30)) * rng.uniform(0.9, 1.15), int(rng.integers(9999)), 5, 0.6)


def passages():
    for g in GATES + PASS:
        S = np.linspace(g["s0"] if g["s0"] == 0 else S1 + 1.55, S2 + 0.6, 12 if g["s0"] == 0 else 7)
        for s0, s1 in zip(S, S[1:]):
            P = [pt(edge(g, e, s), s) for e, s in ((-1, s0), (1, s0), (1, s1), (-1, s1))]
            y0, y1 = floor_y(g, s0), floor_y(g, s1)
            quad("losas" if g["s0"] == 0 else "suelo", [(P[0][0], y0, P[0][1]), (P[1][0], y0, P[1][1]), (P[2][0], y1, P[2][1]), (P[3][0], y1, P[3][1])],
                 (GRAN if g["s0"] == 0 else EARTH) * rng.uniform(0.96, 1.03), (0, 1, 0))
        if g["s0"]:                                                                    # steps and arch up to the walk
            p, q = pt(edge(g, 0, S1 + 1.6), S1 + 1.6), pt(edge(g, 0, S1 + 4), S1 + 4)
            ang = math.degrees(math.atan2(q[0] - p[0], q[1] - p[1]))
            L = 2 * g["w"]
            with A.at(ang, p[0], p[1]):
                yf = floor_y(g, S1 + 2)
                for k in range(3):
                    A.bx(M_, -L / 2, L / 2, yf - 0.6, Y1 - 0.25 * k, k * 0.4, (k + 1) * 0.4, GRAN, "Zz" + "Y")
        # the arches over the passage
        if g["k"] == "open":
            z_ = [(15.5, 1), (18.5, 1), (23.5, 1), (26.5, 0)] if g["p"][0] > 5 else [(12.6, 0), (15.6, 1), (20.5, 1), (25.0, 1)]
        elif g["k"] == "tunnel":
            z_ = [(9.4, 0)]
        else:
            z_ = [(16.5, 1)] if int(abs(g["p"][0]) * 10) % 2 == 0 else []
        for s, brick in z_:
            portal(g, s, brick)
        if g["k"] == "tunnel":
            vault(g, 9.4, S2 + 0.2)
        elif g["p"][1] > 30:
            vault(g, 12.6, 15.6)


def frame(g, s):
    p, q = pt(edge(g, 0, s), s), pt(edge(g, 0, s + 1), s + 1)
    return math.degrees(math.atan2(p[0] - q[0], p[1] - q[1])), p


def portal(g, s, brick):
    """A round arch across a passage, seen from both sides."""
    ang, p = frame(g, s)
    y = floor_y(g, s)
    w = g["w"]
    sp = y + (2.3 if g["s0"] == 0 else 1.0)
    th = 0.45
    c, mat = (BRK, "ladrillo") if brick else (GRAN, D_)
    R = w - 0.28
    o = T.op("round", 0, 2 * R, y - 0.3, sp + R, 9)
    for r in (0, 180):
        with A.at(ang + r, *p):
            T.wall(-w - 0.05, w + 0.05, y - 0.3, sp + R + 0.75, RUB * 1.05, None, [o], course=0, w=th, mat=M_)
            T.reveal(mat, o, th, c * 0.92, None, th)
            T.arch(mat, o, 0.5, c, th + 0.03, foot=sp - y, edge=0.03)
    with A.at(ang, *p):
        A.bx(M_, -w - 0.05, w + 0.05, sp + R + 0.74, sp + R + 0.95, -th - 0.03, th + 0.03, RUB, "xXzZY")


def vault(g, s0, s1):
    """A stretch of passage still under its vault and the concrete over it."""
    w, n = g["w"], 8
    S = np.linspace(s0, s1, max(2, int((s1 - s0) / 3) + 1))
    for a, b in zip(S, S[1:]):
        ya, yb = floor_y(g, a) + 2.3, floor_y(g, b) + 2.3
        for i in range(n):
            t0, t1 = math.pi * i / n, math.pi * (i + 1) / n
            P = []
            for s, y, t in ((a, ya, t0), (a, ya, t1), (b, yb, t1), (b, yb, t0)):
                e = math.cos(t)
                l, r = arr(pt(edge(g, -1, s), s)), arr(pt(edge(g, 1, s), s))
                m = (l + r) / 2 + (r - l) / 2 * e
                P.append((m[0], y + (w - 0.05) * math.sin(t), m[1]))
            m = sum(arr(p) for p in P) / 4
            l = arr(pt(edge(g, 0, (a + b) / 2), (a + b) / 2))
            quad("ladrillo", P, BRK * 0.8, (l[0] - m[0], (ya + yb) / 2 - m[1] - 0.01, l[1] - m[2]))
        L = [pt(edge(g, e, s), s) for e, s in ((-1, a), (1, a), (1, b), (-1, b))]
        H = [max(ring_y(*p, s), y + w + 0.5) for p, s, y in zip(L, (a, a, b, b), (ya, ya, yb, yb))]
        A.up(M_, [(p[0], y, p[1]) for p, y in zip(L, H)], RUB)
        for i, j, s in ((0, 1, a), (3, 2, b)):                                          # its two broken ends
            if s in (s0, s1):
                y = floor_y(g, s) + 2.3
                l, r = arr(L[i]), arr(L[j])
                arc = [((l + r) / 2 + (r - l) / 2 * math.cos(t), y + (w - 0.05) * math.sin(t)) for t in np.linspace(math.pi, 0, n + 1)]
                k = arr(pt(edge(g, 0, s), s)) - C0
                k = k if s == s1 else -k
                if s == s1:                                                            # its far end, closed by the ground outside
                    quad("vidrio", [(l[0], y - 2.4, l[1]), (r[0], y - 2.4, r[1]), (r[0], y + w, r[1]), (l[0], y + w, l[1])], DARK, (-k[0], 0, -k[1]))
                for q, (u, v) in enumerate(zip(arc, arc[1:])):
                    h0 = H[i] + (H[j] - H[i]) * q / n
                    h1 = H[i] + (H[j] - H[i]) * (q + 1) / n
                    quad(M_, [(u[0][0], u[1], u[0][1]), (v[0][0], v[1], v[0][1]), (v[0][0], h1, v[0][1]), (u[0][0], h0, u[0][1])], RUB, (k[0], 0, k[1]))


def details():
    # the tribune on the north-east side: blocks over the podium, a door in it and its parapet
    x = C0[0] - AX[0]
    with A.at(90, x, -1.0):
        A.bx(D_, -3.4, 3.4, Y_POD - 0.1, Y_POD + 1.0, -3.4, -0.6, GRAN, "xXzZY")
        A.bx(D_, -3.9, 3.9, Y_POD - 0.28, Y_POD + 0.05, -0.6, 0.34, GRAN * 1.05, "xXyYZ")
        A.bx("vidrio", -0.65, 0.0, 0.0, 1.6, -0.3, 0.05, DARK, "xXYZ")
        A.bx(D_, -1.6, 0.4, Y_POD + 1.0, Y_POD + 2.1, -3.2, -1.2, GRAN * 0.97, "xXzZY")
        A.bx("ladrillo", -2.9, -2.1, Y_POD, Y_POD + 1.5, -1.4, -0.5, BRK, "xXzZY")
        A.slab(D_, [(0.4, Y_POD + 1.0), (3.2, Y_POD + 1.0), (0.4, Y_POD + 3.0)], -3.3, -2.9, GRAN)
    for sgn in (-1, 1):                                                                # rails of the walk and of the gate
        a = [pt(edge(GATES[0], sgn, s), s) for s in (0.4, S1)]
        q = 1 if a[0][0] > 1 else -1
        for k in range(8):
            s = 0.4 + k * 1.4
            p = pt(edge(GATES[0], sgn, s), s)
            y = Y_POD + ROW * max(0, (s - D_POD) / 0.93) + 0.45
            A.bx("hierro", p[0] + q * 0.2 - 0.025, p[0] + q * 0.2 + 0.025, y - 0.2, y + 1.0, p[1] - 0.025, p[1] + 0.025, IRON, "xXzZY")
            if k:
                A.limb("hierro", o, (p[0] + q * 0.2, y + 1.0, p[1]), 0.025, 0.025, IRON, 4)
            o = (p[0] + q * 0.2, y + 1.0, p[1])
    o = None
    for t in np.linspace(math.radians(115), math.radians(232), 44):                     # the visitors' walk on the north-east
        p = pt(t, S1 + 0.12)
        A.bx("madera", p[0] - 0.05, p[0] + 0.05, Y1, Y1 + 1.0, p[1] - 0.05, p[1] + 0.05, WOOD * 0.7, "xXzZY")
        if o:
            for y in (0.55, 0.98):
                A.limb("madera", (o[0], Y1 + y, o[1]), (p[0], Y1 + y, p[1]), 0.04, 0.04, WOOD * 0.72, 4)
        o = p


def main():
    arena()
    cavea()
    walk()
    ruin()
    passages()
    details()
    A.save(QID, vary=0.12, freq=0.2)


if __name__ == "__main__":
    main()
