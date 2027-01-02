"""
Torres de Serranos, Valencia (Q2455550) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The great northern gate of the walls of Valencia, built by Pere Balaguer in 1392-1398: two faceted towers over a battered base, the gallery on
corbels that runs round them, the round gate under a screen of blind tracery, and the town side, open in high pointed vaults.

Plan: OpenStreetMap building parts. Heights: IGN lidar. Axes: +Z = the outer side (24°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2455550"
K.meta(Q, "Torres de Serranos", 39.4792279, -0.3760237, 24, "https://www.openstreetmap.org/way/9281502", [("Pere Balaguer", 1424)], 1398,
       [("OpenStreetMap way 9281502 and its parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/9281502"),
        ("Torres de Serranos — Wikipedia (es)", "https://es.wikipedia.org/wiki/Torres_de_Serranos")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the inner stairs of the town side.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, DK = np.array((0.84, 0.78, 0.66)), np.array((0.91, 0.86, 0.75)), np.array((0.30, 0.26, 0.22))
M, TOP, GAL = "sillares", 27.6, 20.2
T1 = [(17.6, -6.9), (18.3, 4.7), (14.8, 8.5), (9.5, 8.5), (6.1, 5.2), (5.4, -6.7)]
T2 = [(-6.8, -6.2), (-6.2, 5.6), (-10.0, 9.6), (-15.5, 9.8), (-19.2, 6.3), (-20.0, -5.6)]


def room(u, w, y, h, d, col):
    """An open vaulted room towards the town."""
    o = A.op(u, w, y, y + 4.0, 4.0)
    A.recess(M, o, d, ST * 0.92, col, 0, pmat="stone")
    for k in range(3):
        A.band("arenisca", A.op(u, w + 0.4 * k, y, y + 4.0 + 0.1 * k, 4.0 + 0.2 * k), 0.3, LT, 0.16 - 0.05 * k)
    return o


for R in (T1, T2):
    B = A.grow(R, 1.5)
    for (a, b, L), (c, d, _) in zip(A.sides(R), A.sides(B)):          # the battered base, not on the town side
        if not (a[1] < -5 and b[1] < -5):
            n = (d[1] - c[1], 0.3, c[0] - d[0])
            n = n if n[0] * (a[0] - np.mean([p[0] for p in R])) + n[2] * (a[1] - np.mean([p[1] for p in R])) > 0 else (-n[0], 0.3, -n[2])
            A.add(M, [(a[0], 5.0, a[1]), (b[0], 5.0, b[1]), (d[0], -3.2, d[1]), (c[0], -3.2, c[1])], ST * 0.98, n)
    A.loop("arenisca", A.grow(R, 0.25), 5.0, A.grow(R, 0.25), 5.35, LT, "out")
    A.loop("arenisca", R, 5.35, A.grow(R, 0.25), 5.35, LT, "up")
    for a, b, L in A.sides(R):
        with A.side(a, b):
            town = a[1] < -5 and b[1] < -5
            if town:                                       # open to the town: three vaulted storeys
                o = [A.op(0, 7.6, y, y + 4.0, 4.0) for y, h in ((0.2, 8.6), (10.0, 9.0), (19.6, 8.0))]
                A.wall(M, -L / 2, L / 2, -3, TOP + 1, ST, 0, o)
                for (y, h) in ((0.2, 8.6), (10.0, 9.0), (19.6, 8.0)):
                    room(0, 7.6, y, h, 5.5, ST * 0.72)
                    A.flat("glass", [(-0.9, y + 0.1), (0.9, y + 0.1), (0.9, y + 2.4), (0, y + 3.2), (-0.9, y + 2.4)], DK, -5.3)
                for y in (9.3, 18.9):
                    A.cornice("arenisca", -L / 2, L / 2, y, 0.45, 0.35, LT)
                    A.balustrade("arenisca", -4.0, 4.0, y + 0.7, 1.0, LT, -0.1, step=1.1)
                continue
            A.wall(M, -L / 2, L / 2, -3, TOP + 1, ST)
            A.cornice("arenisca", -L / 2 - 0.05, L / 2 + 0.05, 12.2, 0.35, 0.3, LT)
            for y in (8.6, 15.4):
                K.slit(0, y, h=1.6)
            K.lights((0,), 23.0, 0.9, 2.2, LT, 0.5, 0.18, glass=DK)
    K.crown(R, TOP, ST, M, (1.5, 1.35, 1.0), 1.1)
# ── The gallery on corbels, round the towers and across the gate ──────────────
P = [(18.0, 0.0), (18.3, 4.7), (14.8, 8.5), (9.5, 8.5), (6.1, 5.2), (5.9, 1.3), (-6.5, 1.9), (-6.2, 5.6), (-10.0, 9.6), (-15.5, 9.8), (-19.2, 6.3), (-19.7, -0.5)]


def gallery(L, i):
    n = max(3, round(L / 1.0))
    for j in range(n + 1):
        u = -L / 2 + L * j / n
        A.add("arenisca", [(u - 0.2, GAL - 1.9, 0), (u + 0.2, GAL - 1.9, 0), (u + 0.2, GAL, 1.15), (u - 0.2, GAL, 1.15)], LT * 0.97, (0, -1, 1))
        for s in (-1, 1):
            A.add("arenisca", [(u + s * 0.2, GAL - 1.9, 0), (u + s * 0.2, GAL, 1.15), (u + s * 0.2, GAL, 0)], LT * 0.88, (s, 0, 0))
    g = 0.5
    A.bx(M, -L / 2 - g, L / 2 + g, GAL, GAL + 0.3, 0, 1.2, LT, "xXZYy")
    A.bx(M, -L / 2 - g, L / 2 + g, GAL + 0.3, GAL + 1.4, 0.75, 1.2, ST, "xXzZY")
    A.merlons(M, -L / 2 - g, L / 2 + g, GAL + 1.4, 1.3, 1.2, 0.95, 0.45, ST, 1.2)


_n = []
for i, (a, b) in enumerate(zip(P, P[1:])):
    with A.side(*((b, a) if True else (a, b))):
        gallery(np.hypot(b[0] - a[0], b[1] - a[1]), i)
# ── The gate between the towers ───────────────────────────────────────────────
with A.side((-6.6, 1.9), (6.0, 1.3)):
    o = (0, 5.0, -2.9, 6.4, 2.5)
    A.wall(M, -6.3, 6.3, -3, GAL + 0.2, ST, 0, [o])
    A.recess(M, o, 7.9, ST * 0.85, DK, pane=False)
    for k in range(2):
        A.band("dovelas", A.op(0, 5.0 + 1.5 * k, 0, 6.4, 2.5 + 0.75 * k), 0.75, LT * (1.02 - 0.06 * k), 0.1 + 0.1 * k)
    A.cornice("arenisca", -5.9, 5.9, 10.6, 0.4, 0.4, LT)
    A.rect("arenisca", -5.6, 5.6, 11.2, 17.4, LT * 0.93, 0.05)                      # the screen of blind tracery
    for i in range(8):
        u = -4.9 + 1.4 * i
        q = A.op(u, 1.1, 11.4, 15.2, 0.85)
        A.flat("arenisca", A.shape(q), ST * 0.62, 0.07)
        A.band("arenisca", q, 0.13, LT, 0.22, foot=True)
        A.bx("arenisca", u - 0.05, u + 0.05, 11.4, 15.4, 0.05, 0.18, LT, "xXZ")
        A.ring("arenisca", u, 16.55, 0.2, 0.36, LT, 0.2, 8)
        A.pinnacle("arenisca", u + 0.7, 0.2, 11.2, 0.16, 6.0, LT, gab=False) if i < 7 else None
    for s in (-1, 0, 1):
        A.flat("arenisca", [(s * 3.2 - 0.7, 9.8), (s * 3.2 - 0.7, 8.6 + abs(s)), (s * 3.2, 7.9 + abs(s)), (s * 3.2 + 0.7, 8.6 + abs(s)), (s * 3.2 + 0.7, 9.8 + 0.4 * abs(s))], LT * 1.04, 0.24) if s else None
    A.cornice("arenisca", -5.8, 5.8, 17.4, 0.45, 0.5, LT)
A.deck("losas", [(5.6, -6.0), (6.0, 1.3), (-6.5, 1.9), (-6.7, -5.4)], GAL + 0.3, K.PAVE)
with A.side((5.4, -6.7), (-6.8, -6.0)):
    o = (0, 5.0, -2.9, 6.4, 2.5)
    q = A.op(0, 8.0, 10.4, 15.0, 4.6)
    A.wall(M, -6.1, 6.1, -3, GAL + 1.4, ST, 0, [o, q])
    A.recess(M, q, 3.5, ST * 0.92, ST * 0.72, pmat="stone")
    A.band("dovelas", A.op(0, 5.0, 0, 6.4, 2.5), 0.75, LT, 0.1)
    for k in range(2):
        A.band("arenisca", A.op(0, 8.0 + 0.5 * k, 10.4, 15.0 + 0.2 * k, 4.6 + 0.2 * k), 0.3, LT, 0.16 - 0.05 * k)
    A.cornice("arenisca", -6.0, 6.0, 9.7, 0.45, 0.35, LT)
    A.cornice("arenisca", -6.0, 6.0, GAL + 1.0, 0.45, 0.35, LT)
# ── The steps on the town side ────────────────────────────────────────────────
for x0, x1 in ((6.2, 17.4), (-19.6, -7.4)):
    for i in range(6):
        A.bx("losas", x0, x1, -1.2, 0.3 - 0.0 * i - 0.05 * i, -7.0 - 0.45 * (i + 1), -7.0 - 0.45 * i, LT, "xXzY")
A.save(Q, footprint=[(-23, -11), (-23, 7.5), (-17, 13.5), (17, 13.5), (22, 6), (21, -11)])   # the whole gate, so the game leaves out every part of its building on the map
